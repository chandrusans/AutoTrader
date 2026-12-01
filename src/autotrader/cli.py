"""Command line for the whole loop: research, review, approve, paper trade, monitor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import paper
from .claude_proposer import ClaudeProposer
from .codegen import render_python
from .config import DEFAULT_BENCHMARK, DEFAULT_START, DEFAULT_UNIVERSE, Settings, cache_dir, db_path, kill_switch_path, load_dotenv
from .data import load_market_data
from .desk import ResearchDesk
from .llm import StructuredLLM, has_credentials
from .monitor import review
from .report import save_report
from .proposers import BaselineProposer
from .registry import Registry, dataset_key
from .spec import describe_spec


def _pct(value) -> str:
    return "-" if value is None else f"{value:.1%}"


def _num(value) -> str:
    return "-" if value is None else f"{value:.2f}"


def _dataset(args) -> dict:
    symbols = [s.strip().upper() for s in args.universe.split(",") if s.strip()] if args.universe else list(DEFAULT_UNIVERSE)
    if args.provider == "synthetic" and not args.universe:
        symbols = [DEFAULT_BENCHMARK] + [f"SYN{i:02d}" for i in range(1, 12)]
    return {"provider": args.provider, "symbols": symbols, "start": args.start}


def _load(dataset: dict, refresh: bool = False):
    return load_market_data(dataset["provider"], dataset["symbols"], dataset["start"], cache=cache_dir(), refresh=refresh)


def _settings(dataset: dict) -> Settings:
    benchmark = DEFAULT_BENCHMARK if DEFAULT_BENCHMARK in dataset["symbols"] else dataset["symbols"][0]
    return Settings(benchmark=benchmark)


def _key(dataset: dict) -> str:
    return dataset_key(dataset["provider"], dataset["symbols"], dataset["start"])


def cmd_data(args, registry: Registry) -> int:
    dataset = _dataset(args)
    data = _load(dataset, refresh=True)
    coverage = data.close.notna().sum()
    print(f"{dataset['provider']}: {len(data.symbols)} symbols, {len(data)} trading days, {data.dates[0].date()} to {data.dates[-1].date()}")
    short = coverage[coverage < len(data) * 0.9]
    if len(short):
        print("shorter history: " + ", ".join(f"{s} ({n} days)" for s, n in short.items()))
    return 0


def cmd_research(args, registry: Registry) -> int:
    dataset = _dataset(args)
    settings = _settings(dataset)
    data = _load(dataset)
    choice = args.proposer
    if choice == "auto":
        choice = "claude" if has_credentials() else "baseline"
        if choice == "baseline":
            print("No Anthropic credentials found (set ANTHROPIC_API_KEY in .env), so the rule-based stand-ins are staffing the desk.")
    llm = StructuredLLM(effort=args.effort) if choice == "claude" else None
    proposer = ClaudeProposer(settings, llm=llm) if llm else BaselineProposer(seed=args.seed)
    print(f"Objective: {args.objective}")
    print("Agents: " + (f"Claude ({llm.model})" if llm else "rule-based stand-ins (no model)"))
    print(f"Data: {dataset['provider']}, {len(data.symbols)} symbols, {data.dates[0].date()} to {data.dates[-1].date()}\n")
    desk = ResearchDesk(data, registry, settings, _key(dataset), proposer, llm=llm, fallback=BaselineProposer(seed=args.seed))
    result = desk.run(args.objective, args.iterations, args.per_iteration)
    path = save_report(result, settings, dataset)
    registry.add_report(result.run_id, _key(dataset), args.objective, str(path), result.review.next_experiments)
    summary = result.summary
    print(f"\nTested {summary['tested']} strategies; {len(summary['validated'])} passed every gate.")
    for outcome, count in sorted(summary["outcomes"].items()):
        print(f"  {outcome}: {count}")
    print(f"Holdout looks used on this dataset so far: {summary['holdout_looks_total']}. Each look makes the holdout a little less independent.")
    print(f"Recommendation: {result.review.recommendation}")
    print(f"\nConsolidated research report: {path}")
    return 0


def cmd_report(args, registry: Registry) -> int:
    record = registry.report(args.run)
    if record is None:
        print("No research report yet. Run 'autotrader research' first." if args.run is None else f"No report for run {args.run}.")
        return 0 if args.run is None else 1
    if args.path:
        print(record["path"])
        return 0
    file = Path(record["path"])
    if not file.is_file():
        raise RuntimeError(f"the report file is missing: {file}")
    print(file.read_text())
    return 0


def cmd_code(args, registry: Registry) -> int:
    print(render_python(registry.get(args.id)["spec"]), end="")
    return 0


def cmd_leaderboard(args, registry: Registry) -> int:
    items = registry.experiments(status=args.status)
    if not args.all:
        items = [i for i in items if i["status"] != "rejected"] or items[: args.limit]
    if not items:
        print("No experiments yet. Run 'autotrader research' first.")
        return 0
    print(f"{'id':>4}  {'status':<10} {'in-sample':>9} {'holdout':>8} {'CAGR':>7} {'maxDD':>7} {'expo':>6}  name")
    for item in items[: args.limit]:
        train, holdout = item["train"], item["holdout"] or {}
        status = item["status"] if item["status"] != "rejected" else f"x {item['failed_gate']}"[:10]
        print(f"{item['id']:>4}  {status:<10} {_num(train.get('sharpe')):>9} {_num(holdout.get('sharpe')):>8} "
              f"{_pct(train.get('cagr')):>7} {_pct(train.get('max_drawdown')):>7} {_pct(train.get('exposure')):>6}  {item['name']}")
    print("Sharpe columns: in-sample is the training period, holdout is data the research loop never saw.")
    return 0


def cmd_show(args, registry: Registry) -> int:
    item = registry.get(args.id)
    spec, train, holdout = item["spec"], item["train"], item["holdout"]
    print(f"#{item['id']} {item['name']}  [{item['status']}]  proposed by {item['proposer']} on {item['created_at'][:10]}")
    print(f"Hypothesis: {spec.hypothesis}")
    print(f"Rules: {describe_spec(spec)}")
    out = holdout or {}
    bench = "benchmark"
    print(f"\n{'':<18}{'strategy':>14}{'strategy':>14}{bench:>14}{bench:>14}")
    print(f"{'':<18}{'in-sample':>14}{'holdout':>14}{'in-sample':>14}{'holdout':>14}")
    rows = [("From", train.get("first_date") or "-", out.get("first_date") or "-", "", ""),
            ("To", train.get("last_date") or "-", out.get("last_date") or "-", "", ""),
            ("Sharpe", _num(train.get("sharpe")), _num(out.get("sharpe")), _num(train.get("benchmark_sharpe")), _num(out.get("benchmark_sharpe"))),
            ("Annual return", _pct(train.get("cagr")), _pct(out.get("cagr")), _pct(train.get("benchmark_cagr")), _pct(out.get("benchmark_cagr"))),
            ("Volatility", _pct(train.get("volatility")), _pct(out.get("volatility")), "", ""),
            ("Max drawdown", _pct(train.get("max_drawdown")), _pct(out.get("max_drawdown")), _pct(train.get("benchmark_max_drawdown")), _pct(out.get("benchmark_max_drawdown"))),
            ("Avg exposure", _pct(train.get("exposure")), _pct(out.get("exposure")), "", ""),
            ("Turnover / year", _num(train.get("annual_turnover")), _num(out.get("annual_turnover")), "", ""),
            ("Trades", str(train.get("n_trades", "-")), str(out.get("n_trades", "-")), "", "")]
    for label, a, b, c, d in rows:
        print(f"{label:<18}{a:>14}{b:>14}{c:>14}{d:>14}")
    if not holdout:
        print("(no holdout column: the holdout is only run after every in-sample gate passes)")
    print("\nGates:")
    for gate in item["gates"]:
        mark = "pass" if gate["passed"] else "FAIL"
        print(f"  {mark}  {gate['name']:<17} {gate['value']:.3f} (needs {gate['threshold']:.3f})  {gate['detail']}")
    approval = registry.approval(item["id"])
    if approval:
        print(f"\nApproved by {approval['approved_by']} on {approval['approved_at'][:10]}" + (f": {approval['note']}" if approval["note"] else ""))
    return 0


def cmd_approve(args, registry: Registry) -> int:
    paper.approve(registry, args.id, args.by, args.note)
    print(f"Experiment {args.id} approved by {args.by}. Start paper trading with 'autotrader paper deploy {args.id}'.")
    return 0


def cmd_paper(args, registry: Registry) -> int:
    if args.action == "deploy":
        dataset = _dataset(args)
        experiment = registry.get(args.id)
        if experiment["dataset"] != _key(dataset):
            raise paper.DeploymentError("this strategy was validated on a different dataset; pass the same --provider, --universe and --start")
        deployment_id = paper.deploy(registry, args.id, args.equity, dataset)
        print(f"Paper deployment {deployment_id} created for '{experiment['name']}' with {args.equity:,.0f} of simulated capital.")
        print(f"Advance it each trading day with 'autotrader paper step {deployment_id}'.")
        return 0
    if args.action == "status":
        deployments = registry.deployments()
        if not deployments:
            print("No paper deployments.")
        for dep in deployments:
            curve = registry.equity_curve(dep["id"])
            equity = curve[-1]["equity"] if curve else dep["initial_equity"]
            print(f"#{dep['id']} {registry.get(dep['experiment_id'])['name']}: {dep['status']}, equity {equity:,.0f} "
                  f"({equity / dep['initial_equity'] - 1:+.1%}), {len(curve)} days, last {dep['last_date'] or 'never stepped'}"
                  + (f" [{dep['status_reason']}]" if dep["status_reason"] else ""))
        if kill_switch_path().exists():
            print(f"KILL SWITCH IS ON: no paper orders will be placed until {kill_switch_path()} is removed.")
        return 0

    deployment = registry.deployment(args.id)
    if args.action == "step":
        settings = _settings(deployment["dataset"])
        data = _load(deployment["dataset"], refresh=not args.no_refresh)
        reports = paper.step(registry, args.id, data, settings, start=args.start_date)
        if not reports:
            print("Nothing to do: no new trading days in the data.")
        for row in reports[-args.show:]:
            print(f"  {row['date']}  equity {row['equity']:>12,.0f}  day {row['return']:+.2%}  exposure {row['exposure']:.0%}  fills {row['fills']}" + (f"  {row['note']}" if row["note"] else ""))
        if len(reports) > args.show:
            print(f"  ({len(reports)} days processed; showing the last {args.show})")
    elif args.action == "resume":
        paper.resume(registry, args.id, args.by)
        print(f"Deployment {args.id} resumed by {args.by}.")
    elif args.action == "stop":
        paper.stop(registry, args.id, args.reason)
        print(f"Deployment {args.id} stopped.")
    return 0


def cmd_monitor(args, registry: Registry) -> int:
    targets = [registry.deployment(args.id)] if args.id else [d for d in registry.deployments() if d["status"] != "stopped"]
    if not targets:
        print("No deployments to monitor.")
        return 0
    for dep in targets:
        report = review(registry, dep["id"], _settings(dep["dataset"]))
        print(f"#{dep['id']} {report['strategy']}: {report['verdict'].upper()} after {report['days']} days")
        if "total_return" in report:
            print(f"   return {_pct(report['total_return'])}, Sharpe {_num(report['realised_sharpe'])} (backtest {_num(report['expected_sharpe'])}), "
                  f"drawdown {_pct(report['max_drawdown'])} (backtest worst {_pct(report['backtest_max_drawdown'])})")
        for finding in report["findings"]:
            print(f"   - {finding}")
    print("These findings are fed to the research agent on the next 'autotrader research' run.")
    return 0


def cmd_kill(args, registry: Registry) -> int:
    path = kill_switch_path()
    if args.state == "on":
        path.write_text("Paper order placement is blocked while this file exists.\n")
        print(f"Kill switch ON ({path}). No paper orders will be placed.")
    else:
        path.unlink(missing_ok=True)
        print("Kill switch off.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autotrader", description="Self-improving trading research: propose, test, validate, paper trade, monitor.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_dataset(p):
        p.add_argument("--provider", choices=["yfinance", "synthetic"], default="yfinance", help="market data source")
        p.add_argument("--universe", default="", help="comma-separated symbols (default: 22 liquid ETFs)")
        p.add_argument("--start", default=DEFAULT_START, help="first date of history")

    p = sub.add_parser("data", help="download and cache market data")
    add_dataset(p)
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("research", help="run the research loop")
    add_dataset(p)
    p.add_argument("--objective", default="Find robust long-only strategies with better risk-adjusted returns and smaller drawdowns than buying and holding the benchmark.")
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--per-iteration", type=int, default=6, help="strategies proposed each iteration")
    p.add_argument("--proposer", choices=["auto", "claude", "baseline"], default="auto", help="who staffs the desk: Claude agents or the rule-based stand-ins")
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="high", help="reasoning effort for the Claude agents")
    p.add_argument("--seed", type=int, default=0, help="seed for the baseline proposer")
    p.set_defaults(func=cmd_research)

    p = sub.add_parser("report", help="print the consolidated research report (latest run by default)")
    p.add_argument("run", type=int, nargs="?", default=None, help="run id")
    p.add_argument("--path", action="store_true", help="print only the file location")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("code", help="print one strategy as a standalone Python module")
    p.add_argument("id", type=int)
    p.set_defaults(func=cmd_code)

    p = sub.add_parser("leaderboard", help="list strategies that passed (or everything with --all)")
    p.add_argument("--status", default=None)
    p.add_argument("--all", action="store_true", help="include rejected strategies")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_leaderboard)

    p = sub.add_parser("show", help="full report for one experiment")
    p.add_argument("id", type=int)
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("approve", help="sign off a validated strategy for paper trading")
    p.add_argument("id", type=int)
    p.add_argument("--by", required=True, help="your name; recorded with the approval")
    p.add_argument("--note", default=None)
    p.set_defaults(func=cmd_approve)

    p = sub.add_parser("paper", help="paper trading")
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("deploy", help="start paper trading an approved strategy")
    a.add_argument("id", type=int, help="experiment id")
    a.add_argument("--equity", type=float, default=100_000.0, help="simulated starting capital")
    add_dataset(a)
    a = actions.add_parser("step", help="process every new trading day")
    a.add_argument("id", type=int, help="deployment id")
    a.add_argument("--start-date", default=None, help="first step only: replay from this date instead of starting today")
    a.add_argument("--no-refresh", action="store_true", help="use cached market data")
    a.add_argument("--show", type=int, default=10, help="how many days to print")
    a = actions.add_parser("status", help="list deployments")
    a = actions.add_parser("resume", help="put a paused deployment back in service")
    a.add_argument("id", type=int)
    a.add_argument("--by", required=True)
    a = actions.add_parser("stop", help="retire a deployment")
    a.add_argument("id", type=int)
    a.add_argument("--reason", default="stopped by operator")
    p.set_defaults(func=cmd_paper)

    p = sub.add_parser("monitor", help="compare paper results with backtest expectations")
    p.add_argument("id", type=int, nargs="?", default=None, help="deployment id (default: all)")
    p.set_defaults(func=cmd_monitor)

    p = sub.add_parser("kill-switch", help="block or allow all paper orders")
    p.add_argument("state", choices=["on", "off"])
    p.set_defaults(func=cmd_kill)
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    registry = Registry(db_path())
    try:
        return args.func(args, registry)
    except (paper.DeploymentError, KeyError, ValueError, RuntimeError) as error:
        message = error.args[0] if isinstance(error, KeyError) and error.args else error
        print(f"error: {message}", file=sys.stderr)
        return 1
    finally:
        registry.close()


if __name__ == "__main__":
    sys.exit(main())
