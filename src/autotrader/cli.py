"""Command line for the whole loop: research, review, approve, paper trade, monitor."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from . import paper
from .claude_proposer import ClaudeProposer
from .codegen import render_python
from .config import DEFAULT_BENCHMARK, DEFAULT_START, DEFAULT_UNIVERSE, Settings, cache_dir, db_path, kill_switch_path, load_dotenv
from .data import load_market_data
from . import deployment as deploy
from .desk import ResearchDesk
from .develop import STATUS_LABELS, StrategyBook, develop, render_develop_report, save_develop_report, strategy_card
from .experiments import run_experiments, save_experiment_report
from .improve import AREAS, run_improvement, save_improvement_report
from .rule_backtest import FxCosts
from .llm import StructuredLLM, has_credentials
from .monitor import review
from .rule_monitor import review_deployment
from .pipeline import ingest, make_source, store_dir, update_all
from .quality import summarize_reports, validate_market_data
from .sources import SourceError
from .store import BarStore, Catalog
from .study_desk import run_study, save_study_report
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


def _quality_gate(data) -> None:
    """Data quality is established before any strategy discovery. Failing data stops the run."""
    verdict, lines = summarize_reports(validate_market_data(data))
    print(f"Data quality: {verdict.upper()}" + (f" ({len(lines)} notes)" if lines else ""))
    for line in lines[:8]:
        print(f"  {line}")
    if len(lines) > 8:
        print(f"  ... and {len(lines) - 8} more")
    if verdict == "fail":
        raise RuntimeError("the data failed validation, so research will not run on it; drop or repair the failing symbols")


def _stores() -> tuple[BarStore, Catalog]:
    return BarStore(store_dir()), Catalog(db_path())


def cmd_data(args, registry: Registry) -> int:
    if args.action == "fetch":
        dataset = _dataset(args)
        data = _load(dataset, refresh=True)
        coverage = data.close.notna().sum()
        print(f"{dataset['provider']}: {len(data.symbols)} symbols, {len(data)} trading days, {data.dates[0].date()} to {data.dates[-1].date()}")
        short = coverage[coverage < len(data) * 0.9]
        if len(short):
            print("shorter history: " + ", ".join(f"{s} ({n} days)" for s, n in short.items()))
        _quality_gate(data)
        return 0

    store, catalog = _stores()
    try:
        if args.action == "ingest":
            source = make_source(args.source, csv_folder=args.csv_folder, timeframe=args.timeframe)
            end = date.fromisoformat(args.end) if args.end else None
            for symbol in args.symbols:
                result = ingest(source, symbol, date.fromisoformat(args.start), end, store, catalog)
                if result.files_downloaded:
                    print(f"  downloaded {result.files_downloaded} files ({result.bytes_downloaded / 1e6:.1f} MB)")
        elif args.action == "update":
            results = update_all(store, catalog)
            print(f"Updated {len(results)} series." if results else "Nothing to update: no refreshable series are held.")
        elif args.action == "status":
            entries = catalog.entries()
            if not entries:
                print("No series held. Start with 'autotrader data ingest EURUSD --start 2022-01-01'.")
            for e in entries:
                size = store.size_bytes(e["symbol"], e["timeframe"]) / 1e6
                print(f"{e['symbol']:<8} {e['timeframe']:<3} {e['source']:<12} {e['first_ts'][:10]} to {e['last_ts'][:10]}  "
                      f"{e['rows']:>10,} bars  {size:6.1f} MB  quality {e['verdict'].upper():<4}  updated {e['updated_at'][:10]}")
        elif args.action == "quality":
            entry = catalog.get(args.symbol)
            if entry is None:
                raise SourceError(f"no data held for {args.symbol.upper()}")
            print(f"{entry['symbol']} {entry['timeframe']} from {entry['source']}: {entry['rows']:,} bars, {entry['first_ts'][:16]} to {entry['last_ts'][:16]} UTC")
            changes = {k: v for k, v in entry["cleaning"].items() if k not in ("rows_in", "rows_out") and v}
            print(f"Cleaning: {entry['cleaning']['rows_in']:,} raw rows to {entry['cleaning']['rows_out']:,} bars; "
                  + (", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in changes.items()) or "no changes needed"))
            for check in entry["quality"].checks:
                print(f"  {check.status.upper():<4} {check.name}: {check.detail}")
            print(f"Verdict: {entry['verdict'].upper()}")
    finally:
        catalog.close()
    return 0


def _agents(choice: str, effort: str) -> StructuredLLM | None:
    if choice == "auto":
        choice = "claude" if has_credentials() else "rules"
        if choice == "rules":
            print("No Anthropic credentials found (set ANTHROPIC_API_KEY in .env), so the rule-based stand-ins are staffing the desk.")
    return StructuredLLM(effort=effort) if choice == "claude" else None


def cmd_develop(args, registry: Registry) -> int:
    llm = _agents(args.agents, args.effort)
    store, catalog = _stores()
    book = StrategyBook(db_path())
    try:
        result = develop(args.hypothesis, args.symbol, args.timeframe, store, catalog, book, Settings(), llm=llm, family=args.family)
    finally:
        catalog.close()
        book.close()
    path = save_develop_report(result)
    ready = result.ready()
    print(f"\n{len(ready)} of {len(result.strategies)} strategies are backtest-ready"
          + (": " + ", ".join(f"#{s.strategy_id} {s.spec.name}" for s in ready) if ready else "."))
    print(f"Report: {path}")
    return 0


def cmd_backtest(args, registry: Registry) -> int:
    llm = _agents(args.agents, args.effort)
    store, catalog = _stores()
    book = StrategyBook(db_path())
    try:
        ids = args.ids or [item["id"] for item in book.all() if item["status"] != "rejected" and (args.symbol is None or item["symbol"] == args.symbol.upper())]
        if not ids:
            raise RuntimeError("no strategies to backtest; write some with 'autotrader develop' first")
        costs = FxCosts(spread_bps=args.spread_bps, commission_bps_per_side=args.commission_bps, slippage_bps_per_side=args.slippage_bps)
        result = run_experiments(ids, args.vary, store, catalog, book, Settings(), costs=costs, llm=llm)
    finally:
        catalog.close()
        book.close()
    path = save_experiment_report(result)
    chosen = result.selected()
    print(f"\n{len(chosen)} of {len(result.candidates)} strategies qualify as candidates"
          + (": " + ", ".join(f"#{c.strategy_id} {c.spec.name}" for c in chosen) if chosen else "."))
    print(f"Report: {path}")
    return 0


def cmd_improve(args, registry: Registry) -> int:
    llm = _agents(args.agents, args.effort)
    store, catalog = _stores()
    book = StrategyBook(db_path())
    try:
        costs = FxCosts(spread_bps=args.spread_bps, commission_bps_per_side=args.commission_bps, slippage_bps_per_side=args.slippage_bps)
        result = run_improvement(args.id, args.iterations, args.per_iteration, store, catalog, book, Settings(), costs=costs, llm=llm,
                                 revalidate_best=not args.no_revalidate)
    finally:
        catalog.close()
        book.close()
    path = save_improvement_report(result)
    print(f"\nReport: {path}")
    return 0


def _print_pipeline(status: list[dict]) -> None:
    marks = {"passed": "PASS", "failed": "FAIL", "running": "RUNNING", "pending": "next", "blocked": "-"}
    for entry in status:
        print(f"  {entry['title']:<20} {marks[entry['state']]:<8} {entry['summary']}")
        for gate in (entry["result"] or {}).get("gates", []) if entry["state"] == "failed" else []:
            if not gate["passed"]:
                print(f"      FAIL {gate['name'].replace('_', ' ')}: {gate['value']} (needs {gate['needed']}) {gate['detail']}")


def cmd_deploy(args, registry: Registry) -> int:
    store, catalog = _stores()
    book, dbook = StrategyBook(db_path()), deploy.DeploymentBook(db_path())
    settings = Settings()
    costs = FxCosts()
    try:
        if args.action == "check":
            print(f"Deployment pipeline for #{args.id} {book.get(args.id)['name']}")
            status = deploy.check_pipeline(args.id, store, catalog, book, dbook, settings, costs, log=lambda _: None)
            _print_pipeline(status)
            reached = next((e for e in status if e["state"] != "passed"), None)
            print("\nEvery validation stage passed." if reached and reached["stage"] == "paper_trading" else
                  f"\nStopped at {reached['title']}. A strategy must earn each stage in order." if reached else "")
        elif args.action == "status":
            if args.id is not None:
                print(f"Deployment pipeline for #{args.id} {book.get(args.id)['name']}")
                _print_pipeline(deploy.pipeline_status(args.id, book, dbook, settings))
            else:
                runs = dbook.deployments()
                if not runs:
                    print("No deployments. A strategy reaches paper trading after 'autotrader deploy check ID' passes stages 01 to 04.")
                for run in runs:
                    fills = dbook.executions(run["id"])
                    equity = fills[-1]["equity_after"] if fills else 1.0
                    print(f"#{run['id']} {run['mode']:<5} {run['status']:<8} strategy #{run['strategy_id']} {book.get(run['strategy_id'])['name']}: {len(fills)} trades, "
                          f"net {equity - 1:+.2%}, last bar {str(run['last_bar_ts'] or 'never stepped')[:16]}" + (f" [{run['status_reason']}]" if run["status_reason"] else ""))
                if kill_switch_path().exists():
                    print(f"KILL SWITCH IS ON: no orders are sent until {kill_switch_path()} is removed.")
        elif args.action == "broker":
            from .oanda import OandaPractice
            client = OandaPractice()
            account, quote = client.account(), client.price(args.symbol)
            print("Connected to OANDA's practice server (virtual money). This check only reads; it places no orders.")
            print(f"  account {account.get('alias') or account['id']}: value {account['nav']:,.2f} {account['currency']}, {account['open_trades']} open trades")
            print(f"  {args.symbol.upper()}: bid {quote['bid']}, ask {quote['ask']}, spread {(quote['ask'] - quote['bid']) / quote['bid'] * 1e4:.2f} bps, "
                  f"{'tradeable' if quote['tradeable'] else 'NOT tradeable right now'}")
            print(f"  open position in {args.symbol.upper()}: {client.position(args.symbol):+,.0f} units")
            base, counter = args.symbol.upper()[:3], args.symbol.upper()[3:6]
            if account["currency"] not in (base, counter):
                print(f"  NOTE: the account is in {account['currency']}; orders in {args.symbol.upper()} need an account in {base} or {counter} and will be refused.")
        elif args.action == "paper":
            run = deploy.start_paper(args.id, args.by, store, catalog, book, dbook, settings, from_day=args.from_day, broker=args.broker)
            if args.broker != "simulated":
                print("Orders will be placed on the practice account (virtual money). The performance ledger stays simulated; the account's own statement shows the real fills.")
            print(f"Paper deployment #{run} started for #{args.id} by {args.by}" + (f", replaying from {args.from_day}" if args.from_day else ", from the latest bar") + ".")
            if args.from_day:
                print("Replayed history is shown for inspection but does not count toward stage 05: paper trading has to be earned on data that arrives from now on.")
            print(f"After each 'autotrader data update', run 'autotrader deploy step {run}'.")
        elif args.action == "step":
            runs = [args.id] if args.id is not None else [r["id"] for r in dbook.deployments() if r["status"] != "stopped"]
            if not runs:
                print("No deployments to step.")
            for run in runs:
                result = deploy.step(run, store, catalog, book, dbook, settings, costs)
                held = {1: "long", -1: "short", 0: "flat"}[result["position"]["direction"] or 0]
                print(f"#{run}: {result['filled']} new fills, {result['blocked']} signals not taken, equity {result['equity'] - 1:+.2%}, now {held}, data to {result['last_bar'][:16]}"
                      + (" (KILL SWITCH ON)" if result["kill_switch"] else ""))
                if result["order"] and "broker_position" in result["order"]:
                    print(f"   practice account: {result['order']['broker_position']:+,.0f} units held; {result['order']['status']}")
        elif args.action == "monitor":
            runs = [args.id] if args.id is not None else [r["id"] for r in dbook.deployments() if r["status"] != "stopped"]
            if not runs:
                print("No deployments to monitor.")
            for run in runs:
                report = review_deployment(run, store, catalog, book, dbook, settings, costs)
                perf = report["performance"]
                print(f"#{run} {report['strategy']} ({report['mode']}): {report['verdict'].upper().replace('_', ' ')}")
                if perf.get("trades"):
                    print(f"   performance: {perf['trades']} trades, net {perf['net_return']:+.2%}, drawdown {perf['max_drawdown']:.2%}, "
                          f"{perf['expectancy_bps']:+.2f} bps a trade (validation {perf['expected_expectancy_bps']})")
                    print(f"   execution: {report['execution']['average_cost_bps']} bps cost a trade (assumed {report['execution']['assumed_cost_bps']}); "
                          f"exposure: {report['exposure']['average_position_size']}x average, {report['exposure']['concentration']}")
                print(f"   market: volatility {report['regime'].get('volatility_now', '?')}, trend {report['regime'].get('trend_now', '?')}; "
                      f"data {report['health'].get('data_age_hours', '?')} hours old, quality {report['health']['data_quality']}")
                for alert in report["alerts"]:
                    print(f"   {alert['severity'].upper():<8} [{alert['kind']}] {alert['message']}")
                if report["diagnosis"]:
                    print(f"   Diagnosis (research ticket #{report['ticket']}):")
                    for cause in report["diagnosis"]["causes"]:
                        print(f"     {cause['cause']}: {cause['evidence']}")
                    for line in report["diagnosis"]["next_steps"]:
                        print(f"     -> {line}")
        elif args.action == "approve":
            evidence = deploy.approve_live(args.id, args.by, args.note, book, dbook, settings)
            print(f"Strategy #{args.id} approved for live execution by {args.by}. Evidence on record:")
            for stage, summary in evidence.items():
                print(f"  {deploy.STAGE_TITLES[stage]}: {summary}")
        elif args.action == "live":
            run = deploy.go_live(args.id, args.by, args.broker, store, catalog, book, dbook, settings)
            print(f"Live deployment #{run} started.")
        elif args.action == "log":
            for e in dbook.executions(args.id, status=None):
                if e["status"] == "filled":
                    print(f"{e['entry_time'][:16]} -> {e['exit_time'][:16]}  {'long ' if e['direction'] > 0 else 'short'} {e['size']:.2f}x  {e['entry_price']:.5f} -> {e['exit_price']:.5f}  "
                          f"{e['exit_reason']:<8} gross {e['gross_bps']:+7.2f}  cost {e['spread_bps'] + e['commission_bps'] + e['slippage_bps']:.2f}  net {e['net_bps']:+7.2f} bps")
                else:
                    print(f"{e['entry_time'][:16]}  NOT TAKEN: {e['exit_reason']}")
            for order in dbook.orders(args.id):
                print(f"order {order['bar_ts'][:16]}  {order['action']:<5} {'long ' if order['direction'] > 0 else 'short'} {order['status']}")
            for alert in dbook.alerts(args.id)[-10:]:
                print(f"alert {alert['created_at'][:16]} {alert['severity']:<8} [{alert['kind']}] {alert['message']}")
        elif args.action == "pause":
            deploy.pause(args.id, args.by, args.reason, dbook)
            print(f"Deployment #{args.id} paused by {args.by}.")
        elif args.action == "resume":
            deploy.resume(args.id, args.by, dbook)
            print(f"Deployment #{args.id} resumed by {args.by}. Signals missed while paused are not taken late.")
        elif args.action == "stop":
            deploy.stop(args.id, args.by, args.reason, dbook)
            print(f"Deployment #{args.id} stopped.")
    finally:
        catalog.close()
        book.close()
        dbook.close()
    return 0


def cmd_lessons(args, registry: Registry) -> int:
    book = StrategyBook(db_path())
    try:
        lessons = book.lessons(symbol=args.symbol.upper() if args.symbol else None)
    finally:
        book.close()
    if not lessons:
        print("No lessons yet. Run 'autotrader improve ID' on a backtest-ready strategy.")
    for lesson in lessons:
        detail = lesson["detail"]
        print(f"#{lesson['strategy_id']:<3} from #{lesson['parent_id']:<3} {lesson['symbol']:<7} {AREAS.get(lesson['area'], lesson['area']):<17} "
              f"{lesson['outcome']:<15} {detail.get('change_bps', 0):+6.2f} bps  {detail.get('change', '')}")
        if args.verbose:
            print(f"      discovery: {lesson['discovery']}\n      hypothesis: {lesson['hypothesis']}")
    return 0


def cmd_strategies(args, registry: Registry) -> int:
    book = StrategyBook(db_path())
    try:
        if args.id is None:
            items = book.all()
            if not items:
                print("No strategies yet. Write one with: autotrader develop EURUSD --hypothesis \"...\"")
            for item in items:
                state = STATUS_LABELS.get(item["status"], item["status"]).lower()
                tested = item["evaluation"]
                result = (f"net {tested['metrics']['net_return']:+7.2%}  rank {tested['rank']}/{tested['of']}" if tested
                          else f"{item['review']['trades']:>5} review trades")
                print(f"#{item['id']:<3} {state:<14} {item['symbol']:<7} {item['timeframe']:<3} {item['family'].replace('_', ' '):<15} {result:<24} {item['name']}")
            return 0
        item = book.get(args.id)
    finally:
        book.close()
    if args.code:
        if not item["code_path"] or not Path(item["code_path"]).is_file():
            raise RuntimeError(f"strategy {args.id} has no code file: it was rejected before becoming backtest-ready")
        print(Path(item["code_path"]).read_text(), end="")
    else:
        print("\n".join(strategy_card(item["spec"], item["status"], item["review"], item["assumptions"], item["id"], item["code_path"])))
        if item["assumptions"]:
            print("### Assumptions\n\n" + "\n".join(f"- {a}" for a in item["assumptions"]))
    return 0


def cmd_study(args, registry: Registry) -> int:
    llm = _agents(args.agents, args.effort)
    store, catalog = _stores()
    try:
        print(f"Question: {args.question}\n")
        result = run_study(args.question, args.symbol, args.timeframe, store, catalog, Settings(), llm=llm)
    finally:
        catalog.close()
    path = save_study_report(result)
    print(f"\nStudy report: {path}")
    return 0


def cmd_research(args, registry: Registry) -> int:
    dataset = _dataset(args)
    settings = _settings(dataset)
    data = _load(dataset)
    _quality_gate(data)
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


def cmd_ui(args, registry: Registry) -> int:
    from .webapp import serve                                # imported here so other commands start as fast as before

    registry.close()                                         # the dashboard opens the database itself, per request
    return serve(args.port, open_browser=not args.no_open)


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

    p = sub.add_parser("data", help="the market data pipeline")
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("ingest", help="download, clean, validate and store a series")
    a.add_argument("symbols", nargs="+", help="for example EURUSD GBPUSD")
    a.add_argument("--source", choices=["dukascopy", "csv", "synthetic_fx"], default="dukascopy")
    a.add_argument("--start", default="2022-01-01")
    a.add_argument("--end", default=None, help="default: yesterday")
    a.add_argument("--csv-folder", default=None, help="for --source csv: folder holding SYMBOL.csv files")
    a.add_argument("--timeframe", default="1m", help="for --source csv: the bar size of the files")
    actions.add_parser("update", help="bring every held series up to yesterday (safe to schedule)")
    actions.add_parser("status", help="list held series and their quality verdicts")
    a = actions.add_parser("quality", help="show the cleaning log and validation checks for one series")
    a.add_argument("symbol")
    a = actions.add_parser("fetch", help="download the daily ETF universe used by 'research'")
    add_dataset(a)
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("develop", help="turn a trading hypothesis into a backtest-ready strategy")
    p.add_argument("symbol")
    p.add_argument("--hypothesis", required=True, help="the idea, in a sentence")
    p.add_argument("--timeframe", default="15m", choices=["5m", "15m", "30m", "1h"])
    p.add_argument("--family", default=None, choices=["trend_following", "breakout", "mean_reversion", "momentum"], help="force a strategy family")
    p.add_argument("--agents", choices=["auto", "claude", "rules"], default="auto", help="who formalises and reviews: Claude or the rule-based stand-ins")
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="high")
    p.set_defaults(func=cmd_develop)

    p = sub.add_parser("backtest", help="backtest rule strategies, rank them and diagnose the results")
    p.add_argument("ids", type=int, nargs="*", help="strategy ids (default: every strategy that passed review)")
    p.add_argument("--symbol", default=None, help="with no ids: only this symbol's strategies")
    p.add_argument("--vary", action="store_true", help="also test variations of each strategy (filters, exits, stops)")
    p.add_argument("--spread-bps", type=float, default=FxCosts().spread_bps, help="spread paid once per round trip")
    p.add_argument("--commission-bps", type=float, default=FxCosts().commission_bps_per_side, help="commission per side")
    p.add_argument("--slippage-bps", type=float, default=FxCosts().slippage_bps_per_side, help="slippage per side")
    p.add_argument("--agents", choices=["auto", "claude", "rules"], default="auto", help="who interprets the results: Claude or the rule-based stand-in")
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="high")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("improve", help="run the improvement loop on a strategy: evaluate, change, retest, revalidate")
    p.add_argument("id", type=int, help="any strategy in the line to improve")
    p.add_argument("--iterations", type=int, default=3, help="rounds of improvement")
    p.add_argument("--per-iteration", type=int, default=3, help="new versions tested each round")
    p.add_argument("--no-revalidate", action="store_true", help="stop before the one look at unseen data")
    p.add_argument("--spread-bps", type=float, default=FxCosts().spread_bps)
    p.add_argument("--commission-bps", type=float, default=FxCosts().commission_bps_per_side)
    p.add_argument("--slippage-bps", type=float, default=FxCosts().slippage_bps_per_side)
    p.add_argument("--agents", choices=["auto", "claude", "rules"], default="auto", help="who proposes the changes: Claude or the rule-based stand-in")
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="high")
    p.set_defaults(func=cmd_improve)

    p = sub.add_parser("deploy", help="the staged path from backtest to controlled execution for rule strategies")
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("check", help="run stages 01 to 04: backtest, out-of-sample, walk-forward, Monte Carlo")
    a.add_argument("id", type=int, help="strategy id")
    a = actions.add_parser("status", help="where a strategy stands in the pipeline, or list deployments")
    a.add_argument("id", type=int, nargs="?", default=None, help="strategy id")
    a = actions.add_parser("paper", help="05: start paper trading a strategy that passed stages 01 to 04")
    a.add_argument("id", type=int, help="strategy id")
    a.add_argument("--by", required=True, help="your name")
    a.add_argument("--from-day", default=None, help="replay from this date instead of starting at the latest bar")
    a.add_argument("--broker", default="simulated", choices=["simulated", "oanda_practice"], help="where paper orders go: the built-in simulation or your OANDA practice account")
    a = actions.add_parser("broker", help="read-only check of the OANDA practice connection (places no orders)")
    a.add_argument("--symbol", default="EURUSD")
    a = actions.add_parser("step", help="process the bars that have arrived since the last step")
    a.add_argument("id", type=int, nargs="?", default=None, help="deployment id (default: all)")
    a = actions.add_parser("monitor", help="alerts, regime changes and system health; pauses and diagnoses a degraded deployment")
    a.add_argument("id", type=int, nargs="?", default=None, help="deployment id (default: all)")
    a = actions.add_parser("approve", help="06: the human approval gate for live execution")
    a.add_argument("id", type=int, help="strategy id")
    a.add_argument("--by", required=True, help="your name; recorded with the approval")
    a.add_argument("--note", default=None)
    a = actions.add_parser("live", help="07: start controlled live execution (needs approval and a live broker adapter)")
    a.add_argument("id", type=int, help="strategy id")
    a.add_argument("--by", required=True)
    a.add_argument("--broker", default="none", help="name of an installed live broker adapter")
    a = actions.add_parser("log", help="execution log and recent alerts for a deployment")
    a.add_argument("id", type=int, help="deployment id")
    for name, text in (("pause", "stop taking new trades"), ("resume", "put a paused deployment back in service"), ("stop", "end a deployment for good")):
        a = actions.add_parser(name, help=text)
        a.add_argument("id", type=int, help="deployment id")
        a.add_argument("--by", required=True)
        if name != "resume":
            a.add_argument("--reason", default="operator decision")
    p.set_defaults(func=cmd_deploy)

    p = sub.add_parser("lessons", help="what each change to a strategy taught")
    p.add_argument("--symbol", default=None)
    p.add_argument("--verbose", action="store_true", help="show the discovery and hypothesis behind each change")
    p.set_defaults(func=cmd_lessons)

    p = sub.add_parser("strategies", help="list formal strategies, or show one by id")
    p.add_argument("id", type=int, nargs="?", default=None)
    p.add_argument("--code", action="store_true", help="print the strategy's Python module")
    p.set_defaults(func=cmd_strategies)

    p = sub.add_parser("study", help="investigate a market question on a held series")
    p.add_argument("symbol")
    p.add_argument("--question", default="How does this market behave: trends, volatility, sessions, momentum, breakouts and regime changes?")
    p.add_argument("--timeframe", default="15m", choices=["5m", "15m", "30m", "1h"])
    p.add_argument("--agents", choices=["auto", "claude", "rules"], default="auto", help="who plans and interprets: Claude or the rule-based stand-ins")
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="high")
    p.set_defaults(func=cmd_study)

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

    p = sub.add_parser("ui", help="open the dashboard in your browser (this computer only)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="start the dashboard without opening a browser window")
    p.set_defaults(func=cmd_ui)
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    registry = Registry(db_path())
    try:
        return args.func(args, registry)
    except (paper.DeploymentError, deploy.DeploymentBlocked, KeyError, ValueError, RuntimeError, FileNotFoundError) as error:   # OandaError is a RuntimeError
        message = error.args[0] if isinstance(error, KeyError) and error.args else error
        print(f"error: {message}", file=sys.stderr)
        return 1
    finally:
        registry.close()


if __name__ == "__main__":
    sys.exit(main())
