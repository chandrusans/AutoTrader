# AutoTrader

A self-improving trading research system. A research agent proposes strategies, the system backtests and
stress-tests them, a person approves the survivors, they trade on paper, and what happens on paper is fed back
to the agent as the starting point for the next round.

```
Research objective
      │
      ▼
 Research agent  ◄──────────────── feedback ────────────────┐
 (Claude Fable 5.2, or a no-LLM baseline)                    │
      │  strategy specs (JSON, never code)                   │
      ▼                                                      │
 Market data ─► Strategy engine ─► Backtest ─► Evaluation    │
                                      │                      │
                                 Risk engine                 │
      ▼                                                      │
 Validation gates  (in-sample checks, then one holdout look) │
      ▼                                                      │
 Human approval ─► Paper trading ─► Performance monitoring ──┘
```

## The research desk

Each `autotrader research` run is staffed like a small desk: one lead orchestrator, six specialists, one
objective.

| Role | What it does | Done by |
| --- | --- | --- |
| Lead Orchestrator | Turns the objective into a plan, says what the desk cannot do, reviews the work, sets the next experiments | Claude |
| Market Analyst | Trends, volatility and regimes across the universe | Calculation, interpreted by Claude |
| Strategy Researcher | Proposes hypotheses as strategy specs | Claude |
| Coding Agent | Compiles each spec into a standalone Python module | Compiler (no model) |
| Backtest Agent | Backtests and validates every spec | Engine (no model) |
| Quant Analyst | Statistics across the run, including how independent the survivors really are | Calculation, interpreted by Claude |
| Risk Reviewer | Drawdowns, regime dependence, concentration and other weaknesses | Calculation, interpreted by Claude |

The order of work is fixed in code; the agents decide what to say, not what runs. Every role that uses Claude
has a rule-based stand-in that writes a plainer version from the same numbers, so the desk works with no API key
and keeps going if a model call fails. The report records who did each part.

Each run ends in a **consolidated research report** (`autotrader report`) with six sections: research findings,
strategy specifications, Python code, backtest results, weaknesses and next experiments. The next experiments
are stored and handed to the lead when it plans the following run.

If the objective asks for something the desk cannot do, the plan says so at the top of the report instead of
quietly substituting. For example, "Research a EURUSD 15-minute breakout strategy" is run as breakout
strategies on daily bars over the loaded universe, with both gaps listed.

**This is research software, not financial advice.** It places no real orders: there is no live-broker code in
the repository, only a simulated paper ledger. A backtest that passes every gate can still lose money.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

```bash
.venv/bin/autotrader research
```

That downloads about 19 years of daily bars for 22 liquid ETFs, runs three research iterations and writes a
research report. Without an Anthropic key the desk is staffed by rule-based stand-ins. To put Claude in the
roles, copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`.

To try everything offline with generated data, add `--provider synthetic` to the commands.

## The loop, command by command

| Step | Command |
| --- | --- |
| Research | `autotrader research --objective "..." --iterations 3 --per-iteration 6` |
| Read the run's report | `autotrader report` (or `autotrader report 2` for run 2) |
| See what passed | `autotrader leaderboard` (add `--all` for rejections) |
| Read one strategy | `autotrader show 37` |
| See it as Python | `autotrader code 37` |
| Approve (a person, by name) | `autotrader approve 37 --by "Your Name" --note "why"` |
| Start paper trading | `autotrader paper deploy 37` |
| Advance paper trading | `autotrader paper step 1` (run after each market close) |
| Replay recent history first | `autotrader paper step 1 --start-date 2026-01-02` (first step only) |
| Check on it | `autotrader paper status`, `autotrader monitor` |
| Stop all paper orders | `autotrader kill-switch on` |

`autotrader monitor` writes its verdict to the registry, and the next `autotrader research` run shows it to the
research agent. That is the feedback arrow in the diagram.

## How a strategy is tested

A strategy is a small JSON spec: entry and exit conditions built from a fixed indicator library, an optional
cross-sectional ranking, an optional market-regime filter, and position limits. Long-only, daily bars, no
leverage. The agent can only fill in that spec, so nothing it writes is ever executed as code. The Python in the
report is compiled from the spec, and the tests check it produces the same portfolios as the engine.

Signals are computed at the close and filled at the next open, with 5 basis points of cost per unit of turnover.
The last 25% of the history is a holdout that the research loop does not see.

Each spec must pass these gates on the training period, in order:

1. **Screening**: Sharpe at least 0.5, drawdown at most 35%, at least 20 trades.
2. **Consistency**: positive Sharpe in at least 3 of 5 consecutive sub-periods.
3. **Robustness**: with every lookback window moved by up to 20%, most variants keep at least half the Sharpe.
4. **Cost stress**: still profitable with costs tripled.
5. **Bootstrap**: the 5% quantile of the block-bootstrapped Sharpe is above zero.
6. **Luck**: the Sharpe beats what the best of all strategies tried so far would show by chance (deflated
   Sharpe). The bar rises with every strategy tested, so brute-force search defeats itself.

Only then is the spec run once on the holdout, where it needs a Sharpe of at least 0.3 and a drawdown within
the limit. Two rules keep the loop from learning the holdout:

- The agents are told whether a strategy passed the holdout, never by how much. Holdout numbers appear only
  in the report, which is for you and is never fed back to them.
- A family gets one look. If a strategy fails the holdout, every strategy with the same indicators and
  operators (differing only in its numbers) is rejected without being shown the holdout again.

Thresholds live in `ValidationConfig` in [src/autotrader/config.py](src/autotrader/config.py).

## Safety rails

- **Human approval is required.** Only a validated strategy can be approved, approval records a name, and an
  unapproved strategy cannot be deployed.
- **Paper only.** Deployments run in an internal simulated ledger with the same fill timing as the backtest.
- **Risk limits** apply in backtests and on paper alike: 25% per position, no leverage, and a drawdown limit
  that flattens the book. On paper, a 6% one-day loss or a 25% drawdown pauses the deployment and closes its
  positions at the next open; a named person has to resume it.
- **Pre-trade checks** refuse orders that are too large, short, or over the exposure limit.
- **Kill switch**: `autotrader kill-switch on` blocks every paper order until it is turned off.
- **Monitoring** pauses a paper strategy whose results fall well outside what its backtest implies.

## Known limits

- The backtest treats positions as rebalanced to target weight daily and ignores weight drift, so turnover is
  slightly understated. The paper ledger holds real share counts and skips trades under 0.5% of equity.
- After a drawdown halt, the backtest goes flat from the next day without modelling the overnight gap.
- Prices come from Yahoo Finance (adjusted for splits and dividends). It is free and unofficial; check anything
  important against a second source.
- ETFs keep survivorship bias small. A universe of individual stocks would need delisted names to be honest.
- Each holdout look uses up some of the holdout's independence. `autotrader research` prints the running count.
- Daily bars and long-only. Intraday timeframes, short selling and leverage are not supported; intraday
  research would need an intraday data provider and cost model first.
- The risk reviewer's rule-based flags are deliberately blunt. They prompt a closer look; they do not certify
  that a strategy is safe.
- The Claude agents are covered by tests with a stand-in client. They have not yet been run against the live
  API from this repository.

## Layout

| Module | Role |
| --- | --- |
| `data.py` | Market data: providers, parquet cache |
| `spec.py`, `indicators.py`, `signals.py` | Strategy engine: the spec, indicators, target weights |
| `backtest.py`, `metrics.py` | Backtest engine and quant evaluation |
| `risk.py` | Risk engine: limits, circuit breaker, pre-trade checks |
| `validation.py` | The gates and the holdout |
| `desk.py`, `agents.py` | The research desk: lead orchestrator and specialists, with rule-based stand-ins |
| `analysis.py` | The specialists' tools: market brief, quant statistics, risk review |
| `codegen.py` | Coding agent: spec to Python |
| `report.py` | The consolidated research report |
| `proposers.py`, `claude_proposer.py` | Strategy researcher: baseline and Claude |
| `llm.py` | The one place that calls Claude: structured output, refusal fallback, error handling |
| `orchestrator.py` | The propose-and-test loop inside each run |
| `registry.py` | SQLite memory: experiments, approvals, paper ledger, monitoring |
| `paper.py`, `monitor.py` | Controlled deployment and performance monitoring |
| `cli.py` | The `autotrader` command |

Local state (data cache, database, reports, kill switch) lives in `var/`, which is not committed.

## Tests

```bash
.venv/bin/python -m pytest
```

The suite runs offline on generated data. It checks, among other things, that no indicator or signal looks
ahead, that fills happen at the next open, that nothing is validated on random walks, that in-sample results
do not change when holdout prices change, that no agent is ever sent a holdout number, that generated Python
matches the engine, and that the approval gate cannot be skipped.
