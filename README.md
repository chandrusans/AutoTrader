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

**This is research software, not financial advice.** It places no real orders: there is no live-broker code in
the repository, only a simulated paper ledger. A backtest that passes every gate can still lose money.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

```bash
.venv/bin/autotrader research
```

That downloads about 19 years of daily bars for 22 liquid ETFs, runs three research iterations and prints
which strategies passed. Without an Anthropic key it uses the built-in baseline proposer. To put Claude in
charge of the research, copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`.

To try everything offline with generated data, add `--provider synthetic` to the commands.

## The loop, command by command

| Step | Command |
| --- | --- |
| Research | `autotrader research --objective "..." --iterations 3 --per-iteration 6` |
| See what passed | `autotrader leaderboard` (add `--all` for rejections) |
| Read one report | `autotrader show 37` |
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
leverage. The agent can only fill in that spec, so nothing it writes is ever executed as code.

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

- The agent is told whether a strategy passed the holdout, never by how much.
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
- The Claude proposer is covered by tests with a stand-in client. It has not yet been run against the live API
  from this repository.

## Layout

| Module | Role |
| --- | --- |
| `data.py` | Market data: providers, parquet cache |
| `spec.py`, `indicators.py`, `signals.py` | Strategy engine: the spec, indicators, target weights |
| `backtest.py`, `metrics.py` | Backtest engine and quant evaluation |
| `risk.py` | Risk engine: limits, circuit breaker, pre-trade checks |
| `validation.py` | The gates and the holdout |
| `proposers.py`, `claude_proposer.py` | Research agents: baseline and Claude |
| `orchestrator.py` | The research loop |
| `registry.py` | SQLite memory: experiments, approvals, paper ledger, monitoring |
| `paper.py`, `monitor.py` | Controlled deployment and performance monitoring |
| `cli.py` | The `autotrader` command |

Local state (data cache, database, kill switch) lives in `var/`, which is not committed.

## Tests

```bash
.venv/bin/python -m pytest
```

The suite runs offline on generated data. It checks, among other things, that no indicator or signal looks
ahead, that fills happen at the next open, that nothing is validated on random walks, that in-sample results
do not change when holdout prices change, and that the approval gate cannot be skipped.
