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

## The market data pipeline

Bad data creates misleading strategies, so data quality is established before any research runs.

| Stage | What happens |
| --- | --- |
| Sources | Dukascopy one-minute FX candles, your own CSV files, Yahoo Finance daily bars, and generated data for offline use |
| Ingestion | Parallel download with a raw-file cache, so a day is fetched once and an interrupted run resumes; `data update` is safe to schedule |
| Storage | Cleaned bars in Parquet (one file per symbol, timeframe and year) with a catalog in SQLite |
| Cleaning | Timestamps to a UTC grid, duplicates, impossible prices, inconsistent highs and lows, closed-market bars, bad ticks, short gaps |
| Validation | Price integrity, timestamps, coverage, gaps, outliers and activity, each pass, warn or fail with its evidence |
| Research dataset | Bars at the working timeframe with session labels, volatility and trend regimes, and thin days marked |

Every cleaning step counts what it changed, and the counts are stored with the series. The only prices the
pipeline ever invents are flat candles across gaps of five bars or fewer, and those are flagged. A reverting
spike is removed as a bad tick only when it printed on thin volume; a spike on heavy volume is a news release
and is kept.

A series whose validation fails cannot be researched: `autotrader study` and `autotrader research` both stop
with the reason.

### Investigating a market

`autotrader study` answers a question about a held series. The lead orchestrator picks from six studies (trend,
volatility, session behaviour, momentum, breakouts, regime changes), the studies run on the training days only,
and the market analyst answers the question from the results:

```bash
.venv/bin/autotrader data ingest EURUSD --start 2019-01-01
```

```bash
.venv/bin/autotrader study EURUSD --question "Do London-session breakouts behave differently in high-volatility and low-volatility periods?"
```

The report gives the answer first, then the data quality evidence, findings, tables with sample sizes and
t-statistics, hypotheses worth testing, and reasons for caution. Studies describe past behaviour; they are not
backtests. The last 25% of days are split off before any study runs, so a strategy built on a finding can still
be tested on data nobody has looked at.

## From hypothesis to strategy

A trading idea in a sentence is not testable. `autotrader develop` turns it into precise, reproducible rules
and proves the code does what the rules say, in six stages:

| Stage | What happens |
| --- | --- |
| 01 Trading hypothesis | The idea as given, and the validated data it will be developed on |
| 02 Formal strategy rules | The strategy researcher writes a rule spec; every choice the sentence left open is listed as an assumption |
| 03 Entry, exit and risk conditions | The rules are held to hard limits: a stop on every trade, risk per trade, leverage, a way out other than the stop |
| 04 Python implementation | The coding agent compiles the rules to a standalone module |
| 05 Code review and tests | The code is read, then run on the training data and its trades checked against every promise the rules make; a reviewer judges whether the rules test the hypothesis |
| 06 Backtest-ready strategy | Stored with its code, assumptions and review, or rejected with the reason |

```bash
.venv/bin/autotrader develop EURUSD --hypothesis "EURUSD breakouts above the London-session high may behave differently depending on volatility."
```

That example becomes two strategies, identical except that one trades only on high-volatility days and the
other only on low ones, so the comparison between them is the test.

Four strategy families are built in, each in its standard construction: trend following (EMA 50/200 with ADX),
breakout (the high and low of a session range), mean reversion (Bollinger Bands with RSI) and momentum (price
strength measured in ATRs). A rule spec is a single instrument, long and/or short, on 5-minute to 1-hour bars,
with an entry window in London time, an optional volatility-regime filter, a stop, and optional target, time
exit and bar limit.

The tests in stage 05 include: trades already closed do not change when later data is removed (no look-ahead,
checked at five cut-off points), the generated module takes exactly the same trades as the engine, every entry
falls inside its window, every trade has a stop on the losing side, and nothing outlives its time exit. The
generated module embeds a verbatim copy of the indicator and trade-logic code the system itself runs.

Stage 05 reports how many trades the strategy took, never whether they made money. Profit is the backtest's
question, and only backtest-ready strategies get to ask it.

## Backtesting and evaluation

Every backtest-ready strategy goes through the same systematic experiments, and is selected on evidence and
robustness rather than on the highest historical return:

```bash
.venv/bin/autotrader backtest 4 --vary
```

| Step | What happens |
| --- | --- |
| Backtest | The strategy's reviewed trade logic is run over the training days and charged costs |
| 01 Compare variations | With `--vary`: volatility filters, a trend filter, wider and tighter stops, different targets, a trailing exit, each changing one thing |
| 02 Rank candidates | On net return, profit factor, drawdown, expectancy, significance, consistency and cost stress together |
| 03 Identify weak periods | Results split by volatility regime, session, trend, direction and year |
| 04 Detect overfitting | Each parameter moved about 20% either way; results in five consecutive stretches; a luck hurdle that rises with the number of strategies compared |
| 05 Recommend next experiments | From what the evidence shows, including dropping the idea |

The key metrics are net return, profit factor, maximum drawdown, expectancy per trade, trade count, and risk
exposure (position size, time in the market, volatility, and how concentrated the profit is).

A strategy is a **candidate** only if it passes every gate: at least 100 trades, positive expectancy after
costs, a t-statistic above the luck hurdle, profit factor of 1.1 or more, drawdown within 15%, positive
expectancy in most stretches of the history and at doubled costs, and an edge that survives nearby parameter
settings. The ranking orders everything else by how close it came, so rank 1 can be a strategy that does not
qualify, and the report says so. Thresholds are in `EvaluationConfig`.

A condition is called a weak period only if the strategy makes money in another condition of the same kind. A
strategy that loses in every regime has no weak period; it has no edge, and no filter is recommended for it.

Costs default to 1.6 basis points a round trip (0.8 spread, 0.3 commission and 0.1 slippage per side), which is
on the expensive side for a major pair; change them with `--spread-bps`, `--commission-bps` and
`--slippage-bps`. Everything runs on the training days; the held-back days stay untouched for validation.

The engine is this project's own: the event-driven trade logic each strategy was reviewed against, with costs
and accounting on top. vectorbt and LEAN are not used. Their fill rules differ from the reviewed ones, so their
numbers would not reconcile with the strategy code, and LEAN needs its own runtime.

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
| Get FX data | `autotrader data ingest EURUSD --start 2019-01-01`, then `data status`, `data quality EURUSD`, `data update` |
| Ask about a market | `autotrader study EURUSD --question "..."` |
| Turn an idea into a strategy | `autotrader develop EURUSD --hypothesis "..."`, then `strategies`, `strategies 1`, `strategies 1 --code` |
| Backtest and rank strategies | `autotrader backtest 1 2 3` (add `--vary` to test variations; no ids means every reviewed strategy) |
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
- Rule strategies are backtested on the training days only. Out-of-sample validation on the held-back days is
  not built for them yet, and paper trading still runs only the daily, long-only portfolio specs.
- Rule-strategy equity moves when a trade closes, so drawdown is the closed-trade drawdown and understates
  losses that were open in between.
- In a rule strategy, a bar whose range covers both stop and target is counted as a stop, positions are sized
  with no leverage by default, and prices are one side of the quote, so spread is not yet in the fills.
- The rule-based stand-in for the strategy researcher matches keywords. It writes down what it assumed, but it
  cannot read nuance; the Claude researcher is the intended author.
- Dukascopy candles are one side of the quote (bid by default), so the spread is not in the prices and study
  costs are an assumption. The feed throttles; a long history takes a few minutes and resumes if interrupted.
- Storage is Parquet plus SQLite. PostgreSQL is not used: there is no database server to run for one user.
- Sessions and regimes are defined for FX. No event calendar is loaded, so studies do not split around news.
- Daily ETF prices come from Yahoo Finance (adjusted for splits and dividends). It is free and unofficial; check anything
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
| `sources.py`, `pipeline.py` | Data sources and the ingest pipeline |
| `clean.py`, `quality.py`, `calendars.py` | Cleaning, validation checks, market calendars |
| `store.py` | Parquet storage and the catalog |
| `dataset.py` | Research dataset: features, sessions, regimes |
| `rulespec.py`, `families.py` | Formal rules for one instrument, and the four strategy families |
| `rule_runtime.py`, `rule_engine.py` | Indicators and trade logic; running a rule spec and compiling it to Python |
| `review.py`, `develop.py` | Code review and tests; the six-stage hypothesis-to-strategy pipeline |
| `rule_backtest.py`, `experiments.py` | Backtest with costs and key metrics; variations, ranking, weak periods, overfitting checks |
| `studies.py`, `study_desk.py` | Market studies and the investigation report |
| `data.py` | Daily universe for the strategy desk: providers, parquet cache |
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
ahead, that cleaning catches every planted data fault and leaves good data alone, that studies find nothing in
noise and do find a planted effect, that stops, targets and time exits fill at the right prices, that the review
catches a strategy which peeks at future bars, that ranking puts a well-evidenced strategy above a higher-returning
weak one, that nothing qualifies on noise while a planted edge does, that fills happen at the next open, that nothing is validated on random walks, that in-sample results
do not change when holdout prices change, that no agent is ever sent a holdout number, that generated Python
matches the engine, and that the approval gate cannot be skipped.
