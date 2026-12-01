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

## The improvement loop

`autotrader improve` closes the loop for rule strategies: it learns from a strategy's results and uses what it
finds to design the next experiment.

```bash
.venv/bin/autotrader improve 5 --iterations 3 --per-iteration 3
```

| Step | What happens |
| --- | --- |
| 01 Research | Each new version starts from one discovery in the results and one hypothesis about what to change |
| 02 Develop | The modified rules are reviewed and compiled like any strategy |
| 03 Test | A fresh backtest on the training days |
| 04 Evaluate | Gates, weak periods and parameter nudges; the result is compared with the version it came from and recorded as a lesson |
| 05 Improve | The best version so far becomes the starting point for the next round |
| 06 Revalidate | The best version that passes every in-sample gate is tested once on unseen data |

The loop can change five things: entry conditions (a confirmation such as ADX or recent momentum), exit logic
(no target, trailing stop), parameters (only when nudges in one direction help and the other hurt), market
filters (volatility regime, direction, session hours, trend) and risk settings (stop distance). Each proposal
changes one thing, so its comparison with the parent means something.

A filter chosen because the strategy lost there in-sample will look better in-sample whether or not it is real.
Three rules keep the loop from fooling itself:

- **Every version raises the bar.** The significance hurdle is set by the number of strategies ever tried on
  that market, so improving by trial and error makes passing harder, not easier.
- **One look at unseen data per line.** A strategy and everything derived from it get a single revalidation,
  on the best in-sample candidate. Pass or fail, that line is not improved against that data again.
- **Unseen results must stand on their own.** Revalidation needs at least 30 unseen trades, positive
  expectancy that is significant by itself (t of 1.645 or more), a profit factor of at least 1, and at least 40%
  of the in-sample expectancy.

Lessons persist (`autotrader lessons --verbose`). A change that did not help is not repeated on a descendant,
rules already on file are reused rather than duplicated, and the loop stops when it runs out of ideas. With
Claude as the researcher, the lessons and the evaluation are what it reads before proposing the next version.

## From research to live trading, with control

A rule strategy must earn its place in production one stage at a time. Each stage's evidence is stored, a
failed stage stops the strategy there, and nothing later can be started early.

| Stage | What it takes to pass | Command |
| --- | --- | --- |
| 01 Backtest | Every in-sample gate on the training days | `autotrader deploy check ID` |
| 02 Out-of-sample | The line's one look at unseen data | (same command) |
| 03 Walk-forward | At each step the best nearby setting is fitted on the past and traded on the next period; most periods profitable, and at least 40% of what fitting promised | (same command) |
| 04 Monte Carlo | Profitable in the worst 5% of resampled histories, drawdown within 20%, survives missed trades and extra slippage, and beats 90% of random-entry versions with the same exits | (same command) |
| 05 Paper trading | 20 business days and 20 trades of simulated execution on data arriving after the start, without being paused for cause | `deploy paper ID --by NAME`, then `deploy step` after each `data update` |
| 06 Human approval | A named person approves these exact rules with the evidence listed | `deploy approve ID --by NAME` |
| 07 Live execution | Approval, the kill switch off, and an installed live broker adapter | `deploy live ID --by NAME --broker NAME` |

**Nothing in this repository can place a real-money order.** There are two paper brokers: the built-in
simulation, and an OANDA practice account (real orders, virtual money). Neither is a live broker, so asking to
go live reports that no live adapter is installed. A live adapter is a separate, deliberate step.

### Paper trading on an OANDA practice account

Stage 05 can send its orders to your OANDA practice account, so fills, spreads and rejections are the broker's
rather than assumed.

1. Open a practice account at OANDA and create a personal access token for it.
2. Put `OANDA_API_TOKEN` and `OANDA_ACCOUNT_ID` in `.env` (see `.env.example`). The account should be in USD or
   EUR to trade EURUSD.
3. Check the connection. This only reads; it places no orders:

```bash
.venv/bin/autotrader deploy broker
```

4. Start a deployment for a strategy that has passed stages 01 to 04:

```bash
.venv/bin/autotrader deploy paper 1 --by "Your Name" --broker oanda_practice
```

5. Run `autotrader deploy step` just after each bar closes. For 15-minute bars, a schedule at minutes 1, 16, 31
   and 46 works; a signal more than a quarter of a bar old is not sent.

How it behaves:

- **Practice only.** The adapter's host is fixed to OANDA's practice server, and a live-account token does not
  authenticate there.
- **The account is made to match the strategy.** Each step works out the strategy's position on stored bars
  topped up with OANDA's latest completed candles. A position the strategy no longer holds is closed; a new one
  is opened only on an entry signal from the bar that has just closed, with its stop and target attached.
- **One order per bar and action.** Stepping twice sends nothing twice. A failed order is recorded and not
  retried for that bar.
- **Risk controls apply.** The kill switch stops every order; a paused deployment opens nothing but may still
  close; an entry over the leverage limit is not sent.
- **Two records.** The performance ledger, gates and monitoring stay on the simulated trades, so stage 05 means
  the same thing on either broker. `deploy log` and `deploy monitor` add the practice orders, failures and
  entry slippage; OANDA's own statement is the record of actual fills.

Trailing-stop strategies are not supported on the practice account yet.

Approval is tied to the exact rules approved. A changed strategy is a different strategy and starts again at
stage 01. Replaying history with `deploy paper --from-day` is logged for inspection but does not count toward
stage 05, because a replay is another backtest.

### Monitoring

`autotrader deploy monitor` reads the execution log (fills, slippage, cost), performance (return, drawdown,
expectancy against validation) and exposure (position size, leverage, concentration), and reports:

- **Alerts** when a threshold is breached: expectancy two standard errors short, win rate down, drawdown at
  the level only 5% of resampled histories reached, costs 50% over the assumption, a position over the limit.
- **Market regime changes**: the volatility mix differs from validation, or the market is now in a condition
  the strategy lost in.
- **System health**: stale or failing market data, the kill switch, signals not taken.

Risk limits act on their own: a 2% loss in a day or a 10% drawdown pauses the deployment. A paused deployment
takes no new trades, and signals missed while paused are never taken late.

### When performance deteriorates

If expectancy falls three standard errors short of validation, or drawdown goes beyond what validation
allowed, the deployment is paused and the cause is diagnosed: a market change, execution costs, parameter
decay (a nearby setting did better since deployment), or nothing nameable, which is itself evidence the
backtest overstated the edge. A research ticket and a lesson are written, so `autotrader improve` starts from
what went wrong. The strategy's paper stage no longer counts as passed, and any new version must go through
every stage again, including a new approval.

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

## The dashboard

```bash
.venv/bin/autotrader ui
```

That opens a page in your browser, served from your own computer, that shows what the command line shows and
has buttons for the same actions.

| Section | What you see | What you can do |
| --- | --- | --- |
| Overview | What is paper trading now, what needs you, data held, what is set up | Update market data |
| ETF paper trading | Each deployment's value, holdings, next targets, simulated trades and health; every strategy tested | Step, check health, approve, start, resume and stop; run research |
| Currency strategies | Every rule strategy and its result, deployments, alerts | Build a strategy from an idea, backtest, improve, study, run stages 01 to 04, start, pause and stop |
| Practice account | Your OANDA practice account: value, quotes, positions | Place a market order by hand, close a position |
| Reports | Every report the system has written | Read them |
| Activity | Actions started from the page | Read each one's output |

The switch at the top right is the kill switch. Setting it to Blocked takes one click; allowing orders again
asks first.

Every button runs the same `autotrader` command you could type, and shows its output. Decisions that record a
person's sign-off (approving, resuming, starting a deployment) ask for your name each time. Actions that use
Claude say so and ask before spending API credits.

**Placing orders.** The Practice account section sends real orders to your OANDA practice account, which holds
virtual money. An order needs a stop distance, is shown back to you before it is sent, and is refused if the kill
switch is on, if it is worth more than the account's value, or if an automated deployment is already trading
that pair. Orders placed by hand are logged in `var/manual-orders.jsonl`. There is no control for real money:
no live broker is installed, and the page has no way to reach one.

**Who can reach it.** The dashboard listens on `127.0.0.1` only, so other devices on your network cannot open
it. Each time it starts it creates a random token, hands it to the page, and refuses any request without it or
any request that arrives under another site's name. That stops another website open in your browser from
reading your data or pressing the buttons. It has no login, so anyone using your computer under your account
can use it: stop it with Ctrl+C when you are done.

## The loop, command by command

| Step | Command |
| --- | --- |
| Get FX data | `autotrader data ingest EURUSD --start 2019-01-01`, then `data status`, `data quality EURUSD`, `data update` |
| Ask about a market | `autotrader study EURUSD --question "..."` |
| Turn an idea into a strategy | `autotrader develop EURUSD --hypothesis "..."`, then `strategies`, `strategies 1`, `strategies 1 --code` |
| Backtest and rank strategies | `autotrader backtest 1 2 3` (add `--vary` to test variations; no ids means every reviewed strategy) |
| Improve a strategy from its results | `autotrader improve 5 --iterations 3`, then `autotrader lessons --verbose` |
| Take a rule strategy toward production | `autotrader deploy check 1`, `deploy paper 1 --by NAME`, `deploy step`, `deploy monitor`, `deploy approve 1 --by NAME`, `deploy status 1`, `deploy log 1` |
| Research (daily portfolio specs) | `autotrader research --objective "..." --iterations 3 --per-iteration 6` |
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
- **The dashboard** can only run a fixed list of actions, answers on this computer only, and has no control for
  real money.
- **Monitoring** pauses a paper strategy whose results fall well outside what its backtest implies.

## Known limits

- The backtest treats positions as rebalanced to target weight daily and ignores weight drift, so turnover is
  slightly understated. The paper ledger holds real share counts and skips trades under 0.5% of equity.
- After a drawdown halt, the backtest goes flat from the next day without modelling the overnight gap.
- There is no live broker adapter. Stage 07 refuses both paper brokers by design, and no real-money order can
  be sent from this code.
- The OANDA adapter has only been run against a stand-in for OANDA's API, built from their documentation. Its
  first run against a real practice account is its first real test: start with `deploy broker`.
- On the practice account the strategy's position and the account's can drift apart (a stop hit at the broker
  but not in the bars, or an entry that was not sent). The step reports this; it does not chase a missed entry.
- Paper fills are the strategy's own simulated trades with assumed costs added. They do not model partial
  fills, requotes, or a spread that widens at the open, so paper results flatter real execution.
- A paused deployment lets a trade that is already open run to its own exit; it does not flatten at once.
- After a deployment degrades, its line has already used its one look at unseen data. Improved versions can
  be developed and backtested, but they cannot be revalidated until there is new unseen data; that reopening
  is not automated yet.
- The daily portfolio specs and the rule strategies have separate paper-trading and approval commands
  (`paper`, `approve`, `monitor` for the first; `deploy ...` for the second).
- The rule-based improver stacks filters readily, which shrinks the trade count fast. The rising significance
  bar catches this, but it means the stand-in rarely produces a candidate from a strategy with no edge.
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
| `improve.py` | The improvement loop: discoveries, new versions, lessons, one look at unseen data |
| `robustness.py` | Walk-forward and Monte Carlo stages |
| `deployment.py` | The seven-stage pipeline, paper trading, execution log, approval gate, broker boundary |
| `oanda.py` | OANDA practice-account adapter: account, prices, candles, market orders with stop and target, closing a position |
| `rule_monitor.py` | Monitoring: alerts, regime changes, system health, degradation diagnosis |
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
| `webapp.py`, `dashboard.html` | The local dashboard: the page, the fixed list of actions, hand orders on the practice account |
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
weak one, that nothing qualifies on noise while a planted edge does, that an in-sample winner whose edge vanishes
fails on unseen data and its line is then closed, that no stage can be skipped, that the kill switch and a pause
block new trades without rewriting history, that going live is refused without approval and a live broker,
that a deteriorating deployment is paused, diagnosed and sent back to research, that fills happen at the next open, that nothing is validated on random walks, that in-sample results
do not change when holdout prices change, that no agent is ever sent a holdout number, that generated Python
matches the engine, and that the approval gate cannot be skipped.
