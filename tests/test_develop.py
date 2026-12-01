"""From hypothesis to backtest-ready strategy: rules, runtime, families, compiler, review, pipeline."""

import ast
import inspect
import json
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from autotrader import agents as roles
from autotrader import review as review_module
from autotrader import rule_runtime as rt
from autotrader.calendars import FxCalendar
from autotrader.clean import clean_bars
from autotrader.cli import main
from autotrader.config import RuleRiskLimits, Settings
from autotrader.dataset import build_dataset
from autotrader.develop import StrategyBook, develop, render_develop_report, save_develop_report
from autotrader.families import TEMPLATES, formalize_by_rules
from autotrader.llm import StructuredLLM
from autotrader.quality import validate_bars
from autotrader.review import check_risk_conditions, check_strategy, review_code
from autotrader.rule_engine import render_rules, run_rules, signals
from autotrader.rulespec import RuleSpec, clock, describe_rules
from autotrader.sources import SourceError, SyntheticFxSource
from autotrader.store import BarStore, Catalog
from tests.test_research import FakeStream

EXAMPLE = "EURUSD breakouts above the London-session high may behave differently depending on volatility."
LIMITS = RuleRiskLimits()


@pytest.fixture(scope="module")
def fx_bars():
    return clean_bars(SyntheticFxSource(seed=5).fetch("EURUSD", date(2021, 1, 4), date(2022, 6, 30)), "1m", FxCalendar())[0]


@pytest.fixture(scope="module")
def fx(fx_bars):
    return build_dataset(fx_bars, "EURUSD", "15m")


@pytest.fixture
def desk(tmp_path, fx_bars):
    store, catalog, book = BarStore(tmp_path / "store"), Catalog(tmp_path / "db.sqlite"), StrategyBook(tmp_path / "db.sqlite")
    store.write("EURUSD", "1m", fx_bars)
    catalog.record("EURUSD", "1m", "synthetic_fx", "fx", fx_bars, validate_bars(fx_bars, "1m", FxCalendar(), "EURUSD"), clean_bars(fx_bars, "1m", FxCalendar())[1])
    yield store, catalog, book
    catalog.close()
    book.close()


def spec_of(**overrides) -> RuleSpec:
    base = TEMPLATES["breakout"]("EURUSD", "15m")
    base.update(overrides)
    return RuleSpec.model_validate(base)


def session(closes, highs=None, lows=None, opens=None, start="2024-06-12 08:00", **columns) -> pd.DataFrame:
    """Fifteen-minute bars on a midweek London morning (09:00 London is 08:00 UTC in June)."""
    closes = np.asarray(closes, dtype=float)
    index = pd.date_range(start, periods=len(closes), freq="15min", tz="UTC", name="ts")
    opens = np.concatenate([[closes[0]], closes[:-1]]) if opens is None else np.asarray(opens, dtype=float)
    highs = np.maximum(opens, closes) if highs is None else np.asarray(highs, dtype=float)
    lows = np.minimum(opens, closes) if lows is None else np.asarray(lows, dtype=float)
    frame = pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=index)
    for name, values in columns.items():
        frame[name] = values
    return rt.prepare(frame)


def params(**overrides) -> dict:
    base = {"direction": "both", "entry_start": 0, "entry_end": 1440, "range_start": None, "range_end": None, "vol_regime": "any",
            "stop_type": "percent", "stop_value": 0.01, "target_type": None, "target_value": None, "time_exit": None, "max_bars": None,
            "max_trades_per_day": 5, "risk_per_trade": 0.005, "max_leverage": 1.0, "atr_window": 2}
    base.update(overrides)
    return base


def trade(bars, long_at=(), short_at=(), long_exit_at=(), short_exit_at=(), **overrides) -> pd.DataFrame:
    flags = lambda positions: np.isin(np.arange(len(bars)), list(positions))
    return rt.simulate(bars, flags(long_at), flags(short_at), flags(long_exit_at), flags(short_exit_at), params(**overrides))


# ---- indicators ---------------------------------------------------------

def test_indicators_match_their_definitions(fx):
    close, high, low = fx.bars["close"], fx.bars["high"], fx.bars["low"]
    assert rt.sma(close, 10).iloc[100] == pytest.approx(close.iloc[91:101].mean())
    assert rt.roc(close, 5).iloc[100] == pytest.approx(close.iloc[100] / close.iloc[95] - 1)
    assert rt.highest(high, 20).iloc[100] == pytest.approx(high.iloc[80:100].max())           # excludes the current bar
    assert rt.lowest(low, 20).iloc[100] == pytest.approx(low.iloc[80:100].min())
    upper, mid, lower = rt.bb_upper(close, 20, 2.0), rt.bb_mid(close, 20), rt.bb_lower(close, 20, 2.0)
    assert (upper - mid).iloc[100] == pytest.approx((mid - lower).iloc[100]) == pytest.approx(2 * close.iloc[81:101].std())
    assert rt.rsi(close, 14).dropna().between(0, 100).all() and rt.adx(high, low, close, 14).dropna().between(0, 100).all()
    assert (rt.atr(high, low, close, 14).dropna() > 0).all()
    expected = (close.iloc[100] - close.iloc[88]) / rt.atr(high, low, close, 14).iloc[100]
    assert rt.move_atr(high, low, close, 12).iloc[100] == pytest.approx(expected)


def test_adx_reads_a_trend_as_stronger_than_noise():
    rng = np.random.default_rng(0)
    noise = pd.Series(100 + np.cumsum(rng.normal(0, 0.1, 600)))
    trend = pd.Series(100 + np.arange(600) * 0.1 + rng.normal(0, 0.02, 600))
    reading = lambda s: rt.adx(s + 0.05, s - 0.05, s, 14).iloc[-200:].mean()
    assert reading(trend) > 50 > reading(noise)


def test_reference_range_is_unknown_until_it_closes(fx):
    top, bottom = rt.reference_range(fx.bars, 0, 480)
    day = fx.bars[fx.bars["day"] == pd.Timestamp("2021-03-10")]
    early, late = day[day["minute"] < 480], day[day["minute"] >= 480]
    assert top.loc[early.index].isna().all() and bottom.loc[early.index].isna().all()
    assert (top.loc[late.index] == early["high"].max()).all() and (bottom.loc[late.index] == early["low"].min()).all()


@pytest.mark.parametrize("name", ["sma", "ema", "rsi", "roc", "bb_mid", "atr", "adx", "highest", "lowest", "move_atr", "bb_upper", "range_high"])
def test_rule_indicators_do_not_look_ahead(fx, name):
    spec = spec_of(long_entry=[{"left": {"name": "close"}, "op": ">", "right": {"name": name, "window": 20, "value": 2.0 if name == "bb_upper" else 0.0}}])
    whole = signals(spec, fx.bars)[0]
    part = signals(spec, fx.bars.iloc[:6000])[0]
    assert part.equals(whole.iloc[:6000])


# ---- trade logic --------------------------------------------------------

def test_entry_is_at_the_next_open_and_the_stop_is_filled_at_its_price():
    bars = session(closes=[100, 100, 101, 101, 101], opens=[100, 100, 100.5, 101, 101], lows=[100, 100, 100.5, 99.0, 101])
    result = trade(bars, long_at=[1]).iloc[0]                                # signal at bar 1, filled at bar 2's open
    assert result["entry_time"] == bars.index[2] and result["entry_price"] == 100.5
    assert result["stop_price"] == pytest.approx(100.5 * 0.99) and result["exit_price"] == pytest.approx(100.5 * 0.99)
    assert result["exit_reason"] == "stop" and result["exit_time"] == bars.index[3]
    assert result["r_multiple"] == pytest.approx(-1.0) and result["risk_bps"] == pytest.approx(100.0)
    assert result["size"] == pytest.approx(0.5)                              # 0.5% risk over a 1% stop


def test_target_is_filled_at_its_price_and_the_stop_wins_a_tie():
    highs = [100, 100, 100, 103.0, 100]
    won = trade(session(closes=[100] * 5, highs=highs), long_at=[1], target_type="r", target_value=2.0).iloc[0]
    assert won["exit_reason"] == "target" and won["exit_price"] == pytest.approx(102.0) and won["r_multiple"] == pytest.approx(2.0)
    both = session(closes=[100] * 5, highs=highs, lows=[100, 100, 100, 98.0, 100])
    assert trade(both, long_at=[1], target_type="r", target_value=2.0).iloc[0]["exit_reason"] == "stop"


def test_a_gap_through_the_stop_is_filled_at_the_open_not_the_stop():
    bars = session(closes=[100, 100, 100, 97, 97], opens=[100, 100, 100, 97, 97])
    result = trade(bars, long_at=[1]).iloc[0]
    assert result["exit_reason"] == "stop" and result["exit_price"] == 97 and result["r_multiple"] == pytest.approx(-3.0)


def test_short_trades_mirror_long_ones():
    highs = [100, 100, 100, 101.5, 100]
    lost = trade(session(closes=[100] * 5, highs=highs), short_at=[1]).iloc[0]
    assert lost["direction"] == -1 and lost["stop_price"] == pytest.approx(101.0) and lost["exit_reason"] == "stop" and lost["r_multiple"] == pytest.approx(-1.0)
    won = trade(session(closes=[100] * 5, lows=[100, 100, 100, 97.0, 100]), short_at=[1], target_type="percent", target_value=0.02).iloc[0]
    assert won["exit_reason"] == "target" and won["exit_price"] == pytest.approx(98.0) and won["return_bps"] == pytest.approx(200.0)


def test_time_bar_limit_and_signal_exits_happen_at_the_open():
    bars = session(closes=[100, 100, 100.1, 100.2, 100.3, 100.4, 100.5, 100.6])          # 09:00 to 10:45 London
    timed = trade(bars, long_at=[0], time_exit=clock("10:00")).iloc[0]
    assert timed["exit_reason"] == "time" and timed["exit_time"] == bars.index[4] and timed["exit_price"] == bars["open"].iloc[4]
    limited = trade(bars, long_at=[0], max_bars=3).iloc[0]
    assert limited["exit_reason"] == "max_bars" and limited["bars_held"] == 3 and limited["exit_time"] == bars.index[4]
    signalled = trade(bars, long_at=[0], long_exit_at=[2]).iloc[0]
    assert signalled["exit_reason"] == "signal" and signalled["exit_time"] == bars.index[3]
    assert trade(bars, long_at=[0]).iloc[0]["exit_reason"] == "end_of_data"


def test_entry_filters_are_enforced():
    bars = session(closes=[100.0] * 12)
    assert len(trade(bars, long_at=[0, 3, 6, 9], max_bars=1, max_trades_per_day=2)) == 2
    assert len(trade(bars, long_at=[0], entry_start=clock("10:00"), entry_end=clock("11:00"))) == 0          # signal before the window
    assert len(trade(bars, long_at=[4], entry_start=clock("10:00"), entry_end=clock("11:00"), max_bars=1)) == 1
    assert len(trade(bars, long_at=[1], short_at=[1])) == 0                                                    # conflicting signals: stand aside
    assert len(trade(bars, long_at=[1], direction="short")) == 0
    assert len(trade(session(closes=[100.0] * 12, thin=True), long_at=[1])) == 0
    assert len(trade(session(closes=[100.0] * 12, vol_regime="low"), long_at=[1], vol_regime="high")) == 0
    assert len(trade(session(closes=[100.0] * 12, vol_regime="high"), long_at=[1], vol_regime="high")) == 1
    assert len(trade(bars, long_at=[1], time_exit=clock("09:30"))) == 0                                        # would be filled after the close-out time


def test_range_stop_sits_on_the_far_side_of_the_range():
    bars = session(closes=[100, 101, 100.5, 102, 102, 102, 102], lows=[100, 100, 100, 100.5, 102, 102, 102], start="2024-06-12 06:00")
    setup = dict(stop_type="range", range_start=clock("07:00"), range_end=clock("08:00"), max_bars=1)       # range: bars 0 to 3
    assert len(trade(bars, long_at=[3], **setup)) == 0                       # the range has not closed yet, so there is no stop to set
    result = trade(bars, long_at=[4], **setup).iloc[0]
    assert result["stop_price"] == pytest.approx(100.0) and result["risk_bps"] == pytest.approx(2.0 / 102 * 1e4)


def test_position_size_is_capped_by_leverage():
    bars = session(closes=[100.0] * 6)
    assert trade(bars, long_at=[1], stop_value=0.001, max_bars=1).iloc[0]["size"] == pytest.approx(1.0)       # 0.5% over 0.1% would be 5x
    assert trade(bars, long_at=[1], stop_value=0.001, max_bars=1, max_leverage=3.0).iloc[0]["size"] == pytest.approx(3.0)


# ---- formal rules -------------------------------------------------------

@pytest.mark.parametrize("bad", [
    {"long_entry": []},                                                                              # can go long but no long rule
    {"reference_range": None},                                                                       # range levels without a range
    {"entry_window": {"start": "07:00", "end": "12:00"}},                                            # window opens before the range closes
    {"entry_window": {"start": "12:00", "end": "08:00"}},
    {"risk": {"stop": {"type": "atr", "value": 0.0}}},                                               # no real stop
    {"risk": {"stop": {"type": "atr", "value": 2.0}, "time_exit": "07:30"}},                         # closes before it can open
    {"risk": {"stop": {"type": "atr", "value": 2.0}, "time_exit": "25:00"}},
    {"risk": {"stop": {"type": "atr", "value": 2.0}, "risk_per_trade": 0.5}},
    {"long_entry": [{"left": {"name": "close"}, "op": ">", "right": {"name": "bb_upper", "window": 20, "value": 0.0}}]},   # band with no width
    {"long_entry": [{"left": {"name": "close"}, "op": ">", "right": {"name": "vwap", "window": 20}}]},
    {"timeframe": "1d"},
    {"leverage": 10},
])
def test_incomplete_or_contradictory_rules_are_rejected(bad):
    with pytest.raises(ValidationError):
        spec_of(**bad)


def test_rules_are_stated_exactly():
    spec = spec_of(vol_regime="high")
    text = " ".join(describe_rules(spec))
    for phrase in ("EURUSD, 15m", "between 00:00 and 08:00 London time", "Go long when close > range_high", "Go short when close < range_low",
                   "high-volatility regime", "next bar's open", "2 x ATR(14)", "2 times the stop distance", "closed at 16:00", "0.50% of equity"):
        assert phrase in text
    assert spec.spec_hash() == spec_of(vol_regime="high", name="Another name").spec_hash() != spec_of(vol_regime="low").spec_hash()
    assert spec.params()["entry_start"] == 480 and spec.params()["time_exit"] == 960 and spec.params()["target_type"] == "r"


# ---- the four families --------------------------------------------------

def test_each_family_uses_the_construction_on_the_tin():
    used = lambda family: {o.name for o in RuleSpec.model_validate(TEMPLATES[family]("EURUSD", "15m")).operands()}
    assert {"ema", "adx"} <= used("trend_following")
    assert {"range_high", "range_low"} <= used("breakout")
    assert {"bb_upper", "bb_lower", "bb_mid", "rsi"} <= used("mean_reversion")
    assert "move_atr" in used("momentum")
    trend = RuleSpec.model_validate(TEMPLATES["trend_following"]("EURUSD", "15m"))
    assert {(o.name, o.window) for o in trend.operands()} >= {("ema", 50), ("ema", 200), ("adx", 14)}


def test_the_example_hypothesis_becomes_two_comparable_strategies():
    specs, assumptions = formalize_by_rules(EXAMPLE, "EURUSD", "15m")
    assert [s.vol_regime for s in specs] == ["high", "low"]
    high, low = specs
    assert high.family == "breakout" and high.direction == "long" and not high.short_entry
    assert (high.reference_range.start, high.reference_range.end, high.entry_window.start) == ("08:00", "13:00", "13:00")
    differences = {k for k in high.canonical() if high.canonical()[k] != low.canonical()[k]}
    assert differences == {"vol_regime"}                                     # identical in every other respect
    assert len(assumptions) >= 4 and any("London-session high" in a for a in assumptions) and any("long only" in a for a in assumptions)


def test_formalizer_covers_every_family_when_none_is_named():
    specs, assumptions = formalize_by_rules("Something about this market can be traded for profit.", "GBPUSD", "1h")
    assert [s.family for s in specs] == ["trend_following", "breakout", "mean_reversion", "momentum"]
    assert all(s.symbol == "GBPUSD" and s.timeframe == "1h" for s in specs) and "names no strategy family" in assumptions[0]
    forced, _ = formalize_by_rules("Fade overbought readings.", "EURUSD", "15m", family="momentum")
    assert [s.family for s in forced] == ["momentum"]
    reverting, _ = formalize_by_rules("Bollinger band extremes revert.", "EURUSD", "15m")
    assert [s.family for s in reverting] == ["mean_reversion"]


# ---- the compiler -------------------------------------------------------

ODD = {
    "name": "Everything at once", "family": "momentum", "symbol": "EURUSD", "timeframe": "15m", "direction": "both",
    "hypothesis": "Exercise every indicator, operator, stop and target the format allows.",
    "long_entry": [{"left": {"name": "close"}, "op": "crosses_above", "right": {"name": "bb_mid", "window": 20}},
                   {"left": {"name": "roc", "window": 8}, "op": ">", "right": {"name": "const", "value": 0.0}},
                   {"left": {"name": "adx", "window": 14}, "op": ">", "right": {"name": "const", "value": 15}}],
    "short_entry": [{"left": {"name": "close"}, "op": "crosses_below", "right": {"name": "sma", "window": 20}},
                    {"left": {"name": "const", "value": 0.0}, "op": ">", "right": {"name": "roc", "window": 8}}],
    "long_exit": [{"left": {"name": "rsi", "window": 7}, "op": "crosses_above", "right": {"name": "const", "value": 75}},
                  {"left": {"name": "low"}, "op": "<", "right": {"name": "lowest", "window": 30}}],
    "short_exit": [{"left": {"name": "high"}, "op": ">", "right": {"name": "highest", "window": 30}},
                   {"left": {"name": "atr", "window": 14}, "op": ">", "right": {"name": "atr", "window": 100}}],
    "entry_window": {"start": "09:00", "end": "18:00"}, "reference_range": {"start": "00:00", "end": "08:00"},
    "risk": {"stop": {"type": "range", "value": 0.0}, "target": {"type": "percent", "value": 0.003}, "max_bars": 24, "max_trades_per_day": 3},
}


def test_generated_module_takes_the_same_trades_as_the_engine(fx):
    specs = [RuleSpec.model_validate(template("EURUSD", "15m")) for template in TEMPLATES.values()]
    specs += [RuleSpec.model_validate(ODD), *formalize_by_rules(EXAMPLE, "EURUSD", "15m")[0], spec_of(risk={"stop": {"type": "percent", "value": 0.002}, "time_exit": "15:00"})]
    for spec in specs:
        expected = run_rules(spec, fx)
        produced = review_module.run_generated(render_rules(spec), fx.bars)
        assert len(expected) > 20, spec.name
        pd.testing.assert_frame_equal(produced, expected)


def test_generated_module_carries_the_runtime_verbatim_and_nothing_else(fx):
    source = render_rules(spec_of())
    assert inspect.getsource(rt.simulate) in source and inspect.getsource(rt.adx) in source
    tree = ast.parse(source)
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert imported == {"numpy", "pandas"} and "autotrader" not in source.replace("Generated by AutoTrader", "")
    assert [n.name for n in tree.body if isinstance(n, ast.FunctionDef)][-2:] == ["signals", "run"]
    bare = fx.bars[["open", "high", "low", "close"]].iloc[:5000]                 # a plain OHLC frame also works
    assert len(review_module.run_generated(source, bare)) > 0


def test_strategy_text_cannot_inject_code():
    hostile = spec_of(name="x\nimport os", hypothesis='Looks fine.\n"""\nimport os; os.system("echo owned")\n#  eval("1")')
    checks = {c.name: c.status for c in review_code(render_rules(hostile))}
    assert checks["imports"] == "pass" and checks["safe_calls"] == "pass"


# ---- review and tests ---------------------------------------------------

def test_risk_conditions_are_held_to_the_desk_limits():
    assert all(c.status == "pass" for c in check_risk_conditions(spec_of(), LIMITS))
    greedy = spec_of(risk={"stop": {"type": "atr", "value": 2.0}, "time_exit": "16:00", "risk_per_trade": 0.03, "max_leverage": 5.0, "max_trades_per_day": 10})
    assert {c.name for c in check_risk_conditions(greedy, LIMITS) if c.status == "fail"} == {"risk_per_trade", "leverage", "trades_per_day"}
    stuck = {c.name: c.status for c in check_risk_conditions(spec_of(risk={"stop": {"type": "atr", "value": 2.0}}), LIMITS)}
    assert stuck["exit"] == "fail" and stuck["holding_period"] == "warn"


@pytest.mark.parametrize("snippet, check", [
    ("import os\n", "imports"),
    ("from subprocess import run as go\n", "imports"),
    ("def leak(x):\n    return eval(x)\n", "safe_calls"),
    ("def leak(x):\n    return open(x).read()\n", "safe_calls"),
    ("def leak(x):\n    return x.__class__\n", "safe_calls"),
    ("def peek(close):\n    return close.shift(-1)\n", "no_forward_shift"),
    ("def peek(close, n):\n    return close.shift(-n)\n", "no_forward_shift"),
])
def test_code_review_catches_unsafe_and_forward_looking_code(snippet, check):
    good = render_rules(spec_of())
    assert all(c.status == "pass" for c in review_code(good))
    assert {c.name: c.status for c in review_code(good + "\n" + snippet)}[check] == "fail"
    assert review_code("def broken(:\n")[0].status == "fail"
    assert {c.name: c.status for c in review_code("import numpy as np\n")}["entry_points"] == "fail"


@pytest.mark.parametrize("family", list(TEMPLATES))
def test_every_family_passes_its_own_review(fx, family):
    spec = RuleSpec.model_validate(TEMPLATES[family]("EURUSD", "15m"))
    checks, trades = check_strategy(spec, render_rules(spec), fx.bars, LIMITS)
    assert [c for c in checks if c.status == "fail"] == [] and len(trades) >= LIMITS.min_trades_to_judge
    assert {"runs", "generated_code_matches_engine", "deterministic", "no_look_ahead", "entries_in_window", "stops", "trades_per_day"} <= {c.name for c in checks}


def test_review_catches_a_strategy_that_peeks_at_the_next_bar(fx, monkeypatch):
    spec = spec_of()

    def cheating(spec, bars):
        bars = rt.prepare(bars)
        long_entry, short_entry, long_exit, short_exit = signals(spec, bars)
        tomorrow = bars["close"].shift(-200)                                  # knows where the price is two days from now
        return rt.simulate(bars, long_entry & (tomorrow > bars["close"]), short_entry & (tomorrow < bars["close"]), long_exit, short_exit, spec.params())

    monkeypatch.setattr(review_module, "run_rules", cheating)
    statuses = {c.name: c.status for c in check_strategy(spec, render_rules(spec), fx.bars, LIMITS)[0]}
    assert statuses["no_look_ahead"] == "fail" and statuses["generated_code_matches_engine"] == "fail"


def test_review_catches_code_that_does_not_match_its_rules_and_rules_that_never_fire(fx):
    spec = spec_of()
    other = render_rules(spec_of(risk={"stop": {"type": "atr", "value": 4.0}, "time_exit": "16:00"}))
    assert {c.name: c.status for c in check_strategy(spec, other, fx.bars, LIMITS)[0]}["generated_code_matches_engine"] == "fail"

    silent = spec_of(long_entry=[{"left": {"name": "rsi", "window": 14}, "op": ">", "right": {"name": "const", "value": 101}}], direction="long")
    checks, trades = check_strategy(silent, render_rules(silent), fx.bars, LIMITS)
    assert len(trades) == 0 and {c.name: c.status for c in checks}["activity"] == "fail"

    rare = spec_of(long_entry=[{"left": {"name": "rsi", "window": 14}, "op": ">", "right": {"name": "const", "value": 93}}], short_entry=[],
                   direction="long", reference_range=None, risk={"stop": {"type": "atr", "value": 2.0}, "time_exit": "16:00"})
    activity = {c.name: c for c in check_strategy(rare, render_rules(rare), fx.bars, LIMITS)[0]}["activity"]
    assert activity.status in {"warn", "fail"}


def test_logic_review_compares_the_rules_with_the_sentence():
    high, low = formalize_by_rules(EXAMPLE, "EURUSD", "15m")[0]
    assert roles.logic_review_by_rules(EXAMPLE, high, []).faithful
    everything = roles.logic_review_by_rules(EXAMPLE, RuleSpec.model_validate(TEMPLATES["mean_reversion"]("EURUSD", "15m")), [])
    assert not everything.faithful
    joined = " ".join(everything.issues)
    assert "volatility" in joined and "breakout" in joined and "also trade short" in joined and "London session" in joined
    late = spec_of(entry_window={"start": "08:00", "end": "17:00"})
    assert any("closed at once" in issue for issue in roles.logic_review_by_rules("Overnight range breaks continue.", late, []).issues)


# ---- the six-stage pipeline ---------------------------------------------

def test_pipeline_takes_the_example_to_two_backtest_ready_strategies(desk, tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADER_HOME", str(tmp_path / "home"))
    store, catalog, book = desk
    lines = []
    result = develop(EXAMPLE, "eurusd", "15m", store, catalog, book, Settings(), log=lines.append)
    stages = [line[:2] for line in lines if line[:2] in {"01", "02", "03", "04", "05", "06"}]
    assert stages == ["01", "02", "03", "04", "05", "06", "03", "04", "05", "06"]
    assert [s.status for s in result.strategies] == ["backtest_ready", "backtest_ready"] and len(result.ready()) == 2
    assert result.credits["Strategy Researcher"] == "rules" and result.dataset["holdout_days"] > 50

    for developed in result.strategies:
        assert developed.code_path.is_file() and developed.code_path.read_text() == developed.source
        stored = book.get(developed.strategy_id)
        assert stored["spec"] == developed.spec and stored["status"] == "backtest_ready" and stored["code_path"] == str(developed.code_path)
        assert stored["review"]["verdict"] == "backtest_ready" and stored["review"]["trades"] > 0 and stored["assumptions"] == result.assumptions

    text = save_develop_report(result, tmp_path).read_text()
    assert "2 of 2 strategies are backtest-ready" in text and "## Assumptions made in formalising the hypothesis" in text
    assert "### Formal rules" in text and "### Tests on the training data" in text and "def simulate(" in text
    assert "have not been backtested" in text and "return_bps" not in text.split("## Python implementation")[0]    # no results before the backtest

    develop(EXAMPLE, "EURUSD", "15m", store, catalog, book, Settings(), log=lambda _: None)
    assert len(book.all()) == 2                                               # the same rules are not stored twice


def test_pipeline_rejects_rules_that_break_the_risk_limits(desk, tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADER_HOME", str(tmp_path / "home"))
    store, catalog, book = desk
    strict = Settings(rule_limits=RuleRiskLimits(max_risk_per_trade=0.001))
    lines = []
    result = develop(EXAMPLE, "EURUSD", "15m", store, catalog, book, strict, log=lines.append)
    assert [s.status for s in result.strategies] == ["rejected", "rejected"] and result.ready() == []
    assert all(s.code_path is None for s in result.strategies) and book.all("backtest_ready") == []
    assert any(line.startswith("06 REJECTED") and "risk_per_trade" in line for line in lines)
    assert "Why it was rejected" in render_develop_report(result)


def test_pipeline_refuses_unvalidated_data(tmp_path):
    store, catalog, book = BarStore(tmp_path / "s"), Catalog(tmp_path / "d.db"), StrategyBook(tmp_path / "d.db")
    with pytest.raises(SourceError, match="no data held"):
        develop(EXAMPLE, "EURUSD", "15m", store, catalog, book, Settings(), log=lambda _: None)


class ScriptedDevelopClient:
    def __init__(self, strategies, faithful=True, fail=()):
        self.strategies, self.faithful, self.fail, self.calls = strategies, faithful, set(fail), []
        self.messages = SimpleNamespace(stream=self._stream)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **request):
        fields = set(request["output_config"]["format"]["schema"]["properties"])
        if "strategies" in fields:
            role, payload = "researcher", {"assumptions": ["Breakouts are 15-minute closes."], "strategies": self.strategies}
        else:
            role, payload = "reviewer", {"faithful": self.faithful, "issues": [] if self.faithful else ["The rules ignore volatility."], "notes": "Reviewed."}
        self.calls.append((role, request))
        text = "not json" if role in self.fail else json.dumps(payload)
        return FakeStream(SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn", model="fake",
                                          usage=SimpleNamespace(input_tokens=10, output_tokens=5)))


def test_claude_writes_and_reviews_the_rules(desk, tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADER_HOME", str(tmp_path / "home"))
    store, catalog, book = desk
    good = {**TEMPLATES["breakout"]("WRONG", "1h"), "name": "Model breakout"}
    invalid = {**good, "name": "No stop", "risk": {}}
    client = ScriptedDevelopClient([good, invalid])
    llm = StructuredLLM(model="claude-fable-5-2", client=client)
    result = develop(EXAMPLE, "EURUSD", "15m", store, catalog, book, Settings(), llm=llm, log=lambda _: None)

    assert [role for role, _ in client.calls] == ["researcher", "reviewer"]
    assert [s.spec.name for s in result.strategies] == ["Model breakout"] and result.invalid and result.invalid[0].startswith("No stop")
    only = result.strategies[0]
    assert (only.spec.symbol, only.spec.timeframe) == ("EURUSD", "15m")       # the desk sets these, whatever the model wrote
    assert only.status == "backtest_ready" and only.review.logic_by == "claude-fable-5-2" and result.assumptions == ["Breakouts are 15-minute closes."]
    reviewer_prompt = client.calls[1][1]["messages"][0]["content"]
    assert '"automated_checks"' in reviewer_prompt and "no_look_ahead" in reviewer_prompt
    assert "four families" in client.calls[0][1]["system"][0]["text"] and "move_atr" in client.calls[0][1]["system"][0]["text"]
    request = json.loads(client.calls[0][1]["messages"][0]["content"])           # the researcher is told the limits it must stay inside
    assert request["risk_limits"] == {"max_risk_per_trade": 0.01, "max_leverage": 1.0, "max_trades_per_day": 5}
    assert "risk_limits" in client.calls[0][1]["system"][0]["text"]


def test_an_unfaithful_review_blocks_the_strategy_and_failures_fall_back(desk, tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADER_HOME", str(tmp_path / "home"))
    store, catalog, book = desk
    good = {**TEMPLATES["breakout"]("EURUSD", "15m"), "name": "Model breakout"}
    doubted = develop(EXAMPLE, "EURUSD", "15m", store, catalog, book, Settings(), log=lambda _: None,
                      llm=StructuredLLM(model="claude-fable-5-2", client=ScriptedDevelopClient([good], faithful=False)))
    assert doubted.strategies[0].status == "rejected" and "logic review: The rules ignore volatility." in doubted.strategies[0].review.failures()

    lines = []
    broken = develop(EXAMPLE, "EURUSD", "15m", store, catalog, book, Settings(), log=lines.append,
                     llm=StructuredLLM(model="claude-fable-5-2", client=ScriptedDevelopClient([good], fail={"researcher", "reviewer"})))
    assert broken.credits["Strategy Researcher"] == "rules (model call failed)" and len(broken.strategies) == 2
    assert broken.strategies[0].review.logic_by == "rules (model call failed)" and broken.strategies[0].status == "backtest_ready"
    nothing_valid = develop(EXAMPLE, "EURUSD", "15m", store, catalog, book, Settings(), log=lambda _: None,
                            llm=StructuredLLM(model="claude-fable-5-2", client=ScriptedDevelopClient([{"name": "junk"}])))
    assert nothing_valid.credits["Strategy Researcher"] == "rules (model output invalid)" and len(nothing_valid.strategies) == 2


# ---- command line -------------------------------------------------------

def test_cli_develops_lists_and_prints_strategies(capsys):
    assert main(["strategies"]) == 0 and "No strategies yet" in capsys.readouterr().out
    assert main(["develop", "EURUSD", "--agents", "rules", "--hypothesis", EXAMPLE]) == 1 and "no data held" in capsys.readouterr().err
    assert main(["data", "ingest", "EURUSD", "--source", "synthetic_fx", "--start", "2021-01-04", "--end", "2022-06-30"]) == 0
    capsys.readouterr()
    assert main(["develop", "EURUSD", "--agents", "rules", "--hypothesis", EXAMPLE]) == 0
    out = capsys.readouterr().out
    assert "01 Trading hypothesis" in out and "06 Backtest-ready strategy #1" in out and "2 of 2 strategies are backtest-ready" in out
    assert main(["strategies"]) == 0
    listing = capsys.readouterr().out
    assert "backtest-ready" in listing and "high volatility" in listing and "low volatility" in listing
    assert main(["strategies", "1"]) == 0
    card = capsys.readouterr().out
    assert "### Formal rules" in card and "### Assumptions" in card
    assert main(["strategies", "1", "--code"]) == 0
    ast.parse(capsys.readouterr().out)
    assert main(["strategies", "99"]) == 1
