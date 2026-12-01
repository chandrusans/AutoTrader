"""Data, indicators, signals, backtest, metrics and risk."""

import numpy as np
import pandas as pd
import pytest

from autotrader.backtest import run_backtest, simulate
from autotrader.config import CostConfig, RiskConfig
from autotrader.data import MarketData, load_market_data
from autotrader.indicators import compute
from autotrader.metrics import deflated_sharpe, expected_max_sharpe, max_drawdown, sharpe, summarize
from autotrader.risk import Order, apply_limits, circuit_breaker, pre_trade_violations
from autotrader.signals import candidate_states, rebalance_days, target_weights
from tests.conftest import make_spec

NO_COST = CostConfig(0.0, 0.0)


def tiny_market(opens, closes) -> MarketData:
    dates = pd.bdate_range("2024-01-01", periods=len(closes), name="date")
    frame = lambda values: pd.DataFrame({"A": values}, index=dates, dtype=float)
    return MarketData(frame(opens), frame(np.maximum(opens, closes)), frame(np.minimum(opens, closes)), frame(closes), frame([1e6] * len(closes)))


# ---- data ---------------------------------------------------------------

def test_long_format_round_trip(data):
    again = MarketData.from_long(data.to_long())
    pd.testing.assert_frame_equal(again.close, data.close, check_freq=False)
    pd.testing.assert_frame_equal(again.open, data.open, check_freq=False)


def test_cache_is_reused(tmp_path):
    first = load_market_data("synthetic", ["A", "B"], "2020-01-01", "2020-12-31", cache=tmp_path)
    assert len(list(tmp_path.glob("*.parquet"))) == 1
    second = load_market_data("synthetic", ["A", "B"], "2020-01-01", "2020-12-31", cache=tmp_path)
    pd.testing.assert_frame_equal(first.close, second.close, check_freq=False)


def test_misaligned_frames_are_rejected(data):
    with pytest.raises(ValueError):
        MarketData(data.open, data.high, data.low, data.close.iloc[:-1], data.volume)


# ---- indicators ---------------------------------------------------------

def test_sma_and_roc_match_hand_calculation(data):
    close = data.close["SPY"]
    assert compute("sma", 10, data)["SPY"].iloc[50] == pytest.approx(close.iloc[41:51].mean())
    assert compute("roc", 20, data)["SPY"].iloc[50] == pytest.approx(close.iloc[50] / close.iloc[30] - 1)


def test_rsi_is_bounded(data):
    rsi = compute("rsi", 14, data).dropna()
    assert rsi.min().min() >= 0 and rsi.max().max() <= 100


def test_highest_excludes_today(data):
    highest = compute("highest", 20, data)["SPY"]
    assert highest.iloc[40] == pytest.approx(data.high["SPY"].iloc[20:40].max())


@pytest.mark.parametrize("name", ["sma", "ema", "rsi", "roc", "zscore", "highest", "lowest", "atr_pct", "volatility"])
def test_indicators_do_not_look_ahead(data, name):
    cut = 600
    full = compute(name, 30, data).iloc[:cut]
    truncated = compute(name, 30, data.head(cut))
    pd.testing.assert_frame_equal(full, truncated)


# ---- signals ------------------------------------------------------------

def test_weights_do_not_look_ahead(data, spec):
    cut = 900
    full = target_weights(spec, data, "SPY").iloc[:cut]
    truncated = target_weights(spec, data.head(cut), "SPY")
    pd.testing.assert_frame_equal(full, truncated)


def test_weights_respect_position_slots(data, spec):
    weights = target_weights(spec, data, "SPY")
    assert (weights >= 0).all().all()
    assert weights.sum(axis=1).max() <= 1.0 + 1e-9
    assert (weights > 0).sum(axis=1).max() <= spec.max_positions
    assert weights.max().max() <= 1.0 / spec.max_positions + 1e-9


def test_monthly_rebalance_only_adds_names_on_the_first_day_of_a_month(data, spec):
    held = target_weights(spec, data, "SPY") > 0
    added = held & ~held.shift(1, fill_value=False)
    days_with_additions = added.any(axis=1)
    assert days_with_additions[~rebalance_days(data.dates, "monthly")].sum() == 0


def test_regime_filter_moves_to_cash(data):
    filtered = make_spec(regime_filter={"left": {"name": "close"}, "op": ">", "right": {"name": "sma", "window": 200}})
    weights = target_weights(filtered, data, "SPY")
    regime_off = ~(data.close["SPY"] > data.close["SPY"].rolling(200).mean())
    assert weights[regime_off].sum().sum() == 0
    assert weights.sum().sum() > 0


def test_stop_loss_exits_and_waits_for_the_signal_to_reset():
    closes = [100, 101, 102, 90, 91, 92, 93, 94]
    market = tiny_market(closes, closes)
    spec = make_spec(entry=[{"left": {"name": "close"}, "op": ">", "right": {"name": "const", "value": 50}}],
                     ranking=None, rebalance="daily", max_positions=1, stop_loss_pct=0.1)
    states = candidate_states(spec, market)["A"].tolist()
    # In from day 0, stopped out on the 12% drop, and not re-entered while the entry condition never resets.
    assert states == [True, True, True, False, False, False, False, False]


def test_max_holding_days_forces_an_exit():
    closes = [100.0] * 10
    spec = make_spec(entry=[{"left": {"name": "close"}, "op": ">", "right": {"name": "const", "value": 50}}],
                     ranking=None, rebalance="daily", max_positions=1, max_holding_days=3)
    assert candidate_states(spec, tiny_market(closes, closes))["A"].sum() == 3


# ---- backtest -----------------------------------------------------------

def test_execution_happens_at_the_next_open():
    opens = [100, 100, 110, 121, 121]
    closes = [100, 100, 121, 121, 121]
    market = tiny_market(opens, closes)
    targets = pd.DataFrame({"A": [0, 1, 1, 0, 0]}, index=market.dates, dtype=float)   # decide to buy at the close of day 1
    result = simulate(market, targets, NO_COST)
    # Bought at day 2's open (110), so day 2 earns 110 -> 121, not the 100 -> 110 gap.
    assert result.returns.iloc[1] == 0
    assert result.returns.iloc[2] == pytest.approx(121 / 110 - 1)
    assert result.returns.iloc[3] == pytest.approx(0.0)   # held overnight (121 -> 121) and into day 3's close
    assert result.equity.iloc[-1] == pytest.approx(1.1)
    assert result.n_trades == 1


def test_costs_are_charged_on_turnover():
    flat = [100.0] * 6
    market = tiny_market(flat, flat)
    targets = pd.DataFrame({"A": [1, 1, 0, 0, 1, 1]}, index=market.dates, dtype=float)
    result = simulate(market, targets, CostConfig(commission_bps=10, slippage_bps=0))
    assert result.turnover.sum() == pytest.approx(3.0)             # in, out, in
    assert result.returns.sum() == pytest.approx(-3 * 0.001)


def test_full_backtest_runs_and_is_deterministic(data, spec):
    first = run_backtest(spec, data, CostConfig(), RiskConfig(), "SPY")
    second = run_backtest(spec, data, CostConfig(), RiskConfig(), "SPY")
    pd.testing.assert_series_equal(first.returns, second.returns)
    assert first.returns.notna().all() and first.n_trades > 0


def test_higher_costs_never_help(data, spec):
    cheap = run_backtest(spec, data, CostConfig(), RiskConfig(), "SPY").equity.iloc[-1]
    dear = run_backtest(spec, data, CostConfig().scaled(5), RiskConfig(), "SPY").equity.iloc[-1]
    assert dear < cheap


# ---- metrics ------------------------------------------------------------

def test_max_drawdown_on_a_known_path():
    returns = pd.Series([0.10, -0.50, 0.20, 0.0])
    assert max_drawdown(returns) == pytest.approx(0.5)
    assert max_drawdown(pd.Series([-0.1, -0.1])) == pytest.approx(0.19)   # counts losses from the start


def test_sharpe_basics():
    assert sharpe(pd.Series([0.01] * 50)) == 0.0                # no variance, no ratio
    rng = np.random.default_rng(0)
    series = pd.Series(rng.normal(0.001, 0.01, 5000))
    assert sharpe(series) == pytest.approx(series.mean() / series.std() * np.sqrt(252))


def test_summary_has_no_nans(data, spec):
    result = run_backtest(spec, data, CostConfig(), RiskConfig(), "SPY")
    stats = summarize(result, data.close["SPY"].pct_change().fillna(0))
    assert all(value is None or value == value for value in stats.values())
    assert 0 <= stats["exposure"] <= 1 and stats["max_drawdown"] >= 0


def test_luck_hurdle_rises_with_trials():
    assert expected_max_sharpe(1, 2500) == 0.0
    assert expected_max_sharpe(10, 2500) < expected_max_sharpe(100, 2500) < expected_max_sharpe(1000, 2500)
    few = deflated_sharpe(0.8, 2500, 0.0, 3.0, 5)
    many = deflated_sharpe(0.8, 2500, 0.0, 3.0, 500)
    assert 0 <= many < few <= 1


# ---- risk ---------------------------------------------------------------

def test_limits_cap_positions_and_gross(data):
    weights = pd.DataFrame(0.5, index=data.dates, columns=data.symbols)
    limited = apply_limits(weights, data, RiskConfig(max_position_weight=0.2, max_gross_exposure=1.0))
    assert limited.max().max() <= 0.2 + 1e-12
    assert limited.sum(axis=1).max() <= 1.0 + 1e-9


def test_vol_target_only_scales_down(data, spec):
    raw = apply_limits(target_weights(spec, data, "SPY"), data, RiskConfig())
    scaled = apply_limits(target_weights(spec, data, "SPY"), data, RiskConfig(vol_target=0.05))
    assert (scaled <= raw + 1e-12).all().all()
    assert scaled.sum().sum() < raw.sum().sum()


def test_circuit_breaker_goes_flat_then_resumes():
    index = pd.bdate_range("2024-01-01", periods=12)
    net = pd.Series([0.0, -0.15, -0.15, -0.05, -0.05, -0.05, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02], index=index)
    exposure = pd.Series(1.0, index=index)
    adjusted, halted = circuit_breaker(net, exposure, RiskConfig(drawdown_halt=0.25, halt_cooloff_days=3), cost_rate=0.0)
    assert halted.tolist() == [False, False, False, True, True, True] + [False] * 6
    assert adjusted.iloc[3:6].sum() == 0.0          # losses avoided while flat
    assert adjusted.iloc[6:].tolist() == net.iloc[6:].tolist()


def test_pre_trade_checks(settings):
    risk = settings.risk
    assert pre_trade_violations([Order("A", 0.2, 0.2)], risk) == []
    assert any("position limit" in p for p in pre_trade_violations([Order("A", 0.1, 0.9)], risk))
    assert any("order limit" in p for p in pre_trade_violations([Order("A", 0.5, 0.2)], risk))
    assert any("short" in p for p in pre_trade_violations([Order("A", -0.1, -0.1)], risk))
