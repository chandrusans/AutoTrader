"""Market studies: what the desk investigates before anyone proposes a strategy.

Six questions about a market: its trends, volatility, sessions, momentum,
breakouts and regime changes. Each study is a plain calculation returning
numbers with their sample sizes and test statistics. They describe the past;
none of them is a backtest.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from .dataset import ResearchDataset

_NORMAL = NormalDist()
STUDIES = ("trend", "volatility", "session", "momentum", "breakout", "regime")


def _r(value, digits: int = 3):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return round(float(value), digits)


def _p_value(t: float) -> float:
    return float(2.0 * (1.0 - _NORMAL.cdf(abs(t)))) if math.isfinite(t) else 1.0


def mean_test(values) -> dict:
    """Mean with a t-statistic against zero."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3 or x.std(ddof=1) == 0:
        return {"n": int(n), "mean": _r(x.mean()) if n else None, "median": _r(float(np.median(x))) if n else None, "t": None, "p": None, "share_positive": _r((x > 0).mean(), 2) if n else None}
    t = x.mean() / (x.std(ddof=1) / math.sqrt(n))
    return {"n": int(n), "mean": _r(x.mean()), "median": _r(float(np.median(x))), "t": _r(t, 2), "p": _r(_p_value(t), 4), "share_positive": _r((x > 0).mean(), 2)}


def difference_test(a, b, seed: int = 0, samples: int = 2000) -> dict:
    """Mean of a minus mean of b: Welch t-statistic and a bootstrap 95% interval."""
    a, b = (np.asarray(v, dtype=float) for v in (a, b))
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 5 or len(b) < 5:
        return {"n_a": int(len(a)), "n_b": int(len(b)), "difference": None, "t": None, "p": None, "ci_low": None, "ci_high": None}
    difference = a.mean() - b.mean()
    error = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t = difference / error if error > 0 else float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(a, (samples, len(a))).mean(axis=1) - rng.choice(b, (samples, len(b))).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"n_a": int(len(a)), "n_b": int(len(b)), "difference": _r(difference), "t": _r(t, 2), "p": _r(_p_value(t), 4), "ci_low": _r(low), "ci_high": _r(high)}


def correlation_test(x, y) -> dict:
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    n = len(frame)
    if n < 10 or frame["x"].std() == 0 or frame["y"].std() == 0:
        return {"n": int(n), "correlation": None, "t": None, "reading": "too little data"}
    r = float(frame["x"].corr(frame["y"]))
    t = r * math.sqrt((n - 2) / max(1e-12, 1 - r * r))
    reading = "continuation" if t > 2 else "reversal" if t < -2 else "no reliable relationship"
    return {"n": int(n), "correlation": _r(r), "t": _r(t, 2), "reading": reading}


def _trading_days(ds: ResearchDataset) -> pd.DataFrame:
    return ds.days[(~ds.days["thin"]) & (ds.days["weekday"] < 5)]


# ---- 1. Market trends: direction and strength ---------------------------------

def trend_study(ds: ResearchDataset) -> dict:
    days = _trading_days(ds)
    close, returns = days["close"], days["ret"].dropna()
    net = abs(close.diff(20))
    path = close.diff().abs().rolling(20).sum()
    efficiency = (net / path).dropna()
    sign = np.sign(returns)
    runs = (sign != sign.shift(1)).cumsum()
    lag = correlation_test(returns.shift(1), returns)
    return {
        "total_return": _r(close.iloc[-1] / close.iloc[0] - 1),
        "annual_volatility": _r(returns.std() * math.sqrt(252)),
        "share_of_days_above_50d_average": _r((close > close.rolling(50).mean()).iloc[50:].mean(), 2),
        "share_of_days_above_200d_average": _r((close > close.rolling(200).mean()).iloc[200:].mean(), 2) if len(close) > 220 else None,
        "trend_efficiency_20d": _r(efficiency.mean(), 2),      # 1 is a straight line, 0 is pure noise
        "day_to_day": lag,
        "longest_run_of_same_direction_days": int(runs.value_counts().max()) if len(runs) else 0,
    }


# ---- 2. Volatility conditions: risk and uncertainty ---------------------------

def volatility_study(ds: ResearchDataset) -> dict:
    days = _trading_days(ds)
    vol = days["realised_vol"]
    known = days[days["vol_regime"] != "unknown"]
    hourly = ds.bars[~ds.bars["thin"].astype(bool)].groupby("hour")["ret"].apply(lambda r: float(np.nanmean(np.abs(r)) * 1e4))
    return {
        "average_annualised_volatility": _r(vol.mean()),
        "lowest_and_highest_day": [_r(vol.min()), _r(vol.max())],
        "by_regime": {name: {"days": int(len(group)), "average_volatility": _r(group["realised_vol"].mean())} for name, group in known.groupby("vol_regime")},
        "clustering": {"next_day": correlation_test(vol.shift(1), vol), "five_days_on": correlation_test(vol.shift(5), vol)},
        "average_move_per_bar_bps_by_london_hour": {int(h): _r(v, 2) for h, v in hourly.items()},
        "most_active_london_hours": [int(h) for h in hourly.nlargest(3).index],
        "quietest_london_hours": [int(h) for h in hourly.nsmallest(3).index],
    }


# ---- 3. Session behaviour: time-based patterns --------------------------------

SEGMENTS = ("asia", "london", "overlap", "new_york")     # the trading day cut into non-overlapping parts
SEGMENT_NOTE = ("asia: Tokyo hours before London opens; london: London hours before New York opens; "
                "overlap: both open; new_york: New York hours after London closes")


def _segment_moves(bars: pd.DataFrame) -> dict[str, pd.Series]:
    return {name: bars[bars["session"] == name].groupby("day")["ret"].sum() for name in SEGMENTS}


def session_study(ds: ResearchDataset) -> dict:
    bars = ds.bars[~ds.bars["thin"].astype(bool)]
    day_volume = bars.groupby("day")["volume"].sum()
    day_move = bars.groupby("day")["ret"].apply(lambda r: float(np.nansum(np.abs(r))))
    out = {"segments": SEGMENT_NOTE}
    for name in SEGMENTS:
        part = bars[bars["session"] == name]
        grouped = part.groupby("day")
        days = grouped.size().index
        span = (grouped["high"].max() - grouped["low"].min()) / grouped["close"].last() * 1e4
        volume_share = (grouped["volume"].sum() / day_volume.reindex(days)).replace([np.inf, -np.inf], np.nan)
        movement_share = grouped["ret"].apply(lambda r: float(np.nansum(np.abs(r)))) / day_move.reindex(days)
        out[name] = {
            "net_move_bps": mean_test(grouped["ret"].sum() * 1e4),
            "average_range_bps": _r(span.mean(), 1),
            "average_move_per_bar_bps": _r(np.nanmean(np.abs(part["ret"])) * 1e4, 2) if len(part) else None,
            "share_of_daily_price_movement": _r(movement_share.mean(), 2),
            "share_of_daily_volume": _r(volume_share.mean(), 2) if day_volume.sum() > 0 else None,
        }
    return out


# ---- 4. Price momentum: trend continuation ------------------------------------

def momentum_study(ds: ResearchDataset) -> dict:
    bars = ds.bars[~ds.bars["thin"].astype(bool)]
    same_day = bars["day"] == bars["day"].shift(1)
    bar_to_bar = correlation_test(bars["ret"].shift(1).where(same_day), bars["ret"].where(same_day))
    hourly = bars.groupby(["day", "hour"])["ret"].sum()
    hour_frame = hourly.reset_index()
    consecutive = (hour_frame["day"] == hour_frame["day"].shift(1)) & (hour_frame["hour"] == hour_frame["hour"].shift(1) + 1)
    hour_to_hour = correlation_test(hour_frame["ret"].shift(1).where(consecutive), hour_frame["ret"].where(consecutive))
    move = _segment_moves(bars)          # non-overlapping, so no bar is counted on both sides
    days = _trading_days(ds)["ret"]
    return {
        f"bar_to_bar_{ds.timeframe}": bar_to_bar,
        "hour_to_hour": hour_to_hour,
        "asia_into_london_morning": correlation_test(move["asia"], move["london"]),
        "london_morning_into_overlap": correlation_test(move["london"], move["overlap"]),
        "overlap_into_new_york_afternoon": correlation_test(move["overlap"], move["new_york"]),
        "day_to_day": correlation_test(days.shift(1), days),
    }


# ---- 5. Breakout behaviour: range expansion -----------------------------------

def breakout_events(ds: ResearchDataset, range_end: int = 480, entry_until: int = 720, exit_at: int = 960) -> pd.DataFrame:
    """One row per day on which price closed outside the overnight range during the London morning.

    The range is the high and low from London midnight to ``range_end`` (minutes
    after midnight, London time). The breakout is the first bar closing beyond it
    before ``entry_until``; it is followed to the last bar before ``exit_at``.
    Moves are in basis points, signed in the direction of the breakout.
    """
    rows = []
    step = int(pd.Timedelta(ds.bars.index.to_series().diff().median()).total_seconds() // 60) or 1
    for day, bars in ds.bars.groupby("day"):
        info = ds.days.loc[day]
        if info["thin"] or info["weekday"] >= 5:
            continue
        minute = bars["minute"].to_numpy()
        overnight, session = bars[minute < range_end], bars[(minute >= range_end) & (minute < exit_at)]
        if len(overnight) < 0.75 * range_end / step or len(session) < 0.75 * (exit_at - range_end) / step:
            continue
        top, bottom = overnight["high"].max(), overnight["low"].min()
        width = (top - bottom) / overnight["close"].iloc[-1] * 1e4
        window = session[session["minute"] < entry_until]
        up, down = window["close"] > top, window["close"] < bottom
        row = {"day": day, "weekday": int(info["weekday"]), "vol_regime": info["vol_regime"], "trend": info["trend"],
               "range_bps": width, "direction": 0}
        if (up | down).any():
            when = (up | down).idxmax()
            direction = 1 if up.loc[when] else -1
            entry = session.at[when, "close"]
            after = session.loc[when:].iloc[1:]
            if len(after):
                exit_price = after["close"].iloc[-1]
                follow = direction * math.log(exit_price / entry) * 1e4
                best = (after["high"].max() / entry - 1) * 1e4 if direction > 0 else (1 - after["low"].min() / entry) * 1e4
                worst = (1 - after["low"].min() / entry) * 1e4 if direction > 0 else (after["high"].max() / entry - 1) * 1e4
                back_inside = bool((after["close"] < top).any()) if direction > 0 else bool((after["close"] > bottom).any())
                row.update({"direction": direction, "entry_minute": int(session.at[when, "minute"]), "follow_bps": follow,
                            "follow_in_ranges": follow / width if width > 0 else np.nan,
                            "best_bps": best, "worst_bps": worst, "came_back_inside": back_inside})
        rows.append(row)
    return pd.DataFrame(rows).set_index("day") if rows else pd.DataFrame()


def _breakout_summary(events: pd.DataFrame, days_examined: int, cost_bps: float) -> dict:
    if len(events) == 0:
        return {"days_examined": int(days_examined), "breakouts": 0}
    follow = events["follow_bps"]
    return {
        "days_examined": int(days_examined),
        "breakouts": int(len(events)),
        "share_of_days_with_a_breakout": _r(len(events) / days_examined, 2) if days_examined else None,
        "follow_through_bps": mean_test(follow),
        "follow_through_after_costs_bps": mean_test(follow - cost_bps),
        "follow_through_in_range_widths": mean_test(events["follow_in_ranges"]),
        "share_that_came_back_inside_the_range": _r(events["came_back_inside"].mean(), 2),
        "average_best_move_bps": _r(events["best_bps"].mean(), 1),
        "average_worst_move_bps": _r(events["worst_bps"].mean(), 1),
        "average_range_width_bps": _r(events["range_bps"].mean(), 1),
    }


def breakout_study(ds: ResearchDataset, cost_bps: float = 1.0) -> dict:
    """London-morning breakouts of the overnight range, split by the volatility regime going into the day."""
    days = breakout_events(ds)
    if len(days) == 0:
        return {"days_examined": 0, "note": "no complete trading days to examine"}
    events = days[days["direction"] != 0]
    by_regime = {}
    for regime in ("high", "low"):
        by_regime[regime] = _breakout_summary(events[events["vol_regime"] == regime], int((days["vol_regime"] == regime).sum()), cost_bps)
    high, low = (events[events["vol_regime"] == r] for r in ("high", "low"))
    return {
        "definition": "Range: London midnight to 08:00. Breakout: first 15-minute close beyond it before 12:00. Followed to 16:00 London. "
                      "Volatility regime: prior 20-day realised volatility above or below its one-year median, known before the day starts.",
        "assumed_round_trip_cost_bps": cost_bps,
        "all_days": _breakout_summary(events, len(days), cost_bps),
        "high_volatility": by_regime["high"],
        "low_volatility": by_regime["low"],
        "high_minus_low": {
            "follow_through_bps": difference_test(high["follow_bps"], low["follow_bps"]) if len(events) else None,
            "follow_through_in_range_widths": difference_test(high["follow_in_ranges"], low["follow_in_ranges"]) if len(events) else None,
            "came_back_inside": difference_test(high["came_back_inside"].astype(float), low["came_back_inside"].astype(float)) if len(events) else None,
        },
        "upward_breakouts": _breakout_summary(events[events["direction"] > 0], len(days), cost_bps),
        "downward_breakouts": _breakout_summary(events[events["direction"] < 0], len(days), cost_bps),
    }


# ---- 6. Market regime changes: structural shifts ------------------------------

def regime_study(ds: ResearchDataset) -> dict:
    days = _trading_days(ds)
    known = days[days["vol_regime"] != "unknown"]
    if len(known) < 10:
        return {"note": "not enough history to classify regimes (about a year is needed)"}
    regime = known["vol_regime"]
    block = (regime != regime.shift(1)).cumsum()
    spells = regime.groupby(block).agg(["first", "size"])
    starts = known.index[(regime != regime.shift(1)).to_numpy()]
    slow = days["realised_vol"].rolling(60, min_periods=40).mean()
    change = (slow / slow.shift(60) - 1).dropna()
    biggest = change.abs().nlargest(1).index[0] if len(change) else None
    return {
        "regime_now": str(regime.iloc[-1]),
        "days_in_current_regime": int(spells["size"].iloc[-1]),
        "regime_changes": int(len(spells) - 1),
        "average_spell_days": {name: _r(group["size"].mean(), 0) for name, group in spells.groupby("first")},
        "share_of_days_in_high_volatility": _r((regime == "high").mean(), 2),
        "recent_changes": [{"date": str(d.date()), "to": str(regime.loc[d])} for d in starts[-4:]],
        "largest_shift_in_60d_volatility": {"date": str(biggest.date()), "change": _r(change.loc[biggest], 2)} if biggest is not None else None,
        "trend_regime_now": str(days["trend"].iloc[-1]),
    }


RUNNERS = {"trend": trend_study, "volatility": volatility_study, "session": session_study,
           "momentum": momentum_study, "breakout": breakout_study, "regime": regime_study}


def run_studies(ds: ResearchDataset, names: list[str]) -> dict:
    return {name: RUNNERS[name](ds) for name in STUDIES if name in names}
