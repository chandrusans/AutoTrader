"""Runtime for single-instrument rule strategies: indicators and trade logic.

This file depends on numpy and pandas only, on purpose: the Coding Agent
copies it verbatim into every strategy module it generates, so the code a
person reads in a strategy file is the code the research system runs.

Timeline. Conditions are evaluated at a bar's close. An entry is filled at the
next bar's open. From then on each bar is checked in this order: exits that
were due at the open (signal, time, bar limit), then the stop, then the target.
If a bar's range covers both stop and target, the stop is assumed to have been
hit first. A trailing stop is moved at a bar's close and takes effect from the
next bar; it only ever moves in the trade's favour.
"""

import numpy as np
import pandas as pd

LOCAL_ZONE = "Europe/London"      # session clocks are London time


def prepare(bars):
    """Add the local calendar columns the rules need, if the dataset did not supply them."""
    bars = bars.copy()
    if "minute" not in bars or "day" not in bars:
        local = bars.index.tz_convert(LOCAL_ZONE)
        bars["day"] = local.normalize().tz_localize(None)
        bars["minute"] = local.hour * 60 + local.minute
    if "thin" not in bars:
        bars["thin"] = False
    if "vol_regime" not in bars:
        bars["vol_regime"] = "unknown"
    return bars


def _wilder(series, window):
    return series.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()


def sma(close, window):
    return close.rolling(window, min_periods=window).mean()


def ema(close, window):
    return close.ewm(span=window, min_periods=window, adjust=False).mean()


def rsi(close, window):
    delta = close.diff()
    gain, loss = _wilder(delta.clip(lower=0.0), window), _wilder(-delta.clip(upper=0.0), window)
    value = 100.0 - 100.0 / (1.0 + gain / loss.replace(0.0, np.nan))
    return value.where(loss != 0.0, 100.0).where(gain.notna())


def true_range(high, low, close):
    previous = close.shift(1)
    return pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1).max(axis=1)


def atr(high, low, close, window):
    """Average true range, in price units."""
    return _wilder(true_range(high, low, close), window)


def adx(high, low, close, window):
    """Average directional index: trend strength from 0 to 100, regardless of direction."""
    up, down = high.diff(), -low.diff()
    plus = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
    average_range = atr(high, low, close, window)
    plus_di = 100.0 * _wilder(plus, window) / average_range
    minus_di = 100.0 * _wilder(minus, window) / average_range
    spread = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return _wilder(100.0 * spread, window)


def bb_mid(close, window):
    return sma(close, window)


def bb_upper(close, window, width):
    return sma(close, window) + width * close.rolling(window, min_periods=window).std()


def bb_lower(close, window, width):
    return sma(close, window) - width * close.rolling(window, min_periods=window).std()


def roc(close, window):
    return close / close.shift(window) - 1.0


def highest(high, window):
    """Highest high of the previous `window` bars, excluding the current one."""
    return high.shift(1).rolling(window, min_periods=window).max()


def lowest(low, window):
    return low.shift(1).rolling(window, min_periods=window).min()


def move_atr(high, low, close, window, atr_window=14):
    """Price change over `window` bars, in units of average true range: strength relative to noise."""
    return (close - close.shift(window)) / atr(high, low, close, atr_window)


def reference_range(bars, start, end):
    """High and low of each day's reference window (London minutes), known only once the window has closed."""
    inside = (bars["minute"] >= start) & (bars["minute"] < end)
    top = bars["high"].where(inside).groupby(bars["day"]).transform("max")
    bottom = bars["low"].where(inside).groupby(bars["day"]).transform("min")
    known = bars["minute"] >= end
    return top.where(known), bottom.where(known)


def simulate(bars, long_entry, short_entry, long_exit, short_exit, params, state=None):
    """Turn entry and exit conditions into a list of trades. One position at a time.

    Returns one row per trade: times, prices, stop and target, why it closed,
    the gross return in basis points, the risk taken (stop distance) and the
    result as a multiple of that risk. Costs are not applied here.

    Pass a dict as ``state`` to learn where things stand after the last bar: the
    open position if any, and what is due at the next bar's open.
    """
    opens, highs, lows, closes = (bars[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close"))
    minute = bars["minute"].to_numpy()
    day = bars["day"].to_numpy()
    thin = bars["thin"].to_numpy(dtype=bool)
    regime = bars["vol_regime"].to_numpy()
    index = bars.index
    go_long = np.asarray(long_entry, dtype=bool) & (params["direction"] in ("long", "both"))
    go_short = np.asarray(short_entry, dtype=bool) & (params["direction"] in ("short", "both"))
    leave_long, leave_short = np.asarray(long_exit, dtype=bool), np.asarray(short_exit, dtype=bool)
    average_range = atr(bars["high"], bars["low"], bars["close"], params["atr_window"]).to_numpy()
    if params["stop_type"] == "range":
        top, bottom = (level.to_numpy() for level in reference_range(bars, params["range_start"], params["range_end"]))

    in_window = (minute >= params["entry_start"]) & (minute < params["entry_end"]) & ~thin
    if params["vol_regime"] != "any":
        in_window &= regime == params["vol_regime"]
    time_exit, max_bars = params["time_exit"], params["max_bars"]

    trades = []
    position, pending, exit_due = 0, 0, None
    entry_price = stop = first_stop = target = risk = size = 0.0
    entry_index = held = 0
    trades_today, current_day = 0, None

    for i in range(len(bars)):
        if day[i] != current_day:
            current_day, trades_today = day[i], 0

        # 1. Fill an entry signalled at the previous close.
        just_entered = False
        if position == 0 and pending != 0:
            direction, signal_bar = pending, i - 1
            pending = 0
            tradable = day[i] == day[signal_bar] and not thin[i] and (time_exit is None or minute[i] < time_exit)
            price = opens[i]
            if params["stop_type"] == "atr":
                distance = params["stop_value"] * average_range[signal_bar]
            elif params["stop_type"] == "percent":
                distance = params["stop_value"] * price
            else:
                distance = price - bottom[signal_bar] if direction > 0 else top[signal_bar] - price
            if tradable and np.isfinite(distance) and distance > 0:
                position, entry_price, entry_index, held, risk = direction, price, i, 0, distance
                stop = first_stop = price - direction * distance
                if params["target_type"] is None:
                    target = np.nan
                elif params["target_type"] == "atr":
                    target = price + direction * params["target_value"] * average_range[signal_bar]
                elif params["target_type"] == "percent":
                    target = price * (1.0 + direction * params["target_value"])
                else:
                    target = price + direction * params["target_value"] * distance
                size = min(params["risk_per_trade"] / (distance / price), params["max_leverage"])
                trades_today += 1
                just_entered = True

        # 2. Manage the open position.
        if position != 0:
            exit_price, reason = None, None
            if not just_entered:
                if exit_due is not None:
                    exit_price, reason = opens[i], exit_due
                elif time_exit is not None and (minute[i] >= time_exit or day[i] != day[entry_index]):
                    exit_price, reason = opens[i], "time"
                elif max_bars is not None and held >= max_bars:
                    exit_price, reason = opens[i], "max_bars"
            if exit_price is None:
                if position > 0:
                    if not just_entered and opens[i] <= stop:
                        exit_price, reason = opens[i], "stop"              # gapped through the stop
                    elif lows[i] <= stop:
                        exit_price, reason = stop, "stop"
                    elif not just_entered and np.isfinite(target) and opens[i] >= target:
                        exit_price, reason = opens[i], "target"
                    elif np.isfinite(target) and highs[i] >= target:
                        exit_price, reason = target, "target"
                else:
                    if not just_entered and opens[i] >= stop:
                        exit_price, reason = opens[i], "stop"
                    elif highs[i] >= stop:
                        exit_price, reason = stop, "stop"
                    elif not just_entered and np.isfinite(target) and opens[i] <= target:
                        exit_price, reason = opens[i], "target"
                    elif np.isfinite(target) and lows[i] <= target:
                        exit_price, reason = target, "target"
            if exit_price is None and i == len(bars) - 1:
                exit_price, reason = closes[i], "end_of_data"
            if exit_price is not None:
                result = position * (exit_price / entry_price - 1.0) * 1e4
                risk_bps = risk / entry_price * 1e4
                if reason == "stop" and stop != first_stop:
                    reason = "trail"                                       # stopped out by a stop that had been moved
                trades.append((index[entry_index], index[i], position, entry_price, exit_price, first_stop,
                               target, reason, held, result, risk_bps, result / risk_bps, size))
                position, exit_due = 0, None
            else:
                held += 1
                if (position > 0 and leave_long[i]) or (position < 0 and leave_short[i]):
                    exit_due = "signal"
                if params.get("trail_value") is not None and np.isfinite(average_range[i]):
                    trailed = closes[i] - position * params["trail_value"] * average_range[i]
                    stop = max(stop, trailed) if position > 0 else min(stop, trailed)

        # 3. At the close, a flat book may take a new signal for the next open.
        if position == 0 and in_window[i] and trades_today < params["max_trades_per_day"]:
            if go_long[i] and not go_short[i]:
                pending = 1
            elif go_short[i] and not go_long[i]:
                pending = -1

    if state is not None:
        last = len(bars) - 1
        still_open = bool(trades) and trades[-1][7] == "end_of_data"
        state.update({
            "bar": index[last] if last >= 0 else None,
            "position": int(trades[-1][2]) if still_open else 0,
            "entry_time": trades[-1][0] if still_open else None, "entry_price": trades[-1][3] if still_open else None,
            "stop": stop if still_open else None, "target": target if still_open and np.isfinite(target) else None,
            "size": size if still_open else None,
            "bars_held": int(held) if still_open else 0,
            "enter_next_open": int(pending),                       # +1 long, -1 short, 0 nothing
            "exit_next_open": bool(still_open and ((trades[-1][2] > 0 and leave_long[last]) or (trades[-1][2] < 0 and leave_short[last]))),
            "atr": float(average_range[last]) if last >= 0 and np.isfinite(average_range[last]) else None,
            "close": float(closes[last]) if last >= 0 else None,
        })
    columns = ["entry_time", "exit_time", "direction", "entry_price", "exit_price", "stop_price", "target_price",
               "exit_reason", "bars_held", "return_bps", "risk_bps", "r_multiple", "size"]
    return pd.DataFrame(trades, columns=columns)
