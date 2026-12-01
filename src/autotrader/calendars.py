"""When a market is open, and which bars should therefore exist."""

from __future__ import annotations

import numpy as np
import pandas as pd

TIMEFRAMES = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "4h": "4h", "1d": "1D"}


def bar_length(timeframe: str) -> pd.Timedelta:
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"unknown timeframe {timeframe!r}; choose from {', '.join(TIMEFRAMES)}")
    return pd.Timedelta(TIMEFRAMES[timeframe])


class FxCalendar:
    """Spot FX: open from Sunday 17:00 to Friday 17:00, New York time."""

    name = "fx"
    coverage_pass, coverage_warn = 0.995, 0.97
    long_gap = pd.Timedelta(minutes=30)

    def is_open(self, index: pd.DatetimeIndex) -> np.ndarray:
        local = index.tz_convert("America/New_York")
        weekday, hour = local.weekday, local.hour
        closed = (weekday == 5) | ((weekday == 4) & (hour >= 17)) | ((weekday == 6) & (hour < 17))
        return ~np.asarray(closed)

    def expected(self, first: pd.Timestamp, last: pd.Timestamp, timeframe: str) -> pd.DatetimeIndex:
        grid = pd.date_range(first, last, freq=TIMEFRAMES[timeframe], name="ts")
        return grid[self.is_open(grid)]


class DailyCalendar:
    """Exchange-traded instruments on daily bars: weekdays, holidays unknown."""

    name = "daily"
    coverage_pass, coverage_warn = 0.95, 0.90     # roughly nine weekday holidays a year are expected to be missing
    long_gap = pd.Timedelta(days=5)

    def is_open(self, index: pd.DatetimeIndex) -> np.ndarray:
        return np.asarray(index.weekday < 5)

    def expected(self, first: pd.Timestamp, last: pd.Timestamp, timeframe: str) -> pd.DatetimeIndex:
        grid = pd.date_range(first.normalize(), last.normalize(), freq="1D", name="ts")
        return grid[self.is_open(grid)]


CALENDARS = {"fx": FxCalendar, "daily": DailyCalendar}


def get_calendar(name: str):
    if name not in CALENDARS:
        raise ValueError(f"unknown calendar {name!r}")
    return CALENDARS[name]()
