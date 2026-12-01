"""Research dataset: clean bars at the working timeframe, with features and regimes.

Everything attached to a bar is known at or before that bar. The daily regime
labels in particular use only earlier days, so conditioning a study on them
does not look ahead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .calendars import TIMEFRAMES, bar_length

SESSIONS = {                       # local opening hours; daylight saving is handled by the time zone
    "asia": ("Asia/Tokyo", 9, 18),
    "london": ("Europe/London", 8, 17),
    "new_york": ("America/New_York", 8, 17),
}
VOL_LOOKBACK = 20                  # days of realised volatility that define "recent"
VOL_REFERENCE = 250                # days of history "recent" is compared with
TREND_WINDOW = 50


def resample(bars: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Aggregate to a coarser timeframe. Buckets with no bars are dropped, never invented."""
    grouped = bars.resample(TIMEFRAMES[timeframe], label="left", closed="left")
    out = pd.DataFrame({
        "open": grouped["open"].first(), "high": grouped["high"].max(), "low": grouped["low"].min(),
        "close": grouped["close"].last(), "volume": grouped["volume"].sum(),
        "bars": grouped["close"].count(),
        "filled": grouped["filled"].mean() if "filled" in bars else 0.0,
    })
    return out[out["bars"] > 0]


@dataclass
class ResearchDataset:
    symbol: str
    timeframe: str
    bars: pd.DataFrame       # intraday bars with features, UTC index
    days: pd.DataFrame       # one row per London calendar day

    def window(self, start=None, end=None) -> "ResearchDataset":
        """Whole days from start to end (London dates, inclusive)."""
        days = self.days.loc[start:end]
        keep = self.bars["day"].isin(days.index)
        return ResearchDataset(self.symbol, self.timeframe, self.bars[keep], days)

    def split(self, holdout_fraction: float) -> tuple["ResearchDataset", "ResearchDataset"]:
        """Training days first, holdout days last."""
        cut = int(round(len(self.days) * (1.0 - holdout_fraction)))
        cut = min(max(cut, 1), len(self.days) - 1)
        return self.window(end=self.days.index[cut - 1]), self.window(start=self.days.index[cut])

    def trading_days(self) -> int:
        """Weekdays with a normal amount of trading. Sunday evenings and holidays do not count."""
        return int(((self.days["weekday"] < 5) & ~self.days["thin"]).sum())

    def describe(self) -> dict:
        weekdays = self.days["weekday"] < 5
        return {
            "symbol": self.symbol, "timeframe": self.timeframe, "bars": int(len(self.bars)), "days": self.trading_days(),
            "first_day": str(self.days.index[0].date()), "last_day": str(self.days.index[-1].date()),
            "thin_days_excluded_from_studies": int((self.days["thin"] & weekdays).sum()),
        }


def build_dataset(bars: pd.DataFrame, symbol: str, timeframe: str = "15m") -> ResearchDataset:
    step, source_step = bar_length(timeframe), bars.index.to_series().diff().median()
    frame = resample(bars, timeframe) if step > source_step else bars.assign(bars=1)
    frame = frame.copy()

    close = frame["close"]
    frame["ret"] = np.log(close).diff()
    frame["range_bps"] = (frame["high"] - frame["low"]) / close * 1e4

    london = frame.index.tz_convert("Europe/London")
    frame["day"] = london.normalize().tz_localize(None)
    frame["minute"] = london.hour * 60 + london.minute
    frame["hour"] = london.hour
    for name, (zone, opens, closes) in SESSIONS.items():
        local = frame.index.tz_convert(zone)
        frame[f"in_{name}"] = (local.hour >= opens) & (local.hour < closes) & (local.weekday < 5)
    frame["session"] = np.select(
        [frame["in_london"] & frame["in_new_york"], frame["in_london"], frame["in_new_york"], frame["in_asia"]],
        ["overlap", "london", "new_york", "asia"], default="off",
    )

    # Daily features, keyed by London calendar day.
    by_day = frame.groupby("day")
    per_year = 252.0
    days = pd.DataFrame({
        "close": by_day["close"].last(),
        "bars": by_day["close"].count(),
        "volume": by_day["volume"].sum(),
        "realised_vol": np.sqrt(by_day["ret"].apply(lambda r: float(np.nansum(r**2))) * per_year),
        "inactive": by_day["volume"].apply(lambda v: float((v <= 0).mean())),
    })
    days["ret"] = np.log(days["close"]).diff()
    typical = days["bars"].median()
    has_volume = bool((frame["volume"] > 0).any())
    days["thin"] = (days["bars"] < 0.5 * typical) | ((days["inactive"] > 0.5) if has_volume else False)
    days["weekday"] = days.index.weekday

    # Regimes use earlier days only: shift(1) puts yesterday's reading on today's row.
    recent = days["realised_vol"].where(~days["thin"]).rolling(VOL_LOOKBACK, min_periods=VOL_LOOKBACK // 2).mean().shift(1)
    reference = recent.rolling(VOL_REFERENCE, min_periods=60).median()
    days["vol_recent"] = recent
    days["vol_regime"] = np.where(reference.isna() | recent.isna(), "unknown", np.where(recent > reference, "high", "low"))
    average = days["close"].rolling(TREND_WINDOW, min_periods=TREND_WINDOW).mean()
    days["trend"] = np.where(average.shift(1).isna(), "unknown", np.where(days["close"].shift(1) > average.shift(1), "up", "down"))

    frame = frame.join(days[["vol_regime", "trend", "thin"]], on="day")
    return ResearchDataset(symbol.upper(), timeframe, frame, days)
