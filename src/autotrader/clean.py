"""Data cleaning: turn raw bars into a consistent series, and count every change.

Nothing is fixed silently. Each step records how many rows it touched, and the
only prices this module ever invents are flat candles across very short gaps,
which are flagged in a ``filled`` column so later steps can ignore them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .calendars import bar_length
from .sources import COLUMNS

PRICES = ["open", "high", "low", "close"]
SPIKE_SIGMAS = 15.0          # a bad tick is at least this many robust standard deviations of recent moves
SPIKE_REVERSAL = 0.9         # ...and the very next bar undoes at least this much of it
SPIKE_WINDOW = 500           # bars of recent history that define "normal"


@dataclass
class CleaningLog:
    rows_in: int = 0
    bad_timestamps: int = 0
    duplicates: int = 0
    impossible_prices: int = 0
    repaired_ohlc: int = 0
    outside_market_hours: int = 0
    bad_ticks_removed: int = 0
    short_gaps_filled: int = 0
    rows_out: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def changes(self) -> dict:
        return {k: v for k, v in self.to_dict().items() if k not in ("rows_in", "rows_out") and v}


def robust_sigma(values: np.ndarray) -> float:
    """Standard deviation estimated from the median absolute deviation, so outliers cannot inflate it."""
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def find_spikes(close: pd.Series, volume: pd.Series | None = None) -> np.ndarray:
    """Positions of bars that jump far out of line and are undone by the next bar: bad ticks, not news.

    "Far" is judged against recent moves, so a volatile session is not mistaken
    for a run of errors, and a real shock that holds its ground is left alone.
    When volume is known, a spike on heavy trading is treated as real: a data
    release can move the price and reverse within two minutes, and that is
    market behaviour, not an error. Bad ticks print on little or no volume.
    """
    log_close = np.log(close.to_numpy(dtype=float))
    move = np.diff(log_close, prepend=log_close[0])
    following = np.append(move[1:], 0.0)
    overall = robust_sigma(move[move != 0.0])
    if overall <= 0:
        return np.array([], dtype=int)
    size = pd.Series(np.abs(move)).where(move != 0.0)
    recent = 1.4826 * size.rolling(SPIKE_WINDOW, min_periods=50).median().shift(1)
    sigma = np.maximum(recent.fillna(overall).to_numpy(), 0.25 * overall)
    jumped = np.abs(move) > SPIKE_SIGMAS * sigma
    undone = (np.sign(following) == -np.sign(move)) & (np.abs(following) >= SPIKE_REVERSAL * np.abs(move))
    suspect = jumped & undone
    if volume is not None and bool((volume > 0).any()):
        traded = pd.Series(volume.to_numpy(dtype=float))
        typical = traded.where(traded > 0).rolling(SPIKE_WINDOW, min_periods=50).median().shift(1)
        suspect &= (traded <= typical.fillna(np.inf)).to_numpy()      # thinly traded relative to recent bars
    return np.flatnonzero(suspect)


def clean_bars(raw: pd.DataFrame, timeframe: str, calendar, max_fill: int = 5) -> tuple[pd.DataFrame, CleaningLog]:
    """Returns bars indexed by unique, sorted UTC timestamps on the timeframe's grid, plus the log."""
    log = CleaningLog(rows_in=len(raw))
    step = bar_length(timeframe)
    bars = raw[COLUMNS].copy()

    # 1. Timestamps: timezone-aware UTC, on the bar grid, in order.
    index = pd.DatetimeIndex(pd.to_datetime(bars.index, utc=True, errors="coerce"))
    valid = ~index.isna()
    log.bad_timestamps = int((~valid).sum())
    bars, index = bars[valid], index[valid]
    bars.index = index.floor(step).rename("ts")
    bars = bars.sort_index(kind="stable")

    # 2. Duplicates: keep the last record for each timestamp.
    duplicated = bars.index.duplicated(keep="last")
    log.duplicates = int(duplicated.sum())
    bars = bars[~duplicated]

    # 3. Impossible prices: missing, infinite, zero or negative.
    numeric = bars[PRICES].apply(pd.to_numeric, errors="coerce")
    impossible = ~np.isfinite(numeric).all(axis=1) | (numeric <= 0).any(axis=1)
    log.impossible_prices = int(impossible.sum())
    bars = bars[~impossible].astype(float)
    bars["volume"] = bars["volume"].fillna(0.0).clip(lower=0.0)

    # 4. OHLC consistency: the high must be the highest price and the low the lowest.
    high = bars[PRICES].max(axis=1)
    low = bars[PRICES].min(axis=1)
    log.repaired_ohlc = int(((bars["high"] < high) | (bars["low"] > low)).sum())
    bars["high"], bars["low"] = high, low

    # 5. Market hours: weekend and closed-session bars carry no information.
    is_open = calendar.is_open(bars.index)
    log.outside_market_hours = int((~is_open).sum())
    bars = bars[is_open]

    # 6. Bad ticks: spikes that reverse at once are removed, leaving a one-bar gap for the next step.
    spikes = find_spikes(bars["close"], bars["volume"]) if len(bars) > 10 else np.array([], dtype=int)
    log.bad_ticks_removed = int(len(spikes))
    if len(spikes):
        bars = bars.drop(bars.index[spikes])

    # 7. Missing candles: bridge very short gaps with flat candles and flag them; leave long gaps open.
    bars["filled"] = False
    if len(bars) > 1 and max_fill > 0:
        expected = calendar.expected(bars.index[0], bars.index[-1], timeframe)
        missing = expected.difference(bars.index)
        if len(missing):
            position = expected.get_indexer(missing)
            run = np.cumsum(np.diff(position, prepend=position[0] - 2) != 1)
            length = pd.Series(run).map(pd.Series(run).value_counts()).to_numpy()
            short = missing[length <= max_fill]
            log.short_gaps_filled = int(len(short))
            if len(short):
                bars = bars.reindex(bars.index.union(short))
                gap = bars["close"].isna()
                carried = bars["close"].ffill()
                for column in PRICES:
                    bars.loc[gap, column] = carried[gap]
                bars.loc[gap, "volume"] = 0.0
                bars["filled"] = gap.to_numpy()
                bars.index.name = "ts"

    log.rows_out = len(bars)
    return bars, log
