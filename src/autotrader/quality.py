"""Data validation: is this series fit to research on?

Each check returns pass, warn or fail with the evidence behind it. A series
with any failing check gets a failing verdict, and research refuses to run on
it: bad data creates misleading strategies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .calendars import bar_length
from .clean import PRICES, find_spikes, robust_sigma
from .data import FIELDS, MarketData

_RANK = {"pass": 0, "warn": 1, "fail": 2}


@dataclass(frozen=True)
class Check:
    name: str
    status: str          # pass, warn or fail
    value: float | None
    detail: str


@dataclass
class QualityReport:
    symbol: str
    timeframe: str
    rows: int
    first: str | None
    last: str | None
    checks: list[Check] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        return max((c.status for c in self.checks), key=_RANK.get, default="fail")

    def problems(self) -> list[Check]:
        return [c for c in self.checks if c.status != "pass"]

    def to_dict(self) -> dict:
        return {"symbol": self.symbol, "timeframe": self.timeframe, "rows": self.rows, "first": self.first,
                "last": self.last, "verdict": self.verdict, "checks": [asdict(c) for c in self.checks]}

    @classmethod
    def from_dict(cls, payload: dict) -> "QualityReport":
        return cls(payload["symbol"], payload["timeframe"], payload["rows"], payload["first"], payload["last"],
                   [Check(**c) for c in payload["checks"]])


def _span(length: pd.Timedelta) -> str:
    minutes = int(length.total_seconds() // 60)
    return f"{minutes // 1440} days" if minutes >= 1440 else f"{minutes} minutes"


def _missing_runs(expected: pd.DatetimeIndex, present: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Runs of consecutive expected bars that are absent: (first missing, last missing, count)."""
    missing = expected.difference(present)
    if len(missing) == 0:
        return []
    position = expected.get_indexer(missing)
    breaks = np.flatnonzero(np.diff(position) != 1) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [len(missing)]])
    return [(missing[a], missing[b - 1], int(b - a)) for a, b in zip(starts, ends)]


def validate_bars(bars: pd.DataFrame, timeframe: str, calendar, symbol: str,
                  expected: pd.DatetimeIndex | None = None) -> QualityReport:
    """Run every check on a cleaned series. ``expected`` overrides the calendar's bar grid."""
    report = QualityReport(symbol, timeframe, len(bars),
                           str(bars.index[0]) if len(bars) else None, str(bars.index[-1]) if len(bars) else None)
    add = lambda *args: report.checks.append(Check(*args))
    if len(bars) < 2:
        add("rows", "fail", float(len(bars)), "not enough bars to validate")
        return report
    step = bar_length(timeframe)
    index = bars.index

    # Price integrity: every bar must be internally consistent and positive.
    prices = bars[PRICES].to_numpy(dtype=float)
    broken = (~np.isfinite(prices).all(axis=1) | (prices <= 0).any(axis=1)
              | (bars["high"].to_numpy() < prices.max(axis=1) - 1e-12) | (bars["low"].to_numpy() > prices.min(axis=1) + 1e-12))
    count = int(broken.sum())
    add("price_integrity", "fail" if count else "pass", float(count),
        f"{count} bars with impossible or inconsistent prices" + (f", first at {index[broken][0]}" if count else ""))

    # Timestamps: unique, ordered, on the grid, inside market hours.
    off_grid = int((index != index.floor(step)).sum())
    closed = int((~calendar.is_open(index)).sum()) if expected is None else 0
    faults = int(index.duplicated().sum()) + off_grid + closed + (0 if index.is_monotonic_increasing else 1)
    add("timestamps", "fail" if faults else "pass", float(faults),
        f"{int(index.duplicated().sum())} duplicates, {off_grid} off the {timeframe} grid, {closed} outside market hours, "
        f"{'in order' if index.is_monotonic_increasing else 'OUT OF ORDER'}")

    # Coverage and gaps: how much of what should exist does exist?
    grid = expected if expected is not None else calendar.expected(index[0], index[-1], timeframe)
    grid = grid[(grid >= index[0]) & (grid <= index[-1])]
    coverage = len(index.intersection(grid)) / len(grid) if len(grid) else 0.0
    status = "pass" if coverage >= calendar.coverage_pass else "warn" if coverage >= calendar.coverage_warn else "fail"
    add("coverage", status, round(coverage, 5), f"{coverage:.2%} of the {len(grid):,} bars expected between {index[0]} and {index[-1]} are present")

    runs = sorted(_missing_runs(grid, index), key=lambda run: run[2], reverse=True)
    long_runs = [run for run in runs if run[2] * step > calendar.long_gap]
    worst = "; ".join(f"{first} to {last} ({n} bars)" for first, last, n in runs[:3])
    add("gaps", "warn" if long_runs else "pass", float(len(long_runs)),
        f"{len(runs)} gaps, {len(long_runs)} longer than {_span(calendar.long_gap)}" + (f"; largest: {worst}" if runs else ""))

    # Outliers: bad ticks that should have been cleaned out, and genuinely large moves worth knowing about.
    spikes = find_spikes(bars["close"], bars["volume"])
    rate = len(spikes) / len(bars)
    status = "pass" if len(spikes) == 0 else "warn" if rate <= 1e-5 else "fail"
    moves = np.diff(np.log(bars["close"].to_numpy(dtype=float)))
    sigma = robust_sigma(moves[moves != 0.0])
    large = np.flatnonzero(np.abs(moves) > 20 * sigma) + 1 if sigma > 0 else np.array([], dtype=int)
    add("outliers", status, float(len(spikes)),
        f"{len(spikes)} thinly traded reverting spikes (bad ticks)" + (f", first at {index[spikes][0]}" if len(spikes) else "")
        + f"; {len(large)} large moves that held (news and weekend gaps, kept)" + (f", largest near {index[large[np.argmax(np.abs(moves[large - 1]))]]}" if len(large) else ""))

    # Activity: bars with no trading, and bars this pipeline had to fill.
    filled = float(bars["filled"].mean()) if "filled" in bars else 0.0
    if bars["volume"].gt(0).any():
        inactive = float((bars["volume"] <= 0).mean())
        add("activity", "pass" if inactive < 0.02 else "warn", round(inactive, 5),
            f"{inactive:.2%} of bars had no trading; {filled:.3%} were filled across short gaps")
    else:
        add("activity", "pass", None, f"no volume data from this source; {filled:.3%} of bars were filled across short gaps")
    return report


def validate_market_data(data: MarketData, timeframe: str = "1d") -> dict[str, QualityReport]:
    """Check each symbol of a daily dataset against the dates the rest of the universe traded."""
    from .calendars import DailyCalendar

    calendar = DailyCalendar()
    traded = data.close.notna()
    market_days = data.dates[traded.sum(axis=1) >= max(1, traded.shape[1] // 2)]   # holidays drop out
    reports = {}
    for symbol in data.symbols:
        bars = pd.DataFrame({f: getattr(data, f)[symbol] for f in FIELDS}).dropna(subset=["close"])
        bars.index = pd.DatetimeIndex(bars.index).tz_localize("UTC") if bars.index.tz is None else bars.index
        grid = pd.DatetimeIndex(market_days).tz_localize("UTC") if market_days.tz is None else market_days
        reports[symbol] = validate_bars(bars, timeframe, calendar, symbol, expected=grid)
    return reports


def summarize_reports(reports: dict[str, QualityReport]) -> tuple[str, list[str]]:
    """Overall verdict and one line per symbol that is not clean."""
    verdict = max((r.verdict for r in reports.values()), key=_RANK.get, default="fail")
    lines = []
    for symbol, report in reports.items():
        for check in report.problems():
            lines.append(f"{symbol} {check.status.upper()} {check.name}: {check.detail}")
    return verdict, lines
