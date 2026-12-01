"""Data sources: where raw bars come from.

Every source returns the same thing: a frame indexed by UTC timestamp with
open, high, low, close, volume columns at the source's native timeframe. No
cleaning happens here; that is the pipeline's job, so every source is treated
with the same suspicion.
"""

from __future__ import annotations

import lzma
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]
_USER_AGENT = "Mozilla/5.0 (compatible; market-data-research)"


class SourceError(RuntimeError):
    """A data source could not deliver what was asked for."""


def empty_bars() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], tz="UTC", name="ts"), dtype=float)


def _day_range(start: date, end: date) -> list[date]:
    return [start + timedelta(days=n) for n in range((end - start).days + 1)]


class DukascopySource:
    """One-minute candles from Dukascopy's public historical data feed.

    One file per instrument per UTC day, LZMA-compressed, 1,440 records of
    (seconds, open, close, low, high, volume) in big-endian. Prices are integers
    in points. Saturdays are skipped: the market is closed all day. Downloaded
    files are kept under ``raw_dir`` so a day is only ever fetched once. The feed
    throttles eager clients with HTTP 503, so downloads use a few workers and
    back off; expect roughly two seconds per day of history.
    """

    name = "dukascopy"
    timeframe = "1m"
    calendar = "fx"
    _record = struct.Struct(">IIIIIf")
    _url = "https://datafeed.dukascopy.com/datafeed/{symbol}/{year}/{month:02d}/{day:02d}/{side}_candles_min_1.bi5"

    def __init__(self, raw_dir: Path, side: str = "BID", workers: int = 6, retries: int = 4, passes: int = 4,
                 fetcher: Callable[[str], bytes] | None = None) -> None:
        if side not in ("BID", "ASK"):
            raise ValueError("side must be BID or ASK")
        self.raw_dir = Path(raw_dir)
        self.side = side
        self.workers = workers
        self.retries = retries
        self.passes = passes
        self._fetcher = fetcher
        self._local = threading.local()      # one HTTP connection per worker thread
        self.downloaded = 0
        self.bytes_downloaded = 0

    @staticmethod
    def point(symbol: str) -> float:
        """Price of one integer unit: 0.001 for yen pairs and metals, else 0.00001."""
        return 1e-3 if symbol.upper().endswith("JPY") or symbol.upper().startswith(("XAU", "XAG")) else 1e-5

    def _path(self, symbol: str, day: date) -> Path:
        return self.raw_dir / symbol / f"{day.year}" / f"{day.month:02d}" / f"{day.day:02d}_{self.side}.bi5"

    def _http_get(self, url: str) -> bytes:
        import requests

        session = getattr(self._local, "session", None)
        if session is None:
            session = self._local.session = requests.Session()
            session.headers["User-Agent"] = _USER_AGENT
        try:
            response = session.get(url, timeout=60)
        except requests.RequestException:
            self._local.session = None       # a reset connection is not worth reusing
            raise
        if response.status_code == 404:
            return b""
        response.raise_for_status()
        return response.content

    def _download(self, symbol: str, day: date) -> bytes:
        path = self._path(symbol, day)
        if path.exists():
            return path.read_bytes()
        url = self._url.format(symbol=symbol, year=day.year, month=day.month - 1, day=day.day, side=self.side)  # months are 0-based
        get = self._fetcher or self._http_get
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                body = get(url)
                break
            except Exception as error:  # network trouble or throttling (503, resets): back off and retry
                last = error
                time.sleep(min(2.0 * 2 ** attempt, 20.0))
        else:
            raise SourceError(f"could not download {symbol} {day}: {last}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        self.downloaded += 1
        self.bytes_downloaded += len(body)
        return body

    def parse(self, body: bytes, symbol: str, day: date) -> pd.DataFrame:
        if not body:
            return empty_bars()
        try:
            raw = lzma.decompress(body)
        except lzma.LZMAError as error:
            raise SourceError(f"corrupt file for {symbol} {day}: {error}") from error
        count = len(raw) // self._record.size
        if count == 0:
            return empty_bars()
        records = np.frombuffer(raw[: count * self._record.size], dtype=np.dtype(">u4, >u4, >u4, >u4, >u4, >f4"))
        seconds, open_, close, low, high, volume = (records[name].astype(float) for name in records.dtype.names)
        midnight = pd.Timestamp(day, tz="UTC")
        index = pd.DatetimeIndex(midnight + pd.to_timedelta(seconds, unit="s"), name="ts")
        point = self.point(symbol)
        return pd.DataFrame(
            {"open": open_ * point, "high": high * point, "low": low * point, "close": close * point, "volume": volume},
            index=index,
        )

    def fetch(self, symbol: str, start: date, end: date, log: Callable[[str], None] = lambda _: None) -> pd.DataFrame:
        symbol = symbol.upper()
        days = [d for d in _day_range(start, end) if d.weekday() != 5]
        missing = [d for d in days if not self._path(symbol, d).exists()]
        if missing:
            log(f"  downloading {len(missing)} daily files for {symbol} ({len(days) - len(missing)} already cached)")

        def attempt(day: date) -> date | None:
            try:
                self._download(symbol, day)
                return None
            except SourceError:
                return day

        for round_number in range(1, self.passes + 1):
            if not missing:
                break
            failed, done = [], 0
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                for outcome in pool.map(attempt, missing):
                    done += 1
                    if outcome is not None:
                        failed.append(outcome)
                    if done % 100 == 0:
                        log(f"    {done}/{len(missing)}" + (f", {len(failed)} to retry" if failed else ""))
            missing = failed
            if missing and round_number < self.passes:
                log(f"  {len(missing)} files were refused; pausing before another pass")
                time.sleep(15 if self._fetcher is None else 0)
        if missing:
            raise SourceError(
                f"{len(missing)} of {len(days)} daily files for {symbol} could not be downloaded (first: {missing[0]}). "
                "The feed is throttling; what was fetched is cached, so run the same command again to resume."
            )
        frames = [self.parse(self._download(symbol, d), symbol, d) for d in days]
        frames = [f for f in frames if len(f)]
        return pd.concat(frames) if frames else empty_bars()


class CsvSource:
    """Bars from files you already have: one CSV per symbol in a folder.

    Expects a timestamp column (ts, time, timestamp, date or datetime) and open,
    high, low, close, and optionally volume. Timestamps without a timezone are
    read as UTC.
    """

    name = "csv"
    _TIME_COLUMNS = ("ts", "time", "timestamp", "datetime", "date")

    def __init__(self, folder: Path, timeframe: str = "1m", calendar: str = "fx") -> None:
        self.folder = Path(folder)
        self.timeframe = timeframe
        self.calendar = calendar

    def fetch(self, symbol: str, start: date, end: date, log: Callable[[str], None] = lambda _: None) -> pd.DataFrame:
        path = next((p for p in (self.folder / f"{symbol}.csv", self.folder / f"{symbol.upper()}.csv", self.folder / f"{symbol.lower()}.csv") if p.is_file()), None)
        if path is None:
            raise SourceError(f"no CSV for {symbol} in {self.folder}")
        frame = pd.read_csv(path)
        frame.columns = [str(c).strip().lower() for c in frame.columns]
        time_column = next((c for c in self._TIME_COLUMNS if c in frame.columns), None)
        missing = [c for c in ("open", "high", "low", "close") if c not in frame.columns]
        if time_column is None or missing:
            raise SourceError(f"{path.name} needs a timestamp column and open, high, low, close (missing: {missing or 'timestamp'})")
        if "volume" not in frame.columns:
            frame["volume"] = 0.0
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame[time_column], utc=True, errors="coerce"), name="ts")
        bars = frame[COLUMNS].apply(pd.to_numeric, errors="coerce")
        lower = pd.Timestamp(start, tz="UTC")
        upper = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
        return bars[(bars.index >= lower) & (bars.index < upper) | bars.index.isna()]


class SyntheticFxSource:
    """Generated one-minute FX bars with realistic structure, for tests and offline demos.

    Volatility clusters, is higher in the London and New York hours, and the
    market is closed at weekends. With ``breakout_edge`` above zero, a move out
    of the overnight range early in the London session tends to continue, and
    more so in volatile periods, so the breakout study has something real to find.
    ``defects`` plants the faults the cleaning and validation steps exist to catch.
    """

    name = "synthetic_fx"
    timeframe = "1m"
    calendar = "fx"

    def __init__(self, seed: int = 5, breakout_edge: float = 0.0, defects: bool = False) -> None:
        self.seed = seed
        self.breakout_edge = breakout_edge
        self.defects = defects

    def fetch(self, symbol: str, start: date, end: date, log: Callable[[str], None] = lambda _: None) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        index = pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1), freq="1min", inclusive="left", name="ts")
        n = len(index)
        new_york = index.tz_convert("America/New_York")
        weekday, hour = new_york.weekday, new_york.hour
        is_open = ~((weekday == 5) | ((weekday == 4) & (hour >= 17)) | ((weekday == 6) & (hour < 17)))

        london_hour = index.tz_convert("Europe/London").hour
        intraday = np.where((london_hour >= 8) & (london_hour < 17), 1.6, np.where((london_hour >= 13) & (london_hour < 21), 1.3, 0.6))
        day_number = (index.normalize().asi8 // 86_400_000_000_000).astype(int)
        day_number -= day_number[0]
        n_days = int(day_number[-1]) + 1
        log_vol = np.zeros(n_days)
        shocks = rng.normal(0, 0.12, n_days)
        for d in range(1, n_days):
            log_vol[d] = 0.97 * log_vol[d - 1] + shocks[d]            # slow-moving volatility regimes
        daily = np.exp(log_vol)[day_number]

        sigma = 0.00009 * intraday * daily
        steps = rng.normal(0, 1, n) * sigma * is_open
        if self.breakout_edge > 0:
            steps = self._add_breakout_drift(index, steps, sigma, daily, is_open)

        log_price = np.log(1.10) + np.cumsum(steps)
        close = np.exp(log_price)
        open_ = np.concatenate([[close[0]], close[:-1]])
        wiggle = np.abs(rng.normal(0, 1, n)) * sigma * 0.6 * is_open
        high = np.maximum(open_, close) * (1 + wiggle)
        low = np.minimum(open_, close) * (1 - wiggle)
        volume = np.where(is_open, rng.lognormal(4.0, 0.6, n) * intraday, 0.0)
        bars = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=index)
        return self._plant_defects(bars, rng) if self.defects else bars

    def _add_breakout_drift(self, index, steps, sigma, daily, is_open):
        """After the first London-morning break of the overnight range, drift in that direction."""
        london = index.tz_convert("Europe/London")
        minute_of_day = london.hour * 60 + london.minute
        day_key = london.normalize().asi8
        out = steps.copy()
        boundaries = np.flatnonzero(np.diff(day_key)) + 1
        for begin, finish in zip(np.concatenate([[0], boundaries]), np.concatenate([boundaries, [len(index)]])):
            minutes = minute_of_day[begin:finish]
            overnight = np.flatnonzero(minutes < 480) + begin
            morning = np.flatnonzero((minutes >= 480) & (minutes < 960)) + begin
            if len(overnight) < 60 or len(morning) < 60 or not is_open[morning].all():
                continue
            path = np.cumsum(out[begin:finish])
            upper, lower = path[overnight - begin].max(), path[overnight - begin].min()
            for position in morning[:240]:
                level = np.cumsum(out[begin:position + 1])[-1]
                direction = 1 if level > upper else -1 if level < lower else 0
                if direction:
                    strength = self.breakout_edge * (1.5 if daily[position] > 1.0 else 0.5)
                    tail = np.arange(position + 1, morning[-1] + 1)
                    out[tail] += direction * strength * sigma[tail]
                    break
        return out

    @staticmethod
    def _plant_defects(bars: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        traded = np.flatnonzero(bars["volume"].to_numpy() > 0)
        pick = lambda count: rng.choice(traded[1000:-1000], size=count, replace=False)
        bars = bars.copy()
        spikes = pick(6)
        bars.iloc[spikes, bars.columns.get_indexer(["high", "close"])] *= 1.03                # bad ticks that revert
        bars.iloc[spikes, bars.columns.get_loc("volume")] = 1.0                               # ...printed on almost no volume
        bars.iloc[spikes + 1, bars.columns.get_indexer(["open"])] *= 1.03
        broken = pick(8)
        bars.iloc[broken, bars.columns.get_loc("high")] = bars.iloc[broken]["low"].to_numpy() * 0.999   # high below low
        bars.iloc[pick(3), bars.columns.get_loc("close")] = -1.0                              # impossible prices
        gap_start = int(pick(1)[0])
        keep = np.ones(len(bars), dtype=bool)
        keep[gap_start:gap_start + 180] = False                                               # a three-hour hole
        keep[pick(40)] = False                                                                # scattered missing minutes
        bars = bars[keep]
        duplicates = bars.iloc[rng.choice(len(bars), size=25, replace=False)]
        shuffled = pd.concat([bars, duplicates])                                              # duplicates, out of order
        return shuffled.iloc[rng.permutation(len(shuffled))]


def default_end() -> date:
    """Yesterday in UTC: today's file is still being written."""
    return (datetime.now(timezone.utc) - timedelta(days=1)).date()
