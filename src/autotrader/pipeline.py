"""The market data pipeline: source -> ingest -> clean -> validate -> store.

One call takes a symbol from a raw download to a cleaned, validated, catalogued
series. Re-running it is safe: raw downloads are cached, and the stored series
is rebuilt from them each time, so cleaning rules can change without a
re-download.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable

import pandas as pd

from .calendars import get_calendar
from .clean import CleaningLog, clean_bars
from .config import home
from .quality import QualityReport, validate_bars
from .sources import CsvSource, DukascopySource, SourceError, SyntheticFxSource, default_end
from .store import BarStore, Catalog


@dataclass
class IngestResult:
    symbol: str
    timeframe: str
    source: str
    bars: pd.DataFrame
    cleaning: CleaningLog
    quality: QualityReport
    files_downloaded: int = 0
    bytes_downloaded: int = 0


def store_dir() -> Path:
    return home() / "store"


def raw_dir() -> Path:
    return home() / "raw"


def make_source(name: str, csv_folder: str | None = None, timeframe: str = "1m"):
    if name == "dukascopy":
        return DukascopySource(raw_dir() / "dukascopy")
    if name == "synthetic_fx":
        return SyntheticFxSource()        # pure noise: an honest study should find nothing in it
    if name == "csv":
        if not csv_folder:
            raise SourceError("the csv source needs --csv-folder")
        return CsvSource(Path(csv_folder), timeframe=timeframe, calendar="daily" if timeframe == "1d" else "fx")
    raise SourceError(f"unknown source {name!r}; choose dukascopy, csv or synthetic_fx")


def ingest(source, symbol: str, start: date, end: date | None, store: BarStore, catalog: Catalog,
           log: Callable[[str], None] = print) -> IngestResult:
    """Fetch, clean, validate and store one symbol. Extends what is already held."""
    symbol = symbol.upper()
    end = end or default_end()
    held = catalog.get(symbol, source.timeframe)
    if held and held["source"] == source.name:
        start = min(start, pd.Timestamp(held["first_ts"]).date())      # keep earlier history
        end = max(end, pd.Timestamp(held["last_ts"]).date())
    if start > end:
        raise SourceError(f"start {start} is after end {end}")

    log(f"{symbol}: fetching {start} to {end} from {source.name}")
    raw = source.fetch(symbol, start, end, log=log)
    if raw.empty:
        raise SourceError(f"{source.name} returned no data for {symbol} between {start} and {end}")

    calendar = get_calendar(source.calendar)
    bars, cleaning = clean_bars(raw, source.timeframe, calendar)
    if len(bars) < 2:
        raise SourceError(f"nothing usable left for {symbol} after cleaning ({cleaning.changes()})")
    report = validate_bars(bars, source.timeframe, calendar, symbol)
    store.write(symbol, source.timeframe, bars)
    catalog.record(symbol, source.timeframe, source.name, source.calendar, bars, report, cleaning)

    log(f"  cleaned {cleaning.rows_in:,} raw rows to {cleaning.rows_out:,} bars: " +
        (", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in cleaning.changes().items()) or "no changes needed"))
    for check in report.checks:
        log(f"  {check.status.upper():<4} {check.name}: {check.detail}")
    log(f"  verdict: {report.verdict.upper()}")
    return IngestResult(symbol, source.timeframe, source.name, bars, cleaning, report,
                        getattr(source, "downloaded", 0), getattr(source, "bytes_downloaded", 0))


def update_all(store: BarStore, catalog: Catalog, log: Callable[[str], None] = print) -> list[IngestResult]:
    """Bring every catalogued series from a re-fetchable source up to yesterday. Safe to schedule."""
    results = []
    for entry in catalog.entries():
        if entry["source"] != "dukascopy":
            log(f"{entry['symbol']}: source '{entry['source']}' cannot be refreshed automatically; skipped")
            continue
        source = make_source(entry["source"])
        results.append(ingest(source, entry["symbol"], pd.Timestamp(entry["first_ts"]).date(), default_end(), store, catalog, log))
    return results


def load_validated(symbol: str, store: BarStore, catalog: Catalog, timeframe: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Stored bars for research. Refuses data whose validation failed."""
    entry = catalog.get(symbol, timeframe)
    if entry is None:
        raise SourceError(f"no data held for {symbol.upper()}; run 'autotrader data ingest {symbol.upper()}' first")
    if entry["verdict"] == "fail":
        failed = "; ".join(f"{c.name}: {c.detail}" for c in entry["quality"].checks if c.status == "fail")
        raise SourceError(f"{entry['symbol']} failed data validation, so it cannot be researched ({failed})")
    return store.read(entry["symbol"], entry["timeframe"]), entry
