"""Data storage: cleaned bars in Parquet, and a catalog of what is held.

Bars live in one Parquet file per symbol, timeframe and year. The catalog (a
table in the project's SQLite database) records each series' range, source,
cleaning log and quality verdict, so nothing downstream has to open the files
to know whether the data can be trusted.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .clean import CleaningLog
from .quality import QualityReport
from .sources import COLUMNS

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bar_sets (
    symbol TEXT NOT NULL, timeframe TEXT NOT NULL,
    source TEXT NOT NULL, calendar TEXT NOT NULL,
    first_ts TEXT NOT NULL, last_ts TEXT NOT NULL, rows INTEGER NOT NULL,
    updated_at TEXT NOT NULL, verdict TEXT NOT NULL,
    quality_json TEXT NOT NULL, cleaning_json TEXT NOT NULL,
    PRIMARY KEY (symbol, timeframe)
);
"""


class BarStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _folder(self, symbol: str, timeframe: str) -> Path:
        return self.root / symbol.upper() / timeframe

    def write(self, symbol: str, timeframe: str, bars: pd.DataFrame) -> None:
        """Replace the stored series with ``bars``."""
        folder = self._folder(symbol, timeframe)
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.parquet"):
            old.unlink()
        for year, chunk in bars.groupby(bars.index.year):
            chunk.reset_index().to_parquet(folder / f"{year}.parquet", index=False)

    def read(self, symbol: str, timeframe: str, start=None, end=None) -> pd.DataFrame:
        files = sorted(self._folder(symbol, timeframe).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no stored {timeframe} bars for {symbol.upper()}; run 'autotrader data ingest' first")
        bars = pd.concat([pd.read_parquet(f) for f in files]).set_index("ts").sort_index()
        bars.index = pd.DatetimeIndex(bars.index).tz_convert("UTC") if bars.index.tz is not None else pd.DatetimeIndex(bars.index).tz_localize("UTC")
        if start is not None:
            bars = bars[bars.index >= pd.Timestamp(start, tz="UTC")]
        if end is not None:
            bars = bars[bars.index < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)]
        return bars

    def size_bytes(self, symbol: str, timeframe: str) -> int:
        return sum(f.stat().st_size for f in self._folder(symbol, timeframe).glob("*.parquet"))


class Catalog:
    def __init__(self, path: str | Path) -> None:
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def record(self, symbol: str, timeframe: str, source: str, calendar: str, bars: pd.DataFrame,
               report: QualityReport, cleaning: CleaningLog) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO bar_sets (symbol, timeframe, source, calendar, first_ts, last_ts, rows, updated_at,"
            " verdict, quality_json, cleaning_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (symbol.upper(), timeframe, source, calendar, str(bars.index[0]), str(bars.index[-1]), len(bars),
             datetime.now(timezone.utc).isoformat(timespec="seconds"), report.verdict,
             json.dumps(report.to_dict()), json.dumps(cleaning.to_dict())),
        )
        self.db.commit()

    @staticmethod
    def _entry(row: sqlite3.Row) -> dict:
        item = dict(row)
        item["quality"] = QualityReport.from_dict(json.loads(item.pop("quality_json")))
        item["cleaning"] = json.loads(item.pop("cleaning_json"))
        return item

    def get(self, symbol: str, timeframe: str | None = None) -> dict | None:
        query, args = "SELECT * FROM bar_sets WHERE symbol = ?", [symbol.upper()]
        if timeframe:
            query, args = query + " AND timeframe = ?", args + [timeframe]
        row = self.db.execute(query + " ORDER BY rows DESC LIMIT 1", args).fetchone()
        return self._entry(row) if row else None

    def entries(self) -> list[dict]:
        return [self._entry(r) for r in self.db.execute("SELECT * FROM bar_sets ORDER BY symbol, timeframe")]


__all__ = ["BarStore", "Catalog", "COLUMNS"]
