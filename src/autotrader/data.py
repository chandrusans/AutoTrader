"""Market Data Engine: daily bars from a provider, cached locally as parquet."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class MarketData:
    """Daily bars as five aligned frames: rows are dates, columns are symbols."""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame

    def __post_init__(self) -> None:
        index, columns = self.close.index, self.close.columns
        if not index.is_monotonic_increasing or not index.is_unique:
            raise ValueError("dates must be sorted and unique")
        for name in FIELDS:
            frame = getattr(self, name)
            if not frame.index.equals(index) or not frame.columns.equals(columns):
                raise ValueError(f"{name} is not aligned with close")

    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    def __len__(self) -> int:
        return len(self.close)

    def window(self, start=None, end=None) -> "MarketData":
        """Rows from start to end, both inclusive."""
        return MarketData(**{f: getattr(self, f).loc[start:end] for f in FIELDS})

    def head(self, n: int) -> "MarketData":
        return MarketData(**{f: getattr(self, f).iloc[:n] for f in FIELDS})

    def to_long(self) -> pd.DataFrame:
        parts = [getattr(self, f).stack(future_stack=True).rename(f) for f in FIELDS]
        long = pd.concat(parts, axis=1).reset_index()
        long.columns = ["date", "symbol", *FIELDS]
        return long

    @classmethod
    def from_long(cls, long: pd.DataFrame) -> "MarketData":
        order = list(dict.fromkeys(long["symbol"]))   # keep the original symbol order, not alphabetical
        frames = {f: long.pivot(index="date", columns="symbol", values=f).sort_index()[order] for f in FIELDS}
        for frame in frames.values():
            frame.index = pd.DatetimeIndex(frame.index)
            frame.columns.name = None
            frame.index.name = "date"
        return cls(**frames)


class SyntheticProvider:
    """Reproducible fake markets for tests and offline demos.

    With ``structure=True`` prices carry a slow trend component and bull/bear
    regimes, so there is something for a strategy to find. With
    ``structure=False`` they are driftless random walks: any strategy that
    looks good on them is fooling itself, which is what the tests check.
    """

    name = "synthetic"

    def __init__(self, seed: int = 7, structure: bool = True) -> None:
        self.seed = seed
        self.structure = structure

    def fetch(self, symbols: list[str], start: str, end: str | None = None) -> MarketData:
        end = end or "2024-12-31"
        dates = pd.bdate_range(start, end, name="date")
        rng = np.random.default_rng(self.seed)
        n_days, n_sym = len(dates), len(symbols)

        idio = rng.normal(0.0, 0.011, (n_days, n_sym))
        if self.structure:
            regime = np.zeros(n_days, dtype=int)  # 0 bull, 1 bear
            for t in range(1, n_days):
                flip = 0.004 if regime[t - 1] == 0 else 0.012
                regime[t] = regime[t - 1] ^ int(rng.random() < flip)
            market = np.where(regime == 0, 0.0006, -0.0010) + rng.normal(0, 0.008, n_days) * np.where(regime == 0, 1.0, 1.8)
            betas = rng.uniform(0.2, 1.3, n_sym)
            trend = np.zeros((n_days, n_sym))
            shocks = rng.normal(0.0, 0.00018, (n_days, n_sym))
            for t in range(1, n_days):
                trend[t] = 0.985 * trend[t - 1] + shocks[t]
            returns = market[:, None] * betas[None, :] + trend + idio
        else:
            returns = idio

        close = 100.0 * np.exp(np.cumsum(returns, axis=0))
        prev = np.vstack([close[:1], close[:-1]])
        open_ = prev * np.exp(rng.normal(0.0, 0.003, (n_days, n_sym)))
        span = np.abs(rng.normal(0.0, 0.006, (n_days, n_sym)))
        high = np.maximum(open_, close) * (1.0 + span)
        low = np.minimum(open_, close) * (1.0 - span)
        volume = rng.lognormal(14.0, 0.4, (n_days, n_sym))

        def frame(values: np.ndarray) -> pd.DataFrame:
            return pd.DataFrame(values, index=dates, columns=symbols)

        return MarketData(frame(open_), frame(high), frame(low), frame(close), frame(volume))


class YFinanceProvider:
    """Split- and dividend-adjusted daily bars from Yahoo Finance."""

    name = "yfinance"

    def fetch(self, symbols: list[str], start: str, end: str | None = None) -> MarketData:
        import yfinance as yf

        raw = yf.download(
            list(symbols), start=start, end=end, auto_adjust=True,
            progress=False, group_by="column", threads=True,
        )
        if raw is None or raw.empty:
            raise RuntimeError("Yahoo Finance returned no data")
        frames = {}
        for field in FIELDS:
            frame = raw[field.capitalize()]
            if isinstance(frame, pd.Series):
                frame = frame.to_frame(symbols[0])
            frame = frame.reindex(columns=list(symbols))
            frame.index = pd.DatetimeIndex(frame.index).tz_localize(None)
            frame.index.name = "date"
            frame.columns.name = None
            frames[field] = frame.astype(float)
        keep = frames["close"].notna().any(axis=1)
        frames = {f: frame.loc[keep] for f, frame in frames.items()}
        missing = [s for s in symbols if frames["close"][s].notna().sum() == 0]
        if missing:
            raise RuntimeError(f"no data for: {', '.join(missing)}")
        return MarketData(**frames)


PROVIDERS = {"yfinance": YFinanceProvider, "synthetic": SyntheticProvider}


def load_market_data(
    provider: str,
    symbols: list[str],
    start: str,
    end: str | None = None,
    cache: Path | None = None,
    refresh: bool = False,
    max_age_hours: float = 12.0,
) -> MarketData:
    """Fetch bars, reusing a parquet cache when it is fresh enough."""
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose from {sorted(PROVIDERS)}")
    source = PROVIDERS[provider]()
    key = hashlib.sha1(f"{provider}|{','.join(symbols)}|{start}|{end}".encode()).hexdigest()[:16]
    path = (cache / f"{provider}-{key}.parquet") if cache else None

    if path and path.exists() and not refresh:
        age_hours = (time.time() - path.stat().st_mtime) / 3600
        if provider == "synthetic" or end is not None or age_hours <= max_age_hours:
            return MarketData.from_long(pd.read_parquet(path))

    data = source.fetch(list(symbols), start, end)
    if path:
        data.to_long().to_parquet(path, index=False)
    return data


def describe(data: MarketData) -> dict:
    """Small summary safe to show a research agent (no prices)."""
    return {
        "symbols": data.symbols,
        "first_date": str(data.dates[0].date()),
        "last_date": str(data.dates[-1].date()),
        "trading_days": len(data),
    }
