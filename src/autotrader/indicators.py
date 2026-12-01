"""Indicator library. Every function uses data up to and including the same day only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TRADING_DAYS
from .data import MarketData
from .spec import PRICE_FIELDS, Operand


def compute(name: str, window: int, data: MarketData, value: float = 0.0) -> pd.DataFrame:
    close = data.close
    if name in PRICE_FIELDS:
        return getattr(data, name)
    if name == "const":
        return pd.DataFrame(float(value), index=close.index, columns=close.columns)
    if name == "sma":
        return close.rolling(window, min_periods=window).mean()
    if name == "ema":
        return close.ewm(span=window, min_periods=window, adjust=False).mean()
    if name == "roc":
        return close / close.shift(window) - 1.0
    if name == "zscore":
        mean = close.rolling(window, min_periods=window).mean()
        std = close.rolling(window, min_periods=window).std()
        return (close - mean) / std.replace(0.0, np.nan)
    if name == "highest":
        return data.high.shift(1).rolling(window, min_periods=window).max()
    if name == "lowest":
        return data.low.shift(1).rolling(window, min_periods=window).min()
    if name == "volatility":
        returns = close.pct_change(fill_method=None)
        return returns.rolling(window, min_periods=window).std() * np.sqrt(TRADING_DAYS)
    if name == "rsi":
        delta = close.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
        rsi = 100.0 - 100.0 / (1.0 + gain / loss.replace(0.0, np.nan))
        return rsi.where(loss != 0.0, 100.0).where(gain.notna())
    if name == "atr_pct":
        prev_close = close.shift(1)
        true_range = np.maximum(
            data.high - data.low,
            np.maximum((data.high - prev_close).abs(), (data.low - prev_close).abs()),
        )
        atr = true_range.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
        return atr / close
    raise ValueError(f"unknown indicator {name!r}")


class IndicatorCache:
    """Computes each (indicator, window) once per dataset."""

    def __init__(self, data: MarketData) -> None:
        self.data = data
        self._store: dict[tuple, pd.DataFrame] = {}

    def get(self, operand: Operand) -> pd.DataFrame:
        key = operand.key()
        if key not in self._store:
            self._store[key] = compute(operand.name, operand.window, self.data, operand.value)
        return self._store[key]
