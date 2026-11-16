"""Technical indicators (pure pandas/numpy — no TA-Lib build needed)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def klines_to_df(rows: list[list[Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "close_time",
                                     "quote_volume", "trades", "tb_base", "tb_quote", "ignore"])
    for c in ("open", "high", "low", "close", "volume", "quote_volume"):
        df[c] = df[c].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    return df.set_index("open_time")


def drop_unclosed(df: pd.DataFrame, now_ms: int | None = None) -> pd.DataFrame:
    """Signals are evaluated on CLOSED candles only — never on a forming bar."""
    now = pd.Timestamp.now(tz="UTC") if now_ms is None else pd.Timestamp(now_ms, unit="ms", tz="UTC")
    return df[df["close_time"] < now]


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def macd(close: pd.Series) -> tuple[pd.Series, pd.Series]:
    line = ema(close, 12) - ema(close, 26)
    return line, ema(line, 9)


def vwap_rolling(df: pd.DataFrame, n: int = 24) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    return (tp * df["volume"]).rolling(n).sum() / df["volume"].rolling(n).sum()


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "close_time": "last"}
    return df.resample(rule).agg(agg).dropna()
