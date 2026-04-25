"""
OHLCV loading and indicator preparation for bee5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bee5_params import (
    ADX_LEN,
    ATR_LEN,
    BB_LEN,
    BB_STD,
    DONCHIAN_LEN_GRID,
    EMA_FAST_LEN,
    EMA_SLOW_LEN,
    RSI_LEN,
    VOLUME_SMA_LEN,
)


def _ema(series: pd.Series, length: int) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").ewm(span=int(length), adjust=False).mean()


def _atr(df: pd.DataFrame, length: int = ATR_LEN) -> pd.Series:
    prev_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1.0 / max(int(length), 1), adjust=False).mean()


def _rsi(close: pd.Series, length: int = RSI_LEN) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / max(int(length), 1), adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / max(int(length), 1), adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _adx(df: pd.DataFrame, length: int = ADX_LEN) -> tuple[pd.Series, pd.Series, pd.Series]:
    high = df["high"]
    low = df["low"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr = _atr(df, length).replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1.0 / max(int(length), 1), adjust=False
    ).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1.0 / max(int(length), 1), adjust=False
    ).mean() / atr
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)) * 100.0
    adx = dx.ewm(alpha=1.0 / max(int(length), 1), adjust=False).mean()
    return adx, plus_di, minus_di


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["ema50"] = _ema(df["close"], EMA_FAST_LEN)
    df["ema200"] = _ema(df["close"], EMA_SLOW_LEN)
    df["ema50_slope_24"] = (df["ema50"] - df["ema50"].shift(24)) / df["close"].replace(0.0, np.nan)
    df["ema50_flatness"] = df["ema50_slope_24"].abs()

    df["atr_14"] = _atr(df, ATR_LEN)
    df["atr"] = df["atr_14"]
    df["rsi_14"] = _rsi(df["close"], RSI_LEN)
    df["rsi"] = df["rsi_14"]

    adx, plus_di, minus_di = _adx(df, ADX_LEN)
    df["adx_14"] = adx
    df["adx"] = adx
    df["plus_di"] = plus_di
    df["minus_di"] = minus_di

    df["bb_mid"] = df["close"].rolling(BB_LEN).mean()
    bb_std = df["close"].rolling(BB_LEN).std(ddof=0)
    df["bb_upper"] = df["bb_mid"] + BB_STD * bb_std
    df["bb_lower"] = df["bb_mid"] - BB_STD * bb_std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"].replace(0.0, np.nan)
    df["bb_width_rank_120"] = df["bb_width"].rolling(120).rank(pct=True)

    df["volume_sma20"] = df["volume"].rolling(VOLUME_SMA_LEN).mean()
    df["volume_ratio"] = df["volume"] / df["volume_sma20"].replace(0.0, np.nan)

    donchian_lens = sorted(set([24, 48] + list(DONCHIAN_LEN_GRID)))
    for length in donchian_lens:
        high_col = f"donchian_high_{int(length)}"
        low_col = f"donchian_low_{int(length)}"
        df[high_col] = df["high"].rolling(int(length)).max()
        df[low_col] = df["low"].rolling(int(length)).min()
        df[f"{high_col}_prev"] = df[high_col].shift(1)
        df[f"{low_col}_prev"] = df[low_col].shift(1)

    df["swing_low_5"] = df["low"].rolling(5).min().shift(1)
    df["swing_high_5"] = df["high"].rolling(5).max().shift(1)
    df["swing_low_10"] = df["low"].rolling(10).min().shift(1)
    df["swing_high_10"] = df["high"].rolling(10).max().shift(1)

    return df


def load_klines(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.rename(columns={c: c.lower() for c in df.columns}, inplace=True)

    if "open_time" in df.columns:
        col = df["open_time"]
        try:
            is_numeric = np.issubdtype(col.dtype, np.number)
        except TypeError:
            is_numeric = False
        if is_numeric:
            unit = "ms" if col.max() > 1e12 else "s"
            df["time"] = pd.to_datetime(col, unit=unit, utc=True)
        else:
            df["time"] = pd.to_datetime(col, utc=True, errors="coerce")
    elif "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    else:
        raise ValueError("Missing open_time / time column in CSV.")

    for col in ["open", "high", "low", "close", "volume"]:
        if col not in df.columns:
            raise ValueError(f"Missing '{col}' column in CSV.")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["time", "open", "high", "low", "close", "volume"])
    return df.sort_values("time").reset_index(drop=True)


def format_ts(ts) -> str:
    if pd.isna(ts):
        return "NaT"
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%d %H:%M")
