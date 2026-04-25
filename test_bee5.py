from __future__ import annotations

import numpy as np
import pandas as pd

from bee5_data import prepare_indicators
from bee5_engine import generate_entry_signal, market_regime, bar_from_row
from bee5_params import DEFAULT_PARAMS
from bee5_strategy import Bee5Strategy


def make_df(n: int = 360) -> pd.DataFrame:
    t = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    trend = np.linspace(1800, 2300, n)
    wave = np.sin(np.arange(n) / 12.0) * 25
    close = trend + wave
    open_ = close + np.random.default_rng(7).normal(0, 2, n)
    high = np.maximum(open_, close) + 8
    low = np.minimum(open_, close) - 8
    volume = np.full(n, 1000.0)
    return pd.DataFrame(
        {
            "time": t,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def test_prepare_indicators_adds_brief_columns():
    df = prepare_indicators(make_df())
    for col in [
        "ema50",
        "ema200",
        "adx",
        "atr",
        "rsi",
        "bb_upper",
        "bb_lower",
        "volume_sma20",
        "donchian_high_24_prev",
        "donchian_low_48_prev",
    ]:
        assert col in df.columns


def test_regime_and_backtest_are_stable():
    params = dict(DEFAULT_PARAMS)
    params["adx_trend_threshold"] = 5.0
    df = prepare_indicators(make_df())
    bar = bar_from_row(df.iloc[-1], params)
    prev = bar_from_row(df.iloc[-2], params)
    assert market_regime(bar, prev, params) in {"TREND", "RANGE", "BREAKOUT", "NEUTRAL"}
    signal = generate_entry_signal(bar, prev, params, None)
    assert signal.action in {"none", "open_long", "open_short"}
    trades, equity, final_cap = Bee5Strategy(params).run(df, 10_000.0)
    assert not equity.empty
    assert final_cap > 0
    assert set(["time", "equity"]).issubset(equity.columns)
