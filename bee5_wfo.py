"""
Walk-forward optimization for bee5.
"""

from __future__ import annotations

from itertools import product
from typing import Optional

import pandas as pd

from bee5_binance import wfo_bars
from bee5_params import (
    ADX_RANGE_GRID,
    ADX_TREND_GRID,
    BB_WIDTH_COMPRESSION_GRID,
    BB_WIDTH_RANGE_GRID,
    BINANCE_INTERVAL,
    DEFAULT_PARAMS,
    DONCHIAN_LEN_GRID,
    INITIAL_CAPITAL,
    LIVE_DAYS,
    OPT_DAYS,
    RISK_PCT_GRID,
    TREND_RSI_MAX_GRID,
    TREND_RSI_MIN_GRID,
    VOLUME_SPIKE_GRID,
)
from bee5_strategy import Bee5Strategy
from bee5_wfo_scoring import score_params


def _clean_grid(values, fallback, caster):
    source = fallback if values is None or len(values) == 0 else values
    cleaned = []
    for value in source:
        casted = caster(value)
        if casted not in cleaned:
            cleaned.append(casted)
    return cleaned


def get_latest_best_params(path: str = "bee5_wfo_best_params.json") -> dict:
    from bee5_params import load_params

    return load_params()


def walk_forward_optimization(
    df: pd.DataFrame,
    interval: str = BINANCE_INTERVAL,
    score_mode: str = "balanced",
    verbose: bool = True,
    on_window_done=None,
    on_combo_progress=None,
    should_stop=None,
    opt_days: int = OPT_DAYS,
    live_days: int = LIVE_DAYS,
    initial_capital: float = INITIAL_CAPITAL,
    base_params: Optional[dict] = None,
    grid_overrides: Optional[dict] = None,
):
    opt_bars, live_bars = wfo_bars(interval, opt_days, live_days)
    base = dict(DEFAULT_PARAMS)
    if base_params:
        base.update(base_params)
    grid_overrides = grid_overrides or {}

    grids = {
        "adx_trend_threshold": _clean_grid(grid_overrides.get("adx_trend_threshold"), ADX_TREND_GRID, float),
        "adx_range_threshold": _clean_grid(grid_overrides.get("adx_range_threshold"), ADX_RANGE_GRID, float),
        "bb_width_range_max": _clean_grid(grid_overrides.get("bb_width_range_max"), BB_WIDTH_RANGE_GRID, float),
        "bb_width_compression_max": _clean_grid(grid_overrides.get("bb_width_compression_max"), BB_WIDTH_COMPRESSION_GRID, float),
        "volume_spike_mult": _clean_grid(grid_overrides.get("volume_spike_mult"), VOLUME_SPIKE_GRID, float),
        "donchian_len": _clean_grid(grid_overrides.get("donchian_len"), DONCHIAN_LEN_GRID, int),
        "risk_pct": _clean_grid(grid_overrides.get("risk_pct"), RISK_PCT_GRID, float),
        "trend_rsi_min": _clean_grid(grid_overrides.get("trend_rsi_min"), TREND_RSI_MIN_GRID, float),
        "trend_rsi_max": _clean_grid(grid_overrides.get("trend_rsi_max"), TREND_RSI_MAX_GRID, float),
    }

    grid_names = list(grids)
    grid_values = [grids[name] for name in grid_names]
    combo_total = 1
    for values in grid_values:
        combo_total *= max(1, len(values))

    n = len(df)
    start = 0
    window_id = 0
    current_capital = float(initial_capital)
    all_live_trades: list[pd.DataFrame] = []
    global_equity: pd.DataFrame | None = None
    window_stats: list[dict] = []
    stopped = False
    latest_best_params = None
    total_windows = max(0, (n - opt_bars) // live_bars)

    if verbose:
        print(
            f"[WFO] candles={n} | windows~={total_windows} | opt={opt_days}d | "
            f"live={live_days}d | combos/window={combo_total}"
        )

    while start + opt_bars + live_bars <= n:
        if should_stop is not None and should_stop():
            stopped = True
            break

        opt_slice = df.iloc[start : start + opt_bars].copy()
        live_slice = df.iloc[start + opt_bars : start + opt_bars + live_bars].copy()
        best_score = -1e12
        best_params = None
        best_opt_trades = None
        best_opt_equity = None
        best_opt_cap = initial_capital

        if on_combo_progress:
            on_combo_progress(window_id, total_windows, 0, combo_total)

        for combo_idx, values in enumerate(product(*grid_values), start=1):
            if should_stop is not None and should_stop():
                stopped = True
                break
            params = dict(base)
            params.update(dict(zip(grid_names, values)))
            if params["trend_rsi_min"] >= params["trend_rsi_max"]:
                continue
            trades, equity, final_cap = Bee5Strategy(params).run(opt_slice, initial_capital)
            score = score_params(trades, equity, final_cap, initial_capital, score_mode)
            if score > best_score:
                best_score = score
                best_params = params
                best_opt_trades = trades
                best_opt_equity = equity
                best_opt_cap = final_cap
            if on_combo_progress and (combo_idx == combo_total or combo_idx % max(1, combo_total // 20) == 0):
                on_combo_progress(window_id, total_windows, combo_idx, combo_total)

        if stopped:
            break
        if best_params is None:
            break

        live_trades, live_equity, live_cap = Bee5Strategy(best_params).run(live_slice, current_capital)
        live_return_pct = (live_cap / current_capital - 1.0) * 100.0 if current_capital else 0.0
        current_capital = live_cap
        latest_best_params = dict(best_params)

        if not live_trades.empty:
            live_trades = live_trades.copy()
            live_trades["window_id"] = window_id
            all_live_trades.append(live_trades)

        live_equity = live_equity.copy()
        live_equity["window_id"] = window_id
        global_equity = live_equity if global_equity is None else pd.concat([global_equity, live_equity], ignore_index=True)

        row = {
            "window_id": window_id,
            "opt_start": opt_slice["time"].iloc[0],
            "opt_end": opt_slice["time"].iloc[-1],
            "live_start": live_slice["time"].iloc[0],
            "live_end": live_slice["time"].iloc[-1],
            "best_score": best_score,
            "opt_final_capital": best_opt_cap,
            "live_final_capital": live_cap,
            "live_return_pct": live_return_pct,
            "n_trades_opt": 0 if best_opt_trades is None else len(best_opt_trades),
            "n_trades_live": len(live_trades),
        }
        for name in grid_names:
            row[f"best_{name}"] = best_params[name]
        window_stats.append(row)

        if on_window_done:
            on_window_done(row)
        if verbose:
            print(
                f"[WFO] window={window_id} score={best_score:.2f} "
                f"live_ret={live_return_pct:.2f}% trades={len(live_trades)}"
            )

        start += live_bars
        window_id += 1

    trades_df = pd.concat(all_live_trades, ignore_index=True) if all_live_trades else pd.DataFrame()
    equity_df = global_equity if global_equity is not None else pd.DataFrame(columns=["time", "equity"])
    windows_df = pd.DataFrame(window_stats)
    return trades_df, equity_df, windows_df, current_capital, stopped, latest_best_params
