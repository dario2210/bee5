"""
Walk-forward scoring for bee5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def score_params(
    trades: pd.DataFrame,
    equity: pd.DataFrame,
    final_capital: float,
    initial_capital: float,
    mode: str = "balanced",
    min_trades: int = 30,
) -> float:
    if trades is None or trades.empty or equity is None or equity.empty:
        return -9999.0

    n = len(trades)
    ret_pct = (final_capital / initial_capital - 1.0) * 100.0
    wins = trades[trades["pnl"] > 0]["pnl"].sum()
    losses = trades[trades["pnl"] <= 0]["pnl"].sum()
    pf = wins / abs(losses) if losses < 0 else 0.0

    eq = pd.to_numeric(equity["equity"], errors="coerce").to_numpy()
    run_max = np.maximum.accumulate(eq)
    dd = (eq - run_max) / np.where(run_max == 0, np.nan, run_max)
    max_dd_pct = np.nanmin(dd) * 100.0

    r = pd.to_numeric(trades.get("r_multiple", pd.Series(dtype="float64")), errors="coerce").dropna()
    avg_r = r.mean() if len(r) else 0.0

    if pf < 1.3:
        pf_penalty = (1.3 - pf) * 20.0
    else:
        pf_penalty = 0.0
    dd_penalty = max(0.0, abs(max_dd_pct) - 20.0) * 3.0
    trade_penalty = max(0, min_trades - n) * 0.65

    smoothness = 0.0
    if len(eq) > 3:
        changes = pd.Series(eq).pct_change().dropna()
        smoothness = -changes.std(ddof=1) * 100.0 if len(changes) > 1 else 0.0

    if mode == "defensive":
        return ret_pct * 0.5 + min(pf, 3.0) * 6.0 + avg_r * 3.0 + smoothness - dd_penalty * 1.5 - pf_penalty - trade_penalty
    if mode == "return_only":
        return ret_pct - pf_penalty - dd_penalty - trade_penalty
    return ret_pct + min(pf, 3.0) * 5.0 + avg_r * 4.0 + smoothness - dd_penalty - pf_penalty - trade_penalty
