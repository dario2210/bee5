"""
Command line runner for bee5.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from bee5_binance import update_csv_cache
from bee5_data import load_klines, prepare_indicators
from bee5_params import (
    BINANCE_INTERVAL,
    BINANCE_MARKET,
    BINANCE_START_DATE,
    BINANCE_SYMBOL,
    CSV_PATH,
    DEFAULT_PARAMS,
    INITIAL_CAPITAL,
    LIVE_DAYS,
    OPT_DAYS,
    load_params,
    save_params,
)
from bee5_stats import breakdown_by_regime, breakdown_by_side, breakdown_by_strategy, compute_stats
from bee5_strategy import Bee5Strategy
from bee5_wfo import walk_forward_optimization


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _load_or_update(update: bool) -> pd.DataFrame:
    if update or not Path(CSV_PATH).exists():
        update_csv_cache(
            CSV_PATH,
            symbol=BINANCE_SYMBOL,
            interval=BINANCE_INTERVAL,
            start_date=BINANCE_START_DATE,
            market=BINANCE_MARKET,
            verbose=True,
        )
    return prepare_indicators(load_klines(CSV_PATH))


def _save_outputs(prefix: str, trades: pd.DataFrame, equity: pd.DataFrame, stats: dict, windows: pd.DataFrame | None = None) -> None:
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    stamp = _timestamp()
    trades.to_csv(out_dir / f"{prefix}_trades_{stamp}.csv", index=False)
    equity.to_csv(out_dir / f"{prefix}_equity_{stamp}.csv", index=False)
    pd.Series(stats).to_json(out_dir / f"{prefix}_stats_{stamp}.json", indent=2, date_format="iso")
    if windows is not None and not windows.empty:
        windows.to_csv(out_dir / f"{prefix}_windows_{stamp}.csv", index=False)


def run_backtest(args) -> None:
    params = load_params() if args.use_wfo_params else dict(DEFAULT_PARAMS)
    df = _load_or_update(args.update_data)
    trades, equity, final_cap = Bee5Strategy(params).run(df, args.initial_capital)
    stats = compute_stats(trades, equity, args.initial_capital)
    print(f"Final capital: {final_cap:,.2f} USD")
    if not trades.empty:
        print("\nBy strategy")
        print(breakdown_by_strategy(trades).to_string(index=False))
        print("\nBy regime")
        print(breakdown_by_regime(trades).to_string(index=False))
        print("\nBy side")
        print(breakdown_by_side(trades).to_string(index=False))
    _save_outputs("backtest", trades, equity, stats)


def run_wfo(args) -> None:
    params = load_params() if args.use_wfo_params else dict(DEFAULT_PARAMS)
    df = _load_or_update(args.update_data)
    trades, equity, windows, final_cap, stopped, best_params = walk_forward_optimization(
        df,
        interval=BINANCE_INTERVAL,
        score_mode=args.score_mode,
        opt_days=args.opt_days,
        live_days=args.live_days,
        initial_capital=args.initial_capital,
        base_params=params,
    )
    stats = compute_stats(trades, equity, args.initial_capital)
    if best_params:
        save_params(best_params)
    print(f"Final capital: {final_cap:,.2f} USD | stopped={stopped}")
    _save_outputs("wfo", trades, equity, stats, windows)


def main() -> None:
    parser = argparse.ArgumentParser(description="bee5 meta-strategy runner")
    parser.add_argument("--mode", choices=["backtest", "wfo"], default="backtest")
    parser.add_argument("--update-data", action="store_true")
    parser.add_argument("--use-wfo-params", action="store_true")
    parser.add_argument("--initial-capital", type=float, default=INITIAL_CAPITAL)
    parser.add_argument("--score-mode", choices=["balanced", "defensive", "return_only"], default="balanced")
    parser.add_argument("--opt-days", type=int, default=OPT_DAYS)
    parser.add_argument("--live-days", type=int, default=LIVE_DAYS)
    args = parser.parse_args()
    if args.mode == "backtest":
        run_backtest(args)
    else:
        run_wfo(args)


if __name__ == "__main__":
    main()
