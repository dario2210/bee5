"""
Paper runner for bee5.

The dashboard and backtester share the same engine. This runner keeps a small
JSON state file and processes only fully closed candles.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from bee5_binance import update_csv_cache
from bee5_data import load_klines, prepare_indicators
from bee5_engine import (
    PositionState,
    Signal,
    apply_slippage,
    bar_from_row,
    compute_trade_close,
    generate_entry_signal,
    generate_exit_signal,
)
from bee5_params import (
    BINANCE_INTERVAL,
    BINANCE_MARKET,
    BINANCE_START_DATE,
    BINANCE_SYMBOL,
    CSV_PATH,
    FEE_RATE,
    INITIAL_CAPITAL,
    load_params,
)

STATE_FILE = "bee5_live_state.json"
TRADES_LOG = "bee5_live_trades.jsonl"
LOG_FILE = "bee5_live_runner.log"
LOOP_SLEEP_SEC = 60

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("bee5_live")


def load_state() -> dict:
    if not Path(STATE_FILE).exists():
        return {
            "position": None,
            "capital": INITIAL_CAPITAL,
            "last_bar_time": None,
            "paused": False,
            "mode": "paper",
        }
    with open(STATE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, default=str)


def log_trade(trade: dict) -> None:
    with open(TRADES_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(trade, default=str) + "\n")


def position_from_state(state: dict) -> PositionState | None:
    raw = state.get("position")
    if not raw:
        return None
    return PositionState(
        side=raw["side"],
        strategy=raw["strategy"],
        regime=raw["regime"],
        entry_price=float(raw["entry_price"]),
        entry_time=raw["entry_time"],
        qty=float(raw["qty"]),
        capital_at_open=float(raw["capital_at_open"]),
        stop_price=float(raw["stop_price"]),
        target_price=float(raw["target_price"]),
        tp1_price=float(raw.get("tp1_price", raw["target_price"])),
        trailing_trigger_price=float(raw.get("trailing_trigger_price", raw["target_price"])),
        trailing_distance=float(raw.get("trailing_distance", np.nan)),
        entry_atr=float(raw.get("entry_atr", np.nan)),
        risk_usd=float(raw.get("risk_usd", 0.0)),
        risk_per_unit=float(raw.get("risk_per_unit", 0.0)),
        entry_meta=raw.get("entry_meta", {}),
        bars_in_position=int(raw.get("bars_in_position", 0)),
        best_price=float(raw.get("best_price", raw["entry_price"])),
        trailing_active=bool(raw.get("trailing_active", False)),
    )


def position_to_state(state: dict, position: PositionState | None) -> None:
    if position is None:
        state["position"] = None
        return
    state["position"] = {
        "side": position.side,
        "strategy": position.strategy,
        "regime": position.regime,
        "entry_price": position.entry_price,
        "entry_time": str(position.entry_time),
        "qty": position.qty,
        "capital_at_open": position.capital_at_open,
        "stop_price": position.stop_price,
        "target_price": position.target_price,
        "tp1_price": position.tp1_price,
        "trailing_trigger_price": position.trailing_trigger_price,
        "trailing_distance": position.trailing_distance,
        "entry_atr": position.entry_atr,
        "risk_usd": position.risk_usd,
        "risk_per_unit": position.risk_per_unit,
        "entry_meta": position.entry_meta,
        "bars_in_position": position.bars_in_position,
        "best_price": position.best_price,
        "trailing_active": position.trailing_active,
    }


def position_size(signal, entry_price: float, capital: float, params: dict) -> tuple[float, float, float]:
    risk_usd = capital * float(params.get("risk_pct", 0.0075))
    risk_per_unit = abs(entry_price - signal.stop_price)
    if risk_usd <= 0.0 or risk_per_unit <= 0.0:
        return 0.0, 0.0, 0.0
    qty = risk_usd / risk_per_unit
    max_notional = capital * float(params.get("max_notional_pct", 1.0))
    if qty * entry_price > max_notional:
        qty = max_notional / entry_price
        risk_usd = qty * risk_per_unit
    return qty, risk_usd, risk_per_unit


def process_latest_bar(params: dict, state: dict) -> None:
    update_csv_cache(CSV_PATH, BINANCE_SYMBOL, BINANCE_INTERVAL, BINANCE_START_DATE, BINANCE_MARKET, verbose=False)
    df = prepare_indicators(load_klines(CSV_PATH))
    if len(df) < 3:
        return
    bar = bar_from_row(df.iloc[-2], params)
    prev = bar_from_row(df.iloc[-3], params)
    bar_time = str(bar.time)
    if state.get("last_bar_time") == bar_time:
        return
    if state.get("paused"):
        log.info("[PAUSED] Runner paused in state file.")
        return

    capital = float(state.get("capital", INITIAL_CAPITAL))
    position = position_from_state(state)

    if position is not None:
        sig = generate_exit_signal(bar, prev, params, position)
        if sig.action == "close":
            raw_exit = sig.exit_price if sig.exit_price is not None else bar.close
            exit_price = apply_slippage(raw_exit, position.side, "close", params.get("slippage_bps", 0.0), params.get("spread_bps", 0.0))
            result = compute_trade_close(position.entry_price, exit_price, position.side, position.qty, float(params.get("fee_rate", FEE_RATE)))
            capital += result["pnl"]
            trade = {
                "ts": bar_time,
                "side": position.side,
                "strategy": position.strategy,
                "regime": position.regime,
                "entry_price": position.entry_price,
                "exit_price": exit_price,
                "pnl_usd": result["pnl"],
                "fee_usd": result["fee_usd"],
                "reason": sig.reason,
                "capital": capital,
                "mode": state.get("mode", "paper"),
            }
            log_trade(trade)
            log.info("[CLOSE] %s %s pnl=%.2f capital=%.2f", position.side, position.strategy, result["pnl"], capital)
            position = None
        position_to_state(state, position)

    if state.get("position") is None:
        sig = generate_entry_signal(bar, prev, params, None)
        if sig.action in ("open_long", "open_short"):
            side = "long" if sig.action == "open_long" else "short"
            entry_price = apply_slippage(bar.close, side, "open", params.get("slippage_bps", 0.0), params.get("spread_bps", 0.0))
            qty, risk_usd, risk_per_unit = position_size(sig, entry_price, capital, params)
            if qty > 0:
                position = PositionState(
                    side=side,
                    strategy=sig.strategy,
                    regime=sig.regime,
                    entry_price=entry_price,
                    entry_time=bar_time,
                    qty=qty,
                    capital_at_open=capital,
                    stop_price=sig.stop_price,
                    target_price=sig.target_price,
                    tp1_price=sig.tp1_price,
                    trailing_trigger_price=sig.trailing_trigger_price,
                    trailing_distance=sig.trailing_distance,
                    entry_atr=bar.atr,
                    risk_usd=risk_usd,
                    risk_per_unit=risk_per_unit,
                    entry_meta=dict(sig.meta or {}),
                    best_price=entry_price,
                )
                position_to_state(state, position)
                log.info("[OPEN] %s %s @ %.2f stop=%.2f target=%.2f", side, sig.strategy, entry_price, sig.stop_price, sig.target_price)

    state["capital"] = capital
    state["last_bar_time"] = bar_time
    save_state(state)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--sleep", type=int, default=LOOP_SLEEP_SEC)
    args = parser.parse_args()
    params = load_params()
    state = load_state()
    while True:
        try:
            process_latest_bar(params, state)
        except Exception as exc:
            log.exception("Runner error: %r", exc)
        if args.once:
            break
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()
