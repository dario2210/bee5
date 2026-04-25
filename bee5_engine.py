"""
Shared decision layer for bee5 regime switching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

Side = Literal["long", "short"]
Action = Literal["none", "open_long", "open_short", "close"]


@dataclass
class BarData:
    time: object
    open: float
    high: float
    low: float
    close: float
    volume: float
    ema50: float
    ema200: float
    ema50_flatness: float
    adx: float
    rsi: float
    atr: float
    bb_mid: float
    bb_upper: float
    bb_lower: float
    bb_width: float
    volume_sma20: float
    volume_ratio: float
    donchian_high_prev: float
    donchian_low_prev: float
    swing_low: float
    swing_high: float


@dataclass
class Signal:
    action: Action
    reason: str = ""
    side: Optional[Side] = None
    strategy: str = ""
    regime: str = "NEUTRAL"
    stop_price: float = np.nan
    target_price: float = np.nan
    tp1_price: float = np.nan
    trailing_trigger_price: float = np.nan
    trailing_distance: float = np.nan
    exit_price: Optional[float] = None
    meta: dict = field(default_factory=dict)


@dataclass
class PositionState:
    side: Side
    strategy: str
    regime: str
    entry_price: float
    entry_time: object
    qty: float
    capital_at_open: float
    stop_price: float
    target_price: float
    tp1_price: float
    trailing_trigger_price: float
    trailing_distance: float
    entry_atr: float
    risk_usd: float
    risk_per_unit: float
    entry_meta: dict = field(default_factory=dict)
    bars_in_position: int = 0
    best_price: float = np.nan
    trailing_active: bool = False


def _float(value) -> float:
    if value is None:
        return np.nan
    try:
        if np.isnan(value):
            return np.nan
    except TypeError:
        pass
    return float(value)


def _direction_allowed(params: dict, side: Side) -> bool:
    direction = str(params.get("trade_direction", "both")).lower()
    if direction == "long":
        return side == "long"
    if direction == "short":
        return side == "short"
    return True


def market_regime(bar: BarData, prev: BarData, params: dict) -> str:
    breakout_ready = (
        not np.isnan(prev.bb_width)
        and prev.bb_width <= float(params.get("bb_width_compression_max", 0.035))
        and not np.isnan(bar.volume_ratio)
        and bar.volume_ratio >= float(params.get("volume_spike_mult", 1.5))
        and (
            (not np.isnan(bar.donchian_high_prev) and bar.close > bar.donchian_high_prev)
            or (not np.isnan(bar.donchian_low_prev) and bar.close < bar.donchian_low_prev)
        )
    )
    if breakout_ready:
        return "BREAKOUT"

    trend_ready = (
        not np.isnan(bar.adx)
        and bar.adx > float(params.get("adx_trend_threshold", 25.0))
        and (
            (bar.ema50 > bar.ema200 and bar.close > bar.ema200)
            or (bar.ema50 < bar.ema200 and bar.close < bar.ema200)
        )
    )
    if trend_ready:
        return "TREND"

    range_ready = (
        not np.isnan(bar.adx)
        and bar.adx < float(params.get("adx_range_threshold", 20.0))
        and not np.isnan(bar.ema50_flatness)
        and bar.ema50_flatness <= float(params.get("ema_flatness_max", 0.006))
        and not np.isnan(bar.bb_width)
        and bar.bb_width <= float(params.get("bb_width_range_max", 0.055))
    )
    if range_ready:
        return "RANGE"

    return "NEUTRAL"


def _meta(bar: BarData, regime: str, strategy: str) -> dict:
    return {
        "regime": regime,
        "strategy": strategy,
        "atr": round(bar.atr, 4) if not np.isnan(bar.atr) else np.nan,
        "rsi": round(bar.rsi, 4) if not np.isnan(bar.rsi) else np.nan,
        "adx": round(bar.adx, 4) if not np.isnan(bar.adx) else np.nan,
        "ema50": round(bar.ema50, 4) if not np.isnan(bar.ema50) else np.nan,
        "ema200": round(bar.ema200, 4) if not np.isnan(bar.ema200) else np.nan,
        "bb_width": round(bar.bb_width, 6) if not np.isnan(bar.bb_width) else np.nan,
        "volume_ratio": round(bar.volume_ratio, 4) if not np.isnan(bar.volume_ratio) else np.nan,
    }


def _build_entry(
    side: Side,
    strategy: str,
    regime: str,
    bar: BarData,
    stop: float,
    target: float,
    tp1: float,
    trailing_trigger: float,
    trailing_distance: float,
    reason: str,
) -> Signal:
    if np.isnan(stop) or np.isnan(target) or stop <= 0.0 or target <= 0.0:
        return Signal(action="none")
    risk_per_unit = abs(bar.close - stop)
    if risk_per_unit <= 0.0:
        return Signal(action="none")
    return Signal(
        action="open_long" if side == "long" else "open_short",
        reason=reason,
        side=side,
        strategy=strategy,
        regime=regime,
        stop_price=float(stop),
        target_price=float(target),
        tp1_price=float(tp1),
        trailing_trigger_price=float(trailing_trigger),
        trailing_distance=float(trailing_distance),
        meta=_meta(bar, regime, strategy),
    )


def _trend_signal(bar: BarData, prev: BarData, params: dict, regime: str) -> Signal:
    rsi_min = float(params.get("trend_rsi_min", 40.0))
    rsi_max = float(params.get("trend_rsi_max", 55.0))
    pullback_pct = float(params.get("trend_pullback_pct", 0.004))
    stop_atr = float(params.get("trend_stop_atr_mult", 0.5))
    target_r = float(params.get("trend_target_r", 2.0))
    trail_atr = float(params.get("trend_trailing_atr_mult", 1.4))

    if any(np.isnan(v) for v in [bar.ema50, bar.ema200, bar.rsi, bar.atr]):
        return Signal(action="none")

    long_cond = (
        _direction_allowed(params, "long")
        and bar.ema50 > bar.ema200
        and bar.close > bar.ema200
        and bar.low <= bar.ema50 * (1.0 + pullback_pct)
        and bar.close > bar.ema50
        and rsi_min <= bar.rsi <= rsi_max
        and bar.close >= prev.close
    )
    if long_cond:
        swing = bar.swing_low if not np.isnan(bar.swing_low) else bar.low
        stop = min(swing, bar.low) - stop_atr * bar.atr
        risk = bar.close - stop
        return _build_entry(
            "long",
            "Trend Pullback",
            regime,
            bar,
            stop,
            bar.close + target_r * risk,
            bar.close + risk,
            bar.close + risk,
            trail_atr * bar.atr,
            "TREND_PULLBACK_LONG",
        )

    short_cond = (
        _direction_allowed(params, "short")
        and bar.ema50 < bar.ema200
        and bar.close < bar.ema200
        and bar.high >= bar.ema50 * (1.0 - pullback_pct)
        and bar.close < bar.ema50
        and (100.0 - rsi_max) <= bar.rsi <= (100.0 - rsi_min)
        and bar.close <= prev.close
    )
    if short_cond:
        swing = bar.swing_high if not np.isnan(bar.swing_high) else bar.high
        stop = max(swing, bar.high) + stop_atr * bar.atr
        risk = stop - bar.close
        return _build_entry(
            "short",
            "Trend Pullback",
            regime,
            bar,
            stop,
            bar.close - target_r * risk,
            bar.close - risk,
            bar.close - risk,
            trail_atr * bar.atr,
            "TREND_PULLBACK_SHORT",
        )

    return Signal(action="none")


def _range_signal(bar: BarData, params: dict, regime: str) -> Signal:
    stop_atr = float(params.get("range_stop_atr_mult", 1.2))
    target_mode = str(params.get("range_target", "middle")).lower()
    if any(np.isnan(v) for v in [bar.bb_lower, bar.bb_upper, bar.bb_mid, bar.rsi, bar.atr]):
        return Signal(action="none")

    if _direction_allowed(params, "long") and bar.low <= bar.bb_lower and bar.rsi < float(params.get("range_rsi_long", 30.0)):
        stop = bar.close - stop_atr * bar.atr
        risk = bar.close - stop
        target = bar.bb_upper if target_mode == "opposite" else bar.bb_mid
        if target <= bar.close:
            target = bar.close + risk
        return _build_entry(
            "long",
            "Range Reversion",
            regime,
            bar,
            stop,
            target,
            target,
            target,
            stop_atr * bar.atr,
            "RANGE_BB_RSI_LONG",
        )

    if _direction_allowed(params, "short") and bar.high >= bar.bb_upper and bar.rsi > float(params.get("range_rsi_short", 70.0)):
        stop = bar.close + stop_atr * bar.atr
        risk = stop - bar.close
        target = bar.bb_lower if target_mode == "opposite" else bar.bb_mid
        if target >= bar.close:
            target = bar.close - risk
        return _build_entry(
            "short",
            "Range Reversion",
            regime,
            bar,
            stop,
            target,
            target,
            target,
            stop_atr * bar.atr,
            "RANGE_BB_RSI_SHORT",
        )

    return Signal(action="none")


def _breakout_signal(bar: BarData, prev: BarData, params: dict, regime: str) -> Signal:
    if any(np.isnan(v) for v in [prev.bb_width, bar.volume_ratio, bar.atr]):
        return Signal(action="none")
    compression = prev.bb_width <= float(params.get("bb_width_compression_max", 0.035))
    volume_spike = bar.volume_ratio >= float(params.get("volume_spike_mult", 1.5))
    if not (compression and volume_spike):
        return Signal(action="none")

    stop_atr = float(params.get("breakout_stop_atr_mult", 1.0))
    target_r = float(params.get("breakout_target_r", 3.0))
    trigger_r = float(params.get("breakout_trail_trigger_r", 1.5))
    trail_atr = float(params.get("breakout_trailing_atr_mult", 1.6))

    if _direction_allowed(params, "long") and not np.isnan(bar.donchian_high_prev) and bar.close > bar.donchian_high_prev:
        stop = bar.close - stop_atr * bar.atr
        risk = bar.close - stop
        return _build_entry(
            "long",
            "Donchian Breakout",
            regime,
            bar,
            stop,
            bar.close + target_r * risk,
            bar.close + trigger_r * risk,
            bar.close + trigger_r * risk,
            trail_atr * bar.atr,
            "DONCHIAN_BREAKOUT_LONG",
        )

    if _direction_allowed(params, "short") and not np.isnan(bar.donchian_low_prev) and bar.close < bar.donchian_low_prev:
        stop = bar.close + stop_atr * bar.atr
        risk = stop - bar.close
        return _build_entry(
            "short",
            "Donchian Breakout",
            regime,
            bar,
            stop,
            bar.close - target_r * risk,
            bar.close - trigger_r * risk,
            bar.close - trigger_r * risk,
            trail_atr * bar.atr,
            "DONCHIAN_BREAKOUT_SHORT",
        )

    return Signal(action="none")


def generate_entry_signal(
    bar: BarData,
    prev_bar: BarData,
    params: dict,
    position: Optional[PositionState],
) -> Signal:
    if position is not None:
        return Signal(action="none")
    if any(np.isnan(v) for v in [bar.close, bar.atr, bar.adx, bar.rsi]):
        return Signal(action="none")

    regime = market_regime(bar, prev_bar, params)
    if regime == "BREAKOUT":
        return _breakout_signal(bar, prev_bar, params, regime)
    if regime == "TREND":
        return _trend_signal(bar, prev_bar, params, regime)
    if regime == "RANGE":
        return _range_signal(bar, params, regime)
    return Signal(action="none", regime=regime)


def generate_exit_signal(
    bar: BarData,
    prev_bar: BarData,
    params: dict,
    position: PositionState,
) -> Signal:
    position.bars_in_position += 1
    max_bars = int(params.get("max_bars_in_trade", 0) or 0)

    if position.side == "long":
        position.best_price = max(
            position.best_price if not np.isnan(position.best_price) else position.entry_price,
            bar.high,
        )
        if not position.trailing_active and bar.high >= position.trailing_trigger_price:
            position.trailing_active = True
        if position.trailing_active and not np.isnan(position.trailing_distance):
            position.stop_price = max(position.stop_price, position.best_price - position.trailing_distance)
        if bar.low <= position.stop_price:
            return Signal(action="close", reason="STOP_OR_TRAIL", exit_price=position.stop_price)
        if bar.high >= position.target_price:
            return Signal(action="close", reason="TAKE_PROFIT", exit_price=position.target_price)
    else:
        position.best_price = min(
            position.best_price if not np.isnan(position.best_price) else position.entry_price,
            bar.low,
        )
        if not position.trailing_active and bar.low <= position.trailing_trigger_price:
            position.trailing_active = True
        if position.trailing_active and not np.isnan(position.trailing_distance):
            position.stop_price = min(position.stop_price, position.best_price + position.trailing_distance)
        if bar.high >= position.stop_price:
            return Signal(action="close", reason="STOP_OR_TRAIL", exit_price=position.stop_price)
        if bar.low <= position.target_price:
            return Signal(action="close", reason="TAKE_PROFIT", exit_price=position.target_price)

    if max_bars > 0 and position.bars_in_position >= max_bars:
        return Signal(action="close", reason="TIME_STOP", exit_price=bar.close)

    return Signal(action="none")


def apply_slippage(
    price: float,
    side: Side,
    action: str,
    slippage_bps: float = 0.0,
    spread_bps: float = 0.0,
) -> float:
    total_bps = slippage_bps + spread_bps / 2.0
    if total_bps == 0.0:
        return float(price)
    factor = total_bps / 10_000.0
    opening = action == "open"
    if (side == "long" and opening) or (side == "short" and not opening):
        return float(price) * (1.0 + factor)
    return float(price) * (1.0 - factor)


def compute_trade_close(
    entry_price: float,
    exit_price: float,
    side: Side,
    qty: float,
    fee_rate: float,
) -> dict:
    if side == "long":
        gross_pnl = (exit_price - entry_price) * qty
    else:
        gross_pnl = (entry_price - exit_price) * qty
    entry_notional = abs(entry_price * qty)
    exit_notional = abs(exit_price * qty)
    fee_usd = (entry_notional + exit_notional) * fee_rate
    pnl = gross_pnl - fee_usd
    return {
        "gross_pnl": gross_pnl,
        "fee_usd": fee_usd,
        "pnl": pnl,
        "entry_notional": entry_notional,
        "exit_notional": exit_notional,
    }


def bar_from_row(row, params: dict) -> BarData:
    donchian_len = int(params.get("donchian_len", 24) or 24)
    return BarData(
        time=row["time"],
        open=_float(row.get("open")),
        high=_float(row.get("high")),
        low=_float(row.get("low")),
        close=_float(row.get("close")),
        volume=_float(row.get("volume")),
        ema50=_float(row.get("ema50")),
        ema200=_float(row.get("ema200")),
        ema50_flatness=_float(row.get("ema50_flatness")),
        adx=_float(row.get("adx", row.get("adx_14"))),
        rsi=_float(row.get("rsi", row.get("rsi_14"))),
        atr=_float(row.get("atr", row.get("atr_14"))),
        bb_mid=_float(row.get("bb_mid")),
        bb_upper=_float(row.get("bb_upper")),
        bb_lower=_float(row.get("bb_lower")),
        bb_width=_float(row.get("bb_width")),
        volume_sma20=_float(row.get("volume_sma20")),
        volume_ratio=_float(row.get("volume_ratio")),
        donchian_high_prev=_float(row.get(f"donchian_high_{donchian_len}_prev")),
        donchian_low_prev=_float(row.get(f"donchian_low_{donchian_len}_prev")),
        swing_low=_float(row.get("swing_low_5")),
        swing_high=_float(row.get("swing_high_5")),
    )
