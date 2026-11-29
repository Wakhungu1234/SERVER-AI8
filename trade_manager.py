"""
Trade management helpers – risk, levels, outcome recording.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import logging

from config import (
    SCALP_TP_ATR, SCALP_SL_ATR, SCALP_MIN_RR,
    RISK_PERCENT, DEFAULT_LOT, MAX_POSITIONS
)
from feature_engine import FeatureVector

logger = logging.getLogger("trade_manager")


@dataclass
class TradeLevels:
    entry: float
    sl: float
    tp: float
    is_scalp: bool
    lots: float
    risk_reward: float


def compute_levels(
    direction: int,
    price: float,          # ask for buy, bid for sell
    atr: float,
    digits: int = 5,
    is_scalp: bool = True,
    structure_sl: Optional[float] = None,
    structure_tp: Optional[float] = None,
) -> Optional[TradeLevels]:
    if direction == 0 or atr <= 0 or price <= 0:
        return None

    sl_mult = SCALP_SL_ATR if is_scalp else 1.5
    tp_mult = SCALP_TP_ATR if is_scalp else 2.4

    sl_dist = atr * sl_mult
    tp_dist = atr * tp_mult
    if is_scalp and tp_dist < sl_dist * SCALP_MIN_RR:
        tp_dist = sl_dist * SCALP_MIN_RR

    if direction > 0:
        sl = price - sl_dist
        tp = price + tp_dist
        if structure_sl and structure_sl < price:
            # Prefer structure SL if tighter but still valid
            if price - structure_sl < sl_dist * 1.4:
                sl = structure_sl
        if structure_tp and structure_tp > price:
            tp = max(tp, structure_tp)
    else:
        sl = price + sl_dist
        tp = price - tp_dist
        if structure_sl and structure_sl > price:
            if structure_sl - price < sl_dist * 1.4:
                sl = structure_sl
        if structure_tp and structure_tp < price:
            tp = min(tp, structure_tp)

    # Round
    factor = 10 ** digits
    sl = round(sl * factor) / factor
    tp = round(tp * factor) / factor
    entry = round(price * factor) / factor

    rr = abs(tp - entry) / max(abs(entry - sl), 1e-8)
    return TradeLevels(
        entry=entry,
        sl=sl,
        tp=tp,
        is_scalp=is_scalp,
        lots=DEFAULT_LOT,
        risk_reward=float(rr),
    )


def suggest_position_size(
    equity: float,
    entry: float,
    sl: float,
    risk_pct: float = RISK_PERCENT,
    tick_size: float = 0.0001,
    tick_value: float = 1.0,
) -> float:
    if equity <= 0 or abs(entry - sl) < 1e-8:
        return DEFAULT_LOT
    risk_money = equity * (risk_pct / 100.0)
    distance_ticks = abs(entry - sl) / max(tick_size, 1e-8)
    if distance_ticks <= 0 or tick_value <= 0:
        return DEFAULT_LOT
    lots = risk_money / (distance_ticks * tick_value)
    # Clamp
    lots = max(0.01, min(lots, 5.0))
    return round(lots, 2)


def should_be_scalp(fv: FeatureVector) -> bool:
    """Bias toward scalp when volatility is normal and MTF not strongly opposing."""
    if fv.volatility_regime > 1.8:
        return False
    if abs(fv.mtf_confluence) >= 0.9 and fv.local_direction != 0:
        # Strong higher-TF → allow swing
        if (fv.mtf_confluence > 0 and fv.local_direction > 0) or \
           (fv.mtf_confluence < 0 and fv.local_direction < 0):
            return False
    return True


def build_manage_advice(
    positions: List[Dict[str, Any]],
    bid: float,
    ask: float,
    atr: float,
) -> Dict[str, Any]:
    """Simple server-side management suggestions."""
    advice = {
        "close_all": False,
        "partial_close": False,
        "move_to_be": False,
        "tighten_trail": False,
        "reason": "ok",
        "actions": []
    }
    if not positions or atr <= 0:
        return advice

    for p in positions:
        typ = p.get("type", "BUY")
        open_price = float(p.get("open", 0))
        sl = float(p.get("sl", 0))
        profit = float(p.get("profit", 0))
        bars = int(p.get("bars", 0))
        ticket = p.get("ticket")

        # Scalp max hold
        if bars >= 14:
            advice["actions"].append({"ticket": ticket, "action": "close", "reason": "max hold"})
            continue

        # Move to BE
        if typ == "BUY" and bid - open_price >= atr * 0.75:
            if sl < open_price:
                advice["move_to_be"] = True
                advice["actions"].append({"ticket": ticket, "action": "be"})
        if typ == "SELL" and open_price - ask >= atr * 0.75:
            if sl == 0 or sl > open_price:
                advice["move_to_be"] = True
                advice["actions"].append({"ticket": ticket, "action": "be"})

        # Partial on good profit
        if profit > 0 and abs(bid - open_price) >= atr * 1.1:
            advice["partial_close"] = True

    if advice["actions"]:
        advice["reason"] = f"{len(advice['actions'])} actions"
    return advice