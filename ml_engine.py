"""
Machine Learning engine – adaptive scoring based on historical outcomes.
Uses XGBoost when available; falls back to weighted heuristic + online updates.
"""

from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
import numpy as np

from config import (
    ML_MODEL_PATH, FEATURE_HISTORY_PATH, TRADE_LOG_PATH,
    MIN_SAMPLES_TRAIN, RETRAIN_EVERY_N_TRADES, ONLINE_LEARNING,
    INITIAL_WEIGHTS, MIN_CONFIDENCE
)
from feature_engine import FeatureVector

logger = logging.getLogger("ml_engine")

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    logger.warning("xgboost not installed – using heuristic + online weights only")


FEATURE_KEYS = [
    "ema_alignment", "rsi_momentum", "macd_hist", "price_vs_ema_fast",
    "pattern_bull_score", "pattern_bear_score", "pattern_strength",
    "bos_direction", "choch_direction", "liquidity_sweep",
    "nearest_bull_ob_dist", "nearest_bear_ob_dist",
    "nearest_bull_fvg_dist", "nearest_bear_fvg_dist",
    "order_block_prox", "fvg_prox",
    "mtf1_trend", "mtf2_trend", "mtf_confluence",
    "volatility_regime", "spread_points", "rsi", "atr"
]


class AdaptiveWeights:
    """Simple online weight updater from closed trade outcomes."""

    def __init__(self, initial: Optional[Dict[str, float]] = None):
        self.weights = dict(initial or INITIAL_WEIGHTS)
        self.n_updates = 0

    def score(self, fv: FeatureVector, direction: int) -> float:
        """Return 0-1 score for the given direction."""
        if direction == 0:
            return 0.0

        s = 0.0
        total_w = 0.0

        def add(key: str, value: float, expected_sign: int):
            nonlocal s, total_w
            w = self.weights.get(key, 1.0)
            # value already signed; we want it to agree with direction
            contrib = value * expected_sign
            s += w * max(0.0, contrib)
            total_w += w

        sign = 1 if direction > 0 else -1

        add("ema_alignment", fv.ema_alignment, sign)
        add("rsi_momentum", fv.rsi_momentum, sign)
        add("macd_hist", np.sign(fv.macd_hist) * min(abs(fv.macd_hist) * 50, 1.0), sign)
        add("pattern_strength", (fv.pattern_bull_score - fv.pattern_bear_score) / 20.0, sign)
        add("bos_choch", (fv.bos_direction + fv.choch_direction) * 0.5, sign)
        add("liquidity_sweep", fv.liquidity_sweep, sign)
        add("order_block_prox", fv.order_block_prox, sign)
        add("fvg_prox", fv.fvg_prox, sign)
        add("mtf_confluence", fv.mtf_confluence, sign)
        # Prefer moderate volatility
        vol_pen = 1.0 - min(abs(fv.volatility_regime - 1.0), 1.0)
        s += self.weights.get("volatility_regime", 0.7) * vol_pen
        total_w += self.weights.get("volatility_regime", 0.7)

        if total_w <= 0:
            return 0.0
        return float(np.clip(s / total_w, 0.0, 0.98))

    def update_from_outcome(self, fv: FeatureVector, direction: int, pnl: float, rr: float):
        """Nudge weights based on whether the trade was good."""
        if direction == 0:
            return
        sign = 1 if direction > 0 else -1
        # Positive reward if profitable with decent RR
        reward = 1.0 if (pnl > 0 and rr >= 1.0) else (-0.6 if pnl < 0 else 0.1)
        lr = 0.04

        def nudge(key: str, value: float):
            if key not in self.weights:
                return
            # If feature agreed with direction and trade was good → increase weight
            agreement = value * sign
            delta = lr * reward * np.clip(agreement, -1.0, 1.0)
            self.weights[key] = float(np.clip(self.weights[key] + delta, 0.15, 2.5))

        nudge("ema_alignment", fv.ema_alignment)
        nudge("rsi_momentum", fv.rsi_momentum)
        nudge("pattern_strength", (fv.pattern_bull_score - fv.pattern_bear_score) / 20.0)
        nudge("bos_choch", (fv.bos_direction + fv.choch_direction) * 0.5)
        nudge("liquidity_sweep", fv.liquidity_sweep)
        nudge("order_block_prox", fv.order_block_prox)
        nudge("fvg_prox", fv.fvg_prox)
        nudge("mtf_confluence", fv.mtf_confluence)
        self.n_updates += 1


class MLEngine:
    def __init__(self):
        self.weights = AdaptiveWeights()
        self.model = None
        self.trade_count_since_train = 0
        self._load_model()
        self._load_weights()

    def _load_model(self):
        if not HAS_XGB:
            return
        path = Path(ML_MODEL_PATH)
        if path.exists():
            try:
                self.model = xgb.Booster()
                self.model.load_model(str(path))
                logger.info("Loaded XGBoost model from %s", path)
            except Exception as e:
                logger.warning("Could not load model: %s", e)
                self.model = None

    def _load_weights(self):
        wpath = Path(ML_MODEL_PATH).with_suffix(".weights.json")
        if wpath.exists():
            try:
                data = json.loads(wpath.read_text())
                self.weights.weights.update(data.get("weights", {}))
                self.weights.n_updates = data.get("n_updates", 0)
                logger.info("Loaded adaptive weights (%d updates)", self.weights.n_updates)
            except Exception as e:
                logger.warning("Weight load failed: %s", e)

    def save_weights(self):
        wpath = Path(ML_MODEL_PATH).with_suffix(".weights.json")
        wpath.write_text(json.dumps({
            "weights": self.weights.weights,
            "n_updates": self.weights.n_updates,
            "updated": datetime.utcnow().isoformat()
        }, indent=2))

    def predict(self, fv: FeatureVector) -> Tuple[int, float, str]:
        """
        Returns (direction, confidence, reason)
        direction: 1 BUY, -1 SELL, 0 HOLD
        """
        # Local direction hint
        local = fv.local_direction

        # Heuristic scores both sides
        buy_score = self.weights.score(fv, 1)
        sell_score = self.weights.score(fv, -1)

        # Optional XGBoost
        xgb_buy = xgb_sell = 0.0
        if self.model is not None and HAS_XGB:
            try:
                arr = fv.to_ml_array().reshape(1, -1)
                dmat = xgb.DMatrix(arr, feature_names=FEATURE_KEYS)
                # Model is trained for P(win | long) style; we run two oriented vectors
                proba = float(self.model.predict(dmat)[0])
                # Map proba to direction preference
                if local > 0:
                    xgb_buy = proba
                    xgb_sell = 1.0 - proba
                elif local < 0:
                    xgb_sell = proba
                    xgb_buy = 1.0 - proba
                else:
                    xgb_buy = proba * 0.5
                    xgb_sell = (1 - proba) * 0.5
            except Exception as e:
                logger.debug("XGB predict error: %s", e)

        # Blend
        final_buy = 0.55 * buy_score + 0.45 * xgb_buy
        final_sell = 0.55 * sell_score + 0.45 * xgb_sell

        # Prefer local direction if scores are close
        if local > 0:
            final_buy *= 1.08
        elif local < 0:
            final_sell *= 1.08

        # Spread / volatility filters
        if fv.spread_points > 40:
            final_buy *= 0.6
            final_sell *= 0.6
        if fv.volatility_regime > 2.2:
            final_buy *= 0.75
            final_sell *= 0.75

        if final_buy >= final_sell and final_buy >= MIN_CONFIDENCE:
            reason = self._reason(fv, 1)
            return 1, float(np.clip(final_buy, 0, 0.97)), reason
        if final_sell > final_buy and final_sell >= MIN_CONFIDENCE:
            reason = self._reason(fv, -1)
            return -1, float(np.clip(final_sell, 0, 0.97)), reason

        return 0, max(final_buy, final_sell), "HOLD – confidence below threshold"

    def _reason(self, fv: FeatureVector, direction: int) -> str:
        parts = []
        if direction > 0:
            if fv.ema_alignment > 0.3:
                parts.append("EMA bull")
            if fv.pattern_bull_score > fv.pattern_bear_score:
                parts.append(f"Pat:{fv.dominant_pattern or 'bull'}")
            if fv.bos_direction > 0:
                parts.append("BOS+")
            if fv.liquidity_sweep > 0:
                parts.append("Sweep+")
            if fv.order_block_prox > 0.3:
                parts.append("BullOB")
            if fv.mtf_confluence > 0:
                parts.append("MTF+")
        else:
            if fv.ema_alignment < -0.3:
                parts.append("EMA bear")
            if fv.pattern_bear_score > fv.pattern_bull_score:
                parts.append(f"Pat:{fv.dominant_pattern or 'bear'}")
            if fv.bos_direction < 0:
                parts.append("BOS-")
            if fv.liquidity_sweep < 0:
                parts.append("Sweep-")
            if fv.order_block_prox < -0.3:
                parts.append("BearOB")
            if fv.mtf_confluence < 0:
                parts.append("MTF-")
        return " | ".join(parts) if parts else "ML score"

    def record_outcome(
        self,
        features: Dict[str, Any],
        direction: int,
        pnl: float,
        rr: float,
        symbol: str = "",
        timeframe: str = "",
    ):
        """Call after a trade closes to improve the adaptive weights."""
        if not ONLINE_LEARNING:
            return
        try:
            fv = FeatureVector(**{k: features.get(k, 0) for k in FEATURE_KEYS if hasattr(FeatureVector, k)})
            # Fill missing
            for k in FEATURE_KEYS:
                if not hasattr(fv, k):
                    continue
            self.weights.update_from_outcome(fv, direction, pnl, rr)
            self.trade_count_since_train += 1
            self.save_weights()

            # Append to trade log
            import csv
            path = Path(TRADE_LOG_PATH)
            write_header = not path.exists()
            with path.open("a", newline="") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(["ts", "symbol", "tf", "direction", "pnl", "rr"] + FEATURE_KEYS)
                row = [datetime.utcnow().isoformat(), symbol, timeframe, direction, pnl, rr]
                row += [features.get(k, 0) for k in FEATURE_KEYS]
                w.writerow(row)

            if self.trade_count_since_train >= RETRAIN_EVERY_N_TRADES:
                logger.info("Triggering background retrain check...")
                # Actual heavy retrain lives in model_training.py (manual or scheduled)
                self.trade_count_since_train = 0
        except Exception as e:
            logger.exception("record_outcome failed: %s", e)


# Singleton used by the server
ml_engine = MLEngine()