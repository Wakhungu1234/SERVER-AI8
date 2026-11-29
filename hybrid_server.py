"""
Hybrid ML + SMC Decision Server
FastAPI – local primary brain for the MT5 EA.
"""

from __future__ import annotations
import logging
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import API_KEY, SERVER_HOST, SERVER_PORT, MIN_CONFIDENCE
from feature_engine import FeatureEngine, candles_from_payload, FeatureVector
from ml_engine import ml_engine
from trade_manager import compute_levels, should_be_scalp, build_manage_advice

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("hybrid_server")

app = FastAPI(title="Hybrid ML SMC Server", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = FeatureEngine(swing_strength=3, lookback=120)


# -------------------- Schemas --------------------
class CandleIn(BaseModel):
    time: int
    open: float
    high: float
    low: float
    close: float
    tick_volume: Optional[float] = 0


class IndicatorsIn(BaseModel):
    ema20: Optional[float] = None
    ema50: Optional[float] = None
    rsi14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    atr14: Optional[float] = None


class EASignalIn(BaseModel):
    direction: str = "NONE"
    bull_score: int = 0
    bear_score: int = 0
    pattern: str = ""


class AnalyzeRequest(BaseModel):
    symbol: str
    timeframe: str = "M1"
    digits: int = 5
    point: float = 0.00001
    bid: float
    ask: float
    candles: List[CandleIn]
    indicators: Optional[IndicatorsIn] = None
    ea_signal: Optional[EASignalIn] = None
    positions: Optional[List[Dict[str, Any]]] = None
    max_positions: int = 4
    max_spread_points: float = 35.0
    spread_points: float = 0.0
    daily_loss_reached: bool = False
    mtf1_trend: int = 0
    mtf2_trend: int = 0


class AnalyzeResponse(BaseModel):
    direction: str
    confidence: float
    sl: float = 0.0
    tp: float = 0.0
    entry: float = 0.0
    is_scalp: bool = True
    reason: str = ""
    decision_id: str = ""
    local_direction: int = 0
    features: Optional[Dict[str, Any]] = None


class ManageRequest(BaseModel):
    symbol: str
    bid: float
    ask: float
    atr: float
    positions: List[Dict[str, Any]]


class ManageResponse(BaseModel):
    close_all: bool = False
    partial_close: bool = False
    move_to_be: bool = False
    tighten_trail: bool = False
    reason: str = "ok"
    actions: List[Dict[str, Any]] = Field(default_factory=list)


class OutcomeRequest(BaseModel):
    symbol: str
    timeframe: str = "M1"
    direction: int
    pnl: float
    rr: float = 0.0
    features: Dict[str, Any] = Field(default_factory=dict)


# -------------------- Auth --------------------
def check_api_key(x_api_key: Optional[str]):
    if not x_api_key or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# -------------------- Routes --------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "time": datetime.utcnow().isoformat(),
        "ml_ready": True,
        "version": "1.0.0"
    }


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest, x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    t0 = time.perf_counter()

    if req.daily_loss_reached:
        return AnalyzeResponse(
            direction="HOLD", confidence=0.0,
            reason="Daily loss limit reached", decision_id=str(uuid.uuid4())
        )

    if req.spread_points > req.max_spread_points:
        return AnalyzeResponse(
            direction="HOLD", confidence=0.0,
            reason=f"Spread too high ({req.spread_points:.1f})", decision_id=str(uuid.uuid4())
        )

    # Parse candles
    raw = [c.dict() for c in req.candles]
    candles = candles_from_payload(raw)
    if len(candles) < 15:
        return AnalyzeResponse(
            direction="HOLD", confidence=0.0,
            reason="Insufficient candles", decision_id=str(uuid.uuid4())
        )

    # Local direction from EA
    local_dir = 0
    if req.ea_signal:
        d = (req.ea_signal.direction or "").upper()
        if d == "BUY":
            local_dir = 1
        elif d == "SELL":
            local_dir = -1

    # Feature extraction
    fv: FeatureVector = engine.extract(
        candles=candles,
        spread_points=req.spread_points,
        mtf1_trend=float(req.mtf1_trend),
        mtf2_trend=float(req.mtf2_trend),
        session_hour=float(datetime.utcnow().hour),
        local_direction=local_dir,
    )

    # Override some indicators if EA sent them
    if req.indicators:
        if req.indicators.rsi14 is not None:
            fv.rsi = req.indicators.rsi14
        if req.indicators.atr14 is not None and req.indicators.atr14 > 0:
            fv.atr = req.indicators.atr14
        if req.indicators.ema20 is not None:
            fv.ema_mid = req.indicators.ema20
        if req.indicators.ema50 is not None:
            fv.ema_slow = req.indicators.ema50

    # ML decision
    direction, confidence, reason = ml_engine.predict(fv)

    # Bias toward more active scalping when local signal agrees
    is_scalp = should_be_scalp(fv)
    if local_dir != 0 and direction == local_dir and confidence >= MIN_CONFIDENCE * 0.92:
        # Boost activity slightly for confluence
        confidence = min(0.96, confidence * 1.04)
        is_scalp = True

    decision_id = str(uuid.uuid4())[:12]
    entry = req.ask if direction > 0 else req.bid
    sl = tp = 0.0

    if direction != 0 and fv.atr > 0:
        levels = compute_levels(
            direction=direction,
            price=entry,
            atr=fv.atr,
            digits=req.digits,
            is_scalp=is_scalp,
        )
        if levels:
            sl = levels.sl
            tp = levels.tp
            entry = levels.entry

    dir_str = "BUY" if direction > 0 else ("SELL" if direction < 0 else "HOLD")

    elapsed = (time.perf_counter() - t0) * 1000
    logger.info(
        "%s %s → %s conf=%.2f scalp=%s | %s | %.1fms",
        req.symbol, req.timeframe, dir_str, confidence, is_scalp, reason, elapsed
    )

    return AnalyzeResponse(
        direction=dir_str,
        confidence=round(confidence, 4),
        sl=sl,
        tp=tp,
        entry=entry,
        is_scalp=is_scalp,
        reason=reason,
        decision_id=decision_id,
        local_direction=local_dir,
        features=fv.to_dict(),
    )


@app.post("/api/manage", response_model=ManageResponse)
def manage(req: ManageRequest, x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    advice = build_manage_advice(req.positions, req.bid, req.ask, req.atr)
    return ManageResponse(**advice)


@app.post("/api/outcome")
def record_outcome(req: OutcomeRequest, x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    ml_engine.record_outcome(
        features=req.features,
        direction=req.direction,
        pnl=req.pnl,
        rr=req.rr,
        symbol=req.symbol,
        timeframe=req.timeframe,
    )
    return {"status": "recorded"}


@app.get("/api/weights")
def get_weights(x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    return {
        "weights": ml_engine.weights.weights,
        "n_updates": ml_engine.weights.n_updates
    }


if __name__ == "__main__":
    import uvicorn
    logger.info("Starting Hybrid ML SMC Server on %s:%s", SERVER_HOST, SERVER_PORT)
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT, log_level="info")