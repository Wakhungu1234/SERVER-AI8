#!/usr/bin/env python3
"""
Hybrid EA Analysis Server v2.0
==============================
High-performance local/self-hosted server for the Candlestick Hybrid OpenAI EA.
Optimized for low-latency market analysis, pattern scoring, multi-TF confirmation,
and AI-assisted trade decisions.

Endpoints:
  POST /api/analyze          - Main signal analysis (used by EA)
  POST /api/manage           - Trade management decisions
  POST /api/order/ack        - Optional order acknowledgement
  GET  /api/health           - Health check
  GET  /api/stats            - Server statistics
  GET  /api/decisions/recent - Recent decisions log

Author: Hybrid EA Server
"""

import os
import time
import json
import hashlib
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional, List, Dict, Any
from collections import deque, defaultdict
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, Request, HTTPException, Depends, Header
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# -------------------------------------------------
# Configuration
# -------------------------------------------------
load_dotenv()

API_KEY = os.getenv("API_KEY", "CHANGE_THIS_TO_MATCH_EA")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_TIMEOUT = float(os.getenv("OPENAI_TIMEOUT", "8.0"))
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
MAX_HISTORY = int(os.getenv("MAX_HISTORY", "500"))
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "8"))
ENABLE_OPENAI = os.getenv("ENABLE_OPENAI", "true").lower() == "true"
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.55"))
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("hybrid-ea-server")

# -------------------------------------------------
# Global State
# -------------------------------------------------
decision_history: deque = deque(maxlen=MAX_HISTORY)
request_times: deque = deque(maxlen=1000)
analysis_cache: Dict[str, Any] = {}
stats = {
    "total_requests": 0,
    "analyze_requests": 0,
    "manage_requests": 0,
    "openai_calls": 0,
    "cache_hits": 0,
    "errors": 0,
    "start_time": datetime.now(timezone.utc).isoformat(),
}


# -------------------------------------------------
# Pydantic Models
# -------------------------------------------------
class Candle(BaseModel):
    time: int
    open: float
    high: float
    low: float
    close: float
    tick_volume: Optional[int] = 0


class Indicators(BaseModel):
    ema20: float = 0.0
    ema50: float = 0.0
    rsi14: float = 50.0
    macd: float = 0.0
    macd_signal: float = 0.0
    atr14: float = 0.0


class EASignal(BaseModel):
    direction: str = "NONE"          # BUY / SELL / NONE
    bull_score: int = 0
    bear_score: int = 0
    pattern: str = ""


class AnalyzeRequest(BaseModel):
    symbol: str
    timeframe: str = "PERIOD_M5"
    digits: int = 5
    point: float = 0.00001
    bid: float
    ask: float
    candles: List[Candle] = []
    indicators: Indicators = Indicators()
    ea_signal: EASignal = EASignal()
    positions: List[Dict] = []
    max_positions: int = 5
    max_spread_points: float = 50.0
    spread_points: float = 0.0
    daily_loss_reached: bool = False


class ManageRequest(BaseModel):
    symbol: str
    bid: float
    ask: float
    atr: float = 0.0
    positions: List[Dict] = []


class AckRequest(BaseModel):
    decision_id: str
    status: str = "RECEIVED"
    detail: str = ""


# -------------------------------------------------
# Security / Rate Limiting
# -------------------------------------------------
def verify_api_key(x_api_key: Optional[str] = Header(None, alias="X-API-Key")):
    if not API_KEY or API_KEY == "CHANGE_THIS_TO_MATCH_EA":
        return True  # open if not configured
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return True


def check_rate_limit():
    now = time.time()
    # clean old
    while request_times and now - request_times[0] > 60:
        request_times.popleft()
    if len(request_times) >= RATE_LIMIT_PER_MINUTE:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    request_times.append(now)


# -------------------------------------------------
# Fast Local Analysis Engine
# -------------------------------------------------
def calculate_local_score(req: AnalyzeRequest) -> Dict[str, Any]:
    """Fast pure-Python analysis that mirrors the EA logic + extra intelligence."""
    candles = req.candles
    ind = req.indicators
    ea = req.ea_signal

    score_bull = float(ea.bull_score)
    score_bear = float(ea.bear_score)
    reasons = []

    # 1. EA pattern strength
    if ea.direction == "BUY":
        score_bull += 15
        reasons.append(f"EA pattern BUY ({ea.pattern})")
    elif ea.direction == "SELL":
        score_bear += 15
        reasons.append(f"EA pattern SELL ({ea.pattern})")

    # 2. RSI
    if ind.rsi14 >= 55:
        score_bull += 8
        reasons.append(f"RSI bullish ({ind.rsi14:.1f})")
    elif ind.rsi14 <= 45:
        score_bear += 8
        reasons.append(f"RSI bearish ({ind.rsi14:.1f})")
    elif 48 <= ind.rsi14 <= 52:
        reasons.append("RSI neutral")

    # 3. EMA trend
    if ind.ema20 > ind.ema50:
        score_bull += 10
        reasons.append("EMA20 > EMA50 (uptrend)")
    elif ind.ema20 < ind.ema50:
        score_bear += 10
        reasons.append("EMA20 < EMA50 (downtrend)")

    # 4. MACD
    if ind.macd > ind.macd_signal:
        score_bull += 7
        reasons.append("MACD above signal")
    elif ind.macd < ind.macd_signal:
        score_bear += 7
        reasons.append("MACD below signal")

    # 5. Recent candle momentum (last 5 closed)
    if len(candles) >= 6:
        recent = candles[:5]
        closes = [c.close for c in recent]
        if closes[0] > closes[-1]:
            score_bull += 6
            reasons.append("Recent 5-candle momentum UP")
        elif closes[0] < closes[-1]:
            score_bear += 6
            reasons.append("Recent 5-candle momentum DOWN")

        # Body strength
        last = candles[0]
        body = abs(last.close - last.open)
        rng = max(last.high - last.low, req.point)
        if body / rng > 0.6:
            if last.close > last.open:
                score_bull += 5
                reasons.append("Strong bullish body")
            else:
                score_bear += 5
                reasons.append("Strong bearish body")

    # 6. Spread penalty
    if req.spread_points > req.max_spread_points * 0.7:
        penalty = 12
        score_bull -= penalty
        score_bear -= penalty
        reasons.append(f"High spread penalty ({req.spread_points:.1f})")

    # 7. Daily loss protection
    if req.daily_loss_reached:
        score_bull = 0
        score_bear = 0
        reasons.append("Daily loss limit reached – forced HOLD")

    # Final decision
    total = score_bull + score_bear
    if total == 0:
        direction = "HOLD"
        confidence = 0.0
    else:
        if score_bull > score_bear and score_bull >= 18:
            direction = "BUY"
            confidence = min(0.95, score_bull / (score_bull + score_bear + 10))
        elif score_bear > score_bull and score_bear >= 18:
            direction = "SELL"
            confidence = min(0.95, score_bear / (score_bull + score_bear + 10))
        else:
            direction = "HOLD"
            confidence = 0.35

    # Suggest SL / TP using ATR
    atr = ind.atr14 if ind.atr14 > 0 else (req.ask - req.bid) * 20
    is_scalp = confidence >= 0.68 and abs(score_bull - score_bear) > 12

    if direction == "BUY":
        sl = req.ask - atr * (0.75 if is_scalp else 1.45)
        tp = req.ask + atr * (0.95 if is_scalp else 2.3)
    elif direction == "SELL":
        sl = req.bid + atr * (0.75 if is_scalp else 1.45)
        tp = req.bid - atr * (0.95 if is_scalp else 2.3)
    else:
        sl = 0.0
        tp = 0.0

    return {
        "direction": direction,
        "confidence": round(confidence, 3),
        "is_scalp": is_scalp,
        "sl": round(sl, req.digits),
        "tp": round(tp, req.digits),
        "bull_score": round(score_bull, 1),
        "bear_score": round(score_bear, 1),
        "reasons": reasons[:8],
        "source": "local_engine",
    }


# -------------------------------------------------
# OpenAI Enhancement (optional)
# -------------------------------------------------
async def enhance_with_openai(req: AnalyzeRequest, local: Dict) -> Dict:
    if not ENABLE_OPENAI or not OPENAI_API_KEY:
        return local

    try:
        candles_txt = ""
        for i, c in enumerate(req.candles[:10]):
            candles_txt += f"C{i}: O={c.open} H={c.high} L={c.low} C={c.close} | "

        prompt = f"""You are a professional short-term trading AI.
Symbol: {req.symbol} | TF: {req.timeframe}
Bid: {req.bid} Ask: {req.ask} Spread: {req.spread_points}
Local engine decision: {local['direction']} (conf={local['confidence']}, scalp={local['is_scalp']})
EA Pattern: {req.ea_signal.pattern} | Bull={req.ea_signal.bull_score} Bear={req.ea_signal.bear_score}
Indicators: EMA20={req.indicators.ema20} EMA50={req.indicators.ema50} RSI={req.indicators.rsi14} MACD={req.indicators.macd} ATR={req.indicators.atr14}
Recent candles: {candles_txt}

Decide final action. Prefer high-probability scalps when momentum is clear.
Reply ONLY pure JSON:
{{"direction":"BUY|SELL|HOLD","confidence":0.0-1.0,"is_scalp":true|false,"sl":price,"tp":price,"reason":"short"}}"""

        headers = {
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": OPENAI_MODEL,
            "messages": [
                {"role": "system", "content": "You are a quantitative trading AI. Reply pure JSON only."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.22,
            "max_tokens": 220,
        }

        async with httpx.AsyncClient(timeout=OPENAI_TIMEOUT) as client:
            r = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            r.raise_for_status()
            data = r.json()

        content = data["choices"][0]["message"]["content"].strip()
        # extract JSON
        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            ai = json.loads(content[start:end])
            stats["openai_calls"] += 1

            # Merge intelligently
            final = local.copy()
            final["direction"] = ai.get("direction", local["direction"]).upper()
            final["confidence"] = float(ai.get("confidence", local["confidence"]))
            final["is_scalp"] = bool(ai.get("is_scalp", local["is_scalp"]))
            if ai.get("sl"):
                final["sl"] = float(ai["sl"])
            if ai.get("tp"):
                final["tp"] = float(ai["tp"])
            final["reason"] = ai.get("reason", "")
            final["source"] = "local+openai"
            final["reasons"] = local.get("reasons", []) + [f"AI: {final['reason']}"]
            return final

    except Exception as e:
        logger.warning(f"OpenAI enhance failed: {e}")

    return local


# -------------------------------------------------
# Cache helper
# -------------------------------------------------
def cache_key(req: AnalyzeRequest) -> str:
    raw = f"{req.symbol}|{req.timeframe}|{req.bid:.5f}|{req.ask:.5f}|{req.ea_signal.direction}|{req.ea_signal.bull_score}|{req.ea_signal.bear_score}"
    return hashlib.md5(raw.encode()).hexdigest()


# -------------------------------------------------
# FastAPI App
# -------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("Hybrid EA Analysis Server v2.0 starting...")
    logger.info(f"Listening on {HOST}:{PORT}")
    logger.info(f"OpenAI enabled: {ENABLE_OPENAI}")
    logger.info(f"API Key protection: {'YES' if API_KEY and API_KEY != 'CHANGE_THIS_TO_MATCH_EA' else 'OPEN (set API_KEY!)'}")
    logger.info("=" * 60)
    yield
    logger.info("Server shutting down.")


app = FastAPI(
    title="Hybrid EA Analysis Server",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    process_time = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{process_time:.1f}"
    return response


# -------------------------------------------------
# Endpoints
# -------------------------------------------------
@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "version": "2.0.0",
        "uptime": stats["start_time"],
        "openai": ENABLE_OPENAI and bool(OPENAI_API_KEY),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/stats")
async def get_stats(_: bool = Depends(verify_api_key)):
    return {
        **stats,
        "cache_size": len(analysis_cache),
        "history_size": len(decision_history),
        "requests_last_minute": len(request_times),
    }


@app.get("/api/decisions/recent")
async def recent_decisions(limit: int = 20, _: bool = Depends(verify_api_key)):
    return list(decision_history)[-limit:]


@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest, _: bool = Depends(verify_api_key)):
    check_rate_limit()
    stats["total_requests"] += 1
    stats["analyze_requests"] += 1

    if req.daily_loss_reached:
        return {
            "decision_id": f"hold-{int(time.time())}",
            "direction": "HOLD",
            "confidence": 0.0,
            "is_scalp": False,
            "sl": 0.0,
            "tp": 0.0,
            "reason": "Daily loss limit reached",
            "source": "protection",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    # Cache check
    key = cache_key(req)
    cached = analysis_cache.get(key)
    if cached and time.time() - cached["ts"] < CACHE_TTL_SECONDS:
        stats["cache_hits"] += 1
        result = cached["data"].copy()
        result["cached"] = True
        return result

    try:
        # 1. Fast local engine
        local = calculate_local_score(req)

        # 2. Optional OpenAI enhancement
        final = await enhance_with_openai(req, local)

        # 3. Confidence gate
        if final["confidence"] < MIN_CONFIDENCE:
            final["direction"] = "HOLD"
            final["reason"] = final.get("reason", "") + " | confidence below threshold"

        decision_id = f"dec-{int(time.time()*1000)}-{hashlib.md5(str(final).encode()).hexdigest()[:8]}"

        response = {
            "decision_id": decision_id,
            "direction": final["direction"],
            "confidence": final["confidence"],
            "is_scalp": final.get("is_scalp", False),
            "sl": final.get("sl", 0.0),
            "tp": final.get("tp", 0.0),
            "bull_score": final.get("bull_score", 0),
            "bear_score": final.get("bear_score", 0),
            "reasons": final.get("reasons", []),
            "reason": final.get("reason", " | ".join(final.get("reasons", [])[:3])),
            "source": final.get("source", "local"),
            "symbol": req.symbol,
            "timeframe": req.timeframe,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cached": False,
        }

        # Store
        analysis_cache[key] = {"ts": time.time(), "data": response}
        decision_history.append(response)

        # Clean old cache
        if len(analysis_cache) > 300:
            oldest = sorted(analysis_cache.items(), key=lambda x: x[1]["ts"])[:100]
            for k, _ in oldest:
                analysis_cache.pop(k, None)

        logger.info(
            f"ANALYZE {req.symbol} → {response['direction']} "
            f"conf={response['confidence']:.2f} scalp={response['is_scalp']} "
            f"src={response['source']}"
        )
        return response

    except Exception as e:
        stats["errors"] += 1
        logger.exception("Analyze error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/manage")
async def manage(req: ManageRequest, _: bool = Depends(verify_api_key)):
    check_rate_limit()
    stats["total_requests"] += 1
    stats["manage_requests"] += 1

    if not req.positions:
        return {
            "close_all": False,
            "partial_close": False,
            "move_to_be": False,
            "tighten_trail": False,
            "new_sl": 0.0,
            "new_tp": 0.0,
            "reason": "No positions",
        }

    # Simple but effective management logic
    close_all = False
    partial = False
    move_be = False
    tighten = False
    reason_parts = []

    total_profit = sum(p.get("profit", 0) for p in req.positions)
    max_bars = max((p.get("bars", 0) for p in req.positions), default=0)

    # Take profit / cut loss heuristics
    if total_profit > 0 and max_bars >= 6:
        partial = True
        reason_parts.append("Partial take profit after good run")

    if total_profit < -abs(req.atr * 1.8) if req.atr > 0 else total_profit < -15:
        close_all = True
        reason_parts.append("Cut loss – adverse move")

    # Move to BE if in profit
    for p in req.positions:
        profit = p.get("profit", 0)
        if profit > 0:
            move_be = True
            reason_parts.append("Move winners to break-even")
            break

    # Tighten trail on strong profit
    if total_profit > abs(req.atr * 2.5) if req.atr > 0 else total_profit > 25:
        tighten = True
        reason_parts.append("Tighten trail on strong profit")

    result = {
        "close_all": close_all,
        "partial_close": partial and not close_all,
        "move_to_be": move_be and not close_all,
        "tighten_trail": tighten and not close_all,
        "new_sl": 0.0,
        "new_tp": 0.0,
        "reason": " | ".join(reason_parts) if reason_parts else "Hold positions",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    logger.info(f"MANAGE {req.symbol} → {result['reason']}")
    return result


@app.post("/api/order/ack")
async def order_ack(req: AckRequest, _: bool = Depends(verify_api_key)):
    logger.info(f"ACK {req.decision_id} → {req.status} | {req.detail}")
    return {"ok": True, "received": req.decision_id}


# -------------------------------------------------
# Run
# -------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        workers=1,              # keep 1 for shared cache/state; scale with multiple processes if needed
        log_level="info",
        access_log=True,
    )
