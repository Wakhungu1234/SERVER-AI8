# Hybrid ML + SMC Trading System

Complete integrated Expert Advisor + Python decision server.

**Three cooperating layers**

1. **Local MT5 engine** – tick-driven pattern + indicator + basic SMC signals (fast, no network dependency).
2. **SMC / candlestick intelligence** – BOS/CHoCH approximation, liquidity sweeps, order-block & FVG proximity, multi-timeframe confluence.
3. **Adaptive ML engine** – weighted feature scoring + optional XGBoost, updated from closed-trade outcomes (not just an LLM API call).

## Important disclaimers

- No trading system can guarantee profits.
- An OpenAI / LLM API call is **not** a trained machine-learning trading model.
- This package implements a separate adaptive component that updates signal weights from historical outcomes.
- Always validate on demo / Strategy Tester first.
- Past performance (even after training) does not predict future results.
- Transaction costs, slippage and look-ahead bias must be respected in any serious evaluation.

## Project layout

```
HYBRID_ML_SMC_SYSTEM/
├── HYBRID_ML_SMC_EA.mq5      # MT5 Expert Advisor
├── hybrid_server.py          # FastAPI decision server
├── ml_engine.py              # Adaptive scoring + optional XGBoost
├── feature_engine.py         # SMC + candle + indicator features
├── trade_manager.py          # Levels, risk helpers, manage advice
├── model_training.py         # Offline / periodic training from trade log
├── config.py                 # Central settings
├── requirements.txt
└── README.md
```

## Quick start

### 1. Python server

```bash
cd HYBRID_ML_SMC_SYSTEM
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Edit config.py → set API_KEY to a secret string
python hybrid_server.py
```

Server listens on `http://127.0.0.1:8000`.

Health check: `GET /health`

### 2. MetaTrader 5

1. Copy `HYBRID_ML_SMC_EA.mq5` into `MQL5/Experts/`.
2. Compile in MetaEditor.
3. In MT5: Tools → Options → Expert Advisors → allow WebRequest for:
   - `http://127.0.0.1:8000`
4. Attach EA to a chart (M1 recommended for scalping bias).
5. Set `InpAPIKey` to the **same** value as `API_KEY` in `config.py`.
6. Start with `InpAccountMode = MODE_DEMO` or `MODE_PAPER`.

### 3. Recommended starting inputs (scalping-active)

| Setting                    | Value      |
|---------------------------|------------|
| Max trades                | 4          |
| Risk %                    | 0.25       |
| Min server confidence     | 0.60       |
| Require server confirm    | false      |
| Scalping                  | true       |
| Entry cooldown            | 8 s        |
| Primary TF                | M1         |
| Higher TFs                | M15 + H1   |
| Daily loss limit          | 2.0 %      |

## Architecture flow

```
MT5 ticks / candles
        │
        ▼
Local engine (patterns, EMA/RSI/MACD, BOS/sweep, MTF)
        │
        ├──► (optional) POST /api/analyze  ──► feature_engine + ml_engine
        │                                              │
        │                                              ▼
        │                                     direction + confidence + SL/TP
        │
        ▼
Hybrid decision → execute (local can act alone if server offline)
        │
        ▼
Trade management (BE, trail, max hold)
        │
        ▼
Closed trade → POST /api/outcome → adaptive weight update
```

## Training the model

After you have closed trades logged (server writes `data/trade_outcomes.csv`):

```bash
python model_training.py
```

This trains an XGBoost classifier on chronological data (no random shuffle) and saves `models/xgb_signal_model.json`. The online weight updater continues to run even without XGBoost.

## Design choices for activity + safety

- Local signal is evaluated on every tick; execution has a short cooldown.
- Server timeout is short (default 900 ms). The EA does **not** block indefinitely.
- `InpRequireServerConfirm = false` lets the local engine trade when the server is down or low-confidence.
- Protective stop is mandatory – orders without a valid SL are rejected.
- Spread filter, daily loss / profit lock, max positions and opposite-close are enabled by default.

## Next practical steps

1. Run server + EA on demo for several sessions.
2. Inspect `data/trade_outcomes.csv` and server logs.
3. Retrain when you have ≥ 80–100 closed trades.
4. Only then consider tightening confidence or enabling `InpRequireServerConfirm`.

## License / use

Educational and research use. You are solely responsible for any live trading decisions and for complying with your broker’s and local regulations.
