# Hybrid EA Analysis Server v2.0

High-performance, dedicated analysis server designed specifically for the **Candlestick 38 Lookback Hybrid OpenAI Scalper EA**.

It provides:
- Extremely fast local pattern + indicator + momentum scoring
- Optional OpenAI enhancement (server-side so the EA stays light)
- Trade management decisions
- Decision history & statistics
- API-key protection + rate limiting
- Low-latency caching

Perfect for running on a VPS, local machine, or dedicated box next to your MetaTrader terminal.

---

## Quick Start

### 1. Install

```bash
cd hybrid_ea_server
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
nano .env                         # or use any editor
```

**Important settings:**
```env
API_KEY=MySuperSecretKey123!          # same value you put in the EA
OPENAI_API_KEY=sk-xxxxxxxx            # your OpenAI key
ENABLE_OPENAI=true
PORT=8000
```

### 3. Run

```bash
python main.py
```

Or with auto-reload (development):
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Server will listen on `http://0.0.0.0:8000`

---

## EA Configuration

In your MetaTrader EA inputs:

```
InpUseLocalServer     = true
InpServerURL          = http://127.0.0.1:8000/api/analyze
InpLocalAPIKey        = MySuperSecretKey123!     // must match API_KEY in .env
InpServerTimeoutMs    = 900
InpServerIntervalSec  = 2
```

If the server is on another machine / VPS:
```
InpServerURL = http://YOUR_SERVER_IP:8000/api/analyze
```

Also add the server URL in MetaTrader:  
**Tools → Options → Expert Advisors → Allow WebRequest for listed URL**

---

## API Endpoints

| Method | Endpoint              | Description                        |
|--------|-----------------------|------------------------------------|
| GET    | `/api/health`         | Health check                       |
| GET    | `/api/stats`          | Server statistics                  |
| GET    | `/api/decisions/recent` | Last decisions                   |
| POST   | `/api/analyze`        | Main analysis (used by EA)         |
| POST   | `/api/manage`         | Trade management suggestions       |
| POST   | `/api/order/ack`      | Optional order acknowledgement     |

All endpoints (except `/api/health`) require header:
```
X-API-Key: your-secret-key
```

---

## Example Response from `/api/analyze`

```json
{
  "decision_id": "dec-1732751234567-a1b2c3d4",
  "direction": "BUY",
  "confidence": 0.81,
  "is_scalp": true,
  "sl": 1.08412,
  "tp": 1.08695,
  "bull_score": 41.0,
  "bear_score": 12.0,
  "reasons": [
    "EA pattern BUY (Bullish Engulfing; Hammer)",
    "RSI bullish (61.2)",
    "EMA20 > EMA50 (uptrend)",
    "MACD above signal",
    "Recent 5-candle momentum UP"
  ],
  "reason": "EA pattern BUY ... | RSI bullish ...",
  "source": "local+openai",
  "symbol": "EURUSD",
  "timeframe": "PERIOD_M5",
  "timestamp": "2026-11-28T01:15:22.123456+00:00",
  "cached": false
}
```

---

## Performance Tips

1. **Same machine as MT5** → use `127.0.0.1` for lowest latency.
2. **VPS** → choose a VPS close to your broker’s servers.
3. Keep `CACHE_TTL_SECONDS=6~10` for good speed vs freshness balance.
4. Use `gpt-4o-mini` – it is fast and cheap enough for real-time.
5. You can disable OpenAI (`ENABLE_OPENAI=false`) for pure local ultra-low latency mode.

---

## Production Deployment (optional)

Using systemd (Linux):

```ini
[Unit]
Description=Hybrid EA Analysis Server
After=network.target

[Service]
User=youruser
WorkingDirectory=/path/to/hybrid_ea_server
ExecStart=/path/to/hybrid_ea_server/venv/bin/python main.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

Or with Docker (create your own Dockerfile if needed).

---

## Security Notes

- Always change the default `API_KEY`
- Do not expose the server to the public internet without additional protection (firewall, VPN, or reverse proxy with auth)
- Prefer running it on localhost or private network

---

## Support

This server is purpose-built for the Hybrid Candlestick + OpenAI Scalper EA.  
It understands the exact data format the EA sends and returns decisions the EA can act on immediately.
