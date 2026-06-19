"""
╔══════════════════════════════════════════════════════════════╗
║  BYBIT SCANNER BACKEND — v4.7 Framework                      ║
║  FastAPI + Bybit public API (no key needed)                  ║
║  Deploy free on Render.com / Railway.app                     ║
╚══════════════════════════════════════════════════════════════╝
"""

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import httpx
import asyncio
from datetime import datetime, timezone
from collections import deque
import time

# ── App init ────────────────────────────────────────────────────────────────
app = FastAPI(title="Bybit Scanner API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Lock this down to your frontend URL in production
    allow_methods=["GET"],
    allow_headers=["*"],
)

BYBIT_BASE = "https://api.bybit.com"
TIMEOUT    = httpx.Timeout(10.0)

# ── In-memory history ring buffer (last 500 snapshots per endpoint) ─────────
history: dict[str, deque] = {
    "funding":   deque(maxlen=500),
    "oi":        deque(maxlen=500),
    "tickers":   deque(maxlen=500),
    "gainers":   deque(maxlen=500),
    "alerts":    deque(maxlen=1000),
}

# ── Alert thresholds (can be overridden via query params) ────────────────────
DEFAULT_THRESHOLDS = {
    "funding_rate":    0.0005,   # 0.05%
    "oi_change_pct":   5.0,      # 5% OI delta
    "ls_long_bull":    55.0,     # long% above → bullish extreme
    "ls_long_bear":    45.0,     # long% below → bearish extreme
    "gainer_min_pct":  8.0,
    "loser_min_pct":   8.0,
    "funding_extreme": 0.001,    # 0.1% — v4.7 extreme flag
}

# ─────────────────────────────────────────────────────────────────────────────
#  BYBIT API HELPERS
# ─────────────────────────────────────────────────────────────────────────────

async def bybit_get(client: httpx.AsyncClient, path: str, params: dict = None):
    """Raw GET against Bybit V5 API."""
    try:
        r = await client.get(f"{BYBIT_BASE}{path}", params=params or {}, timeout=TIMEOUT)
        data = r.json()
        if data.get("retCode") == 0:
            return data.get("result", {})
        return None
    except Exception as e:
        print(f"[BYBIT] Error {path}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  DATA FETCHERS
# ─────────────────────────────────────────────────────────────────────────────

async def fetch_funding_rates(client: httpx.AsyncClient, symbols: list[str]):
    """Fetch real-time funding rates for a list of USDT perp symbols."""
    results = []
    tasks = [
        bybit_get(client, "/v5/market/tickers", {"category": "linear", "symbol": s})
        for s in symbols
    ]
    responses = await asyncio.gather(*tasks)

    for sym, res in zip(symbols, responses):
        if not res:
            continue
        items = res.get("list", [])
        for item in items:
            fr = float(item.get("fundingRate", 0))
            next_ts = int(item.get("nextFundingTime", 0))
            results.append({
                "symbol":          sym.replace("USDT", ""),
                "fundingRate":     round(fr * 100, 6),        # as %
                "fundingRateRaw":  fr,
                "nextFundingTime": next_ts,
                "markPrice":       float(item.get("markPrice", 0)),
                "lastPrice":       float(item.get("lastPrice", 0)),
            })
    return results


async def fetch_all_tickers(client: httpx.AsyncClient):
    """Fetch all linear USDT perp tickers at once — most efficient call."""
    res = await bybit_get(client, "/v5/market/tickers", {"category": "linear"})
    if not res:
        return []

    tickers = []
    for item in res.get("list", []):
        sym = item.get("symbol", "")
        if not sym.endswith("USDT"):
            continue
        try:
            tickers.append({
                "symbol":          sym.replace("USDT", ""),
                "lastPrice":       float(item.get("lastPrice", 0)),
                "markPrice":       float(item.get("markPrice", 0)),
                "price24hPcnt":    round(float(item.get("price24hPcnt", 0)) * 100, 4),
                "volume24h":       float(item.get("volume24h", 0)),
                "turnover24h":     float(item.get("turnover24h", 0)),
                "openInterest":    float(item.get("openInterest", 0)),
                "openInterestValue": float(item.get("openInterestValue", 0)),
                "fundingRate":     round(float(item.get("fundingRate", 0)) * 100, 6),
                "nextFundingTime": int(item.get("nextFundingTime", 0)),
                "bid1Price":       float(item.get("bid1Price", 0)),
                "ask1Price":       float(item.get("ask1Price", 0)),
            })
        except (ValueError, TypeError):
            continue

    return tickers


async def fetch_open_interest_history(client: httpx.AsyncClient, symbol: str, interval: str = "1h", limit: int = 24):
    """Fetch OI history for a single symbol to compute delta."""
    res = await bybit_get(client, "/v5/market/open-interest", {
        "category":    "linear",
        "symbol":      symbol,
        "intervalTime": interval,
        "limit":       limit,
    })
    if not res:
        return None
    items = res.get("list", [])
    if len(items) < 2:
        return None

    latest  = float(items[0].get("openInterest", 0))
    oldest  = float(items[-1].get("openInterest", 0))
    delta   = latest - oldest
    pct_chg = ((latest - oldest) / oldest * 100) if oldest else 0

    return {
        "symbol":    symbol.replace("USDT", ""),
        "oiLatest":  latest,
        "oiOldest":  oldest,
        "oiDelta":   round(delta, 2),
        "oiDeltaPct": round(pct_chg, 4),
        "history":   [{"ts": i["timestamp"], "oi": float(i["openInterest"])} for i in items[:12]],
    }


async def fetch_long_short_ratio(client: httpx.AsyncClient, symbol: str, period: str = "1h", limit: int = 1):
    """Fetch long/short ratio for a symbol."""
    res = await bybit_get(client, "/v5/market/account-ratio", {
        "category": "linear",
        "symbol":   symbol,
        "period":   period,
        "limit":    limit,
    })
    if not res:
        return None
    items = res.get("list", [])
    if not items:
        return None

    item     = items[0]
    buy_ratio = float(item.get("buyRatio", 0.5))
    sell_ratio = float(item.get("sellRatio", 0.5))

    return {
        "symbol":    symbol.replace("USDT", ""),
        "longPct":   round(buy_ratio * 100, 2),
        "shortPct":  round(sell_ratio * 100, 2),
        "lsRatio":   round(buy_ratio / sell_ratio, 4) if sell_ratio else 1.0,
        "timestamp": int(item.get("timestamp", 0)),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  ALERT ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_alerts(tickers: list, oi_data: list, ls_data: list, thresholds: dict) -> list:
    fired = []
    ts = int(time.time() * 1000)

    # ── Funding rate alerts ──────────────────────────────────────────────────
    for t in tickers:
        fr = t["fundingRate"]
        sym = t["symbol"]
        abs_fr = abs(fr)

        if abs_fr > thresholds["funding_rate"]:
            direction = "LONG-HEAVY" if fr > 0 else "SHORT-HEAVY"
            extreme   = abs_fr > thresholds["funding_extreme"]
            v47_flag  = (
                "EXTREME FUNDING — potential reversal zone. Verify OI divergence before entry."
                if extreme else None
            )
            fired.append({
                "type":      "FUNDING",
                "symbol":    sym,
                "severity":  "high" if extreme else "medium",
                "message":   f"{sym} funding {direction}: {fr:+.4f}%",
                "v47Flag":   v47_flag,
                "value":     fr,
                "timestamp": ts,
            })

    # ── OI delta alerts ──────────────────────────────────────────────────────
    for oi in (oi_data or []):
        pct = oi.get("oiDeltaPct", 0)
        sym = oi["symbol"]
        if abs(pct) > thresholds["oi_change_pct"]:
            direction = "RISING" if pct > 0 else "FALLING"
            v47_flag = (
                f"OI {direction.lower()} {abs(pct):.1f}% in 24h — "
                f"{'confirms trend momentum' if pct > 0 else 'possible position unwind / squeeze risk'}."
            )
            fired.append({
                "type":      "OI_DELTA",
                "symbol":    sym,
                "severity":  "high" if abs(pct) > 15 else "medium",
                "message":   f"{sym} OI {direction}: {pct:+.2f}%",
                "v47Flag":   v47_flag,
                "value":     pct,
                "timestamp": ts,
            })

    # ── Long/Short ratio alerts ──────────────────────────────────────────────
    for ls in (ls_data or []):
        lp  = ls.get("longPct", 50)
        sym = ls["symbol"]
        if lp > thresholds["ls_long_bull"]:
            fired.append({
                "type":      "LS_RATIO",
                "symbol":    sym,
                "severity":  "high" if lp > 65 else "medium",
                "message":   f"{sym} L/S: {lp:.1f}% LONG — crowd heavily long",
                "v47Flag":   "Crowd extreme long → contrarian SHORT bias. Wait for BOS/ChoCH before entry.",
                "value":     lp,
                "timestamp": ts,
            })
        elif lp < thresholds["ls_long_bear"]:
            fired.append({
                "type":      "LS_RATIO",
                "symbol":    sym,
                "severity":  "high" if lp < 35 else "medium",
                "message":   f"{sym} L/S: {lp:.1f}% LONG — crowd heavily short",
                "v47Flag":   "Crowd extreme short → contrarian LONG bias. Wait for BOS/ChoCH before entry.",
                "value":     lp,
                "timestamp": ts,
            })

    return fired


# ─────────────────────────────────────────────────────────────────────────────
#  API ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

TOP_SYMBOLS = [
    "BTCUSDT","ETHUSDT","SOLUSDT","BNBUSDT","XRPUSDT",
    "DOGEUSDT","ADAUSDT","AVAXUSDT","LINKUSDT","DOTUSDT",
    "MATICUSDT","LTCUSDT","UNIUSDT","ATOMUSDT","NEARUSDT",
    "APTUSDT","ARBUSDT","OPUSDT","INJUSDT","SUIUSDT",
    "SEIUSDT","TIAUSDT","WLDUSDT","STXUSDT","RUNEUSDT",
    "AAVEUSDT","MKRUSDT","SNXUSDT","CRVUSDT","LDOUSDT",
]


@app.get("/")
async def root():
    return {"status": "ok", "service": "Bybit Scanner API v1.0", "framework": "v4.7"}


@app.get("/api/snapshot")
async def get_snapshot(
    symbols: str = Query(default=",".join(TOP_SYMBOLS[:20])),
    funding_threshold: float = Query(default=DEFAULT_THRESHOLDS["funding_rate"]),
    oi_threshold:      float = Query(default=DEFAULT_THRESHOLDS["oi_change_pct"]),
    ls_bull:           float = Query(default=DEFAULT_THRESHOLDS["ls_long_bull"]),
    ls_bear:           float = Query(default=DEFAULT_THRESHOLDS["ls_long_bear"]),
):
    """
    Master endpoint — returns all data in one call.
    Frontend polls this every 60s.
    """
    sym_list = [s.strip() for s in symbols.split(",") if s.strip()]

    async with httpx.AsyncClient() as client:
        # 1. All tickers in one call (most efficient)
        all_tickers = await fetch_all_tickers(client)

        # Filter to requested symbols + sort by volume
        sym_set = set(sym_list)
        filtered_tickers = [
            t for t in all_tickers
            if t["symbol"] + "USDT" in sym_set or not sym_list
        ]
        filtered_tickers.sort(key=lambda x: x["turnover24h"], reverse=True)

        # 2. OI history for top 10 by volume (avoid rate limits)
        top10 = [t["symbol"] + "USDT" for t in filtered_tickers[:10]]
        oi_tasks = [fetch_open_interest_history(client, s) for s in top10]
        oi_results_raw = await asyncio.gather(*oi_tasks)
        oi_results = [r for r in oi_results_raw if r]

        # 3. L/S ratio for top 10
        ls_tasks = [fetch_long_short_ratio(client, s) for s in top10]
        ls_results_raw = await asyncio.gather(*ls_tasks)
        ls_results = [r for r in ls_results_raw if r]

    # 4. Gainers / Losers from tickers
    sorted_by_change = sorted(all_tickers, key=lambda x: x["price24hPcnt"], reverse=True)
    gainers = sorted_by_change[:15]
    losers  = sorted_by_change[-15:][::-1]

    # 5. Funding leaderboard — sort by |funding rate|
    funding_sorted = sorted(filtered_tickers, key=lambda x: abs(x["fundingRate"]), reverse=True)

    # 6. Alert engine
    thresholds = {
        "funding_rate":    funding_threshold,
        "oi_change_pct":   oi_threshold,
        "ls_long_bull":    ls_bull,
        "ls_long_bear":    ls_bear,
        "funding_extreme": DEFAULT_THRESHOLDS["funding_extreme"],
        "gainer_min_pct":  DEFAULT_THRESHOLDS["gainer_min_pct"],
        "loser_min_pct":   DEFAULT_THRESHOLDS["loser_min_pct"],
    }
    alerts = evaluate_alerts(filtered_tickers, oi_results, ls_results, thresholds)

    # 7. Store in history
    ts = int(time.time() * 1000)
    history["tickers"].appendleft({"ts": ts, "count": len(filtered_tickers)})
    history["alerts"].extendleft(alerts)

    return {
        "timestamp":    ts,
        "serverTime":   datetime.now(timezone.utc).isoformat(),
        "tickers":      filtered_tickers[:30],
        "funding":      funding_sorted[:30],
        "openInterest": oi_results,
        "longShort":    ls_results,
        "gainers":      gainers[:15],
        "losers":       losers[:15],
        "alerts":       alerts,
        "alertCount":   len(alerts),
        "meta": {
            "symbolsQueried": len(sym_list),
            "tickersFetched": len(all_tickers),
            "oiFetched":      len(oi_results),
            "lsFetched":      len(ls_results),
        }
    }


@app.get("/api/funding")
async def get_funding(limit: int = Query(default=30, le=100)):
    """Funding rates for all linear USDT perps, sorted by |rate|."""
    async with httpx.AsyncClient() as client:
        tickers = await fetch_all_tickers(client)
    sorted_tickers = sorted(tickers, key=lambda x: abs(x["fundingRate"]), reverse=True)
    return {"timestamp": int(time.time() * 1000), "data": sorted_tickers[:limit]}


@app.get("/api/oi/{symbol}")
async def get_oi(symbol: str, interval: str = "1h", limit: int = 24):
    """OI history for a specific symbol. Example: /api/oi/BTCUSDT"""
    sym = symbol.upper()
    if not sym.endswith("USDT"):
        sym += "USDT"
    async with httpx.AsyncClient() as client:
        result = await fetch_open_interest_history(client, sym, interval, limit)
    if not result:
        return JSONResponse(status_code=404, content={"error": f"No OI data for {sym}"})
    return result


@app.get("/api/ls/{symbol}")
async def get_ls(symbol: str, period: str = "1h"):
    """Long/Short ratio for a specific symbol. Example: /api/ls/BTCUSDT"""
    sym = symbol.upper()
    if not sym.endswith("USDT"):
        sym += "USDT"
    async with httpx.AsyncClient() as client:
        result = await fetch_long_short_ratio(client, sym, period)
    if not result:
        return JSONResponse(status_code=404, content={"error": f"No L/S data for {sym}"})
    return result


@app.get("/api/gainers")
async def get_gainers(limit: int = Query(default=20, le=50)):
    """Top gainers/losers by 24h % change."""
    async with httpx.AsyncClient() as client:
        tickers = await fetch_all_tickers(client)
    sorted_t = sorted(tickers, key=lambda x: x["price24hPcnt"], reverse=True)
    return {
        "timestamp": int(time.time() * 1000),
        "gainers":   sorted_t[:limit],
        "losers":    sorted_t[-limit:][::-1],
    }


@app.get("/api/alerts/history")
async def get_alert_history(limit: int = Query(default=100, le=500)):
    """Recent alerts fired by the backend engine."""
    return {
        "timestamp": int(time.time() * 1000),
        "alerts":    list(history["alerts"])[:limit],
        "total":     len(history["alerts"]),
    }


@app.get("/api/health")
async def health():
    return {
        "status":    "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "uptime":    "see Render dashboard",
        "history":   {k: len(v) for k, v in history.items()},
    }
