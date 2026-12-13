from __future__ import annotations

import datetime as dt
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
import requests

from src.data_loader import is_index_symbol, load_data, read_watchlist
from src.macro_market import HEADERS_JSON, get_macro_market_snapshot
from src.recommender import DEFAULT_VN100_UNIVERSE, _round_hose_tick

VN30_SYMBOLS: list[str] = [
    "ACB", "BCM", "BID", "BVH", "CTG", "FPT", "GAS", "GVR", "HDB", "HPG",
    "LPB", "MBB", "MSN", "MWG", "PLX", "POW", "SAB", "SHB", "SSB", "SSI",
    "STB", "TCB", "TPB", "VCB", "VHM", "VIB", "VIC", "VJC", "VNM", "VPB",
]

GLOBAL_FORECAST_ASSETS: list[dict[str, str]] = [
    {"symbol": "GC=F", "display": "VÀNG (XAU)", "name": "Vàng thế giới (USD/oz)", "group": "gold", "groupLabel": "Vàng & Kim loại"},
    {"symbol": "SI=F", "display": "BẠC (XAG)", "name": "Bạc thế giới (USD/oz)", "group": "gold", "groupLabel": "Vàng & Kim loại"},
    {"symbol": "BZ=F", "display": "DẦU BRENT", "name": "Dầu thô Brent (USD/thùng)", "group": "commodity", "groupLabel": "Hàng hóa"},
    {"symbol": "CL=F", "display": "DẦU WTI", "name": "Dầu thô WTI (USD/thùng)", "group": "commodity", "groupLabel": "Hàng hóa"},
    {"symbol": "HG=F", "display": "ĐỒNG (COPPER)", "name": "Đồng thế giới (USD/lb)", "group": "commodity", "groupLabel": "Hàng hóa"},
    {"symbol": "BTC-USD", "display": "BTC", "name": "Bitcoin (USD)", "group": "crypto", "groupLabel": "Crypto"},
    {"symbol": "ETH-USD", "display": "ETH", "name": "Ethereum (USD)", "group": "crypto", "groupLabel": "Crypto"},
    {"symbol": "SOL-USD", "display": "SOL", "name": "Solana (USD)", "group": "crypto", "groupLabel": "Crypto"},
]

FORECAST_CACHE_LOCK = threading.Lock()
FORECAST_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
FORECAST_TTL_SECONDS = 300.0


def _wilder_rsi_last(closes: np.ndarray, period: int = 14) -> float:
    if len(closes) < period + 2:
        return 50.0
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss <= 1e-12:
        return 95.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def _ema_last(values: np.ndarray, span: int) -> float:
    if len(values) == 0:
        return 0.0
    return float(pd.Series(values).ewm(span=span, adjust=False).mean().iloc[-1])


def _fmt_target_price(val: float, group: str) -> float:
    px = max(0.01, float(val))
    if group == "stock":
        return _round_hose_tick(px)
    if px >= 1000.0:
        return round(px, 2)
    if px >= 10.0:
        return round(px, 2)
    return round(px, 3)


def compute_multi_horizon_forecast(
    *,
    symbol: str,
    display: str,
    name: str,
    group: str,
    group_label: str,
    realtime_price: float,
    day_chg_pct: float,
    daily_closes: list[float],
    daily_highs: Optional[list[float]] = None,
    daily_lows: Optional[list[float]] = None,
    hourly_closes: Optional[list[float]] = None,
    foreign_net_bn: float = 0.0,
    macro_regime_score: float = 50.0,
) -> Optional[dict[str, Any]]:
    """Compute grounded quantitative price & % forecasts for 1h, 1d, 1w, 1m, 3m vs realtime price."""
    closes = np.array([float(x) for x in daily_closes if x is not None and float(x) > 0], dtype=float)
    if len(closes) < 15 or realtime_price <= 0:
        return None

    rt = float(realtime_price)
    ema5 = _ema_last(closes, 5)
    ema20 = _ema_last(closes, 20)
    sma20 = float(np.mean(closes[-20:])) if len(closes) >= 20 else float(np.mean(closes))
    sma50 = float(np.mean(closes[-50:])) if len(closes) >= 50 else sma20
    sma100 = float(np.mean(closes[-100:])) if len(closes) >= 100 else sma50
    rsi14 = _wilder_rsi_last(closes, 14)

    ret5 = ((rt - closes[-6]) / closes[-6]) if len(closes) >= 6 else 0.0
    ret20 = ((rt - closes[-21]) / closes[-21]) if len(closes) >= 21 else ret5
    ret60 = ((rt - closes[-61]) / closes[-61]) if len(closes) >= 61 else ret20

    # Daily volatility estimate via ATR14 or close-to-close std
    if daily_highs and daily_lows and len(daily_highs) == len(daily_closes):
        hi = np.array(daily_highs[-15:], dtype=float)
        lo = np.array(daily_lows[-15:], dtype=float)
        atr_pct = float(np.mean((hi - lo) / np.maximum(lo, 1e-6)))
    else:
        log_rets = np.diff(np.log(closes[-21:]))
        atr_pct = float(np.std(log_rets)) * 1.35 if len(log_rets) >= 5 else 0.018
    vol_1d = max(0.005, min(0.055, atr_pct))

    # Trend & mean-reversion signals
    trend_short = (ema5 - ema20) / max(ema20, 1e-6)
    trend_med = (rt - sma50) / max(sma50, 1e-6)
    trend_long = (sma50 - sma100) / max(sma100, 1e-6)

    # RSI dampener / bounce factor
    rsi_bias = 0.0
    if rsi14 >= 76.0:
        rsi_bias = -0.35
    elif rsi14 <= 30.0:
        rsi_bias = 0.35
    elif 50.0 <= rsi14 <= 68.0:
        rsi_bias = 0.15

    # Macro & Foreign flow tilt (bounded)
    macro_tilt = ((float(macro_regime_score) - 50.0) / 50.0) * 0.22 if group in {"stock", "index"} else 0.0
    foreign_tilt = max(-0.25, min(0.25, float(foreign_net_bn) / 60.0)) if group == "stock" else 0.0

    # 1. 1-hour forecast
    if hourly_closes and len(hourly_closes) >= 12:
        hc = np.array([float(x) for x in hourly_closes if x is not None and float(x) > 0], dtype=float)
        h_ema5 = _ema_last(hc, 5)
        h_ema12 = _ema_last(hc, 12)
        h_rsi = _wilder_rsi_last(hc, 10)
        h_mom = (h_ema5 - h_ema12) / max(h_ema12, 1e-6)
        h_mr = 0.0015 if h_rsi < 30 else (-0.0015 if h_rsi > 75 else 0.0)
        pct_1h = (h_mom * 0.65 + (day_chg_pct / 100.0) * 0.08 + h_mr) * 100.0
    else:
        pct_1h = ((day_chg_pct / 100.0) * 0.18 + trend_short * 0.12 + foreign_tilt * 0.004) * 100.0

    cap_1h = 3.5 if group == "crypto" else (2.2 if group in {"stock", "commodity", "gold"} else 1.5)
    pct_1h = max(-cap_1h, min(cap_1h, pct_1h))

    # 2. 1-day forecast
    dir_1d = 0.45 * np.tanh(trend_short * 18.0) + 0.20 * np.tanh(ret5 * 10.0) + rsi_bias * 0.4 + foreign_tilt * 0.35 + macro_tilt * 0.25
    pct_1d = dir_1d * vol_1d * 100.0 * 0.95
    cap_1d = 10.0 if group == "crypto" else (6.5 if group == "stock" else 4.5)
    pct_1d = max(-cap_1d, min(cap_1d, pct_1d))

    # 3. 1-week (5 sessions) forecast
    dir_1w = (
        0.40 * np.tanh(trend_short * 14.0)
        + 0.30 * np.tanh(trend_med * 8.0)
        + 0.20 * np.tanh(ret20 * 5.0)
        + rsi_bias * 0.35
        + foreign_tilt * 0.40
        + macro_tilt * 0.35
    )
    pct_1w = dir_1w * (vol_1d * math.sqrt(5.0)) * 100.0 * 0.85
    cap_1w = 22.0 if group == "crypto" else (15.0 if group == "stock" else 11.0)
    pct_1w = max(-cap_1w, min(cap_1w, pct_1w))

    # 4. 1-month (20 sessions) forecast
    dir_1m = (
        0.35 * np.tanh(trend_med * 8.0)
        + 0.30 * np.tanh(ret20 * 4.0)
        + 0.20 * np.tanh(trend_long * 8.0)
        + rsi_bias * 0.25
        + foreign_tilt * 0.35
        + macro_tilt * 0.45
    )
    pct_1m = dir_1m * (vol_1d * math.sqrt(20.0)) * 100.0 * 0.72
    cap_1m = 40.0 if group == "crypto" else (28.0 if group == "stock" else 20.0)
    pct_1m = max(-cap_1m, min(cap_1m, pct_1m))

    # 5. 3-month (60 sessions) forecast
    dir_3m = (
        0.35 * np.tanh(trend_med * 7.0)
        + 0.35 * np.tanh(ret60 * 3.0)
        + 0.25 * np.tanh(trend_long * 7.0)
        + foreign_tilt * 0.30
        + macro_tilt * 0.55
    )
    pct_3m = dir_3m * (vol_1d * math.sqrt(60.0)) * 100.0 * 0.58
    cap_3m = 65.0 if group == "crypto" else (45.0 if group == "stock" else 32.0)
    pct_3m = max(-cap_3m, min(cap_3m, pct_3m))

    def _pack(p_chg: float) -> dict[str, float]:
        p_r = round(float(p_chg), 2)
        t_px = _fmt_target_price(rt * (1.0 + p_r / 100.0), group)
        return {"price": t_px, "pct": p_r}

    f_1h = _pack(pct_1h)
    f_1d = _pack(pct_1d)
    f_1w = _pack(pct_1w)
    f_1m = _pack(pct_1m)
    f_3m = _pack(pct_3m)

    # Composite growth impression score for Top-5 ranking
    growth_score = round(
        0.10 * f_1h["pct"]
        + 0.18 * f_1d["pct"]
        + 0.25 * f_1w["pct"]
        + 0.27 * f_1m["pct"]
        + 0.20 * f_3m["pct"]
        + (0.6 if rt >= sma20 and rt >= sma50 else -0.4)
        + (0.5 if foreign_net_bn >= 3.0 else (-0.5 if foreign_net_bn <= -10.0 else 0.0)),
        2,
    )

    avg_med = (f_1w["pct"] + f_1m["pct"] + f_3m["pct"]) / 3.0
    if avg_med >= 5.0 and f_1d["pct"] > 0:
        trend_label = "Tăng mạnh"
    elif avg_med >= 1.2:
        trend_label = "Tăng"
    elif avg_med <= -5.0:
        trend_label = "Giảm mạnh"
    elif avg_med <= -1.2:
        trend_label = "Giảm"
    else:
        trend_label = "Đi ngang"

    return {
        "symbol": symbol,
        "display": display,
        "name": name,
        "group": group,
        "groupLabel": group_label,
        "realtimePrice": round(rt, 2),
        "dayChgPct": round(float(day_chg_pct), 2),
        "rsi14": round(rsi14, 1),
        "foreignNetBn": round(float(foreign_net_bn), 2),
        "trendLabel": trend_label,
        "growthScore": growth_score,
        "isTop5": False,
        "top5Rank": None,
        "f1h": f_1h,
        "f1d": f_1d,
        "f1w": f_1w,
        "f1m": f_1m,
        "f3m": f_3m,
    }


def _fetch_yahoo_series(symbol: str, interval: str = "1d", range_str: str = "1y", timeout: int = 8) -> dict[str, Any]:
    try:
        resp = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
            params={"range": range_str, "interval": interval},
            headers=HEADERS_JSON,
            timeout=timeout,
        )
        if not resp.ok:
            return {}
        res0 = ((resp.json().get("chart") or {}).get("result") or [None])[0] or {}
        meta = res0.get("meta") or {}
        q = ((res0.get("indicators") or {}).get("quote") or [{}])[0]
        closes = [float(c) for c in (q.get("close") or []) if c is not None]
        highs = [float(h) if h is not None else closes[-1] for h, c in zip(q.get("high") or [], q.get("close") or []) if c is not None]
        lows = [float(l) if l is not None else closes[-1] for l, c in zip(q.get("low") or [], q.get("close") or []) if c is not None]
        rt = float(meta.get("regularMarketPrice") or (closes[-1] if closes else 0.0))
        prev = float(meta.get("chartPreviousClose") or (closes[-2] if len(closes) >= 2 else rt))
        if len(closes) >= 2 and interval == "1d":
            prev = closes[-2]
        day_chg = ((rt - prev) / prev) * 100.0 if prev > 0 else 0.0
        return {
            "rt": rt,
            "dayChgPct": day_chg,
            "closes": closes,
            "highs": highs,
            "lows": lows,
        }
    except Exception:
        return {}


def get_trend_forecast_board(
    *,
    scope: str = "vn30",
    custom_symbols: Optional[list[str]] = None,
    cache_dir: Union[str, Path] = "data_cache",
    watchlist_path: Union[str, Path] = "watchlist.txt",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Build sortable multi-asset & VN30/VN100/custom trend forecast board with Top 5 VN-Index pinned."""
    sc = (scope or "vn30").strip().lower()
    if sc not in {"vn30", "vn100", "watchlist", "custom"}:
        sc = "vn30"
    custom_clean = sorted({s.strip().upper() for s in (custom_symbols or []) if s and s.strip() and not is_index_symbol(s)})
    cache_key = f"{sc}:{','.join(custom_clean)}:{Path(cache_dir).resolve()}"
    now = time.monotonic()

    with FORECAST_CACHE_LOCK:
        if not force_refresh and cache_key in FORECAST_CACHE:
            ts, cached = FORECAST_CACHE[cache_key]
            if (now - ts) < FORECAST_TTL_SECONDS:
                return cached

    t0 = time.perf_counter()
    macro_snap = get_macro_market_snapshot(cache_dir=cache_dir, force_refresh=force_refresh)
    regime_score = float((macro_snap.get("regime") or {}).get("score", 50.0))
    per_symbol_rt = (macro_snap.get("market") or {}).get("perSymbol") or {}

    if sc == "vn100":
        stock_universe = list(DEFAULT_VN100_UNIVERSE)
    elif sc == "watchlist":
        wl = [s for s in read_watchlist(watchlist_path) if not is_index_symbol(s)]
        stock_universe = sorted(set(wl) | set(custom_clean))
    elif sc == "custom":
        stock_universe = custom_clean or ["FPT", "VCB", "HPG", "MWG", "SSI"]
    else:
        stock_universe = sorted(set(VN30_SYMBOLS) | set(custom_clean))

    # Ensure Top 5 VN-Index growth leaders always evaluates at least VN30 + requested scope
    eval_stocks = sorted(set(stock_universe) | set(VN30_SYMBOLS))

    rows_global: list[dict[str, Any]] = []
    rows_stocks: list[dict[str, Any]] = []
    vnindex_row: Optional[dict[str, Any]] = None

    def _eval_global(asset: dict[str, str]) -> Optional[dict[str, Any]]:
        sym = asset["symbol"]
        d1 = _fetch_yahoo_series(sym, "1d", "1y", timeout=8)
        if not d1 or not d1.get("closes"):
            return None
        h1 = _fetch_yahoo_series(sym, "1h", "5d", timeout=6)
        return compute_multi_horizon_forecast(
            symbol=sym,
            display=asset["display"],
            name=asset["name"],
            group=asset["group"],
            group_label=asset["groupLabel"],
            realtime_price=d1["rt"],
            day_chg_pct=d1["dayChgPct"],
            daily_closes=d1["closes"],
            daily_highs=d1.get("highs"),
            daily_lows=d1.get("lows"),
            hourly_closes=h1.get("closes"),
            macro_regime_score=regime_score,
        )

    def _eval_vnindex() -> Optional[dict[str, Any]]:
        try:
            df_d = load_data("VNINDEX", resolution="D", cache_dir=cache_dir)
            if df_d is None or df_d.empty:
                return None
            df_d = df_d.sort_values("date").reset_index(drop=True)
            closes = df_d["close"].astype(float).tolist()
            rt = float(closes[-1])
            prev = float(closes[-2]) if len(closes) >= 2 else rt
            day_chg = ((rt - prev) / prev) * 100.0 if prev > 0 else 0.0
            h_closes = None
            try:
                df_h = load_data("VNINDEX", resolution="60", cache_dir=cache_dir)
                if df_h is not None and not df_h.empty:
                    h_closes = df_h.sort_values("date")["close"].astype(float).tail(60).tolist()
            except Exception:
                pass
            return compute_multi_horizon_forecast(
                symbol="VNINDEX",
                display="VN-INDEX",
                name="Chỉ số VN-Index (HOSE)",
                group="index",
                group_label="Thị trường chung",
                realtime_price=rt,
                day_chg_pct=day_chg,
                daily_closes=closes[-260:],
                daily_highs=df_d["high"].astype(float).tail(260).tolist(),
                daily_lows=df_d["low"].astype(float).tail(260).tolist(),
                hourly_closes=h_closes,
                macro_regime_score=regime_score,
            )
        except Exception:
            return None

    def _eval_stock(sym: str) -> Optional[dict[str, Any]]:
        try:
            df = load_data(sym, resolution="D", cache_dir=cache_dir)
            if df is None or df.empty:
                return None
            df = df.sort_values("date").reset_index(drop=True)
            closes = df["close"].astype(float).tolist()
            rt_info = per_symbol_rt.get(sym) or {}
            rt = float(rt_info.get("matchedPrice") or closes[-1])
            if rt <= 0:
                rt = float(closes[-1])
            prev = float(closes[-2]) if len(closes) >= 2 else rt
            day_chg = float(rt_info["dayChgPct"]) if rt_info.get("dayChgPct") is not None else (
                ((rt - prev) / prev) * 100.0 if prev > 0 else 0.0
            )
            f_net = float(rt_info.get("netForeignBn", 0.0))
            return compute_multi_horizon_forecast(
                symbol=sym,
                display=sym,
                name=f"Cổ phiếu {sym} (HOSE)",
                group="stock",
                group_label="Cổ phiếu HOSE",
                realtime_price=rt,
                day_chg_pct=day_chg,
                daily_closes=closes[-260:],
                daily_highs=df["high"].astype(float).tail(260).tolist(),
                daily_lows=df["low"].astype(float).tail(260).tolist(),
                foreign_net_bn=f_net,
                macro_regime_score=regime_score,
            )
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=12) as pool:
        fut_idx = pool.submit(_eval_vnindex)
        fut_globals = [pool.submit(_eval_global, a) for a in GLOBAL_FORECAST_ASSETS]
        fut_stocks = {pool.submit(_eval_stock, s): s for s in eval_stocks}

        vnindex_row = fut_idx.result()
        for fg in fut_globals:
            try:
                item = fg.result()
                if item:
                    rows_global.append(item)
            except Exception:
                pass
        for fs in as_completed(fut_stocks):
            try:
                item = fs.result()
                if item:
                    rows_stocks.append(item)
            except Exception:
                pass

    # Rank Top 5 most impressive growth picks in VN-Index (from evaluated VN stocks)
    sorted_vn_growth = sorted(rows_stocks, key=lambda r: float(r.get("growthScore", 0.0)), reverse=True)
    top5_syms: list[str] = []
    top5_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(sorted_vn_growth[:5], start=1):
        r_copy = {**r, "isTop5": True, "top5Rank": idx}
        top5_rows.append(r_copy)
        top5_syms.append(r["symbol"])

    top5_set = set(top5_syms)
    scope_set = set(stock_universe)
    other_rows: list[dict[str, Any]] = []
    if vnindex_row:
        other_rows.append(vnindex_row)
    other_rows.extend(rows_global)
    for r in sorted(rows_stocks, key=lambda x: x["symbol"]):
        if r["symbol"] in scope_set and r["symbol"] not in top5_set:
            other_rows.append(r)

    updated_at = dt.datetime.now(dt.timezone(dt.timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S")
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    payload = {
        "updatedAt": updated_at,
        "elapsedMs": elapsed_ms,
        "scope": sc,
        "totalCount": len(top5_rows) + len(other_rows),
        "macroRegime": macro_snap.get("regime"),
        "top5Rows": top5_rows,
        "otherRows": other_rows,
    }
    with FORECAST_CACHE_LOCK:
        FORECAST_CACHE[cache_key] = (time.monotonic(), payload)
    return payload
