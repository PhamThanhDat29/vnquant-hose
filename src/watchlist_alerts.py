from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import requests

from src.data_loader import VN_TZ, load_latest_ohlcv
from src.growth_screener import round_hose_tick
from src.reversal_signals import evaluate_reversal_convergence

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WATCHLIST_FILE = BASE_DIR / "data_cache" / "user_watchlist.json"
HEADERS_JSON = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}

_WL_LOCK = threading.Lock()
_PEER_LOCK = threading.Lock()
_PEER_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_PEER_TTL_SECONDS = 600.0

SECTOR_PEER_GROUPS: dict[str, tuple[str, list[str]]] = {
    "TECH": ("Công nghệ & Viễn thông", ["FPT", "CMG", "CTR", "ELC", "FOX", "VGI"]),
    "BANK": ("Ngân hàng", ["VCB", "BID", "CTG", "TCB", "MBB", "ACB", "VPB", "HDB", "STB", "VIB", "TPB", "SHB", "LPB", "SSB", "MSB", "OCB", "EIB"]),
    "SEC": ("Chứng khoán", ["SSI", "VCI", "HCM", "VND", "FTS", "BSI", "MBS", "SHS", "VIX", "CTS", "ORS"]),
    "STEEL": ("Thép & Vật liệu", ["HPG", "HSG", "NKG", "VGS", "TVN"]),
    "RETAIL": ("Bán lẻ & Tiêu dùng", ["MWG", "PNJ", "FRT", "DGW", "MSN", "VNM", "SAB", "KDC", "DBC"]),
    "REALESTATE": ("Bất động sản & KCN", ["VHM", "VIC", "VRE", "KDH", "NLG", "DXG", "DIG", "PDR", "NVL", "KBC", "IDC", "SZC", "BCM", "SIP"]),
    "OIL_CHEM": ("Dầu khí & Hóa chất", ["GAS", "PLX", "PVS", "PVD", "BSR", "PVT", "DGC", "DPM", "DCM", "GVR", "PHR"]),
    "POWER_INFRA": ("Điện, Xây dựng & Vận tải", ["REE", "POW", "PC1", "NT2", "GEG", "VCG", "HHV", "CTD", "GMD", "HAH", "VJC", "ACV"]),
}


def _now_str() -> str:
    return pd.Timestamp.now(tz=VN_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _default_items() -> list[dict[str, Any]]:
    now = _now_str()
    return [
        {"symbol": s, "buyAlertPrice": 0.0, "slAlertPrice": 0.0, "note": "", "addedAt": now, "lastAlertAt": None}
        for s in ["FPT", "VCB", "HPG", "MWG", "SSI"]
    ]


def load_watchlist_items(path: Path | str = DEFAULT_WATCHLIST_FILE) -> list[dict[str, Any]]:
    p = Path(path)
    with _WL_LOCK:
        if not p.is_file():
            items = _default_items()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
            return items
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            items = raw.get("items") if isinstance(raw, dict) else raw
            if isinstance(items, list):
                return items
        except Exception:
            pass
        return _default_items()


def _save_watchlist_items(items: list[dict[str, Any]], path: Path | str = DEFAULT_WATCHLIST_FILE) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"items": items, "updatedAt": _now_str()}, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(p))


def toggle_watchlist_symbol(symbol: str, path: Path | str = DEFAULT_WATCHLIST_FILE) -> dict[str, Any]:
    sym = symbol.strip().upper()
    if not sym:
        raise ValueError("Mã cổ phiếu không hợp lệ.")
    items = load_watchlist_items(path)
    exists = any(str(x.get("symbol", "")).upper() == sym for x in items)
    if exists:
        items = [x for x in items if str(x.get("symbol", "")).upper() != sym]
        starred = False
    else:
        items.insert(0, {"symbol": sym, "buyAlertPrice": 0.0, "slAlertPrice": 0.0, "note": "", "addedAt": _now_str(), "lastAlertAt": None})
        starred = True
    with _WL_LOCK:
        _save_watchlist_items(items, path)
    return {"symbol": sym, "starred": starred, "count": len(items), "symbols": [x["symbol"] for x in items]}


def update_watchlist_alert(
    symbol: str,
    buy_alert_price: float = 0.0,
    sl_alert_price: float = 0.0,
    note: str = "",
    path: Path | str = DEFAULT_WATCHLIST_FILE,
) -> dict[str, Any]:
    sym = symbol.strip().upper()
    if not sym:
        raise ValueError("Mã cổ phiếu không hợp lệ.")
    items = load_watchlist_items(path)
    found = None
    for it in items:
        if str(it.get("symbol", "")).upper() == sym:
            it["buyAlertPrice"] = max(0.0, float(buy_alert_price or 0.0))
            it["slAlertPrice"] = max(0.0, float(sl_alert_price or 0.0))
            it["note"] = str(note or "").strip()[:120]
            found = it
            break
    if found is None:
        found = {
            "symbol": sym,
            "buyAlertPrice": max(0.0, float(buy_alert_price or 0.0)),
            "slAlertPrice": max(0.0, float(sl_alert_price or 0.0)),
            "note": str(note or "").strip()[:120],
            "addedAt": _now_str(),
            "lastAlertAt": None,
        }
        items.insert(0, found)
    with _WL_LOCK:
        _save_watchlist_items(items, path)
    return found


def evaluate_watchlist_with_signals(
    cache_dir: Path | str = BASE_DIR / "data_cache",
    path: Path | str = DEFAULT_WATCHLIST_FILE,
    *,
    ohlcv_loader_override: Optional[Any] = None,
) -> dict[str, Any]:
    items = load_watchlist_items(path)

    def _eval_one(it: dict[str, Any]) -> dict[str, Any]:
        sym = str(it.get("symbol", "")).upper()
        buy_px = float(it.get("buyAlertPrice") or 0.0)
        sl_px = float(it.get("slAlertPrice") or 0.0)
        try:
            df = ohlcv_loader_override(sym) if ohlcv_loader_override is not None else load_latest_ohlcv(sym, cache_dir=cache_dir, force_refresh=False)
            if df is None or df.empty:
                raise ValueError("No data")
            last_c = float(df["close"].iloc[-1])
            prev_c = float(df["close"].iloc[-2]) if len(df) >= 2 else last_c
            chg_pct = ((last_c / prev_c) - 1.0) * 100.0 if prev_c > 0 else 0.0
            rev = evaluate_reversal_convergence(df, is_index=False)
            triggers: list[str] = []
            if int(rev.get("bullCount", 0)) >= 5:
                triggers.append(f"▲ Hội tụ {rev['bullCount']}/7 ĐẢO CHIỀU TĂNG")
            elif int(rev.get("bearCount", 0)) >= 5:
                triggers.append(f"▼ Hội tụ {rev['bearCount']}/7 ĐẢO CHIỀU GIẢM")
            if buy_px > 0 and last_c <= buy_px:
                triggers.append(f"🎯 Chạm vùng Mua ({last_c:,.0f}đ <= {buy_px:,.0f}đ)")
            if sl_px > 0 and last_c <= sl_px:
                triggers.append(f"🛑 Chạm Cắt lỗ SL ({last_c:,.0f}đ <= {sl_px:,.0f}đ)")

            return {
                "symbol": sym,
                "close": round_hose_tick(last_c),
                "dayChgPct": round(chg_pct, 2),
                "latestDate": pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d"),
                "buyAlertPrice": buy_px,
                "slAlertPrice": sl_px,
                "note": it.get("note") or "",
                "reversal": {
                    "direction": rev["direction"],
                    "verdict": rev["verdict"],
                    "bullCount": rev["bullCount"],
                    "bearCount": rev["bearCount"],
                },
                "triggers": triggers,
                "lastAlertAt": it.get("lastAlertAt"),
            }
        except Exception:
            return {
                "symbol": sym,
                "close": 0.0,
                "dayChgPct": 0.0,
                "latestDate": "",
                "buyAlertPrice": buy_px,
                "slAlertPrice": sl_px,
                "note": it.get("note") or "",
                "reversal": {"direction": "neutral", "verdict": "Chưa có dữ liệu", "bullCount": 0, "bearCount": 0},
                "triggers": [],
                "lastAlertAt": it.get("lastAlertAt"),
            }

    workers = 4 if os.getenv("VNQUANT_CLOUD_LITE") == "1" else 8
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(items) or 1))) as pool:
        enriched = list(pool.map(_eval_one, items))

    return {
        "updatedAt": _now_str(),
        "telegramConfigured": bool((os.getenv("TELEGRAM_BOT_TOKEN") or "").strip() and (os.getenv("TELEGRAM_CHAT_ID") or "").strip()),
        "symbols": [x["symbol"] for x in enriched],
        "items": enriched,
    }


def scan_and_send_telegram_alerts(
    cache_dir: Path | str = BASE_DIR / "data_cache",
    path: Path | str = DEFAULT_WATCHLIST_FILE,
    *,
    force_notify: bool = False,
    ohlcv_loader_override: Optional[Any] = None,
) -> dict[str, Any]:
    """Scan personal watchlist and send Telegram alert for >=5/7 reversal convergence or price triggers."""
    res = evaluate_watchlist_with_signals(cache_dir=cache_dir, path=path, ohlcv_loader_override=ohlcv_loader_override)
    triggered = [x for x in res["items"] if x["triggers"]]

    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        return {"sent": False, "reason": "Chưa cấu hình TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID", "triggeredCount": len(triggered), "triggered": triggered}

    if not triggered and not force_notify:
        return {"sent": False, "reason": "Chưa có mã nào chạm ngưỡng cảnh báo (>=5/7 đảo chiều hoặc giá mục tiêu).", "triggeredCount": 0, "triggered": []}

    lines = ["🔔 VNQuant AI — Cảnh báo Watchlist & Đảo chiều:"]
    if triggered:
        for item in triggered:
            trig_txt = " | ".join(item["triggers"])
            lines.append(f"• {item['symbol']} ({item['close']:,.0f}đ, {item['dayChgPct']:+.2f}%): {trig_txt}")
    else:
        lines.append("• Đã quét toàn bộ Watchlist — Chưa có mã nào đạt >=5/7 đảo chiều hoặc chạm mốc giá.")
        for item in res["items"][:5]:
            r = item["reversal"]
            lines.append(f"  - {item['symbol']}: {item['close']:,.0f}đ | ▲{r['bullCount']}/7 ▼{r['bearCount']}/7")

    text = "\n".join(lines)
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
        timeout=10,
    )
    if not resp.ok:
        return {"sent": False, "reason": f"Telegram HTTP {resp.status_code}", "triggeredCount": len(triggered), "triggered": triggered}

    # Stamp lastAlertAt for triggered items
    if triggered:
        raw_items = load_watchlist_items(path)
        now = _now_str()
        trig_syms = {x["symbol"] for x in triggered}
        for it in raw_items:
            if str(it.get("symbol", "")).upper() in trig_syms:
                it["lastAlertAt"] = now
        with _WL_LOCK:
            _save_watchlist_items(raw_items, path)

    return {"sent": True, "triggeredCount": len(triggered), "triggered": triggered, "message": text}


def _find_peer_group(symbol: str) -> tuple[str, list[str]]:
    sym = symbol.strip().upper()
    for _, (label, members) in SECTOR_PEER_GROUPS.items():
        if sym in members:
            peers = [sym] + [m for m in members if m != sym][:4]
            return label, peers
    return "VN30 Tiêu biểu", [sym] + [m for m in ["FPT", "VCB", "HPG", "MWG", "SSI"] if m != sym][:4]


def _fetch_ratios_batch(symbols: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    if not symbols:
        return out
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/ratios/latest",
            params={
                "filter": "ratioCode:PRICE_TO_EARNINGS,PRICE_TO_BOOK,ROAE_TR_AVG5Q,MARKETCAP",
                "where": "code:" + ",".join(symbols),
                "size": len(symbols) * 6,
            },
            headers=HEADERS_JSON,
            timeout=8,
        )
        if resp.ok:
            for r in resp.json().get("data") or []:
                c = str(r.get("code") or "").strip().upper()
                rc = str(r.get("ratioCode") or "")
                val = r.get("value")
                if c and val is not None:
                    out.setdefault(c, {})[rc] = float(val)
    except Exception:
        pass
    return out


def get_peer_comparison(
    symbol: str,
    cache_dir: Path | str = BASE_DIR / "data_cache",
    *,
    ohlcv_loader_override: Optional[Any] = None,
) -> dict[str, Any]:
    """Compare target stock against top 4 same-sector peers (price, 1M%, P/E, P/B, ROE, 7-criteria reversal)."""
    sym = symbol.strip().upper()
    now = time.monotonic()
    with _PEER_LOCK:
        if sym in _PEER_CACHE and ohlcv_loader_override is None:
            ts, cached = _PEER_CACHE[sym]
            if (now - ts) < _PEER_TTL_SECONDS:
                return cached

    sector_name, peer_syms = _find_peer_group(sym)
    ratios_map = _fetch_ratios_batch(peer_syms)

    def _one(s: str) -> dict[str, Any]:
        rm = ratios_map.get(s) or {}
        pe = round(float(rm.get("PRICE_TO_EARNINGS") or 0.0), 2)
        pb = round(float(rm.get("PRICE_TO_BOOK") or 0.0), 2)
        roe = round(float(rm.get("ROAE_TR_AVG5Q") or 0.0) * 100.0, 1) if float(rm.get("ROAE_TR_AVG5Q") or 0.0) <= 2.0 else round(float(rm.get("ROAE_TR_AVG5Q") or 0.0), 1)
        mcap_trn = round(float(rm.get("MARKETCAP") or 0.0) / 1e12, 1)
        try:
            df = ohlcv_loader_override(s) if ohlcv_loader_override is not None else load_latest_ohlcv(s, cache_dir=cache_dir, force_refresh=False)
            c_now = float(df["close"].iloc[-1])
            c_1m = float(df["close"].iloc[-22]) if len(df) >= 22 else float(df["close"].iloc[0])
            chg_1m = ((c_now / c_1m) - 1.0) * 100.0 if c_1m > 0 else 0.0
            rev = evaluate_reversal_convergence(df, is_index=False, valuation_info={"pe": pe, "pb": pb})
        except Exception:
            c_now = 0.0
            chg_1m = 0.0
            rev = {"direction": "neutral", "bullCount": 0, "bearCount": 0, "verdict": "N/A"}

        return {
            "symbol": s,
            "isTarget": s == sym,
            "close": round_hose_tick(c_now),
            "chg1mPct": round(chg_1m, 2),
            "pe": pe,
            "pb": pb,
            "roePct": roe,
            "marketCapTrn": mcap_trn,
            "reversal": {
                "direction": rev["direction"],
                "bullCount": rev["bullCount"],
                "bearCount": rev["bearCount"],
                "verdict": rev["verdict"],
            },
        }

    with ThreadPoolExecutor(max_workers=min(5, len(peer_syms))) as pool:
        rows = list(pool.map(_one, peer_syms))

    payload = {
        "symbol": sym,
        "sectorName": sector_name,
        "updatedAt": _now_str(),
        "peers": rows,
    }
    if ohlcv_loader_override is None:
        with _PEER_LOCK:
            _PEER_CACHE[sym] = (time.monotonic(), payload)
    return payload
