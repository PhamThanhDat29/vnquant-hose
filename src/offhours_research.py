from __future__ import annotations

import datetime as dt
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import requests

from src.adaptive_forecaster import forecast_adaptive_stock
from src.data_loader import VN_TZ, load_latest_ohlcv
from src.growth_screener import analyze_stock_structure, evaluate_market_regime, round_hose_tick
from src.indicator_optimizer import optimize_best_indicator_for_stock
from src.reversal_signals import evaluate_reversal_convergence
from src.watchlist_alerts import SECTOR_PEER_GROUPS

BASE_DIR = Path(__file__).resolve().parent.parent
HEADERS_JSON = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://dchart.vndirect.com.vn/",
    "Origin": "https://dchart.vndirect.com.vn",
}
HEADERS_XML = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/rss+xml, application/xml, text/xml, */*",
}

_MACRO_LOCK = threading.Lock()
_MACRO_CACHE: tuple[float, dict[str, Any]] = (0.0, {})
_MACRO_TTL = 180.0

_HEATMAP_LOCK = threading.Lock()
_HEATMAP_CACHE: tuple[float, dict[str, Any]] = (0.0, {})
_HEATMAP_TTL = 90.0

POS_KEYWORDS = (
    "tăng trưởng", "kỷ lục", "vượt đỉnh", "lãi lớn", "mua ròng", "bứt phá", "tích cực",
    "nâng hạng", "cổ tức", "mở rộng", "khởi sắc", "hồi phục", "lợi nhuận tăng", "dẫn dắt",
)
NEG_KEYWORDS = (
    "giảm mạnh", "bán ròng", "lỗ", "suy giảm", "rủi ro", "cảnh báo", "áp lực", "lao dốc",
    "tỷ giá tăng", "lạm phát", "bán tháo", "thận trọng", "sụt giảm", "nợ xấu", "phạt",
)


def _now_vn() -> pd.Timestamp:
    return pd.Timestamp.now(tz=VN_TZ)


def classify_vn_market_session(
    now: Optional[dt.datetime | pd.Timestamp] = None,
    *,
    active_start_hour: int = 7,
    active_end_hour: int = 19,
) -> dict[str, Any]:
    """Classify current Vietnam time into Auto-Trade operational phase (07:00-19:00 default window)."""
    ts = pd.Timestamp(now) if now is not None else _now_vn()
    if ts.tzinfo is None:
        ts = ts.tz_localize(VN_TZ)
    else:
        ts = ts.tz_convert(VN_TZ)

    start_h = max(0, min(23, int(active_start_hour)))
    end_h = max(1, min(24, int(active_end_hour)))
    hhmm = ts.hour * 60 + ts.minute
    is_weekday = ts.weekday() < 5
    in_active_window = (start_h * 60) <= hhmm < (end_h * 60)

    if not in_active_window:
        return {
            "code": "STANDBY_NIGHT",
            "label": f"Nghỉ đêm (ngoài khung {start_h:02d}:00–{end_h:02d}:00)",
            "shortLabel": "Nghỉ đêm",
            "isActiveWindow": False,
            "isMarketOpen": False,
            "shouldTrade": False,
            "shouldResearch": False,
            "nowVn": ts.strftime("%Y-%m-%d %H:%M:%S"),
        }

    # Live HOSE trading hours (Mon-Fri: 09:00-11:30 & 13:00-14:45)
    in_morning = (9 * 60) <= hhmm < (11 * 60 + 30)
    in_afternoon = (13 * 60) <= hhmm < (14 * 60 + 45)
    if is_weekday and (in_morning or in_afternoon):
        return {
            "code": "LIVE_TRADING",
            "label": "Trong phiên HOSE — Giao dịch tự động liên tục",
            "shortLabel": "Trong phiên HOSE",
            "isActiveWindow": True,
            "isMarketOpen": True,
            "shouldTrade": True,
            "shouldResearch": False,
            "nowVn": ts.strftime("%Y-%m-%d %H:%M:%S"),
        }

    if is_weekday and hhmm < (9 * 60):
        return {
            "code": "PRE_MARKET_RESEARCH",
            "label": "Tiền phiên (07:00–09:00) — Nghiên cứu & Lập kế hoạch mua/bán",
            "shortLabel": "Tiền phiên • Lập kế hoạch",
            "isActiveWindow": True,
            "isMarketOpen": False,
            "shouldTrade": False,
            "shouldResearch": True,
            "nowVn": ts.strftime("%Y-%m-%d %H:%M:%S"),
        }

    if is_weekday and (11 * 60 + 30) <= hhmm < (13 * 60):
        return {
            "code": "MIDDAY_REVIEW",
            "label": "Nghỉ trưa (11:30–13:00) — Đánh giá sáng & Chiến lược phiên chiều",
            "shortLabel": "Nghỉ trưa • Cập nhật chiều",
            "isActiveWindow": True,
            "isMarketOpen": False,
            "shouldTrade": False,
            "shouldResearch": True,
            "nowVn": ts.strftime("%Y-%m-%d %H:%M:%S"),
        }

    return {
        "code": "POST_MARKET_RESEARCH",
        "label": "Ngoài giờ giao dịch — Tổng hợp tin, vĩ mô & Lên chiến lược phiên tới",
        "shortLabel": "Ngoài giờ • Nghiên cứu AI",
        "isActiveWindow": True,
        "isMarketOpen": False,
        "shouldTrade": False,
        "shouldResearch": True,
        "nowVn": ts.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _score_headline_sentiment(title: str) -> str:
    low = (title or "").lower()
    p = sum(1 for k in POS_KEYWORDS if k in low)
    n = sum(1 for k in NEG_KEYWORDS if k in low)
    if p > n:
        return "positive"
    if n > p:
        return "negative"
    return "neutral"


def fetch_global_and_vn_macro_tape(*, force_refresh: bool = False) -> dict[str, Any]:
    """Fetch live VN indices + global macro assets (S&P 500, Gold, WTI Oil, USD/VND, BTC) for Ticker Tape & Research."""
    global _MACRO_CACHE
    now_m = time.monotonic()
    with _MACRO_LOCK:
        if not force_refresh and _MACRO_CACHE[1] and (now_m - _MACRO_CACHE[0]) < _MACRO_TTL:
            return _MACRO_CACHE[1]

    items: list[dict[str, Any]] = []

    def _fetch_vn_indices() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        codes = ["VNINDEX", "VN30", "HNX", "UPCOM"]
        try:
            r = requests.get(
                "https://api-finfo.vndirect.com.vn/v4/vnmarket_prices",
                params={"q": "code:" + ",".join(codes), "sort": "date:desc", "size": 12},
                headers=HEADERS_JSON,
                timeout=8,
            )
            if r.ok:
                seen: dict[str, dict[str, Any]] = {}
                for row in r.json().get("data") or []:
                    c = str(row.get("code") or "").upper()
                    if c in codes and c not in seen:
                        seen[c] = row
                for c in codes:
                    row = seen.get(c)
                    if not row:
                        continue
                    out.append(
                        {
                            "symbol": c,
                            "label": c,
                            "group": "VN",
                            "price": round(float(row.get("close") or 0.0), 2),
                            "pctChange": round(float(row.get("pctChange") or 0.0), 2),
                            "advances": int(row.get("advances") or 0),
                            "declines": int(row.get("declines") or 0),
                            "valueBn": round(float(row.get("nmValue") or 0.0) / 1e9, 1),
                        }
                    )
        except Exception:
            pass
        # Fallback to dchart-api / local OHLCV cache if api-finfo is geo-throttled (e.g. Render US)
        if not out:
            cache_dir = BASE_DIR / "data_cache"
            for sym, lbl in [("VNINDEX", "VNINDEX"), ("VN30", "VN30"), ("HNXINDEX", "HNX")]:
                try:
                    df = load_latest_ohlcv(sym, cache_dir=cache_dir, force_refresh=False)
                    if df is not None and len(df) >= 2:
                        c_now = float(df["close"].iloc[-1])
                        c_prev = float(df["close"].iloc[-2])
                        pct = ((c_now / c_prev) - 1.0) * 100.0 if c_prev > 0 else 0.0
                        out.append(
                            {
                                "symbol": sym,
                                "label": lbl,
                                "group": "VN",
                                "price": round(c_now, 2),
                                "pctChange": round(pct, 2),
                                "advances": 0,
                                "declines": 0,
                                "valueBn": 0.0,
                            }
                        )
                except Exception:
                    continue
        return out

    def _fetch_yahoo_one(ticker: str, label: str, group: str) -> Optional[dict[str, Any]]:
        try:
            r = requests.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
                params={"range": "5d", "interval": "1d"},
                headers=HEADERS_JSON,
                timeout=5,
            )
            if not r.ok:
                return None
            meta = (((r.json().get("chart") or {}).get("result") or [{}])[0]).get("meta") or {}
            px = float(meta.get("regularMarketPrice") or 0.0)
            prev = float(meta.get("chartPreviousClose") or meta.get("previousClose") or px)
            if px <= 0:
                return None
            pct = ((px / prev) - 1.0) * 100.0 if prev > 0 else 0.0
            return {
                "symbol": ticker,
                "label": label,
                "group": group,
                "price": round(px, 2),
                "pctChange": round(pct, 2),
            }
        except Exception:
            return None

    yahoo_specs = [
        ("^GSPC", "S&P 500", "GLOBAL"),
        ("GC=F", "Vàng (USD/oz)", "COMMODITY"),
        ("CL=F", "Dầu WTI", "COMMODITY"),
        ("VND=X", "USD/VND", "FX"),
        ("BTC-USD", "Bitcoin", "CRYPTO"),
    ]

    with ThreadPoolExecutor(max_workers=6) as pool:
        f_vn = pool.submit(_fetch_vn_indices)
        f_y = [pool.submit(_fetch_yahoo_one, tk, lb, gr) for tk, lb, gr in yahoo_specs]
        items.extend(f_vn.result())
        for fy in f_y:
            res = fy.result()
            if res:
                items.append(res)

    payload = {
        "updatedAt": _now_vn().strftime("%H:%M:%S • %d/%m/%Y"),
        "session": classify_vn_market_session(),
        "items": items,
    }
    with _MACRO_LOCK:
        _MACRO_CACHE = (time.monotonic(), payload)
    return payload


def fetch_market_and_stock_news(symbols: list[str], limit: int = 12) -> list[dict[str, Any]]:
    """Aggregate real-time Vietnamese stock & macro news from VNDirect News API + VnExpress RSS."""
    articles: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    def _add(title: str, source: str, date_str: str, url: str = "", sym: str = "") -> None:
        clean = re.sub(r"\s+", " ", str(title or "")).strip()
        if not clean or clean.lower() in seen_titles:
            return
        seen_titles.add(clean.lower())
        articles.append(
            {
                "title": clean,
                "source": source,
                "date": date_str[:16],
                "url": url,
                "symbol": sym.upper() if sym else "",
                "sentiment": _score_headline_sentiment(clean),
            }
        )

    # 1. VNDirect News API (corporate + macro)
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/news",
            params={"q": "locale:VN~newsType:stock_news,macro_news", "sort": "newsDate:desc", "size": 15},
            headers=HEADERS_JSON,
            timeout=6,
        )
        if resp.ok:
            for r in resp.json().get("data") or []:
                _add(
                    r.get("newsTitle") or r.get("title") or "",
                    str(r.get("newsSource") or "VNDirect"),
                    str(r.get("newsDate") or ""),
                    str(r.get("newsUrl") or ""),
                    str(r.get("tagCodes") or "").split(",")[0] if r.get("tagCodes") else "",
                )
    except Exception:
        pass

    # 2. VnExpress Business / Stock RSS
    for rss_url, src_name in [
        ("https://vnexpress.net/rss/kinh-doanh.rss", "VnExpress Kinh doanh"),
        ("https://cafef.vn/thi-truong-chung-khoan.rss", "CafeF Chứng khoán"),
    ]:
        if len(articles) >= limit:
            break
        try:
            r = requests.get(rss_url, headers=HEADERS_XML, timeout=5)
            if r.ok and r.content:
                root = ET.fromstring(r.content)
                for item in root.findall(".//item")[:8]:
                    t = item.findtext("title") or ""
                    link = item.findtext("link") or ""
                    pub = item.findtext("pubDate") or ""
                    matched_sym = next((s for s in symbols if re.search(rf"\b{re.escape(s)}\b", t.upper())), "")
                    _add(t, src_name, pub, link, matched_sym)
        except Exception:
            continue

    return articles[:limit]


def _synthesize_with_gemini_if_available(
    session_label: str,
    stance: str,
    macro_items: list[dict[str, Any]],
    news: list[dict[str, Any]],
    buys: list[dict[str, Any]],
    sells: list[dict[str, Any]],
) -> Optional[str]:
    """Optional Gemini synthesis using GEMINI_API_KEYS from .env; safely returns None if unavailable."""
    raw_keys = (os.getenv("GEMINI_API_KEYS") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not raw_keys:
        return None
    keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
    if not keys:
        return None
    model = (os.getenv("GEMINI_MODEL") or "gemini-2.0-flash").strip()
    macro_txt = ", ".join(f"{m['label']}: {m['price']} ({m['pctChange']:+.2f}%)" for m in macro_items[:8])
    news_txt = "; ".join(n["title"] for n in news[:6])
    buy_txt = ", ".join(f"{b['symbol']} (mua {b['entryHigh']:,.0f}, SL {b['stopLoss']:,.0f})" for b in buys[:4]) or "Chưa có mã mua mới"
    sell_txt = ", ".join(f"{s['symbol']} ({s['reason']})" for s in sells[:4]) or "Không có lệnh bán bắt buộc"

    prompt = (
        f"Bạn là Giám đốc chiến lược định lượng chứng khoán Việt Nam (HOSE). "
        f"Hãy viết 1 bản tóm tắt chiến lược ngắn gọn (tối đa 4 gạch đầu dòng tiếng Việt, súc tích, chuyên nghiệp) cho phiên giao dịch.\n"
        f"- Giai đoạn: {session_label} | Trạng thái thị trường: {stance}\n"
        f"- Vĩ mô & Chỉ số: {macro_txt}\n"
        f"- Tin tức nổi bật: {news_txt}\n"
        f"- Kế hoạch Mua: {buy_txt}\n"
        f"- Kế hoạch Bán/Bảo vệ: {sell_txt}\n"
        f"Nêu rõ rủi ro chính và kỷ luật hành động."
    )
    for key in keys[:2]:
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                params={"key": key},
                json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.3, "maxOutputTokens": 320}},
                timeout=8,
            )
            if resp.ok:
                cands = resp.json().get("candidates") or []
                parts = (((cands[0].get("content") or {}).get("parts")) or []) if cands else []
                txt = "".join(str(p.get("text") or "") for p in parts).strip()
                if txt:
                    return txt
        except Exception:
            continue
    return None


def build_offhours_research_and_plan(
    watchlist: list[str],
    positions: list[dict[str, Any]],
    account: dict[str, Any],
    auto_config: dict[str, Any],
    cache_dir: Path | str = BASE_DIR / "data_cache",
    *,
    session_override: Optional[dict[str, Any]] = None,
    ohlcv_loader_override: Optional[Any] = None,
    macro_override: Optional[dict[str, Any]] = None,
    news_override: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Synthesize off-hours news, global/VN macro, technicals & AI into an actionable trading strategy plan."""
    session = session_override or classify_vn_market_session(
        active_start_hour=int(auto_config.get("activeStartHour", 7)),
        active_end_hour=int(auto_config.get("activeEndHour", 19)),
    )
    syms = [s.strip().upper() for s in watchlist if s.strip()]
    held_map = {str(p["symbol"]).upper(): p for p in positions}

    def _load(sym: str) -> pd.DataFrame:
        if ohlcv_loader_override is not None:
            return ohlcv_loader_override(sym)
        return load_latest_ohlcv(sym, cache_dir=cache_dir, force_refresh=False)

    macro = macro_override if macro_override is not None else fetch_global_and_vn_macro_tape(force_refresh=False)
    news = news_override if news_override is not None else fetch_market_and_stock_news(syms, limit=10)

    try:
        vni_df = _load("VNINDEX")
        regime = evaluate_market_regime(vni_df)
        vni_rev = evaluate_reversal_convergence(vni_df, is_index=True)
    except Exception:
        vni_df = pd.DataFrame()
        regime = {"code": "sideways", "label": "Giằng co", "advice": "Giải ngân chọn lọc"}
        vni_rev = {"direction": "neutral", "bullCount": 0, "bearCount": 0, "verdict": "CHƯA HỘI TỤ ĐỦ"}

    pos_news = sum(1 for n in news if n.get("sentiment") == "positive")
    neg_news = sum(1 for n in news if n.get("sentiment") == "negative")

    if regime.get("code") == "downtrend" or int(vni_rev.get("bearCount", 0)) >= 5:
        market_stance = "PHÒNG THỦ (GIỮ TIỀN MẶT)"
    elif regime.get("code") == "uptrend" or int(vni_rev.get("bullCount", 0)) >= 5:
        market_stance = "TẤN CÔNG (GIẢI NGÂN MẠNH)"
    else:
        market_stance = "CHỌN LỌC (THẬN TRỌNG)"

    sl_pct = float(auto_config.get("stopLossPct", 7.0))
    tp_pct = float(auto_config.get("takeProfitPct", 15.0))
    max_pos_pct = float(auto_config.get("maxPosPct", 20.0))
    nav = float(account.get("nav", 500_000_000.0))

    planned_sells: list[dict[str, Any]] = []
    for sym, pos in held_map.items():
        try:
            df = _load(sym)
            last_c = float(df["close"].iloc[-1])
            avg_cost = float(pos.get("avgCost") or last_c)
            pnl_pct = ((last_c / avg_cost) - 1.0) * 100.0 if avg_cost > 0 else 0.0
            rev = evaluate_reversal_convergence(df, is_index=False)
            bi = optimize_best_indicator_for_stock(df, symbol=sym)
            best = (bi or {}).get("best") or {}

            reason = None
            trigger_px = round_hose_tick(last_c)
            if pnl_pct <= -sl_pct:
                reason = f"Kế hoạch Cắt lỗ đầu phiên ({pnl_pct:+.2f}% <= -{sl_pct:.1f}%)"
            elif pnl_pct >= tp_pct:
                reason = f"Kế hoạch Chốt lời chủ động ({pnl_pct:+.2f}% >= +{tp_pct:.1f}%)"
            elif best.get("currentSignal") == "BÁN / THOÁT":
                reason = f"Chỉ số tối ưu {best.get('name')} phát tín hiệu BÁN / THOÁT"
            elif int(rev.get("bearCount", 0)) >= 5:
                reason = f"Hội tụ {rev['bearCount']}/7 tín hiệu đảo chiều giảm (▼)"

            if reason:
                planned_sells.append(
                    {
                        "symbol": sym,
                        "side": "SELL",
                        "triggerPrice": trigger_px,
                        "qty": int(pos.get("sellableQty") or pos.get("totalQty") or 0),
                        "reason": reason,
                        "status": "PLANNED",
                    }
                )
        except Exception:
            continue

    planned_buys: list[dict[str, Any]] = []
    can_buy = not (bool(auto_config.get("marketGuard", True)) and regime.get("code") == "downtrend")
    if can_buy:
        scored: list[tuple[float, dict[str, Any]]] = []
        for sym in syms:
            if sym in held_map:
                continue
            try:
                df = _load(sym)
                if df is None or len(df) < 60:
                    continue
                st = analyze_stock_structure(sym, df, vnindex_df=vni_df if not vni_df.empty else None)
                bi = optimize_best_indicator_for_stock(df, symbol=sym)
                best = (bi or {}).get("best") or {}
                rev = evaluate_reversal_convergence(df, is_index=False)
                ad = forecast_adaptive_stock(df, vnindex_df=vni_df if not vni_df.empty else None, pred_len=15)
                ad_pct = float(ad.get("expectedPctFinal") or 0.0) if ad.get("available") else 0.0

                sym_news_pos = sum(1 for n in news if n.get("symbol") == sym and n.get("sentiment") == "positive")
                sig = best.get("currentSignal", "")
                score = (
                    float(st.get("techScore", 50.0)) * 0.45
                    + int(rev.get("bullCount", 0)) * 6.5
                    - int(rev.get("bearCount", 0)) * 5.0
                    + (12.0 if sig == "MUA MỚI" else (6.0 if sig == "ĐANG GIỮ" else -8.0))
                    + max(-8.0, min(12.0, ad_pct * 2.0))
                    + sym_news_pos * 4.0
                )

                if st.get("minerviniPassed", 0) >= 4 and int(rev.get("bearCount", 0)) < 5 and sig in {"MUA MỚI", "ĐANG GIỮ"}:
                    plan = st.get("plan") or {}
                    entry_high = round_hose_tick(float(plan.get("entryHigh") or st["lastClose"]))
                    entry_low = round_hose_tick(float(plan.get("entryLow") or entry_high * 0.985))
                    stop_loss = round_hose_tick(float(plan.get("stopLoss") or entry_high * (1.0 - sl_pct / 100.0)))
                    target1 = round_hose_tick(float(plan.get("target1") or entry_high * (1.0 + tp_pct / 100.0)))
                    alloc_vnd = nav * (max_pos_pct / 100.0)
                    qty = max(100, int(alloc_vnd // (100.0 * max(entry_high, 1000.0) * 1.0015)) * 100)
                    scored.append(
                        (
                            score,
                            {
                                "symbol": sym,
                                "side": "BUY",
                                "lastClose": round_hose_tick(float(st["lastClose"])),
                                "entryLow": entry_low,
                                "entryHigh": entry_high,
                                "stopLoss": stop_loss,
                                "target1": target1,
                                "qty": qty,
                                "allocPctNav": round(max_pos_pct, 1),
                                "confidence": round(max(45.0, min(95.0, score)), 1),
                                "revBull": int(rev.get("bullCount", 0)),
                                "revBear": int(rev.get("bearCount", 0)),
                                "reason": f"Minervini {st['minerviniPassed']}/8 • {best.get('name', 'PTKT')} ({sig}) • Đảo chiều ▲{rev['bullCount']}/7 • Adaptive AI {ad_pct:+.1f}%",
                                "status": "PLANNED",
                            },
                        )
                    )
            except Exception:
                continue

        scored.sort(key=lambda x: x[0], reverse=True)
        max_pos = int(auto_config.get("maxPositions", 5))
        slots = max(1, max_pos - len(held_map))
        planned_buys = [item for _, item in scored[: min(5, slots + 1)]]

    # Build concise strategy thesis (Gemini AI optional + deterministic fallback)
    ai_thesis = _synthesize_with_gemini_if_available(
        session["label"],
        market_stance,
        macro.get("items") or [],
        news,
        planned_buys,
        planned_sells,
    )
    if not ai_thesis:
        bullets = [
            f"• Xu hướng thị trường ({regime.get('label', 'Giằng co')}): Vị thế chiến lược đề xuất = {market_stance} (Đảo chiều VN-Index: ▲{vni_rev['bullCount']}/7 vs ▼{vni_rev['bearCount']}/7).",
            f"• Bức tranh Tin tức & Vĩ mô: Đã tổng hợp {len(news)} bản tin ({pos_news} tích cực, {neg_news} tiêu cực) cùng diễn biến S&P 500, Vàng, Dầu WTI và USD/VND.",
            f"• Kế hoạch hành động phiên tới: Chuẩn bị {len(planned_buys)} mã mua tiềm năng ({', '.join(b['symbol'] for b in planned_buys) or 'Ưu tiên giữ tiền mặt'}) và {len(planned_sells)} cảnh báo bán/bảo vệ vị thế.",
            f"• Kỷ luật giải ngân: Tự động khớp lệnh trong phiên HOSE (09:00–11:30 & 13:00–14:45), cắt lỗ cứng -{sl_pct:.1f}%, chốt lời +{tp_pct:.1f}%, tối đa {max_pos_pct:.0f}% NAV/mã.",
        ]
        ai_thesis = "\n".join(bullets)

    return {
        "generatedAt": _now_vn().strftime("%Y-%m-%d %H:%M:%S"),
        "sessionCode": session["code"],
        "sessionLabel": session["label"],
        "marketStance": market_stance,
        "marketRegime": regime,
        "vnindexReversal": vni_rev,
        "macroItems": macro.get("items") or [],
        "newsDigest": news[:8],
        "strategyThesis": ai_thesis,
        "plannedBuys": planned_buys,
        "plannedSells": planned_sells,
    }


def fetch_market_heatmap(*, force_refresh: bool = False) -> dict[str, Any]:
    """Build Finviz/FiinTrade-style interactive sector & stock heatmap for top VN stocks."""
    global _HEATMAP_CACHE
    now_m = time.monotonic()
    with _HEATMAP_LOCK:
        if not force_refresh and _HEATMAP_CACHE[1] and (now_m - _HEATMAP_CACHE[0]) < _HEATMAP_TTL:
            return _HEATMAP_CACHE[1]

    all_syms: list[str] = []
    sym_sector: dict[str, str] = {}
    for _, (sec_name, members) in SECTOR_PEER_GROUPS.items():
        for m in members[:7]:
            if m not in sym_sector:
                sym_sector[m] = sec_name
                all_syms.append(m)

    px_map: dict[str, dict[str, Any]] = {}
    for_map: dict[str, float] = {}

    def _get_px():
        try:
            r = requests.get(
                "https://api-finfo.vndirect.com.vn/v4/stock_prices",
                params={"q": "code:" + ",".join(all_syms), "sort": "date:desc", "size": len(all_syms) * 2},
                headers=HEADERS_JSON,
                timeout=8,
            )
            if r.ok:
                for row in r.json().get("data") or []:
                    c = str(row.get("code") or "").upper()
                    if c and c not in px_map:
                        px_map[c] = row
        except Exception:
            pass

    def _get_for():
        try:
            r = requests.get(
                "https://api-finfo.vndirect.com.vn/v4/foreigns",
                params={"q": "code:" + ",".join(all_syms), "sort": "tradingDate:desc", "size": len(all_syms) * 2},
                headers=HEADERS_JSON,
                timeout=8,
            )
            if r.ok:
                for row in r.json().get("data") or []:
                    c = str(row.get("code") or "").upper()
                    if c and c not in for_map:
                        for_map[c] = round(float(row.get("netVal") or 0.0) / 1e9, 2)
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_get_px)
        f2 = pool.submit(_get_for)
        f1.result()
        f2.result()

    # Fallback to dchart-api / cached OHLCV if api-finfo is unavailable from cloud IP (e.g. Render US)
    if not px_map:
        cache_dir = BASE_DIR / "data_cache"

        def _load_one(sym: str) -> tuple[str, Optional[dict[str, Any]]]:
            try:
                df = load_latest_ohlcv(sym, cache_dir=cache_dir, force_refresh=False)
                if df is None or len(df) < 2:
                    return sym, None
                c_now = float(df["close"].iloc[-1])
                c_prev = float(df["close"].iloc[-2])
                vol = float(df["volume"].iloc[-1])
                pct = ((c_now / c_prev) - 1.0) * 100.0 if c_prev > 0 else 0.0
                return sym, {
                    "close": c_now / 1000.0,
                    "basicPrice": c_prev / 1000.0,
                    "ceilingPrice": (c_prev * 1.07) / 1000.0,
                    "floorPrice": (c_prev * 0.93) / 1000.0,
                    "pctChange": pct,
                    "nmValue": c_now * vol,
                }
            except Exception:
                return sym, None

        with ThreadPoolExecutor(max_workers=8) as pool:
            for s, row in pool.map(_load_one, all_syms):
                if row:
                    px_map[s] = row

    sectors_out: list[dict[str, Any]] = []
    for _, (sec_name, members) in SECTOR_PEER_GROUPS.items():
        tiles: list[dict[str, Any]] = []
        for s in members[:7]:
            row = px_map.get(s)
            if not row:
                continue
            close_k = float(row.get("close") or 0.0)
            ref_k = float(row.get("basicPrice") or close_k)
            ceil_k = float(row.get("ceilingPrice") or ref_k * 1.07)
            floor_k = float(row.get("floorPrice") or ref_k * 0.93)
            pct = round(float(row.get("pctChange") or 0.0), 2)
            val_bn = round(float(row.get("nmValue") or 0.0) / 1e9, 1)
            fnet_bn = for_map.get(s, 0.0)
            status = "ceil" if (ceil_k > 0 and close_k >= ceil_k - 1e-4) else (
                "floor" if (floor_k > 0 and close_k <= floor_k + 1e-4) else (
                    "up" if pct > 0.01 else ("down" if pct < -0.01 else "ref")
                )
            )
            tiles.append(
                {
                    "symbol": s,
                    "priceVnd": round_hose_tick(close_k * 1000.0),
                    "pctChange": pct,
                    "valueBn": val_bn,
                    "foreignNetBn": fnet_bn,
                    "status": status,
                }
            )
        if tiles:
            avg_pct = round(sum(t["pctChange"] for t in tiles) / len(tiles), 2)
            tot_val = round(sum(t["valueBn"] for t in tiles), 1)
            sectors_out.append({"sector": sec_name, "avgPct": avg_pct, "totalValueBn": tot_val, "tiles": tiles})

    sectors_out.sort(key=lambda x: x["totalValueBn"], reverse=True)
    payload = {"updatedAt": _now_vn().strftime("%H:%M:%S • %d/%m/%Y"), "sectors": sectors_out}
    if sectors_out:
        with _HEATMAP_LOCK:
            _HEATMAP_CACHE = (time.monotonic(), payload)
    return payload
