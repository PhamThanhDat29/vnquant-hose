from __future__ import annotations

import datetime as dt
import re
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd
import requests

from src.data_loader import load_data

HEADERS_JSON = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}
HEADERS_XML = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/xml, text/xml, */*",
}

MACRO_CACHE_LOCK = threading.Lock()
MACRO_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
MACRO_TTL_SECONDS = 300.0

YAHOO_MACRO_SPECS: list[tuple[str, str, str, str]] = [
    ("DX-Y.NYB", "dxy", "Chỉ số USD (DXY)", "điểm"),
    ("^TNX", "us10y", "Lợi suất TP Mỹ 10Y", "%"),
    ("BZ=F", "brent", "Dầu Brent", "USD/thùng"),
    ("GC=F", "gold", "Vàng thế giới", "USD/oz"),
    ("^GSPC", "sp500", "S&P 500 (Mỹ)", "điểm"),
    ("VND=X", "usdvnd_fx", "USD/VND Quốc tế", "VNĐ"),
]

POSITIVE_NEWS_KEYWORDS = (
    "tang", "but pha", "khoi sac", "mua rong", "lap dinh", "tich cuc", "lac quan",
    "huong loi", "nang hang", "ha lai suat", "giam lai suat", "tang truong",
    "vuot ky vong", "dong tien", "giai ngan", "ky luc", "phuc hoi",
)
NEGATIVE_NEWS_KEYWORDS = (
    "giam sau", "ban rong", "ban thao", "ap luc", "rui ro", "lam phat", "cang thang",
    "suy giam", "thung day", "lo ngai", "ty gia tang", "siet", "thua lo", "lao doc",
    "chien tranh", "khung hoang", "than trong",
)

OIL_GAS_SYMBOLS = {"GAS", "PVD", "PVT", "PLX", "BSR", "OIL"}
EXPORTER_TECH_SYMBOLS = {"FPT", "VHC", "ANV", "PTB", "GMD", "SCS", "MSH", "TCM", "CMG", "CTR", "VTP"}
REAL_ESTATE_SYMBOLS = {"VHM", "DIG", "DXG", "DXS", "PDR", "KDH", "NLG", "HDC", "HDG", "CII", "BCM", "KBC", "NVL", "VPI", "SJS", "SZC"}
BANK_BROKER_SYMBOLS = {"VCB", "BID", "CTG", "TCB", "MBB", "ACB", "VPB", "STB", "HDB", "VIB", "TPB", "LPB", "MSB", "SHB", "OCB", "EIB", "SSB", "NAB", "SSI", "VND", "HCM", "VCI", "VIX", "FTS", "BSI", "CTS", "DSE"}
GOLD_RETAIL_SYMBOLS = {"PNJ", "MWG", "DGW", "FRT"}


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").replace("đ", "d").replace("Đ", "D")


def _parse_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    cleaned = str(val).replace(",", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return default


def parse_vcb_usd_xml(xml_text: str) -> Optional[dict[str, Any]]:
    """Parse official Vietcombank exchange rate XML and extract USD buy/transfer/sell."""
    if not xml_text or "<Exrate" not in xml_text:
        return None
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None

    updated = (root.findtext("DateTime") or "").strip()
    for node in root.findall(".//Exrate"):
        if str(node.attrib.get("CurrencyCode", "")).strip().upper() == "USD":
            buy = _parse_float(node.attrib.get("Buy"))
            transfer = _parse_float(node.attrib.get("Transfer"))
            sell = _parse_float(node.attrib.get("Sell"))
            if sell > 0:
                return {
                    "source": "Vietcombank",
                    "currency": "USD/VND",
                    "buy": round(buy, 2),
                    "transfer": round(transfer, 2),
                    "sell": round(sell, 2),
                    "updatedAt": updated,
                }
    return None


def fetch_vcb_usd_vnd(timeout: int = 8) -> Optional[dict[str, Any]]:
    """Fetch official USD/VND rate from Vietcombank XML feed."""
    try:
        resp = requests.get(
            "https://portal.vietcombank.com.vn/Usercontrols/TVPortal.TyGia/pXML.aspx",
            headers=HEADERS_XML,
            timeout=timeout,
        )
        if not resp.ok:
            return None
        return parse_vcb_usd_xml(resp.text)
    except Exception:
        return None


def parse_yahoo_chart_payload(
    payload: dict[str, Any], symbol: str, key: str, label: str, unit: str
) -> Optional[dict[str, Any]]:
    """Extract current price, 1-day % change, and ~1-month % change from Yahoo chart JSON."""
    results = (payload.get("chart") or {}).get("result") or []
    if not results:
        return None
    r0 = results[0] or {}
    meta = r0.get("meta") or {}
    quote_list = ((r0.get("indicators") or {}).get("quote") or [{}])
    raw_closes = (quote_list[0] or {}).get("close") or []
    closes = [float(c) for c in raw_closes if c is not None]

    price = _parse_float(meta.get("regularMarketPrice"))
    if price <= 0 and closes:
        price = closes[-1]
    if price <= 0:
        return None

    if len(closes) >= 2:
        prev_day = closes[-2]
    else:
        prev_day = _parse_float(meta.get("previousClose") or meta.get("chartPreviousClose"), price)
    day_chg_pct = ((price - prev_day) / prev_day) * 100.0 if prev_day > 0 else 0.0

    base_1m = _parse_float(meta.get("chartPreviousClose"))
    if base_1m <= 0 and closes:
        base_1m = closes[0]
    chg_20d_pct = ((price - base_1m) / base_1m) * 100.0 if base_1m > 0 else 0.0

    return {
        "symbol": symbol,
        "key": key,
        "label": label,
        "unit": unit,
        "price": round(price, 3 if unit == "%" else 2),
        "dayChgPct": round(day_chg_pct, 2),
        "chg20dPct": round(chg_20d_pct, 2),
    }


def fetch_yahoo_macro_symbol(
    symbol: str, key: str, label: str, unit: str, timeout: int = 8
) -> Optional[dict[str, Any]]:
    """Fetch 1-month daily series from Yahoo Finance v8 chart endpoint."""
    try:
        resp = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
            params={"range": "1mo", "interval": "1d"},
            headers=HEADERS_JSON,
            timeout=timeout,
        )
        if not resp.ok:
            return None
        return parse_yahoo_chart_payload(resp.json(), symbol, key, label, unit)
    except Exception:
        return None


def aggregate_ssi_vn100_payload(items: list[dict[str, Any]], source: str = "SSI iBoard") -> dict[str, Any]:
    """Aggregate real-time VN100 market breadth, liquidity, and foreign net buy/sell."""
    advancers = 0
    decliners = 0
    unchanged = 0
    ceiling_cnt = 0
    floor_cnt = 0
    total_val_vnd = 0.0
    foreign_buy_vnd = 0.0
    foreign_sell_vnd = 0.0
    per_symbol: dict[str, dict[str, Any]] = {}
    foreign_rows: list[dict[str, Any]] = []

    for row in items:
        sym = str(row.get("stockSymbol", "")).strip().upper()
        if not sym:
            continue
        prior = _parse_float(row.get("priorClosePrice") or row.get("refPrice"))
        matched = _parse_float(row.get("matchedPrice"))
        px = matched if matched > 0 else prior
        ceil_px = _parse_float(row.get("ceiling"))
        floor_px = _parse_float(row.get("floor"))

        if matched > 0 and prior > 0:
            chg_pct = ((matched - prior) / prior) * 100.0
        else:
            chg_pct = _parse_float(row.get("priceChangePercent"))

        if matched > 0 and prior > 0:
            if matched > prior + 1e-6:
                advancers += 1
            elif matched < prior - 1e-6:
                decliners += 1
            else:
                unchanged += 1
            if ceil_px > 0 and matched >= ceil_px - 1e-6:
                ceiling_cnt += 1
            if floor_px > 0 and matched <= floor_px + 1e-6:
                floor_cnt += 1
        elif chg_pct > 0.01:
            advancers += 1
        elif chg_pct < -0.01:
            decliners += 1
        else:
            unchanged += 1

        val_vnd = _parse_float(row.get("nmTotalTradedValue"))
        fb_vnd = _parse_float(row.get("buyForeignValue"))
        fs_vnd = _parse_float(row.get("sellForeignValue"))
        if fb_vnd <= 0 and px > 0:
            fb_vnd = _parse_float(row.get("buyForeignQtty")) * px
        if fs_vnd <= 0 and px > 0:
            fs_vnd = _parse_float(row.get("sellForeignQtty")) * px

        total_val_vnd += val_vnd
        foreign_buy_vnd += fb_vnd
        foreign_sell_vnd += fs_vnd
        net_bn = round((fb_vnd - fs_vnd) / 1e9, 2)

        per_symbol[sym] = {
            "matchedPrice": round(px, 2),
            "dayChgPct": round(chg_pct, 2),
            "matchedValueBn": round(val_vnd / 1e9, 2),
            "netForeignBn": net_bn,
        }
        foreign_rows.append({"symbol": sym, "netBn": net_bn, "dayChgPct": round(chg_pct, 2)})

    active = advancers + decliners
    breadth_pct = round((advancers / active) * 100.0, 1) if active > 0 else 50.0
    top_buy = sorted([r for r in foreign_rows if r["netBn"] > 0], key=lambda x: x["netBn"], reverse=True)[:5]
    top_sell = sorted([r for r in foreign_rows if r["netBn"] < 0], key=lambda x: x["netBn"])[:5]

    return {
        "source": source,
        "count": len(per_symbol),
        "advancers": advancers,
        "decliners": decliners,
        "unchanged": unchanged,
        "ceilingCount": ceiling_cnt,
        "floorCount": floor_cnt,
        "breadthPct": breadth_pct,
        "totalValueBn": round(total_val_vnd / 1e9, 1),
        "foreignBuyBn": round(foreign_buy_vnd / 1e9, 1),
        "foreignSellBn": round(foreign_sell_vnd / 1e9, 1),
        "foreignNetBn": round((foreign_buy_vnd - foreign_sell_vnd) / 1e9, 1),
        "topForeignBuy": top_buy,
        "topForeignSell": top_sell,
        "perSymbol": per_symbol,
    }


def aggregate_vps_vn100_payload(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert VPS getliststockdata rows into SSI schema and aggregate VN100 metrics."""
    normalized: list[dict[str, Any]] = []
    for row in items or []:
        sym = str(row.get("sym") or "").strip().upper()
        if not sym:
            continue
        prior = _parse_float(row.get("r")) * 1000.0
        matched = _parse_float(row.get("lastPrice")) * 1000.0
        ceil_px = _parse_float(row.get("c")) * 1000.0
        floor_px = _parse_float(row.get("f")) * 1000.0
        avg_px = _parse_float(row.get("avePrice")) * 1000.0
        if avg_px <= 0:
            avg_px = matched if matched > 0 else prior
        lot_shares = _parse_float(row.get("lot")) * 10.0

        normalized.append(
            {
                "stockSymbol": sym,
                "priorClosePrice": prior,
                "matchedPrice": matched,
                "ceiling": ceil_px,
                "floor": floor_px,
                "priceChangePercent": _parse_float(row.get("changePc")),
                "nmTotalTradedValue": lot_shares * avg_px,
                "buyForeignValue": _parse_float(row.get("fBValue")) * 1000.0,
                "sellForeignValue": _parse_float(row.get("fSValue")) * 1000.0,
                "buyForeignQtty": _parse_float(row.get("fBVol")) * 10.0,
                "sellForeignQtty": _parse_float(row.get("fSVolume")) * 10.0,
            }
        )
    return aggregate_ssi_vn100_payload(normalized, source="VPS Live")


def fetch_vps_vn100_realtime(timeout: int = 10) -> Optional[dict[str, Any]]:
    """Fallback real-time VN100 market breadth, liquidity, and foreign flow from VPS datafeed."""
    try:
        from src.recommender import DEFAULT_VN100_UNIVERSE

        url = "https://bgapidatafeed.vps.com.vn/getliststockdata/" + ",".join(DEFAULT_VN100_UNIVERSE)
        resp = requests.get(url, headers=HEADERS_JSON, timeout=timeout)
        if not resp.ok:
            return None
        items = resp.json() or []
        if not isinstance(items, list) or not items:
            return None
        return aggregate_vps_vn100_payload(items)
    except Exception:
        return None


def fetch_ssi_vn100_realtime(timeout: int = 10) -> Optional[dict[str, Any]]:
    """Fetch real-time market breadth, liquidity, and foreign flow across VN100 (SSI primary, VPS fallback)."""
    ssi_headers = {
        **HEADERS_JSON,
        "Origin": "https://iboard.ssi.com.vn",
        "Referer": "https://iboard.ssi.com.vn/",
    }
    try:
        resp = requests.get(
            "https://iboard-query.ssi.com.vn/stock/group/VN100",
            headers=ssi_headers,
            timeout=timeout,
        )
        if resp.ok:
            items = (resp.json() or {}).get("data") or []
            if items:
                return aggregate_ssi_vn100_payload(items, source="SSI iBoard")
    except Exception:
        pass
    return fetch_vps_vn100_realtime(timeout=timeout)


def classify_news_headline(title: str) -> tuple[str, int]:
    """Classify a Vietnamese financial news headline as Tích cực (+1), Thận trọng (-1), or Trung tính (0)."""
    norm = _strip_accents(title).lower()
    pos_hits = sum(1 for kw in POSITIVE_NEWS_KEYWORDS if kw in norm)
    neg_hits = sum(1 for kw in NEGATIVE_NEWS_KEYWORDS if kw in norm)
    if pos_hits > neg_hits:
        return "Tích cực", 1
    if neg_hits > pos_hits:
        return "Thận trọng", -1
    return "Trung tính", 0


def parse_rss_headlines(xml_text: str, source_name: str, limit: int = 5) -> list[dict[str, Any]]:
    """Parse an RSS XML feed into normalized headline dicts with sentiment classification."""
    if not xml_text:
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    items: list[dict[str, Any]] = []
    for node in root.findall(".//item")[: limit * 2]:
        title = re.sub(r"\s+", " ", (node.findtext("title") or "")).strip()
        link = (node.findtext("link") or "").strip()
        pub_date = (node.findtext("pubDate") or "").strip()
        if not title:
            continue
        sentiment, score = classify_news_headline(title)
        items.append(
            {
                "source": source_name,
                "title": title,
                "link": link,
                "pubDate": pub_date,
                "sentiment": sentiment,
                "sentimentVal": score,
            }
        )
        if len(items) >= limit:
            break
    return items


def fetch_vn_market_news(limit: int = 8, timeout: int = 8) -> dict[str, Any]:
    """Fetch live Vietnam stock & economy news headlines from CafeF and VnExpress RSS."""
    feeds = (
        ("CafeF", "https://cafef.vn/thi-truong-chung-khoan.rss"),
        ("VnExpress", "https://vnexpress.net/rss/kinh-doanh.rss"),
    )
    all_items: list[dict[str, Any]] = []
    for src_name, url in feeds:
        try:
            resp = requests.get(url, headers=HEADERS_XML, timeout=timeout)
            if resp.ok:
                all_items.extend(parse_rss_headlines(resp.text, src_name, limit=max(3, limit // 2 + 1)))
        except Exception:
            continue

    deduped: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for it in all_items:
        key = _strip_accents(it["title"]).lower()[:60]
        if key not in seen_titles:
            seen_titles.add(key)
            deduped.append(it)
    deduped = deduped[:limit]

    if not deduped:
        return {"items": [], "sentimentScore": 0.0, "sentimentLabel": "Trung tính"}

    avg_sent = sum(it["sentimentVal"] for it in deduped) / len(deduped)
    score = round(avg_sent * 100.0, 1)
    label = "Tích cực" if score >= 15 else ("Thận trọng" if score <= -15 else "Trung tính")
    return {"items": deduped, "sentimentScore": score, "sentimentLabel": label}


def _fetch_vnindex_trend(cache_dir: Union[str, Path] = "data_cache") -> Optional[dict[str, Any]]:
    try:
        df = load_data("VNINDEX", resolution="D", cache_dir=cache_dir)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    ordered = df.sort_values("date").reset_index(drop=True)
    closes = ordered["close"].astype(float)
    n = len(ordered)
    latest_close = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2]) if n >= 2 else latest_close
    day_chg = ((latest_close - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
    sma20 = float(closes.rolling(20, min_periods=20).mean().iloc[-1]) if n >= 20 else latest_close
    sma50 = float(closes.rolling(50, min_periods=50).mean().iloc[-1]) if n >= 50 else latest_close
    above_20 = latest_close >= sma20
    above_50 = latest_close >= sma50
    trend_label = (
        "Uptrend (Trên SMA20 & SMA50)"
        if (above_20 and above_50)
        else (
            "Hồi phục / Tích lũy"
            if (above_20 or above_50)
            else "Điều chỉnh (Dưới SMA20 & SMA50)"
        )
    )
    return {
        "date": pd.Timestamp(ordered["date"].iloc[-1]).strftime("%Y-%m-%d"),
        "close": round(latest_close, 2),
        "dayChgPct": round(day_chg, 2),
        "sma20": round(sma20, 2),
        "sma50": round(sma50, 2),
        "aboveSma20": above_20,
        "aboveSma50": above_50,
        "trendLabel": trend_label,
    }


def compute_macro_regime(
    vnindex_info: Optional[dict[str, Any]],
    ssi_pulse: Optional[dict[str, Any]],
    macro_items: dict[str, dict[str, Any]],
    news_info: dict[str, Any],
    vcb_fx: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compute transparent 0-100 Market & Macro Regime Score and dynamic Max NAV % cap."""
    highlights: list[str] = []

    # 1. VN-Index Trend (30%) -> [0, 100]
    if vnindex_info:
        if vnindex_info["aboveSma20"] and vnindex_info["aboveSma50"]:
            idx_score = 82.0
            highlights.append(f"VN-Index ({vnindex_info['close']:,.2f}) giữ xu hướng tăng trên cả SMA20 & SMA50.")
        elif vnindex_info["aboveSma20"] or vnindex_info["aboveSma50"]:
            idx_score = 55.0
            highlights.append(f"VN-Index ({vnindex_info['close']:,.2f}) đang phân hóa quanh SMA20/SMA50.")
        else:
            idx_score = 25.0
            highlights.append(f"VN-Index ({vnindex_info['close']:,.2f}) đang dưới SMA20 & SMA50 — cần kỷ luật cắt lỗ.")
        if vnindex_info["dayChgPct"] >= 0.8:
            idx_score = min(100.0, idx_score + 10.0)
        elif vnindex_info["dayChgPct"] <= -1.0:
            idx_score = max(0.0, idx_score - 12.0)
    else:
        idx_score = 50.0

    # 2. VN100 Market Breadth & Foreign Flow (30%) -> [0, 100]
    if ssi_pulse:
        breadth = float(ssi_pulse.get("breadthPct", 50.0))
        f_net = float(ssi_pulse.get("foreignNetBn", 0.0))
        f_adj = max(-18.0, min(18.0, f_net / 15.0))
        mkt_score = max(0.0, min(100.0, breadth + f_adj))
        if f_net >= 100.0:
            highlights.append(f"Khối ngoại VN100 mua ròng mạnh {f_net:+.1f} tỷ đồng.")
        elif f_net <= -200.0:
            highlights.append(f"Áp lực khối ngoại VN100 bán ròng {f_net:+.1f} tỷ đồng.")
        else:
            highlights.append(
                f"Độ rộng VN100: {ssi_pulse['advancers']} tăng / {ssi_pulse['decliners']} giảm (NN {f_net:+.1f} tỷ)."
            )
    else:
        mkt_score = 50.0

    # 3. Global Macro & FX Pressure (25%) -> starts at 55, adjusted by DXY, US10Y, S&P500, USD/VND
    macro_score = 55.0
    dxy = macro_items.get("dxy")
    us10y = macro_items.get("us10y")
    sp500 = macro_items.get("sp500")
    fx = macro_items.get("usdvnd_fx")

    if dxy:
        if dxy["chg20dPct"] >= 2.0 or dxy["price"] >= 106.0:
            macro_score -= 14.0
            highlights.append(f"DXY tăng lên {dxy['price']:.2f} ({dxy['chg20dPct']:+.1f}%/1T) gây áp lực tỷ giá.")
        elif dxy["chg20dPct"] <= -1.5:
            macro_score += 12.0
            highlights.append(f"DXY hạ nhiệt ({dxy['price']:.2f}, {dxy['chg20dPct']:+.1f}%/1T) hỗ trợ dòng vốn ngoại.")
    if us10y:
        if us10y["price"] >= 4.75 or us10y["chg20dPct"] >= 5.0:
            macro_score -= 10.0
        elif us10y["price"] <= 4.10:
            macro_score += 10.0
    if sp500:
        if sp500["chg20dPct"] >= 2.0:
            macro_score += 10.0
        elif sp500["chg20dPct"] <= -3.0:
            macro_score -= 12.0
    if fx and fx["chg20dPct"] >= 1.2:
        macro_score -= 8.0
    if vcb_fx:
        highlights.append(f"Tỷ giá USD/VND Vietcombank bán ra {vcb_fx['sell']:,.0f}đ.")
    macro_score = max(0.0, min(100.0, macro_score))

    # 4. Live News Sentiment (15%) -> [-100, +100] mapped to [15, 85]
    sent_raw = float((news_info or {}).get("sentimentScore", 0.0))
    news_score = max(0.0, min(100.0, 50.0 + sent_raw * 0.35))

    total_score = round(0.30 * idx_score + 0.30 * mkt_score + 0.25 * macro_score + 0.15 * news_score, 1)
    if total_score >= 65.0:
        code = "bullish"
        label = "THUẬN LỢI (Risk-On)"
        max_nav = 90
    elif total_score >= 45.0:
        code = "neutral"
        label = "TRUNG TÍNH (Chọn lọc)"
        max_nav = 70
    else:
        code = "defensive"
        label = "THẬN TRỌNG (Phòng thủ)"
        max_nav = 50

    summary_text = (
        f"Điểm vĩ mô & thị trường đạt {total_score:.0f}/100 ({label}) — "
        f"khuyến nghị tổng tỷ trọng giải ngân tối đa {max_nav}% NAV (giữ tối thiểu {100 - max_nav}% tiền mặt)."
    )
    return {
        "score": total_score,
        "code": code,
        "label": label,
        "recommendedMaxNavPct": max_nav,
        "summaryText": summary_text,
        "highlights": highlights[:5],
        "pillars": {
            "vnindex": round(idx_score, 1),
            "marketBreadth": round(mkt_score, 1),
            "globalMacro": round(macro_score, 1),
            "newsSentiment": round(news_score, 1),
        },
    }


def compute_symbol_macro_adjustment(
    symbol: str, macro_snapshot: Optional[dict[str, Any]]
) -> tuple[float, str, float]:
    """Compute bounded [-6, +6] score adjustment from live foreign flow and sector macro tailwinds."""
    if not macro_snapshot:
        return 0.0, "", 0.0

    sym = symbol.strip().upper()
    adj = 0.0
    notes: list[str] = []
    foreign_net_bn = 0.0

    ssi_pulse = macro_snapshot.get("market") or {}
    sym_rt = (ssi_pulse.get("perSymbol") or {}).get(sym)
    if sym_rt:
        foreign_net_bn = float(sym_rt.get("netForeignBn", 0.0))
        if foreign_net_bn >= 10.0:
            adj += 3.0
            notes.append(f"Khối ngoại mua ròng +{foreign_net_bn:.1f} tỷ")
        elif foreign_net_bn >= 3.0:
            adj += 1.5
            notes.append(f"NN mua ròng +{foreign_net_bn:.1f} tỷ")
        elif foreign_net_bn <= -20.0:
            adj -= 3.0
            notes.append(f"NN bán ròng {foreign_net_bn:.1f} tỷ")
        elif foreign_net_bn <= -5.0:
            adj -= 1.5
            notes.append(f"NN bán ròng {foreign_net_bn:.1f} tỷ")

    macro_items = macro_snapshot.get("macro") or {}
    brent = macro_items.get("brent")
    gold = macro_items.get("gold")
    dxy = macro_items.get("dxy")
    us10y = macro_items.get("us10y")

    if sym in OIL_GAS_SYMBOLS and brent:
        if brent["chg20dPct"] >= 3.0:
            adj += 2.0
            notes.append(f"Dầu Brent +{brent['chg20dPct']:.1f}% hỗ trợ ngành")
        elif brent["chg20dPct"] <= -5.0:
            adj -= 1.5

    if sym in GOLD_RETAIL_SYMBOLS and gold:
        if sym == "PNJ" and gold["chg20dPct"] >= 2.0:
            adj += 2.0
            notes.append(f"Giá vàng +{gold['chg20dPct']:.1f}% hỗ trợ PNJ")

    if dxy and (dxy["chg20dPct"] >= 2.0 or dxy["price"] >= 106.0):
        if sym in EXPORTER_TECH_SYMBOLS:
            adj += 1.5
            notes.append("Hưởng lợi USD mạnh")
        elif sym in REAL_ESTATE_SYMBOLS:
            adj -= 2.0
            notes.append("BĐS chịu áp lực tỷ giá/lãi suất")

    if us10y and us10y["price"] >= 4.8 and sym in REAL_ESTATE_SYMBOLS:
        adj -= 1.0

    bounded = round(max(-6.0, min(6.0, adj)), 2)
    return bounded, ", ".join(notes), round(foreign_net_bn, 2)


def get_macro_market_snapshot(
    cache_dir: Union[str, Path] = "data_cache", force_refresh: bool = False
) -> dict[str, Any]:
    """Fetch and cache (5 min) real-time Vietnam/Global macro, VN100 breadth/foreign flow & news."""
    cache_key = str(Path(cache_dir).resolve())
    now = time.monotonic()
    with MACRO_CACHE_LOCK:
        if not force_refresh and cache_key in MACRO_CACHE:
            ts, payload = MACRO_CACHE[cache_key]
            if now - ts < MACRO_TTL_SECONDS:
                return payload

    t0 = time.perf_counter()
    vcb_fx: Optional[dict[str, Any]] = None
    ssi_pulse: Optional[dict[str, Any]] = None
    vnindex_info: Optional[dict[str, Any]] = None
    news_info: dict[str, Any] = {"items": [], "sentimentScore": 0.0, "sentimentLabel": "Trung tính"}
    macro_items: dict[str, dict[str, Any]] = {}

    with ThreadPoolExecutor(max_workers=8) as pool:
        fut_vcb = pool.submit(fetch_vcb_usd_vnd)
        fut_ssi = pool.submit(fetch_ssi_vn100_realtime)
        fut_news = pool.submit(fetch_vn_market_news, 8)
        fut_idx = pool.submit(_fetch_vnindex_trend, cache_dir)
        yahoo_futs = {
            pool.submit(fetch_yahoo_macro_symbol, sym, key, lbl, unit): key
            for sym, key, lbl, unit in YAHOO_MACRO_SPECS
        }

        try:
            vcb_fx = fut_vcb.result()
        except Exception:
            vcb_fx = None
        try:
            ssi_pulse = fut_ssi.result()
        except Exception:
            ssi_pulse = None
        try:
            news_info = fut_news.result()
        except Exception:
            pass
        try:
            vnindex_info = fut_idx.result()
        except Exception:
            vnindex_info = None

        for yf_fut in as_completed(yahoo_futs):
            k = yahoo_futs[yf_fut]
            try:
                item = yf_fut.result()
                if item:
                    macro_items[k] = item
            except Exception:
                pass

    regime = compute_macro_regime(vnindex_info, ssi_pulse, macro_items, news_info, vcb_fx=vcb_fx)
    updated_at = dt.datetime.now(dt.timezone(dt.timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S")
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))

    # Strip perSymbol out if returning lightweight? Wait: recommender needs perSymbol, UI ignores it cleanly
    payload = {
        "updatedAt": updated_at,
        "elapsedMs": elapsed_ms,
        "vnindex": vnindex_info,
        "market": ssi_pulse,
        "vcbFx": vcb_fx,
        "macro": macro_items,
        "news": news_info,
        "regime": regime,
    }
    with MACRO_CACHE_LOCK:
        MACRO_CACHE[cache_key] = (time.monotonic(), payload)
    return payload
