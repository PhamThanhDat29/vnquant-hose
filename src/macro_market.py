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
SYMBOL_NEWS_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
SYMBOL_NEWS_TTL_SECONDS = 600.0

YAHOO_MACRO_SPECS: list[tuple[str, str, str, str]] = [
    ("DX-Y.NYB", "dxy", "Chỉ số USD (DXY)", "điểm"),
    ("^TNX", "us10y", "Lợi suất TP Mỹ 10Y", "%"),
    ("BZ=F", "brent", "Dầu Brent", "USD/thùng"),
    ("GC=F", "gold", "Vàng thế giới", "USD/oz"),
    ("^GSPC", "sp500", "S&P 500 (Mỹ)", "điểm"),
    ("VND=X", "usdvnd_fx", "USD/VND Quốc tế", "VNĐ"),
    ("^IXIC", "nasdaq", "Nasdaq Composite", "điểm"),
    ("^VIX", "vix", "Chỉ số sợ hãi VIX", "điểm"),
    ("VNM", "vnm_etf", "VanEck Vietnam ETF (VNM)", "USD"),
    ("EEM", "eem", "MSCI Emerging Markets (EEM)", "USD"),
]

YAHOO_COMMODITY_SPECS: list[tuple[str, str, str, str]] = [
    ("BZ=F", "brent", "Dầu Brent", "USD/thùng"),
    ("CL=F", "wti", "Dầu WTI", "USD/thùng"),
    ("GC=F", "gold", "Vàng (Gold)", "USD/oz"),
    ("SI=F", "silver", "Bạc (Silver)", "USD/oz"),
    ("HG=F", "copper", "Đồng (Copper)", "USD/lb"),
]

YAHOO_CRYPTO_SPECS: list[tuple[str, str, str, str]] = [
    ("BTC-USD", "btc", "Bitcoin (BTC)", "USD"),
    ("ETH-USD", "eth", "Ethereum (ETH)", "USD"),
    ("SOL-USD", "sol", "Solana (SOL)", "USD"),
]

YAHOO_SECTOR_SPECS: list[tuple[str, str, str, str]] = [
    ("XLF", "xlf", "Tài chính / Ngân hàng Mỹ (XLF)", "USD"),
    ("XLK", "xlk", "Công nghệ Mỹ (XLK)", "USD"),
    ("XLE", "xle", "Năng lượng / Dầu khí Mỹ (XLE)", "USD"),
    ("XLRE", "xlre", "Bất động sản Mỹ (XLRE)", "USD"),
    ("SLX", "slx", "Thép & Kim loại Toàn cầu (SLX)", "USD"),
    ("XLY", "xly", "Bán lẻ & Tiêu dùng Mỹ (XLY)", "USD"),
]

POSITIVE_NEWS_KEYWORDS = (
    "tang", "but pha", "khoi sac", "mua rong", "lap dinh", "tich cuc", "lac quan",
    "huong loi", "nang hang", "ha lai suat", "giam lai suat", "tang truong",
    "vuot ky vong", "dong tien", "giai ngan", "ky luc", "phuc hoi", "noi long",
    "ho tro", "cat giam lai suat", "rate cut", "cool", "growth", "easing", "support",
)
NEGATIVE_NEWS_KEYWORDS = (
    "giam sau", "ban rong", "ban thao", "ap luc", "rui ro", "lam phat", "cang thang",
    "suy giam", "thung day", "lo ngai", "ty gia tang", "siet", "thua lo", "lao doc",
    "chien tranh", "khung hoang", "than trong", "that chat", "thue quan", "tariff",
    "hawkish", "tightening", "recession", "hike", "selloff",
)

OIL_GAS_SYMBOLS = {"GAS", "PVD", "PVT", "PLX", "BSR", "OIL"}
EXPORTER_TECH_SYMBOLS = {"FPT", "VHC", "ANV", "PTB", "GMD", "SCS", "MSH", "TCM", "CMG", "CTR", "VTP"}
REAL_ESTATE_SYMBOLS = {"VHM", "DIG", "DXG", "DXS", "PDR", "KDH", "NLG", "HDC", "HDG", "CII", "BCM", "KBC", "NVL", "VPI", "SJS", "SZC"}
BANK_BROKER_SYMBOLS = {"VCB", "BID", "CTG", "TCB", "MBB", "ACB", "VPB", "STB", "HDB", "VIB", "TPB", "LPB", "MSB", "SHB", "OCB", "EIB", "SSB", "NAB", "SSI", "VND", "HCM", "VCI", "VIX", "FTS", "BSI", "CTS", "DSE"}
GOLD_RETAIL_SYMBOLS = {"PNJ", "MWG", "DGW", "FRT"}
STEEL_MATERIALS_SYMBOLS = {"HPG", "HSG", "NKG", "DGC", "DPM", "DCM", "HT1", "BMP", "VGC", "GVR", "PHR"}
INDUSTRIAL_LOGISTICS_SYMBOLS = {"GMD", "VSC", "SCS", "VJC", "VTP", "CII", "HHV", "CTD", "PC1", "REE", "POW", "NT2", "PPC", "BWE", "GEX", "GEE", "VCG", "SIP", "SZC", "KBC", "BCM"}
CONSUMER_FOOD_SYMBOLS = {"VNM", "MSN", "SAB", "KDC", "PAN", "DBC", "SBT", "HAG", "VHC", "ANV"}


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
    """Parse an RSS 2.0 (<item>) or Atom (<entry>) XML feed with BOM handling."""
    cleaned = (xml_text or "").lstrip("\ufeff \t\r\n")
    if not cleaned:
        return []
    try:
        root = ET.fromstring(cleaned)
    except ET.ParseError:
        return []

    atom_ns = "{http://www.w3.org/2005/Atom}"
    nodes = root.findall(".//item")
    is_atom = False
    if not nodes:
        nodes = root.findall(f".//{atom_ns}entry") or root.findall(".//entry")
        is_atom = bool(nodes)

    items: list[dict[str, Any]] = []
    for node in nodes[: limit * 2]:
        if is_atom:
            t_el = node.find(f"{atom_ns}title")
            if t_el is None:
                t_el = node.find("title")
            l_el = node.find(f"{atom_ns}link")
            if l_el is None:
                l_el = node.find("link")
            d_el = node.find(f"{atom_ns}updated") or node.find(f"{atom_ns}published")
            if d_el is None:
                d_el = node.find("updated") or node.find("published")
            title = re.sub(r"\s+", " ", (t_el.text if t_el is not None and t_el.text else "")).strip()
            link = (l_el.attrib.get("href", "") if l_el is not None else "").strip() or (
                (l_el.text or "").strip() if l_el is not None else ""
            )
            pub_date = (d_el.text if d_el is not None and d_el.text else "").strip()
        else:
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


def parse_fred_csv(csv_text: str) -> list[tuple[str, float]]:
    """Parse FRED CSV (observation_date,VALUE), ignoring '.' or invalid rows."""
    rows: list[tuple[str, float]] = []
    if not csv_text:
        return rows
    for raw_line in csv_text.strip().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("observation_date") or "," not in line:
            continue
        d_str, v_str = line.split(",", 1)
        v_clean = v_str.strip()
        if not v_clean or v_clean == ".":
            continue
        try:
            rows.append((d_str.strip(), float(v_clean)))
        except ValueError:
            continue
    return rows


def fetch_fred_us_policy(timeout: int = 8) -> dict[str, Any]:
    """Fetch official Federal Reserve / US Treasury / BLS series via FRED."""
    series_ids = ("FEDFUNDS", "T10Y2Y", "CPIAUCSL")
    raw_series: dict[str, list[tuple[str, float]]] = {}

    def _get(sid: str) -> tuple[str, list[tuple[str, float]]]:
        try:
            resp = requests.get(
                f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2024-01-01",
                headers=HEADERS_JSON,
                timeout=timeout,
            )
            if resp.ok:
                return sid, parse_fred_csv(resp.text)
        except Exception:
            pass
        return sid, []

    with ThreadPoolExecutor(max_workers=3) as pool:
        for sid, parsed in pool.map(_get, series_ids):
            raw_series[sid] = parsed

    out: dict[str, Any] = {}
    ff = raw_series.get("FEDFUNDS") or []
    if ff:
        d_cur, v_cur = ff[-1]
        v_prev = ff[-2][1] if len(ff) >= 2 else v_cur
        out["fedFunds"] = {
            "label": "Lãi suất Fed (FEDFUNDS)",
            "value": round(v_cur, 2),
            "prev": round(v_prev, 2),
            "delta": round(v_cur - v_prev, 2),
            "date": d_cur,
        }

    yc = raw_series.get("T10Y2Y") or []
    if yc:
        d_cur, v_cur = yc[-1]
        v_prev = yc[-2][1] if len(yc) >= 2 else v_cur
        out["yieldCurve10y2y"] = {
            "label": "Chênh lệch LS 10Y-2Y Mỹ",
            "value": round(v_cur, 2),
            "prev": round(v_prev, 2),
            "inverted": v_cur < 0.0,
            "date": d_cur,
        }

    cpi = raw_series.get("CPIAUCSL") or []
    if len(cpi) >= 13:
        d_cur, v_cur = cpi[-1]
        v_12m = cpi[-13][1]
        yoy = ((v_cur / v_12m) - 1.0) * 100.0 if v_12m > 0 else 0.0
        prev_yoy = yoy
        if len(cpi) >= 14 and cpi[-14][1] > 0:
            prev_yoy = ((cpi[-2][1] / cpi[-14][1]) - 1.0) * 100.0
        out["usCpiYoY"] = {
            "label": "Lạm phát Mỹ (CPI YoY)",
            "value": round(yoy, 2),
            "prev": round(prev_yoy, 2),
            "date": d_cur,
        }
    return out


def fetch_gov_policy_feeds(timeout: int = 8) -> dict[str, Any]:
    """Fetch official US (Fed, BLS, Treasury) and VN (NHNN, Bộ Tài chính, Chính phủ, GSO) policy news + FRED."""
    rss_specs = [
        ("us", "Fed Monetary", "https://www.federalreserve.gov/feeds/press_monetary.xml", 3),
        ("us", "BLS CPI", "https://www.bls.gov/feed/cpi.rss", 2),
        (
            "us",
            "US Treasury/Fed",
            "https://news.google.com/rss/search?q=(site:federalreserve.gov+OR+site:treasury.gov)+monetary+policy+OR+interest+rate+OR+tariff&hl=en-US&gl=US&ceid=US:en",
            3,
        ),
        (
            "vn",
            "Chính phủ / NHNN / BTC",
            "https://news.google.com/rss/search?q=(site:sbv.gov.vn+OR+site:mof.gov.vn+OR+site:baochinhphu.vn+OR+site:chinhphu.vn+OR+site:gso.gov.vn)+chinh+sach+tien+te+OR+tai+khoa+OR+lai+suat+OR+dau+tu+cong+OR+ty+gia+OR+GDP+OR+CPI&hl=vi&gl=VN&ceid=VN:vi",
            6,
        ),
    ]

    def _fetch_one(spec: tuple[str, str, str, int]) -> tuple[str, list[dict[str, Any]]]:
        region, src_name, url, lim = spec
        try:
            resp = requests.get(url, headers=HEADERS_XML, timeout=timeout)
            if resp.ok:
                return region, parse_rss_headlines(resp.text, src_name, limit=lim)
        except Exception:
            pass
        return region, []

    us_items: list[dict[str, Any]] = []
    vn_items: list[dict[str, Any]] = []
    us_indicators: dict[str, Any] = {}

    with ThreadPoolExecutor(max_workers=5) as pool:
        fut_fred = pool.submit(fetch_fred_us_policy, timeout)
        rss_futs = [pool.submit(_fetch_one, sp) for sp in rss_specs]
        try:
            us_indicators = fut_fred.result()
        except Exception:
            us_indicators = {}
        for f in rss_futs:
            try:
                reg, items = f.result()
                if reg == "us":
                    us_items.extend(items)
                else:
                    vn_items.extend(items)
            except Exception:
                pass

    def _dedup(items: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for it in items:
            k = _strip_accents(it["title"]).lower()[:60]
            if k not in seen:
                seen.add(k)
                out.append(it)
        return out[:cap]

    return {
        "usIndicators": us_indicators,
        "usHeadlines": _dedup(us_items, 5),
        "vnHeadlines": _dedup(vn_items, 6),
    }


def fetch_vn_market_news(limit: int = 10, timeout: int = 8) -> dict[str, Any]:
    """Fetch live Vietnam stock & economy news headlines from CafeF, VnExpress, VnEconomy & Vietstock RSS."""
    feeds = (
        ("CafeF", "https://cafef.vn/thi-truong-chung-khoan.rss"),
        ("VnExpress", "https://vnexpress.net/rss/kinh-doanh.rss"),
        ("VnEconomy", "https://vneconomy.vn/tai-chinh.rss"),
        ("Vietstock", "https://vietstock.vn/830/chung-khoan/co-phieu.rss"),
    )

    def _fetch_feed(spec: tuple[str, str]) -> list[dict[str, Any]]:
        src_name, url = spec
        try:
            resp = requests.get(url, headers=HEADERS_XML, timeout=timeout)
            if resp.ok:
                return parse_rss_headlines(resp.text, src_name, limit=4)
        except Exception:
            pass
        return []

    all_items: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(_fetch_feed, feeds):
            all_items.extend(res)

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


def get_symbol_sector_info(symbol: str) -> dict[str, Any]:
    """Map a VN100 ticker to its sector, global peer ETF, key commodities & policy sensitivities."""
    sym = (symbol or "").strip().upper()
    if sym in BANK_BROKER_SYMBOLS:
        is_broker = sym in {"SSI", "VND", "HCM", "VCI", "VIX", "FTS", "BSI", "CTS", "DSE"}
        return {
            "sectorCode": "bank_broker",
            "sectorName": "Chứng khoán" if is_broker else "Ngân hàng",
            "globalPeerKey": "xlf",
            "globalPeerLabel": "Tài chính / Ngân hàng Mỹ (XLF)",
            "commodityKeys": ["gold"],
            "policyDrivers": "Lãi suất điều hành NHNN, tăng trưởng tín dụng, thanh khoản & nâng hạng thị trường, lãi suất Fed.",
        }
    if sym in OIL_GAS_SYMBOLS:
        return {
            "sectorCode": "oil_gas",
            "sectorName": "Dầu khí & Năng lượng",
            "globalPeerKey": "xle",
            "globalPeerLabel": "Năng lượng / Dầu khí Mỹ (XLE)",
            "commodityKeys": ["brent", "wti"],
            "policyDrivers": "Giá dầu Brent/WTI thế giới, tiến độ Lô B Ô Môn & điều hành giá xăng dầu/chính sách năng lượng.",
        }
    if sym in STEEL_MATERIALS_SYMBOLS:
        return {
            "sectorCode": "steel_materials",
            "sectorName": "Thép & Vật liệu / Hóa chất",
            "globalPeerKey": "slx",
            "globalPeerLabel": "Thép & Kim loại Toàn cầu (SLX)",
            "commodityKeys": ["copper", "brent"],
            "policyDrivers": "Giải ngân đầu tư công Chính phủ, thuế chống bán phá giá thép, giá nguyên liệu & phục hồi BĐS.",
        }
    if sym in REAL_ESTATE_SYMBOLS:
        return {
            "sectorCode": "real_estate",
            "sectorName": "Bất động sản & KCN",
            "globalPeerKey": "xlre",
            "globalPeerLabel": "Bất động sản Mỹ (XLRE)",
            "commodityKeys": ["copper"],
            "policyDrivers": "Lãi suất cho vay, dòng vốn FDI KCN, tháo gỡ pháp lý & trái phiếu doanh nghiệp.",
        }
    if sym in EXPORTER_TECH_SYMBOLS:
        is_tech = sym in {"FPT", "CMG", "CTR", "VTP"}
        return {
            "sectorCode": "tech_exporter",
            "sectorName": "Công nghệ & Viễn thông" if is_tech else "Xuất khẩu & Cảng biển",
            "globalPeerKey": "xlk" if is_tech else "xly",
            "globalPeerLabel": "Công nghệ Mỹ (XLK)" if is_tech else "Bán lẻ & Tiêu dùng Mỹ (XLY)",
            "commodityKeys": ["brent"],
            "policyDrivers": "Sức cầu AI/CNTT & tiêu dùng Mỹ-EU (Nasdaq/S&P500), biến động tỷ giá USD/VND & chính sách thuế quan Mỹ.",
        }
    if sym in GOLD_RETAIL_SYMBOLS:
        return {
            "sectorCode": "retail_gold",
            "sectorName": "Bán lẻ & Trang sức",
            "globalPeerKey": "xly",
            "globalPeerLabel": "Bán lẻ & Tiêu dùng Mỹ (XLY)",
            "commodityKeys": ["gold", "silver"] if sym == "PNJ" else [],
            "policyDrivers": "Sức mua nội địa, giảm thuế VAT & chính sách quản lý thị trường vàng (với PNJ).",
        }
    if sym in CONSUMER_FOOD_SYMBOLS:
        return {
            "sectorCode": "consumer",
            "sectorName": "Tiêu dùng & Thực phẩm",
            "globalPeerKey": "xly",
            "globalPeerLabel": "Bán lẻ & Tiêu dùng Mỹ (XLY)",
            "commodityKeys": ["brent"],
            "policyDrivers": "Chi phí đầu vào, lạm phát CPI, giảm thuế VAT & thu nhập người tiêu dùng.",
        }
    if sym in INDUSTRIAL_LOGISTICS_SYMBOLS:
        return {
            "sectorCode": "industrial",
            "sectorName": "Hạ tầng, Điện & Logistics",
            "globalPeerKey": "xlk" if sym in {"GEE", "GEX", "REE", "PC1"} else "xle",
            "globalPeerLabel": "Công nghiệp / Năng lượng Toàn cầu",
            "commodityKeys": ["copper", "brent"],
            "policyDrivers": "Giải ngân đầu tư công Bộ Tài chính, Quy hoạch điện VIII & dòng vốn FDI.",
        }
    return {
        "sectorCode": "general",
        "sectorName": "Cổ phiếu HOSE",
        "globalPeerKey": "vnm_etf",
        "globalPeerLabel": "Vietnam ETF (VNM)",
        "commodityKeys": ["brent", "gold"],
        "policyDrivers": "Xu hướng VN-Index, dòng tiền khối ngoại & mặt bằng lãi suất chung.",
    }


def fetch_symbol_live_news(symbol: str, limit: int = 5, timeout: int = 6) -> list[dict[str, Any]]:
    """Fetch recent Vietnamese financial news headlines for a specific stock ticker."""
    sym = (symbol or "").strip().upper()
    if not sym:
        return []
    now = time.monotonic()
    with MACRO_CACHE_LOCK:
        cached = SYMBOL_NEWS_CACHE.get(sym)
        if cached and (now - cached[0]) < SYMBOL_NEWS_TTL_SECONDS:
            return cached[1][:limit]

    url = f"https://news.google.com/rss/search?q=co+phieu+{sym}+chung+khoan+OR+HOSE&hl=vi&gl=VN&ceid=VN:vi"
    items: list[dict[str, Any]] = []
    try:
        resp = requests.get(url, headers=HEADERS_XML, timeout=timeout)
        if resp.ok:
            items = parse_rss_headlines(resp.text, f"Tin {sym}", limit=limit)
    except Exception:
        items = []

    with MACRO_CACHE_LOCK:
        SYMBOL_NEWS_CACHE[sym] = (now, items)
    return items[:limit]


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
    gov_policy: Optional[dict[str, Any]] = None,
    commodities: Optional[dict[str, dict[str, Any]]] = None,
    crypto: Optional[dict[str, dict[str, Any]]] = None,
    global_sectors: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Compute transparent 0-100 Market, Gov Policy & Cross-Asset Regime Score + Max NAV % cap."""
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

    # 3. Global Macro, US/VN Policy, Risk Sentiment & Cross-Asset Flow (25%)
    macro_score = 55.0
    dxy = macro_items.get("dxy")
    us10y = macro_items.get("us10y")
    sp500 = macro_items.get("sp500")
    fx = macro_items.get("usdvnd_fx")
    vix = macro_items.get("vix")
    vnm_etf = macro_items.get("vnm_etf")
    btc = (crypto or {}).get("btc") or macro_items.get("btc")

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
    if vix:
        if vix["price"] >= 25.0:
            macro_score -= 8.0
            highlights.append(f"Chỉ số sợ hãi VIX ở mức cao ({vix['price']:.1f}) — thị trường toàn cầu biến động mạnh.")
        elif vix["price"] <= 15.0:
            macro_score += 5.0
    if vnm_etf:
        if vnm_etf["chg20dPct"] >= 3.0:
            macro_score += 6.0
            highlights.append(f"Quỹ ngoại VNM ETF tăng {vnm_etf['chg20dPct']:+.1f}%/1T thu hút dòng vốn vào VN.")
        elif vnm_etf["chg20dPct"] <= -3.0:
            macro_score -= 6.0
    if btc:
        if btc["chg20dPct"] >= 10.0:
            macro_score += 4.0
        elif btc["chg20dPct"] <= -12.0:
            macro_score -= 4.0

    us_pol = (gov_policy or {}).get("usIndicators") or {}
    yc = us_pol.get("yieldCurve10y2y")
    if yc and yc.get("inverted"):
        macro_score -= 5.0
    ff = us_pol.get("fedFunds")
    if ff:
        delta_ff = float(ff.get("delta", 0.0))
        if delta_ff <= -0.05:
            macro_score += 5.0
            highlights.append(f"Fed hạ lãi suất điều hành về {ff['value']:.2f}% hỗ trợ nới lỏng tiền tệ.")
        elif delta_ff >= 0.05:
            macro_score -= 5.0
            highlights.append(f"Fed nâng lãi suất lên {ff['value']:.2f}% thắt chặt thanh khoản USD.")

    if vcb_fx:
        highlights.append(f"Tỷ giá USD/VND Vietcombank bán ra {vcb_fx['sell']:,.0f}đ.")
    macro_score = max(0.0, min(100.0, macro_score))

    # 4. Live News Sentiment (Market + Gov Policy) (15%) -> [0, 100]
    sent_raw = float((news_info or {}).get("sentimentScore", 0.0))
    pol_items = ((gov_policy or {}).get("usHeadlines") or []) + ((gov_policy or {}).get("vnHeadlines") or [])
    if pol_items:
        pol_avg = (sum(it.get("sentimentVal", 0) for it in pol_items) / len(pol_items)) * 100.0
        blended_sent = 0.65 * sent_raw + 0.35 * pol_avg
    else:
        blended_sent = sent_raw
    news_score = max(0.0, min(100.0, 50.0 + blended_sent * 0.35))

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
        "highlights": highlights[:6],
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
    """Compute bounded [-8, +8] score adjustment from foreign flow, global sector peers, commodities & policy."""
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
    comm_items = macro_snapshot.get("commodities") or {}
    sector_items = macro_snapshot.get("globalSectors") or {}

    brent = comm_items.get("brent") or macro_items.get("brent")
    gold = comm_items.get("gold") or macro_items.get("gold")
    copper = comm_items.get("copper")
    dxy = macro_items.get("dxy")
    us10y = macro_items.get("us10y")

    # Global sector peer ETF momentum
    sec_info = get_symbol_sector_info(sym)
    peer_key = sec_info.get("globalPeerKey")
    peer_etf = sector_items.get(peer_key) or macro_items.get(peer_key)
    if peer_etf and sec_info.get("sectorCode") != "general":
        chg_1m = float(peer_etf.get("chg20dPct", 0.0))
        if chg_1m >= 3.0:
            adj += 1.5
            notes.append(f"Ngành TG ({peer_etf['symbol']}) +{chg_1m:.1f}%")
        elif chg_1m <= -4.0:
            adj -= 1.5
            notes.append(f"Ngành TG ({peer_etf['symbol']}) {chg_1m:.1f}%")

    if sym in OIL_GAS_SYMBOLS and brent:
        if brent["chg20dPct"] >= 3.0:
            adj += 2.0
            notes.append(f"Dầu Brent +{brent['chg20dPct']:.1f}% hỗ trợ ngành")
        elif brent["chg20dPct"] <= -5.0:
            adj -= 1.5

    if sym in STEEL_MATERIALS_SYMBOLS and copper:
        if copper["chg20dPct"] >= 3.0:
            adj += 1.5
            notes.append(f"Giá kim loại/Đồng +{copper['chg20dPct']:.1f}%")
        elif copper["chg20dPct"] <= -4.0:
            adj -= 1.0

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

    bounded = round(max(-8.0, min(8.0, adj)), 2)
    return bounded, ", ".join(notes), round(foreign_net_bn, 2)


def get_macro_market_snapshot(
    cache_dir: Union[str, Path] = "data_cache", force_refresh: bool = False
) -> dict[str, Any]:
    """Fetch and cache (5 min) real-time VN/US Gov Policy, Global Sectors, Commodities, Crypto, VN100 & news."""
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
    gov_policy: dict[str, Any] = {"usIndicators": {}, "usHeadlines": [], "vnHeadlines": []}

    all_specs = YAHOO_MACRO_SPECS + YAHOO_COMMODITY_SPECS + YAHOO_CRYPTO_SPECS + YAHOO_SECTOR_SPECS
    unique_specs: dict[str, tuple[str, str, str, str]] = {}
    for sp in all_specs:
        if sp[0] not in unique_specs:
            unique_specs[sp[0]] = sp

    raw_by_sym: dict[str, dict[str, Any]] = {}

    with ThreadPoolExecutor(max_workers=16) as pool:
        fut_vcb = pool.submit(fetch_vcb_usd_vnd)
        fut_ssi = pool.submit(fetch_ssi_vn100_realtime)
        fut_news = pool.submit(fetch_vn_market_news, 10)
        fut_gov = pool.submit(fetch_gov_policy_feeds, 8)
        fut_idx = pool.submit(_fetch_vnindex_trend, cache_dir)
        yahoo_futs = {
            pool.submit(fetch_yahoo_macro_symbol, sym, key, lbl, unit): sym
            for sym, (_, key, lbl, unit) in unique_specs.items()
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
            gov_policy = fut_gov.result()
        except Exception:
            pass
        try:
            vnindex_info = fut_idx.result()
        except Exception:
            vnindex_info = None

        for yf_fut in as_completed(yahoo_futs):
            sym = yahoo_futs[yf_fut]
            try:
                item = yf_fut.result()
                if item:
                    raw_by_sym[sym] = item
            except Exception:
                pass

    def _map_group(specs: list[tuple[str, str, str, str]]) -> dict[str, dict[str, Any]]:
        grp: dict[str, dict[str, Any]] = {}
        for sym, key, lbl, unit in specs:
            base = raw_by_sym.get(sym)
            if base:
                grp[key] = {**base, "key": key, "label": lbl, "unit": unit}
        return grp

    macro_items = _map_group(YAHOO_MACRO_SPECS)
    commodities = _map_group(YAHOO_COMMODITY_SPECS)
    crypto = _map_group(YAHOO_CRYPTO_SPECS)
    global_sectors = _map_group(YAHOO_SECTOR_SPECS)

    regime = compute_macro_regime(
        vnindex_info,
        ssi_pulse,
        macro_items,
        news_info,
        vcb_fx=vcb_fx,
        gov_policy=gov_policy,
        commodities=commodities,
        crypto=crypto,
        global_sectors=global_sectors,
    )
    updated_at = dt.datetime.now(dt.timezone(dt.timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S")
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))

    payload = {
        "updatedAt": updated_at,
        "elapsedMs": elapsed_ms,
        "vnindex": vnindex_info,
        "market": ssi_pulse,
        "vcbFx": vcb_fx,
        "macro": macro_items,
        "commodities": commodities,
        "crypto": crypto,
        "globalSectors": global_sectors,
        "govPolicy": gov_policy,
        "news": news_info,
        "regime": regime,
    }
    with MACRO_CACHE_LOCK:
        MACRO_CACHE[cache_key] = (time.monotonic(), payload)
    return payload
