from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import numpy as np
import pandas as pd
import requests

from src.data_loader import DEFAULT_VN100_UNIVERSE
from src.growth_screener import evaluate_market_regime
from src.market_sector_analysis import (
    _fetch_ratios_batch,
    _fetch_vnindex_market_prices,
    _to_float,
    classify_rrg_quadrant,
    classify_valuation,
)

HEADERS_JSON = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}

FINANCIAL_SECTOR_CODES = {"8300", "8500", "8700"}

STOCK_RATIO_CODES = [
    "PRICE_TO_EARNINGS",
    "PRICE_TO_EARNINGS_AVG_CR_5Y",
    "PRICE_TO_BOOK",
    "PRICE_TO_BOOK_AVG_CR_5Y",
    "PRICE_TO_SALES",
    "DIVIDEND_YIELD",
    "MARKETCAP",
    "BETA",
    "BVPS_CR",
    "EPS_TR",
    "ROAE_TR_AVG5Q",
    "ROAA_TR_AVG5Q",
    "GROSS_MARGIN_TR",
    "NET_MARGIN_TR",
    "NET_SALES_TR_GRYOY",
    "NET_SALES_QR_GRYOY",
    "NET_PROFIT_TR_GRYOY",
    "NET_PROFIT_QR_GRYOY",
    "EPS_TR_GRYOY",
    "DEBT_TO_EQUITY_AQ",
    "CURRENT_RATIO_AQ",
    "NET_CASH_TO_EQUITY_AQ",
    "FOREIGN_OWNERSHIP",
    "FREEFLOAT",
    "DAILY_JDK_RS_CR",
    "DAILY_JDK_RS_MOMENTUM_CR",
    "PRICE_CHG_PCT_CR_1M",
    "PRICE_CHG_PCT_CR_3M",
    "PRICE_CHG_PCT_CR_1Y",
    "PRICE_CHG_PCT_CR_YD",
]

SECTOR_MARKET_RATIO_CODES = [
    "PRICE_TO_EARNINGS",
    "PRICE_TO_EARNINGS_AVG_CR_5Y",
    "PRICE_TO_BOOK",
    "PRICE_TO_BOOK_AVG_CR_5Y",
    "ROAE_TR_AVG5Q",
    "DIVIDEND_YIELD",
    "OVER_MA50D_PCT_CR",
    "OVER_MA200D_PCT_CR",
    "DAILY_JDK_RS_CR",
    "DAILY_JDK_RS_MOMENTUM_CR",
    "PRICE_CHG_PCT_CR_1M",
    "PRICE_CHG_PCT_CR_3M",
    "PRICE_CHG_PCT_CR_1Y",
]

_STOCK_CTX_LOCK = threading.Lock()
_STOCK_CTX_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_STOCK_CTX_TTL_SECONDS = 300.0


def _fetch_company_profile(symbol: str, timeout: int = 8) -> dict[str, Any]:
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/stocks",
            params={"q": f"code:{symbol}", "size": 5},
            headers=HEADERS_JSON,
            timeout=timeout,
        )
        if resp.ok:
            rows = resp.json().get("data") or []
            if rows:
                r = rows[0]
                return {
                    "code": symbol,
                    "companyName": str(r.get("companyName") or r.get("shortName") or symbol).strip(),
                    "shortName": str(r.get("shortName") or symbol).strip(),
                    "floor": str(r.get("floor") or "HOSE").strip().upper(),
                    "indexCode": str(r.get("indexCode") or "").strip().upper(),
                    "listedDate": str(r.get("listedDate") or "")[:10],
                }
    except Exception:
        pass
    return {
        "code": symbol,
        "companyName": symbol,
        "shortName": symbol,
        "floor": "HOSE",
        "indexCode": "",
        "listedDate": "",
    }


def _fetch_stock_industry(symbol: str, timeout: int = 8) -> dict[str, Any]:
    vn100_set = set(DEFAULT_VN100_UNIVERSE)
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/industry_classification",
            params={"q": f"industryLevel:2~codeList:{symbol}", "size": 5},
            headers=HEADERS_JSON,
            timeout=timeout,
        )
        if resp.ok:
            rows = resp.json().get("data") or []
            if rows:
                r = rows[0]
                raw_codes = [s.strip().upper() for s in str(r.get("codeList") or "").split(",") if s.strip()]
                peers = [c for c in raw_codes if c != symbol and c in vn100_set]
                if len(peers) < 5:
                    peers.extend([c for c in raw_codes if c != symbol and c not in peers])
                return {
                    "code": str(r.get("industryCode") or "").strip(),
                    "name": str(r.get("vietnameseName") or r.get("englishName") or "Chưa phân loại").strip(),
                    "englishName": str(r.get("englishName") or "").strip(),
                    "peers": peers[:6],
                }
    except Exception:
        pass
    return {"code": "", "name": "Chưa phân loại", "englishName": "", "peers": []}


def _fetch_stock_ratios_with_date(symbol: str, timeout: int = 10) -> tuple[dict[str, float], str]:
    out: dict[str, float] = {}
    fin_report_date = ""
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/ratios/latest",
            params={
                "filter": "ratioCode:" + ",".join(STOCK_RATIO_CODES),
                "where": f"code:{symbol}",
                "order": "reportDate",
                "size": 100,
            },
            headers=HEADERS_JSON,
            timeout=timeout,
        )
        if resp.ok:
            for item in (resp.json().get("data") or []):
                rc = str(item.get("ratioCode") or "").strip().upper()
                if rc and item.get("value") is not None:
                    out[rc] = _to_float(item.get("value"))
                    r_date = str(item.get("reportDate") or "")[:10]
                    if rc in {"ROAE_TR_AVG5Q", "EPS_TR", "NET_PROFIT_TR_GRYOY"} and r_date > fin_report_date:
                        fin_report_date = r_date
    except Exception:
        pass
    return out, fin_report_date


def _fetch_foreign_flow(symbol: str, timeout: int = 8) -> dict[str, Any]:
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/foreigns",
            params={"q": f"code:{symbol}", "sort": "tradingDate:desc", "size": 20},
            headers=HEADERS_JSON,
            timeout=timeout,
        )
        if not resp.ok:
            return {"available": False}
        rows = resp.json().get("data") or []
        if not rows:
            return {"available": False}

        net_vals = [_to_float(r.get("netVal")) / 1e9 for r in rows]
        buy_vals = [_to_float(r.get("buyVal")) / 1e9 for r in rows]
        sell_vals = [_to_float(r.get("sellVal")) / 1e9 for r in rows]

        net_1d = round(net_vals[0], 2)
        net_5d = round(float(sum(net_vals[:5])), 2)
        net_20d = round(float(sum(net_vals)), 2)
        buy_5d = round(float(sum(buy_vals[:5])), 2)
        sell_5d = round(float(sum(sell_vals[:5])), 2)

        latest = rows[0]
        total_room = _to_float(latest.get("totalRoom"))
        curr_room = _to_float(latest.get("currentRoom"))
        rem_room_pct = round((curr_room / total_room) * 100.0, 1) if total_room > 0 else None

        if net_5d >= 10.0 and net_20d >= 20.0:
            flow_label = "Mua ròng mạnh"
        elif net_5d > 2.0:
            flow_label = "Mua ròng nhẹ"
        elif net_5d <= -10.0 and net_20d <= -20.0:
            flow_label = "Bán ròng mạnh"
        elif net_5d < -2.0:
            flow_label = "Bán ròng nhẹ"
        else:
            flow_label = "Cân bằng"

        return {
            "available": True,
            "latestDate": str(latest.get("tradingDate") or "")[:10],
            "netVal1dBn": net_1d,
            "netVal5dBn": net_5d,
            "netVal20dBn": net_20d,
            "buyVal5dBn": buy_5d,
            "sellVal5dBn": sell_5d,
            "remainingRoomPct": rem_room_pct,
            "flowLabel": flow_label,
            "history": [
                {
                    "date": str(r.get("tradingDate") or "")[:10],
                    "netValBn": round(_to_float(r.get("netVal")) / 1e9, 3),
                }
                for r in rows
                if r.get("tradingDate")
            ],
        }
    except Exception:
        return {"available": False}


def _fetch_stock_news(symbol: str, timeout: int = 8) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/news",
            params={"q": f"tagCodes:{symbol}", "sort": "newsDate:desc", "size": 6},
            headers=HEADERS_JSON,
            timeout=timeout,
        )
        if resp.ok:
            for item in (resp.json().get("data") or []):
                title = str(item.get("newsTitle") or "").strip()
                if not title:
                    continue
                out.append(
                    {
                        "date": str(item.get("newsDate") or "")[:10],
                        "title": title,
                        "source": str(item.get("newsSource") or "").strip(),
                        "url": str(item.get("newsUrl") or "").strip(),
                    }
                )
    except Exception:
        pass
    return out[:5]


def score_stock_fundamentals(
    stock_ratios: dict[str, float],
    sector_ratios: Optional[dict[str, float]] = None,
    *,
    is_financial: bool = False,
    report_date: str = "",
) -> dict[str, Any]:
    """Score stock fundamentals (0-100) across Valuation, Profitability, Growth, and Health."""
    if not stock_ratios:
        return {
            "available": False,
            "faScore": 50.0,
            "faVerdict": "Chưa đủ dữ liệu BCTC",
            "valuationZone": "Chưa rõ",
            "valuationCode": "fair",
            "pros": [],
            "cons": ["Chưa lấy được dữ liệu tỷ số tài chính từ VNDirect."],
        }

    sec = sector_ratios or {}
    pe = _to_float(stock_ratios.get("PRICE_TO_EARNINGS"))
    pe_5y = _to_float(stock_ratios.get("PRICE_TO_EARNINGS_AVG_CR_5Y")) or pe
    pb = _to_float(stock_ratios.get("PRICE_TO_BOOK"))
    pb_5y = _to_float(stock_ratios.get("PRICE_TO_BOOK_AVG_CR_5Y")) or pb
    ps = _to_float(stock_ratios.get("PRICE_TO_SALES"))
    eps = _to_float(stock_ratios.get("EPS_TR"))
    bvps = _to_float(stock_ratios.get("BVPS_CR"))
    mcap_trn = round(_to_float(stock_ratios.get("MARKETCAP")) / 1e12, 1)
    div_pct = round(_to_float(stock_ratios.get("DIVIDEND_YIELD")) * 100.0, 2)
    beta = round(_to_float(stock_ratios.get("BETA"), 1.0), 2)

    roe_pct = round(_to_float(stock_ratios.get("ROAE_TR_AVG5Q")) * 100.0, 1)
    roa_pct = round(_to_float(stock_ratios.get("ROAA_TR_AVG5Q")) * 100.0, 2)
    gross_margin_pct = (
        round(_to_float(stock_ratios.get("GROSS_MARGIN_TR")) * 100.0, 1)
        if "GROSS_MARGIN_TR" in stock_ratios
        else None
    )
    net_margin_pct = (
        round(_to_float(stock_ratios.get("NET_MARGIN_TR")) * 100.0, 1)
        if "NET_MARGIN_TR" in stock_ratios
        else None
    )

    rev_yoy_pct = (
        round(_to_float(stock_ratios.get("NET_SALES_TR_GRYOY")) * 100.0, 1)
        if "NET_SALES_TR_GRYOY" in stock_ratios
        else None
    )
    rev_q_yoy_pct = (
        round(_to_float(stock_ratios.get("NET_SALES_QR_GRYOY")) * 100.0, 1)
        if "NET_SALES_QR_GRYOY" in stock_ratios
        else None
    )
    profit_yoy_pct = (
        round(_to_float(stock_ratios.get("NET_PROFIT_TR_GRYOY")) * 100.0, 1)
        if "NET_PROFIT_TR_GRYOY" in stock_ratios
        else None
    )
    profit_q_yoy_pct = (
        round(_to_float(stock_ratios.get("NET_PROFIT_QR_GRYOY")) * 100.0, 1)
        if "NET_PROFIT_QR_GRYOY" in stock_ratios
        else None
    )
    eps_yoy_pct = (
        round(_to_float(stock_ratios.get("EPS_TR_GRYOY")) * 100.0, 1)
        if "EPS_TR_GRYOY" in stock_ratios
        else None
    )

    debt_to_equity = (
        round(_to_float(stock_ratios.get("DEBT_TO_EQUITY_AQ")), 2)
        if "DEBT_TO_EQUITY_AQ" in stock_ratios
        else None
    )
    current_ratio = (
        round(_to_float(stock_ratios.get("CURRENT_RATIO_AQ")), 2)
        if "CURRENT_RATIO_AQ" in stock_ratios
        else None
    )
    foreign_own_pct = round(_to_float(stock_ratios.get("FOREIGN_OWNERSHIP")) * 100.0, 1)
    freefloat_pct = round(_to_float(stock_ratios.get("FREEFLOAT")) * 100.0, 1)

    val = classify_valuation(pe, pe_5y, pb, pb_5y, roe_pct=roe_pct, div_yield_pct=div_pct)

    sec_pe = _to_float(sec.get("PRICE_TO_EARNINGS"))
    sec_pb = _to_float(sec.get("PRICE_TO_BOOK"))
    pe_vs_sector_pct = round(((pe - sec_pe) / sec_pe) * 100.0, 1) if pe > 0 and sec_pe > 0 else None
    pb_vs_sector_pct = round(((pb - sec_pb) / sec_pb) * 100.0, 1) if pb > 0 and sec_pb > 0 else None

    # 1. Valuation (max 35 pts): 5Y discount + Sector discount
    val_pts = 18.0
    if pe > 0 and pe_5y > 0:
        val_pts += max(-8.0, min(10.0, -val["peDiscountPct"] * 0.22))
    if pb > 0 and pb_5y > 0:
        val_pts += max(-5.0, min(6.0, -val["pbDiscountPct"] * 0.14))
    if pe_vs_sector_pct is not None:
        val_pts += max(-5.0, min(5.0, -pe_vs_sector_pct * 0.15))
    if pe <= 0:
        val_pts = 6.0  # Loss-making / negative earnings penalty
    val_pts = max(0.0, min(35.0, val_pts))

    # 2. Profitability (max 25 pts): ROE + Net Margin + ROA
    prof_pts = max(0.0, min(16.0, roe_pct * 0.72))
    if net_margin_pct is not None:
        prof_pts += max(0.0, min(5.0, net_margin_pct * 0.25))
    else:
        prof_pts += 2.5
    prof_pts += max(0.0, min(4.0, roa_pct * (1.8 if is_financial else 0.4)))
    prof_pts = max(0.0, min(25.0, prof_pts))

    # 3. Growth (max 25 pts): Profit YoY + Revenue YoY + EPS YoY
    g_pts = 12.0
    if profit_yoy_pct is not None:
        g_pts += max(-6.0, min(7.0, profit_yoy_pct * 0.30))
    if rev_yoy_pct is not None:
        g_pts += max(-5.0, min(4.0, rev_yoy_pct * 0.22))
    if eps_yoy_pct is not None:
        g_pts += max(-3.0, min(3.0, eps_yoy_pct * 0.15))
    g_pts = max(0.0, min(25.0, g_pts))

    # 4. Health & Dividend (max 15 pts)
    h_pts = 6.0
    h_pts += max(0.0, min(5.0, div_pct * 1.1))
    if not is_financial:
        if debt_to_equity is not None:
            if debt_to_equity <= 0.6:
                h_pts += 2.5
            elif debt_to_equity <= 1.2:
                h_pts += 1.2
            elif debt_to_equity >= 2.0:
                h_pts -= 2.5
        if current_ratio is not None:
            if current_ratio >= 1.5:
                h_pts += 1.5
            elif current_ratio < 1.0:
                h_pts -= 1.5
    else:
        h_pts += 2.5 if roa_pct >= 1.2 else 1.0
    h_pts = max(0.0, min(15.0, h_pts))

    fa_score = round(max(0.0, min(100.0, val_pts + prof_pts + g_pts + h_pts)), 1)

    if fa_score >= 72.0:
        fa_verdict = "Nền tảng Rất Tốt"
    elif fa_score >= 58.0:
        fa_verdict = "Nền tảng Tốt"
    elif fa_score >= 45.0:
        fa_verdict = "Trung bình"
    else:
        fa_verdict = "Kém hấp dẫn"

    pros: list[str] = []
    cons: list[str] = []

    if val["zoneCode"] in {"very_cheap", "cheap"} and pe > 0:
        pros.append(
            f"Định giá {val['zone']} (P/E {pe:.1f}x, {val['peDiscountPct']:+.0f}% so với TB 5N {pe_5y:.1f}x; P/B {pb:.2f}x)."
        )
    elif val["zoneCode"] == "expensive" or pe <= 0:
        cons.append(
            "Doanh nghiệp đang lỗ (P/E âm hoặc chưa có lợi nhuận)." if pe <= 0 else f"Định giá cao so với lịch sử 5 năm (P/E {pe:.1f}x vs TB {pe_5y:.1f}x)."
        )

    if roe_pct >= 18.0:
        pros.append(f"Hiệu quả sinh lời cao (ROE {roe_pct:.1f}%, ROA {roa_pct:.1f}%).")
    elif roe_pct < 10.0:
        cons.append(f"Hiệu quả sinh lời thấp (ROE chỉ {roe_pct:.1f}%).")

    if div_pct >= 3.5:
        pros.append(f"Tỷ suất cổ tức hấp dẫn ({div_pct:.2f}%/năm).")

    if profit_yoy_pct is not None:
        if profit_yoy_pct >= 12.0:
            pros.append(f"Lợi nhuận ròng 4 quý tăng trưởng tốt ({profit_yoy_pct:+.1f}% YoY).")
        elif profit_yoy_pct <= -10.0:
            cons.append(f"Lợi nhuận ròng 4 quý suy giảm ({profit_yoy_pct:+.1f}% YoY).")

    if rev_yoy_pct is not None and rev_yoy_pct <= -8.0:
        cons.append(f"Doanh thu đang co hẹp ({rev_yoy_pct:+.1f}% YoY; quý gần nhất {rev_q_yoy_pct:+.1f}% YoY).")
    elif rev_yoy_pct is not None and rev_yoy_pct >= 10.0:
        pros.append(f"Doanh thu mở rộng ổn định ({rev_yoy_pct:+.1f}% YoY).")

    if not is_financial and debt_to_equity is not None and debt_to_equity >= 1.8:
        cons.append(f"Đòn bẩy nợ cao (Nợ/VCSH = {debt_to_equity:.2f}x).")
    elif not is_financial and debt_to_equity is not None and debt_to_equity <= 0.5:
        pros.append(f"Cơ cấu tài chính an toàn (Nợ/VCSH chỉ {debt_to_equity:.2f}x).")

    return {
        "available": True,
        "reportDate": report_date,
        "isFinancial": is_financial,
        "pe": round(pe, 2),
        "pe5y": round(pe_5y, 2),
        "peDiscountPct": val["peDiscountPct"],
        "peVsSectorPct": pe_vs_sector_pct,
        "pb": round(pb, 2),
        "pb5y": round(pb_5y, 2),
        "pbDiscountPct": val["pbDiscountPct"],
        "pbVsSectorPct": pb_vs_sector_pct,
        "ps": round(ps, 2),
        "eps": round(eps, 0),
        "bvps": round(bvps, 0),
        "marketCapTrn": mcap_trn,
        "divYieldPct": div_pct,
        "earningsYieldPct": val["earningsYieldPct"],
        "beta": beta,
        "roePct": roe_pct,
        "roaPct": roa_pct,
        "grossMarginPct": gross_margin_pct,
        "netMarginPct": net_margin_pct,
        "revYoYPct": rev_yoy_pct,
        "revQYoYPct": rev_q_yoy_pct,
        "profitYoYPct": profit_yoy_pct,
        "profitQYoYPct": profit_q_yoy_pct,
        "epsYoYPct": eps_yoy_pct,
        "debtToEquity": debt_to_equity,
        "currentRatio": current_ratio,
        "foreignOwnershipPct": foreign_own_pct,
        "freeFloatPct": freefloat_pct,
        "valuationZone": val["zone"],
        "valuationCode": val["zoneCode"],
        "faScore": fa_score,
        "faVerdict": fa_verdict,
        "subScores": {
            "valuation": round(val_pts, 1),
            "profitability": round(prof_pts, 1),
            "growth": round(g_pts, 1),
            "health": round(h_pts, 1),
        },
        "pros": pros,
        "cons": cons,
    }


def score_market_sector_context(
    stock_ratios: dict[str, float],
    sector_ratios: Optional[dict[str, float]],
    sector_meta: dict[str, Any],
    vnindex_ratios: Optional[dict[str, float]],
    vnindex_regime: Optional[dict[str, Any]],
    vnindex_market_prices: Optional[dict[str, Any]],
    foreign_flow: dict[str, Any],
) -> dict[str, Any]:
    """Score industry sector rotation, VN-Index backdrop, and foreign flow (0-100)."""
    sec = sector_ratios or {}
    vni = vnindex_ratios or {}
    reg = vnindex_regime or {}
    mkt = vnindex_market_prices or {}

    sec_rs = round(_to_float(sec.get("DAILY_JDK_RS_CR"), 100.0), 2)
    sec_mom = round(_to_float(sec.get("DAILY_JDK_RS_MOMENTUM_CR"), 100.0), 2)
    sec_rrg = classify_rrg_quadrant(sec_rs, sec_mom)
    sec_pe = round(_to_float(sec.get("PRICE_TO_EARNINGS")), 2)
    sec_pb = round(_to_float(sec.get("PRICE_TO_BOOK")), 2)
    sec_chg_1m = round(_to_float(sec.get("PRICE_CHG_PCT_CR_1M")) * 100.0, 2)
    sec_chg_3m = round(_to_float(sec.get("PRICE_CHG_PCT_CR_3M")) * 100.0, 2)
    sec_chg_1y = round(_to_float(sec.get("PRICE_CHG_PCT_CR_1Y")) * 100.0, 2)

    stk_chg_1m = round(_to_float(stock_ratios.get("PRICE_CHG_PCT_CR_1M")) * 100.0, 2)
    stk_chg_3m = round(_to_float(stock_ratios.get("PRICE_CHG_PCT_CR_3M")) * 100.0, 2)
    stk_chg_1y = round(_to_float(stock_ratios.get("PRICE_CHG_PCT_CR_1Y")) * 100.0, 2)
    stk_rs = round(_to_float(stock_ratios.get("DAILY_JDK_RS_CR"), 100.0), 2)
    stk_mom = round(_to_float(stock_ratios.get("DAILY_JDK_RS_MOMENTUM_CR"), 100.0), 2)

    vs_sec_1m = round(stk_chg_1m - sec_chg_1m, 2)
    vs_sec_3m = round(stk_chg_3m - sec_chg_3m, 2)

    vni_pe = round(_to_float(vni.get("PRICE_TO_EARNINGS")), 2)
    vni_pb = round(_to_float(vni.get("PRICE_TO_BOOK")), 2)
    over_ma50 = round(_to_float(vni.get("OVER_MA50D_PCT_CR")) * 100.0, 1)
    over_ma200 = round(_to_float(vni.get("OVER_MA200D_PCT_CR")) * 100.0, 1)
    vni_chg_1m = round(_to_float(vni.get("PRICE_CHG_PCT_CR_1M")) * 100.0, 2)
    vni_chg_3m = round(_to_float(vni.get("PRICE_CHG_PCT_CR_3M")) * 100.0, 2)

    # Scoring (0-100): Market Regime (35) + Sector RRG (30) + Stock vs Sector (20) + Foreign Flow (15)
    reg_code = reg.get("code", "sideways")
    mkt_pts = 32.0 if reg_code == "uptrend" else (18.0 if reg_code == "sideways" else 8.0)

    rrg_code = sec_rrg["code"]
    sec_pts = 27.0 if rrg_code == "leading" else (21.0 if rrg_code == "improving" else (13.0 if rrg_code == "weakening" else 8.0))

    rel_pts = 10.0 + max(-8.0, min(10.0, vs_sec_1m * 0.5 + vs_sec_3m * 0.25))

    ff_pts = 8.0
    if foreign_flow.get("available"):
        n5 = float(foreign_flow.get("netVal5dBn") or 0.0)
        n20 = float(foreign_flow.get("netVal20dBn") or 0.0)
        ff_pts += max(-6.0, min(7.0, n5 * 0.12 + n20 * 0.04))

    total_ms = round(max(0.0, min(100.0, mkt_pts + sec_pts + rel_pts + ff_pts)), 1)
    if total_ms >= 68.0:
        ms_verdict = "Thị trường & Ngành Thuận lợi"
    elif total_ms >= 48.0:
        ms_verdict = "Trung tính / Phân hóa"
    else:
        ms_verdict = "Bối cảnh Bất lợi"

    pros: list[str] = []
    cons: list[str] = []

    if reg_code == "uptrend":
        pros.append(f"VN-Index đang trong xu hướng Tăng ({over_ma50:.0f}% mã > MA50) — hỗ trợ giải ngân.")
    elif reg_code == "downtrend":
        cons.append(f"VN-Index đang Suy giảm (chỉ {over_ma50:.0f}% mã trên MA50, 1T {vni_chg_1m:+.1f}%) — rủi ro thị trường chung cao.")

    sec_name = sector_meta.get("name") or "Ngành"
    if rrg_code in {"leading", "improving"}:
        pros.append(f"Ngành {sec_name} đang ở vùng RRG {sec_rrg['label']} (RS {sec_rs:.1f}, 1T {sec_chg_1m:+.1f}%).")
    else:
        cons.append(f"Ngành {sec_name} đang ở vùng RRG {sec_rrg['label']} (RS {sec_rs:.1f}, 3T {sec_chg_3m:+.1f}%).")

    if vs_sec_3m <= -8.0:
        cons.append(f"Cổ phiếu yếu hơn trung bình ngành {sec_name} ({vs_sec_3m:+.1f}% trong 3 tháng).")
    elif vs_sec_3m >= 5.0:
        pros.append(f"Cổ phiếu vượt trội so với trung bình ngành {sec_name} ({vs_sec_3m:+.1f}% trong 3 tháng).")

    if foreign_flow.get("available"):
        n5 = float(foreign_flow.get("netVal5dBn") or 0.0)
        n20 = float(foreign_flow.get("netVal20dBn") or 0.0)
        if n5 >= 5.0:
            pros.append(f"Khối ngoại mua ròng {n5:+.1f} tỷ trong 5 phiên gần nhất.")
        elif n5 <= -5.0 or n20 <= -50.0:
            cons.append(f"Khối ngoại bán ròng {n5:+.1f} tỷ (5 phiên) / {n20:+.1f} tỷ (20 phiên).")

    return {
        "marketSectorScore": total_ms,
        "marketVerdict": ms_verdict,
        "sector": {
            "code": sector_meta.get("code", ""),
            "name": sec_name,
            "pe": sec_pe,
            "pb": sec_pb,
            "rsRatio": sec_rs,
            "rsMomentum": sec_mom,
            "rrg": sec_rrg,
            "chg1m": sec_chg_1m,
            "chg3m": sec_chg_3m,
            "chg1y": sec_chg_1y,
            "stockRsRatio": stk_rs,
            "stockRsMomentum": stk_mom,
            "stockChg1m": stk_chg_1m,
            "stockChg3m": stk_chg_3m,
            "stockChg1y": stk_chg_1y,
            "stockVsSector1mPct": vs_sec_1m,
            "stockVsSector3mPct": vs_sec_3m,
            "peers": sector_meta.get("peers", []),
        },
        "market": {
            "regimeCode": reg_code,
            "regimeLabel": reg.get("label") or "VN-Index",
            "close": reg.get("close"),
            "dayChgPct": reg.get("chgPct"),
            "advice": reg.get("advice") or "",
            "pe": vni_pe,
            "pb": vni_pb,
            "overMa50Pct": over_ma50,
            "overMa200Pct": over_ma200,
            "chg1m": vni_chg_1m,
            "chg3m": vni_chg_3m,
            "breadth": mkt.get("breadth") or {},
            "liquidity": mkt.get("liquidity") or {},
        },
        "foreign": foreign_flow,
        "pros": pros,
        "cons": cons,
    }


def synthesize_buy_decision(
    structure: dict[str, Any],
    kronos: dict[str, Any],
    fundamental: dict[str, Any],
    market_sector: dict[str, Any],
    ai_consensus: Optional[dict[str, Any]] = None,
    best_indicator: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Synthesize 4-pillar buy/hold/avoid decision and two-track advice."""
    tech_score = float(structure.get("techScore") or 50.0)
    cons = ai_consensus or {}
    two_ai = bool(cons.get("twoAiActive"))
    kronos_score = float(cons.get("consensusScore") if two_ai else (kronos.get("kronosScore") or 50.0))
    fa_available = bool(fundamental.get("available"))
    fa_score = float(fundamental.get("faScore") or 50.0)
    ms_score = float(market_sector.get("marketSectorScore") or 50.0)

    if fa_available:
        final_score = round(0.30 * fa_score + 0.20 * ms_score + 0.30 * tech_score + 0.20 * kronos_score, 1)
    else:
        final_score = round(0.55 * tech_score + 0.45 * kronos_score, 1)

    m_pass = int(structure.get("minerviniPassed") or 0)
    k_exp = float(cons.get("consensusExpectedPct") if two_ai else (kronos.get("expectedPctFinal") or 0.0))
    k_prob = float(cons.get("consensusProbUpPct") if two_ai else (kronos.get("probUpPct") or 50.0))
    win_sl = float(kronos.get("winProbBeforeSl") or 50.0)
    guard = kronos.get("regimeGuard") or {}
    guard_code = guard.get("code", "aligned")
    val_code = fundamental.get("valuationCode", "fair")
    best_ind = (best_indicator or {}).get("best") or {}
    best_sig = best_ind.get("currentSignal", "")

    if (
        m_pass >= 6
        and k_exp >= 1.5
        and k_prob >= 55.0
        and fa_score >= 50.0
        and ms_score >= 45.0
        and guard_code != "counter_trend_strong"
        and cons.get("agreementCode") != "divergent"
        and best_sig not in {"ĐỨNG NGOÀI", "BÁN / THOÁT"}
    ):
        decision = "MUA"
        decision_reason = "Hội tụ đủ 4 trụ cột: Cơ bản tốt, Ngành/Thị trường ủng hộ, Xu hướng Stage 2 và AI đồng thuận tăng."
    elif (
        fa_available
        and fa_score >= 65.0
        and val_code in {"very_cheap", "cheap"}
        and m_pass < 6
    ):
        decision = "TÍCH SẢN / MUA DẦN"
        decision_reason = (
            "Định giá rẻ & nền tảng cơ bản tốt, nhưng kỹ thuật chưa vào xu hướng tăng (Stage 2) — "
            "chỉ phù hợp tích sản dài hạn chia nhiều phần, không mua đuổi ngắn hạn."
        )
    elif (
        final_score >= 52.0
        or (m_pass >= 4 and k_exp > -1.0 and k_prob >= 45.0)
        or (fa_available and fa_score >= 58.0 and ms_score >= 50.0)
    ):
        decision = "THEO DÕI"
        decision_reason = "Thiếu sự đồng thuận hoàn toàn giữa Cơ bản, Thị trường và Xu hướng giá — nên theo dõi chờ điểm xác nhận."
    else:
        decision = "TRÁNH"
        decision_reason = "Xu hướng giá yếu hoặc bối cảnh cơ bản/thị trường chưa đủ hấp dẫn — ưu tiên bảo toàn vốn."

    # 2-track practical guidance
    if m_pass >= 6 and guard_code != "counter_trend_strong" and k_exp >= 1.5:
        short_track = "Đạt chuẩn đánh tăng trưởng/lướt sóng theo điểm Pivot."
    elif guard_code == "counter_trend_strong" and k_exp > 0:
        short_track = f"Chưa đạt chuẩn mua ngắn hạn (giá dưới MA50/MA200; xác suất thắng trước SL chỉ {win_sl:.0f}%)."
    else:
        short_track = "Chưa có điểm vào ngắn hạn an toàn — đứng ngoài chờ siết nền / vượt MA50."

    if fa_available and fa_score >= 65.0 and val_code in {"very_cheap", "cheap"}:
        long_track = f"Hấp dẫn để tích sản dài hạn (FA {fa_score:.0f}/100, định giá {fundamental.get('valuationZone')}) — giải ngân từng phần khi giá tạo đáy."
    elif fa_available and fa_score >= 55.0:
        long_track = f"Cơ bản khá ({fa_score:.0f}/100), có thể theo dõi thêm KQKD trước khi gom dài hạn."
    else:
        long_track = "Chưa đủ biên an toàn cơ bản để đầu tư dài hạn."

    buy_reasons: list[str] = []
    risk_reasons: list[str] = []

    buy_reasons.extend(fundamental.get("pros") or [])
    buy_reasons.extend(market_sector.get("pros") or [])
    buy_reasons.extend((structure.get("strengths") or [])[:2])
    if k_exp >= 1.5 and k_prob >= 55.0 and not guard.get("isCounterTrendBounce"):
        buy_reasons.append(f"Tổng hợp AI dự báo tăng {k_exp:+.2f}% trong {kronos.get('predLen', 20)} phiên (P(Tăng) {k_prob:.0f}%).")
    if best_ind and best_sig in {"MUA MỚI", "ĐANG GIỮ"}:
        buy_reasons.append(f"Chỉ số tối ưu nhất ({best_ind.get('name')}, LN 3N {best_ind.get('totalReturnPct', 0):+.1f}%) đang báo {best_sig}.")

    risk_reasons.extend(fundamental.get("cons") or [])
    risk_reasons.extend(market_sector.get("cons") or [])
    risk_reasons.extend((structure.get("risks") or [])[:2])
    if best_ind and best_sig in {"ĐỨNG NGOÀI", "BÁN / THOÁT"}:
        risk_reasons.append(f"Chỉ số tối ưu nhất cho mã này ({best_ind.get('name')}, LN 3N {best_ind.get('totalReturnPct', 0):+.1f}%) đang báo {best_sig}.")
    if cons.get("warning"):
        risk_reasons.append(str(cons["warning"]))
    if guard.get("warning"):
        risk_reasons.append(str(guard["warning"]))
    if win_sl < 45.0:
        risk_reasons.append(f"Xác suất chạm Mục tiêu 1 trước Cắt lỗ chỉ {win_sl:.0f}% — dễ bị quét SL nếu vào sớm.")

    if not buy_reasons:
        buy_reasons.append("Chưa ghi nhận động lực nổi bật về cơ bản, dòng tiền hay xu hướng giá.")
    if not risk_reasons:
        risk_reasons.append("Tuân thủ kỷ luật cắt lỗ nếu giá đóng cửa gãy hỗ trợ / MA50.")

    return {
        "finalScore": final_score,
        "decision": decision,
        "decisionReason": decision_reason,
        "pillars": {
            "faScore": round(fa_score, 1),
            "marketSectorScore": round(ms_score, 1),
            "techScore": round(tech_score, 1),
            "kronosScore": round(kronos_score, 1),
            "faAvailable": fa_available,
        },
        "twoTrackAdvice": {
            "shortTermGrowth": short_track,
            "longTermValue": long_track,
        },
        "buyReasons": buy_reasons[:6],
        "riskReasons": risk_reasons[:6],
    }


def get_stock_fundamental_and_market_context(
    symbol: str,
    *,
    vnindex_df: Optional[pd.DataFrame] = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch and score FA, sector, VN-Index market context, foreign flow, and news for a stock."""
    sym = symbol.strip().upper()
    now = time.monotonic()
    with _STOCK_CTX_LOCK:
        if not force_refresh and sym in _STOCK_CTX_CACHE:
            ts, cached = _STOCK_CTX_CACHE[sym]
            if (now - ts) < _STOCK_CTX_TTL_SECONDS:
                return cached

    with ThreadPoolExecutor(max_workers=5) as pool:
        f_prof = pool.submit(_fetch_company_profile, sym)
        f_ind = pool.submit(_fetch_stock_industry, sym)
        f_stk_rat = pool.submit(_fetch_stock_ratios_with_date, sym)
        f_for = pool.submit(_fetch_foreign_flow, sym)
        f_news = pool.submit(_fetch_stock_news, sym)
        f_mkt_px = pool.submit(_fetch_vnindex_market_prices)

        profile = f_prof.result()
        sector_meta = f_ind.result()
        stock_ratios, report_date = f_stk_rat.result()
        foreign_flow = f_for.result()
        news = f_news.result()
        mkt_prices = f_mkt_px.result()

    codes_to_fetch = ["VNINDEX"]
    if sector_meta.get("code"):
        codes_to_fetch.append(sector_meta["code"])
    sec_vni_map = _fetch_ratios_batch(codes_to_fetch, SECTOR_MARKET_RATIO_CODES)
    sector_ratios = sec_vni_map.get(sector_meta.get("code", "")) or {}
    vnindex_ratios = sec_vni_map.get("VNINDEX") or {}

    vnindex_regime = evaluate_market_regime(vnindex_df) if (vnindex_df is not None and not vnindex_df.empty) else {}

    is_financial = sector_meta.get("code", "") in FINANCIAL_SECTOR_CODES
    fundamental = score_stock_fundamentals(
        stock_ratios,
        sector_ratios,
        is_financial=is_financial,
        report_date=report_date,
    )
    market_sector = score_market_sector_context(
        stock_ratios,
        sector_ratios,
        sector_meta,
        vnindex_ratios,
        vnindex_regime,
        mkt_prices,
        foreign_flow,
    )

    payload = {
        "profile": profile,
        "fundamental": fundamental,
        "marketSector": market_sector,
        "news": news,
    }
    with _STOCK_CTX_LOCK:
        _STOCK_CTX_CACHE[sym] = (time.monotonic(), payload)
    return payload
