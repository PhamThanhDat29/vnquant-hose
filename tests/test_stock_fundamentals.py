from __future__ import annotations

from src.stock_fundamentals import (
    score_market_sector_context,
    score_stock_fundamentals,
    synthesize_buy_decision,
)


def test_score_stock_fundamentals_non_financial_and_bank():
    # Non-financial (FPT-like: cheap vs 5Y, strong ROE, contracting revenue)
    fpt_ratios = {
        "PRICE_TO_EARNINGS": 8.2,
        "PRICE_TO_EARNINGS_AVG_CR_5Y": 19.3,
        "PRICE_TO_BOOK": 1.97,
        "PRICE_TO_BOOK_AVG_CR_5Y": 4.94,
        "PRICE_TO_SALES": 1.4,
        "DIVIDEND_YIELD": 0.04,
        "MARKETCAP": 84e12,
        "BETA": 0.89,
        "BVPS_CR": 22735.0,
        "EPS_TR": 5455.0,
        "ROAE_TR_AVG5Q": 0.243,
        "ROAA_TR_AVG5Q": 0.132,
        "GROSS_MARGIN_TR": 0.329,
        "NET_MARGIN_TR": 0.171,
        "NET_SALES_TR_GRYOY": -0.107,
        "NET_SALES_QR_GRYOY": -0.201,
        "NET_PROFIT_TR_GRYOY": 0.148,
        "NET_PROFIT_QR_GRYOY": 0.118,
        "EPS_TR_GRYOY": 0.037,
        "DEBT_TO_EQUITY_AQ": 0.38,
        "CURRENT_RATIO_AQ": 1.65,
        "FOREIGN_OWNERSHIP": 0.264,
        "FREEFLOAT": 0.877,
    }
    fa = score_stock_fundamentals(fpt_ratios, {"PRICE_TO_EARNINGS": 11.5, "PRICE_TO_BOOK": 2.1}, is_financial=False, report_date="2026-09-30")
    assert fa["available"] is True
    assert fa["valuationCode"] == "very_cheap"
    assert fa["faScore"] >= 70.0
    assert any("Doanh thu" in c for c in fa["cons"])

    # Bank stock (no gross margin, no debt_to_equity, no current_ratio)
    vcb_ratios = {
        "PRICE_TO_EARNINGS": 8.6,
        "PRICE_TO_EARNINGS_AVG_CR_5Y": 14.7,
        "PRICE_TO_BOOK": 1.41,
        "PRICE_TO_BOOK_AVG_CR_5Y": 2.76,
        "DIVIDEND_YIELD": 0.021,
        "MARKETCAP": 358e12,
        "ROAE_TR_AVG5Q": 0.176,
        "ROAA_TR_AVG5Q": 0.016,
        "NET_MARGIN_TR": 0.567,
        "NET_SALES_TR_GRYOY": 0.30,
        "NET_PROFIT_TR_GRYOY": 0.187,
        "EPS_TR_GRYOY": 0.187,
    }
    fa_bank = score_stock_fundamentals(vcb_ratios, {"PRICE_TO_EARNINGS": 7.5, "PRICE_TO_BOOK": 1.2}, is_financial=True)
    assert fa_bank["available"] is True
    assert fa_bank["grossMarginPct"] is None
    assert fa_bank["debtToEquity"] is None
    assert fa_bank["faScore"] >= 60.0


def test_score_market_sector_context_weak_vs_strong():
    weak = score_market_sector_context(
        stock_ratios={"PRICE_CHG_PCT_CR_1M": -0.05, "PRICE_CHG_PCT_CR_3M": -0.20},
        sector_ratios={"DAILY_JDK_RS_CR": 96.0, "DAILY_JDK_RS_MOMENTUM_CR": 98.0, "PRICE_CHG_PCT_CR_1M": 0.0, "PRICE_CHG_PCT_CR_3M": -0.05},
        sector_meta={"code": "9500", "name": "Công nghệ", "peers": ["CMG"]},
        vnindex_ratios={"OVER_MA50D_PCT_CR": 0.25, "PRICE_CHG_PCT_CR_1M": -0.06},
        vnindex_regime={"code": "downtrend", "label": "Suy giảm"},
        vnindex_market_prices={},
        foreign_flow={"available": True, "netVal1dBn": -30.0, "netVal5dBn": -90.0, "netVal20dBn": -250.0, "remainingRoomPct": 45.0, "flowLabel": "Bán ròng mạnh"},
    )
    assert weak["marketSectorScore"] < 45.0
    assert len(weak["cons"]) >= 2

    strong = score_market_sector_context(
        stock_ratios={"PRICE_CHG_PCT_CR_1M": 0.12, "PRICE_CHG_PCT_CR_3M": 0.25},
        sector_ratios={"DAILY_JDK_RS_CR": 103.5, "DAILY_JDK_RS_MOMENTUM_CR": 102.0, "PRICE_CHG_PCT_CR_1M": 0.05, "PRICE_CHG_PCT_CR_3M": 0.12},
        sector_meta={"code": "8300", "name": "Ngân hàng", "peers": ["TCB"]},
        vnindex_ratios={"OVER_MA50D_PCT_CR": 0.68, "PRICE_CHG_PCT_CR_1M": 0.04},
        vnindex_regime={"code": "uptrend", "label": "Tăng giá"},
        vnindex_market_prices={},
        foreign_flow={"available": True, "netVal1dBn": 40.0, "netVal5dBn": 120.0, "netVal20dBn": 300.0, "remainingRoomPct": 20.0, "flowLabel": "Mua ròng mạnh"},
    )
    assert strong["marketSectorScore"] >= 75.0
    assert len(strong["pros"]) >= 3


def test_synthesize_buy_decision_all_four_outcomes():
    # 1. MUA
    s1 = synthesize_buy_decision(
        {"minerviniPassed": 7, "techScore": 82.0, "strengths": ["Stage 2"], "risks": []},
        {"kronosScore": 74.0, "expectedPctFinal": 4.2, "probUpPct": 72.0, "winProbBeforeSl": 70.0, "predLen": 20, "regimeGuard": {"code": "aligned"}},
        {"available": True, "faScore": 72.0, "valuationCode": "cheap", "valuationZone": "Hấp dẫn", "pros": ["P/E hấp dẫn"], "cons": []},
        {"marketSectorScore": 70.0, "pros": ["VN-Index tăng"], "cons": []},
    )
    assert s1["decision"] == "MUA"

    # 2. TÍCH SẢN / MUA DẦN (strong cheap FA, weak technicals)
    s2 = synthesize_buy_decision(
        {"minerviniPassed": 1, "techScore": 28.0, "strengths": [], "risks": ["Dưới MA200"]},
        {"kronosScore": 45.0, "expectedPctFinal": 3.5, "probUpPct": 65.0, "winProbBeforeSl": 15.0, "predLen": 20, "regimeGuard": {"code": "counter_trend_strong", "isCounterTrendBounce": True, "warning": "Ngược xu hướng"}},
        {"available": True, "faScore": 76.0, "valuationCode": "very_cheap", "valuationZone": "Rất rẻ", "pros": ["ROE 24%"], "cons": ["Doanh thu giảm"]},
        {"marketSectorScore": 40.0, "pros": [], "cons": ["Khối ngoại bán"]},
    )
    assert s2["decision"] == "TÍCH SẢN / MUA DẦN"
    assert s2["pillars"]["faAvailable"] is True

    # 3. THEO DÕI
    s3 = synthesize_buy_decision(
        {"minerviniPassed": 4, "techScore": 55.0, "strengths": [], "risks": []},
        {"kronosScore": 52.0, "expectedPctFinal": 0.8, "probUpPct": 50.0, "winProbBeforeSl": 50.0, "predLen": 20, "regimeGuard": {"code": "aligned"}},
        {"available": True, "faScore": 54.0, "valuationCode": "fair", "valuationZone": "Hợp lý", "pros": [], "cons": []},
        {"marketSectorScore": 52.0, "pros": [], "cons": []},
    )
    assert s3["decision"] == "THEO DÕI"

    # 4. TRÁNH
    s4 = synthesize_buy_decision(
        {"minerviniPassed": 1, "techScore": 20.0, "strengths": [], "risks": ["Stage 4"]},
        {"kronosScore": 35.0, "expectedPctFinal": -3.0, "probUpPct": 30.0, "winProbBeforeSl": 20.0, "predLen": 20, "regimeGuard": {"code": "counter_trend_strong"}},
        {"available": True, "faScore": 38.0, "valuationCode": "expensive", "valuationZone": "Đắt", "pros": [], "cons": ["Lỗ"]},
        {"marketSectorScore": 30.0, "pros": [], "cons": ["Thị trường giảm"]},
    )
    assert s4["decision"] == "TRÁNH"
