from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.market_sector_analysis import (
    classify_rrg_quadrant,
    classify_valuation,
    compute_vnindex_ta,
    get_market_and_sectors_analysis,
)


def _mock_vnindex_df(n: int = 240) -> pd.DataFrame:
    dates = pd.date_range("2025-11-01", periods=n, freq="B", tz="Asia/Ho_Chi_Minh")
    closes = [1500.0 + i * 0.6 + math.sin(i / 6.0) * 18.0 for i in range(n)]
    arr = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": arr - 3.0,
            "high": arr + 8.0,
            "low": arr - 8.0,
            "close": arr,
            "volume": np.full(n, 600_000_000.0, dtype=float),
        }
    )


def test_classify_valuation_zones():
    cheap = classify_valuation(pe=9.5, pe_5y=13.5, pb=1.5, pb_5y=1.9, roe_pct=17.0, div_yield_pct=2.5)
    assert cheap["zoneCode"] in {"very_cheap", "cheap"}
    assert cheap["peDiscountPct"] < -20.0
    assert cheap["faScore"] > 65.0

    exp = classify_valuation(pe=22.0, pe_5y=14.0, pb=3.2, pb_5y=2.0, roe_pct=8.0, div_yield_pct=0.5)
    assert exp["zoneCode"] == "expensive"
    assert exp["faScore"] < cheap["faScore"]


def test_classify_rrg_quadrants():
    assert classify_rrg_quadrant(101.5, 100.8)["code"] == "leading"
    assert classify_rrg_quadrant(101.5, 99.2)["code"] == "weakening"
    assert classify_rrg_quadrant(98.5, 100.8)["code"] == "improving"
    assert classify_rrg_quadrant(98.5, 99.2)["code"] == "lagging"


def test_compute_vnindex_ta_indicators():
    df = _mock_vnindex_df(240)
    ta = compute_vnindex_ta(df)
    assert 0.0 <= ta["rsi14"] <= 100.0
    assert ta["support1"] < ta["resistance1"]
    assert ta["adx14"] >= 0.0
    assert len(ta["history"]["dates"]) == 180
    assert len(ta["signals"]) >= 3


def test_get_market_and_sectors_analysis_mocked(tmp_path):
    fake_fa = {
        "VNINDEX": {
            "PRICE_TO_EARNINGS": 9.8,
            "PRICE_TO_EARNINGS_AVG_CR_5Y": 13.6,
            "PRICE_TO_BOOK": 1.65,
            "PRICE_TO_BOOK_AVG_CR_5Y": 1.88,
            "ROAE_TR_AVG5Q": 0.173,
            "ROAA_TR_AVG5Q": 0.027,
            "DIVIDEND_YIELD": 0.023,
            "MARKETCAP": 8_000e12,
            "OVER_MA50D_PCT_CR": 0.22,
            "OVER_MA200D_PCT_CR": 0.20,
        },
        "8300": {
            "PRICE_TO_EARNINGS": 7.0,
            "PRICE_TO_EARNINGS_AVG_CR_5Y": 9.5,
            "PRICE_TO_BOOK": 1.14,
            "PRICE_TO_BOOK_AVG_CR_5Y": 1.58,
            "DIVIDEND_YIELD": 0.027,
            "MARKETCAP": 2_274e12,
        },
        "8600": {
            "PRICE_TO_EARNINGS": 14.9,
            "PRICE_TO_EARNINGS_AVG_CR_5Y": 19.4,
            "PRICE_TO_BOOK": 2.87,
            "PRICE_TO_BOOK_AVG_CR_5Y": 2.03,
            "DIVIDEND_YIELD": 0.013,
            "MARKETCAP": 2_711e12,
        },
    }
    fake_ta = {
        "8300": {"DAILY_JDK_RS_CR": 101.6, "DAILY_JDK_RS_MOMENTUM_CR": 100.3, "PRICE_CHG_PCT_CR_1M": -0.007},
        "8600": {"DAILY_JDK_RS_CR": 99.1, "DAILY_JDK_RS_MOMENTUM_CR": 98.8, "PRICE_CHG_PCT_CR_1M": -0.02},
    }
    fake_mkt = {
        "date": "2026-12-28",
        "breadth": {"advances": 96, "declines": 328, "noChange": 57, "ceiling": 12, "floor": 70},
        "liquidity": {"matchedBn": 10405.0, "putThroughBn": 3397.0, "totalBn": 13802.0, "avg20Bn": 9800.0, "vsAvg20Pct": 6.2},
    }

    with (
        patch("src.market_sector_analysis._fetch_ratios_batch", side_effect=[fake_fa, fake_ta]),
        patch("src.market_sector_analysis._fetch_sector_members", return_value={"8300": ["VCB", "CTG", "TCB"]}),
        patch("src.market_sector_analysis._fetch_vnindex_market_prices", return_value=fake_mkt),
        patch("src.market_sector_analysis.load_latest_ohlcv", return_value=_mock_vnindex_df(240)),
    ):
        res = get_market_and_sectors_analysis(cache_dir=tmp_path, include_kronos=False, force_refresh=True)

    assert res["vnindex"]["fa"]["valuationZone"] in {"Rất rẻ", "Hấp dẫn"}
    assert len(res["sectors"]) == 2
    assert res["sectors"][0]["code"] == "8300"
    assert res["sectors"][0]["rrg"]["code"] == "leading"
    assert res["sectors"][0]["topTickers"] == ["VCB", "CTG", "TCB"]
