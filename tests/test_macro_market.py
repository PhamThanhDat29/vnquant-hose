from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.data_loader import VN_TZ
from src.engine import BacktestConfig
from src.macro_market import (
    aggregate_ssi_vn100_payload,
    aggregate_vps_vn100_payload,
    compute_macro_regime,
    compute_symbol_macro_adjustment,
    get_symbol_sector_info,
    parse_fred_csv,
    parse_rss_headlines,
    parse_vcb_usd_xml,
    parse_yahoo_chart_payload,
)
from src.recommender import recommend_top_stocks


def test_parsers_vcb_yahoo_ssi_and_rss():
    """Verify exact parsing for Vietcombank XML, Yahoo Finance JSON, SSI VN100 & RSS news."""
    xml_vcb = """<?xml version="1.0" encoding="utf-8"?>
    <ExrateList>
      <DateTime>12/9/2026 4:35:17 PM</DateTime>
      <Exrate CurrencyCode="USD" CurrencyName="US DOLLAR" Buy="25,730.00" Transfer="25,760.00" Sell="26,140.00" />
    </ExrateList>"""
    fx = parse_vcb_usd_xml(xml_vcb)
    assert fx is not None
    assert fx["buy"] == 25730.0
    assert fx["sell"] == 26140.0
    assert fx["updatedAt"] == "12/9/2026 4:35:17 PM"

    yf_payload = {
        "chart": {
            "result": [
                {
                    "meta": {"regularMarketPrice": 104.5, "chartPreviousClose": 100.0},
                    "indicators": {"quote": [{"close": [100.0, 102.0, 103.5, 104.5]}]},
                }
            ]
        }
    }
    yf = parse_yahoo_chart_payload(yf_payload, "DX-Y.NYB", "dxy", "Chỉ số USD (DXY)", "điểm")
    assert yf is not None
    assert yf["price"] == 104.5
    assert yf["chg20dPct"] == pytest.approx(4.5, abs=0.05)

    ssi_items = [
        {
            "stockSymbol": "FPT",
            "priorClosePrice": 50000,
            "matchedPrice": 52000,
            "ceiling": 53500,
            "floor": 46500,
            "nmTotalTradedValue": 300_000_000_000,
            "buyForeignValue": 40_000_000_000,
            "sellForeignValue": 10_000_000_000,
        },
        {
            "stockSymbol": "HPG",
            "priorClosePrice": 20000,
            "matchedPrice": 19500,
            "ceiling": 21400,
            "floor": 18600,
            "nmTotalTradedValue": 200_000_000_000,
            "buyForeignValue": 5_000_000_000,
            "sellForeignValue": 25_000_000_000,
        },
    ]
    mkt = aggregate_ssi_vn100_payload(ssi_items)
    assert mkt["source"] == "SSI iBoard"
    assert mkt["advancers"] == 1
    assert mkt["decliners"] == 1
    assert mkt["breadthPct"] == 50.0
    assert mkt["foreignNetBn"] == pytest.approx(10.0, abs=0.1)
    assert mkt["topForeignBuy"][0]["symbol"] == "FPT"
    assert mkt["topForeignSell"][0]["symbol"] == "HPG"

    vps_items = [
        {
            "sym": "FPT",
            "r": 47.85,
            "lastPrice": 47.4,
            "c": 51.1,
            "f": 44.55,
            "changePc": "-0.94",
            "avePrice": "47.08",
            "lot": 1080750,
            "fBValue": "1.742316165E8",
            "fSValue": "7.31713105E7",
            "fBVol": "369775",
            "fSVolume": "155207",
        }
    ]
    vps_mkt = aggregate_vps_vn100_payload(vps_items)
    assert vps_mkt["source"] == "VPS Live"
    assert vps_mkt["decliners"] == 1
    assert vps_mkt["foreignBuyBn"] == pytest.approx(174.2, abs=0.1)
    assert vps_mkt["foreignSellBn"] == pytest.approx(73.2, abs=0.1)
    assert vps_mkt["foreignNetBn"] == pytest.approx(101.1, abs=0.1)
    assert vps_mkt["totalValueBn"] == pytest.approx(508.8, abs=0.2)

    rss_xml = """<rss version="2.0"><channel>
      <item><title>VN-Index bứt phá tăng mạnh nhờ khối ngoại mua ròng kỷ lục</title><link>https://example.com/1</link></item>
      <item><title>Áp lực tỷ giá tăng khiến thị trường thận trọng</title><link>https://example.com/2</link></item>
    </channel></rss>"""
    news = parse_rss_headlines(rss_xml, "CafeF", limit=5)
    assert len(news) == 2
    assert news[0]["sentiment"] == "Tích cực"
    assert news[1]["sentiment"] == "Thận trọng"

    atom_bom = """\ufeff<?xml version='1.0' encoding='UTF-8'?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>Fed signals rate cut easing outlook</title>
        <link href="https://www.federalreserve.gov/1" />
        <updated>2026-12-09T12:00:00Z</updated>
      </entry>
    </feed>"""
    atom_news = parse_rss_headlines(atom_bom, "BLS CPI", limit=3)
    assert len(atom_news) == 1
    assert atom_news[0]["link"] == "https://www.federalreserve.gov/1"
    assert atom_news[0]["sentiment"] == "Tích cực"

    fred_csv = "observation_date,FEDFUNDS\n2026-10-01,3.88\n2026-11-01,.\n2026-12-01,3.63\n"
    fred_rows = parse_fred_csv(fred_csv)
    assert fred_rows == [("2026-10-01", 3.88), ("2026-12-01", 3.63)]


def test_regime_classification_and_recommender_macro_cap():
    """Verify bullish/neutral/defensive regime scoring and NAV capping in recommend_top_stocks."""
    bull = compute_macro_regime(
        {"close": 1300.0, "dayChgPct": 1.1, "aboveSma20": True, "aboveSma50": True},
        {"advancers": 78, "decliners": 18, "breadthPct": 81.2, "foreignNetBn": 350.0},
        {
            "dxy": {"price": 100.5, "chg20dPct": -2.2},
            "us10y": {"price": 3.9, "chg20dPct": -3.0},
            "sp500": {"price": 7300.0, "chg20dPct": 3.2},
            "usdvnd_fx": {"price": 25400.0, "chg20dPct": -0.5},
        },
        {"sentimentScore": 60.0},
        {"sell": 25500.0},
    )
    assert bull["code"] == "bullish"
    assert bull["recommendedMaxNavPct"] == 90

    defensive_snap = {
        "vnindex": {"close": 1150.0, "dayChgPct": -1.5, "aboveSma20": False, "aboveSma50": False},
        "market": {
            "advancers": 15,
            "decliners": 80,
            "breadthPct": 15.8,
            "foreignNetBn": -450.0,
            "perSymbol": {
                "FPT": {"netForeignBn": 25.0},
                "VHM": {"netForeignBn": -30.0},
            },
        },
        "vcbFx": {"sell": 26200.0},
        "macro": {
            "dxy": {"price": 107.0, "chg20dPct": 3.1},
            "us10y": {"price": 5.05, "chg20dPct": 6.0},
            "sp500": {"price": 6800.0, "chg20dPct": -4.0},
            "usdvnd_fx": {"price": 26100.0, "chg20dPct": 2.0},
        },
        "news": {"sentimentScore": -65.0},
    }
    defensive_snap["regime"] = compute_macro_regime(
        defensive_snap["vnindex"],
        defensive_snap["market"],
        defensive_snap["macro"],
        defensive_snap["news"],
        defensive_snap["vcbFx"],
    )
    assert defensive_snap["regime"]["code"] == "defensive"
    assert defensive_snap["regime"]["recommendedMaxNavPct"] == 50

    adj_fpt, note_fpt, fnet_fpt = compute_symbol_macro_adjustment("FPT", defensive_snap)
    adj_vhm, _, fnet_vhm = compute_symbol_macro_adjustment("VHM", defensive_snap)
    assert adj_fpt > 0 and fnet_fpt == 25.0 and "Khối ngoại" in note_fpt
    assert adj_vhm < 0 and fnet_vhm == -30.0

    # Global peer sector & copper/steel enrichment
    hpg_sec = get_symbol_sector_info("HPG")
    assert hpg_sec["globalPeerKey"] == "slx"
    snap_with_peer = {
        **defensive_snap,
        "globalSectors": {"slx": {"symbol": "SLX", "label": "Thép Toàn cầu", "price": 95.0, "chg20dPct": 5.2}},
        "commodities": {"copper": {"label": "Đồng", "price": 5.6, "chg20dPct": 4.5}},
    }
    adj_hpg, note_hpg, _ = compute_symbol_macro_adjustment("HPG", snap_with_peer)
    assert adj_hpg >= 2.5 and "SLX" in note_hpg

    # Verify defensive macro regime caps totalAllocatedNavPct <= 50% in recommend_top_stocks
    n = 360
    dates = pd.date_range("2025-04-01", periods=n, freq="B", tz=VN_TZ)
    dfs = {}
    for seed, sym in enumerate(("FPT", "HPG", "VCB", "MWG", "SSI", "GAS", "VHM"), start=1):
        rng = np.random.default_rng(seed * 17)
        px = 40_000.0
        closes = []
        for i in range(n):
            px = max(1_000.0, px * (1.0 + float(rng.normal(0.0005, 0.015)) + 0.003 * math.sin(i / 10.0)))
            closes.append(round(px, 2))
        dfs[sym] = pd.DataFrame(
            {
                "date": dates,
                "open": [c * 0.996 for c in closes],
                "high": [c * 1.015 for c in closes],
                "low": [c * 0.985 for c in closes],
                "close": closes,
                "volume": [1_500_000.0] * n,
            }
        )

    rec = recommend_top_stocks(
        horizon="short",
        top_k=5,
        config=BacktestConfig(initial_capital=100_000_000.0),
        preloaded_dfs=dfs,
        macro_snapshot=defensive_snap,
    )
    assert rec["macroRegime"]["code"] == "defensive"
    assert rec["totalAllocatedNavPct"] <= 50
    fpt_item = next((r for r in rec["recommendations"] if r["symbol"] == "FPT"), None)
    if fpt_item:
        assert fpt_item["foreignNetBn"] == 25.0
