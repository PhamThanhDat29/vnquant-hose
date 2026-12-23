from __future__ import annotations

import datetime as dt
from unittest.mock import patch

import pandas as pd
import pytest

from src.data_loader import VN_TZ as VN_TZ_STR
from src.market_monitor import (
    VN_TZ,
    aggregate_realtime_market_board,
    compute_session_progress_ratio,
    get_realtime_market_monitor,
)


def test_compute_session_progress_ratio_windows():
    # Morning session 10:15 ICT -> 75 / 255
    r_am, lbl_am = compute_session_progress_ratio(dt.datetime(2026, 12, 23, 10, 15, tzinfo=VN_TZ))
    assert r_am == pytest.approx(75.0 / 255.0, rel=1e-3)
    assert "Phiên sáng" in lbl_am

    # Lunch break 12:00 ICT -> 150 / 255
    r_lunch, lbl_lunch = compute_session_progress_ratio(dt.datetime(2026, 12, 23, 12, 0, tzinfo=VN_TZ))
    assert r_lunch == pytest.approx(150.0 / 255.0, rel=1e-3)
    assert "Nghỉ trưa" in lbl_lunch

    # Afternoon session 14:00 ICT -> 210 / 255
    r_pm, lbl_pm = compute_session_progress_ratio(dt.datetime(2026, 12, 23, 14, 0, tzinfo=VN_TZ))
    assert r_pm == pytest.approx(210.0 / 255.0, rel=1e-3)
    assert "Phiên chiều" in lbl_pm

    # After close 15:30 ICT -> 1.0
    r_close, lbl_close = compute_session_progress_ratio(dt.datetime(2026, 12, 23, 15, 30, tzinfo=VN_TZ))
    assert r_close == 1.0
    assert "Đóng cửa" in lbl_close


def test_aggregate_realtime_market_board_math():
    idx_payload = {
        "indexValue": 1614.15,
        "prevIndexValue": 1619.59,
        "change": -5.44,
        "changePercent": -0.34,
        "chartOpen": 1618.0,
        "chartHigh": 1621.0,
        "chartLow": 1609.0,
        "advances": 2,
        "nochanges": 1,
        "declines": 2,
        "ceiling": 1,
        "floor": 1,
        "totalValue": 1_200e9,
        "totalValuePT": 178e9,
        "allValue": 1_378e9,
        "totalQtty": 50_000_000,
    }
    board_rows = [
        # Advancing + ceiling (Bank)
        {
            "stockSymbol": "VCB",
            "stockType": "s",
            "priorClosePrice": 60_000,
            "matchedPrice": 64_200,
            "ceiling": 64_200,
            "floor": 55_800,
            "nmTotalTradedQty": 2_000_000,
            "nmTotalTradedValue": 300e9,
            "buyForeignValue": 80e9,
            "sellForeignValue": 20e9,
            "stockBUVol": 1_400_000,
            "stockSDVol": 600_000,
        },
        # Advancing (Food)
        {
            "stockSymbol": "VNM",
            "stockType": "s",
            "priorClosePrice": 60_000,
            "matchedPrice": 61_200,
            "ceiling": 64_200,
            "floor": 55_800,
            "nmTotalTradedQty": 1_000_000,
            "nmTotalTradedValue": 100e9,
            "buyForeignValue": 15e9,
            "sellForeignValue": 10e9,
            "stockBUVol": 600_000,
            "stockSDVol": 400_000,
        },
        # Unchanged (Bank)
        {
            "stockSymbol": "TCB",
            "stockType": "s",
            "priorClosePrice": 25_000,
            "matchedPrice": 25_000,
            "ceiling": 26_750,
            "floor": 23_250,
            "nmTotalTradedQty": 1_500_000,
            "nmTotalTradedValue": 200e9,
            "buyForeignValue": 20e9,
            "sellForeignValue": 20e9,
            "stockBUVol": 750_000,
            "stockSDVol": 750_000,
        },
        # Declining + floor (Real Estate)
        {
            "stockSymbol": "VHM",
            "stockType": "s",
            "priorClosePrice": 40_000,
            "matchedPrice": 37_200,
            "ceiling": 42_800,
            "floor": 37_200,
            "nmTotalTradedQty": 3_000_000,
            "nmTotalTradedValue": 400e9,
            "buyForeignValue": 10e9,
            "sellForeignValue": 90e9,
            "stockBUVol": 800_000,
            "stockSDVol": 2_200_000,
        },
        # Declining (Brokerage)
        {
            "stockSymbol": "SSI",
            "stockType": "s",
            "priorClosePrice": 30_000,
            "matchedPrice": 29_100,
            "ceiling": 32_100,
            "floor": 27_900,
            "nmTotalTradedQty": 3_000_000,
            "nmTotalTradedValue": 200e9,
            "buyForeignValue": 5e9,
            "sellForeignValue": 25e9,
            "stockBUVol": 900_000,
            "stockSDVol": 2_100_000,
        },
        # Covered warrant should be ignored
        {
            "stockSymbol": "CFPT2601",
            "stockType": "cw",
            "priorClosePrice": 2_000,
            "matchedPrice": 2_200,
            "nmTotalTradedQty": 500_000,
            "nmTotalTradedValue": 1e9,
        },
    ]
    sector_map = {
        "VCB": "Ngân hàng",
        "TCB": "Ngân hàng",
        "VNM": "Thực phẩm & đồ uống",
        "VHM": "Bất động sản",
        "SSI": "DV tài chính",
    }
    now_lunch = dt.datetime(2026, 12, 23, 12, 0, tzinfo=VN_TZ)
    res = aggregate_realtime_market_board(
        index_key="VNINDEX",
        index_payload=idx_payload,
        board_rows=board_rows,
        sector_map=sector_map,
        avg20_bn=8_000.0,
        now_vn=now_lunch,
    )

    assert res["index"]["value"] == 1614.15
    assert res["breadth"]["activeCount"] == 5
    assert res["breadth"]["ceiling"] == 1
    assert res["breadth"]["floor"] == 1

    mf = res["moneyFlow"]
    assert mf["advValueBn"] == pytest.approx(400.0, abs=0.1)
    assert mf["unchValueBn"] == pytest.approx(200.0, abs=0.1)
    assert mf["decValueBn"] == pytest.approx(600.0, abs=0.1)
    # TRIN = (2/2) / (3M / 6M) = 2.0
    assert mf["trin"] == pytest.approx(2.0, abs=0.01)
    assert mf["trinTone"] == "bearish"

    liq = res["liquidity"]
    assert liq["matchedBn"] == pytest.approx(1200.0, abs=0.1)
    assert liq["putThroughBn"] == pytest.approx(178.0, abs=0.1)
    assert liq["projectedBn"] == pytest.approx(1200.0 / (150.0 / 255.0), rel=1e-2)

    # Ngân hàng has 300 + 200 = 500 tỷ -> rank #1
    assert res["sectorFlow"][0]["sector"] == "Ngân hàng"
    assert res["sectorFlow"][0]["valueBn"] == pytest.approx(500.0, abs=0.1)
    assert res["foreign"]["topBuy"][0]["symbol"] == "VCB"
    assert res["foreign"]["topSell"][0]["symbol"] == "VHM"


def test_get_realtime_market_monitor_end_to_end_mocked(tmp_path):
    dates = pd.date_range("2026-06-01", periods=60, freq="B", tz=VN_TZ_STR)
    df = pd.DataFrame(
        {
            "date": dates,
            "open": [1580.0 + i * 0.5 for i in range(60)],
            "high": [1590.0 + i * 0.5 for i in range(60)],
            "low": [1570.0 + i * 0.5 for i in range(60)],
            "close": [1585.0 + i * 0.5 for i in range(60)],
            "volume": [400_000_000.0] * 60,
        }
    )
    fake_idx = {"indexValue": 1614.15, "prevIndexValue": 1619.59, "change": -5.44, "changePercent": -0.34}
    fake_macro = {
        "news": {
            "items": [
                {
                    "title": "VN-Index giằng co vùng 1,610",
                    "source": "CafeF",
                    "link": "https://cafef.vn",
                    "sentiment": "Trung tính",
                }
            ]
        },
        "govPolicy": {
            "items": [
                {
                    "title": "NHNN điều hành tỷ giá ổn định",
                    "source": "Chính phủ VN",
                    "link": "https://baochinhphu.vn",
                    "sentiment": "Tích cực",
                }
            ]
        },
    }

    with (
        patch("src.market_monitor._fetch_ssi_index", return_value=fake_idx),
        patch("src.market_monitor._fetch_ssi_board", return_value=[]),
        patch("src.market_monitor.fetch_icb_sector_map", return_value={}),
        patch("src.market_monitor.fetch_avg20_liquidity_bn", return_value=8970.0),
        patch("src.market_monitor.get_macro_market_snapshot", return_value=fake_macro),
        patch("src.market_monitor.load_data", return_value=df),
    ):
        res = get_realtime_market_monitor(
            index_key="VNINDEX", resolution="D", cache_dir=tmp_path, force_refresh=True
        )

    assert res["indexKey"] == "VNINDEX"
    assert len(res["chart"]["bars"]) >= 60
    assert len(res["chart"]["ema20"]) == len(res["chart"]["bars"])
    assert res["chart"]["supportZone"] is not None
    assert len(res["articles"]) == 2
