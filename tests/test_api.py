from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pandas as pd

import server


def _mock_df(n: int = 260, slope: float = 0.0018, base: float = 30_000.0) -> pd.DataFrame:
    dates = pd.date_range("2025-11-01", periods=n, freq="B", tz="Asia/Ho_Chi_Minh")
    closes = [base * ((1.0 + slope) ** i) * (1.0 + 0.004 * math.sin(i / 7.0)) for i in range(n)]
    arr = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": arr * 0.995,
            "high": arr * 1.01,
            "low": arr * 0.99,
            "close": arr,
            "volume": np.full(n, 2_000_000.0, dtype=float),
        }
    )


def test_api_analyze_and_leaders_mocked():
    df_fpt = _mock_df(260, slope=0.0020, base=40_000.0)
    df_vcb = _mock_df(260, slope=0.0010, base=60_000.0)
    df_idx = _mock_df(260, slope=0.0005, base=1_200.0)

    fake_kronos_single = {
        "modelKey": "small",
        "modelLabel": "Kronos-small (24.7M)",
        "device": "cuda:0",
        "nSamples": 8,
        "predLen": 20,
        "lookbackUsed": 256,
        "elapsedMs": 120,
        "predictedBars": [
            {"date": "2026-12-29", "open": 68000, "high": 69000, "low": 67500, "close": 68500, "volume": 1500000}
        ],
        "bands": {"dates": ["2026-12-29"], "p10": [66000], "p25": [67000], "p50": [68500], "p75": [70000], "p90": [72000]},
        "horizons": [{"horizon": 20, "date": "2026-12-29", "medianPrice": 68500, "expectedPct": 4.2, "p10Pct": -1.5, "p90Pct": 9.8, "probUpPct": 75.0}],
        "expectedPctFinal": 4.2,
        "probUpPct": 75.0,
        "medianPriceFinal": 68500,
        "p10PctFinal": -1.5,
        "p90PctFinal": 9.8,
        "winProbBeforeSl": 75.0,
        "kronosScore": 72.5,
        "verdict": "TĂNG",
    }

    fake_ctx = {
        "profile": {"code": "FPT", "companyName": "CTCP FPT", "shortName": "FPT", "floor": "HOSE", "indexCode": "VN30", "listedDate": "2006-12-13"},
        "fundamental": {"available": True, "faScore": 74.0, "faVerdict": "Nền tảng Rất Tốt", "valuationZone": "Rất rẻ", "valuationCode": "very_cheap", "pros": ["ROE cao"], "cons": []},
        "marketSector": {"marketSectorScore": 65.0, "marketVerdict": "Trung tính", "sector": {"name": "Công nghệ", "peers": ["CMG"]}, "market": {"regimeLabel": "Tăng giá"}, "foreign": {"available": False}, "pros": [], "cons": []},
        "news": [{"date": "2026-12-20", "title": "FPT ký hợp đồng mới", "source": "HOSE", "url": "https://example.com"}],
    }

    fake_chronos2 = {
        "available": True,
        "modelId": "amazon/chronos-2",
        "modelLabel": "Amazon Chronos-2",
        "device": "cuda",
        "predLen": 20,
        "lookbackUsed": 90,
        "covariatesUsed": ["Khối lượng (log)", "VN-Index"],
        "bands": {"dates": ["2026-12-29"], "p10": [66500], "p25": [67200], "p50": [68200], "p75": [69500], "p90": [71000]},
        "horizons": [{"horizon": 20, "date": "2026-12-29", "medianPrice": 68200, "expectedPct": 3.5, "p10Pct": -1.0, "p90Pct": 8.0, "probUpPct": 70.0}],
        "expectedPctFinal": 3.5,
        "probUpPct": 70.0,
        "medianPriceFinal": 68200,
        "p10PctFinal": -1.0,
        "p90PctFinal": 8.0,
        "chronosScore": 69.0,
        "verdict": "TĂNG",
        "elapsedMs": 150,
    }

    with (
        patch("server.load_latest_ohlcv", side_effect=lambda sym, **kw: df_idx if sym == "VNINDEX" else df_fpt),
        patch("server.forecast_single_stock", return_value=fake_kronos_single) as mock_fcast,
        patch("server.get_stock_fundamental_and_market_context", return_value=fake_ctx),
        patch("server.forecast_chronos2_stock", return_value=fake_chronos2),
        patch("server.forecast_adaptive_stock", return_value={"available": True, "expectedPctFinal": 3.2, "probUpPct": 66.0, "adaptiveScore": 64.0, "wfMaePct": 3.1, "wfDirAccPct": 62.0, "bands": {"dates": ["2026-12-29"], "p50": [68100]}}),
        patch("server.optimize_best_indicator_for_stock", return_value={"available": True, "barsEvaluated": 260, "best": {"name": "Supertrend(14,3.0)", "currentSignal": "ĐANG GIỮ", "totalReturnPct": 22.5}, "top3": []}),
    ):
        res_single = server.api_analyze_symbol("FPT", pred_len=20, samples=8, lookback=90, model="small")
        assert res_single["symbol"] == "FPT"
        assert res_single["decision"] in {"MUA", "TÍCH SẢN / MUA DẦN", "THEO DÕI", "TRÁNH"}
        assert res_single["fundamental"]["available"] is True
        assert res_single["chronos2"]["available"] is True
        assert res_single["adaptive"]["available"] is True
        assert res_single["bestIndicator"]["available"] is True
        assert res_single["aiConsensus"]["twoAiActive"] is True
        assert res_single["pillars"]["faScore"] == 74.0
        assert res_single["twoTrackAdvice"]["shortTermGrowth"]
        assert len(res_single["buyReasons"]) >= 1
        assert len(res_single["riskReasons"]) >= 1
        assert len(res_single["structure"]["checklist"]) == 8
        assert len(res_single["history"]["dates"]) == 180
        assert mock_fcast.call_args.kwargs["lookback"] == 90

    fake_batch = {
        "FPT": {
            "expectedPct": 4.5,
            "probUpPct": 70.0,
            "medianPrice": 68500,
            "p10Pct": -1.0,
            "p90Pct": 10.0,
            "kronosScore": 74.0,
            "verdict": "TĂNG",
            "horizons": [],
        },
        "VCB": {
            "expectedPct": 1.8,
            "probUpPct": 58.0,
            "medianPrice": 79000,
            "p10Pct": -2.0,
            "p90Pct": 6.0,
            "kronosScore": 58.0,
            "verdict": "TĂNG",
            "horizons": [],
        },
    }

    with (
        patch("server._load_vn100_data", return_value=(df_idx, {"FPT": df_fpt, "VCB": df_vcb})),
        patch("server.score_candidates_batch", return_value=fake_batch),
    ):
        res_leaders = server.api_leaders(top_k=5, strict=True, pred_len=20, lookback=60, model="small", force_refresh=True)
        assert res_leaders["universeCount"] == 2
        assert res_leaders["lookback"] == 60
        assert res_leaders["leaders"][0]["symbol"] == "FPT"
        assert res_leaders["leaders"][0]["qualified"] is True


def test_api_market_overview_forwards_lookback():
    with patch("server.get_market_and_sectors_analysis", return_value={"kronosLookback": 120}) as mock_mkt:
        out = server.api_market_overview(include_kronos=True, model="small", lookback=120, force_refresh=False)
        assert out["kronosLookback"] == 120
        assert mock_mkt.call_args.kwargs["lookback"] == 120


def test_api_replay_symbol_forwards_params():
    df_fpt = _mock_df(150, slope=0.001, base=40_000.0)
    df_idx = _mock_df(150, slope=0.0005, base=1_200.0)
    with (
        patch("server.load_latest_ohlcv", side_effect=lambda sym, **kw: df_idx if sym == "VNINDEX" else df_fpt),
        patch("server.run_historical_replay", return_value={"symbol": "FPT", "effectiveCutoffDate": "2026-04-01"}) as mock_rp,
    ):
        out = server.api_replay_symbol("FPT", cutoff_date="2026-04-01", pred_len=15, lookback=90, samples=8, model="small")
        assert out["symbol"] == "FPT"
        assert mock_rp.call_args.kwargs["cutoff_date"] == "2026-04-01"
        assert mock_rp.call_args.kwargs["pred_len"] == 15


def test_api_learning_status_returns_scheduler_and_ledger():
    out = server.api_learning_status(limit=10)
    assert "scheduler" in out
    assert "ledger" in out
    assert "dailySchedule" in out["scheduler"]
    assert "totalLogged" in out["ledger"]
