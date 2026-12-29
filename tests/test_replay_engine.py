from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd

from src.replay_engine import run_historical_replay


def _mock_df(n: int = 160, slope: float = 0.0015, base: float = 40_000.0) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=n, freq="B", tz="Asia/Ho_Chi_Minh")
    closes = np.array([base * ((1.0 + slope) ** i) for i in range(n)], dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes * 0.996,
            "high": closes * 1.008,
            "low": closes * 0.992,
            "close": closes,
            "volume": np.full(n, 1_500_000.0, dtype=float),
        }
    )


def _fake_kronos(hist_df: pd.DataFrame, *, pred_len: int = 10, **kw):
    last_c = float(hist_df["close"].iloc[-1])
    dates = pd.bdate_range(start=pd.Timestamp(hist_df["date"].iloc[-1]).tz_localize(None) + pd.Timedelta(days=1), periods=pred_len)
    d_str = [d.strftime("%Y-%m-%d") for d in dates]
    p50 = [last_c * (1.0 + 0.05 * ((i + 1) / pred_len)) for i in range(pred_len)]
    p10 = [x * 0.94 for x in p50]
    p90 = [x * 1.06 for x in p50]
    return {
        "modelKey": "small",
        "modelLabel": "Kronos-small (24.7M)",
        "device": "cuda:0",
        "nSamples": 8,
        "predLen": pred_len,
        "lookbackUsed": len(hist_df),
        "rawExpectedPctFinal": 5.0,
        "expectedPctFinal": 5.0,
        "probUpPct": 75.0,
        "medianPriceFinal": p50[-1],
        "p10PctFinal": -1.3,
        "p90PctFinal": 11.3,
        "winProbBeforeSl": 70.0,
        "kronosScore": 72.0,
        "verdict": "TĂNG",
        "calibration": {"applied": False},
        "regimeGuard": {"code": "aligned", "isCounterTrendBounce": False, "warning": None},
        "bands": {"dates": d_str, "p10": p10, "p25": p10, "p50": p50, "p75": p90, "p90": p90},
        "horizons": [],
        "predictedBars": [],
    }


def _fake_chronos2(hist_df: pd.DataFrame, *, pred_len: int = 10, **kw):
    last_c = float(hist_df["close"].iloc[-1])
    dates = pd.bdate_range(start=pd.Timestamp(hist_df["date"].iloc[-1]).tz_localize(None) + pd.Timedelta(days=1), periods=pred_len)
    d_str = [d.strftime("%Y-%m-%d") for d in dates]
    p50 = [last_c * (1.0 + 0.03 * ((i + 1) / pred_len)) for i in range(pred_len)]
    return {
        "available": True,
        "modelId": "amazon/chronos-2",
        "modelLabel": "Amazon Chronos-2",
        "device": "cuda",
        "predLen": pred_len,
        "lookbackUsed": len(hist_df),
        "covariatesUsed": ["Khối lượng (log)", "VN-Index"],
        "bands": {"dates": d_str, "p10": p50, "p25": p50, "p50": p50, "p75": p50, "p90": p50},
        "horizons": [],
        "expectedPctFinal": 3.0,
        "probUpPct": 68.0,
        "medianPriceFinal": p50[-1],
        "p10PctFinal": 1.0,
        "p90PctFinal": 5.0,
        "chronosScore": 65.0,
        "verdict": "TĂNG",
    }


def test_replay_strict_zero_lookahead_and_weekend_snap():
    df_orig = _mock_df(140, slope=0.002, base=40_000.0)
    vni = _mock_df(140, slope=0.0005, base=1_200.0)

    # Pick a Saturday in the middle of the dataset -> should snap to Friday
    cutoff_sat = "2026-05-09"

    df_perturbed = df_orig.copy()
    mask_future = pd.to_datetime(df_perturbed["date"]).dt.tz_localize(None).dt.normalize() > pd.Timestamp(cutoff_sat)
    df_perturbed.loc[mask_future, ["open", "high", "low", "close"]] *= 5.0  # +400% future shock

    captured_hist_lens = []

    def _spy_kronos(hist_df, **kw):
        captured_hist_lens.append((len(hist_df), float(hist_df["close"].iloc[-1])))
        return _fake_kronos(hist_df, **kw)

    with (
        patch("src.replay_engine.forecast_single_stock", side_effect=_spy_kronos),
        patch("src.replay_engine.forecast_chronos2_stock", side_effect=_fake_chronos2),
        patch("src.replay_engine.forecast_adaptive_stock", side_effect=lambda h_df, **kw: {"available": True, "bands": {"p50": _fake_kronos(h_df, **kw)["bands"]["p50"]}, "expectedPctFinal": 4.0, "probUpPct": 70.0, "adaptiveScore": 68.0, "wfMaePct": 3.0, "wfDirAccPct": 65.0}),
    ):
        r1 = run_historical_replay("FPT", df_orig, vni, cutoff_date=cutoff_sat, pred_len=10)
        r2 = run_historical_replay("FPT", df_perturbed, vni, cutoff_date=cutoff_sat, pred_len=10)

    assert r1["effectiveCutoffDate"] == "2026-05-08"
    assert r1["cutoffClose"] == r2["cutoffClose"]
    assert r1["structure"]["techScore"] == r2["structure"]["techScore"]
    assert r1["kronos"]["expectedPctFinal"] == r2["kronos"]["expectedPctFinal"]
    assert captured_hist_lens[0] == captured_hist_lens[1]
    assert r1["evaluation"]["kronosDirCorrect"] is True
    assert r1["evaluation"]["bandCoveragePct"] > 50.0


def test_replay_plan_hit_target_and_hit_sl():
    # Uptrend -> hits target1
    df_up = _mock_df(140, slope=0.012, base=30_000.0)
    vni = _mock_df(140, slope=0.001, base=1_200.0)
    cutoff = pd.Timestamp(df_up["date"].iloc[110]).strftime("%Y-%m-%d")

    with (
        patch("src.replay_engine.forecast_single_stock", side_effect=_fake_kronos),
        patch("src.replay_engine.forecast_chronos2_stock", side_effect=_fake_chronos2),
    ):
        res_up = run_historical_replay("FPT", df_up, vni, cutoff_date=cutoff, pred_len=20)
    assert res_up["evaluation"]["planOutcomeCode"] == "hit_target"

    # Sharp drop after cutoff -> hits stop loss
    df_drop = _mock_df(140, slope=0.002, base=40_000.0)
    df_drop.iloc[111:, df_drop.columns.get_loc("low")] *= 0.80
    df_drop.iloc[111:, df_drop.columns.get_loc("close")] *= 0.85
    with (
        patch("src.replay_engine.forecast_single_stock", side_effect=_fake_kronos),
        patch("src.replay_engine.forecast_chronos2_stock", side_effect=_fake_chronos2),
    ):
        res_dn = run_historical_replay("FPT", df_drop, vni, cutoff_date=cutoff, pred_len=20)
    assert res_dn["evaluation"]["planOutcomeCode"] == "hit_sl"
