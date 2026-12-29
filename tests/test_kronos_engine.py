from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.kronos_engine import (
    _clamp_hose_daily_limits,
    _summarize_trajectories,
    forecast_single_stock,
    future_hose_timestamps,
    get_kronos_status,
)


def _sample_df(n: int = 120, slope: float = 80.0, start_px: float = 45_000.0) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=n, freq="B", tz="Asia/Ho_Chi_Minh")
    closes = np.array([max(10_000.0, start_px + i * slope) for i in range(n)], dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes - 150.0,
            "high": closes + 300.0,
            "low": closes - 300.0,
            "close": closes,
            "volume": np.full(n, 1_500_000.0, dtype=float),
        }
    )


def test_future_hose_timestamps_skips_weekends():
    friday = pd.Timestamp("2026-12-25")
    ts = future_hose_timestamps(friday, 5)
    assert len(ts) == 5
    assert all(d.weekday() < 5 for d in ts)
    assert ts.iloc[0] == pd.Timestamp("2026-12-28")


def test_summarize_trajectories_bands_and_win_prob():
    y_ts = future_hose_timestamps(pd.Timestamp("2026-12-25"), 10)
    last_close = 50_000.0

    # 8 bullish paths hitting target 54_000, 2 bearish hitting stop 47_000
    pred_dfs = []
    for s in range(10):
        mult = 1.01 if s < 8 else 0.99
        closes = [last_close * (mult ** (t + 1)) for t in range(10)]
        pred_dfs.append(
            pd.DataFrame(
                {
                    "open": closes,
                    "high": [c * 1.005 for c in closes],
                    "low": [c * 0.995 for c in closes],
                    "close": closes,
                    "volume": [1_000_000.0] * 10,
                },
                index=y_ts,
            )
        )

    res = _summarize_trajectories(
        pred_dfs,
        last_close=last_close,
        y_ts=y_ts,
        stop_loss=47_000.0,
        target_price=54_000.0,
    )
    assert len(res["predictedBars"]) == 10
    assert res["probUpPct"] == 80.0
    assert res["winProbBeforeSl"] == 80.0
    assert res["verdict"] in {"TĂNG MẠNH", "TĂNG"}
    assert res["bands"]["p10"][-1] <= res["bands"]["p50"][-1] <= res["bands"]["p90"][-1]


def test_forecast_single_stock_mocked_predictor():
    df = _sample_df(120)
    y_ts = future_hose_timestamps(pd.Timestamp("2026-06-18"), 10)
    fake_pred_df = pd.DataFrame(
        {
            "open": [55_000.0 + i * 100.0 for i in range(10)],
            "high": [55_400.0 + i * 100.0 for i in range(10)],
            "low": [54_800.0 + i * 100.0 for i in range(10)],
            "close": [55_200.0 + i * 100.0 for i in range(10)],
            "volume": [1_200_000.0] * 10,
        },
        index=y_ts,
    )
    mock_pred = MagicMock()
    mock_pred.max_context = 512
    mock_pred.device = "cuda:0"
    mock_pred.predict_batch.return_value = [fake_pred_df] * 6

    with patch("src.kronos_engine.get_predictor", return_value=mock_pred):
        out = forecast_single_stock(df, pred_len=10, n_samples=6, model_key="small")

    assert out["device"] == "cuda:0"
    assert out["nSamples"] == 6
    assert len(out["predictedBars"]) == 10
    assert out["expectedPctFinal"] > 0


def test_kronos_cuda_status_check():
    st = get_kronos_status()
    assert st["available"] is True
    assert st["torchVersion"]


def test_clamp_hose_daily_limits_enforced():
    last_close = 50_000.0
    opens = np.array([[50_000.0, 62_000.0]])
    highs = np.array([[65_000.0, 66_000.0]])
    lows = np.array([[40_000.0, 40_000.0]])
    closes = np.array([[60_000.0, 65_000.0]])

    o, h, l, c = _clamp_hose_daily_limits(opens, highs, lows, closes, last_close=last_close, daily_limit=0.07)
    assert c[0, 0] <= last_close * 1.07 + 1e-6
    assert h[0, 0] <= last_close * 1.07 + 1e-6
    assert l[0, 0] >= last_close * 0.93 - 1e-6
    assert c[0, 1] <= c[0, 0] * 1.07 + 1e-6


def test_walk_forward_calibration_reduces_optimistic_bias():
    # Flat/slightly down recent stock where mock model always predicts +12% over 10 sessions
    df = _sample_df(120, slope=-20.0, start_px=50_000.0)

    def _fake_predict_batch(df_list, x_timestamp_list, y_timestamp_list, pred_len, **kw):
        out = []
        for x_df, y_ts in zip(df_list, y_timestamp_list):
            base = float(x_df["close"].iloc[-1])
            closes = [base * (1.0 + 0.12 * ((i + 1) / pred_len)) for i in range(pred_len)]
            out.append(
                pd.DataFrame(
                    {
                        "open": closes,
                        "high": [c * 1.005 for c in closes],
                        "low": [c * 0.995 for c in closes],
                        "close": closes,
                        "volume": [1_000_000.0] * pred_len,
                    },
                    index=y_ts,
                )
            )
        return out

    mock_pred = MagicMock()
    mock_pred.max_context = 512
    mock_pred.device = "cuda:0"
    mock_pred.predict_batch.side_effect = _fake_predict_batch

    with patch("src.kronos_engine.get_predictor", return_value=mock_pred):
        out = forecast_single_stock(df, pred_len=10, n_samples=6, lookback=60, model_key="small")

    assert out["lookbackUsed"] == 60
    assert out["temperature"] == 0.65
    assert out["calibration"]["applied"] is True
    assert out["calibration"]["measuredBiasPct"] > 8.0
    assert out["calibration"]["appliedCorrectionPct"] > 5.0
    assert out["expectedPctFinal"] < out["rawExpectedPctFinal"]


def test_regime_cap_discounts_counter_trend_bounce():
    # Strong downtrend below MA50 and MA200
    df = _sample_df(220, slope=-120.0, start_px=80_000.0)

    def _fake_predict_batch(df_list, x_timestamp_list, y_timestamp_list, pred_len, **kw):
        out = []
        for x_df, y_ts in zip(df_list, y_timestamp_list):
            base = float(x_df["close"].iloc[-1])
            closes = [base * (1.0 + 0.15 * ((i + 1) / pred_len)) for i in range(pred_len)]
            out.append(
                pd.DataFrame(
                    {
                        "open": closes,
                        "high": [c * 1.005 for c in closes],
                        "low": [c * 0.995 for c in closes],
                        "close": closes,
                        "volume": [1_000_000.0] * pred_len,
                    },
                    index=y_ts,
                )
            )
        return out

    mock_pred = MagicMock()
    mock_pred.max_context = 512
    mock_pred.device = "cuda:0"
    mock_pred.predict_batch.side_effect = _fake_predict_batch

    with patch("src.kronos_engine.get_predictor", return_value=mock_pred):
        out = forecast_single_stock(df, pred_len=10, n_samples=6, lookback=90, calibrate=False)

    rg = out["regimeGuard"]
    assert rg["code"] == "counter_trend_strong"
    assert rg["isCounterTrendBounce"] is True
    assert rg["discountPct"] < 0
    assert "AI đang dự báo hồi kỹ thuật ngược xu hướng" in rg["warning"]
    assert out["expectedPctFinal"] <= 5.2
    assert out["kronosScore"] <= 52.0
    assert out["verdict"] == "HỒI KỸ THUẬT"
