from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.chronos_engine import (
    _clamp_quantile_paths,
    _estimate_prob_up_from_quantiles,
    combine_ai_consensus,
    forecast_chronos2_stock,
)


def _sample_df(n: int = 100) -> pd.DataFrame:
    dates = pd.date_range("2026-06-01", periods=n, freq="B", tz="Asia/Ho_Chi_Minh")
    closes = np.array([50_000.0 + i * 50.0 for i in range(n)], dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes - 100.0,
            "high": closes + 250.0,
            "low": closes - 250.0,
            "close": closes,
            "volume": np.full(n, 1_500_000.0, dtype=float),
        }
    )


def test_clamp_quantile_paths_and_prob_up():
    q_mat = np.array([[45_000, 48_000, 62_000, 65_000, 70_000]], dtype=float)
    clamped = _clamp_quantile_paths(q_mat, last_close=50_000.0, daily_limit=0.07)
    assert clamped[0, 0] >= 50_000.0 * 0.93 - 1e-6
    assert clamped[0, 4] <= 50_000.0 * 1.07 + 1e-6
    assert np.all(np.diff(clamped[0]) >= 0)

    p_up = _estimate_prob_up_from_quantiles(50_000.0, 47_000, 49_000, 51_000, 53_000, 55_000)
    assert 55.0 <= p_up <= 70.0


def test_forecast_chronos2_stock_with_covariates_mocked():
    df = _sample_df(90)
    vni = _sample_df(90)
    vni["close"] = vni["close"] / 40.0
    foreign = [{"date": d.strftime("%Y-%m-%d"), "netValBn": 12.5} for d in df["date"].tail(15)]

    pred_len = 10
    fake_pred_df = pd.DataFrame(
        {
            "0.1": [54_000.0 + i * 50.0 for i in range(pred_len)],
            "0.25": [54_500.0 + i * 70.0 for i in range(pred_len)],
            "0.5": [55_000.0 + i * 120.0 for i in range(pred_len)],
            "0.75": [55_800.0 + i * 150.0 for i in range(pred_len)],
            "0.9": [56_500.0 + i * 180.0 for i in range(pred_len)],
        }
    )
    mock_pipe = MagicMock()
    mock_pipe.predict_df.return_value = fake_pred_df

    with patch("src.chronos_engine.get_chronos2_pipeline", return_value=mock_pipe):
        out = forecast_chronos2_stock(df, vnindex_df=vni, foreign_rows=foreign, pred_len=pred_len, lookback=60)

    assert out["available"] is True
    assert "VN-Index" in out["covariatesUsed"]
    assert "Khối ngoại (tỷ)" in out["covariatesUsed"]
    assert len(out["bands"]["p50"]) == pred_len
    assert out["expectedPctFinal"] > 0

    # Verify context_df passed to predict_df contained covariate columns
    ctx_passed = mock_pipe.predict_df.call_args.kwargs["df"]
    assert "vnindex_close" in ctx_passed.columns
    assert "foreign_net_bn" in ctx_passed.columns


def test_combine_ai_consensus_agreement_and_divergence():
    bull_agree = combine_ai_consensus(
        {"expectedPctFinal": 3.5, "probUpPct": 65.0, "kronosScore": 70.0},
        {"available": True, "expectedPctFinal": 2.8, "probUpPct": 62.0, "chronosScore": 66.0},
    )
    assert bull_agree["agreementCode"] == "agree_bull"
    assert bull_agree["warning"] is None

    div = combine_ai_consensus(
        {"expectedPctFinal": 7.5, "probUpPct": 72.0, "kronosScore": 76.0},
        {"available": True, "expectedPctFinal": -1.5, "probUpPct": 38.0, "chronosScore": 36.0},
    )
    assert div["agreementCode"] == "divergent"
    assert div["warning"] is not None
    assert div["consensusScore"] <= 58.0
