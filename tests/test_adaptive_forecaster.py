from __future__ import annotations

import numpy as np
import pandas as pd

from src.adaptive_forecaster import (
    combine_three_ai_ensemble,
    forecast_adaptive_stock,
)


def _mock_trend_df(n: int = 240, slope: float = -0.0025, base: float = 80_000.0, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-06-01", periods=n, freq="B", tz="Asia/Ho_Chi_Minh")
    rets = slope + rng.normal(0.0, 0.008, size=n)
    closes = base * np.cumprod(1.0 + rets)
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes * 0.997,
            "high": closes * 1.008,
            "low": closes * 0.992,
            "close": closes,
            "volume": rng.uniform(1_000_000.0, 2_500_000.0, size=n),
        }
    )


def test_forecast_adaptive_stock_downtrend_and_zero_lookahead():
    df = _mock_trend_df(240, slope=-0.0025, base=80_000.0, seed=1)
    vni = _mock_trend_df(240, slope=-0.001, base=1_600.0, seed=2)

    out = forecast_adaptive_stock(df, vnindex_df=vni, pred_len=15)
    assert out["available"] is True
    assert len(out["bands"]["p50"]) == 15
    assert out["wfMaePct"] >= 0.0
    assert 0.0 <= out["wfDirAccPct"] <= 100.0
    assert out["expectedPctFinal"] < 2.0  # Should not hallucinate a huge bounce in persistent downtrend


def test_combine_three_ai_ensemble_weights_and_divergence():
    df_down = _mock_trend_df(220, slope=-0.003, base=80_000.0, seed=3)
    k = {
        "expectedPctFinal": 5.0,
        "probUpPct": 65.0,
        "kronosScore": 62.0,
        "calibration": {"applied": True, "maePct": 15.0, "directionHitPct": 33.0},
        "bands": {"p50": [50_000.0 + i * 200.0 for i in range(10)]},
    }
    c2 = {
        "available": True,
        "expectedPctFinal": 1.0,
        "probUpPct": 52.0,
        "chronosScore": 52.0,
        "bands": {"p50": [50_000.0 + i * 50.0 for i in range(10)]},
    }
    ad = {
        "available": True,
        "expectedPctFinal": -3.5,
        "probUpPct": 35.0,
        "adaptiveScore": 32.0,
        "wfMaePct": 3.5,
        "wfDirAccPct": 68.0,
        "bands": {"p50": [50_000.0 - i * 170.0 for i in range(10)]},
    }

    ens = combine_three_ai_ensemble(k, c2, ad, df=df_down)
    assert ens["twoAiActive"] is True
    assert ens["activeModelCount"] == 3
    assert ens["weights"]["adaptive"] >= 0.50
    assert ens["weights"]["kronos"] <= 0.16
    assert ens["agreementCode"] == "divergent"
    assert len(ens["ensembleP50"]) == 10
