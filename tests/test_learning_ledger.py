from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.adaptive_forecaster import combine_three_ai_ensemble
from src.learning_ledger import (
    evaluate_matured_predictions,
    get_learned_model_weights,
    get_ledger_summary,
    record_prediction,
)


def _mock_prices() -> pd.DataFrame:
    dates = pd.date_range("2026-10-01", periods=30, freq="B", tz="Asia/Ho_Chi_Minh")
    closes = np.array([50_000.0 * (1.0 - 0.005 * i) for i in range(30)], dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": np.full(30, 1_000_000.0, dtype=float),
        }
    )


def test_record_evaluate_and_learned_weights(tmp_path: Path):
    db = tmp_path / "ledger.sqlite3"
    df = _mock_prices()
    d_strs = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d").to_list()

    # Record 6 matured predictions (horizon=5) where Adaptive is accurate (-2.5%) and Kronos is off (+8%)
    for i in range(6):
        c_date = d_strs[i]
        c_close = float(df["close"].iloc[i])
        record_prediction(
            "FPT",
            c_date,
            c_close,
            5,
            {"expectedPctFinal": 8.0},
            {"available": True, "expectedPctFinal": -1.5},
            {"available": True, "expectedPctFinal": -2.5},
            {"consensusExpectedPct": -1.0},
            db_path=db,
        )

    # Record 1 pending prediction near end of dataset (not enough future bars yet)
    record_prediction(
        "FPT",
        d_strs[-2],
        float(df["close"].iloc[-2]),
        10,
        {"expectedPctFinal": 4.0},
        {"available": True, "expectedPctFinal": 1.0},
        {"available": True, "expectedPctFinal": -1.0},
        {"consensusExpectedPct": 1.0},
        db_path=db,
    )

    ev = evaluate_matured_predictions(db_path=db, loader_fn=lambda sym: df)
    assert ev["checked"] == 7
    assert ev["newlyEvaluated"] == 6
    assert ev["pending"] == 1

    lw = get_learned_model_weights("FPT", db_path=db)
    assert lw["applied"] is True
    assert lw["sampleCount"] == 6
    assert lw["scope"] == "symbol:FPT"
    # Adaptive & Chronos-2 should get significantly higher learned weight than Kronos
    assert lw["adaptive"] > lw["kronos"]
    assert lw["chronos2"] > lw["kronos"]

    summary = get_ledger_summary(db_path=db)
    assert summary["totalLogged"] == 7
    assert summary["evaluatedCount"] == 6
    assert summary["pendingCount"] == 1

    ens = combine_three_ai_ensemble(
        {"expectedPctFinal": 6.0, "probUpPct": 60.0, "kronosScore": 65.0, "bands": {"p50": [50_000.0]}},
        {"available": True, "expectedPctFinal": -1.0, "probUpPct": 45.0, "chronosScore": 44.0, "bands": {"p50": [49_500.0]}},
        {"available": True, "expectedPctFinal": -2.5, "probUpPct": 35.0, "adaptiveScore": 35.0, "bands": {"p50": [48_750.0]}},
        learned_weights=lw,
    )
    assert ens["learnedWeightsApplied"] is True
