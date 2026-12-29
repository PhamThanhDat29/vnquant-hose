from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.indicator_optimizer import optimize_best_indicator_for_stock


def _mock_cyclic_df(n: int = 360) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=n, freq="B", tz="Asia/Ho_Chi_Minh")
    # Clear medium-term waves + mild uptrend so trend indicators generate multiple profitable trades
    closes = np.array(
        [40_000.0 * (1.0008 ** i) * (1.0 + 0.12 * math.sin(i / 18.0)) for i in range(n)],
        dtype=float,
    )
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes * 0.996,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": np.full(n, 1_800_000.0, dtype=float),
        }
    )


def test_optimize_best_indicator_for_stock_returns_top3_and_signal():
    df = _mock_cyclic_df(360)
    res = optimize_best_indicator_for_stock(df, symbol="TEST_SYM")

    assert res["available"] is True
    assert res["barsEvaluated"] == 360
    assert len(res["top3"]) == 3
    best = res["best"]
    assert best["name"]
    assert best["currentSignal"] in {"MUA MỚI", "ĐANG GIỮ", "BÁN / THOÁT", "ĐỨNG NGOÀI"}
    assert best["numTrades"] >= 1
    assert isinstance(best["oosReturnPct"], float)
    assert isinstance(best["maxDrawdownPct"], float)
