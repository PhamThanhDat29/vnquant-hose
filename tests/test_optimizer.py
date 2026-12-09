from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import VN_TZ
from src.engine import BacktestConfig, run_backtest
from src.optimizer import run_strategy_analysis


def _make_sample_df(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(99)
    dates = pd.date_range("2025-06-02", periods=n, freq="B", tz=VN_TZ)
    closes = (35_000.0 + np.cumsum(rng.normal(25.0, 550.0, size=n))).clip(12_000.0, None)
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes * 0.998,
            "high": closes * 1.015,
            "low": closes * 0.985,
            "close": closes,
            "volume": [1_500_000] * n,
        }
    )


def test_optimizer_ranks_all_6_strategies_and_reproduces_best():
    """Verify full grid evaluation, 6 strategy families, descending sort, and exact reproducibility."""
    df = _make_sample_df(240)
    cfg = BacktestConfig(initial_capital=100_000_000.0)
    res = run_strategy_analysis(
        df=df,
        symbol="FPT",
        resolution="D",
        metric="totalRet",
        strategy_filter="all",
        min_trades=1,
        top_n=12,
        config=cfg,
    )

    assert res["evaluatedCount"] >= 80
    assert len(res["byStrategy"]) == 6
    assert len(res["leaderboard"]) == 12
    assert len(res["scatterPoints"]) == res["evaluatedCount"]
    assert res["best"] == res["leaderboard"][0]

    # Leaderboard must be strictly non-increasing in totalRet
    rets = [row["totalRet"] for row in res["leaderboard"]]
    assert rets == sorted(rets, reverse=True)

    # Re-running run_backtest directly with best config reproduces identical totalRet
    best = res["best"]
    direct = run_backtest(
        df=df,
        strategy_key=best["strategy"],
        params=best["params"],
        start_date=res["startDate"],
        end_date=res["endDate"],
        config=cfg,
    )
    assert round(float(direct["kpis"]["totalRet"]), 2) == pytest.approx(best["totalRet"], abs=0.01)


def test_optimizer_sharpe_metric_and_min_trades_relaxation():
    """Verify Sharpe sorting and graceful min_trades fallback when threshold exceeds max trades."""
    df = _make_sample_df(160)
    res_sharpe = run_strategy_analysis(
        df=df,
        symbol="VCB",
        resolution="D",
        metric="sharpe",
        strategy_filter="sma",
        min_trades=0,
        top_n=5,
    )
    sharpes = [r["sharpe"] for r in res_sharpe["leaderboard"]]
    assert sharpes == sorted(sharpes, reverse=True)

    res_relaxed = run_strategy_analysis(
        df=df,
        symbol="VCB",
        resolution="D",
        metric="totalRet",
        strategy_filter="sma",
        min_trades=999,
        top_n=5,
    )
    assert res_relaxed["relaxedMinTrades"] is True
    assert len(res_relaxed["leaderboard"]) > 0
