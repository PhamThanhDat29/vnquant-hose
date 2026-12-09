from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import VN_TZ
from src.engine import BacktestConfig, run_backtest
from src.optimizer import STRATEGY_LABELS, build_strategy_summary, run_strategy_analysis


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

    assert res["evaluatedCount"] == 120
    assert len(res["byStrategy"]) == 14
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


def test_optimizer_summary_covers_all_14_strategies_and_resolutions():
    """Verify plain-Vietnamese summary fields, trade counts, and rules across all 14 strategies & timeframes."""
    df = _make_sample_df(240)
    res = run_strategy_analysis(
        df=df,
        symbol="FPT",
        resolution="D",
        metric="totalRet",
        strategy_filter="all",
        min_trades=1,
        top_n=5,
    )
    best = res["best"]
    assert best is not None
    assert best["winCount"] + best["lossCount"] == best["closedCount"]
    assert best["closedCount"] + best["openCount"] == best["tradeCount"]

    summary = best.get("summary")
    assert isinstance(summary, dict)
    for key in (
        "headline",
        "strategyConcept",
        "paramDetails",
        "tradeSummary",
        "buyRule",
        "sellRule",
        "nextSignal",
    ):
        assert summary[key], f"Missing or empty summary key: {key}"
    assert isinstance(summary["paramDetails"], list)
    assert len(summary["paramDetails"]) >= 2

    sample_params = {
        "sma": {"fast": 10, "slow": 30},
        "ema_cross": {"fast": 9, "slow": 21},
        "rsi": {"period": 14, "oversold": 30, "overbought": 70},
        "donchian": {"entryPeriod": 20, "exitPeriod": 10},
        "trend_pullback": {"trendPeriod": 100, "rsiPeriod": 5, "rsiBuy": 30, "exitMaPeriod": 10},
        "bb_rsi": {"bbPeriod": 20, "bbStd": 2.0, "rsiPeriod": 14, "rsiBuy": 35, "rsiSell": 70},
        "macd_trend": {"fast": 12, "slow": 26, "signal": 9, "trendPeriod": 100},
        "ichimoku": {"tenkan": 9, "kijun": 26, "senkouB": 52},
        "supertrend": {"atrPeriod": 10, "multiplier": 3.0},
        "stochastic": {"kPeriod": 14, "dPeriod": 3, "oversold": 20, "overbought": 80},
        "adx_dmi": {"period": 14, "adxThreshold": 25},
        "mfi": {"period": 14, "oversold": 20, "overbought": 80},
        "cci": {"period": 20, "buyLevel": -100, "sellLevel": 100},
        "obv_trend": {"obvMaPeriod": 20, "priceMaPeriod": 20},
    }
    expected_units = {"D": "phiên", "W": "tuần", "M": "tháng"}

    for res_code, unit_word in expected_units.items():
        for strat_key, params in sample_params.items():
            fake_row = {
                "strategy": strat_key,
                "strategyName": STRATEGY_LABELS[strat_key],
                "params": params,
                "paramsLabel": "test",
                "totalRet": 12.5,
                "tradeCount": 4,
                "closedCount": 3,
                "winCount": 2,
                "lossCount": 1,
                "openCount": 1,
                "winRate": 66.7,
                "avgHoldingBars": 8.5,
                "nextSignal": "MUA",
            }
            out = build_strategy_summary(
                fake_row,
                symbol="FPT",
                resolution=res_code,
                start_date="2025-01-01",
                end_date="2026-01-01",
                benchmark={"bhRet": 5.0},
                metric="totalRet",
            )
            assert out["headline"]
            assert out["strategyConcept"]
            assert len(out["paramDetails"]) >= 2
            assert unit_word in out["tradeSummary"]
            assert unit_word in out["buyRule"]
            assert unit_word in out["sellRule"]
