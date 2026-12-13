from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.data_loader import VN_TZ, is_index_symbol, resample_ohlcv
from src.engine import BacktestConfig, run_backtest
from src.recommender import (
    DEFAULT_VN100_UNIVERSE,
    HORIZON_SPECS,
    _round_hose_tick,
    recommend_top_stocks,
)


def _build_universe_dfs(n: int = 1050) -> dict[str, pd.DataFrame]:
    dates = pd.date_range("2022-11-01", periods=n, freq="B", tz=VN_TZ)
    profiles = {
        "VNINDEX": (1_200.0, 0.0002, 0.008, 11),
        "FPT": (60_000.0, 0.0007, 0.016, 21),
        "VCB": (70_000.0, 0.0004, 0.012, 31),
        "HPG": (22_000.0, 0.0005, 0.022, 41),
        "MWG": (45_000.0, 0.0006, 0.020, 51),
        "SSI": (28_000.0, 0.0008, 0.024, 61),
        "TCB": (24_000.0, 0.0005, 0.018, 71),
        "MBB": (19_000.0, 0.0006, 0.017, 81),
        "ACB": (21_000.0, 0.0004, 0.014, 91),
    }

    out: dict[str, pd.DataFrame] = {}
    for sym, (base, drift, vol_std, seed) in profiles.items():
        rng = np.random.default_rng(seed)
        rets = rng.normal(drift, vol_std, size=n)
        # Add mild cyclical swing so momentum and pullback strategies trigger regularly
        closes = np.empty(n, dtype=float)
        px = base
        for i in range(n):
            cyc = 0.004 * math.sin(i / 14.0)
            px = max(500.0, px * (1.0 + rets[i] + cyc))
            closes[i] = round(px, 2)
        out[sym] = pd.DataFrame(
            {
                "date": dates,
                "open": np.round(closes * 0.997, 2),
                "high": np.round(closes * 1.016, 2),
                "low": np.round(closes * 0.984, 2),
                "close": closes,
                "volume": np.full(n, 2_000_000.0, dtype=float),
            }
        )
    return out


@pytest.mark.parametrize("horizon", ["short", "medium", "long", "5y", "7y", "10y"])
def test_recommend_top_stocks_ranks_top5_and_reproduces_best(horizon):
    """Verify Top-5 recommendation ranking, index exclusion, stop-loss math, and exact reproduction."""
    universe_dfs = _build_universe_dfs(1050)
    cfg = BacktestConfig(initial_capital=100_000_000.0)
    events: list[dict] = []
    res = recommend_top_stocks(
        horizon=horizon,
        top_k=5,
        config=cfg,
        preloaded_dfs=universe_dfs,
        progress_cb=events.append,
    )
    assert any(ev.get("phase") == "evaluating" for ev in events)
    assert any(ev.get("phase") == "done" for ev in events)

    assert res["horizon"] == horizon
    assert res["resolution"] == HORIZON_SPECS[horizon]["resolution"]
    assert res["universeSource"]
    assert "VNINDEX" not in res["universeSymbols"]
    recs = res["recommendations"]
    assert len(recs) == 5
    assert "VNINDEX" not in [r["symbol"] for r in recs]
    assert [r["rank"] for r in recs] == [1, 2, 3, 4, 5]

    scores = [r["score"] for r in recs]
    assert scores == sorted(scores, reverse=True)
    for r in recs:
        assert 0.0 <= r["provenModelScore"] <= 100.0
        assert 0.0 <= r["macroMarketScore"] <= 100.0

    total_nav = 0
    for r in recs:
        assert r["reason"]
        assert r["modelReason"]
        assert r["macroReason"]
        assert r["targetPrice"] > r["buyPriceRef"]
        assert r["targetUpsidePct"] > 0
        assert r["riskReward"] > 0
        assert r["expectedHoldText"]
        assert r["signal"] in {"MUA", "BÁN", "GIỮ"}
        assert 0 <= r["navPct"] <= 25
        total_nav += r["navPct"]
        if r["signal"] == "BÁN":
            assert r["navPct"] == 0
            assert r["suggestedShares"] == 0
        else:
            assert r["navPct"] >= 5
            assert r["suggestedShares"] % 100 == 0
        assert r["buyPriceLow"] <= r["buyPriceRef"] <= r["buyPriceHigh"]
        assert r["buyPriceNote"]
        assert r["stopLoss"] == pytest.approx(_round_hose_tick(r["buyPriceRef"] * 0.93), abs=0.01)
    assert total_nav <= 100
    assert res["totalAllocatedNavPct"] == total_nav

    # Re-running run_backtest directly on the #1 pick reproduces its exact totalRet
    top1 = recs[0]
    res_df = resample_ohlcv(universe_dfs[top1["symbol"]], top1["resolution"])
    run_cfg = BacktestConfig(
        initial_capital=cfg.initial_capital,
        buy_fee_pct=cfg.buy_fee_pct,
        sell_fee_pct=cfg.sell_fee_pct,
        sell_tax_pct=cfg.sell_tax_pct,
        slippage_pct=cfg.slippage_pct,
        resolution=top1["resolution"],
    )
    direct = run_backtest(
        df=res_df,
        strategy_key=top1["bestStrategy"],
        params=top1["params"],
        start_date=top1["startDate"],
        end_date=top1["endDate"],
        config=run_cfg,
    )
    assert round(float(direct["kpis"]["totalRet"]), 2) == pytest.approx(top1["totalRet"], abs=0.01)


def test_vn100_default_universe_has_100_unique_non_index_stocks():
    """Verify official VN100 fallback list contains exactly 100 unique uppercase non-index tickers."""
    assert len(DEFAULT_VN100_UNIVERSE) == 100
    assert len(set(DEFAULT_VN100_UNIVERSE)) == 100
    assert all(sym == sym.strip().upper() and not is_index_symbol(sym) for sym in DEFAULT_VN100_UNIVERSE)
