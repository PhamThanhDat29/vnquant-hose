from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.growth_screener import (
    analyze_stock_structure,
    compute_rs_ratings,
    evaluate_market_regime,
    round_hose_tick,
)


def _make_trend_df(n: int = 260, slope: float = 0.0022, base: float = 30_000.0, tighten_tail: bool = True) -> pd.DataFrame:
    dates = pd.date_range("2025-11-01", periods=n, freq="B", tz="Asia/Ho_Chi_Minh")
    closes = []
    px = base
    for i in range(n):
        px = max(1_000.0, px * (1.0 + slope + 0.002 * math.sin(i / 8.0)))
        closes.append(round(px, 2))
    c_arr = np.array(closes, dtype=float)
    spread = np.full(n, 0.025, dtype=float)
    vols = np.full(n, 1_800_000.0, dtype=float)
    if tighten_tail and n > 20:
        spread[-10:] = 0.006
        vols[-10:] = 900_000.0
    return pd.DataFrame(
        {
            "date": dates,
            "open": c_arr * (1.0 - spread * 0.4),
            "high": c_arr * (1.0 + spread),
            "low": c_arr * (1.0 - spread),
            "close": c_arr,
            "volume": vols,
        }
    )


def test_round_hose_tick_steps():
    assert round_hose_tick(9_543) == 9_540.0
    assert round_hose_tick(24_672) == 24_650.0
    assert round_hose_tick(65_440) == 65_400.0


def test_minervini_stage2_vs_stage4():
    idx_df = _make_trend_df(260, slope=0.0004, base=1_200.0, tighten_tail=False)
    leader_df = _make_trend_df(260, slope=0.0025, base=25_000.0, tighten_tail=True)
    laggard_df = _make_trend_df(260, slope=-0.0022, base=50_000.0, tighten_tail=False)

    rs_map = compute_rs_ratings({"LEAD": leader_df, "LAG": laggard_df}, idx_df)
    assert rs_map["LEAD"] == 99
    assert rs_map["LAG"] == 1

    st_lead = analyze_stock_structure("LEAD", leader_df, idx_df, rs_rating=rs_map["LEAD"])
    st_lag = analyze_stock_structure("LAG", laggard_df, idx_df, rs_rating=rs_map["LAG"])

    assert st_lead["minerviniPassed"] >= 7
    assert st_lead["stage"].startswith("Stage 2")
    assert st_lead["vcp"]["volDryUpRatio"] < 0.85
    assert st_lead["plan"]["stopLoss"] >= st_lead["plan"]["entryRef"] * 0.925
    assert st_lead["plan"]["target1"] > st_lead["plan"]["entryRef"]

    assert st_lag["minerviniPassed"] <= 2
    assert st_lag["techScore"] < st_lead["techScore"]


def test_market_regime_classification():
    up_idx = _make_trend_df(260, slope=0.0012, base=1_200.0, tighten_tail=False)
    dn_idx = _make_trend_df(260, slope=-0.0015, base=1_600.0, tighten_tail=False)
    assert evaluate_market_regime(up_idx)["code"] == "uptrend"
    assert evaluate_market_regime(dn_idx)["code"] == "downtrend"
