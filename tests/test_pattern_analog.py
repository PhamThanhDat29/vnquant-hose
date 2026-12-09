from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import VN_TZ
from src.pattern_analog import find_pattern_analogs


def _build_series_df(start_date: str, closes: list[float]) -> pd.DataFrame:
    dates = pd.date_range(start_date, periods=len(closes), freq="B", tz=VN_TZ)
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": [1_000_000] * len(closes),
        }
    )


def test_exact_duplicate_pattern_ranks_first_and_projects_known_return():
    """Injecting an exact historical copy of the latest 20-bar shape should rank #1 (~100% sim)."""
    rng = np.random.default_rng(42)
    n = 300
    base = 30_000.0 + np.cumsum(rng.normal(20.0, 400.0, size=n))
    base = np.maximum(base, 10_000.0)

    # Distinct 20-bar V-shaped pattern ending with +10% 10-bar rally afterward
    pattern = np.array(
        [100, 97, 94, 91, 89, 87, 86, 88, 90, 92, 95, 97, 99, 101, 103, 106, 108, 110, 112, 115],
        dtype=float,
    )
    future_10 = np.linspace(115 * 1.01, 115 * 1.10, 10)  # +10.0% at horizon=10

    # Inject historical copy at index 60..79, followed by known +10% future at 80..89
    base[60:80] = pattern * 300.0
    base[80:90] = future_10 * 300.0

    # Put same shape (scaled to 500x) as the latest 20 bars
    base[-20:] = pattern * 500.0

    df = _build_series_df("2025-01-01", base.tolist())
    res = find_pattern_analogs(df, window=20, horizon=10, top_k=5, mode="all", symbol="FPT")

    assert res["matchCount"] >= 1
    top1 = res["matches"][0]
    assert top1["similarityPct"] >= 99.0
    assert top1["retHorizonPct"] == pytest.approx(10.0, abs=0.1)


def test_seasonal_circular_dec_jan_boundary_and_exclusion():
    """
    Seasonal mode around early Dec must include late Nov / early Jan candidates (circular wrap)
    and exclude mid-summer candidates if none fall within ±seasonal_days.
    """
    # Build 2 full calendar years of business days ending ~2026-12-09
    dates = pd.date_range("2024-01-02", "2026-12-09", freq="B", tz=VN_TZ)
    rng = np.random.default_rng(7)
    closes = (40_000.0 + np.cumsum(rng.normal(0.0, 350.0, size=len(dates)))).clip(15_000.0, None)
    df = pd.DataFrame(
        {
            "date": dates,
            "open": closes,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": [500_000] * len(dates),
        }
    )

    res = find_pattern_analogs(
        df, window=20, horizon=20, top_k=8, mode="seasonal", seasonal_days=35, symbol="FPT"
    )
    assert res["matchCount"] >= 1
    target_doy = pd.Timestamp(res["latestDate"]).dayofyear
    for m in res["matches"]:
        doy = pd.Timestamp(m["endDate"]).dayofyear
        diff = abs(doy - target_doy)
        circ_diff = min(diff, 365 - diff)
        assert circ_diff <= 35

    # If only May-August history exists before a Dec target, seasonal_days=20 must find 0 matches
    short_dates = list(pd.date_range("2026-05-01", "2026-08-31", freq="B", tz=VN_TZ)) + list(
        pd.date_range("2026-11-10", "2026-12-09", freq="B", tz=VN_TZ)
    )
    df_gap = pd.DataFrame(
        {
            "date": short_dates,
            "open": [30_000.0] * len(short_dates),
            "high": [30_500.0] * len(short_dates),
            "low": [29_500.0] * len(short_dates),
            "close": [30_000.0 + i * 50 for i in range(len(short_dates))],
            "volume": [100_000] * len(short_dates),
        }
    )
    res_empty = find_pattern_analogs(
        df_gap, window=15, horizon=10, top_k=5, mode="seasonal", seasonal_days=20, symbol="FPT"
    )
    assert res_empty["matchCount"] == 0
    assert res_empty["summary"] is None


def test_non_overlapping_matches_and_insufficient_rows_error():
    """Selected matches must be non-overlapping and short histories must raise ValueError."""
    df_short = _build_series_df("2026-01-01", [30_000.0 + i * 100 for i in range(30)])
    with pytest.raises(ValueError, match="tối thiểu"):
        find_pattern_analogs(df_short, window=20, horizon=20)

    rng = np.random.default_rng(123)
    closes = (35_000.0 + np.cumsum(rng.normal(10.0, 300.0, size=220))).clip(10_000.0, None)
    df = _build_series_df("2025-01-01", closes.tolist())
    res = find_pattern_analogs(df, window=20, horizon=15, top_k=6, mode="all")
    end_dates = [pd.Timestamp(m["endDate"]) for m in res["matches"]]
    for i in range(len(end_dates)):
        for j in range(i + 1, len(end_dates)):
            # At least 20 business days (~26 calendar days) apart
            assert abs((end_dates[i] - end_dates[j]).days) >= 20
