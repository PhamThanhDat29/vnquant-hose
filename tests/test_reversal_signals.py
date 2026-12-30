import numpy as np
import pandas as pd

from src.reversal_signals import evaluate_reversal_convergence


def _make_df(closes: list[float], volumes: list[float] | None = None, opens: list[float] | None = None) -> pd.DataFrame:
    n = len(closes)
    dates = pd.date_range("2026-01-01", periods=n, freq="B")
    c = np.array(closes, dtype=float)
    o = np.array(opens, dtype=float) if opens is not None else np.roll(c, 1)
    if opens is None:
        o[0] = c[0]
    h = np.maximum(o, c) * 1.01
    l = np.minimum(o, c) * 0.99
    v = np.array(volumes, dtype=float) if volumes is not None else np.full(n, 1_000_000.0)
    return pd.DataFrame({"date": dates, "open": o, "high": h, "low": l, "close": c, "volume": v})


def test_bullish_bottom_reversal_convergence():
    # Downtrend followed by strong bullish reclaim + high volume + attractive valuation + positive breadth
    closes = [100.0 - i * 1.1 for i in range(45)] + [52.0, 51.0, 50.5, 51.5, 55.5]
    opens = [c * 1.005 for c in closes[:-1]] + [51.2]
    vols = [1_000_000.0] * 49 + [2_400_000.0]
    df = _make_df(closes, volumes=vols, opens=opens)

    res = evaluate_reversal_convergence(
        df,
        is_index=False,
        valuation_info={"pe": 9.5, "pb": 1.1, "valuationZone": "Rẻ hấp dẫn"},
        breadth_info={"advancers": 260, "decliners": 70},
        foreign_info={"netValue": 120_000_000_000},
    )

    assert res["totalCriteria"] == 7
    assert len(res["criteria"]) == 7
    assert res["bullCount"] >= 4
    assert res["direction"] == "bull"
    assert all(c["arrow"] in ("▲", "▼", "●") for c in res["criteria"])
    assert any(c["status"] == "bull" and c["arrow"] == "▲" for c in res["criteria"])


def test_bearish_top_reversal_convergence():
    # Uptrend followed by sharp bearish reversal + distribution volume + expensive valuation + negative breadth
    closes = [50.0 + i * 1.2 for i in range(45)] + [104.0, 105.5, 106.0, 105.0, 99.5]
    opens = [c * 0.995 for c in closes[:-1]] + [105.5]
    vols = [1_000_000.0] * 49 + [2_600_000.0]
    df = _make_df(closes, volumes=vols, opens=opens)

    res = evaluate_reversal_convergence(
        df,
        is_index=True,
        valuation_info={"pe": 24.0, "pb": 3.8, "valuationZone": "Đắt"},
        breadth_info={"advancers": 65, "decliners": 270},
        foreign_info={"netValue": -350_000_000_000},
    )

    assert res["totalCriteria"] == 7
    assert res["bearCount"] >= 4
    assert res["direction"] == "bear"
    assert any(c["status"] == "bear" and c["arrow"] == "▼" for c in res["criteria"])


def test_short_or_empty_df_safe():
    res = evaluate_reversal_convergence(pd.DataFrame())
    assert res["direction"] == "neutral"
    assert res["bullCount"] == 0
    assert res["bearCount"] == 0
    assert res["neutralCount"] == 7
    assert len(res["criteria"]) == 7
