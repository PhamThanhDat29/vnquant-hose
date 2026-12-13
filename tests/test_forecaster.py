from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd

from src.forecaster import (
    GLOBAL_FORECAST_ASSETS,
    VN30_SYMBOLS,
    compute_multi_horizon_forecast,
    get_trend_forecast_board,
)


def _make_mock_df(closes: list[float]) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=len(closes), freq="B", tz="Asia/Ho_Chi_Minh")
    arr = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": arr * 0.995,
            "high": arr * 1.01,
            "low": arr * 0.99,
            "close": arr,
            "volume": np.full(len(closes), 1_500_000, dtype=float),
        }
    )


def test_universe_constants():
    assert len(VN30_SYMBOLS) == 30
    assert len(set(VN30_SYMBOLS)) == 30
    assert "VNINDEX" not in VN30_SYMBOLS

    global_symbols = {item["symbol"] for item in GLOBAL_FORECAST_ASSETS}
    assert {"GC=F", "SI=F", "BZ=F", "CL=F", "HG=F", "BTC-USD", "ETH-USD", "SOL-USD"}.issubset(
        global_symbols
    )


def test_compute_multi_horizon_forecast_horizons_and_ordering():
    up_closes = [50_000.0 + i * 350.0 for i in range(90)]
    down_closes = [80_000.0 - i * 320.0 for i in range(90)]

    up_row = compute_multi_horizon_forecast(
        symbol="FPT",
        display="FPT",
        name="FPT",
        group="stock",
        group_label="Cổ phiếu VN",
        realtime_price=up_closes[-1],
        day_chg_pct=1.8,
        daily_closes=up_closes,
        foreign_net_bn=45.0,
        macro_regime_score=65.0,
    )
    down_row = compute_multi_horizon_forecast(
        symbol="HPG",
        display="HPG",
        name="HPG",
        group="stock",
        group_label="Cổ phiếu VN",
        realtime_price=down_closes[-1],
        day_chg_pct=-1.5,
        daily_closes=down_closes,
        foreign_net_bn=-35.0,
        macro_regime_score=38.0,
    )

    assert up_row is not None and down_row is not None
    assert up_row["growthScore"] > down_row["growthScore"]

    for row in (up_row, down_row):
        assert row["optimalStrategy"]
        assert row["optimalIndicator"]
        assert row["optimalSignal"] in {"MUA", "BÁN", "GIỮ", "CHỜ"}
        assert isinstance(row["optimalRetPct"], float)
        assert row["techAnalysis"]
        assert row["macroAnalysis"]

    rt = up_row["realtimePrice"]
    for key in ("f1h", "f1d", "f1w", "f1m", "f3m"):
        item = up_row[key]
        assert "price" in item and "pct" in item
        expected_pct = round(((item["price"] - rt) / rt) * 100.0, 2)
        assert abs(item["pct"] - expected_pct) <= 0.15

    assert -3.5 <= up_row["f1h"]["pct"] <= 3.5
    assert -6.9 <= up_row["f1d"]["pct"] <= 6.9
    assert -15.0 <= up_row["f1w"]["pct"] <= 15.0
    assert -28.0 <= up_row["f1m"]["pct"] <= 28.0
    assert -45.0 <= up_row["f3m"]["pct"] <= 45.0


def test_get_trend_forecast_board_pins_top5_and_separates_other_rows(tmp_path):
    symbols = ["FPT", "VCB", "HPG", "MWG", "SSI", "TCB", "MBB"]

    def fake_load_data(symbol: str, resolution: str = "D", **kwargs):
        if symbol == "VNINDEX":
            closes = [1200.0 + i * 1.2 for i in range(90)]
        else:
            idx = symbols.index(symbol) if symbol in symbols else 1
            slope = 450.0 - idx * 90.0
            closes = [30_000.0 + i * slope for i in range(90)]
            if resolution == "60":
                closes = closes[-30:]
        return _make_mock_df(closes)

    def fake_yahoo(symbol: str, interval: str = "1d", range_str: str = "1y", timeout: int = 8):
        base = 2700.0 if "GC" in symbol else 85000.0 if "BTC" in symbol else 75.0
        closes = [base * (1.0 + 0.001 * i) for i in range(90)]
        return {
            "rt": closes[-1],
            "dayChgPct": 0.8,
            "closes": closes,
            "highs": [c * 1.01 for c in closes],
            "lows": [c * 0.99 for c in closes],
        }

    fake_macro = {
        "regime": {"score": 60.0},
        "market": {"perSymbol": {s: {"lastPrice": 35_000.0, "chgPct": 1.0, "foreignNetBn": 12.0} for s in symbols}},
    }

    with (
        patch("src.forecaster.load_data", side_effect=fake_load_data),
        patch("src.forecaster._fetch_yahoo_series", side_effect=fake_yahoo),
        patch("src.forecaster.get_macro_market_snapshot", return_value=fake_macro),
    ):
        board = get_trend_forecast_board(
            scope="custom",
            custom_symbols=symbols,
            cache_dir=tmp_path,
            force_refresh=True,
        )

    top5 = board["top5Rows"]
    other = board["otherRows"]

    assert len(top5) == 5
    assert [row["top5Rank"] for row in top5] == [1, 2, 3, 4, 5]
    assert all(row["isTop5"] is True for row in top5)
    assert all(row["group"] == "stock" for row in top5)

    top5_scores = [row["growthScore"] for row in top5]
    assert top5_scores == sorted(top5_scores, reverse=True)

    other_symbols = {row["symbol"] for row in other}
    assert "VNINDEX" in other_symbols
    assert "GC=F" in other_symbols
    assert "BZ=F" in other_symbols
    assert "BTC-USD" in other_symbols
    assert not (other_symbols & {row["symbol"] for row in top5})

    for row in [*top5, *other]:
        assert row["optimalStrategy"]
        assert row["optimalIndicator"]
        assert row["optimalSignal"] in {"MUA", "BÁN", "GIỮ", "CHỜ"}
        assert row["techAnalysis"]
        assert row["macroAnalysis"]
