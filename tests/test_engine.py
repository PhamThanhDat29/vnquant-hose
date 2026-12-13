from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.data_loader import VN_TZ, fetch_vndirect_history, resample_ohlcv
from src.engine import BacktestConfig, BacktestEngine
from src.strategies import (
    BaseStrategy,
    BollingerRSIStrategy,
    MACDTrendStrategy,
    TrendPullbackStrategy,
    get_strategy,
)


class ScriptedStrategy(BaseStrategy):
    """Test helper strategy emitting predetermined signals by bar index."""

    name = "ScriptedTest"

    def __init__(self, signal_map: dict[int, int]) -> None:
        self.signal_map = signal_map

    def generate_signals(self, df: pd.DataFrame):
        sigs = pd.Series(0, index=df.index, dtype=int)
        for idx, val in self.signal_map.items():
            if 0 <= idx < len(sigs):
                sigs.iloc[idx] = val
        return sigs, {"type": "scripted"}


def make_df(rows: list[tuple[str, float, float, float, float, int]]) -> pd.DataFrame:
    dates = pd.to_datetime([r[0] for r in rows]).tz_localize(VN_TZ)
    return pd.DataFrame(
        {
            "date": dates,
            "open": [r[1] for r in rows],
            "high": [r[2] for r in rows],
            "low": [r[3] for r in rows],
            "close": [r[4] for r in rows],
            "volume": [r[5] for r in rows],
        }
    )


def test_t_plus_25_settlement_blocks_early_sell():
    """Buy executed on bar 1 cannot be sold on bar 2 or 3; must wait until bar 4 (i + 3)."""
    df = make_df(
        [
            ("2026-11-02", 20_000, 20_500, 19_800, 20_000, 100_000),  # 0: signal BUY -> fill bar 1
            ("2026-11-03", 20_000, 20_400, 19_900, 20_200, 100_000),  # 1: BUY filled; signal SELL -> too early on bar 2
            ("2026-11-04", 21_000, 21_200, 20_800, 21_000, 100_000),  # 2: T+1 (blocked)
            ("2026-11-05", 21_500, 21_700, 21_300, 21_500, 100_000),  # 3: T+2 (blocked)
            ("2026-11-06", 22_000, 22_300, 21_800, 22_100, 100_000),  # 4: T+3 (allowed!)
        ]
    )
    strat = ScriptedStrategy({0: 1, 1: -1})
    engine = BacktestEngine(BacktestConfig(initial_capital=10_000_000, buy_fee_pct=0, sell_fee_pct=0, sell_tax_pct=0))
    res = engine.run(df, strat)

    assert len(res["trades"]) == 1
    trade = res["trades"][0]
    assert trade["buyDate"] == "2026-11-03"
    assert trade["sellDate"] == "2026-11-06"
    assert trade["holdingDays"] == 3
    assert trade["status"] == "Đã đóng"


def test_lot_100_rounding_and_insufficient_cash_skip():
    """Lot size floors to 100 shares; skips entry if cash cannot buy >= 100 shares."""
    df = make_df(
        [
            ("2026-11-02", 10_000, 10_200, 9_900, 10_000, 50_000),
            ("2026-11-03", 10_000, 10_200, 9_900, 10_100, 50_000),
            ("2026-11-04", 10_000, 10_200, 9_900, 10_100, 50_000),
        ]
    )
    # 150 shares worth of cash -> should round down to 100 shares
    strat = ScriptedStrategy({0: 1})
    res_ok = BacktestEngine(
        BacktestConfig(initial_capital=1_550_000, buy_fee_pct=0, sell_fee_pct=0, sell_tax_pct=0)
    ).run(df, strat)
    assert len(res_ok["buyMarkers"]) == 1
    assert res_ok["buyMarkers"][0]["shares"] == 100

    # Only 990,000 VND for 10,000 VND/share (< 100 shares) -> must skip
    res_skip = BacktestEngine(
        BacktestConfig(initial_capital=990_000, buy_fee_pct=0, sell_fee_pct=0, sell_tax_pct=0)
    ).run(df, strat)
    assert len(res_skip["buyMarkers"]) == 0
    assert len(res_skip["trades"]) == 0


def test_fees_tax_and_slippage_exact_math():
    """Verify 0.15% buy fee, 0.15% sell fee, 0.10% TNCN tax, and slippage math."""
    df = make_df(
        [
            ("2026-11-02", 50_000, 50_500, 49_500, 50_000, 100_000),  # 0: signal BUY
            ("2026-11-03", 50_000, 50_500, 49_500, 50_000, 100_000),  # 1: fill BUY @ 50,000
            ("2026-11-04", 50_000, 50_500, 49_500, 50_000, 100_000),  # 2
            ("2026-11-05", 50_000, 50_500, 49_500, 50_000, 100_000),  # 3: signal SELL
            ("2026-11-06", 60_000, 60_500, 59_500, 60_000, 100_000),  # 4: fill SELL @ 60,000
        ]
    )
    cfg = BacktestConfig(
        initial_capital=10_000_000,
        buy_fee_pct=0.15,
        sell_fee_pct=0.15,
        sell_tax_pct=0.10,
        slippage_pct=0.50,
    )
    res = BacktestEngine(cfg).run(df, ScriptedStrategy({0: 1, 3: -1}))
    t = res["trades"][0]

    exec_buy = 50_000 * 1.005  # 50,250
    exec_sell = 60_000 * 0.995  # 59,700
    # 10,000,000 / (50,250 * 1.0015) = 198.7 -> lot 100 -> 100 shares
    assert t["shares"] == 100
    buy_fee = 100 * exec_buy * 0.0015
    sell_fee = 100 * exec_sell * 0.0015
    sell_tax = 100 * exec_sell * 0.0010
    expected_fees = round(buy_fee + sell_fee + sell_tax, 2)
    expected_pnl = round((100 * exec_sell - sell_fee - sell_tax) - (100 * exec_buy + buy_fee), 2)

    assert t["fees"] == pytest.approx(expected_fees, abs=0.05)
    assert t["pnl"] == pytest.approx(expected_pnl, abs=0.05)
    assert res["kpis"]["totalFeesPaid"] == pytest.approx(expected_fees, abs=0.05)


def test_zero_lookahead_bias():
    """Signal on Close(t) executes on Open(t+1), and mutating future bars never alters past fills."""
    rows_a = [
        ("2026-11-02", 20_000, 20_200, 19_800, 20_000, 100_000),
        ("2026-11-03", 21_000, 21_500, 20_900, 21_200, 100_000),  # BUY filled here @ Open=21,000
        ("2026-11-04", 22_000, 22_200, 21_800, 22_000, 100_000),
        ("2026-11-05", 23_000, 23_200, 22_800, 23_000, 100_000),
        ("2026-11-06", 24_000, 24_200, 23_800, 24_000, 100_000),
    ]
    rows_b = list(rows_a)
    rows_b[4] = ("2026-11-06", 30_000, 31_000, 29_000, 30_500, 500_000)

    strat = ScriptedStrategy({0: 1})
    cfg = BacktestConfig(initial_capital=10_000_000)
    res_a = BacktestEngine(cfg).run(make_df(rows_a), strat)
    res_b = BacktestEngine(cfg).run(make_df(rows_b), strat)

    assert res_a["buyMarkers"][0]["price"] == 21_000
    assert res_a["buyMarkers"][0] == res_b["buyMarkers"][0]
    assert res_a["equityCurve"][:4] == res_b["equityCurve"][:4]


def test_hose_ceiling_and_floor_lock_rules():
    """
    Rule 6:
      - Ceiling lock on t+1 (Open == High and >= +6.8% vs Close(t)) rejects BUY.
      - Floor lock on t+1 (Open == Low and <= -6.8% vs Close(t)) rejects SELL and retries next session.
    """
    # Part A: Ceiling lock rejects BUY
    df_ceil = make_df(
        [
            ("2026-11-02", 20_000, 20_200, 19_800, 20_000, 100_000),  # 0: signal BUY
            ("2026-11-03", 21_400, 21_400, 21_000, 21_400, 100_000),  # 1: +7.0% Open==High -> reject BUY
            ("2026-11-04", 21_400, 21_600, 21_200, 21_500, 100_000),
        ]
    )
    res_ceil = BacktestEngine(BacktestConfig(initial_capital=10_000_000)).run(
        df_ceil, ScriptedStrategy({0: 1})
    )
    assert len(res_ceil["buyMarkers"]) == 0

    # Part B: Floor lock rejects SELL on bar 4 and defers to bar 5
    df_floor = make_df(
        [
            ("2026-11-02", 20_000, 20_200, 19_800, 20_000, 100_000),  # 0: signal BUY
            ("2026-11-03", 20_000, 20_200, 19_800, 20_000, 100_000),  # 1: BUY filled @ 20,000
            ("2026-11-04", 20_000, 20_200, 19_800, 20_000, 100_000),  # 2
            ("2026-11-05", 20_000, 20_200, 19_800, 20_000, 100_000),  # 3: signal SELL
            ("2026-11-06", 18_600, 19_000, 18_600, 18_600, 10_000),   # 4: -7.0% Open==Low -> floor locked!
            ("2026-11-09", 18_200, 18_500, 18_000, 18_300, 200_000),  # 5: Open > Low -> SELL executes!
        ]
    )
    res_floor = BacktestEngine(BacktestConfig(initial_capital=10_000_000)).run(
        df_floor, ScriptedStrategy({0: 1, 3: -1})
    )
    assert len(res_floor["trades"]) == 1
    assert res_floor["trades"][0]["sellDate"] == "2026-11-09"
    assert res_floor["trades"][0]["sellPrice"] == 18_200


def test_long_only_ignores_short_signals():
    """Rule 1: Sell signal when flat must never create a short position."""
    df = make_df(
        [
            ("2026-11-02", 30_000, 30_500, 29_500, 30_000, 100_000),
            ("2026-11-03", 29_000, 29_500, 28_500, 29_000, 100_000),
            ("2026-11-04", 28_000, 28_500, 27_500, 28_000, 100_000),
        ]
    )
    res = BacktestEngine(BacktestConfig(initial_capital=10_000_000)).run(
        df, ScriptedStrategy({0: -1, 1: -1})
    )
    assert res["trades"] == []
    assert all(eq == 10_000_000 for eq in res["equityCurve"])


def test_vndirect_mock_conversion_timezone_and_retry():
    """Verify *1000 VND scaling for stocks, unchanged points for VNINDEX, Asia/Ho_Chi_Minh tz, and retry."""
    mock_session = MagicMock()

    bad_resp = MagicMock()
    bad_resp.raise_for_status.side_effect = RuntimeError("transient error")

    stock_resp = MagicMock()
    stock_resp.raise_for_status.return_value = None
    stock_resp.json.return_value = {
        "s": "ok",
        "t": [1733097600, 1733184000],  # 2024-12-02, 2024-12-03 UTC
        "o": [134.0, 135.5],
        "h": [136.0, 137.0],
        "l": [133.5, 135.0],
        "c": [135.2, 136.8],
        "v": [3500000, 4100000],
    }

    mock_session.get.side_effect = [bad_resp, stock_resp]
    df_fpt = fetch_vndirect_history("FPT", retries=3, session=mock_session)

    assert list(df_fpt.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert str(df_fpt["date"].dt.tz) == VN_TZ
    assert df_fpt["close"].iloc[-1] == pytest.approx(136_800.0)
    assert mock_session.get.call_count == 2

    idx_resp = MagicMock()
    idx_resp.raise_for_status.return_value = None
    idx_resp.json.return_value = {
        "s": "ok",
        "t": [1733097600, 1733184000],
        "o": [1250.1, 1255.4],
        "h": [1260.0, 1265.2],
        "l": [1248.0, 1252.0],
        "c": [1254.5, 1262.8],
        "v": [500000000, 620000000],
    }
    mock_session2 = MagicMock()
    mock_session2.get.return_value = idx_resp
    df_idx = fetch_vndirect_history("VNINDEX", retries=2, session=mock_session2)
    assert df_idx["close"].iloc[-1] == pytest.approx(1262.8)


@pytest.mark.parametrize(
    "key,expected_type,expected_keys",
    [
        ("trend_pullback", "trend_pullback", {"trendMa", "exitMa", "rsi", "trendPeriod", "exitMaPeriod", "rsiPeriod", "rsiBuy"}),
        ("bb_rsi", "bb_rsi", {"bbUpper", "bbMid", "bbLower", "rsi", "bbPeriod", "bbStd", "rsiPeriod", "rsiBuy", "rsiSell"}),
        ("macd_trend", "macd_trend", {"trendEma", "macd", "macdSignal", "macdHist", "fastLen", "slowLen", "signalLen", "trendPeriod"}),
    ],
)
def test_three_new_strategies_causal_and_engine_compatible(key, expected_type, expected_keys):
    """Verify new strategies emit {-1,0,1}, have zero look-ahead, expose expected indicators, and run in BacktestEngine."""
    n = 160
    dates = pd.date_range("2026-01-01", periods=n, freq="B", tz=VN_TZ)
    # Create an uptrend with periodic pullbacks and swings to exercise all 3 strategies
    closes = [30_000 + i * 80 + ((-1) ** (i // 5)) * 1_400 for i in range(n)]
    df = pd.DataFrame(
        {
            "date": dates,
            "open": [c - 150 for c in closes],
            "high": [c + 350 for c in closes],
            "low": [c - 450 for c in closes],
            "close": closes,
            "volume": [1_500_000] * n,
        }
    )

    strat = get_strategy(key)
    sigs, indicators = strat.generate_signals(df)
    assert set(sigs.unique()).issubset({-1, 0, 1})
    assert indicators["type"] == expected_type
    assert expected_keys.issubset(set(indicators.keys()))

    # Causality / Zero look-ahead check: mutating last 10 bars must not alter signals on earlier bars
    df_mut = df.copy()
    df_mut.iloc[-10:, df_mut.columns.get_loc("close")] *= 1.35
    df_mut.iloc[-10:, df_mut.columns.get_loc("low")] *= 0.85
    sigs_mut, _ = strat.generate_signals(df_mut)
    assert sigs.iloc[:-10].equals(sigs_mut.iloc[:-10])

    # Runs cleanly in BacktestEngine
    res = BacktestEngine(BacktestConfig(initial_capital=100_000_000)).run(df, strat)
    assert len(res["bars"]) == n
    assert len(res["equityCurve"]) == n
    assert res["nextSignal"] in {"MUA", "BÁN", "GIỮ"}


def test_resample_ohlcv_weekly_and_monthly_exact_aggregation():
    """Verify W and M resampling uses open=first, high=max, low=min, close=last, volume=sum."""
    df = make_df(
        [
            # Week 1 (2026-11-02 Mon to 2026-11-06 Fri)
            ("2026-11-02", 10_000, 10_500, 9_800, 10_200, 100),
            ("2026-11-04", 10_300, 11_200, 10_100, 11_000, 200),
            ("2026-11-06", 11_000, 11_100, 10_700, 10_900, 300),
            # Week 2 (2026-11-09 Mon to 2026-11-11 Wed)
            ("2026-11-09", 11_500, 12_000, 11_400, 11_800, 400),
            ("2026-11-11", 11_800, 12_500, 11_600, 12_400, 500),
            # Next Month (2026-12-01 Tue)
            ("2026-12-01", 12_500, 13_000, 12_300, 12_900, 600),
        ]
    )

    weekly = resample_ohlcv(df, "W")
    assert len(weekly) == 3
    assert weekly["date"].iloc[0].strftime("%Y-%m-%d") == "2026-11-06"
    assert weekly["open"].iloc[0] == 10_000
    assert weekly["high"].iloc[0] == 11_200
    assert weekly["low"].iloc[0] == 9_800
    assert weekly["close"].iloc[0] == 10_900
    assert weekly["volume"].iloc[0] == 600

    monthly = resample_ohlcv(df, "M")
    assert len(monthly) == 2
    assert monthly["date"].iloc[0].strftime("%Y-%m-%d") == "2026-11-11"
    assert monthly["open"].iloc[0] == 10_000
    assert monthly["high"].iloc[0] == 12_500
    assert monthly["low"].iloc[0] == 9_800
    assert monthly["close"].iloc[0] == 12_400
    assert monthly["volume"].iloc[0] == 1500


def test_engine_weekly_and_monthly_settlement_and_metrics():
    """On W/M resolutions, sell executes on the next bar (settlement=1) and skips daily ±7% lock."""
    df_weekly = make_df(
        [
            ("2026-09-04", 20_000, 20_500, 19_500, 20_000, 1_000_000),  # 0: signal BUY
            ("2026-09-11", 21_500, 21_500, 20_000, 21_200, 1_000_000),  # 1: +7.5% Open==High (allowed on W!), signal SELL
            ("2026-09-18", 22_000, 22_500, 21_800, 22_300, 1_000_000),  # 2: SELL executes on next week bar
        ]
    )
    res_w = BacktestEngine(
        BacktestConfig(initial_capital=10_000_000, resolution="W", buy_fee_pct=0, sell_fee_pct=0, sell_tax_pct=0)
    ).run(df_weekly, ScriptedStrategy({0: 1, 1: -1}))
    assert len(res_w["trades"]) == 1
    assert res_w["trades"][0]["buyDate"] == "2026-09-11"
    assert res_w["trades"][0]["sellDate"] == "2026-09-18"
    assert res_w["trades"][0]["holdingDays"] == 1
    assert res_w["kpis"]["totalRet"] > 0


@pytest.mark.parametrize(
    "key,expected_type,expected_keys",
    [
        ("ema_cross", "ema_cross", {"fastLen", "slowLen", "emaFast", "emaSlow"}),
        ("ichimoku", "ichimoku", {"tenkanPeriod", "kijunPeriod", "senkouBPeriod", "tenkan", "kijun", "spanA", "spanB"}),
        ("supertrend", "supertrend", {"atrPeriod", "multiplier", "stUp", "stDown"}),
        ("stochastic", "stochastic", {"kPeriod", "dPeriod", "oversold", "overbought", "stochK", "stochD"}),
        ("adx_dmi", "adx_dmi", {"period", "adxThreshold", "adx", "plusDi", "minusDi"}),
        ("mfi", "mfi", {"period", "oversold", "overbought", "mfi"}),
        ("cci", "cci", {"period", "buyLevel", "sellLevel", "cci"}),
        ("obv_trend", "obv_trend", {"obvMaPeriod", "priceMaPeriod", "priceEma", "obv", "obvEma"}),
    ],
)
def test_eight_new_ta_strategies_causal_and_engine_compatible(key, expected_type, expected_keys):
    """Verify all 8 new TA strategies emit {-1,0,1}, are strictly causal, expose indicators, and run cleanly."""
    import math

    n = 180
    dates = pd.date_range("2026-01-01", periods=n, freq="B", tz=VN_TZ)
    closes = [32_000.0 + i * 75.0 + math.sin(i / 4.5) * 1_800.0 for i in range(n)]
    vols = [1_200_000.0 + (i % 7) * 250_000.0 for i in range(n)]
    df = pd.DataFrame(
        {
            "date": dates,
            "open": [c - 120.0 for c in closes],
            "high": [c + 380.0 for c in closes],
            "low": [c - 420.0 for c in closes],
            "close": closes,
            "volume": vols,
        }
    )

    strat = get_strategy(key)
    sigs, indicators = strat.generate_signals(df)
    assert set(sigs.unique()).issubset({-1, 0, 1})
    assert indicators["type"] == expected_type
    assert expected_keys.issubset(set(indicators.keys()))

    # Causality / Zero look-ahead check across OHLCV mutations on last 10 bars
    df_mut = df.copy()
    df_mut.iloc[-10:, df_mut.columns.get_loc("close")] *= 1.35
    df_mut.iloc[-10:, df_mut.columns.get_loc("high")] *= 1.40
    df_mut.iloc[-10:, df_mut.columns.get_loc("low")] *= 0.85
    df_mut.iloc[-10:, df_mut.columns.get_loc("volume")] *= 2.5
    sigs_mut, _ = strat.generate_signals(df_mut)
    assert sigs.iloc[:-10].equals(sigs_mut.iloc[:-10])

    # Engine execution check
    res = BacktestEngine(BacktestConfig(initial_capital=100_000_000)).run(df, strat)
    assert len(res["bars"]) == n
    assert len(res["equityCurve"]) == n
    assert res["nextSignal"] in {"MUA", "BÁN", "GIỮ"}


def test_api_backtest_auto_optimize_selects_best_strategy():
    """Verify api_backtest with auto_optimize=True picks optimal strategy and returns metadata."""
    import math
    from unittest.mock import patch
    from server import BacktestRequest, api_backtest

    n = 260
    dates = pd.date_range("2024-06-01", periods=n, freq="B", tz=VN_TZ)
    closes = [40_000.0 + i * 60.0 + math.sin(i / 6.0) * 1_500.0 for i in range(n)]
    df = pd.DataFrame(
        {
            "date": dates,
            "open": [c - 100.0 for c in closes],
            "high": [c + 350.0 for c in closes],
            "low": [c - 350.0 for c in closes],
            "close": closes,
            "volume": [1_500_000.0] * n,
        }
    )

    with patch("server.load_data", return_value=df):
        data = api_backtest(BacktestRequest(symbol="FPT", auto_optimize=True))

    assert data["autoOptimized"] is True
    assert data["usedStrategy"]
    assert data["usedStrategyName"]
    assert data["evaluatedConfigs"] > 0
    assert data["kpis"] is not None


