from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from src.data_loader import is_index_symbol, load_data, read_watchlist, resample_ohlcv
from src.engine import BacktestConfig, BacktestEngine
from src.optimizer import STRATEGY_LABELS
from src.strategies import get_strategy

DEFAULT_HOSE_UNIVERSE: list[str] = [
    "FPT",
    "VCB",
    "HPG",
    "MWG",
    "SSI",
    "TCB",
    "MBB",
    "ACB",
    "CTG",
    "BID",
    "VNM",
    "GAS",
    "VHM",
    "MSN",
    "PNJ",
]

HORIZON_SPECS: dict[str, dict[str, Any]] = {
    "short": {
        "label": "Ngắn hạn (3 tháng)",
        "resolution": "D",
        "lookback_days": 95,
        "warmup_bars": 260,
        "description": "Khung Ngày (~3 tháng gần nhất) • Quét 18 chiến lược nhạy xung lực ngắn hạn & đảo chiều nhanh trên nhóm cổ phiếu thanh khoản HOSE.",
        "grid": [
            ("ema_cross", {"fast": 5, "slow": 21}, "EMA 5/21"),
            ("ema_cross", {"fast": 9, "slow": 21}, "EMA 9/21"),
            ("supertrend", {"atrPeriod": 7, "multiplier": 2.0}, "SuperTrend(7, 2.0×ATR)"),
            ("supertrend", {"atrPeriod": 10, "multiplier": 2.5}, "SuperTrend(10, 2.5×ATR)"),
            ("rsi", {"period": 7, "oversold": 30, "overbought": 70}, "RSI(7) 30/70"),
            ("rsi", {"period": 14, "oversold": 35, "overbought": 70}, "RSI(14) 35/70"),
            ("stochastic", {"kPeriod": 9, "dPeriod": 3, "oversold": 25, "overbought": 75}, "Stoch(9,3) 25/75"),
            ("stochastic", {"kPeriod": 14, "dPeriod": 3, "oversold": 20, "overbought": 80}, "Stoch(14,3) 20/80"),
            ("mfi", {"period": 10, "oversold": 25, "overbought": 75}, "MFI(10) 25/75"),
            ("mfi", {"period": 14, "oversold": 20, "overbought": 80}, "MFI(14) 20/80"),
            ("cci", {"period": 14, "buyLevel": -100, "sellLevel": 100}, "CCI(14) -100/100"),
            ("cci", {"period": 20, "buyLevel": -80, "sellLevel": 100}, "CCI(20) -80/100"),
            ("bb_rsi", {"bbPeriod": 20, "bbStd": 1.8, "rsiPeriod": 14, "rsiBuy": 35, "rsiSell": 70}, "BB(20,1.8σ) + RSI 35/70"),
            ("bb_rsi", {"bbPeriod": 20, "bbStd": 2.0, "rsiPeriod": 14, "rsiBuy": 40, "rsiSell": 75}, "BB(20,2.0σ) + RSI 40/75"),
            ("donchian", {"entryPeriod": 10, "exitPeriod": 5}, "DC 10/5"),
            ("donchian", {"entryPeriod": 20, "exitPeriod": 10}, "DC 20/10"),
            ("obv_trend", {"obvMaPeriod": 10, "priceMaPeriod": 10}, "OBV(10) + EMA(10)"),
            ("macd_trend", {"fast": 8, "slow": 17, "signal": 9, "trendPeriod": 50}, "MACD(8,17,9) + EMA50"),
        ],
    },
    "medium": {
        "label": "Trung hạn (1 năm)",
        "resolution": "D",
        "lookback_days": 365,
        "warmup_bars": 320,
        "description": "Khung Ngày (1 năm gần nhất) • Quét 18 chiến lược bám sóng trung hạn, lọc xu hướng & bắt nhịp chỉnh trên nhóm cổ phiếu HOSE.",
        "grid": [
            ("sma", {"fast": 10, "slow": 30}, "SMA 10/30"),
            ("sma", {"fast": 20, "slow": 50}, "SMA 20/50"),
            ("ema_cross", {"fast": 9, "slow": 50}, "EMA 9/50"),
            ("ema_cross", {"fast": 12, "slow": 50}, "EMA 12/50"),
            ("supertrend", {"atrPeriod": 10, "multiplier": 2.5}, "SuperTrend(10, 2.5×ATR)"),
            ("supertrend", {"atrPeriod": 14, "multiplier": 3.0}, "SuperTrend(14, 3.0×ATR)"),
            ("ichimoku", {"tenkan": 9, "kijun": 26, "senkouB": 52}, "Ichimoku 9/26/52"),
            ("ichimoku", {"tenkan": 7, "kijun": 22, "senkouB": 44}, "Ichimoku 7/22/44"),
            ("adx_dmi", {"period": 14, "adxThreshold": 25}, "ADX(14) ≥ 25"),
            ("adx_dmi", {"period": 14, "adxThreshold": 20}, "ADX(14) ≥ 20"),
            ("donchian", {"entryPeriod": 20, "exitPeriod": 10}, "DC 20/10"),
            ("donchian", {"entryPeriod": 40, "exitPeriod": 20}, "DC 40/20"),
            ("trend_pullback", {"trendPeriod": 100, "rsiPeriod": 5, "rsiBuy": 30, "exitMaPeriod": 10}, "SMA100 + RSI(5)≤30 / Exit10"),
            ("trend_pullback", {"trendPeriod": 50, "rsiPeriod": 5, "rsiBuy": 35, "exitMaPeriod": 10}, "SMA50 + RSI(5)≤35 / Exit10"),
            ("bb_rsi", {"bbPeriod": 20, "bbStd": 2.0, "rsiPeriod": 14, "rsiBuy": 35, "rsiSell": 70}, "BB(20,2.0σ) + RSI 35/70"),
            ("macd_trend", {"fast": 12, "slow": 26, "signal": 9, "trendPeriod": 50}, "MACD(12,26,9) + EMA50"),
            ("macd_trend", {"fast": 12, "slow": 26, "signal": 9, "trendPeriod": 100}, "MACD(12,26,9) + EMA100"),
            ("obv_trend", {"obvMaPeriod": 20, "priceMaPeriod": 20}, "OBV(20) + EMA(20)"),
        ],
    },
    "long": {
        "label": "Dài hạn (3 năm)",
        "resolution": "W",
        "lookback_days": 1095,
        "warmup_bars": 180,
        "description": "Khung Tuần (3 năm gần nhất) • Quét 18 chiến lược theo xu hướng lớn (SMA/EMA/Ichimoku/SuperTrend/MACD) để tối ưu tăng trưởng dài hạn.",
        "grid": [
            ("sma", {"fast": 5, "slow": 20}, "SMA 5/20"),
            ("sma", {"fast": 10, "slow": 30}, "SMA 10/30"),
            ("sma", {"fast": 10, "slow": 50}, "SMA 10/50"),
            ("ema_cross", {"fast": 5, "slow": 21}, "EMA 5/21"),
            ("ema_cross", {"fast": 9, "slow": 26}, "EMA 9/26"),
            ("ema_cross", {"fast": 12, "slow": 50}, "EMA 12/50"),
            ("supertrend", {"atrPeriod": 7, "multiplier": 2.0}, "SuperTrend(7, 2.0×ATR)"),
            ("supertrend", {"atrPeriod": 10, "multiplier": 2.5}, "SuperTrend(10, 2.5×ATR)"),
            ("supertrend", {"atrPeriod": 10, "multiplier": 3.0}, "SuperTrend(10, 3.0×ATR)"),
            ("ichimoku", {"tenkan": 9, "kijun": 26, "senkouB": 52}, "Ichimoku 9/26/52"),
            ("ichimoku", {"tenkan": 6, "kijun": 18, "senkouB": 36}, "Ichimoku 6/18/36"),
            ("donchian", {"entryPeriod": 10, "exitPeriod": 5}, "DC 10/5"),
            ("donchian", {"entryPeriod": 20, "exitPeriod": 10}, "DC 20/10"),
            ("adx_dmi", {"period": 14, "adxThreshold": 20}, "ADX(14) ≥ 20"),
            ("adx_dmi", {"period": 14, "adxThreshold": 25}, "ADX(14) ≥ 25"),
            ("macd_trend", {"fast": 8, "slow": 17, "signal": 9, "trendPeriod": 50}, "MACD(8,17,9) + EMA50"),
            ("macd_trend", {"fast": 12, "slow": 26, "signal": 9, "trendPeriod": 50}, "MACD(12,26,9) + EMA50"),
            ("obv_trend", {"obvMaPeriod": 10, "priceMaPeriod": 20}, "OBV(10) + EMA(20)"),
        ],
    },
}


def build_stock_universe(watchlist_path: Union[str, Path] = "watchlist.txt") -> list[str]:
    """Merge non-index watchlist symbols with the liquid HOSE stock universe."""
    wl = read_watchlist(watchlist_path) if Path(watchlist_path).exists() else []
    merged: list[str] = []
    seen: set[str] = set()
    for sym in [*wl, *DEFAULT_HOSE_UNIVERSE]:
        clean = sym.strip().upper()
        if not clean or is_index_symbol(clean) or clean in seen:
            continue
        seen.add(clean)
        merged.append(clean)
    return merged


def _round_hose_tick(price: float) -> float:
    """Round price to standard HOSE tick increment (10 / 50 / 100 VND)."""
    px = float(price)
    if px <= 0.0:
        return 0.0
    step = 10.0 if px < 10_000.0 else (50.0 if px < 50_000.0 else 100.0)
    return round(round(px / step) * step, 2)


def evaluate_stock_for_horizon(
    symbol: str,
    daily_df: pd.DataFrame,
    horizon: str,
    config: Optional[BacktestConfig] = None,
) -> Optional[dict[str, Any]]:
    """Optimize a single stock across curated strategies for the requested horizon."""
    h_key = horizon.strip().lower()
    if h_key not in HORIZON_SPECS:
        raise ValueError(f"Khung thời gian đề xuất không hợp lệ: {horizon!r}")
    if daily_df is None or daily_df.empty or is_index_symbol(symbol):
        return None

    spec = HORIZON_SPECS[h_key]
    res_code = spec["resolution"]
    daily_ordered = (
        daily_df.reset_index(drop=True)
        if daily_df["date"].is_monotonic_increasing
        else daily_df.sort_values("date").reset_index(drop=True)
    )
    if len(daily_ordered) < 20:
        return None

    latest_close = float(daily_ordered["close"].iloc[-1])
    prev_close = float(daily_ordered["close"].iloc[-2]) if len(daily_ordered) >= 2 else latest_close
    day_chg_pct = ((latest_close - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
    latest_date = pd.Timestamp(daily_ordered["date"].iloc[-1]).strftime("%Y-%m-%d")

    d_high = daily_ordered["high"].astype(float)
    d_low = daily_ordered["low"].astype(float)
    d_close = daily_ordered["close"].astype(float)
    d_prev_close = d_close.shift(1)
    tr_daily = pd.concat(
        [(d_high - d_low), (d_high - d_prev_close).abs(), (d_low - d_prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14_raw = tr_daily.rolling(14, min_periods=5).mean().iloc[-1]
    atr14 = float(atr14_raw) if pd.notna(atr14_raw) and float(atr14_raw) > 0.0 else latest_close * 0.025
    atr_pct14 = round((atr14 / latest_close) * 100.0, 2) if latest_close > 0 else 2.5

    target_df = resample_ohlcv(daily_ordered, res_code)
    if len(target_df) < 10:
        return None

    date_strs = pd.to_datetime(target_df["date"]).dt.strftime("%Y-%m-%d")
    end_ts = pd.Timestamp(date_strs.iloc[-1])
    earliest_ts = pd.Timestamp(date_strs.iloc[0])
    start_ts = max(earliest_ts, end_ts - pd.DateOffset(days=int(spec["lookback_days"])))
    resolved_start = start_ts.strftime("%Y-%m-%d")
    resolved_end = end_ts.strftime("%Y-%m-%d")

    mask = (date_strs >= resolved_start) & (date_strs <= resolved_end)
    window_dates = date_strs.loc[mask].reset_index(drop=True)
    if len(window_dates) < 5:
        return None

    resolved_start = str(window_dates.iloc[0])
    resolved_end = str(window_dates.iloc[-1])
    oos_idx = max(0, int(len(window_dates) * 0.70))
    oos_start_date = (
        str(window_dates.iloc[oos_idx]) if len(window_dates) - oos_idx >= 5 else resolved_start
    )

    matching_indices = target_df.index[mask]
    first_idx = int(matching_indices[0])
    last_idx = int(matching_indices[-1])
    start_slice = max(0, first_idx - int(spec["warmup_bars"]))
    work_df = target_df.iloc[start_slice : last_idx + 1].reset_index(drop=True)
    work_dates = date_strs.iloc[start_slice : last_idx + 1].reset_index(drop=True)

    base_cfg = config or BacktestConfig()
    cfg = BacktestConfig(
        initial_capital=base_cfg.initial_capital,
        buy_fee_pct=base_cfg.buy_fee_pct,
        sell_fee_pct=base_cfg.sell_fee_pct,
        sell_tax_pct=base_cfg.sell_tax_pct,
        slippage_pct=base_cfg.slippage_pct,
        lot_size=base_cfg.lot_size,
        settlement_bars=base_cfg.settlement_bars,
        limit_threshold=base_cfg.limit_threshold,
        resolution=res_code,
    )
    engine = BacktestEngine(cfg)

    evaluated: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for strat_key, params, label in spec["grid"]:
        strat = get_strategy(strat_key, params)
        res = engine.run(
            work_df,
            strat,
            start_date=resolved_start,
            end_date=resolved_end,
            lightweight=True,
            precomputed_dates=work_dates,
        )
        kpis = res.get("kpis")
        if not kpis:
            continue
        trades = res["trades"]
        trade_count = len(trades)
        closed_trades = [t for t in trades if t.get("status") == "Đã đóng"]
        win_count = sum(1 for t in closed_trades if float(t.get("pnl", 0.0)) > 0)
        loss_count = len(closed_trades) - win_count
        open_count = trade_count - len(closed_trades)
        in_position = bool(trades and str(trades[-1].get("status", "")).startswith("Đang mở"))

        row = {
            "strategy": strat_key,
            "strategyName": STRATEGY_LABELS.get(strat_key, strat.name),
            "params": params,
            "paramsLabel": label,
            "totalRet": round(float(kpis["totalRet"]), 2),
            "bhRet": round(float(kpis["bhRet"]), 2),
            "cagr": round(float(kpis["cagr"]), 2),
            "maxDd": round(float(kpis["maxDd"]), 2),
            "winRate": round(float(kpis["winRate"]), 1),
            "profitFactor": round(float(kpis["profitFactor"]), 2),
            "sharpe": round(float(kpis["sharpe"]), 2),
            "closedCount": int(kpis["closedCount"]),
            "tradeCount": trade_count,
            "winCount": win_count,
            "lossCount": loss_count,
            "openCount": open_count,
            "inPosition": in_position,
            "signal": res.get("nextSignal", "GIỮ"),
        }
        evaluated.append((row, res))

    if not evaluated:
        return None

    with_trades = [pair for pair in evaluated if pair[0]["tradeCount"] >= 1]
    pool = with_trades if with_trades else evaluated
    best_row, _ = max(
        pool,
        key=lambda pair: (
            pair[0]["totalRet"],
            pair[0]["sharpe"],
            pair[0]["profitFactor"],
            -abs(pair[0]["maxDd"]),
        ),
    )

    best_strat = get_strategy(best_row["strategy"], best_row["params"])
    oos_res = engine.run(
        work_df,
        best_strat,
        start_date=oos_start_date,
        end_date=resolved_end,
        lightweight=True,
        precomputed_dates=work_dates,
    )
    oos_ret = float(oos_res["kpis"]["totalRet"]) if oos_res.get("kpis") else 0.0

    alpha = round(best_row["totalRet"] - best_row["bhRet"], 2)
    sig = best_row["signal"]
    in_pos = best_row["inPosition"]
    if sig == "MUA":
        buy_low = _round_hose_tick(latest_close * 0.99)
        buy_high = _round_hose_tick(latest_close * 1.02)
        buy_ref = _round_hose_tick(latest_close)
        buy_note = "Canh mua mở cửa / quanh tham chiếu (tránh đuổi quá +2%)"
    elif sig == "GIỮ" and in_pos:
        pullback = max(latest_close * 0.95, min(latest_close * 0.99, latest_close - 0.75 * atr14))
        buy_low = _round_hose_tick(pullback)
        buy_high = _round_hose_tick(latest_close * 1.005)
        buy_ref = _round_hose_tick((buy_low + buy_high) / 2.0)
        buy_note = "Canh mua nhịp rung lắc / điều chỉnh quanh hỗ trợ ngắn hạn"
    elif sig == "GIỮ":
        support = max(latest_close * 0.94, min(latest_close * 0.985, latest_close - 0.90 * atr14))
        buy_low = _round_hose_tick(support)
        buy_high = _round_hose_tick(latest_close)
        buy_ref = _round_hose_tick((buy_low + buy_high) / 2.0)
        buy_note = "Chờ tích lũy vùng hỗ trợ hoặc tín hiệu MUA mới"
    else:  # BÁN
        buy_low = _round_hose_tick(latest_close * 0.92)
        buy_high = _round_hose_tick(latest_close * 0.96)
        buy_ref = _round_hose_tick(latest_close * 0.94)
        buy_note = "Đang có tín hiệu BÁN — Chưa mua ngay, chờ điều chỉnh & tín hiệu mới"

    buy_low = min(buy_low, buy_high)
    buy_ref = min(max(buy_ref, buy_low), buy_high)
    stop_loss = _round_hose_tick(buy_ref * 0.93)

    return {
        "symbol": symbol.strip().upper(),
        "latestDate": latest_date,
        "latestClose": round(latest_close, 2),
        "dayChgPct": round(day_chg_pct, 2),
        "atrPct14": atr_pct14,
        "buyPriceLow": buy_low,
        "buyPriceHigh": buy_high,
        "buyPriceRef": buy_ref,
        "buyPriceNote": buy_note,
        "stopLoss": stop_loss,
        "startDate": resolved_start,
        "endDate": resolved_end,
        "resolution": res_code,
        "bestStrategy": best_row["strategy"],
        "bestStrategyName": best_row["strategyName"],
        "params": best_row["params"],
        "paramsLabel": best_row["paramsLabel"],
        "totalRet": best_row["totalRet"],
        "bhRet": best_row["bhRet"],
        "alpha": alpha,
        "cagr": best_row["cagr"],
        "maxDd": best_row["maxDd"],
        "winRate": best_row["winRate"],
        "profitFactor": best_row["profitFactor"],
        "sharpe": best_row["sharpe"],
        "oosRetPct": round(oos_ret, 2),
        "tradeCount": best_row["tradeCount"],
        "closedCount": best_row["closedCount"],
        "winCount": best_row["winCount"],
        "lossCount": best_row["lossCount"],
        "openCount": best_row["openCount"],
        "inPosition": best_row["inPosition"],
        "signal": best_row["signal"],
    }


def _minmax_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if span <= 1e-9:
        return [0.5 for _ in values]
    return [(v - lo) / span for v in values]


def score_and_rank_candidates(
    candidates: list[dict[str, Any]],
    horizon: str,
    top_k: int = 5,
    config: Optional[BacktestConfig] = None,
) -> list[dict[str, Any]]:
    """Score optimized stock candidates and assign volatility-adjusted % NAV sizing."""
    if not candidates:
        return []

    ret_norm = _minmax_normalize([float(c["totalRet"]) for c in candidates])
    oos_norm = _minmax_normalize([float(c["oosRetPct"]) for c in candidates])
    sharpe_norm = _minmax_normalize([float(c["sharpe"]) for c in candidates])
    dd_norm = _minmax_normalize([-abs(float(c["maxDd"])) for c in candidates])
    wr_norm = _minmax_normalize([float(c["winRate"]) for c in candidates])

    scored: list[dict[str, Any]] = []
    for idx, item in enumerate(candidates):
        base_score = 100.0 * (
            0.40 * ret_norm[idx]
            + 0.20 * oos_norm[idx]
            + 0.15 * sharpe_norm[idx]
            + 0.15 * dd_norm[idx]
            + 0.10 * wr_norm[idx]
        )
        sig = item["signal"]
        adj = 5.0 if sig == "MUA" else (2.0 if (sig == "GIỮ" and item["inPosition"]) else (-4.0 if sig == "BÁN" else 0.0))
        final_score = round(max(0.0, min(100.0, base_score + adj)), 1)

        alpha = float(item["alpha"])
        alpha_txt = (
            f"vượt Buy & Hold {alpha:+.1f}%"
            if alpha >= 0
            else f"giữ ổn định ({item['totalRet']:+.1f}% vs B&H {item['bhRet']:+.1f}%)"
        )
        sig_note = (
            "Đang có tín hiệu MUA cho kỳ kế tiếp."
            if sig == "MUA"
            else (
                "Đang giữ vị thế mở từ nhịp tăng trước."
                if (sig == "GIỮ" and item["inPosition"])
                else (
                    "Đang có tín hiệu BÁN chốt lời/cơ cấu."
                    if sig == "BÁN"
                    else "Đứng ngoài chờ điểm kích hoạt mới."
                )
            )
        )
        reason = (
            f"Tối ưu nhất với {item['bestStrategyName']} ({item['paramsLabel']}): "
            f"đạt {item['totalRet']:+.1f}% ({alpha_txt}), OOS 30% cuối {item['oosRetPct']:+.1f}%, "
            f"MaxDD {item['maxDd']:.1f}%. {sig_note}"
        )
        scored.append({**item, "score": final_score, "reason": reason})

    scored.sort(
        key=lambda x: (x["score"], x["totalRet"], x["oosRetPct"], x["sharpe"]),
        reverse=True,
    )
    limited = scored[: max(1, int(top_k))]

    raw_weights: list[float] = []
    for item in limited:
        if item["signal"] == "BÁN":
            raw_weights.append(0.0)
        else:
            vol_clamped = max(1.2, min(6.0, float(item.get("atrPct14", 2.5))))
            sig_mult = 1.15 if item["signal"] == "MUA" else (1.0 if item["inPosition"] else 0.85)
            raw_weights.append((max(float(item["score"]), 20.0) / 100.0) * sig_mult / vol_clamped)

    active_indices = [i for i, w in enumerate(raw_weights) if w > 0.0]
    nav_pcts = [0] * len(limited)
    sum_w = sum(raw_weights)
    if sum_w > 0.0 and active_indices:
        target_total = min(90.0, 20.0 * len(active_indices))
        for i in active_indices:
            pct = round(target_total * (raw_weights[i] / sum_w))
            nav_pcts[i] = max(5, min(25, int(pct)))
        while sum(nav_pcts) > 95:
            largest_i = max(active_indices, key=lambda idx: nav_pcts[idx])
            if nav_pcts[largest_i] <= 5:
                break
            nav_pcts[largest_i] -= 1

    cfg = config or BacktestConfig()
    capital = float(cfg.initial_capital)
    buy_fee_rate = float(cfg.buy_fee_pct) / 100.0
    lot_size = int(cfg.lot_size)

    ranked: list[dict[str, Any]] = []
    for rank_idx, row in enumerate(limited, start=1):
        nav_pct = int(nav_pcts[rank_idx - 1])
        alloc_vnd = int(round(capital * (nav_pct / 100.0)))
        buy_ref = float(row.get("buyPriceRef") or row["latestClose"])
        unit_cost = buy_ref * (1.0 + buy_fee_rate)
        shares = (
            int((alloc_vnd + 1e-9) // (unit_cost * lot_size)) * lot_size
            if (nav_pct > 0 and unit_cost > 0)
            else 0
        )
        ranked.append(
            {
                **row,
                "rank": rank_idx,
                "navPct": nav_pct,
                "suggestedAllocVnd": alloc_vnd,
                "suggestedShares": shares,
            }
        )
    return ranked


def recommend_top_stocks(
    horizon: str = "short",
    top_k: int = 5,
    config: Optional[BacktestConfig] = None,
    watchlist_path: Union[str, Path] = "watchlist.txt",
    cache_dir: Union[str, Path] = "data_cache",
    force_refresh: bool = False,
    preloaded_dfs: Optional[dict[str, pd.DataFrame]] = None,
) -> dict[str, Any]:
    """Scan liquid HOSE stocks, optimize strategy per stock for the horizon, and return Top K."""
    t0 = time.perf_counter()
    h_key = (horizon or "short").strip().lower()
    if h_key not in HORIZON_SPECS:
        raise ValueError(f"Khung thời gian không hợp lệ: {horizon!r}. Hỗ trợ: short, medium, long.")

    spec = HORIZON_SPECS[h_key]
    loaded_data: dict[str, pd.DataFrame] = {}

    if preloaded_dfs is not None:
        for sym, df in preloaded_dfs.items():
            clean = sym.strip().upper()
            if clean and not is_index_symbol(clean) and df is not None and not df.empty:
                loaded_data[clean] = df
    else:
        universe = build_stock_universe(watchlist_path)

        def _fetch_one(sym: str) -> tuple[str, Optional[pd.DataFrame]]:
            try:
                return sym, load_data(
                    sym,
                    resolution="D",
                    force_refresh=force_refresh,
                    cache_dir=cache_dir,
                )
            except Exception:
                return sym, None

        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(_fetch_one, s) for s in universe]
            for fut in as_completed(futures):
                sym, df = fut.result()
                if df is not None and not df.empty:
                    loaded_data[sym] = df

    candidates: list[dict[str, Any]] = []
    for sym, daily_df in loaded_data.items():
        res = evaluate_stock_for_horizon(sym, daily_df, h_key, config=config)
        if res is not None:
            candidates.append(res)

    if not candidates:
        raise ValueError("Không đủ dữ liệu cổ phiếu hợp lệ để phân tích đề xuất.")

    ranked = score_and_rank_candidates(candidates, h_key, top_k=top_k, config=config)
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))

    return {
        "horizon": h_key,
        "horizonLabel": spec["label"],
        "resolution": spec["resolution"],
        "description": spec["description"],
        "universeSource": "Watchlist hiện tại + Rổ 15 cổ phiếu thanh khoản cao HOSE (VN30)",
        "universeSymbols": list(loaded_data.keys()),
        "universeCount": len(candidates),
        "strategiesPerStock": len(spec["grid"]),
        "totalEvaluations": len(candidates) * len(spec["grid"]),
        "totalAllocatedNavPct": sum(int(r["navPct"]) for r in ranked),
        "elapsedMs": elapsed_ms,
        "recommendations": ranked,
    }
