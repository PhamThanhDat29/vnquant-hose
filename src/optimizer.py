from __future__ import annotations

import time
from typing import Any, Optional

import pandas as pd

from src.engine import BacktestConfig, BacktestEngine
from src.strategies import get_strategy

STRATEGY_LABELS = {
    "sma": "SMA Crossover",
    "rsi": "RSI Mean Reversion",
    "donchian": "Donchian Breakout",
    "trend_pullback": "Trend Pullback (SMA+RSI)",
    "bb_rsi": "Bollinger + RSI",
    "macd_trend": "MACD + Trend EMA",
}


def build_param_grid(strategy_filter: str = "all") -> list[tuple[str, dict[str, Any], str]]:
    """Build curated parameter combinations for all 6 strategies (or one selected family)."""
    filt = (strategy_filter or "all").strip().lower()
    grid: list[tuple[str, dict[str, Any], str]] = []

    if filt in {"all", "sma"}:
        for fast in (5, 10, 15, 20):
            for slow in (20, 30, 50, 100):
                if fast < slow:
                    grid.append(("sma", {"fast": fast, "slow": slow}, f"SMA {fast}/{slow}"))

    if filt in {"all", "rsi"}:
        for period in (7, 14, 21):
            for oversold, overbought in ((25, 70), (30, 70), (30, 75), (35, 70)):
                grid.append(
                    (
                        "rsi",
                        {"period": period, "oversold": oversold, "overbought": overbought},
                        f"RSI({period}) {oversold}/{overbought}",
                    )
                )

    if filt in {"all", "donchian"}:
        for entry in (10, 20, 30, 40, 55):
            for exit_p in (5, 10, 20):
                if exit_p <= entry:
                    grid.append(
                        (
                            "donchian",
                            {"entryPeriod": entry, "exitPeriod": exit_p},
                            f"DC {entry}/{exit_p}",
                        )
                    )

    if filt in {"all", "trend_pullback"}:
        for trend_p in (50, 100, 150):
            for rsi_p in (3, 5):
                for rsi_buy in (25, 30, 35):
                    grid.append(
                        (
                            "trend_pullback",
                            {
                                "trendPeriod": trend_p,
                                "rsiPeriod": rsi_p,
                                "rsiBuy": rsi_buy,
                                "exitMaPeriod": 10,
                            },
                            f"SMA{trend_p} + RSI({rsi_p})≤{rsi_buy} / Exit10",
                        )
                    )

    if filt in {"all", "bb_rsi"}:
        for bb_p in (15, 20):
            for bb_std in (1.8, 2.0, 2.2):
                for rsi_buy, rsi_sell in ((30, 70), (35, 70), (40, 75)):
                    grid.append(
                        (
                            "bb_rsi",
                            {
                                "bbPeriod": bb_p,
                                "bbStd": bb_std,
                                "rsiPeriod": 14,
                                "rsiBuy": rsi_buy,
                                "rsiSell": rsi_sell,
                            },
                            f"BB({bb_p},{bb_std}σ) + RSI {rsi_buy}/{rsi_sell}",
                        )
                    )

    if filt in {"all", "macd_trend"}:
        for fast, slow, sig in ((8, 17, 9), (12, 26, 9), (10, 20, 7)):
            for trend_p in (50, 100, 150, 200):
                grid.append(
                    (
                        "macd_trend",
                        {
                            "fast": fast,
                            "slow": slow,
                            "signal": sig,
                            "trendPeriod": trend_p,
                        },
                        f"MACD({fast},{slow},{sig}) + EMA{trend_p}",
                    )
                )

    if not grid:
        raise ValueError(f"Không có cấu hình hợp lệ cho bộ lọc chiến lược: {strategy_filter!r}")
    return grid


def _metric_sort_key(row: dict[str, Any], metric: str) -> tuple[float, float, float, float]:
    val = float(row.get(metric, 0.0))
    return (
        val,
        float(row["totalRet"]),
        float(row["sharpe"]),
        -abs(float(row["maxDd"])),
    )


def run_strategy_analysis(
    df: pd.DataFrame,
    symbol: str = "FPT",
    resolution: str = "D",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    metric: str = "totalRet",
    strategy_filter: str = "all",
    min_trades: int = 1,
    top_n: int = 15,
    config: Optional[BacktestConfig] = None,
) -> dict[str, Any]:
    """
    Evaluate curated parameter grids across all 6 strategies to identify the highest-performing
    indicator & parameter configuration alongside Buy & Hold and 30% out-of-sample check.
    """
    t0 = time.perf_counter()
    if df.empty:
        raise ValueError("Dữ liệu đầu vào rỗng.")

    ordered = df.sort_values("date").reset_index(drop=True)
    date_strs = pd.to_datetime(ordered["date"]).dt.strftime("%Y-%m-%d")
    mask = pd.Series(True, index=ordered.index)
    if start_date:
        mask &= date_strs >= start_date
    if end_date:
        mask &= date_strs <= end_date

    window_dates = date_strs.loc[mask].reset_index(drop=True)
    if len(window_dates) < 5:
        raise ValueError("Khoảng ngày đã chọn không đủ dữ liệu để phân tích tối ưu (< 5 phiên).")

    matching_indices = ordered.index[mask]
    first_idx = int(matching_indices[0])
    last_idx = int(matching_indices[-1])
    work_df = ordered.iloc[max(0, first_idx - 500) : last_idx + 1].reset_index(drop=True)

    resolved_start = str(window_dates.iloc[0])
    resolved_end = str(window_dates.iloc[-1])
    oos_idx = max(0, int(len(window_dates) * 0.70))
    oos_start_date = str(window_dates.iloc[oos_idx]) if len(window_dates) - oos_idx >= 5 else resolved_start

    cfg = config or BacktestConfig(resolution=resolution)
    engine = BacktestEngine(cfg)
    grid = build_param_grid(strategy_filter)

    valid_metrics = {"totalRet", "sharpe", "profitFactor", "calmar"}
    sort_metric = metric if metric in valid_metrics else "totalRet"
    min_tr = max(0, int(min_trades))
    top_n = max(1, min(50, int(top_n)))

    all_rows: list[dict[str, Any]] = []
    benchmark: Optional[dict[str, Any]] = None

    for strat_key, params, label in grid:
        strat = get_strategy(strat_key, params)
        res = engine.run(
            work_df,
            strat,
            start_date=resolved_start,
            end_date=resolved_end,
            lightweight=True,
        )
        kpis = res.get("kpis")
        if not kpis:
            continue

        if benchmark is None:
            benchmark = {
                "bhRet": float(kpis["bhRet"]),
                "bhCagr": float(kpis["bhCagr"]),
                "bhMaxDd": float(kpis["bhMaxDd"]),
                "bhSharpe": float(kpis["bhSharpe"]),
            }

        cagr = float(kpis["cagr"])
        max_dd = float(kpis["maxDd"])
        calmar = round(cagr / abs(max_dd), 4) if max_dd < -0.5 else round(cagr, 4)
        trade_count = len(res["trades"])

        all_rows.append(
            {
                "strategy": strat_key,
                "strategyName": STRATEGY_LABELS.get(strat_key, strat.name),
                "params": params,
                "paramsLabel": label,
                "totalRet": round(float(kpis["totalRet"]), 2),
                "cagr": round(cagr, 2),
                "maxDd": round(max_dd, 2),
                "winRate": round(float(kpis["winRate"]), 1),
                "profitFactor": round(float(kpis["profitFactor"]), 2),
                "sharpe": round(float(kpis["sharpe"]), 2),
                "calmar": calmar,
                "totalFeesPaid": round(float(kpis["totalFeesPaid"]), 0),
                "closedCount": int(kpis["closedCount"]),
                "tradeCount": trade_count,
            }
        )

    if not all_rows:
        raise ValueError("Không có kết quả backtest hợp lệ.")

    filtered = [r for r in all_rows if r["tradeCount"] >= min_tr]
    relaxed_min_trades = False
    if not filtered:
        filtered = all_rows
        relaxed_min_trades = True

    ranked = sorted(filtered, key=lambda r: _metric_sort_key(r, sort_metric), reverse=True)
    leaderboard: list[dict[str, Any]] = []

    for idx, row in enumerate(ranked[:top_n], start=1):
        strat = get_strategy(row["strategy"], row["params"])
        oos_res = engine.run(
            work_df,
            strat,
            start_date=oos_start_date,
            end_date=resolved_end,
            lightweight=True,
        )
        oos_ret = float(oos_res["kpis"]["totalRet"]) if oos_res.get("kpis") else 0.0
        entry = {**row, "rank": idx, "oosRetPct": round(oos_ret, 2)}
        leaderboard.append(entry)

    # Best configuration per strategy family
    best_by_strat: dict[str, dict[str, Any]] = {}
    for row in ranked:
        sk = row["strategy"]
        if sk not in best_by_strat:
            best_by_strat[sk] = row

    by_strategy = sorted(
        best_by_strat.values(),
        key=lambda r: _metric_sort_key(r, sort_metric),
        reverse=True,
    )

    scatter_points = [
        {
            "strategy": r["strategy"],
            "strategyName": r["strategyName"],
            "paramsLabel": r["paramsLabel"],
            "totalRet": r["totalRet"],
            "maxDd": r["maxDd"],
            "sharpe": r["sharpe"],
            "winRate": r["winRate"],
            "tradeCount": r["tradeCount"],
        }
        for r in all_rows
    ]

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    return {
        "symbol": symbol.strip().upper(),
        "resolution": (resolution or "D").strip().upper(),
        "startDate": resolved_start,
        "endDate": resolved_end,
        "oosStartDate": oos_start_date,
        "metric": sort_metric,
        "strategyFilter": strategy_filter,
        "minTrades": min_tr,
        "relaxedMinTrades": relaxed_min_trades,
        "evaluatedCount": len(all_rows),
        "elapsedMs": elapsed_ms,
        "benchmark": benchmark,
        "best": leaderboard[0] if leaderboard else None,
        "byStrategy": by_strategy,
        "leaderboard": leaderboard,
        "scatterPoints": scatter_points,
    }
