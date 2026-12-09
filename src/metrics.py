from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_drawdown_series(curve: list[float]) -> list[float]:
    """Compute percentage drawdown series (<= 0.0) from an equity curve."""
    peak = -math.inf
    dd: list[float] = []
    for val in curve:
        if val > peak:
            peak = val
        if peak > 0:
            dd.append(((val - peak) / peak) * 100.0)
        else:
            dd.append(0.0)
    return dd


def compute_sharpe(curve: list[float], trading_days: int = 252) -> float:
    """Compute annualized Sharpe ratio (risk-free = 0) from daily equity curve."""
    if len(curve) < 2:
        return 0.0
    arr = np.asarray(curve, dtype=float)
    prev = arr[:-1]
    valid = prev > 0
    if not np.any(valid):
        return 0.0
    rets = (arr[1:][valid] - prev[valid]) / prev[valid]
    if len(rets) < 2:
        return 0.0
    std = float(np.std(rets, ddof=0))
    if std <= 1e-12:
        return 0.0
    return float((np.mean(rets) / std) * math.sqrt(trading_days))


def compute_kpis(
    initial_capital: float,
    equity_curve: list[float],
    bh_curve: list[float],
    drawdown: list[float],
    bh_drawdown: list[float],
    trades: list[dict[str, Any]],
    total_fees_paid: float,
    num_bars: int,
    bars_per_year: int = 252,
) -> dict[str, Any]:
    """Compute strategy performance KPIs alongside Buy & Hold benchmark."""
    if not equity_curve or initial_capital <= 0:
        return {
            "totalRet": 0.0,
            "bhRet": 0.0,
            "cagr": 0.0,
            "bhCagr": 0.0,
            "maxDd": 0.0,
            "bhMaxDd": 0.0,
            "winRate": 0.0,
            "profitFactor": 0.0,
            "bhProfitFactor": "—",
            "sharpe": 0.0,
            "bhSharpe": 0.0,
            "totalFeesPaid": 0.0,
            "closedCount": 0,
        }

    final_eq = float(equity_curve[-1])
    final_bh = float(bh_curve[-1]) if bh_curve else initial_capital

    total_ret = ((final_eq - initial_capital) / initial_capital) * 100.0
    bh_ret = ((final_bh - initial_capital) / initial_capital) * 100.0

    years = max(num_bars / float(bars_per_year), 1.0 / float(bars_per_year))
    cagr = (math.pow(max(final_eq / initial_capital, 1e-6), 1.0 / years) - 1.0) * 100.0
    bh_cagr = (math.pow(max(final_bh / initial_capital, 1e-6), 1.0 / years) - 1.0) * 100.0

    max_dd = float(min(drawdown)) if drawdown else 0.0
    bh_max_dd = float(min(bh_drawdown)) if bh_drawdown else 0.0

    closed = [t for t in trades if t.get("status") == "Đã đóng"]
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]

    win_rate = (len(wins) / len(closed)) * 100.0 if closed else 0.0
    gross_profit = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = 9.99
    else:
        profit_factor = 0.0

    return {
        "totalRet": round(total_ret, 4),
        "bhRet": round(bh_ret, 4),
        "cagr": round(cagr, 4),
        "bhCagr": round(bh_cagr, 4),
        "maxDd": round(max_dd, 4),
        "bhMaxDd": round(bh_max_dd, 4),
        "winRate": round(win_rate, 2),
        "profitFactor": round(float(profit_factor), 4),
        "bhProfitFactor": "—" if bh_ret >= 0 else "0.00",
        "sharpe": round(compute_sharpe(equity_curve, trading_days=bars_per_year), 4),
        "bhSharpe": round(compute_sharpe(bh_curve, trading_days=bars_per_year), 4),
        "totalFeesPaid": round(float(total_fees_paid), 2),
        "closedCount": len(closed),
    }
