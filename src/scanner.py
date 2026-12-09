from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

from src.data_loader import is_index_symbol, load_data, read_watchlist
from src.engine import BacktestConfig, run_backtest


def scan_watchlist(
    strategy_key: str = "sma",
    params: Optional[dict[str, Any]] = None,
    alloc_capital: float = 50_000_000.0,
    capital: float = 100_000_000.0,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    buy_fee_pct: float = 0.15,
    sell_fee_pct: float = 0.15,
    sell_tax_pct: float = 0.10,
    slippage_pct: float = 0.00,
    watchlist_path: Union[str, Path] = "watchlist.txt",
    cache_dir: Union[str, Path] = "data_cache",
    force_refresh: bool = False,
    resolution: str = "D",
) -> list[dict[str, Any]]:
    """Scan every ticker in watchlist.txt for next-session signal and historical reliability."""
    symbols = read_watchlist(watchlist_path)
    res_code = (resolution or "D").strip().upper()
    cfg = BacktestConfig(
        initial_capital=capital,
        buy_fee_pct=buy_fee_pct,
        sell_fee_pct=sell_fee_pct,
        sell_tax_pct=sell_tax_pct,
        slippage_pct=slippage_pct,
        resolution=res_code,
    )
    buy_fee_rate = buy_fee_pct / 100.0

    rows: list[dict[str, Any]] = []
    for sym in symbols:
        try:
            df = load_data(sym, resolution=res_code, force_refresh=force_refresh, cache_dir=cache_dir)
            res = run_backtest(
                df=df,
                strategy_key=strategy_key,
                params=params,
                start_date=start_date,
                end_date=end_date,
                config=cfg,
            )
            bars = res["bars"]
            if not bars:
                continue
            last_bar = bars[-1]
            prev_bar = bars[-2] if len(bars) >= 2 else last_bar
            day_chg = (
                ((last_bar["close"] - prev_bar["close"]) / prev_bar["close"]) * 100.0
                if prev_bar["close"] > 0
                else 0.0
            )
            is_idx = is_index_symbol(sym)
            close_price = float(last_bar["close"])
            stop_loss = None if is_idx else round(close_price * 0.93, 2)
            unit_cost = close_price * (1.0 + buy_fee_rate)
            suggested_shares = (
                None
                if is_idx or unit_cost <= 0
                else int((alloc_capital + 1e-9) // (unit_cost * 100.0)) * 100
            )
            kpis = res["kpis"] or {}

            rows.append(
                {
                    "symbol": sym,
                    "isIndex": is_idx,
                    "date": last_bar["date"],
                    "close": close_price,
                    "dayChg": round(day_chg, 2),
                    "signal": res["nextSignal"],
                    "winRate": round(float(kpis.get("winRate", 0.0)), 2),
                    "profitFactor": round(float(kpis.get("profitFactor", 0.0)), 2),
                    "totalRet": round(float(kpis.get("totalRet", 0.0)), 2),
                    "stopLoss": stop_loss,
                    "suggestedShares": suggested_shares,
                    "error": None,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "symbol": sym,
                    "isIndex": is_index_symbol(sym),
                    "date": "",
                    "close": 0.0,
                    "dayChg": 0.0,
                    "signal": "GIỮ",
                    "winRate": 0.0,
                    "profitFactor": 0.0,
                    "totalRet": 0.0,
                    "stopLoss": None,
                    "suggestedShares": None,
                    "error": str(exc),
                }
            )
    return rows
