from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.metrics import compute_drawdown_series, compute_kpis
from src.strategies import BaseStrategy, get_strategy


@dataclass
class BacktestConfig:
    initial_capital: float = 100_000_000.0
    buy_fee_pct: float = 0.15
    sell_fee_pct: float = 0.15
    sell_tax_pct: float = 0.10
    slippage_pct: float = 0.00
    lot_size: int = 100
    settlement_bars: int = 3  # T+2.5 daily -> sellable from i + 3
    limit_threshold: float = 0.068  # HOSE ±7% ceiling/floor check
    resolution: str = "D"


def _clean_float_list(series: pd.Series) -> list[Optional[float]]:
    out: list[Optional[float]] = []
    for val in series.tolist():
        if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            out.append(None)
        else:
            out.append(round(float(val), 4))
    return out


class BacktestEngine:
    """Vietnam Stock Market Backtest Engine enforcing all 6 HOSE/VN rules."""

    def __init__(self, config: Optional[BacktestConfig] = None) -> None:
        self.config = config or BacktestConfig()

    def run(
        self,
        df: pd.DataFrame,
        strategy: BaseStrategy,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        lightweight: bool = False,
        precomputed_dates: Optional[pd.Series] = None,
    ) -> dict[str, Any]:
        if df.empty:
            raise ValueError("Dữ liệu đầu vào rỗng.")

        full_df = df.reset_index(drop=True) if df["date"].is_monotonic_increasing else df.sort_values("date").reset_index(drop=True)

        # Compute strategy indicators & signals on full history first (warm-up accurate)
        raw_signals, raw_indicators = strategy.generate_signals(full_df)

        # Slice to requested backtest window [start_date, end_date]
        date_strs = (
            precomputed_dates
            if precomputed_dates is not None and len(precomputed_dates) == len(full_df)
            else pd.to_datetime(full_df["date"]).dt.strftime("%Y-%m-%d")
        )
        mask = pd.Series(True, index=full_df.index)
        if start_date:
            mask &= date_strs >= start_date
        if end_date:
            mask &= date_strs <= end_date

        sliced_df = full_df.loc[mask].reset_index(drop=True)
        sliced_signals = raw_signals.loc[mask].reset_index(drop=True).astype(int)
        sliced_dates = date_strs.loc[mask].reset_index(drop=True).tolist()

        sliced_indicators: dict[str, Any] = {}
        if not lightweight:
            for k, v in raw_indicators.items():
                if isinstance(v, pd.Series):
                    sliced_indicators[k] = _clean_float_list(v.loc[mask].reset_index(drop=True))
                else:
                    sliced_indicators[k] = v

        if len(sliced_df) < 2:
            return {
                "bars": [],
                "trades": [],
                "equityCurve": [],
                "bhCurve": [],
                "drawdown": [],
                "bhDrawdown": [],
                "indicators": sliced_indicators,
                "buyMarkers": [],
                "sellMarkers": [],
                "kpis": None,
                "nextSignal": "GIỮ",
            }

        cfg = self.config
        res_code = (cfg.resolution or "D").strip().upper()
        is_daily = res_code == "D"
        effective_settlement = cfg.settlement_bars if is_daily else 1
        bars_per_year = 252 if is_daily else (52 if res_code == "W" else 12)

        buy_fee_rate = cfg.buy_fee_pct / 100.0
        sell_fee_rate = cfg.sell_fee_pct / 100.0
        sell_tax_rate = cfg.sell_tax_pct / 100.0
        slip_rate = cfg.slippage_pct / 100.0

        opens = sliced_df["open"].astype(float).to_numpy()
        highs = sliced_df["high"].astype(float).to_numpy()
        lows = sliced_df["low"].astype(float).to_numpy()
        closes = sliced_df["close"].astype(float).to_numpy()
        volumes = sliced_df["volume"].astype(float).to_numpy()
        sig_arr = sliced_signals.to_numpy()

        cash = float(cfg.initial_capital)
        shares = 0
        buy_bar_idx = -1
        pending_order = 0  # +1 buy, -1 sell, 0 none
        open_trade: Optional[dict[str, Any]] = None
        total_fees_paid = 0.0

        trades: list[dict[str, Any]] = []
        equity_curve: list[float] = []
        buy_markers: list[dict[str, Any]] = []
        sell_markers: list[dict[str, Any]] = []

        # Buy & Hold benchmark (lot-100 on bar 0 Open)
        bh_price0 = float(opens[0]) * (1.0 + slip_rate)
        bh_unit_cost = bh_price0 * (1.0 + buy_fee_rate)
        bh_shares = int((cfg.initial_capital + 1e-9) // (bh_unit_cost * cfg.lot_size)) * cfg.lot_size if bh_unit_cost > 0 else 0
        bh_cash = cfg.initial_capital - bh_shares * bh_unit_cost
        bh_curve: list[float] = []

        n = len(sliced_df)
        for i in range(n):
            open_i = float(opens[i])
            high_i = float(highs[i])
            low_i = float(lows[i])
            close_i = float(closes[i])
            prev_close = float(closes[i - 1]) if i > 0 else open_i
            date_i = sliced_dates[i]

            # Execute pending order generated at Close(i - 1) on Open(i) (Rule 4: Zero Look-ahead)
            if pending_order == 1 and shares == 0:
                pct_from_prev = (open_i - prev_close) / prev_close if prev_close > 0 else 0.0
                # Rule 6: Reject Buy when locked at HOSE ceiling (daily bars)
                is_ceiling_locked = is_daily and (open_i >= high_i - 1e-6) and (pct_from_prev >= cfg.limit_threshold)

                if not is_ceiling_locked and open_i > 0:
                    exec_price = open_i * (1.0 + slip_rate)
                    unit_cost = exec_price * (1.0 + buy_fee_rate)
                    max_lots = int((cash + 1e-9) // (unit_cost * cfg.lot_size))
                    max_shares = max_lots * cfg.lot_size  # Rule 2: Lot 100

                    if max_shares >= cfg.lot_size:
                        gross = max_shares * exec_price
                        buy_fee = gross * buy_fee_rate
                        cash -= gross + buy_fee
                        shares = max_shares
                        buy_bar_idx = i
                        total_fees_paid += buy_fee
                        open_trade = {
                            "id": len(trades) + 1,
                            "buyDate": date_i,
                            "buyPrice": round(exec_price, 2),
                            "shares": max_shares,
                            "buyFee": buy_fee,
                            "buyBarIdx": i,
                        }
                        if not lightweight:
                            buy_markers.append(
                                {
                                    "idx": i,
                                    "type": "MUA",
                                    "date": date_i,
                                    "price": round(exec_price, 2),
                                    "shares": max_shares,
                                }
                            )
                pending_order = 0

            elif pending_order == -1 and shares > 0:
                # Rule 3: T+2.5 settlement -> sellable only from buy_bar_idx + effective_settlement
                if i >= buy_bar_idx + effective_settlement:
                    pct_from_prev = (open_i - prev_close) / prev_close if prev_close > 0 else 0.0
                    # Rule 6: Reject Sell when locked at HOSE floor and push to next session (daily bars)
                    is_floor_locked = is_daily and (open_i <= low_i + 1e-6) and (pct_from_prev <= -cfg.limit_threshold)

                    if not is_floor_locked and open_i > 0:
                        exec_price = open_i * (1.0 - slip_rate)
                        gross = shares * exec_price
                        sell_fee = gross * sell_fee_rate
                        sell_tax = gross * sell_tax_rate
                        net_proceeds = gross - sell_fee - sell_tax
                        assert open_trade is not None
                        total_cost = open_trade["shares"] * open_trade["buyPrice"] + open_trade["buyFee"]
                        pnl = net_proceeds - total_cost
                        pnl_pct = (pnl / total_cost) * 100.0 if total_cost > 0 else 0.0
                        fees = open_trade["buyFee"] + sell_fee + sell_tax
                        total_fees_paid += sell_fee + sell_tax

                        cash += net_proceeds
                        trades.append(
                            {
                                "id": open_trade["id"],
                                "buyDate": open_trade["buyDate"],
                                "buyPrice": round(open_trade["buyPrice"], 2),
                                "sellDate": date_i,
                                "sellPrice": round(exec_price, 2),
                                "shares": open_trade["shares"],
                                "holdingDays": i - open_trade["buyBarIdx"],
                                "fees": round(fees, 2),
                                "pnl": round(pnl, 2),
                                "pnlPct": round(pnl_pct, 4),
                                "status": "Đã đóng",
                            }
                        )
                        if not lightweight:
                            sell_markers.append(
                                {
                                    "idx": i,
                                    "type": "BÁN",
                                    "date": date_i,
                                    "price": round(exec_price, 2),
                                    "pnl": round(pnl, 2),
                                    "pnlPct": round(pnl_pct, 2),
                                }
                            )
                        shares = 0
                        open_trade = None
                        pending_order = 0

            # End-of-day portfolio valuation
            equity_curve.append(round(cash + shares * close_i, 2))
            bh_curve.append(round(bh_cash + bh_shares * close_i, 2))

            # Evaluate signal at Close(i) for execution at Open(i + 1) (Rule 1: Long-only)
            sig = int(sig_arr[i])
            if sig == 1 and shares == 0:
                pending_order = 1
            elif sig == -1 and shares > 0:
                pending_order = -1

        # Include unrealized open position in trade log if still holding at end
        if open_trade is not None and shares > 0:
            last_close = float(closes[-1])
            mark_value = shares * last_close * (1.0 - sell_fee_rate - sell_tax_rate)
            total_cost = open_trade["shares"] * open_trade["buyPrice"] + open_trade["buyFee"]
            pnl = mark_value - total_cost
            pnl_pct = (pnl / total_cost) * 100.0 if total_cost > 0 else 0.0
            held_days = (n - 1) - open_trade["buyBarIdx"]
            trades.append(
                {
                    "id": open_trade["id"],
                    "buyDate": open_trade["buyDate"],
                    "buyPrice": round(open_trade["buyPrice"], 2),
                    "sellDate": "Đang nắm giữ",
                    "sellPrice": round(last_close, 2),
                    "shares": open_trade["shares"],
                    "holdingDays": held_days,
                    "fees": round(open_trade["buyFee"], 2),
                    "pnl": round(pnl, 2),
                    "pnlPct": round(pnl_pct, 4),
                    "status": f"Đang mở (T+{held_days})",
                }
            )

        drawdown = [round(x, 4) for x in compute_drawdown_series(equity_curve)]
        bh_drawdown = [round(x, 4) for x in compute_drawdown_series(bh_curve)]
        kpis = compute_kpis(
            initial_capital=cfg.initial_capital,
            equity_curve=equity_curve,
            bh_curve=bh_curve,
            drawdown=drawdown,
            bh_drawdown=bh_drawdown,
            trades=trades,
            total_fees_paid=total_fees_paid,
            num_bars=n,
            bars_per_year=bars_per_year,
        )

        last_sig = int(sig_arr[-1])
        next_signal = "MUA" if last_sig == 1 else ("BÁN" if last_sig == -1 else "GIỮ")

        bars_out = (
            []
            if lightweight
            else [
                {
                    "date": sliced_dates[i],
                    "open": round(float(opens[i]), 2),
                    "high": round(float(highs[i]), 2),
                    "low": round(float(lows[i]), 2),
                    "close": round(float(closes[i]), 2),
                    "volume": int(round(float(volumes[i]))),
                }
                for i in range(n)
            ]
        )

        return {
            "bars": bars_out,
            "trades": trades,
            "equityCurve": equity_curve,
            "bhCurve": bh_curve,
            "drawdown": drawdown,
            "bhDrawdown": bh_drawdown,
            "indicators": sliced_indicators,
            "buyMarkers": buy_markers,
            "sellMarkers": sell_markers,
            "kpis": kpis,
            "nextSignal": next_signal,
        }


def run_backtest(
    df: pd.DataFrame,
    strategy_key: str,
    params: Optional[dict[str, Any]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    config: Optional[BacktestConfig] = None,
) -> dict[str, Any]:
    """Convenience wrapper executing BacktestEngine with strategy key & params."""
    strategy = get_strategy(strategy_key, params)
    engine = BacktestEngine(config=config)
    return engine.run(df=df, strategy=strategy, start_date=start_date, end_date=end_date)
