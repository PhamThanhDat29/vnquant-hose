from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np
import pandas as pd

_OPT_LOCK = threading.Lock()
_OPT_CACHE: dict[tuple[str, str, int], dict[str, Any]] = {}


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def _rsi(s: pd.Series, period: int = 14) -> pd.Series:
    d = s.diff().fillna(0.0)
    up = d.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    dn = (-d.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    return 100.0 - (100.0 / (1.0 + up / (dn + 1e-9)))


def _atr(h: pd.Series, l: pd.Series, c: pd.Series, period: int = 14) -> pd.Series:
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def _supertrend_bullish(h: pd.Series, l: pd.Series, c: pd.Series, period: int = 14, mult: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    atr = _atr(h, l, c, period).to_numpy(dtype=float)
    hl2 = ((h + l) / 2.0).to_numpy(dtype=float)
    c_arr = c.to_numpy(dtype=float)
    n = len(c_arr)

    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    bull = np.ones(n, dtype=bool)
    trend_line = np.copy(lower)

    for i in range(1, n):
        if not np.isfinite(atr[i]):
            bull[i] = bull[i - 1]
            trend_line[i] = c_arr[i]
            continue
        if lower[i] < lower[i - 1] and c_arr[i - 1] > lower[i - 1]:
            lower[i] = lower[i - 1]
        if upper[i] > upper[i - 1] and c_arr[i - 1] < upper[i - 1]:
            upper[i] = upper[i - 1]

        if bull[i - 1]:
            if c_arr[i] < lower[i]:
                bull[i] = False
                trend_line[i] = upper[i]
            else:
                bull[i] = True
                trend_line[i] = lower[i]
        else:
            if c_arr[i] > upper[i]:
                bull[i] = True
                trend_line[i] = lower[i]
            else:
                bull[i] = False
                trend_line[i] = upper[i]
    return bull, trend_line


def _simulate_vn_long_only(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    entries: np.ndarray,
    exits: np.ndarray,
    *,
    initial_capital: float = 100_000_000.0,
    fee_buy: float = 0.0015,
    fee_sell: float = 0.0025,
    stop_loss_pct: float = 0.07,
) -> dict[str, Any]:
    """Fast VN HOSE compliant backtest (Open t+1, lot 100, T+2.5, +/-7% limit, -7% SL)."""
    n = len(closes)
    if n < 30:
        return {"totalReturnPct": 0.0, "buyHoldReturnPct": 0.0, "maxDrawdownPct": 0.0, "winRatePct": 0.0, "profitFactor": 0.0, "sharpe": 0.0, "numTrades": 0, "oosReturnPct": 0.0}

    cash = float(initial_capital)
    shares = 0
    buy_idx = -10
    entry_px = 0.0
    pending_buy = False
    pending_sell = False

    equity = np.empty(n, dtype=float)
    trade_rets: list[float] = []

    for i in range(n):
        prev_close = closes[i - 1] if i > 0 else closes[0]

        if pending_sell and shares > 0:
            if i >= buy_idx + 3:
                is_floor = (abs(opens[i] - lows[i]) < 1e-6) and ((opens[i] / prev_close - 1.0) <= -0.068)
                if not is_floor:
                    proceeds = shares * opens[i] * (1.0 - fee_sell)
                    ret_pct = ((opens[i] * (1.0 - fee_sell)) / (entry_px * (1.0 + fee_buy)) - 1.0) * 100.0
                    trade_rets.append(ret_pct)
                    cash += proceeds
                    shares = 0
                    pending_sell = False
        elif pending_buy and shares == 0:
            is_ceil = (abs(opens[i] - highs[i]) < 1e-6) and ((opens[i] / prev_close - 1.0) >= 0.068)
            if not is_ceil and opens[i] > 0:
                lot_cost = 100.0 * opens[i] * (1.0 + fee_buy)
                lots = int(cash // lot_cost)
                if lots >= 1:
                    shares = lots * 100
                    cash -= shares * opens[i] * (1.0 + fee_buy)
                    buy_idx = i
                    entry_px = opens[i]
            pending_buy = False

        equity[i] = cash + shares * closes[i]

        # Next-day signal scheduling at Close(i) -> executes Open(i+1)
        if shares > 0 and i >= buy_idx + 2:
            hit_sl = stop_loss_pct > 0 and closes[i] <= entry_px * (1.0 - stop_loss_pct)
            if exits[i] or hit_sl:
                pending_sell = True
        elif shares == 0 and entries[i]:
            pending_buy = True

    total_ret = (equity[-1] / initial_capital - 1.0) * 100.0
    bh_ret = (closes[-1] / closes[0] - 1.0) * 100.0

    peak = np.maximum.accumulate(equity)
    dd = (equity / peak - 1.0) * 100.0
    max_dd = float(np.min(dd))

    daily_ret = np.diff(equity) / np.maximum(1.0, equity[:-1])
    std_d = float(np.std(daily_ret))
    sharpe = (float(np.mean(daily_ret)) / std_d * math.sqrt(252.0)) if std_d > 1e-9 else 0.0

    # Last 30% OOS segment return
    oos_start = max(1, int(n * 0.70))
    oos_ret = (equity[-1] / equity[oos_start] - 1.0) * 100.0

    wins = [r for r in trade_rets if r > 0]
    losses = [r for r in trade_rets if r <= 0]
    win_rate = (len(wins) / len(trade_rets) * 100.0) if trade_rets else 0.0
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf = (gross_win / gross_loss) if gross_loss > 1e-6 else (9.99 if gross_win > 0 else 0.0)

    return {
        "totalReturnPct": round(total_ret, 2),
        "buyHoldReturnPct": round(bh_ret, 2),
        "maxDrawdownPct": round(max_dd, 2),
        "winRatePct": round(win_rate, 1),
        "profitFactor": round(min(9.99, pf), 2),
        "sharpe": round(sharpe, 2),
        "numTrades": len(trade_rets),
        "oosReturnPct": round(oos_ret, 2),
    }


def optimize_best_indicator_for_stock(
    df: pd.DataFrame,
    *,
    symbol: str = "",
    lookback_bars: int = 750,
) -> dict[str, Any]:
    """Evaluate 8 indicator families (~18 sets) on a stock's history and pick the best one."""
    ordered = (
        df.sort_values("date")
        .dropna(subset=["date", "open", "high", "low", "close", "volume"])
        .reset_index(drop=True)
    )
    if len(ordered) > lookback_bars:
        ordered = ordered.tail(lookback_bars).reset_index(drop=True)

    if len(ordered) < 90:
        return {"available": False, "reason": "Chưa đủ lịch sử (>= 90 phiên) để tối ưu chỉ số."}

    latest_date_str = pd.Timestamp(ordered["date"].iloc[-1]).strftime("%Y-%m-%d")
    cache_key = (symbol.strip().upper(), latest_date_str, len(ordered))
    if symbol:
        with _OPT_LOCK:
            if cache_key in _OPT_CACHE:
                return _OPT_CACHE[cache_key]

    o = ordered["open"].astype(float).to_numpy()
    h_s = ordered["high"].astype(float)
    l_s = ordered["low"].astype(float)
    c_s = ordered["close"].astype(float)
    h = h_s.to_numpy()
    l = l_s.to_numpy()
    c = c_s.to_numpy()

    ma50 = c_s.rolling(50, min_periods=20).mean()
    ma150 = c_s.rolling(150, min_periods=40).mean()
    ma200 = c_s.rolling(200, min_periods=60).mean()
    rsi14 = _rsi(c_s, 14)

    candidates: list[tuple[str, str, np.ndarray, np.ndarray, float, str]] = []

    # 1. EMA Crossovers
    for fast, slow in [(10, 30), (20, 50), (12, 50)]:
        ef, es = _ema(c_s, fast), _ema(c_s, slow)
        ent = (ef > es).to_numpy(dtype=bool)
        ext = (ef < es).to_numpy(dtype=bool)
        trig = round(float(es.iloc[-1]), 0)
        desc = f"Mua khi EMA({fast}) cắt lên EMA({slow}); Bán khi EMA({fast}) xuống dưới EMA({slow}) ({trig:,.0f})."
        candidates.append((f"EMA({fast}/{slow})", "Xu hướng EMA", ent, ext, trig, desc))

    # 2. MACD + MA50 Filter
    for f, s, sig in [(12, 26, 9), (8, 21, 5)]:
        m_line = _ema(c_s, f) - _ema(c_s, s)
        s_line = m_line.ewm(span=sig, adjust=False).mean()
        ent = ((m_line > s_line) & (c_s > ma50)).to_numpy(dtype=bool)
        ext = (m_line < s_line).to_numpy(dtype=bool)
        trig = round(float(ma50.iloc[-1]), 0) if pd.notna(ma50.iloc[-1]) else 0.0
        desc = f"Mua khi MACD({f},{s},{sig}) cắt lên Signal và giá > MA50 ({trig:,.0f}); Bán khi MACD cắt xuống."
        candidates.append((f"MACD({f},{s},{sig})+MA50", "Động lượng MACD", ent, ext, trig, desc))

    # 3. Donchian Breakout
    for n_hi, n_lo in [(20, 10), (40, 20), (55, 20)]:
        hi_band = h_s.shift(1).rolling(n_hi, min_periods=10).max()
        lo_band = l_s.shift(1).rolling(n_lo, min_periods=5).min()
        ent = (c_s > hi_band).to_numpy(dtype=bool)
        ext = (c_s < lo_band).to_numpy(dtype=bool)
        trig = round(float(hi_band.iloc[-1]), 0) if pd.notna(hi_band.iloc[-1]) else 0.0
        lo_trig = round(float(lo_band.iloc[-1]), 0) if pd.notna(lo_band.iloc[-1]) else 0.0
        desc = f"Mua bùng nổ vượt đỉnh {n_hi}p ({trig:,.0f}); Thoát khi thủng đáy {n_lo}p ({lo_trig:,.0f})."
        candidates.append((f"Donchian({n_hi}/{n_lo})", "Phá vỡ kênh giá", ent, ext, trig, desc))

    # 4. Supertrend
    for per, mult in [(10, 2.5), (14, 3.0), (14, 3.5)]:
        bull, tline = _supertrend_bullish(h_s, l_s, c_s, period=per, mult=mult)
        ent = bull
        ext = ~bull
        trig = round(float(tline[-1]), 0)
        desc = f"Mua khi giá vượt Supertrend({per}, {mult}); Giữ đến khi thủng ngưỡng {trig:,.0f}."
        candidates.append((f"Supertrend({per},{mult})", "Trailing ATR", ent, ext, trig, desc))

    # 5. RSI Mean-Reversion + Trend
    ent_rsi1 = (rsi14 < 30).to_numpy(dtype=bool)
    ext_rsi1 = (rsi14 > 70).to_numpy(dtype=bool)
    candidates.append(("RSI(14) 30/70", "Đảo chiều Quá bán", ent_rsi1, ext_rsi1, 0.0, "Mua bắt đáy khi RSI(14) < 30; Chốt khi RSI(14) > 70."))

    ent_rsi2 = ((rsi14 < 35) & (c_s > ma200)).to_numpy(dtype=bool)
    ext_rsi2 = ((rsi14 > 68) | (c_s < ma200 * 0.96)).to_numpy(dtype=bool)
    candidates.append(("RSI(14) 35/68 + MA200", "Pullback Xu hướng", ent_rsi2, ext_rsi2, 0.0, "Mua nhịp chỉnh RSI(14) < 35 khi giá trên MA200; Chốt khi RSI > 68."))

    # 6. Bollinger Breakout
    bb_mid = c_s.rolling(20, min_periods=10).mean()
    bb_std = c_s.rolling(20, min_periods=10).std()
    bb_up = bb_mid + 2.0 * bb_std
    ent_bb = (c_s > bb_up).to_numpy(dtype=bool)
    ext_bb = (c_s < bb_mid).to_numpy(dtype=bool)
    trig_bb = round(float(bb_up.iloc[-1]), 0) if pd.notna(bb_up.iloc[-1]) else 0.0
    candidates.append(("Bollinger(20,2.0)", "Phá vỡ Bollinger", ent_bb, ext_bb, trig_bb, f"Mua khi vượt dải trên BB ({trig_bb:,.0f}); Bán khi thủng MA20."))

    # 7. ADX + DI Trend
    tr_s = _atr(h_s, l_s, c_s, 14)
    up_m = h_s.diff()
    dn_m = -l_s.diff()
    p_dm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=c_s.index)
    m_dm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=c_s.index)
    p_di = 100.0 * p_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / (tr_s + 1e-9)
    m_di = 100.0 * m_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / (tr_s + 1e-9)
    dx = 100.0 * (p_di - m_di).abs() / (p_di + m_di + 1e-9)
    adx = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    for thresh in (20.0, 25.0):
        ent_adx = ((adx > thresh) & (p_di > m_di)).to_numpy(dtype=bool)
        ext_adx = (m_di > p_di).to_numpy(dtype=bool)
        candidates.append((f"ADX(14)>{int(thresh)}", "Sức mạnh Xu hướng", ent_adx, ext_adx, 0.0, f"Mua khi ADX(14) > {int(thresh)} và +DI > -DI; Bán khi -DI cắt lên."))

    # 8. Minervini Pivot + MA50
    hi20 = h_s.shift(1).rolling(20, min_periods=10).max()
    ent_min = ((c_s > hi20) & (c_s > ma50) & (ma50 > ma150)).to_numpy(dtype=bool)
    ext_min = (c_s < ma50).to_numpy(dtype=bool)
    trig_min = round(float(hi20.iloc[-1]), 0) if pd.notna(hi20.iloc[-1]) else 0.0
    candidates.append(("Minervini Pivot+MA50", "Tăng trưởng Stage 2", ent_min, ext_min, trig_min, f"Mua khi vượt đỉnh 20p ({trig_min:,.0f}) trong Stage 2; Bán khi thủng MA50."))

    evaluated: list[dict[str, Any]] = []
    for name, family, ent, ext, trig, desc in candidates:
        res = _simulate_vn_long_only(o, h, l, c, ent, ext)
        # Stability score: 60% OOS + 40% Full-period Sharpe/Return - Drawdown penalty
        trade_penalty = -35.0 if res["numTrades"] < 3 else 0.0
        score = (
            0.50 * res["oosReturnPct"]
            + 0.30 * res["totalReturnPct"]
            + 8.0 * res["sharpe"]
            + 0.35 * res["maxDrawdownPct"]
            + trade_penalty
        )
        # Current signal on latest bar
        is_ent_now = bool(ent[-1])
        is_ext_now = bool(ext[-1])
        was_ent_prev = bool(ent[-2]) if len(ent) >= 2 else False
        if is_ent_now and not was_ent_prev:
            sig = "MUA MỚI"
        elif is_ent_now and not is_ext_now:
            sig = "ĐANG GIỮ"
        elif is_ext_now and was_ent_prev:
            sig = "BÁN / THOÁT"
        else:
            sig = "ĐỨNG NGOÀI"

        evaluated.append(
            {
                "name": name,
                "family": family,
                "score": round(score, 2),
                "currentSignal": sig,
                "triggerPrice": trig,
                "description": desc,
                **res,
            }
        )

    evaluated.sort(key=lambda x: (x["score"], x["oosReturnPct"], x["totalReturnPct"]), reverse=True)
    best = evaluated[0]

    out = {
        "available": True,
        "barsEvaluated": len(ordered),
        "best": best,
        "top3": evaluated[:3],
        "buyHoldReturnPct": best["buyHoldReturnPct"],
    }
    if symbol:
        with _OPT_LOCK:
            _OPT_CACHE[cache_key] = out
    return out
