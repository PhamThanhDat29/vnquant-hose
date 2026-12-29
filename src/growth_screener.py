from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd


def round_hose_tick(price: float) -> float:
    """Round price to standard HOSE tick increment (10 / 50 / 100 VND)."""
    px = float(price)
    if px <= 0.0:
        return 0.0
    step = 10.0 if px < 10_000.0 else (50.0 if px < 50_000.0 else 100.0)
    return round(round(px / step) * step, 2)


def evaluate_market_regime(vnindex_df: Optional[pd.DataFrame]) -> dict[str, Any]:
    """Assess overall VN-Index trend health (Uptrend / Caution / Downtrend)."""
    if vnindex_df is None or vnindex_df.empty or len(vnindex_df) < 50:
        return {
            "code": "caution",
            "label": "Chưa đủ dữ liệu",
            "advice": "Theo dõi chặt VN-Index trước khi giải ngân mạnh.",
            "close": 0.0,
            "chgPct": 0.0,
            "ma50": 0.0,
            "ma200": 0.0,
        }

    ordered = vnindex_df.sort_values("date").reset_index(drop=True)
    closes = ordered["close"].astype(float)
    last_close = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else last_close
    chg_pct = ((last_close - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0

    ma50 = float(closes.rolling(50, min_periods=20).mean().iloc[-1])
    ma50_prev20 = float(closes.rolling(50, min_periods=20).mean().iloc[-21]) if len(closes) >= 21 else ma50
    ma200 = float(closes.rolling(200, min_periods=50).mean().iloc[-1])

    above_ma50 = last_close >= ma50
    above_ma200 = last_close >= ma200
    ma50_rising = ma50 >= ma50_prev20

    if above_ma50 and above_ma200 and ma50_rising:
        code = "uptrend"
        label = "Thị trường Tăng trưởng (Uptrend)"
        advice = "Môi trường thuận lợi để tìm cổ phiếu dẫn dắt vượt đỉnh VCP."
    elif above_ma200 or (above_ma50 and ma50_rising):
        code = "caution"
        label = "Thị trường Giằng co / Thận trọng"
        advice = "Chỉ giải ngân chọn lọc mã có RS > 80 và nền giá siết chặt."
    else:
        code = "downtrend"
        label = "Thị trường Rủi ro / Suy giảm"
        advice = "Ưu tiên giữ tiền mặt hoặc hạ tỷ trọng — chỉ theo dõi mã giữ nền khỏe."

    return {
        "code": code,
        "label": label,
        "advice": advice,
        "close": round(last_close, 2),
        "chgPct": round(chg_pct, 2),
        "ma50": round(ma50, 2),
        "ma200": round(ma200, 2),
    }


def _weighted_rs_raw(closes: np.ndarray, idx_closes: Optional[np.ndarray]) -> float:
    """Compute IBD-style weighted relative return (63d*0.4 + 126d*0.2 + 189d*0.2 + 252d*0.2)."""
    windows = ((63, 0.40), (126, 0.20), (189, 0.20), (252, 0.20))
    total_w = 0.0
    score = 0.0
    n = len(closes)
    ni = len(idx_closes) if idx_closes is not None else 0

    for win, weight in windows:
        if n > win:
            s_ret = (closes[-1] / max(closes[-1 - win], 1e-9)) - 1.0
            i_ret = (
                (idx_closes[-1] / max(idx_closes[-1 - win], 1e-9)) - 1.0
                if idx_closes is not None and ni > win
                else 0.0
            )
            score += weight * (s_ret - i_ret)
            total_w += weight

    if total_w <= 0 and n > 20:
        s_ret = (closes[-1] / max(closes[-21], 1e-9)) - 1.0
        i_ret = (idx_closes[-1] / max(idx_closes[-21], 1e-9)) - 1.0 if idx_closes is not None and ni > 20 else 0.0
        return s_ret - i_ret
    return score / total_w if total_w > 0 else 0.0


def compute_rs_ratings(
    stock_dfs: dict[str, pd.DataFrame],
    vnindex_df: Optional[pd.DataFrame] = None,
) -> dict[str, int]:
    """Compute cross-sectional RS Rating (1-99 percentile) across all stocks."""
    idx_closes = (
        vnindex_df.sort_values("date")["close"].astype(float).to_numpy()
        if vnindex_df is not None and not vnindex_df.empty
        else None
    )
    raw_scores: dict[str, float] = {}
    for sym, df in stock_dfs.items():
        if df is None or df.empty or len(df) < 25:
            continue
        closes = df.sort_values("date")["close"].astype(float).to_numpy()
        raw_scores[sym] = _weighted_rs_raw(closes, idx_closes)

    if not raw_scores:
        return {}
    if len(raw_scores) == 1:
        only_sym = next(iter(raw_scores))
        return {only_sym: 85 if raw_scores[only_sym] > 0 else 35}

    sorted_items = sorted(raw_scores.items(), key=lambda x: x[1])
    total = len(sorted_items)
    ratings: dict[str, int] = {}
    for rank_idx, (sym, _) in enumerate(sorted_items):
        pct = int(round(1 + 98 * (rank_idx / max(1, total - 1))))
        ratings[sym] = max(1, min(99, pct))
    return ratings


def analyze_stock_structure(
    symbol: str,
    df: pd.DataFrame,
    vnindex_df: Optional[pd.DataFrame] = None,
    rs_rating: Optional[int] = None,
) -> dict[str, Any]:
    """
    Analyze a single stock's Price & Volume growth structure:
    - 8-point Mark Minervini Stage-2 Trend Template
    - VCP volatility contraction & Volume Dry-Up
    - 20-day institutional accumulation ratio
    - Actionable Pivot, Buy Zone, Stop-Loss (max -7% HOSE), Targets & R:R
    """
    sym = symbol.strip().upper()
    if df is None or df.empty or len(df) < 60:
        raise ValueError(f"Mã {sym} không đủ dữ liệu lịch sử tối thiểu (cần >= 60 phiên).")

    ordered = df.sort_values("date").reset_index(drop=True)
    closes = ordered["close"].astype(float)
    highs = ordered["high"].astype(float)
    lows = ordered["low"].astype(float)
    opens = ordered["open"].astype(float)
    vols = ordered["volume"].astype(float)

    last_close = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else last_close
    day_chg_pct = ((last_close - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
    latest_date = pd.Timestamp(ordered["date"].iloc[-1]).strftime("%Y-%m-%d")

    ma20 = float(closes.rolling(20, min_periods=10).mean().iloc[-1])
    ma50 = float(closes.rolling(50, min_periods=20).mean().iloc[-1])
    ma150_series = closes.rolling(150, min_periods=min(len(closes), 60)).mean()
    ma200_series = closes.rolling(200, min_periods=min(len(closes), 80)).mean()
    ma150 = float(ma150_series.iloc[-1])
    ma200 = float(ma200_series.iloc[-1])
    ma200_prev20 = float(ma200_series.iloc[-21]) if len(ma200_series) >= 21 and pd.notna(ma200_series.iloc[-21]) else ma200

    hi_252 = float(highs.tail(252).max())
    lo_252 = float(lows.tail(252).min())
    above_52w_low_pct = ((last_close / max(lo_252, 1e-9)) - 1.0) * 100.0
    from_52w_high_pct = ((last_close / max(hi_252, 1e-9)) - 1.0) * 100.0

    # Relative Strength fallback if single-stock mode without cross-sectional RS
    if rs_rating is None:
        idx_closes = (
            vnindex_df.sort_values("date")["close"].astype(float).to_numpy()
            if vnindex_df is not None and not vnindex_df.empty
            else None
        )
        raw_rs = _weighted_rs_raw(closes.to_numpy(), idx_closes)
        rs_rating = int(max(1, min(99, round(50 + raw_rs * 120.0))))

    # 8-Point Minervini Trend Template
    checklist = [
        {
            "id": "price_above_ma150_200",
            "label": "Giá nằm trên MA150 và MA200",
            "passed": bool(last_close > ma150 and last_close > ma200),
            "actual": f"{round_hose_tick(last_close):,.0f}",
            "target": f"> {round_hose_tick(max(ma150, ma200)):,.0f}",
        },
        {
            "id": "ma150_above_ma200",
            "label": "MA150 nằm trên MA200 (xu hướng dài hạn tăng)",
            "passed": bool(ma150 > ma200),
            "actual": f"{round_hose_tick(ma150):,.0f}",
            "target": f"> {round_hose_tick(ma200):,.0f}",
        },
        {
            "id": "ma200_trending_up",
            "label": "Đường MA200 đang dốc lên (so với 20 phiên trước)",
            "passed": bool(ma200 > ma200_prev20),
            "actual": f"{((ma200 / max(ma200_prev20, 1e-9)) - 1) * 100:+.2f}%",
            "target": "> 0.00%",
        },
        {
            "id": "ma50_above_ma150_200",
            "label": "MA50 nằm trên cả MA150 và MA200",
            "passed": bool(ma50 > ma150 and ma50 > ma200),
            "actual": f"{round_hose_tick(ma50):,.0f}",
            "target": f"> {round_hose_tick(max(ma150, ma200)):,.0f}",
        },
        {
            "id": "price_above_ma50",
            "label": "Giá hiện tại nằm trên MA50",
            "passed": bool(last_close > ma50),
            "actual": f"{round_hose_tick(last_close):,.0f}",
            "target": f"> {round_hose_tick(ma50):,.0f}",
        },
        {
            "id": "above_52w_low_25",
            "label": "Giá phục hồi ≥ +25% từ đáy 52 tuần",
            "passed": bool(above_52w_low_pct >= 25.0),
            "actual": f"+{above_52w_low_pct:.1f}%",
            "target": "≥ +25.0%",
        },
        {
            "id": "within_25_of_high",
            "label": "Giá nằm trong vùng 25% sát đỉnh 52 tuần",
            "passed": bool(from_52w_high_pct >= -25.0),
            "actual": f"{from_52w_high_pct:+.1f}%",
            "target": "≥ -25.0%",
        },
        {
            "id": "rs_rating_70",
            "label": "Sức mạnh giá tương đối RS Rating ≥ 70",
            "passed": bool(rs_rating >= 70),
            "actual": f"{rs_rating}/99",
            "target": "≥ 70/99",
        },
    ]
    minervini_passed = sum(1 for item in checklist if item["passed"])

    # VCP Volatility Contraction & Volume Dry-Up
    def _range_pct(n_bars: int) -> float:
        sub_h = float(highs.tail(n_bars).max())
        sub_l = float(lows.tail(n_bars).min())
        return round(((sub_h - sub_l) / max(sub_h, 1e-9)) * 100.0, 1)

    range_60d = _range_pct(60)
    range_30d = _range_pct(30)
    range_10d = _range_pct(10)
    is_contracting = bool((range_10d < range_30d and range_10d <= 12.0) or range_10d <= 7.5)

    vol_ma50 = float(vols.rolling(50, min_periods=15).mean().iloc[-1])
    vol_ma10 = float(vols.tail(10).mean())
    vol_dry_up_ratio = round(vol_ma10 / max(vol_ma50, 1.0), 2)
    last_vol = float(vols.iloc[-1])
    vol_spike_ratio = round(last_vol / max(vol_ma50, 1.0), 2)

    # 20-day Institutional Accumulation Ratio (Up-day volume / Down-day volume)
    tail20 = ordered.tail(21).reset_index(drop=True)
    up_vol = 0.0
    dn_vol = 0.0
    for i in range(1, len(tail20)):
        c_now = float(tail20.loc[i, "close"])
        c_prev = float(tail20.loc[i - 1, "close"])
        v_now = float(tail20.loc[i, "volume"])
        if c_now > c_prev:
            up_vol += v_now
        elif c_now < c_prev:
            dn_vol += v_now
    acc_ratio = round(up_vol / max(dn_vol, 1.0), 2) if dn_vol > 0 else 2.5

    # Liquidity (20-day average traded value in billion VND)
    avg_val_20d_bn = round(float((closes.tail(20) * vols.tail(20)).mean()) / 1e9, 2)

    # VCP Score (0 - 100)
    vcp_score = 35.0
    if range_10d < range_30d:
        vcp_score += 20.0
    if range_10d <= 9.0:
        vcp_score += 15.0
    elif range_10d <= 13.0:
        vcp_score += 8.0
    if vol_dry_up_ratio <= 0.85:
        vcp_score += 15.0
    elif vol_dry_up_ratio <= 1.05:
        vcp_score += 7.0
    if acc_ratio >= 1.25:
        vcp_score += 15.0
    elif acc_ratio >= 1.0:
        vcp_score += 8.0
    vcp_score = round(max(0.0, min(100.0, vcp_score)), 1)

    # Stage Classification (Weinstein / Minervini)
    if minervini_passed >= 6:
        stage = "Stage 2 — Tăng trưởng"
    elif last_close < ma50 and last_close < ma200 and ma50 < ma150:
        stage = "Stage 4 — Suy giảm"
    elif last_close < ma50 and ma50 > ma200:
        stage = "Stage 3 — Phân phối / Điều chỉnh"
    else:
        stage = "Stage 1 — Tích lũy nền"

    # ATR14 & Risk Plan
    prev_c_s = closes.shift(1)
    tr = pd.concat([(highs - lows), (highs - prev_c_s).abs(), (lows - prev_c_s).abs()], axis=1).max(axis=1)
    atr14_val = tr.rolling(14, min_periods=5).mean().iloc[-1]
    atr14 = float(atr14_val) if pd.notna(atr14_val) and float(atr14_val) > 0 else last_close * 0.025

    pivot_20 = float(highs.iloc[-21:-1].max()) if len(highs) >= 22 else float(highs.tail(20).max())
    pivot_price = round_hose_tick(pivot_20)
    dist_to_pivot_pct = round(((last_close / max(pivot_20, 1e-9)) - 1.0) * 100.0, 2)

    if last_close >= pivot_20 * 0.985 and last_close <= pivot_20 * 1.035:
        entry_low = round_hose_tick(min(last_close, pivot_20) * 0.99)
        entry_high = round_hose_tick(pivot_20 * 1.03)
    elif last_close > pivot_20 * 1.035:
        entry_low = round_hose_tick(max(ma20, last_close * 0.96))
        entry_high = round_hose_tick(last_close * 1.005)
    else:
        entry_low = round_hose_tick(max(ma50 * 0.99, last_close * 0.975))
        entry_high = round_hose_tick(min(pivot_20, last_close * 1.02))

    entry_low = min(entry_low, entry_high)
    entry_ref = round_hose_tick((entry_low + entry_high) / 2.0)

    swing_low_10 = float(lows.tail(10).min())
    raw_sl = max(entry_ref * 0.93, min(swing_low_10 * 0.99, entry_ref - 1.8 * atr14))
    stop_loss = round_hose_tick(min(raw_sl, entry_ref * 0.97))
    risk_vnd = max(entry_ref - stop_loss, entry_ref * 0.03)
    target1 = round_hose_tick(max(entry_ref * 1.12, entry_ref + 2.2 * risk_vnd))
    target2 = round_hose_tick(max(entry_ref * 1.22, entry_ref + 3.5 * risk_vnd))
    risk_reward = round((target1 - entry_ref) / max(entry_ref - stop_loss, 1.0), 2)

    # Proximity to Pivot Score
    if -4.0 <= dist_to_pivot_pct <= 4.0:
        prox_score = 95.0
    elif -8.0 <= dist_to_pivot_pct < -4.0:
        prox_score = 72.0
    elif 4.0 < dist_to_pivot_pct <= 8.0:
        prox_score = 65.0
    else:
        prox_score = 38.0

    tech_score = round(
        0.40 * ((minervini_passed / 8.0) * 100.0)
        + 0.25 * float(rs_rating)
        + 0.25 * vcp_score
        + 0.10 * prox_score,
        1,
    )

    strengths: list[str] = []
    risks: list[str] = []
    if minervini_passed >= 7:
        strengths.append(f"Đạt {minervini_passed}/8 tiêu chí Minervini (cấu trúc tăng trưởng Stage 2 chuẩn).")
    elif minervini_passed >= 5:
        strengths.append(f"Đạt {minervini_passed}/8 tiêu chí Minervini (đang hình thành xu hướng tăng).")
    else:
        risks.append(f"Mới đạt {minervini_passed}/8 tiêu chí Minervini — xu hướng dài hạn chưa đồng thuận.")

    if rs_rating >= 80:
        strengths.append(f"Sức mạnh tương đối RS {rs_rating}/99 — thuộc nhóm 20% cổ phiếu khỏe nhất thị trường.")
    elif rs_rating < 55:
        risks.append(f"RS {rs_rating}/99 còn yếu hơn mặt bằng chung VN-Index.")

    if is_contracting and vol_dry_up_ratio <= 0.90:
        strengths.append(f"Nền giá VCP siết biên độ ({range_30d}% → {range_10d}%) kèm cạn cung (Vol 10p/50p = {vol_dry_up_ratio}×).")
    elif range_10d > 14.0:
        risks.append(f"Biên độ 10 phiên còn lỏng ({range_10d}%), dễ rung lắc khi bứt phá.")

    if acc_ratio >= 1.2:
        strengths.append(f"Dòng tiền gom ròng 20 phiên tích cực (KL phiên tăng / giảm = {acc_ratio}×).")
    elif acc_ratio < 0.85:
        risks.append(f"Áp lực bán 20 phiên lớn hơn lực mua (tỷ lệ {acc_ratio}×).")

    if avg_val_20d_bn < 5.0:
        risks.append(f"Thanh khoản thấp ({avg_val_20d_bn:.1f} tỷ/phiên), khó giải ngân vốn lớn.")

    return {
        "symbol": sym,
        "latestDate": latest_date,
        "lastClose": round_hose_tick(last_close),
        "dayChgPct": round(day_chg_pct, 2),
        "stage": stage,
        "techScore": tech_score,
        "minerviniPassed": minervini_passed,
        "minerviniTotal": 8,
        "checklist": checklist,
        "rsRating": int(rs_rating),
        "vcp": {
            "vcpScore": vcp_score,
            "range60dPct": range_60d,
            "range30dPct": range_30d,
            "range10dPct": range_10d,
            "isContracting": is_contracting,
            "volDryUpRatio": vol_dry_up_ratio,
            "volSpikeRatio": vol_spike_ratio,
            "accRatio20d": acc_ratio,
            "avgValue20dBn": avg_val_20d_bn,
        },
        "plan": {
            "pivotPrice": pivot_price,
            "distToPivotPct": dist_to_pivot_pct,
            "entryLow": entry_low,
            "entryHigh": entry_high,
            "entryRef": entry_ref,
            "stopLoss": stop_loss,
            "target1": target1,
            "target2": target2,
            "riskReward": risk_reward,
        },
        "movingAverages": {
            "ma20": round_hose_tick(ma20),
            "ma50": round_hose_tick(ma50),
            "ma150": round_hose_tick(ma150),
            "ma200": round_hose_tick(ma200),
            "high52w": round_hose_tick(hi_252),
            "low52w": round_hose_tick(lo_252),
        },
        "strengths": strengths,
        "risks": risks,
    }
