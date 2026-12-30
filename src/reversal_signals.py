from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _compute_mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    mf = tp * df["volume"].clip(lower=0.0)
    diff = tp.diff()
    pos_mf = mf.where(diff > 0.0, 0.0)
    neg_mf = mf.where(diff < 0.0, 0.0)
    pos_sum = pos_mf.rolling(period, min_periods=1).sum()
    neg_sum = neg_mf.rolling(period, min_periods=1).sum()
    mfr = pos_sum / neg_sum.replace(0.0, np.nan)
    mfi = 100.0 - (100.0 / (1.0 + mfr))
    return mfi.fillna(50.0)


def _criterion(
    cid: str,
    name: str,
    status: str,
    actual: str,
    detail: str,
) -> dict[str, str]:
    arrow = "▲" if status == "bull" else ("▼" if status == "bear" else "●")
    return {
        "id": cid,
        "name": name,
        "status": status,
        "arrow": arrow,
        "actual": actual,
        "detail": detail,
    }


def evaluate_reversal_convergence(
    df: pd.DataFrame,
    *,
    is_index: bool = False,
    valuation_info: Optional[dict[str, Any]] = None,
    breadth_info: Optional[dict[str, Any]] = None,
    foreign_info: Optional[dict[str, Any]] = None,
    sector_rrg: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate 7 deterministic convergence criteria for bullish (▲) or bearish (▼) reversal."""
    if df is None or df.empty or len(df) < 5:
        empty_criteria = [
            _criterion("price_ma", "1. Cấu trúc Giá & MA20/MA50", "neutral", "N/A", "Chưa đủ dữ liệu nến."),
            _criterion("rsi_div", "2. RSI(14) & Phân kỳ", "neutral", "N/A", "Chưa đủ dữ liệu nến."),
            _criterion("macd_mom", "3. MACD(12,26,9) & Động lượng", "neutral", "N/A", "Chưa đủ dữ liệu nến."),
            _criterion("vol_ftd", "4. Thanh khoản & Bùng nổ theo đà", "neutral", "N/A", "Chưa đủ dữ liệu nến."),
            _criterion("candle_action", "5. Hành động giá & Nến đảo chiều", "neutral", "N/A", "Chưa đủ dữ liệu nến."),
            _criterion("breadth_flow", "6. Độ rộng & Dòng tiền / Khối ngoại", "neutral", "N/A", "Chưa đủ dữ liệu dòng tiền."),
            _criterion("valuation_extreme", "7. Định giá & Vùng cực trị", "neutral", "N/A", "Chưa đủ dữ liệu định giá."),
        ]
        return {
            "direction": "neutral",
            "verdict": "CHƯA HỘI TỤ ĐỦ — ĐANG GIẰNG CO",
            "bullCount": 0,
            "bearCount": 0,
            "neutralCount": 7,
            "totalCriteria": 7,
            "criteria": empty_criteria,
        }

    work = df.copy()
    for col in ("open", "high", "low", "close", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["close"]).reset_index(drop=True)
    if len(work) < 5:
        return evaluate_reversal_convergence(pd.DataFrame())

    work["open"] = work["open"].fillna(work["close"])
    work["high"] = work["high"].fillna(work["close"])
    work["low"] = work["low"].fillna(work["close"])
    work["volume"] = work["volume"].fillna(0.0)

    close = work["close"]
    open_p = work["open"]
    high = work["high"]
    low = work["low"]
    vol = work["volume"]

    c_now = _safe_float(close.iloc[-1])
    c_prev = _safe_float(close.iloc[-2], c_now)
    o_now = _safe_float(open_p.iloc[-1], c_now)
    o_prev = _safe_float(open_p.iloc[-2], c_prev)
    h_now = _safe_float(high.iloc[-1], c_now)
    l_now = _safe_float(low.iloc[-1], c_now)
    pct_chg = ((c_now - c_prev) / c_prev * 100.0) if c_prev > 0 else 0.0

    # 1. Price & MA20 / MA50
    ma20 = close.rolling(20, min_periods=1).mean()
    ma50 = close.rolling(50, min_periods=1).mean()
    m20_now = _safe_float(ma20.iloc[-1], c_now)
    m20_prev = _safe_float(ma20.iloc[-2], m20_now)
    m50_now = _safe_float(ma50.iloc[-1], c_now)
    m50_prev = _safe_float(ma50.iloc[-2], m50_now)
    dist_ma20 = ((c_now - m20_now) / m20_now * 100.0) if m20_now > 0 else 0.0

    reclaimed_ma20 = c_now > m20_now and c_prev <= m20_prev
    lost_ma20 = c_now < m20_now and c_prev >= m20_prev
    golden_cross = m20_now > m50_now and m20_prev <= m50_prev
    death_cross = m20_now < m50_now and m20_prev >= m50_prev

    if reclaimed_ma20 or golden_cross or (c_now > m20_now and m20_now > m50_now and m20_now > m20_prev) or (dist_ma20 <= -5.0 and c_now > o_now):
        s1 = "bull"
        d1 = "Giá lấy lại MA20 hoặc cấu trúc MA20 > MA50 hướng lên, xác nhận lực cầu nâng đỡ."
    elif lost_ma20 or death_cross or (c_now < m20_now and m20_now < m50_now and m20_now < m20_prev) or (dist_ma20 >= 8.0 and c_now < o_now):
        s1 = "bear"
        d1 = "Giá đánh mất MA20 hoặc MA20 < MA50 dốc xuống, rủi ro đảo chiều giảm."
    else:
        s1 = "neutral"
        d1 = "Giá dao động giằng co quanh MA20/MA50, chưa bứt phá rõ xu hướng."
    c1 = _criterion("price_ma", "1. Cấu trúc Giá & MA20/MA50", s1, f"Cách MA20: {dist_ma20:+.1f}%", d1)

    # 2. RSI(14) & Divergence
    rsi = _compute_rsi(close, 14)
    rsi_now = _safe_float(rsi.iloc[-1], 50.0)
    rsi_prev = _safe_float(rsi.iloc[-2], rsi_now)
    bull_div = False
    bear_div = False
    if len(work) >= 25:
        recent_low_p = _safe_float(low.iloc[-8:].min())
        prior_low_p = _safe_float(low.iloc[-25:-8].min())
        recent_low_r = _safe_float(rsi.iloc[-8:].min())
        prior_low_r = _safe_float(rsi.iloc[-25:-8].min())
        if recent_low_p < prior_low_p and recent_low_r > prior_low_r + 2.0 and rsi_now < 52.0:
            bull_div = True

        recent_high_p = _safe_float(high.iloc[-8:].max())
        prior_high_p = _safe_float(high.iloc[-25:-8].max())
        recent_high_r = _safe_float(rsi.iloc[-8:].max())
        prior_high_r = _safe_float(rsi.iloc[-25:-8].max())
        if recent_high_p > prior_high_p and recent_high_r < prior_high_r - 2.0 and rsi_now > 50.0:
            bear_div = True

    if bull_div or rsi_now <= 33.0 or (rsi_now > 30.0 and rsi_prev <= 30.0):
        s2 = "bull"
        d2 = "Phân kỳ dương hoặc RSI thoát vùng quá bán (<=33), lực bán suy yếu."
    elif bear_div or rsi_now >= 70.0 or (rsi_now < 70.0 and rsi_prev >= 70.0):
        s2 = "bear"
        d2 = "Phân kỳ âm hoặc RSI vào vùng quá mua (>=70), áp lực chốt lời gia tăng."
    else:
        s2 = "neutral"
        d2 = "RSI ở vùng trung tính (34–69), chưa xuất hiện phân kỳ đảo chiều rõ rệt."
    tag_div = " (Phân kỳ+)" if bull_div else (" (Phân kỳ-)" if bear_div else "")
    c2 = _criterion("rsi_div", "2. RSI(14) & Phân kỳ", s2, f"RSI: {rsi_now:.1f}{tag_div}", d2)

    # 3. MACD(12,26,9) & Momentum
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    sig_line = macd_line.ewm(span=9, adjust=False).mean()
    hist = macd_line - sig_line
    m_now = _safe_float(macd_line.iloc[-1])
    m_prev = _safe_float(macd_line.iloc[-2], m_now)
    sg_now = _safe_float(sig_line.iloc[-1])
    sg_prev = _safe_float(sig_line.iloc[-2], sg_now)
    h_now = _safe_float(hist.iloc[-1])
    h_prev = _safe_float(hist.iloc[-2], h_now)
    h_prev2 = _safe_float(hist.iloc[-3], h_prev) if len(hist) >= 3 else h_prev

    macd_cross_up = m_now > sg_now and m_prev <= sg_prev
    macd_cross_dn = m_now < sg_now and m_prev >= sg_prev
    hist_turning_up = h_now > h_prev > h_prev2 and (h_now > 0 or h_prev < 0)
    hist_turning_dn = h_now < h_prev < h_prev2 and (h_now < 0 or h_prev > 0)

    if macd_cross_up or hist_turning_up:
        s3 = "bull"
        d3 = "MACD cắt lên Signal hoặc Histogram thu hẹp âm/mở rộng dương, động lượng đảo chiều tăng."
    elif macd_cross_dn or hist_turning_dn:
        s3 = "bear"
        d3 = "MACD cắt xuống Signal hoặc Histogram suy yếu liên tiếp, động lượng chuyển xấu."
    else:
        s3 = "neutral"
        d3 = "MACD và Histogram chưa có giao cắt hoặc chuyển pha động lượng rõ ràng."
    c3 = _criterion("macd_mom", "3. MACD(12,26,9) & Động lượng", s3, f"Hist: {h_now:+.2f}", d3)

    # 4. Volume & FTD / Distribution
    avg_vol20 = _safe_float(vol.iloc[-21:-1].mean() if len(vol) >= 21 else vol.mean(), 1.0)
    v_now = _safe_float(vol.iloc[-1], 0.0)
    vol_ratio = (v_now / avg_vol20) if avg_vol20 > 0 else 1.0

    if (pct_chg >= 1.2 and vol_ratio >= 1.25) or (pct_chg > 0.3 and vol_ratio >= 1.5 and c_now > o_now):
        s4 = "bull"
        d4 = "Thanh khoản bùng nổ kèm giá tăng (FTD/xác nhận dòng tiền lớn nhập cuộc)."
    elif (pct_chg <= -1.2 and vol_ratio >= 1.25) or (vol_ratio >= 1.5 and c_now < o_now and pct_chg < -0.2):
        s4 = "bear"
        d4 = "Phiên phân phối áp lực bán mạnh với khối lượng vượt trội TB20."
    else:
        s4 = "neutral"
        d4 = "Khối lượng giao dịch bình thường, chưa có phiên bùng nổ hay phân phối đột biến."
    c4 = _criterion("vol_ftd", "4. Thanh khoản & Bùng nổ theo đà", s4, f"Vol: {vol_ratio:.2f}× TB20", d4)

    # 5. Price Action & Reversal Candle
    rng = max(h_now - l_now, 1e-9)
    body = abs(c_now - o_now)
    upper_wick = h_now - max(c_now, o_now)
    lower_wick = min(c_now, o_now) - l_now
    close_pos = (c_now - l_now) / rng

    hammer = lower_wick >= max(body * 1.8, rng * 0.45) and close_pos >= 0.55
    shooting_star = upper_wick >= max(body * 1.8, rng * 0.45) and close_pos <= 0.45
    bull_engulf = c_now > o_now and c_prev < o_prev and c_now >= o_prev and o_now <= c_prev
    bear_engulf = c_now < o_now and c_prev > o_prev and c_now <= o_prev and o_now >= c_prev

    if hammer or bull_engulf or (pct_chg >= 1.0 and close_pos >= 0.75):
        s5 = "bull"
        d5 = "Nến rút chân / Nhấn chìm tăng (Engulfing) đóng cửa sát đỉnh phiên."
    elif shooting_star or bear_engulf or (pct_chg <= -1.0 and close_pos <= 0.25):
        s5 = "bear"
        d5 = "Nến cụt đầu / Nhấn chìm giảm đóng cửa sát đáy phiên, bên bán áp đảo."
    else:
        s5 = "neutral"
        d5 = "Mẫu hình nến trung tính, biên độ thân/bóng nến chưa cho tín hiệu đảo chiều."
    c5 = _criterion("candle_action", "5. Hành động giá & Nến đảo chiều", s5, f"Biến động: {pct_chg:+.2f}%", d5)

    # 6. Breadth & Money Flow / Foreign Flow / Sector RRG
    mfi = _compute_mfi(work, 14)
    mfi_now = _safe_float(mfi.iloc[-1], 50.0)
    flow_score = 0
    flow_notes: list[str] = []

    if breadth_info:
        adv = _safe_float(breadth_info.get("advancers"), 0.0)
        dec = _safe_float(breadth_info.get("decliners"), 0.0)
        if adv + dec > 0:
            adv_pct = adv / (adv + dec) * 100.0
            flow_notes.append(f"Tăng/Giảm: {int(adv)}/{int(dec)}")
            if adv_pct >= 60.0:
                flow_score += 1
            elif adv_pct <= 40.0:
                flow_score -= 1
        above50 = breadth_info.get("aboveMa50Pct")
        if above50 is not None:
            a50 = _safe_float(above50, 50.0)
            if a50 <= 25.0 or a50 >= 60.0:
                # extreme oversold washout or strong breadth
                flow_score += 1 if a50 >= 60.0 else 0

    if foreign_info:
        fnet = _safe_float(
            foreign_info.get("netValue", foreign_info.get("netVal", foreign_info.get("foreignNet", 0.0))),
            0.0,
        )
        if fnet > 0:
            flow_score += 1
            flow_notes.append(f"Khối ngoại mua ròng")
        elif fnet < 0:
            flow_score -= 1
            flow_notes.append(f"Khối ngoại bán ròng")

    if sector_rrg:
        quad = str(sector_rrg.get("quadrant", "")).lower()
        if quad in ("leading", "improving"):
            flow_score += 1
            flow_notes.append(f"Ngành: {sector_rrg.get('quadrant')}")
        elif quad in ("lagging", "weakening"):
            flow_score -= 1
            flow_notes.append(f"Ngành: {sector_rrg.get('quadrant')}")

    if mfi_now <= 25.0 or (mfi_now >= 58.0 and pct_chg > 0):
        flow_score += 1
    elif mfi_now >= 80.0 or (mfi_now <= 42.0 and pct_chg < 0):
        flow_score -= 1

    flow_notes.append(f"MFI: {mfi_now:.0f}")
    if flow_score > 0:
        s6 = "bull"
        d6 = "Dòng tiền/độ rộng thị trường và chỉ báo MFI ủng hộ lực mua chủ động."
    elif flow_score < 0:
        s6 = "bear"
        d6 = "Dòng tiền suy yếu, áp lực rút ròng hoặc độ rộng nghiêng về bên bán."
    else:
        s6 = "neutral"
        d6 = "Dòng tiền và độ rộng cân bằng, chưa có sự lệch pha rõ rệt."
    c6 = _criterion("breadth_flow", "6. Độ rộng & Dòng tiền / Khối ngoại", s6, " • ".join(flow_notes[:2]), d6)

    # 7. Valuation & 52w Extremes
    lookback_52w = work.iloc[-252:] if len(work) >= 252 else work
    hi52 = _safe_float(lookback_52w["high"].max(), c_now)
    lo52 = _safe_float(lookback_52w["low"].min(), c_now)
    pos_52w = ((c_now - lo52) / max(hi52 - lo52, 1e-9)) * 100.0

    val_score = 0
    val_parts: list[str] = [f"Vị thế 52T: {pos_52w:.0f}%"]
    if valuation_info:
        pe = _safe_float(valuation_info.get("pe", valuation_info.get("peRatio")), 0.0)
        pb = _safe_float(valuation_info.get("pb", valuation_info.get("pbRatio")), 0.0)
        zone = str(valuation_info.get("valuationZone", valuation_info.get("assessment", ""))).lower()
        if pe > 0:
            val_parts.append(f"P/E {pe:.1f}x")
            if (is_index and pe <= 12.5) or (not is_index and pe <= 11.5):
                val_score += 1
            elif (is_index and pe >= 18.0) or (not is_index and pe >= 22.0):
                val_score -= 1
        if pb > 0 and pb <= 1.4:
            val_score += 1
        elif pb >= 3.5:
            val_score -= 1
        if any(k in zone for k in ("rẻ", "hấp dẫn", "chiết khấu", "undervalued")):
            val_score += 1
        elif any(k in zone for k in ("đắt", "cao", "overvalued")):
            val_score -= 1

    if pos_52w <= 22.0:
        val_score += 1
    elif pos_52w >= 90.0:
        val_score -= 1

    if val_score > 0:
        s7 = "bull"
        d7 = "Định giá hấp dẫn hoặc giá đang ở vùng chiết khấu sâu gần đáy 52 tuần."
    elif val_score < 0:
        s7 = "bear"
        d7 = "Định giá cao hoặc giá tiệm cận vùng đỉnh 52 tuần dễ xuất hiện rung lắc."
    else:
        s7 = "neutral"
        d7 = "Định giá và biên độ 52 tuần đang ở vùng hợp lý, chưa chạm ngưỡng cực trị."
    c7 = _criterion("valuation_extreme", "7. Định giá & Vùng cực trị", s7, " • ".join(val_parts[:2]), d7)

    criteria = [c1, c2, c3, c4, c5, c6, c7]
    bull_count = sum(1 for item in criteria if item["status"] == "bull")
    bear_count = sum(1 for item in criteria if item["status"] == "bear")
    neutral_count = 7 - bull_count - bear_count

    if bull_count >= 5:
        direction = "bull"
        verdict = "HỘI TỤ MẠNH ĐẢO CHIỀU TĂNG (TẠO ĐÁY)"
    elif bull_count >= 4 and bull_count > bear_count:
        direction = "bull"
        verdict = "TÍN HIỆU SỚM ĐẢO CHIỀU TĂNG"
    elif bear_count >= 5:
        direction = "bear"
        verdict = "HỘI TỤ MẠNH ĐẢO CHIỀU GIẢM (TẠO ĐỈNH)"
    elif bear_count >= 4 and bear_count > bull_count:
        direction = "bear"
        verdict = "CẢNH BÁO SỚM ĐẢO CHIỀU GIẢM"
    else:
        direction = "neutral"
        verdict = "CHƯA HỘI TỤ ĐỦ — ĐANG GIẰNG CO"

    return {
        "direction": direction,
        "verdict": verdict,
        "bullCount": bull_count,
        "bearCount": bear_count,
        "neutralCount": neutral_count,
        "totalCriteria": 7,
        "criteria": criteria,
    }
