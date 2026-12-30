from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
import requests

from src.data_loader import DEFAULT_VN100_UNIVERSE, VN_TZ, load_latest_ohlcv
from src.growth_screener import round_hose_tick
from src.kronos_engine import forecast_single_stock
from src.adaptive_forecaster import combine_three_ai_ensemble, forecast_adaptive_stock
from src.chronos_engine import forecast_chronos2_stock
from src.learning_ledger import get_learned_model_weights, record_prediction
from src.reversal_signals import evaluate_reversal_convergence

HEADERS_JSON = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}

ICB_SECTORS: list[tuple[str, str]] = [
    ("8300", "Ngân hàng"),
    ("8600", "Bất động sản"),
    ("8700", "Dịch vụ tài chính"),
    ("9500", "Công nghệ"),
    ("1700", "Tài nguyên & Thép"),
    ("3500", "Thực phẩm & Đồ uống"),
    ("0500", "Dầu khí"),
    ("1300", "Hóa chất & Phân bón"),
    ("2300", "Xây dựng & VLXD"),
    ("2700", "Công nghiệp & Vận tải"),
    ("5300", "Bán lẻ"),
    ("7500", "Điện, nước & Tiện ích"),
    ("4500", "Y tế & Dược"),
    ("8500", "Bảo hiểm"),
    ("5700", "Du lịch & Giải trí"),
    ("3700", "Hàng cá nhân & gia dụng"),
    ("6500", "Viễn thông"),
    ("3300", "Ôtô & Phụ tùng"),
    ("5500", "Truyền thông"),
]

_OVERVIEW_LOCK = threading.Lock()
_OVERVIEW_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_OVERVIEW_TTL_SECONDS = 300.0


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        v = float(val)
        return v if np.isfinite(v) else default
    try:
        v = float(str(val).replace(",", "").strip())
        return v if np.isfinite(v) else default
    except ValueError:
        return default


def classify_valuation(
    pe: float,
    pe_5y: float,
    pb: float,
    pb_5y: float,
    roe_pct: float = 0.0,
    div_yield_pct: float = 0.0,
) -> dict[str, Any]:
    """Classify valuation zone vs 5-year historical average and compute Fundamental (FA) score."""
    pe_disc = ((pe - pe_5y) / pe_5y) * 100.0 if pe > 0 and pe_5y > 0 else 0.0
    pb_disc = ((pb - pb_5y) / pb_5y) * 100.0 if pb > 0 and pb_5y > 0 else 0.0
    earnings_yield_pct = (100.0 / pe) if pe > 0 else 0.0

    avg_disc = (pe_disc + pb_disc) / 2.0 if (pe > 0 and pe_5y > 0 and pb > 0 and pb_5y > 0) else pe_disc
    if avg_disc <= -20.0:
        zone = "Rất rẻ"
        zone_code = "very_cheap"
    elif avg_disc <= -7.0:
        zone = "Hấp dẫn"
        zone_code = "cheap"
    elif avg_disc <= 12.0:
        zone = "Hợp lý"
        zone_code = "fair"
    else:
        zone = "Đắt"
        zone_code = "expensive"

    # FA Score (0 - 100): discount vs 5Y + profitability (ROE) + dividend yield
    pe_pts = max(0.0, min(35.0, 20.0 - pe_disc * 0.6))
    pb_pts = max(0.0, min(25.0, 14.0 - pb_disc * 0.45))
    roe_pts = max(0.0, min(25.0, roe_pct * 1.25))
    div_pts = max(0.0, min(15.0, div_yield_pct * 3.5))
    fa_score = round(max(0.0, min(100.0, pe_pts + pb_pts + roe_pts + div_pts)), 1)

    return {
        "peDiscountPct": round(pe_disc, 1),
        "pbDiscountPct": round(pb_disc, 1),
        "earningsYieldPct": round(earnings_yield_pct, 2),
        "zone": zone,
        "zoneCode": zone_code,
        "faScore": fa_score,
    }


def classify_rrg_quadrant(rs_ratio: float, rs_momentum: float) -> dict[str, str]:
    """Classify Relative Rotation Graph (RRG) quadrant relative to VN-Index (100, 100)."""
    rs = float(rs_ratio) if rs_ratio > 0 else 100.0
    mom = float(rs_momentum) if rs_momentum > 0 else 100.0
    if rs >= 100.0 and mom >= 100.0:
        return {"code": "leading", "label": "Dẫn dắt"}
    if rs >= 100.0 and mom < 100.0:
        return {"code": "weakening", "label": "Suy yếu"}
    if rs < 100.0 and mom >= 100.0:
        return {"code": "improving", "label": "Cải thiện"}
    return {"code": "lagging", "label": "Tụt hậu"}


def _wilder_rsi(closes: pd.Series, period: int = 14) -> float:
    delta = closes.diff().fillna(0.0)
    up = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    down = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = up / down.replace(0.0, 1e-9)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return float(rsi.iloc[-1])


def _adx_dmi(df: pd.DataFrame, period: int = 14) -> tuple[float, float, float]:
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    prev_c = c.shift(1).fillna(c.iloc[0])
    up_move = h.diff().fillna(0.0)
    down_move = (-l.diff()).fillna(0.0)
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean().replace(0.0, 1e-9)
    plus_di = 100.0 * (plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr)
    minus_di = 100.0 * (minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr)
    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, 1e-9))
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    return float(adx.iloc[-1]), float(plus_di.iloc[-1]), float(minus_di.iloc[-1])


def compute_vnindex_ta(df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive VN-Index Technical Analysis (MA, RSI, MACD, ADX, BB, S/R) & 180-bar history."""
    if df is None or df.empty or len(df) < 30:
        raise ValueError("Không đủ dữ liệu VN-Index để phân tích kỹ thuật.")

    ordered = df.sort_values("date").reset_index(drop=True)
    closes = ordered["close"].astype(float)
    highs = ordered["high"].astype(float)
    lows = ordered["low"].astype(float)
    vols = ordered["volume"].astype(float)

    last_close = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else last_close
    day_chg = last_close - prev_close
    day_chg_pct = (day_chg / prev_close) * 100.0 if prev_close > 0 else 0.0
    latest_date = pd.Timestamp(ordered["date"].iloc[-1]).strftime("%Y-%m-%d")

    ma20_s = closes.rolling(20, min_periods=5).mean()
    ma50_s = closes.rolling(50, min_periods=10).mean()
    ma150_s = closes.rolling(150, min_periods=20).mean()
    ma200_s = closes.rolling(200, min_periods=30).mean()
    vol_ma20_s = vols.rolling(20, min_periods=5).mean()

    ma20 = float(ma20_s.iloc[-1])
    ma50 = float(ma50_s.iloc[-1])
    ma150 = float(ma150_s.iloc[-1])
    ma200 = float(ma200_s.iloc[-1])

    rsi14 = _wilder_rsi(closes, 14)

    ema12 = closes.ewm(span=12, adjust=False).mean()
    ema26 = closes.ewm(span=26, adjust=False).mean()
    macd_s = ema12 - ema26
    macd_sig_s = macd_s.ewm(span=9, adjust=False).mean()
    macd = float(macd_s.iloc[-1])
    macd_sig = float(macd_sig_s.iloc[-1])
    macd_hist = macd - macd_sig

    adx14, plus_di, minus_di = _adx_dmi(ordered, 14)

    prev_c = closes.shift(1).fillna(closes.iloc[0])
    tr = pd.concat([(highs - lows).abs(), (highs - prev_c).abs(), (lows - prev_c).abs()], axis=1).max(axis=1)
    atr14 = float(tr.rolling(14, min_periods=5).mean().iloc[-1])
    atr14_pct = (atr14 / last_close) * 100.0 if last_close > 0 else 1.0

    std20 = float(closes.rolling(20, min_periods=5).std().iloc[-1] or 0.0)
    bb_upper = ma20 + 2.0 * std20
    bb_lower = ma20 - 2.0 * std20

    support1 = float(lows.tail(20).min())
    support2 = float(lows.tail(60).min())
    resistance1 = float(highs.tail(20).max())
    resistance2 = float(highs.tail(60).max())

    # TA Score (0 - 100)
    ta_pts = 50.0
    ta_pts += 12.0 if last_close >= ma20 else -10.0
    ta_pts += 14.0 if last_close >= ma50 else -12.0
    ta_pts += 14.0 if last_close >= ma200 else -12.0
    ta_pts += 8.0 if ma50 >= ma200 else -6.0
    ta_pts += 6.0 if macd >= macd_sig else -6.0
    if 50.0 <= rsi14 <= 68.0:
        ta_pts += 6.0
    elif rsi14 < 30.0:
        ta_pts += 3.0  # oversold bounce potential
    elif rsi14 > 75.0:
        ta_pts -= 4.0
    elif rsi14 < 40.0:
        ta_pts -= 6.0
    ta_score = round(max(0.0, min(100.0, ta_pts)), 1)

    if last_close >= ma50 and last_close >= ma200 and ma50 >= ma200:
        trend_verdict = "Tăng trưởng"
        trend_code = "uptrend"
    elif last_close >= ma200:
        trend_verdict = "Tích lũy"
        trend_code = "consolidating"
    elif last_close >= ma50:
        trend_verdict = "Hồi phục / Giằng co"
        trend_code = "rebound"
    else:
        trend_verdict = "Điều chỉnh / Suy giảm"
        trend_code = "downtrend"

    signals: list[str] = []
    if last_close >= ma50 and last_close >= ma200:
        signals.append(f"Chỉ số nằm trên cả MA50 ({ma50:,.1f}) và MA200 ({ma200:,.1f}) — xu hướng trung/dài hạn tích cực.")
    elif last_close < ma50 and last_close < ma200:
        signals.append(f"Chỉ số đang dưới cả MA50 ({ma50:,.1f}) và MA200 ({ma200:,.1f}) — xu hướng ngắn & dài hạn chịu áp lực bán.")
    else:
        signals.append(f"Chỉ số nằm giữa MA50 ({ma50:,.1f}) và MA200 ({ma200:,.1f}) — trạng thái giằng co chọn hướng.")

    if rsi14 <= 30.0:
        signals.append(f"RSI(14) = {rsi14:.1f} rơi vào vùng QUÁ BÁN — có thể xuất hiện nhịp hồi kỹ thuật quanh vùng hỗ trợ.")
    elif rsi14 >= 70.0:
        signals.append(f"RSI(14) = {rsi14:.1f} vào vùng QUÁ MUA — thận trọng rung lắc ngắn hạn.")
    else:
        signals.append(f"RSI(14) = {rsi14:.1f} ({'trung tính tích cực' if rsi14 >= 50 else 'trung tính yếu'}).")

    signals.append(
        f"MACD ({macd:+.2f}) đang nằm {'trên' if macd >= macd_sig else 'dưới'} Signal ({macd_sig:+.2f}), "
        f"Histogram {macd_hist:+.2f}; ADX(14) = {adx14:.1f} (+DI {plus_di:.1f} / -DI {minus_di:.1f})."
    )
    signals.append(
        f"Vùng hỗ trợ gần: {support1:,.1f} / {support2:,.1f} điểm • Vùng kháng cự: {resistance1:,.1f} / {resistance2:,.1f} điểm."
    )

    hist_df = ordered.assign(ma50=ma50_s, ma200=ma200_s, volMa20=vol_ma20_s).tail(180).reset_index(drop=True)
    history = {
        "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in hist_df["date"]],
        "open": [round(float(x), 2) for x in hist_df["open"]],
        "high": [round(float(x), 2) for x in hist_df["high"]],
        "low": [round(float(x), 2) for x in hist_df["low"]],
        "close": [round(float(x), 2) for x in hist_df["close"]],
        "volume": [round(float(x), 0) for x in hist_df["volume"]],
        "ma50": [round(float(x), 2) if pd.notna(x) else None for x in hist_df["ma50"]],
        "ma200": [round(float(x), 2) if pd.notna(x) else None for x in hist_df["ma200"]],
        "volMa20": [round(float(x), 0) if pd.notna(x) else None for x in hist_df["volMa20"]],
    }

    return {
        "latestDate": latest_date,
        "close": round(last_close, 2),
        "dayChange": round(day_chg, 2),
        "dayChgPct": round(day_chg_pct, 2),
        "ma20": round(ma20, 2),
        "ma50": round(ma50, 2),
        "ma150": round(ma150, 2),
        "ma200": round(ma200, 2),
        "rsi14": round(rsi14, 1),
        "macd": round(macd, 2),
        "macdSignal": round(macd_sig, 2),
        "macdHist": round(macd_hist, 2),
        "adx14": round(adx14, 1),
        "plusDi": round(plus_di, 1),
        "minusDi": round(minus_di, 1),
        "atr14Pct": round(atr14_pct, 2),
        "bbUpper": round(bb_upper, 2),
        "bbLower": round(bb_lower, 2),
        "support1": round(support1, 2),
        "support2": round(support2, 2),
        "resistance1": round(resistance1, 2),
        "resistance2": round(resistance2, 2),
        "trendVerdict": trend_verdict,
        "trendCode": trend_code,
        "taScore": ta_score,
        "signals": signals,
        "history": history,
    }


def _fetch_ratios_batch(codes: list[str], ratio_codes: list[str], timeout: int = 10) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/ratios/latest",
            params={
                "filter": "ratioCode:" + ",".join(ratio_codes),
                "where": "code:" + ",".join(codes),
                "order": "reportDate",
                "size": 600,
            },
            headers=HEADERS_JSON,
            timeout=timeout,
        )
        if resp.ok:
            for item in (resp.json().get("data") or []):
                c = str(item.get("code") or "").strip().upper()
                rc = str(item.get("ratioCode") or "").strip().upper()
                if c and rc and item.get("value") is not None:
                    out.setdefault(c, {})[rc] = _to_float(item.get("value"))
    except Exception:
        pass
    return out


def _fetch_sector_members(timeout: int = 8) -> dict[str, list[str]]:
    vn100_set = set(DEFAULT_VN100_UNIVERSE)
    out: dict[str, list[str]] = {}
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/industry_classification",
            params={"q": "industryLevel:2", "size": 30},
            headers=HEADERS_JSON,
            timeout=timeout,
        )
        if resp.ok:
            for item in (resp.json().get("data") or []):
                code = str(item.get("industryCode") or "").strip()
                raw_codes = [s.strip().upper() for s in str(item.get("codeList") or "").split(",") if s.strip()]
                vn100_members = [s for s in raw_codes if s in vn100_set]
                out[code] = (vn100_members or raw_codes)[:5]
    except Exception:
        pass
    return out


def _fetch_vnindex_market_prices(timeout: int = 8) -> dict[str, Any]:
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/vnmarket_prices",
            params={"sort": "date", "q": "code:VNINDEX", "size": 25},
            headers=HEADERS_JSON,
            timeout=timeout,
        )
        if not resp.ok:
            return {}
        rows = resp.json().get("data") or []
        if not rows:
            return {}
        latest = rows[0]
        past_vals = [_to_float(r.get("nmValue")) / 1e9 for r in rows[1:21] if _to_float(r.get("nmValue")) > 0]
        avg20_bn = round(float(np.mean(past_vals)), 1) if past_vals else 0.0
        matched_bn = round(_to_float(latest.get("nmValue")) / 1e9, 1)
        pt_bn = round(_to_float(latest.get("ptValue")) / 1e9, 1)
        vs_avg_pct = round(((matched_bn - avg20_bn) / avg20_bn) * 100.0, 1) if avg20_bn > 0 else 0.0
        return {
            "date": str(latest.get("date") or "")[:10],
            "breadth": {
                "advances": int(_to_float(latest.get("advances"))),
                "declines": int(_to_float(latest.get("declines"))),
                "noChange": int(_to_float(latest.get("noChange"))),
                "ceiling": int(_to_float(latest.get("ceilingStocks"))),
                "floor": int(_to_float(latest.get("floorStocks"))),
            },
            "liquidity": {
                "matchedBn": matched_bn,
                "putThroughBn": pt_bn,
                "totalBn": round(matched_bn + pt_bn, 1),
                "avg20Bn": avg20_bn,
                "vsAvg20Pct": vs_avg_pct,
            },
        }
    except Exception:
        return {}


def build_sector_rows(
    ratio_map: dict[str, dict[str, float]],
    member_map: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Build FA + TA analysis rows for all 19 ICB Level-2 sectors."""
    rows: list[dict[str, Any]] = []
    for code, name in ICB_SECTORS:
        d = ratio_map.get(code) or {}
        if not d:
            continue

        pe = _to_float(d.get("PRICE_TO_EARNINGS"))
        pe_5y = _to_float(d.get("PRICE_TO_EARNINGS_AVG_CR_5Y")) or pe
        pb = _to_float(d.get("PRICE_TO_BOOK"))
        pb_5y = _to_float(d.get("PRICE_TO_BOOK_AVG_CR_5Y")) or pb
        ps = _to_float(d.get("PRICE_TO_SALES"))
        mcap_trn = round(_to_float(d.get("MARKETCAP")) / 1e12, 1)
        div_pct = round(_to_float(d.get("DIVIDEND_YIELD")) * 100.0, 2)

        raw_roe = _to_float(d.get("ROAE_TR_AVG5Q")) * 100.0
        # Fallback implied ROE = (P/B) / (P/E) when sector ROAE_TR_AVG5Q isn't reported
        roe_pct = round(raw_roe, 1) if raw_roe > 0 else (round(min(60.0, (pb / pe) * 100.0), 1) if pe > 0 and pb > 0 else 0.0)

        val_info = classify_valuation(pe, pe_5y, pb, pb_5y, roe_pct=roe_pct, div_yield_pct=div_pct)

        chg_1d = round(_to_float(d.get("PRICE_CHG_PCT_CR_1D")) * 100.0, 2)
        chg_5d = round(_to_float(d.get("PRICE_CHG_PCT_CR_5D")) * 100.0, 2)
        chg_1m = round(_to_float(d.get("PRICE_CHG_PCT_CR_1M")) * 100.0, 2)
        chg_3m = round(_to_float(d.get("PRICE_CHG_PCT_CR_3M")) * 100.0, 2)
        chg_6m = round(_to_float(d.get("PRICE_CHG_PCT_CR_6M")) * 100.0, 2)
        chg_1y = round(_to_float(d.get("PRICE_CHG_PCT_CR_1Y")) * 100.0, 2)
        chg_ytd = round(_to_float(d.get("PRICE_CHG_PCT_CR_YD")) * 100.0, 2)

        rs_ratio = round(_to_float(d.get("DAILY_JDK_RS_CR"), 100.0), 2)
        rs_mom = round(_to_float(d.get("DAILY_JDK_RS_MOMENTUM_CR"), 100.0), 2)
        rrg = classify_rrg_quadrant(rs_ratio, rs_mom)
        liq_trend_pct = round(_to_float(d.get("NMVALUE_AVG5D_CHG_PCT_P5D_15D")) * 100.0, 1)

        # TA Score (0 - 100): RRG strength + momentum + liquidity trend
        ta_pts = 50.0
        ta_pts += max(-20.0, min(20.0, (rs_ratio - 100.0) * 6.0))
        ta_pts += max(-15.0, min(15.0, (rs_mom - 100.0) * 6.5))
        ta_pts += max(-10.0, min(10.0, chg_1m * 0.9))
        ta_pts += max(-8.0, min(8.0, liq_trend_pct * 0.25))
        ta_score = round(max(0.0, min(100.0, ta_pts)), 1)

        total_score = round(0.45 * val_info["faScore"] + 0.55 * ta_score, 1)

        if rrg["code"] == "leading" and val_info["zoneCode"] in {"very_cheap", "cheap", "fair"}:
            verdict = "Ưu tiên cao"
        elif rrg["code"] == "improving" or (val_info["zoneCode"] in {"very_cheap", "cheap"} and total_score >= 55):
            verdict = "Tích lũy / Canh mua"
        elif rrg["code"] == "weakening":
            verdict = "Chốt lời dần"
        else:
            verdict = "Đứng ngoài"

        rationale = (
            f"P/E {pe:.1f}x ({val_info['peDiscountPct']:+.0f}% vs TB 5N), P/B {pb:.2f}x • "
            f"RRG: {rrg['label']} (RS {rs_ratio:.1f}, Mom {rs_mom:.1f}) • 1T {chg_1m:+.1f}%."
        )

        rows.append(
            {
                "code": code,
                "name": name,
                "marketCapTrn": mcap_trn,
                "pe": round(pe, 2),
                "pe5y": round(pe_5y, 2),
                "peDiscountPct": val_info["peDiscountPct"],
                "pb": round(pb, 2),
                "pb5y": round(pb_5y, 2),
                "pbDiscountPct": val_info["pbDiscountPct"],
                "ps": round(ps, 2),
                "roePct": roe_pct,
                "divYieldPct": div_pct,
                "earningsYieldPct": val_info["earningsYieldPct"],
                "valuationZone": val_info["zone"],
                "valuationCode": val_info["zoneCode"],
                "faScore": val_info["faScore"],
                "chg1d": chg_1d,
                "chg5d": chg_5d,
                "chg1m": chg_1m,
                "chg3m": chg_3m,
                "chg6m": chg_6m,
                "chg1y": chg_1y,
                "chgYtd": chg_ytd,
                "rsRatio": rs_ratio,
                "rsMomentum": rs_mom,
                "rrg": rrg,
                "liqTrendPct": liq_trend_pct,
                "taScore": ta_score,
                "totalScore": total_score,
                "verdict": verdict,
                "rationale": rationale,
                "topTickers": member_map.get(code, [])[:5],
            }
        )

    rows.sort(key=lambda r: (r["totalScore"], r["taScore"]), reverse=True)
    return rows


def get_market_and_sectors_analysis(
    *,
    cache_dir: Union[str, Path] = "data_cache",
    include_kronos: bool = True,
    model_key: str = "small",
    lookback: int = 90,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Build complete Fundamental (FA) + Technical (TA) report for VN-Index and all 19 ICB sectors."""
    m_key = (model_key or "small").strip().lower()
    if m_key not in {"small", "mini"}:
        m_key = "small"
    lb = max(40, min(256, int(lookback)))
    cache_key = (bool(include_kronos), m_key, lb, str(Path(cache_dir).resolve()))

    now = time.monotonic()
    with _OVERVIEW_LOCK:
        if not force_refresh and cache_key in _OVERVIEW_CACHE:
            ts, cached = _OVERVIEW_CACHE[cache_key]
            if (now - ts) < _OVERVIEW_TTL_SECONDS:
                return cached

    t0 = time.perf_counter()
    all_codes = ["VNINDEX"] + [c for c, _ in ICB_SECTORS]
    fa_ratios = [
        "PRICE_TO_EARNINGS", "PRICE_TO_EARNINGS_AVG_CR_5Y",
        "PRICE_TO_BOOK", "PRICE_TO_BOOK_AVG_CR_5Y",
        "PRICE_TO_SALES", "DIVIDEND_YIELD", "MARKETCAP",
        "ROAE_TR_AVG5Q", "ROAA_TR_AVG5Q",
        "OVER_MA50D_PCT_CR", "OVER_MA200D_PCT_CR",
    ]
    ta_ratios = [
        "DAILY_JDK_RS_CR", "DAILY_JDK_RS_MOMENTUM_CR",
        "NMVALUE_AVG5D_CHG_PCT_P5D_15D",
        "PRICE_CHG_PCT_CR_1D", "PRICE_CHG_PCT_CR_5D",
        "PRICE_CHG_PCT_CR_1M", "PRICE_CHG_PCT_CR_3M",
        "PRICE_CHG_PCT_CR_6M", "PRICE_CHG_PCT_CR_1Y", "PRICE_CHG_PCT_CR_YD",
    ]

    with ThreadPoolExecutor(max_workers=5) as pool:
        f_fa = pool.submit(_fetch_ratios_batch, all_codes, fa_ratios)
        f_ta = pool.submit(_fetch_ratios_batch, all_codes, ta_ratios)
        f_mem = pool.submit(_fetch_sector_members)
        f_mkt = pool.submit(_fetch_vnindex_market_prices)
        f_idx_df = pool.submit(load_latest_ohlcv, "VNINDEX", cache_dir, force_refresh)

        fa_map = f_fa.result()
        ta_map = f_ta.result()
        member_map = f_mem.result()
        mkt_prices = f_mkt.result()
        vnindex_df = f_idx_df.result()

    merged_ratios: dict[str, dict[str, float]] = {}
    for code in all_codes:
        merged_ratios[code] = {**(fa_map.get(code) or {}), **(ta_map.get(code) or {})}

    # VN-Index FA
    vi_r = merged_ratios.get("VNINDEX") or {}
    vi_pe = _to_float(vi_r.get("PRICE_TO_EARNINGS"))
    vi_pe_5y = _to_float(vi_r.get("PRICE_TO_EARNINGS_AVG_CR_5Y")) or vi_pe
    vi_pb = _to_float(vi_r.get("PRICE_TO_BOOK"))
    vi_pb_5y = _to_float(vi_r.get("PRICE_TO_BOOK_AVG_CR_5Y")) or vi_pb
    vi_ps = _to_float(vi_r.get("PRICE_TO_SALES"))
    vi_roe = round(_to_float(vi_r.get("ROAE_TR_AVG5Q")) * 100.0, 2)
    vi_roa = round(_to_float(vi_r.get("ROAA_TR_AVG5Q")) * 100.0, 2)
    vi_div = round(_to_float(vi_r.get("DIVIDEND_YIELD")) * 100.0, 2)
    vi_mcap_trn = round(_to_float(vi_r.get("MARKETCAP")) / 1e12, 0)
    over_ma50_pct = round(_to_float(vi_r.get("OVER_MA50D_PCT_CR")) * 100.0, 1)
    over_ma200_pct = round(_to_float(vi_r.get("OVER_MA200D_PCT_CR")) * 100.0, 1)

    vi_val = classify_valuation(vi_pe, vi_pe_5y, vi_pb, vi_pb_5y, roe_pct=vi_roe, div_yield_pct=vi_div)
    vi_fa = {
        "pe": round(vi_pe, 2),
        "pe5y": round(vi_pe_5y, 2),
        "peDiscountPct": vi_val["peDiscountPct"],
        "pb": round(vi_pb, 2),
        "pb5y": round(vi_pb_5y, 2),
        "pbDiscountPct": vi_val["pbDiscountPct"],
        "ps": round(vi_ps, 2),
        "roePct": vi_roe,
        "roaPct": vi_roa,
        "divYieldPct": vi_div,
        "earningsYieldPct": vi_val["earningsYieldPct"],
        "marketCapTrn": vi_mcap_trn,
        "valuationZone": vi_val["zone"],
        "valuationCode": vi_val["zoneCode"],
        "faScore": vi_val["faScore"],
        "chg1m": round(_to_float(vi_r.get("PRICE_CHG_PCT_CR_1M")) * 100.0, 2),
        "chg3m": round(_to_float(vi_r.get("PRICE_CHG_PCT_CR_3M")) * 100.0, 2),
        "chg6m": round(_to_float(vi_r.get("PRICE_CHG_PCT_CR_6M")) * 100.0, 2),
        "chg1y": round(_to_float(vi_r.get("PRICE_CHG_PCT_CR_1Y")) * 100.0, 2),
        "chgYtd": round(_to_float(vi_r.get("PRICE_CHG_PCT_CR_YD")) * 100.0, 2),
    }

    vi_fa_summary = [
        f"Định giá P/E = {vi_pe:.2f}x ({vi_val['peDiscountPct']:+.1f}% so với TB 5 năm {vi_pe_5y:.2f}x) — vùng {vi_val['zone']}.",
        f"P/B = {vi_pb:.2f}x ({vi_val['pbDiscountPct']:+.1f}% so với TB 5 năm {vi_pb_5y:.2f}x); Lợi suất lợi nhuận (E/P) ≈ {vi_val['earningsYieldPct']:.1f}%/năm.",
        f"Chất lượng sinh lời toàn thị trường: ROE = {vi_roe:.1f}%, ROA = {vi_roa:.2f}%, tỷ suất cổ tức = {vi_div:.2f}%.",
    ]

    # VN-Index TA
    vi_ta = compute_vnindex_ta(vnindex_df)
    vi_ta["overMa50Pct"] = over_ma50_pct
    vi_ta["overMa200Pct"] = over_ma200_pct
    vi_ta_history = vi_ta.pop("history")
    vi_ta_summary = [
        *vi_ta["signals"],
        f"Độ rộng xu hướng HOSE: {over_ma50_pct:.1f}% cổ phiếu trên MA50 • {over_ma200_pct:.1f}% cổ phiếu trên MA200.",
    ]

    # Optional Kronos + Chronos-2 + Adaptive ML 15-session forecast for VN-Index
    vi_kronos: Optional[dict[str, Any]] = None
    vi_chronos2: Optional[dict[str, Any]] = None
    vi_adaptive: Optional[dict[str, Any]] = None
    vi_ai_consensus: Optional[dict[str, Any]] = None
    if include_kronos:
        try:
            vi_kronos = forecast_single_stock(
                vnindex_df,
                pred_len=15,
                n_samples=10,
                model_key=m_key,
                lookback=lb,
                is_index=True,
            )
            # Keep index decimal precision on predicted chart values
            for b in vi_kronos.get("predictedBars") or []:
                b["open"] = round(float(b["open"]), 2)
                b["high"] = round(float(b["high"]), 2)
                b["low"] = round(float(b["low"]), 2)
                b["close"] = round(float(b["close"]), 2)
        except Exception:
            vi_kronos = None

        try:
            vi_chronos2 = forecast_chronos2_stock(
                vnindex_df,
                pred_len=15,
                lookback=lb,
                is_index=True,
            )
        except Exception:
            vi_chronos2 = None

        try:
            vi_adaptive = forecast_adaptive_stock(
                vnindex_df,
                pred_len=15,
                is_index=True,
            )
        except Exception:
            vi_adaptive = None

        if vi_kronos is not None:
            try:
                learned_w = get_learned_model_weights("VNINDEX")
            except Exception:
                learned_w = None
            vi_ai_consensus = combine_three_ai_ensemble(
                vi_kronos, vi_chronos2, vi_adaptive, df=vnindex_df, is_index=True, learned_weights=learned_w
            )
            try:
                record_prediction(
                    "VNINDEX",
                    vi_ta["latestDate"],
                    float(vi_ta["close"]),
                    15,
                    vi_kronos,
                    vi_chronos2,
                    vi_adaptive,
                    vi_ai_consensus,
                )
            except Exception:
                pass

    sectors = build_sector_rows(merged_ratios, member_map)
    quad_counts = {"leading": 0, "improving": 0, "weakening": 0, "lagging": 0}
    for s in sectors:
        qc = s["rrg"]["code"]
        quad_counts[qc] = quad_counts.get(qc, 0) + 1

    vi_reversal = evaluate_reversal_convergence(
        vnindex_df,
        is_index=True,
        valuation_info=vi_fa,
        breadth_info=mkt_prices.get("breadth") or {},
        foreign_info=mkt_prices.get("liquidity") or {},
    )

    payload = {
        "updatedAt": pd.Timestamp.now(tz=VN_TZ).strftime("%H:%M:%S • %d/%m/%Y"),
        "elapsedMs": int(round((time.perf_counter() - t0) * 1000)),
        "kronosLookback": lb,
        "vnindex": {
            "fa": vi_fa,
            "ta": vi_ta,
            "breadth": mkt_prices.get("breadth") or {},
            "liquidity": mkt_prices.get("liquidity") or {},
            "reversalSignals": vi_reversal,
            "kronos": vi_kronos,
            "chronos2": vi_chronos2,
            "adaptive": vi_adaptive,
            "aiConsensus": vi_ai_consensus,
            "history": vi_ta_history,
            "faSummary": vi_fa_summary,
            "taSummary": vi_ta_summary,
        },
        "sectors": sectors,
        "quadrantCounts": quad_counts,
        "topLeadingSectors": [s["name"] for s in sectors if s["rrg"]["code"] == "leading"][:4],
        "topValueSectors": [s["name"] for s in sorted(sectors, key=lambda x: x["faScore"], reverse=True)[:4]],
    }
    with _OVERVIEW_LOCK:
        _OVERVIEW_CACHE[cache_key] = (time.monotonic(), payload)
    return payload
