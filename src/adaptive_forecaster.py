from __future__ import annotations

import math
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.kronos_engine import (
    DEFAULT_DAILY_LIMIT,
    _round_price,
    future_hose_timestamps,
)


def _wilder_rsi_series(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff().fillna(0.0)
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / (loss + 1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def _build_causal_features(
    ordered_df: pd.DataFrame,
    vnindex_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build strictly causal (zero look-ahead) technical & market features for each bar."""
    c = ordered_df["close"].astype(float)
    h = ordered_df["high"].astype(float)
    l = ordered_df["low"].astype(float)
    v = ordered_df["volume"].astype(float).clip(lower=0.0)

    ma20 = c.rolling(20, min_periods=10).mean()
    ma50 = c.rolling(50, min_periods=20).mean()
    ma200 = c.rolling(200, min_periods=60).mean()

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=5).mean()

    up_move = h.diff()
    dn_move = -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    tr_s = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=c.index).ewm(alpha=1.0 / 14.0, adjust=False).mean() / (tr_s + 1e-9)
    minus_di = 100.0 * pd.Series(minus_dm, index=c.index).ewm(alpha=1.0 / 14.0, adjust=False).mean() / (tr_s + 1e-9)

    v_ma5 = v.rolling(5, min_periods=2).mean()
    v_ma20 = v.rolling(20, min_periods=5).mean()
    hh60 = h.rolling(60, min_periods=15).max()
    ll60 = l.rolling(60, min_periods=15).min()

    feats = pd.DataFrame(
        {
            "ret1": c.pct_change(1),
            "ret3": c.pct_change(3),
            "ret5": c.pct_change(5),
            "ret10": c.pct_change(10),
            "ret20": c.pct_change(20),
            "ret60": c.pct_change(60),
            "c_ma20": (c / (ma20 + 1e-9)) - 1.0,
            "c_ma50": (c / (ma50 + 1e-9)) - 1.0,
            "c_ma200": (c / (ma200 + 1e-9)) - 1.0,
            "ma20_ma50": (ma20 / (ma50 + 1e-9)) - 1.0,
            "ma50_slope10": ma50.pct_change(10),
            "rsi14": (_wilder_rsi_series(c, 14) - 50.0) / 50.0,
            "macd_hist": (macd - macd_sig) / (c + 1e-9),
            "di_spread": (plus_di - minus_di) / 100.0,
            "atr14_pct": atr14 / (c + 1e-9),
            "vol_ratio": (v_ma5 / (v_ma20 + 1.0)) - 1.0,
            "dist_hh60": (c / (hh60 + 1e-9)) - 1.0,
            "dist_ll60": (c / (ll60 + 1e-9)) - 1.0,
        },
        index=ordered_df.index,
    )

    # Causal VN-Index context (strictly sliced <= last date of ordered_df)
    vni_ma50_s = pd.Series(0.0, index=ordered_df.index)
    vni_ret20_s = pd.Series(0.0, index=ordered_df.index)
    if vnindex_df is not None and not vnindex_df.empty:
        d_norm = pd.to_datetime(ordered_df["date"]).dt.tz_localize(None).dt.normalize()
        last_dt = pd.Timestamp(d_norm.iloc[-1])

        v_df = vnindex_df.copy()
        v_df["d_norm"] = pd.to_datetime(v_df["date"]).dt.tz_localize(None).dt.normalize()
        v_df = v_df[v_df["d_norm"] <= last_dt].drop_duplicates(subset=["d_norm"], keep="last").sort_values("d_norm")
        if len(v_df) >= 20:
            vc = v_df["close"].astype(float)
            v_ma50 = vc.rolling(50, min_periods=20).mean()
            v_tmp = pd.DataFrame(
                {
                    "v_ma50": (vc / (v_ma50 + 1e-9)) - 1.0,
                    "v_ret20": vc.pct_change(20),
                },
                index=v_df["d_norm"],
            )
            aligned = v_tmp.reindex(d_norm).ffill().fillna(0.0)
            vni_ma50_s = pd.Series(aligned["v_ma50"].to_numpy(dtype=float), index=ordered_df.index)
            vni_ret20_s = pd.Series(aligned["v_ret20"].to_numpy(dtype=float), index=ordered_df.index)

    feats["vni_ma50"] = vni_ma50_s
    feats["vni_ret20"] = vni_ret20_s
    feats = feats.replace([np.inf, -np.inf], np.nan)
    return feats


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def forecast_adaptive_stock(
    df: pd.DataFrame,
    *,
    vnindex_df: Optional[pd.DataFrame] = None,
    pred_len: int = 20,
    daily_limit: float = DEFAULT_DAILY_LIMIT,
    is_index: bool = False,
    max_train_bars: int = 900,
) -> dict[str, Any]:
    """Per-stock adaptive Ridge ML forecaster trained causally on the stock's own history."""
    t0 = time.perf_counter()
    p_len = max(5, min(30, int(pred_len)))
    ordered = (
        df.sort_values("date")
        .dropna(subset=["date", "open", "high", "low", "close", "volume"])
        .reset_index(drop=True)
    )
    if len(ordered) > max_train_bars:
        ordered = ordered.tail(max_train_bars).reset_index(drop=True)

    if len(ordered) < 90:
        return {"available": False, "reason": "Không đủ dữ liệu lịch sử (>= 90 phiên)."}

    feats_df = _build_causal_features(ordered, vnindex_df=vnindex_df)
    closes = ordered["close"].astype(float).to_numpy()
    last_close = float(closes[-1])
    last_dt = pd.Timestamp(pd.to_datetime(ordered["date"].iloc[-1]).tz_localize(None))

    X_all = feats_df.fillna(0.0).to_numpy(dtype=float)
    X_cur = X_all[-1:].copy()

    anchors = sorted({h for h in (1, 3, 5, 10, 15, p_len) if 1 <= h <= p_len})
    anchor_pred_rets: dict[int, float] = {}
    anchor_sigmas: dict[int, float] = {}
    wf_mae_final = 4.0
    wf_dir_final = 50.0

    # Warmup skip 60 bars so rolling MAs & RSI are well-formed
    min_start = min(60, max(25, len(ordered) // 4))

    for h in anchors:
        n_valid = len(ordered) - h
        if n_valid - min_start < 40:
            anchor_pred_rets[h] = 0.0
            anchor_sigmas[h] = max(0.015, 0.018 * math.sqrt(h))
            continue

        idx_range = np.arange(min_start, n_valid)
        X_h = X_all[idx_range]
        y_h = (closes[idx_range + h] / np.maximum(1.0, closes[idx_range])) - 1.0
        # Clip extreme outlier jumps in training labels to keep regression stable
        y_h = np.clip(y_h, -0.45, 0.45)

        # Out-of-sample walk-forward residual check on last 20% of training rows (strictly < cutoff)
        split = max(30, int(len(X_h) * 0.80))
        scaler_wf = StandardScaler()
        X_tr_s = scaler_wf.fit_transform(X_h[:split])
        w_tr = np.exp(np.linspace(-1.2, 0.0, split))
        reg_wf = Ridge(alpha=25.0)
        reg_wf.fit(X_tr_s, y_h[:split], sample_weight=w_tr)
        val_pred = reg_wf.predict(scaler_wf.transform(X_h[split:]))
        val_true = y_h[split:]
        residuals = val_true - val_pred
        sigma = float(np.std(residuals)) if len(residuals) >= 5 else float(np.std(y_h))
        sigma = max(0.01, min(0.25, sigma))
        anchor_sigmas[h] = sigma

        if h == anchors[-1] and len(val_true) >= 5:
            wf_mae_final = round(float(np.mean(np.abs(residuals))) * 100.0, 2)
            wf_dir_final = round(float(np.mean((val_pred >= 0) == (val_true >= 0))) * 100.0, 1)

        # Fit final causal model on all available samples up to cutoff - h with recency weights
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X_h)
        w_all = np.exp(np.linspace(-1.5, 0.0, len(X_h)))
        reg = Ridge(alpha=25.0)
        reg.fit(X_s, y_h, sample_weight=w_all)
        pred_ret = float(reg.predict(scaler.transform(X_cur))[0])
        # Conservative clipping by horizon
        max_ret = min(0.35, daily_limit * h * 0.8)
        anchor_pred_rets[h] = float(np.clip(pred_ret, -max_ret, max_ret))

    # Interpolate daily predicted returns & sigmas across 1..p_len
    anchor_x = np.array([0] + anchors, dtype=float)
    anchor_y = np.array([0.0] + [anchor_pred_rets[h] for h in anchors], dtype=float)
    anchor_s = np.array([0.0] + [anchor_sigmas[h] for h in anchors], dtype=float)

    steps = np.arange(1, p_len + 1, dtype=float)
    daily_rets = np.interp(steps, anchor_x, anchor_y)
    daily_sigs = np.interp(steps, anchor_x, anchor_s)

    # Convert returns to prices & clamp step-by-step to HOSE daily limits
    p10_arr = np.zeros(p_len, dtype=float)
    p25_arr = np.zeros(p_len, dtype=float)
    p50_arr = np.zeros(p_len, dtype=float)
    p75_arr = np.zeros(p_len, dtype=float)
    p90_arr = np.zeros(p_len, dtype=float)

    min_px = max(10.0, last_close * 0.1)
    for t in range(p_len):
        r = daily_rets[t]
        s = daily_sigs[t]
        raw_q = np.array(
            [
                last_close * (1.0 + r - 1.2816 * s),
                last_close * (1.0 + r - 0.6745 * s),
                last_close * (1.0 + r),
                last_close * (1.0 + r + 0.6745 * s),
                last_close * (1.0 + r + 1.2816 * s),
            ],
            dtype=float,
        )
        ref = last_close if t == 0 else p50_arr[t - 1]
        lo = max(min_px, ref * (1.0 - daily_limit))
        hi = ref * (1.0 + daily_limit)
        clamped = np.maximum.accumulate(np.clip(raw_q, lo, hi))
        p10_arr[t], p25_arr[t], p50_arr[t], p75_arr[t], p90_arr[t] = clamped

    y_ts = future_hose_timestamps(last_dt, p_len)
    dates_str = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in y_ts]
    bands = {
        "dates": dates_str,
        "p10": [_round_price(x, is_index) for x in p10_arr],
        "p25": [_round_price(x, is_index) for x in p25_arr],
        "p50": [_round_price(x, is_index) for x in p50_arr],
        "p75": [_round_price(x, is_index) for x in p75_arr],
        "p90": [_round_price(x, is_index) for x in p90_arr],
    }

    horizons: list[dict[str, Any]] = []
    for h in sorted({5, 10, p_len}):
        if h > p_len:
            continue
        idx = h - 1
        med_px = _round_price(float(p50_arr[idx]), is_index)
        exp_pct = round(((float(p50_arr[idx]) / last_close) - 1.0) * 100.0, 2)
        p10_pct = round(((float(p10_arr[idx]) / last_close) - 1.0) * 100.0, 2)
        p90_pct = round(((float(p90_arr[idx]) / last_close) - 1.0) * 100.0, 2)
        z_up = (float(p50_arr[idx]) - last_close) / max(1e-6, float(daily_sigs[idx]) * last_close)
        prob_up = round(max(2.0, min(98.0, _norm_cdf(z_up) * 100.0)), 1)
        horizons.append(
            {
                "horizon": h,
                "date": dates_str[idx],
                "medianPrice": med_px,
                "expectedPct": exp_pct,
                "p10Pct": p10_pct,
                "p90Pct": p90_pct,
                "probUpPct": prob_up,
            }
        )

    final_h = horizons[-1]
    exp_end = float(final_h["expectedPct"])
    p_up = float(final_h["probUpPct"])
    raw_score = 45.0 + exp_end * 2.2 + (p_up - 50.0) * 0.55
    adaptive_score = round(max(0.0, min(100.0, raw_score)), 1)

    if exp_end >= 5.0 and p_up >= 60.0:
        verdict = "TĂNG MẠNH"
    elif exp_end >= 1.5 and p_up >= 52.0:
        verdict = "TĂNG"
    elif exp_end <= -1.5 and p_up <= 46.0:
        verdict = "GIẢM"
    else:
        verdict = "ĐI NGANG"

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    return {
        "available": True,
        "modelLabel": "Adaptive ML (Học riêng mã)",
        "trainBars": len(ordered),
        "predLen": p_len,
        "wfMaePct": wf_mae_final,
        "wfDirAccPct": wf_dir_final,
        "bands": bands,
        "horizons": horizons,
        "expectedPctFinal": float(final_h["expectedPct"]),
        "probUpPct": float(final_h["probUpPct"]),
        "medianPriceFinal": float(final_h["medianPrice"]),
        "p10PctFinal": float(final_h["p10Pct"]),
        "p90PctFinal": float(final_h["p90Pct"]),
        "adaptiveScore": adaptive_score,
        "verdict": verdict,
        "elapsedMs": elapsed_ms,
    }


def combine_three_ai_ensemble(
    kronos: dict[str, Any],
    chronos2: Optional[dict[str, Any]],
    adaptive: Optional[dict[str, Any]],
    *,
    df: Optional[pd.DataFrame] = None,
    is_index: bool = False,
    learned_weights: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Error-weighted & regime-aware ensemble combining Kronos, Chronos-2, and Adaptive ML."""
    c2_ok = bool(chronos2 and chronos2.get("available"))
    ad_ok = bool(adaptive and adaptive.get("available"))

    # Base weights
    w_k = 0.25
    w_c = 0.30 if c2_ok else 0.0
    w_a = 0.45 if ad_ok else 0.0

    # Blend in real-world empirical weights from SQLite learning ledger when available
    lw_applied = False
    if learned_weights and learned_weights.get("applied"):
        lw_k = float(learned_weights.get("kronos") or w_k)
        lw_c = float(learned_weights.get("chronos2") or w_c) if c2_ok else 0.0
        lw_a = float(learned_weights.get("adaptive") or w_a) if ad_ok else 0.0
        w_k = 0.5 * w_k + 0.5 * lw_k
        w_c = (0.5 * w_c + 0.5 * lw_c) if c2_ok else 0.0
        w_a = (0.5 * w_a + 0.5 * lw_a) if ad_ok else 0.0
        lw_applied = True

    # Down-weight Kronos if its recent walk-forward error is high or direction hit-rate is poor
    cal = kronos.get("calibration") or {}
    if cal.get("applied"):
        k_mae = float(cal.get("maePct") or 0.0)
        k_hit = float(cal.get("directionHitPct") or 50.0)
        if k_mae > 8.0 or k_hit < 45.0:
            w_k = 0.12
            if ad_ok:
                w_a += 0.08
            if c2_ok:
                w_c += 0.05

    # Downtrend protection: if below MA50 & MA200 and Adaptive ML predicts negative, trust Adaptive more
    if ad_ok and df is not None and len(df) >= 60:
        closes = df["close"].astype(float)
        last_c = float(closes.iloc[-1])
        ma50 = float(closes.rolling(50, min_periods=20).mean().iloc[-1])
        ma200 = float(closes.rolling(200, min_periods=60).mean().iloc[-1])
        ad_exp = float(adaptive.get("expectedPctFinal") or 0.0)
        if np.isfinite(ma50) and np.isfinite(ma200) and last_c < ma50 and last_c < ma200 and ad_exp < -0.5:
            w_a = max(w_a, 0.55)
            w_k = min(w_k, 0.15)

    total_w = w_k + w_c + w_a
    if total_w <= 0:
        w_k, w_c, w_a = 1.0, 0.0, 0.0
    else:
        w_k, w_c, w_a = w_k / total_w, w_c / total_w, w_a / total_w

    k_exp = float(kronos.get("expectedPctFinal") or 0.0)
    k_prob = float(kronos.get("probUpPct") or 50.0)
    k_score = float(kronos.get("kronosScore") or 50.0)

    c_exp = float(chronos2.get("expectedPctFinal") or 0.0) if c2_ok else 0.0
    c_prob = float(chronos2.get("probUpPct") or 50.0) if c2_ok else 50.0
    c_score = float(chronos2.get("chronosScore") or 50.0) if c2_ok else 50.0

    a_exp = float(adaptive.get("expectedPctFinal") or 0.0) if ad_ok else 0.0
    a_prob = float(adaptive.get("probUpPct") or 50.0) if ad_ok else 50.0
    a_score = float(adaptive.get("adaptiveScore") or 50.0) if ad_ok else 50.0

    cons_exp = round(w_k * k_exp + w_c * c_exp + w_a * a_exp, 2)
    cons_prob = round(w_k * k_prob + w_c * c_prob + w_a * a_prob, 1)
    cons_score = round(w_k * k_score + w_c * c_score + w_a * a_score, 1)

    active_exps = [k_exp] + ([c_exp] if c2_ok else []) + ([a_exp] if ad_ok else [])
    bull_votes = sum(1 for x in active_exps if x >= 1.2)
    bear_votes = sum(1 for x in active_exps if x <= -1.2)
    active_cnt = len(active_exps)

    warning: Optional[str] = None
    if active_cnt >= 2 and bull_votes == active_cnt:
        code = "agree_bull"
        label = f"{active_cnt} AI Đồng thuận TĂNG"
    elif active_cnt >= 2 and bear_votes == active_cnt:
        code = "agree_bear"
        label = f"{active_cnt} AI Đồng thuận GIẢM"
    elif active_cnt >= 2 and ((bull_votes >= 1 and bear_votes >= 1) or (max(active_exps) - min(active_exps) >= 5.0)):
        code = "divergent"
        label = f"{active_cnt} AI Phân kỳ (Cảnh báo)"
        cons_score = round(min(cons_score, 56.0), 1)
        parts = [f"Kronos {k_exp:+.2f}%"]
        if c2_ok:
            parts.append(f"Chronos-2 {c_exp:+.2f}%")
        if ad_ok:
            parts.append(f"Adaptive ML {a_exp:+.2f}%")
        warning = f"Các mô hình AI đang phân kỳ ({' vs '.join(parts)}) — giảm trọng số tin cậy."
    else:
        code = "neutral"
        label = f"{active_cnt} AI Trung tính / Giằng co"

    # Build step-by-step ensemble P50 curve
    k_p50 = np.array((kronos.get("bands") or {}).get("p50") or [], dtype=float)
    n_steps = len(k_p50)
    ensemble_p50: list[float] = []
    if n_steps > 0:
        acc = w_k * k_p50
        if c2_ok and len((chronos2.get("bands") or {}).get("p50") or []) == n_steps:
            acc = acc + w_c * np.array(chronos2["bands"]["p50"], dtype=float)
        else:
            acc = acc + w_c * k_p50
        if ad_ok and len((adaptive.get("bands") or {}).get("p50") or []) == n_steps:
            acc = acc + w_a * np.array(adaptive["bands"]["p50"], dtype=float)
        else:
            acc = acc + w_a * k_p50
        ensemble_p50 = [_round_price(float(x), is_index) for x in acc]

    return {
        "twoAiActive": active_cnt >= 2,
        "activeModelCount": active_cnt,
        "learnedWeightsApplied": lw_applied,
        "consensusExpectedPct": cons_exp,
        "consensusProbUpPct": cons_prob,
        "consensusScore": cons_score,
        "agreementCode": code,
        "agreementLabel": label,
        "warning": warning,
        "weights": {
            "kronos": round(w_k, 2),
            "chronos2": round(w_c, 2),
            "adaptive": round(w_a, 2),
        },
        "ensembleP50": ensemble_p50,
    }
