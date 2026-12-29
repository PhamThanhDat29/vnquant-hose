from __future__ import annotations

import os
import threading
import time
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.kronos_engine import (
    DEFAULT_DAILY_LIMIT,
    DEFAULT_LOOKBACK,
    _round_price,
    future_hose_timestamps,
)

CHRONOS2_MODEL_ID = "amazon/chronos-2"

_CHRONOS_LOCK = threading.Lock()
_CHRONOS_CACHE: dict[str, Any] = {}


def get_chronos2_status() -> dict[str, Any]:
    """Return Chronos-2 availability and load status."""
    if os.getenv("VNQUANT_CLOUD_LITE") == "1":
        return {
            "available": False,
            "modelId": CHRONOS2_MODEL_ID,
            "device": "cloud-lite",
            "loaded": False,
        }
    try:
        import torch
        from chronos import Chronos2Pipeline  # noqa: F401

        cuda_ok = bool(torch.cuda.is_available())
        return {
            "available": True,
            "modelId": CHRONOS2_MODEL_ID,
            "device": "cuda" if cuda_ok else "cpu",
            "loaded": "pipeline" in _CHRONOS_CACHE,
        }
    except Exception as exc:
        return {
            "available": False,
            "modelId": CHRONOS2_MODEL_ID,
            "device": "unavailable",
            "loaded": False,
            "error": str(exc),
        }


def get_chronos2_pipeline():
    """Thread-safe lazy loader for amazon/chronos-2."""
    with _CHRONOS_LOCK:
        if "pipeline" in _CHRONOS_CACHE:
            return _CHRONOS_CACHE["pipeline"]

        import torch
        from chronos import Chronos2Pipeline

        device_map = "cuda" if torch.cuda.is_available() else "cpu"
        pipe = Chronos2Pipeline.from_pretrained(CHRONOS2_MODEL_ID, device_map=device_map)
        _CHRONOS_CACHE["pipeline"] = pipe
        _CHRONOS_CACHE["device"] = device_map
        return pipe


def _estimate_prob_up_from_quantiles(
    last_close: float,
    q10: float,
    q25: float,
    q50: float,
    q75: float,
    q90: float,
) -> float:
    """Estimate P(Close > last_close) in % via piecewise linear interpolation of quantiles."""
    qs = np.array([q10, q25, q50, q75, q90], dtype=float)
    ps = np.array([0.10, 0.25, 0.50, 0.75, 0.90], dtype=float)
    # Ensure non-decreasing quantiles
    qs = np.maximum.accumulate(qs)
    if last_close <= qs[0]:
        # Extrapolate tail below P10
        span = max(1e-6, qs[1] - qs[0])
        cdf = max(0.02, 0.10 - 0.15 * ((qs[0] - last_close) / span))
    elif last_close >= qs[-1]:
        span = max(1e-6, qs[-1] - qs[-2])
        cdf = min(0.98, 0.90 + 0.15 * ((last_close - qs[-1]) / span))
    else:
        cdf = float(np.interp(last_close, qs, ps))
    return round(max(1.0, min(99.0, (1.0 - cdf) * 100.0)), 1)


def _clamp_quantile_paths(
    q_mat: np.ndarray,
    last_close: float,
    daily_limit: float = DEFAULT_DAILY_LIMIT,
) -> np.ndarray:
    """Clamp quantile matrix shape (pred_len, 5) to HOSE daily limits and monotonicity."""
    out = np.array(q_mat, dtype=float, copy=True)
    min_px = max(10.0, float(last_close) * 0.1)
    lim = max(0.01, float(daily_limit))

    for t in range(out.shape[0]):
        ref = float(last_close) if t == 0 else float(out[t - 1, 2])  # previous P50
        lo = max(min_px, ref * (1.0 - lim))
        hi = ref * (1.0 + lim)
        out[t] = np.clip(out[t], lo, hi)
        out[t] = np.maximum.accumulate(out[t])
    return out


def forecast_chronos2_stock(
    df: pd.DataFrame,
    *,
    vnindex_df: Optional[pd.DataFrame] = None,
    foreign_rows: Optional[list[dict[str, Any]]] = None,
    pred_len: int = 20,
    lookback: int = DEFAULT_LOOKBACK,
    daily_limit: float = DEFAULT_DAILY_LIMIT,
    is_index: bool = False,
) -> dict[str, Any]:
    """Run Amazon Chronos-2 probabilistic forecast with VN-Index & Foreign Flow covariates."""
    if os.getenv("VNQUANT_CLOUD_LITE") == "1":
        return {"available": False, "reason": "cloud-lite"}
    t0 = time.perf_counter()
    p_len = max(5, min(30, int(pred_len)))
    ordered = (
        df.sort_values("date")
        .dropna(subset=["date", "open", "high", "low", "close", "volume"])
        .reset_index(drop=True)
    )
    ctx_len = max(30, min(len(ordered), int(lookback), 256))
    sub = ordered.tail(ctx_len).reset_index(drop=True)

    actual_dates = pd.to_datetime(sub["date"]).dt.tz_localize(None).dt.normalize()
    last_dt = pd.Timestamp(actual_dates.iloc[-1])
    last_close = float(sub["close"].iloc[-1])

    # Regular business-day timestamp sequence required by Chronos2Pipeline.predict_df
    reg_ts = pd.bdate_range(end=last_dt, periods=len(sub))
    context_data: dict[str, Any] = {
        "item_id": ["STOCK"] * len(sub),
        "timestamp": reg_ts,
        "target": sub["close"].astype(float).to_numpy(),
        "volume_log": np.log1p(np.maximum(0.0, sub["volume"].astype(float).to_numpy())),
        "hl_range_pct": (
            (sub["high"].astype(float) - sub["low"].astype(float))
            / np.maximum(1.0, sub["close"].astype(float))
        ).to_numpy(),
    }
    covariates_used = ["Khối lượng (log)", "Biên độ ngày"]

    if vnindex_df is not None and not is_index and not vnindex_df.empty:
        v = vnindex_df.copy()
        v["d_norm"] = pd.to_datetime(v["date"]).dt.tz_localize(None).dt.normalize()
        v = v.drop_duplicates(subset=["d_norm"], keep="last").sort_values("d_norm").set_index("d_norm")
        v["vni_ret5"] = v["close"].astype(float).pct_change(5).fillna(0.0)
        v_re = v.reindex(actual_dates).ffill().bfill()
        if v_re["close"].notna().all():
            context_data["vnindex_close"] = v_re["close"].astype(float).to_numpy()
            context_data["vnindex_ret5d"] = v_re["vni_ret5"].astype(float).to_numpy()
            covariates_used.append("VN-Index")

    if foreign_rows and not is_index:
        f_map = {str(r.get("date") or "")[:10]: float(r.get("netValBn") or 0.0) for r in foreign_rows if r.get("date")}
        if f_map:
            f_series = [f_map.get(d.strftime("%Y-%m-%d"), 0.0) for d in actual_dates]
            if any(abs(x) > 0 for x in f_series):
                context_data["foreign_net_bn"] = np.array(f_series, dtype=float)
                covariates_used.append("Khối ngoại (tỷ)")

    context_df = pd.DataFrame(context_data)
    pipe = get_chronos2_pipeline()
    q_levels = [0.1, 0.25, 0.5, 0.75, 0.9]
    pred_df = pipe.predict_df(
        df=context_df,
        prediction_length=p_len,
        quantile_levels=q_levels,
        id_column="item_id",
        timestamp_column="timestamp",
        target="target",
    )

    def _get_col(q: float) -> np.ndarray:
        for cand in (str(q), q, f"{q:.1f}", f"{q:.2f}"):
            if cand in pred_df.columns:
                return pred_df[cand].to_numpy(dtype=float)[:p_len]
        raise KeyError(f"Missing quantile column {q} in Chronos-2 output: {list(pred_df.columns)}")

    q_raw = np.stack([_get_col(q) for q in q_levels], axis=1)  # (p_len, 5)
    q_clamped = _clamp_quantile_paths(q_raw, last_close=last_close, daily_limit=daily_limit)

    y_ts = future_hose_timestamps(last_dt, p_len)
    dates_str = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in y_ts]

    bands = {
        "dates": dates_str,
        "p10": [_round_price(x, is_index) for x in q_clamped[:, 0]],
        "p25": [_round_price(x, is_index) for x in q_clamped[:, 1]],
        "p50": [_round_price(x, is_index) for x in q_clamped[:, 2]],
        "p75": [_round_price(x, is_index) for x in q_clamped[:, 3]],
        "p90": [_round_price(x, is_index) for x in q_clamped[:, 4]],
    }

    horizons: list[dict[str, Any]] = []
    for h in sorted({5, 10, p_len}):
        if h > p_len:
            continue
        idx = h - 1
        q10, q25, q50, q75, q90 = q_clamped[idx]
        med_px = _round_price(float(q50), is_index)
        exp_pct = round(((float(q50) / last_close) - 1.0) * 100.0, 2)
        p10_pct = round(((float(q10) / last_close) - 1.0) * 100.0, 2)
        p90_pct = round(((float(q90) / last_close) - 1.0) * 100.0, 2)
        prob_up = _estimate_prob_up_from_quantiles(last_close, q10, q25, q50, q75, q90)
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
    end_p25_pct = ((float(q_clamped[-1, 1]) / last_close) - 1.0) * 100.0
    end_p75_pct = ((float(q_clamped[-1, 3]) / last_close) - 1.0) * 100.0
    asym = max(-10.0, min(10.0, end_p75_pct - abs(min(0.0, end_p25_pct))))
    raw_score = (
        45.0
        + float(final_h["expectedPct"]) * 2.2
        + (float(final_h["probUpPct"]) - 50.0) * 0.55
        + asym * 0.9
    )
    chronos_score = round(max(0.0, min(100.0, raw_score)), 1)

    exp_end = float(final_h["expectedPct"])
    p_up = float(final_h["probUpPct"])
    if exp_end >= 5.0 and p_up >= 60.0:
        verdict = "TĂNG MẠNH"
    elif exp_end >= 1.5 and p_up >= 52.0:
        verdict = "TĂNG"
    elif exp_end <= -2.0 and p_up <= 45.0:
        verdict = "GIẢM"
    else:
        verdict = "ĐI NGANG"

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    return {
        "available": True,
        "modelId": CHRONOS2_MODEL_ID,
        "modelLabel": "Amazon Chronos-2",
        "device": str(_CHRONOS_CACHE.get("device", "cuda")),
        "predLen": p_len,
        "lookbackUsed": len(sub),
        "covariatesUsed": covariates_used,
        "bands": bands,
        "horizons": horizons,
        "expectedPctFinal": float(final_h["expectedPct"]),
        "probUpPct": float(final_h["probUpPct"]),
        "medianPriceFinal": float(final_h["medianPrice"]),
        "p10PctFinal": float(final_h["p10Pct"]),
        "p90PctFinal": float(final_h["p90Pct"]),
        "chronosScore": chronos_score,
        "verdict": verdict,
        "elapsedMs": elapsed_ms,
    }


def combine_ai_consensus(
    kronos: dict[str, Any],
    chronos2: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Synthesize 2-AI consensus between calibrated Kronos-small and covariate-aware Chronos-2."""
    k_exp = float(kronos.get("expectedPctFinal") or 0.0)
    k_prob = float(kronos.get("probUpPct") or 50.0)
    k_score = float(kronos.get("kronosScore") or 50.0)

    if not chronos2 or not chronos2.get("available"):
        return {
            "twoAiActive": False,
            "consensusExpectedPct": round(k_exp, 2),
            "consensusProbUpPct": round(k_prob, 1),
            "consensusScore": round(k_score, 1),
            "agreementCode": "single_ai",
            "agreementLabel": "Chỉ dùng Kronos AI",
            "warning": None,
        }

    c_exp = float(chronos2.get("expectedPctFinal") or 0.0)
    c_prob = float(chronos2.get("probUpPct") or 50.0)
    c_score = float(chronos2.get("chronosScore") or 50.0)

    cons_exp = round(0.45 * k_exp + 0.55 * c_exp, 2)
    cons_prob = round(0.45 * k_prob + 0.55 * c_prob, 1)
    cons_score = round(0.45 * k_score + 0.55 * c_score, 1)

    warning: Optional[str] = None
    if k_exp >= 1.5 and c_exp >= 1.5 and k_prob >= 52.0 and c_prob >= 52.0:
        code = "agree_bull"
        label = "2 AI Đồng thuận TĂNG"
    elif k_exp <= -1.5 and c_exp <= -1.5:
        code = "agree_bear"
        label = "2 AI Đồng thuận GIẢM"
    elif (k_exp >= 2.0 and c_exp <= -0.5) or (c_exp >= 2.0 and k_exp <= -0.5) or abs(k_exp - c_exp) >= 5.0:
        code = "divergent"
        label = "2 AI Phân kỳ"
        cons_score = round(min(cons_score, 58.0), 1)
        warning = (
            f"2 AI phân kỳ: Kronos dự báo {k_exp:+.2f}% trong khi Chronos-2 (có VN-Index & Khối ngoại) "
            f"dự báo {c_exp:+.2f}% — độ tin cậy thấp."
        )
    else:
        code = "neutral"
        label = "2 AI Trung tính / Giằng co"

    return {
        "twoAiActive": True,
        "consensusExpectedPct": cons_exp,
        "consensusProbUpPct": cons_prob,
        "consensusScore": cons_score,
        "agreementCode": code,
        "agreementLabel": label,
        "warning": warning,
    }
