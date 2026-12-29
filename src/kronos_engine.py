from __future__ import annotations

import os
import threading
import time
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.growth_screener import round_hose_tick

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "small": {
        "modelId": "NeoQuasar/Kronos-small",
        "tokenizerId": "NeoQuasar/Kronos-Tokenizer-base",
        "maxContext": 512,
        "label": "Kronos-small (24.7M)",
    },
    "mini": {
        "modelId": "NeoQuasar/Kronos-mini",
        "tokenizerId": "NeoQuasar/Kronos-Tokenizer-2k",
        "maxContext": 2048,
        "label": "Kronos-mini (4.1M)",
    },
}

DEFAULT_LOOKBACK = 90
DEFAULT_TEMPERATURE = 0.65
DEFAULT_TOP_P = 0.85
DEFAULT_DAILY_LIMIT = 0.07

_PREDICTOR_LOCK = threading.Lock()
_PREDICTORS: dict[str, Any] = {}


def get_kronos_status() -> dict[str, Any]:
    """Return PyTorch/CUDA hardware status and loaded Kronos models."""
    if os.getenv("VNQUANT_CLOUD_LITE") == "1":
        return {
            "available": False,
            "device": "cloud-lite",
            "gpuName": None,
            "torchVersion": None,
            "loadedModels": [],
        }
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        device = "cuda:0" if cuda_ok else "cpu"
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        return {
            "available": True,
            "device": device,
            "gpuName": gpu_name,
            "torchVersion": str(torch.__version__),
            "loadedModels": sorted(_PREDICTORS.keys()),
        }
    except Exception as exc:
        return {
            "available": False,
            "device": "unavailable",
            "gpuName": None,
            "torchVersion": None,
            "loadedModels": [],
            "error": str(exc),
        }


def get_predictor(model_key: str = "small"):
    """Thread-safe lazy loader for official shiyu-coder/Kronos model & tokenizer."""
    key = (model_key or "small").strip().lower()
    if key not in MODEL_REGISTRY:
        key = "small"

    with _PREDICTOR_LOCK:
        if key in _PREDICTORS:
            return _PREDICTORS[key]

        import torch
        from src.kronos_vendor import Kronos, KronosPredictor, KronosTokenizer

        spec = MODEL_REGISTRY[key]
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tokenizer = KronosTokenizer.from_pretrained(spec["tokenizerId"])
        model = Kronos.from_pretrained(spec["modelId"])
        model.eval()
        predictor = KronosPredictor(
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_context=int(spec["maxContext"]),
        )
        _PREDICTORS[key] = predictor
        return predictor


def future_hose_timestamps(last_date: pd.Timestamp, pred_len: int) -> pd.Series:
    """Generate `pred_len` future Mon-Fri business timestamps as a naive datetime Series."""
    start = pd.Timestamp(last_date).tz_localize(None).normalize() + pd.Timedelta(days=1)
    bdays = pd.bdate_range(start=start, periods=max(1, int(pred_len)))
    return pd.Series(bdays)


def _round_price(val: float, is_index: bool = False) -> float:
    return round(float(val), 2) if is_index else round_hose_tick(float(val))


def _prepare_ordered_df(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.sort_values("date")
        .dropna(subset=["date", "open", "high", "low", "close", "volume"])
        .reset_index(drop=True)
    )


def _prepare_kronos_input(
    df: pd.DataFrame, lookback: int, max_context: int
) -> tuple[pd.DataFrame, pd.Series, float, pd.Timestamp, pd.DataFrame]:
    ordered = _prepare_ordered_df(df)
    ctx_len = max(30, min(len(ordered), int(lookback), int(max_context)))
    sub = ordered.tail(ctx_len).reset_index(drop=True)
    x_df = sub[["open", "high", "low", "close", "volume"]].astype(float).copy()
    x_df["volume"] = x_df["volume"].clip(lower=0.0)
    x_ts = pd.Series(pd.to_datetime(sub["date"]).dt.tz_localize(None))
    last_close = float(x_df["close"].iloc[-1])
    last_dt = pd.Timestamp(x_ts.iloc[-1])
    return x_df, x_ts, last_close, last_dt, ordered


def _clamp_hose_daily_limits(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    last_close: float,
    daily_limit: float = DEFAULT_DAILY_LIMIT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Clamp every simulated bar to +/- daily_limit relative to previous close and enforce valid OHLC."""
    n_samples, pred_len = closes.shape
    min_px = max(10.0, float(last_close) * 0.1)
    lim = max(0.01, float(daily_limit))

    o = np.where(np.isfinite(opens), opens, float(last_close)).astype(float)
    h = np.where(np.isfinite(highs), highs, float(last_close)).astype(float)
    l = np.where(np.isfinite(lows), lows, float(last_close)).astype(float)
    c = np.where(np.isfinite(closes), closes, float(last_close)).astype(float)

    for t in range(pred_len):
        prev = np.full(n_samples, float(last_close), dtype=float) if t == 0 else c[:, t - 1]
        lower = np.maximum(min_px, prev * (1.0 - lim))
        upper = prev * (1.0 + lim)

        o[:, t] = np.clip(o[:, t], lower, upper)
        c[:, t] = np.clip(c[:, t], lower, upper)
        bar_top = np.maximum(o[:, t], c[:, t])
        bar_bot = np.minimum(o[:, t], c[:, t])
        h[:, t] = np.clip(np.maximum(h[:, t], bar_top), bar_top, upper)
        l[:, t] = np.clip(np.minimum(l[:, t], bar_bot), lower, bar_bot)

    return o, h, l, c


def _apply_drift_adjustment(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    last_close: float,
    end_delta_pct: float,
    daily_limit: float = DEFAULT_DAILY_LIMIT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Smoothly shift trajectory drift over the horizon and re-clamp to daily limits."""
    if abs(float(end_delta_pct)) < 1e-6:
        return _clamp_hose_daily_limits(
            opens.copy(), highs.copy(), lows.copy(), closes.copy(), last_close, daily_limit
        )
    pred_len = closes.shape[1]
    steps = np.arange(1, pred_len + 1, dtype=float) / float(pred_len)
    factors = np.maximum(0.5, 1.0 + (float(end_delta_pct) / 100.0) * steps)[np.newaxis, :]
    return _clamp_hose_daily_limits(
        opens * factors,
        highs * factors,
        lows * factors,
        closes * factors,
        last_close,
        daily_limit=daily_limit,
    )


def _extract_ohlcv_arrays(
    pred_dfs: list[pd.DataFrame],
    last_close: float,
    daily_limit: float = DEFAULT_DAILY_LIMIT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    opens = np.stack([p["open"].to_numpy(dtype=float) for p in pred_dfs], axis=0)
    highs = np.stack([p["high"].to_numpy(dtype=float) for p in pred_dfs], axis=0)
    lows = np.stack([p["low"].to_numpy(dtype=float) for p in pred_dfs], axis=0)
    closes = np.stack([p["close"].to_numpy(dtype=float) for p in pred_dfs], axis=0)
    vols = np.stack([np.maximum(0.0, p["volume"].to_numpy(dtype=float)) for p in pred_dfs], axis=0)
    opens, highs, lows, closes = _clamp_hose_daily_limits(
        opens, highs, lows, closes, last_close, daily_limit=daily_limit
    )
    return opens, highs, lows, closes, vols


def _summarize_trajectories(
    pred_dfs: list[pd.DataFrame],
    last_close: float,
    y_ts: pd.Series,
    stop_loss: Optional[float] = None,
    target_price: Optional[float] = None,
    *,
    is_index: bool = False,
    daily_limit: float = DEFAULT_DAILY_LIMIT,
    precomputed_arrays: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> dict[str, Any]:
    """Aggregate Monte Carlo K-line trajectories into percentile bands, median candles, and win probabilities."""
    n_samples = len(pred_dfs) if precomputed_arrays is None else int(precomputed_arrays[3].shape[0])
    pred_len = len(y_ts)
    if n_samples == 0 or pred_len == 0 or last_close <= 0:
        raise ValueError("Không có kịch bản dự báo hợp lệ từ Kronos.")

    if precomputed_arrays is not None:
        opens, highs, lows, closes, vols = precomputed_arrays
    else:
        opens, highs, lows, closes, vols = _extract_ohlcv_arrays(
            pred_dfs, last_close=last_close, daily_limit=daily_limit
        )

    p10 = np.percentile(closes, 10, axis=0)
    p25 = np.percentile(closes, 25, axis=0)
    p50 = np.percentile(closes, 50, axis=0)
    p75 = np.percentile(closes, 75, axis=0)
    p90 = np.percentile(closes, 90, axis=0)

    med_open = np.percentile(opens, 50, axis=0)
    med_high = np.maximum(np.percentile(highs, 50, axis=0), np.maximum(med_open, p50))
    med_low = np.minimum(np.percentile(lows, 50, axis=0), np.minimum(med_open, p50))
    med_vol = np.percentile(vols, 50, axis=0)

    dates_str = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in y_ts]
    predicted_bars: list[dict[str, Any]] = []
    for i, d_str in enumerate(dates_str):
        predicted_bars.append(
            {
                "date": d_str,
                "open": _round_price(float(med_open[i]), is_index),
                "high": _round_price(float(med_high[i]), is_index),
                "low": _round_price(float(med_low[i]), is_index),
                "close": _round_price(float(p50[i]), is_index),
                "volume": round(float(med_vol[i]), 0),
            }
        )

    bands = {
        "dates": dates_str,
        "p10": [_round_price(float(x), is_index) for x in p10],
        "p25": [_round_price(float(x), is_index) for x in p25],
        "p50": [_round_price(float(x), is_index) for x in p50],
        "p75": [_round_price(float(x), is_index) for x in p75],
        "p90": [_round_price(float(x), is_index) for x in p90],
    }

    horizons: list[dict[str, Any]] = []
    for h in sorted({5, 10, pred_len}):
        if h > pred_len:
            continue
        idx = h - 1
        step_closes = closes[:, idx]
        med_px = _round_price(float(p50[idx]), is_index)
        exp_pct = round(((float(p50[idx]) / last_close) - 1.0) * 100.0, 2)
        p10_pct = round(((float(p10[idx]) / last_close) - 1.0) * 100.0, 2)
        p90_pct = round(((float(p90[idx]) / last_close) - 1.0) * 100.0, 2)
        prob_up = round(float(np.mean(step_closes > last_close)) * 100.0, 1)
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
    end_p25_pct = ((float(p25[-1]) / last_close) - 1.0) * 100.0
    end_p75_pct = ((float(p75[-1]) / last_close) - 1.0) * 100.0

    # Win probability before Stop-Loss across simulated paths
    if stop_loss and target_price and stop_loss > 0 and target_price > last_close:
        wins = 0
        for s_idx in range(n_samples):
            outcome = None
            for t_idx in range(pred_len):
                if lows[s_idx, t_idx] <= stop_loss:
                    outcome = False
                    break
                if highs[s_idx, t_idx] >= target_price:
                    outcome = True
                    break
            if outcome is None:
                outcome = bool(closes[s_idx, -1] > last_close)
            if outcome:
                wins += 1
        win_prob_before_sl = round((wins / n_samples) * 100.0, 1)
    else:
        win_prob_before_sl = float(final_h["probUpPct"])

    # Kronos Composite Score (0 - 100)
    asym = max(-10.0, min(10.0, end_p75_pct - abs(min(0.0, end_p25_pct))))
    raw_score = (
        45.0
        + float(final_h["expectedPct"]) * 2.2
        + (float(final_h["probUpPct"]) - 50.0) * 0.55
        + asym * 0.9
    )
    kronos_score = round(max(0.0, min(100.0, raw_score)), 1)

    exp_end = float(final_h["expectedPct"])
    p_up = float(final_h["probUpPct"])
    if exp_end >= 5.0 and p_up >= 60.0:
        verdict = "TĂNG MẠNH"
    elif exp_end >= 1.5 and p_up >= 52.0:
        verdict = "TĂNG"
    elif exp_end <= -2.5 and p_up <= 45.0:
        verdict = "GIẢM"
    else:
        verdict = "ĐI NGANG"

    return {
        "predictedBars": predicted_bars,
        "bands": bands,
        "horizons": horizons,
        "expectedPctFinal": float(final_h["expectedPct"]),
        "probUpPct": float(final_h["probUpPct"]),
        "medianPriceFinal": float(final_h["medianPrice"]),
        "p10PctFinal": float(final_h["p10Pct"]),
        "p90PctFinal": float(final_h["p90Pct"]),
        "winProbBeforeSl": win_prob_before_sl,
        "kronosScore": kronos_score,
        "verdict": verdict,
    }


def _default_calibration_dict(eval_h: int) -> dict[str, Any]:
    return {
        "applied": False,
        "folds": 0,
        "evalHorizon": int(eval_h),
        "measuredBiasPct": 0.0,
        "appliedCorrectionPct": 0.0,
        "maePct": 0.0,
        "directionHitPct": 0.0,
        "windowSessions": 0,
    }


def _compute_walk_forward_calibration(
    predictor: Any,
    ordered_df: pd.DataFrame,
    *,
    lookback: int,
    pred_len: int,
    temperature: float,
    top_p: float,
    daily_limit: float = DEFAULT_DAILY_LIMIT,
    n_folds: int = 3,
    samples_per_fold: int = 3,
) -> dict[str, Any]:
    """Measure recent walk-forward forecast bias (last ~30-60 sessions) to debias optimistic drift."""
    eval_h = max(3, min(10, int(pred_len)))
    n_rows = len(ordered_df)
    cutoffs = [n_rows - eval_h * k for k in range(1, n_folds + 1) if (n_rows - eval_h * k) >= 45]
    if len(cutoffs) < 2:
        return _default_calibration_dict(eval_h)

    ctx_len = max(30, min(int(lookback), int(predictor.max_context), min(cutoffs)))
    df_list: list[pd.DataFrame] = []
    x_ts_list: list[pd.Series] = []
    y_ts_list: list[pd.Series] = []
    fold_meta: list[tuple[float, float]] = []

    for cutoff in cutoffs:
        hist_sub = ordered_df.iloc[cutoff - ctx_len : cutoff].reset_index(drop=True)
        fut_sub = ordered_df.iloc[cutoff : cutoff + eval_h].reset_index(drop=True)
        if len(fut_sub) < eval_h:
            continue

        x_df = hist_sub[["open", "high", "low", "close", "volume"]].astype(float).copy()
        x_df["volume"] = x_df["volume"].clip(lower=0.0)
        x_ts = pd.Series(pd.to_datetime(hist_sub["date"]).dt.tz_localize(None))
        y_ts = pd.Series(pd.to_datetime(fut_sub["date"]).dt.tz_localize(None))
        base_close = float(x_df["close"].iloc[-1])
        actual_close = float(fut_sub["close"].iloc[-1])
        if base_close <= 0 or actual_close <= 0:
            continue

        actual_ret_pct = ((actual_close / base_close) - 1.0) * 100.0
        fold_meta.append((base_close, actual_ret_pct))
        for _ in range(samples_per_fold):
            df_list.append(x_df)
            x_ts_list.append(x_ts)
            y_ts_list.append(y_ts)

    if len(fold_meta) < 2:
        return _default_calibration_dict(eval_h)

    try:
        batch_preds = predictor.predict_batch(
            df_list=df_list,
            x_timestamp_list=x_ts_list,
            y_timestamp_list=y_ts_list,
            pred_len=eval_h,
            T=temperature,
            top_p=top_p,
            sample_count=1,
            verbose=False,
        )
    except Exception:
        return _default_calibration_dict(eval_h)

    if not isinstance(batch_preds, list) or len(batch_preds) != len(df_list):
        return _default_calibration_dict(eval_h)

    errors: list[float] = []
    pred_rets: list[float] = []
    actual_rets: list[float] = []
    for idx, (base_close, actual_ret_pct) in enumerate(fold_meta):
        fold_preds = batch_preds[idx * samples_per_fold : (idx + 1) * samples_per_fold]
        _, _, _, c_arr, _ = _extract_ohlcv_arrays(fold_preds, last_close=base_close, daily_limit=daily_limit)
        med_end = float(np.median(c_arr[:, -1]))
        pred_ret_pct = ((med_end / base_close) - 1.0) * 100.0
        pred_rets.append(pred_ret_pct)
        actual_rets.append(actual_ret_pct)
        errors.append(pred_ret_pct - actual_ret_pct)

    measured_bias = float(np.median(errors))
    mae = float(np.mean(np.abs(errors)))
    hit_rate = float(np.mean([(p > 0.0) == (a > 0.0) for p, a in zip(pred_rets, actual_rets)])) * 100.0
    scale = min(1.5, float(np.sqrt(float(pred_len) / float(max(1, eval_h)))))
    applied_correction = float(np.clip(measured_bias * scale * 0.70, -3.0, 15.0))

    return {
        "applied": True,
        "folds": len(fold_meta),
        "evalHorizon": eval_h,
        "measuredBiasPct": round(measured_bias, 2),
        "appliedCorrectionPct": round(applied_correction, 2),
        "maePct": round(mae, 2),
        "directionHitPct": round(hit_rate, 1),
        "windowSessions": eval_h * len(fold_meta),
    }


def _compute_walk_forward_calibration_batch(
    predictor: Any,
    ordered_map: dict[str, pd.DataFrame],
    *,
    lookback: int,
    pred_len: int,
    temperature: float,
    top_p: float,
    daily_limit: float = DEFAULT_DAILY_LIMIT,
    chunk_size: int = 48,
    n_folds: int = 2,
    samples_per_fold: int = 2,
) -> dict[str, dict[str, Any]]:
    """Batched walk-forward bias calibration across multiple shortlisted symbols."""
    eval_h = max(3, min(10, int(pred_len)))
    out: dict[str, dict[str, Any]] = {sym: _default_calibration_dict(eval_h) for sym in ordered_map}

    fold_specs: list[tuple[str, pd.DataFrame, pd.Series, pd.Series, float, float]] = []
    min_ctx = int(min(lookback, predictor.max_context))

    for sym, ordered_df in ordered_map.items():
        n_rows = len(ordered_df)
        cutoffs = [n_rows - eval_h * k for k in range(1, n_folds + 1) if (n_rows - eval_h * k) >= 45]
        if len(cutoffs) < 2:
            continue
        min_ctx = min(min_ctx, min(cutoffs))

    if min_ctx < 30:
        return out

    for sym, ordered_df in ordered_map.items():
        n_rows = len(ordered_df)
        cutoffs = [n_rows - eval_h * k for k in range(1, n_folds + 1) if (n_rows - eval_h * k) >= 45]
        if len(cutoffs) < 2:
            continue
        for cutoff in cutoffs:
            hist_sub = ordered_df.iloc[cutoff - min_ctx : cutoff].reset_index(drop=True)
            fut_sub = ordered_df.iloc[cutoff : cutoff + eval_h].reset_index(drop=True)
            if len(fut_sub) < eval_h:
                continue
            x_df = hist_sub[["open", "high", "low", "close", "volume"]].astype(float).copy()
            x_df["volume"] = x_df["volume"].clip(lower=0.0)
            x_ts = pd.Series(pd.to_datetime(hist_sub["date"]).dt.tz_localize(None))
            y_ts = pd.Series(pd.to_datetime(fut_sub["date"]).dt.tz_localize(None))
            base_close = float(x_df["close"].iloc[-1])
            actual_close = float(fut_sub["close"].iloc[-1])
            if base_close <= 0 or actual_close <= 0:
                continue
            actual_ret_pct = ((actual_close / base_close) - 1.0) * 100.0
            fold_specs.append((sym, x_df, x_ts, y_ts, base_close, actual_ret_pct))

    if not fold_specs:
        return out

    df_list: list[pd.DataFrame] = []
    x_ts_list: list[pd.Series] = []
    y_ts_list: list[pd.Series] = []
    for _, x_df, x_ts, y_ts, _, _ in fold_specs:
        for _ in range(samples_per_fold):
            df_list.append(x_df)
            x_ts_list.append(x_ts)
            y_ts_list.append(y_ts)

    all_preds: list[pd.DataFrame] = []
    try:
        for start in range(0, len(df_list), max(1, int(chunk_size))):
            end = start + int(chunk_size)
            batch_out = predictor.predict_batch(
                df_list=df_list[start:end],
                x_timestamp_list=x_ts_list[start:end],
                y_timestamp_list=y_ts_list[start:end],
                pred_len=eval_h,
                T=temperature,
                top_p=top_p,
                sample_count=1,
                verbose=False,
            )
            all_preds.extend(batch_out)
    except Exception:
        return out

    if len(all_preds) != len(df_list):
        return out

    per_sym_folds: dict[str, list[tuple[float, float, float]]] = {}
    for f_idx, (sym, _, _, _, base_close, actual_ret_pct) in enumerate(fold_specs):
        fold_preds = all_preds[f_idx * samples_per_fold : (f_idx + 1) * samples_per_fold]
        _, _, _, c_arr, _ = _extract_ohlcv_arrays(fold_preds, last_close=base_close, daily_limit=daily_limit)
        med_end = float(np.median(c_arr[:, -1]))
        pred_ret_pct = ((med_end / base_close) - 1.0) * 100.0
        per_sym_folds.setdefault(sym, []).append((pred_ret_pct, actual_ret_pct, pred_ret_pct - actual_ret_pct))

    scale = min(1.5, float(np.sqrt(float(pred_len) / float(max(1, eval_h)))))
    for sym, items in per_sym_folds.items():
        if len(items) < 2:
            continue
        pred_rets = [x[0] for x in items]
        actual_rets = [x[1] for x in items]
        errors = [x[2] for x in items]
        measured_bias = float(np.median(errors))
        mae = float(np.mean(np.abs(errors)))
        hit_rate = float(np.mean([(p > 0.0) == (a > 0.0) for p, a in zip(pred_rets, actual_rets)])) * 100.0
        applied_correction = float(np.clip(measured_bias * scale * 0.70, -3.0, 15.0))
        out[sym] = {
            "applied": True,
            "folds": len(items),
            "evalHorizon": eval_h,
            "measuredBiasPct": round(measured_bias, 2),
            "appliedCorrectionPct": round(applied_correction, 2),
            "maePct": round(mae, 2),
            "directionHitPct": round(hit_rate, 1),
            "windowSessions": eval_h * len(items),
        }
    return out


def evaluate_regime_guard(
    ordered_df: pd.DataFrame,
    vnindex_df: Optional[pd.DataFrame] = None,
    *,
    is_index: bool = False,
) -> dict[str, Any]:
    """Evaluate MA50/MA200 trend regime for stock and VN-Index to cap counter-trend bounce optimism."""
    closes = ordered_df["close"].astype(float)
    last_close = float(closes.iloc[-1])
    ma50_val = closes.rolling(50, min_periods=20).mean().iloc[-1]
    ma200_val = closes.rolling(200, min_periods=60).mean().iloc[-1]

    below_ma50 = bool(pd.notna(ma50_val) and last_close < float(ma50_val))
    below_ma200 = bool(pd.notna(ma200_val) and last_close < float(ma200_val))

    market_below_ma50 = False
    market_below_ma200 = False
    if vnindex_df is not None and not is_index and not vnindex_df.empty:
        v_ord = vnindex_df.sort_values("date").dropna(subset=["close"]).reset_index(drop=True)
        if len(v_ord) >= 20:
            v_closes = v_ord["close"].astype(float)
            v_last = float(v_closes.iloc[-1])
            v_ma50 = v_closes.rolling(50, min_periods=20).mean().iloc[-1]
            v_ma200 = v_closes.rolling(200, min_periods=60).mean().iloc[-1]
            market_below_ma50 = bool(pd.notna(v_ma50) and v_last < float(v_ma50))
            market_below_ma200 = bool(pd.notna(v_ma200) and v_last < float(v_ma200))

    if below_ma50 and below_ma200:
        code = "counter_trend_strong"
        upside_mult = 0.45
        max_upside_pct: Optional[float] = 5.0
        max_score = 52.0
    elif below_ma50 or below_ma200 or (market_below_ma50 and market_below_ma200):
        code = "counter_trend_mild"
        upside_mult = 0.65
        max_upside_pct = 8.0
        max_score = 68.0
    else:
        code = "aligned"
        upside_mult = 1.0
        max_upside_pct = None
        max_score = 100.0

    return {
        "code": code,
        "belowMa50": below_ma50,
        "belowMa200": below_ma200,
        "marketBelowMa50": market_below_ma50,
        "marketBelowMa200": market_below_ma200,
        "upsideMultiplier": upside_mult,
        "maxUpsidePct": max_upside_pct,
        "maxScore": max_score,
        "isCounterTrendBounce": False,
        "discountPct": 0.0,
        "warning": None,
    }


def _apply_calibration_and_regime_cap(
    pred_dfs: list[pd.DataFrame],
    *,
    last_close: float,
    y_ts: pd.Series,
    stop_loss: Optional[float],
    target_price: Optional[float],
    is_index: bool,
    daily_limit: float,
    calibration: dict[str, Any],
    regime_guard: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], float, float]:
    """Apply walk-forward bias correction and MA50/MA200 regime cap cleanly to simulated trajectories."""
    raw_opens, raw_highs, raw_lows, raw_closes, vols = _extract_ohlcv_arrays(
        pred_dfs, last_close=last_close, daily_limit=daily_limit
    )
    raw_summary = _summarize_trajectories(
        pred_dfs,
        last_close=last_close,
        y_ts=y_ts,
        stop_loss=stop_loss,
        target_price=target_price,
        is_index=is_index,
        daily_limit=daily_limit,
        precomputed_arrays=(raw_opens, raw_highs, raw_lows, raw_closes, vols),
    )
    raw_exp_pct = float(raw_summary["expectedPctFinal"])
    raw_prob_up = float(raw_summary["probUpPct"])

    # Step 1: Walk-forward debiasing
    corr_pct = float(calibration.get("appliedCorrectionPct") or 0.0) if calibration.get("applied") else 0.0
    if abs(corr_pct) >= 0.05:
        cal_o, cal_h, cal_l, cal_c = _apply_drift_adjustment(
            raw_opens,
            raw_highs,
            raw_lows,
            raw_closes,
            last_close=last_close,
            end_delta_pct=-corr_pct,
            daily_limit=daily_limit,
        )
        cal_exp_pct = ((float(np.median(cal_c[:, -1])) / last_close) - 1.0) * 100.0
    else:
        cal_o, cal_h, cal_l, cal_c = raw_opens, raw_highs, raw_lows, raw_closes
        cal_exp_pct = raw_exp_pct

    # Step 2: Regime cap when price or market is below MA50/MA200
    guard = dict(regime_guard)
    code = guard.get("code", "aligned")
    final_o, final_h, final_l, final_c = cal_o, cal_h, cal_l, cal_c

    if code != "aligned" and cal_exp_pct > 0.0:
        mult = float(guard.get("upsideMultiplier") or 1.0)
        cap_pct = guard.get("maxUpsidePct")
        target_exp = cal_exp_pct * mult
        if cap_pct is not None:
            target_exp = min(target_exp, float(cap_pct))
        regime_discount = round(target_exp - cal_exp_pct, 2)
        if regime_discount < -0.05:
            final_o, final_h, final_l, final_c = _apply_drift_adjustment(
                cal_o,
                cal_h,
                cal_l,
                cal_c,
                last_close=last_close,
                end_delta_pct=regime_discount,
                daily_limit=daily_limit,
            )
            guard["discountPct"] = regime_discount
        guard["isCounterTrendBounce"] = True
        if code == "counter_trend_strong":
            guard["warning"] = (
                "AI đang dự báo hồi kỹ thuật ngược xu hướng (giá dưới cả MA50 & MA200) — đã chiết khấu mạnh mức tăng kỳ vọng."
            )
        else:
            guard["warning"] = (
                "AI đang dự báo hồi kỹ thuật ngược xu hướng (dưới MA50/MA200 hoặc VN-Index suy yếu) — đã hạ trọng số kỳ vọng tăng."
            )

    summary = _summarize_trajectories(
        pred_dfs,
        last_close=last_close,
        y_ts=y_ts,
        stop_loss=stop_loss,
        target_price=target_price,
        is_index=is_index,
        daily_limit=daily_limit,
        precomputed_arrays=(final_o, final_h, final_l, final_c, vols),
    )

    max_score = float(guard.get("maxScore") or 100.0)
    if summary["kronosScore"] > max_score:
        summary["kronosScore"] = round(max_score, 1)

    if guard.get("isCounterTrendBounce"):
        if code == "counter_trend_strong" and summary["verdict"] in {"TĂNG MẠNH", "TĂNG"}:
            summary["verdict"] = "HỒI KỸ THUẬT"
        elif code == "counter_trend_mild" and summary["verdict"] == "TĂNG MẠNH":
            summary["verdict"] = "TĂNG"

    return summary, guard, raw_exp_pct, raw_prob_up


def _cloud_lite_fallback_single(
    df: pd.DataFrame,
    *,
    pred_len: int,
    lookback: int,
    vnindex_df: Optional[pd.DataFrame],
    is_index: bool,
    stop_loss: Optional[float],
    target_price: Optional[float],
) -> dict[str, Any]:
    from src.adaptive_forecaster import forecast_adaptive_stock

    ordered = _prepare_ordered_df(df)
    ad = forecast_adaptive_stock(ordered, vnindex_df=vnindex_df, pred_len=pred_len, is_index=is_index)
    bands = ad.get("bands") or {"dates": [], "p10": [], "p25": [], "p50": [], "p75": [], "p90": []}
    dates = bands.get("dates") or []
    p10 = bands.get("p10") or []
    p50 = bands.get("p50") or []
    p90 = bands.get("p90") or []
    last_close = float(ordered["close"].iloc[-1]) if not ordered.empty else 1.0
    pred_bars = []
    for i, d_s in enumerate(dates):
        prev_c = last_close if i == 0 else float(p50[i - 1])
        c_px = float(p50[i])
        hi_px = max(prev_c, c_px, float(p90[i]) * 0.5 + c_px * 0.5)
        lo_px = min(prev_c, c_px, float(p10[i]) * 0.5 + c_px * 0.5)
        pred_bars.append(
            {
                "date": d_s,
                "open": _round_price(prev_c, is_index),
                "high": _round_price(hi_px, is_index),
                "low": _round_price(lo_px, is_index),
                "close": _round_price(c_px, is_index),
                "volume": 0.0,
            }
        )
    exp_pct = float(ad.get("expectedPctFinal") or 0.0)
    prob_up = float(ad.get("probUpPct") or 50.0)
    guard = evaluate_regime_guard(ordered, vnindex_df=vnindex_df, is_index=is_index)
    return {
        "modelKey": "cloud-lite",
        "modelLabel": "Cloud Adaptive ML (Lite)",
        "device": "cpu-lite",
        "nSamples": 1,
        "predLen": int(pred_len),
        "lookbackUsed": min(len(ordered), int(lookback)),
        "temperature": 0.65,
        "dailyLimitPct": 7.0,
        "rawExpectedPctFinal": exp_pct,
        "rawProbUpPct": prob_up,
        "calibration": _default_calibration_dict(min(10, int(pred_len))),
        "regimeGuard": guard,
        "elapsedMs": int(ad.get("elapsedMs") or 10),
        "predictedBars": pred_bars,
        "bands": bands,
        "horizons": ad.get("horizons") or [],
        "expectedPctFinal": exp_pct,
        "probUpPct": prob_up,
        "medianPriceFinal": float(ad.get("medianPriceFinal") or last_close),
        "p10PctFinal": float(ad.get("p10PctFinal") or 0.0),
        "p90PctFinal": float(ad.get("p90PctFinal") or 0.0),
        "winProbBeforeSl": prob_up,
        "kronosScore": float(ad.get("adaptiveScore") or 50.0),
        "verdict": str(ad.get("verdict") or "ĐI NGANG"),
    }


def forecast_single_stock(
    df: pd.DataFrame,
    *,
    pred_len: int = 20,
    n_samples: int = 12,
    model_key: str = "small",
    lookback: int = DEFAULT_LOOKBACK,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    daily_limit: float = DEFAULT_DAILY_LIMIT,
    calibrate: bool = True,
    vnindex_df: Optional[pd.DataFrame] = None,
    is_index: bool = False,
    stop_loss: Optional[float] = None,
    target_price: Optional[float] = None,
) -> dict[str, Any]:
    """Run calibrated Monte Carlo Kronos K-line forecasting on a single stock or index."""
    t0 = time.perf_counter()
    p_len = max(5, min(30, int(pred_len)))
    if os.getenv("VNQUANT_CLOUD_LITE") == "1":
        return _cloud_lite_fallback_single(
            df,
            pred_len=p_len,
            lookback=lookback,
            vnindex_df=vnindex_df,
            is_index=is_index,
            stop_loss=stop_loss,
            target_price=target_price,
        )
    samples = max(4, min(24, int(n_samples)))
    m_key = (model_key or "small").strip().lower()
    if m_key not in MODEL_REGISTRY:
        m_key = "small"
    temp = max(0.2, min(1.2, float(temperature)))
    nuc_p = max(0.5, min(1.0, float(top_p)))

    try:
        predictor = get_predictor(m_key)
    except Exception:
        return _cloud_lite_fallback_single(
            df,
            pred_len=p_len,
            lookback=lookback,
            vnindex_df=vnindex_df,
            is_index=is_index,
            stop_loss=stop_loss,
            target_price=target_price,
        )
    x_df, x_ts, last_close, last_dt, ordered_df = _prepare_kronos_input(df, lookback, predictor.max_context)
    y_ts = future_hose_timestamps(last_dt, p_len)

    pred_dfs = predictor.predict_batch(
        df_list=[x_df] * samples,
        x_timestamp_list=[x_ts] * samples,
        y_timestamp_list=[y_ts] * samples,
        pred_len=p_len,
        T=temp,
        top_p=nuc_p,
        sample_count=1,
        verbose=False,
    )

    if calibrate:
        calibration = _compute_walk_forward_calibration(
            predictor,
            ordered_df,
            lookback=len(x_df),
            pred_len=p_len,
            temperature=temp,
            top_p=nuc_p,
            daily_limit=daily_limit,
        )
    else:
        calibration = _default_calibration_dict(min(10, p_len))

    regime_guard = evaluate_regime_guard(ordered_df, vnindex_df=vnindex_df, is_index=is_index)

    summary, guard_out, raw_exp_pct, raw_prob_up = _apply_calibration_and_regime_cap(
        pred_dfs,
        last_close=last_close,
        y_ts=y_ts,
        stop_loss=stop_loss,
        target_price=target_price,
        is_index=is_index,
        daily_limit=daily_limit,
        calibration=calibration,
        regime_guard=regime_guard,
    )

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    return {
        "modelKey": m_key,
        "modelLabel": MODEL_REGISTRY[m_key]["label"],
        "device": str(predictor.device),
        "nSamples": samples,
        "predLen": p_len,
        "lookbackUsed": len(x_df),
        "temperature": round(temp, 2),
        "dailyLimitPct": round(float(daily_limit) * 100.0, 1),
        "rawExpectedPctFinal": raw_exp_pct,
        "rawProbUpPct": raw_prob_up,
        "calibration": calibration,
        "regimeGuard": guard_out,
        "elapsedMs": elapsed_ms,
        **summary,
    }


def score_candidates_batch(
    symbol_dfs: dict[str, pd.DataFrame],
    *,
    pred_len: int = 20,
    n_samples: int = 6,
    model_key: str = "small",
    lookback: int = DEFAULT_LOOKBACK,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    daily_limit: float = DEFAULT_DAILY_LIMIT,
    calibrate: bool = True,
    vnindex_df: Optional[pd.DataFrame] = None,
    chunk_size: int = 48,
) -> dict[str, dict[str, Any]]:
    """Run batched calibrated Kronos Monte Carlo scoring across multiple shortlisted stocks."""
    if not symbol_dfs:
        return {}

    p_len = max(5, min(30, int(pred_len)))
    if os.getenv("VNQUANT_CLOUD_LITE") == "1":
        from src.adaptive_forecaster import forecast_adaptive_stock

        out_lite: dict[str, dict[str, Any]] = {}
        for sym, df in symbol_dfs.items():
            if df is None or df.empty or len(df) < 90:
                continue
            ad = forecast_adaptive_stock(df, vnindex_df=vnindex_df, pred_len=p_len)
            if ad.get("available"):
                out_lite[sym] = {
                    "expectedPct": ad["expectedPctFinal"],
                    "rawExpectedPct": ad["expectedPctFinal"],
                    "probUpPct": ad["probUpPct"],
                    "rawProbUpPct": ad["probUpPct"],
                    "medianPrice": ad["medianPriceFinal"],
                    "p10Pct": ad["p10PctFinal"],
                    "p90Pct": ad["p90PctFinal"],
                    "kronosScore": ad["adaptiveScore"],
                    "verdict": ad["verdict"],
                    "horizons": ad["horizons"],
                    "lookbackUsed": lookback,
                    "temperature": 0.65,
                    "calibration": _default_calibration_dict(min(10, p_len)),
                    "regimeGuard": evaluate_regime_guard(_prepare_ordered_df(df), vnindex_df=vnindex_df),
                }
        return out_lite

    samples = max(3, min(12, int(n_samples)))
    m_key = (model_key or "small").strip().lower()
    if m_key not in MODEL_REGISTRY:
        m_key = "small"
    temp = max(0.2, min(1.2, float(temperature)))
    nuc_p = max(0.5, min(1.0, float(top_p)))

    try:
        predictor = get_predictor(m_key)
    except Exception:
        return {}

    valid_items: list[tuple[str, pd.DataFrame, pd.Series, float, pd.Timestamp, pd.DataFrame]] = []
    ordered_map: dict[str, pd.DataFrame] = {}
    min_avail = int(min(lookback, predictor.max_context))
    for sym, df in symbol_dfs.items():
        if df is None or df.empty or len(df) < 40:
            continue
        x_df, x_ts, last_close, last_dt, ordered_df = _prepare_kronos_input(df, min_avail, predictor.max_context)
        min_avail = min(min_avail, len(x_df))
        valid_items.append((sym, x_df, x_ts, last_close, last_dt, ordered_df))
        ordered_map[sym] = ordered_df

    if not valid_items:
        return {}

    # Align all series to exact same historical length for predict_batch
    df_list: list[pd.DataFrame] = []
    x_ts_list: list[pd.Series] = []
    y_ts_list: list[pd.Series] = []
    meta: list[tuple[str, float, pd.Series, pd.DataFrame]] = []

    for sym, x_df, x_ts, last_close, last_dt, ordered_df in valid_items:
        x_trim = x_df.tail(min_avail).reset_index(drop=True)
        x_ts_trim = x_ts.tail(min_avail).reset_index(drop=True)
        y_ts = future_hose_timestamps(last_dt, p_len)
        meta.append((sym, last_close, y_ts, ordered_df))
        for _ in range(samples):
            df_list.append(x_trim)
            x_ts_list.append(x_ts_trim)
            y_ts_list.append(y_ts)

    all_preds: list[pd.DataFrame] = []
    for start in range(0, len(df_list), max(1, int(chunk_size))):
        end = start + int(chunk_size)
        batch_out = predictor.predict_batch(
            df_list=df_list[start:end],
            x_timestamp_list=x_ts_list[start:end],
            y_timestamp_list=y_ts_list[start:end],
            pred_len=p_len,
            T=temp,
            top_p=nuc_p,
            sample_count=1,
            verbose=False,
        )
        all_preds.extend(batch_out)

    if calibrate:
        cal_map = _compute_walk_forward_calibration_batch(
            predictor,
            ordered_map,
            lookback=min_avail,
            pred_len=p_len,
            temperature=temp,
            top_p=nuc_p,
            daily_limit=daily_limit,
            chunk_size=chunk_size,
        )
    else:
        default_cal = _default_calibration_dict(min(10, p_len))
        cal_map = {sym: default_cal for sym in ordered_map}

    results: dict[str, dict[str, Any]] = {}
    for idx, (sym, last_close, y_ts, ordered_df) in enumerate(meta):
        sym_preds = all_preds[idx * samples : (idx + 1) * samples]
        cal = cal_map.get(sym) or _default_calibration_dict(min(10, p_len))
        regime_guard = evaluate_regime_guard(ordered_df, vnindex_df=vnindex_df, is_index=False)
        summary, guard_out, raw_exp_pct, raw_prob_up = _apply_calibration_and_regime_cap(
            sym_preds,
            last_close=last_close,
            y_ts=y_ts,
            stop_loss=None,
            target_price=None,
            is_index=False,
            daily_limit=daily_limit,
            calibration=cal,
            regime_guard=regime_guard,
        )
        results[sym] = {
            "expectedPct": summary["expectedPctFinal"],
            "rawExpectedPct": raw_exp_pct,
            "probUpPct": summary["probUpPct"],
            "rawProbUpPct": raw_prob_up,
            "medianPrice": summary["medianPriceFinal"],
            "p10Pct": summary["p10PctFinal"],
            "p90Pct": summary["p90PctFinal"],
            "kronosScore": summary["kronosScore"],
            "verdict": summary["verdict"],
            "horizons": summary["horizons"],
            "lookbackUsed": min_avail,
            "temperature": round(temp, 2),
            "calibration": cal,
            "regimeGuard": guard_out,
        }
    return results
