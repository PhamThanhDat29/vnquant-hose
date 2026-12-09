from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import is_index_symbol


def _circular_doy_diff(doy_a: int, doy_b: int) -> int:
    """Shortest day-of-year distance around the 365-day calendar."""
    diff = abs(doy_a - doy_b)
    return min(diff, 365 - diff)


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    std_a = float(np.std(a))
    std_b = float(np.std(b))
    if std_a <= 1e-12 and std_b <= 1e-12:
        return 1.0
    if std_a <= 1e-12 or std_b <= 1e-12:
        return 0.0
    za = (a - float(np.mean(a))) / std_a
    zb = (b - float(np.mean(b))) / std_b
    corr = float(np.mean(za * zb))
    return max(-1.0, min(1.0, corr))


def _round_list(arr: np.ndarray | list[float], decimals: int = 2) -> list[float]:
    return [round(float(x), decimals) for x in arr]


def find_pattern_analogs(
    df: pd.DataFrame,
    window: int = 20,
    horizon: int = 20,
    top_k: int = 8,
    mode: str = "seasonal",
    seasonal_days: int = 45,
    symbol: str = "FPT",
) -> dict[str, Any]:
    """
    Search historical OHLCV data for windows most similar to the latest `window` closes,
    then aggregate realized returns over the following `horizon` sessions.
    """
    if df.empty:
        raise ValueError("Dữ liệu đầu vào rỗng.")

    window = max(5, min(90, int(window)))
    horizon = max(5, min(60, int(horizon)))
    top_k = max(1, min(20, int(top_k)))
    mode = (mode or "seasonal").strip().lower()
    seasonal_days = max(1, min(180, int(seasonal_days)))

    ordered = df.sort_values("date").reset_index(drop=True)
    n = len(ordered)
    min_required = window + horizon + 20
    if n < min_required:
        raise ValueError(
            f"Cần tối thiểu {min_required} phiên để tìm mẫu hình (hiện có {n} phiên)."
        )

    closes = ordered["close"].astype(float).to_numpy()
    dates_ts = pd.to_datetime(ordered["date"])
    date_strs = dates_ts.dt.strftime("%Y-%m-%d").tolist()
    doys = dates_ts.dt.dayofyear.to_numpy()

    target_prices = closes[-window:]
    current_close = float(target_prices[-1])
    latest_date = date_strs[-1]
    target_start_date = date_strs[-window]
    target_doy = int(doys[-1])

    if target_prices[0] <= 0 or current_close <= 0:
        raise ValueError("Giá đóng cửa không hợp lệ để chuẩn hóa mẫu hình.")

    ret_target = (target_prices / target_prices[0] - 1.0) * 100.0
    target_std = float(np.std(ret_target))
    mag_scale = max(3.0, target_std * 2.0)

    # Target curve normalized to 0% at x = 0 (today)
    target_plot = _round_list((target_prices / current_close - 1.0) * 100.0, 2)
    x_past = list(range(-(window - 1), 1))
    x_future = list(range(0, horizon + 1))

    # Strict non-overlap with target [n-window, n-1] and full realized future horizon
    max_end_idx = min(n - window - 1, n - horizon - 1)
    candidates: list[dict[str, Any]] = []
    scanned_count = 0

    for end_idx in range(window - 1, max_end_idx + 1):
        if mode == "seasonal":
            if _circular_doy_diff(int(doys[end_idx]), target_doy) > seasonal_days:
                continue
            # Also exclude same-year tail overlap just in case
            if end_idx > n - window - horizon - 1:
                continue

        scanned_count += 1
        start_idx = end_idx - window + 1
        cand_prices = closes[start_idx : end_idx + 1]
        if cand_prices[0] <= 0 or cand_prices[-1] <= 0:
            continue

        ret_cand = (cand_prices / cand_prices[0] - 1.0) * 100.0
        pearson = _safe_pearson(ret_target, ret_cand)
        mae = float(np.mean(np.abs(ret_target - ret_cand)))
        mag_sim = math.exp(-mae / mag_scale)
        similarity = (0.70 * max(0.0, pearson) + 0.30 * mag_sim) * 100.0

        candidates.append(
            {
                "end_idx": end_idx,
                "start_idx": start_idx,
                "similarity": similarity,
                "pearson": pearson,
            }
        )

    candidates.sort(key=lambda item: item["similarity"], reverse=True)

    # Greedily select non-overlapping top_k analogs
    selected: list[dict[str, Any]] = []
    for cand in candidates:
        if all(abs(cand["end_idx"] - s["end_idx"]) >= window for s in selected):
            selected.append(cand)
            if len(selected) >= top_k:
                break

    sym_upper = symbol.strip().upper()
    is_idx = is_index_symbol(sym_upper)

    if not selected:
        return {
            "symbol": sym_upper,
            "isIndex": is_idx,
            "mode": mode,
            "window": window,
            "horizon": horizon,
            "seasonalDays": seasonal_days,
            "latestDate": latest_date,
            "targetStartDate": target_start_date,
            "currentClose": round(current_close, 2),
            "scannedCount": scanned_count,
            "matchCount": 0,
            "xPast": x_past,
            "xFuture": x_future,
            "targetCurve": target_plot,
            "fan": {"p25": [], "median": [], "mean": [], "p75": [], "min": [], "max": []},
            "summary": None,
            "matches": [],
        }

    future_matrix: list[np.ndarray] = []
    matches_out: list[dict[str, Any]] = []

    for rank, item in enumerate(selected, start=1):
        s_idx = item["start_idx"]
        e_idx = item["end_idx"]
        anchor = float(closes[e_idx])

        past_slice = closes[s_idx : e_idx + 1]
        fut_slice = closes[e_idx : e_idx + horizon + 1]  # length = horizon + 1, starts at 0%

        past_rel = (past_slice / anchor - 1.0) * 100.0
        fut_rel = (fut_slice / anchor - 1.0) * 100.0
        future_matrix.append(fut_rel)

        idx_5 = min(5, horizon)
        idx_10 = min(10, horizon)
        ret_h = float(fut_rel[-1])
        proj_price = current_close * (1.0 + ret_h / 100.0)

        matches_out.append(
            {
                "rank": rank,
                "startDate": date_strs[s_idx],
                "endDate": date_strs[e_idx],
                "similarityPct": round(item["similarity"], 2),
                "pearsonPct": round(item["pearson"] * 100.0, 1),
                "ret5Pct": round(float(fut_rel[idx_5]), 2),
                "ret10Pct": round(float(fut_rel[idx_10]), 2),
                "retHorizonPct": round(ret_h, 2),
                "projectedPrice": round(proj_price, 2),
                "pastCurve": _round_list(past_rel, 2),
                "futureCurve": _round_list(fut_rel, 2),
            }
        )

    mat = np.vstack(future_matrix)  # shape (match_count, horizon + 1)
    p25_curve = np.percentile(mat, 25, axis=0)
    median_curve = np.percentile(mat, 50, axis=0)
    mean_curve = np.mean(mat, axis=0)
    p75_curve = np.percentile(mat, 75, axis=0)
    min_curve = np.min(mat, axis=0)
    max_curve = np.max(mat, axis=0)

    final_rets = mat[:, -1]
    up_count = int(np.sum(final_rets > 0))
    match_count = len(matches_out)

    idx_5 = min(5, horizon)
    idx_10 = min(10, horizon)
    med_ret = float(median_curve[-1])
    p25_ret = float(p25_curve[-1])
    p75_ret = float(p75_curve[-1])

    summary = {
        "upProbPct": round((up_count / match_count) * 100.0, 1),
        "upCount": up_count,
        "matchCount": match_count,
        "scannedCount": scanned_count,
        "medianRetPct": round(med_ret, 2),
        "meanRetPct": round(float(mean_curve[-1]), 2),
        "p25RetPct": round(p25_ret, 2),
        "p75RetPct": round(p75_ret, 2),
        "bestRetPct": round(float(np.max(final_rets)), 2),
        "worstRetPct": round(float(np.min(final_rets)), 2),
        "medianRet5Pct": round(float(median_curve[idx_5]), 2),
        "medianRet10Pct": round(float(median_curve[idx_10]), 2),
        "avgSimilarityPct": round(
            sum(m["similarityPct"] for m in matches_out) / match_count, 1
        ),
        "projectedPriceMedian": round(current_close * (1.0 + med_ret / 100.0), 2),
        "projectedPriceP25": round(current_close * (1.0 + p25_ret / 100.0), 2),
        "projectedPriceP75": round(current_close * (1.0 + p75_ret / 100.0), 2),
    }

    return {
        "symbol": sym_upper,
        "isIndex": is_idx,
        "mode": mode,
        "window": window,
        "horizon": horizon,
        "seasonalDays": seasonal_days,
        "latestDate": latest_date,
        "targetStartDate": target_start_date,
        "currentClose": round(current_close, 2),
        "scannedCount": scanned_count,
        "matchCount": match_count,
        "xPast": x_past,
        "xFuture": x_future,
        "targetCurve": target_plot,
        "fan": {
            "p25": _round_list(p25_curve, 2),
            "median": _round_list(median_curve, 2),
            "mean": _round_list(mean_curve, 2),
            "p75": _round_list(p75_curve, 2),
            "min": _round_list(min_curve, 2),
            "max": _round_list(max_curve, 2),
        },
        "summary": summary,
        "matches": matches_out,
    }
