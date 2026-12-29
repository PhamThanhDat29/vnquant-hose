from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.adaptive_forecaster import combine_three_ai_ensemble, forecast_adaptive_stock
from src.chronos_engine import forecast_chronos2_stock
from src.data_loader import is_index_symbol
from src.growth_screener import analyze_stock_structure, round_hose_tick
from src.indicator_optimizer import optimize_best_indicator_for_stock
from src.kronos_engine import forecast_single_stock


def _fmt_px(val: float, is_index: bool) -> float:
    return round(float(val), 2) if is_index else round_hose_tick(float(val))


def _evaluate_replay_accuracy(
    cutoff_close: float,
    future_df: pd.DataFrame,
    kronos: dict[str, Any],
    chronos2: Optional[dict[str, Any]],
    adaptive: Optional[dict[str, Any]],
    ai_consensus: dict[str, Any],
    plan: dict[str, Any],
    is_index: bool,
) -> dict[str, Any]:
    """Compare point-in-time AI predictions against actual realized OHLCV bars."""
    actual_len = len(future_df)
    actual_closes = future_df["close"].astype(float).to_numpy()
    actual_highs = future_df["high"].astype(float).to_numpy()
    actual_lows = future_df["low"].astype(float).to_numpy()
    actual_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in future_df["date"]]

    k_bands = kronos.get("bands") or {}
    k_p10 = np.array(k_bands.get("p10") or [], dtype=float)[:actual_len]
    k_p50 = np.array(k_bands.get("p50") or [], dtype=float)[:actual_len]
    k_p90 = np.array(k_bands.get("p90") or [], dtype=float)[:actual_len]

    c2_ok = bool(chronos2 and chronos2.get("available") and (chronos2.get("bands") or {}).get("p50"))
    c_p50 = (
        np.array((chronos2.get("bands") or {}).get("p50") or [], dtype=float)[:actual_len]
        if c2_ok
        else np.array([], dtype=float)
    )

    ad_ok = bool(adaptive and adaptive.get("available") and (adaptive.get("bands") or {}).get("p50"))
    a_p50 = (
        np.array((adaptive.get("bands") or {}).get("p50") or [], dtype=float)[:actual_len]
        if ad_ok
        else np.array([], dtype=float)
    )

    ens_raw = np.array(ai_consensus.get("ensembleP50") or [], dtype=float)[:actual_len]

    actual_rets = ((actual_closes / cutoff_close) - 1.0) * 100.0
    k_rets = ((k_p50 / cutoff_close) - 1.0) * 100.0 if len(k_p50) == actual_len else np.zeros(actual_len)
    k_mae_pct = round(float(np.mean(np.abs(k_rets - actual_rets))), 2) if actual_len > 0 else 0.0

    if len(k_p10) == actual_len and len(k_p90) == actual_len:
        inside_mask = (actual_closes >= k_p10) & (actual_closes <= k_p90)
        band_coverage_pct = round(float(np.mean(inside_mask)) * 100.0, 1)
    else:
        inside_mask = np.zeros(actual_len, dtype=bool)
        band_coverage_pct = 0.0

    if c2_ok and len(c_p50) == actual_len:
        c_rets = ((c_p50 / cutoff_close) - 1.0) * 100.0
        c_mae_pct: Optional[float] = round(float(np.mean(np.abs(c_rets - actual_rets))), 2)
    else:
        c_rets = None
        c_mae_pct = None

    if ad_ok and len(a_p50) == actual_len:
        a_rets = ((a_p50 / cutoff_close) - 1.0) * 100.0
        a_mae_pct: Optional[float] = round(float(np.mean(np.abs(a_rets - actual_rets))), 2)
    else:
        a_rets = None
        a_mae_pct = None

    if len(ens_raw) == actual_len:
        cons_rets = ((ens_raw / cutoff_close) - 1.0) * 100.0
        cons_mae_pct = round(float(np.mean(np.abs(cons_rets - actual_rets))), 2)
    else:
        cons_rets = k_rets
        cons_mae_pct = k_mae_pct

    milestones: list[dict[str, Any]] = []
    for h in sorted({5, 10, actual_len}):
        if h <= 0 or h > actual_len:
            continue
        idx = h - 1
        act_px = _fmt_px(float(actual_closes[idx]), is_index)
        act_pct = round(float(actual_rets[idx]), 2)

        k_px = _fmt_px(float(k_p50[idx]), is_index) if idx < len(k_p50) else act_px
        k_pct = round(float(k_rets[idx]), 2)
        k_err = round(k_pct - act_pct, 2)
        k_dir = bool((k_pct >= 0) == (act_pct >= 0))
        in_band = bool(inside_mask[idx]) if idx < len(inside_mask) else False

        c_px: Optional[float] = None
        c_pct: Optional[float] = None
        c_err: Optional[float] = None
        c_dir: Optional[bool] = None
        if c_rets is not None and idx < len(c_p50):
            c_px = _fmt_px(float(c_p50[idx]), is_index)
            c_pct = round(float(c_rets[idx]), 2)
            c_err = round(c_pct - act_pct, 2)
            c_dir = bool((c_pct >= 0) == (act_pct >= 0))

        cons_pct = round(float(cons_rets[idx]), 2)
        cons_dir = bool((cons_pct >= 0) == (act_pct >= 0))

        a_px: Optional[float] = None
        a_pct: Optional[float] = None
        a_err: Optional[float] = None
        a_dir: Optional[bool] = None
        if a_rets is not None and idx < len(a_p50):
            a_px = _fmt_px(float(a_p50[idx]), is_index)
            a_pct = round(float(a_rets[idx]), 2)
            a_err = round(a_pct - act_pct, 2)
            a_dir = bool((a_pct >= 0) == (act_pct >= 0))

        milestones.append(
            {
                "horizon": h,
                "date": actual_dates[idx],
                "actualClose": act_px,
                "actualPct": act_pct,
                "kronosPredPrice": k_px,
                "kronosPredPct": k_pct,
                "kronosErrPct": k_err,
                "kronosDirCorrect": k_dir,
                "insideP10P90": in_band,
                "chronosPredPrice": c_px,
                "chronosPredPct": c_pct,
                "chronosErrPct": c_err,
                "chronosDirCorrect": c_dir,
                "adaptivePredPrice": a_px,
                "adaptivePredPct": a_pct,
                "adaptiveErrPct": a_err,
                "adaptiveDirCorrect": a_dir,
                "consensusPredPct": cons_pct,
                "consensusDirCorrect": cons_dir,
            }
        )

    final_m = milestones[-1]
    # Trade plan outcome over realized window (checking Stop-Loss vs Target 1)
    sl = float(plan.get("stopLoss") or 0.0)
    tp1 = float(plan.get("target1") or 0.0)
    plan_outcome_code = "open_profit" if final_m["actualPct"] >= 0 else "open_loss"
    plan_outcome_label = f"Chưa chạm SL/TP ({final_m['actualPct']:+.2f}%)"
    plan_outcome_date = actual_dates[-1]

    if sl > 0 and tp1 > cutoff_close:
        for i in range(actual_len):
            if actual_lows[i] <= sl:
                plan_outcome_code = "hit_sl"
                plan_outcome_label = f"Chạm Cắt lỗ ({_fmt_px(sl, is_index):,.0f})"
                plan_outcome_date = actual_dates[i]
                break
            if actual_highs[i] >= tp1:
                plan_outcome_code = "hit_target"
                plan_outcome_label = f"Chạm Mục tiêu 1 ({_fmt_px(tp1, is_index):,.0f})"
                plan_outcome_date = actual_dates[i]
                break

    max_gain_pct = round(((float(np.max(actual_highs)) / cutoff_close) - 1.0) * 100.0, 2)
    max_dd_pct = round(((float(np.min(actual_lows)) / cutoff_close) - 1.0) * 100.0, 2)

    return {
        "actualHorizon": actual_len,
        "actualEndDate": actual_dates[-1],
        "actualFinalClose": final_m["actualClose"],
        "actualFinalPct": final_m["actualPct"],
        "kronosFinalPct": final_m["kronosPredPct"],
        "kronosFinalPrice": final_m["kronosPredPrice"],
        "kronosDirCorrect": final_m["kronosDirCorrect"],
        "kronosMaePct": k_mae_pct,
        "bandCoveragePct": band_coverage_pct,
        "chronosFinalPct": final_m["chronosPredPct"],
        "chronosFinalPrice": final_m["chronosPredPrice"],
        "chronosDirCorrect": final_m["chronosDirCorrect"],
        "chronosMaePct": c_mae_pct,
        "adaptiveFinalPct": final_m["adaptivePredPct"],
        "adaptiveFinalPrice": final_m["adaptivePredPrice"],
        "adaptiveDirCorrect": final_m["adaptiveDirCorrect"],
        "adaptiveMaePct": a_mae_pct,
        "consensusFinalPct": final_m["consensusPredPct"],
        "consensusDirCorrect": final_m["consensusDirCorrect"],
        "consensusMaePct": cons_mae_pct,
        "planOutcomeCode": plan_outcome_code,
        "planOutcomeLabel": plan_outcome_label,
        "planOutcomeDate": plan_outcome_date,
        "maxGainPct": max_gain_pct,
        "maxDrawdownPct": max_dd_pct,
        "milestones": milestones,
    }


def run_historical_replay(
    symbol: str,
    df: pd.DataFrame,
    vnindex_df: pd.DataFrame,
    *,
    cutoff_date: Optional[str] = None,
    pred_len: int = 20,
    lookback: int = 90,
    samples: int = 12,
    model_key: str = "small",
) -> dict[str, Any]:
    """Run strict zero-lookahead historical replay at a past cutoff date and compare with actual outcomes."""
    t0 = time.perf_counter()
    sym = symbol.strip().upper()
    is_idx = is_index_symbol(sym)
    p_len = max(5, min(30, int(pred_len)))
    lb = max(40, min(256, int(lookback)))
    n_samples = max(4, min(24, int(samples)))

    ordered = (
        df.sort_values("date")
        .dropna(subset=["date", "open", "high", "low", "close", "volume"])
        .reset_index(drop=True)
    )
    if len(ordered) < 70:
        raise ValueError(f"Mã {sym} không đủ dữ liệu lịch sử tối thiểu (cần >= 70 phiên).")

    d_norm = pd.to_datetime(ordered["date"]).dt.tz_localize(None).dt.normalize()
    min_idx = 60
    max_idx = len(ordered) - 6
    if max_idx <= min_idx:
        raise ValueError(f"Mã {sym} không đủ phiên tương lai để kiểm chứng lịch sử.")

    min_cutoff_str = pd.Timestamp(d_norm.iloc[min_idx]).strftime("%Y-%m-%d")
    max_cutoff_str = pd.Timestamp(d_norm.iloc[max_idx]).strftime("%Y-%m-%d")

    if cutoff_date and str(cutoff_date).strip():
        try:
            req_dt = pd.Timestamp(str(cutoff_date).strip()).tz_localize(None).normalize()
        except Exception as exc:
            raise ValueError(f"Ngày kiểm tra không hợp lệ: {cutoff_date!r}") from exc
        eligible = np.where(d_norm <= req_dt)[0]
        if len(eligible) == 0:
            raise ValueError(f"Ngày {cutoff_date} nằm trước dữ liệu bắt đầu ({min_cutoff_str}).")
        cutoff_idx = int(eligible[-1])
        req_str = req_dt.strftime("%Y-%m-%d")
    else:
        cutoff_idx = max(min_idx, len(ordered) - max(21, p_len + 1))
        req_str = pd.Timestamp(d_norm.iloc[cutoff_idx]).strftime("%Y-%m-%d")

    if cutoff_idx < min_idx - 1:
        raise ValueError(f"Cần chọn ngày từ {min_cutoff_str} trở đi để đủ dữ liệu quá khứ.")
    if cutoff_idx >= len(ordered) - 1:
        raise ValueError(f"Ngày {req_str} là phiên cuối cùng, chưa có dữ liệu tương lai để đối chiếu (tối đa {max_cutoff_str}).")

    effective_dt = pd.Timestamp(d_norm.iloc[cutoff_idx])
    effective_cutoff_str = effective_dt.strftime("%Y-%m-%d")

    # STRICT ZERO LOOK-AHEAD SLICING
    hist_df = ordered.iloc[: cutoff_idx + 1].copy().reset_index(drop=True)
    future_df = ordered.iloc[cutoff_idx + 1 : cutoff_idx + 1 + p_len].copy().reset_index(drop=True)

    vni_ord = (
        vnindex_df.sort_values("date")
        .dropna(subset=["date", "open", "high", "low", "close", "volume"])
        .reset_index(drop=True)
    )
    vni_dates = pd.to_datetime(vni_ord["date"]).dt.tz_localize(None).dt.normalize()
    hist_vni = vni_ord[vni_dates <= effective_dt].copy().reset_index(drop=True)

    structure = analyze_stock_structure(sym, hist_df, vnindex_df=hist_vni if not hist_vni.empty else None)
    plan = structure["plan"]
    cutoff_close = _fmt_px(float(hist_df["close"].iloc[-1]), is_idx)

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_k = pool.submit(
            forecast_single_stock,
            hist_df,
            pred_len=p_len,
            n_samples=n_samples,
            model_key=model_key,
            lookback=lb,
            vnindex_df=hist_vni if not hist_vni.empty else None,
            is_index=is_idx,
            stop_loss=plan["stopLoss"],
            target_price=plan["target1"],
        )
        f_c2 = pool.submit(
            forecast_chronos2_stock,
            hist_df,
            vnindex_df=hist_vni if not hist_vni.empty else None,
            pred_len=p_len,
            lookback=lb,
            is_index=is_idx,
        )
        f_ad = pool.submit(
            forecast_adaptive_stock,
            hist_df,
            vnindex_df=hist_vni if not hist_vni.empty else None,
            pred_len=p_len,
            is_index=is_idx,
        )
        f_opt = pool.submit(
            optimize_best_indicator_for_stock,
            hist_df,
        )
        kronos = f_k.result()
        try:
            chronos2: Optional[dict[str, Any]] = f_c2.result()
        except Exception:
            chronos2 = None
        try:
            adaptive: Optional[dict[str, Any]] = f_ad.result()
        except Exception:
            adaptive = None
        try:
            best_ind = f_opt.result()
        except Exception:
            best_ind = {"available": False}

    ai_consensus = combine_three_ai_ensemble(
        kronos, chronos2, adaptive, df=hist_df, is_index=is_idx
    )
    evaluation = _evaluate_replay_accuracy(
        cutoff_close=float(hist_df["close"].iloc[-1]),
        future_df=future_df,
        kronos=kronos,
        chronos2=chronos2,
        adaptive=adaptive,
        ai_consensus=ai_consensus,
        plan=plan,
        is_index=is_idx,
    )

    # Align overlay forecast onto exact realized trading dates (plus remaining future dates if any)
    actual_dates_str = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in future_df["date"]]
    k_bands = kronos.get("bands") or {}
    k_dates = list(k_bands.get("dates") or [])
    overlay_dates = actual_dates_str + k_dates[len(actual_dates_str) :]

    k_p10 = list(k_bands.get("p10") or [])
    k_p50 = list(k_bands.get("p50") or [])
    k_p90 = list(k_bands.get("p90") or [])
    c_p50 = list((chronos2.get("bands") or {}).get("p50") or []) if (chronos2 and chronos2.get("available")) else []
    a_p50 = list((adaptive.get("bands") or {}).get("p50") or []) if (adaptive and adaptive.get("available")) else []
    cons_p50 = list(ai_consensus.get("ensembleP50") or k_p50)

    # Historical context before cutoff (last 100 bars with MA50/MA200)
    h_closes = hist_df["close"].astype(float)
    hist_df["ma50"] = h_closes.rolling(50, min_periods=10).mean()
    hist_df["ma200"] = h_closes.rolling(200, min_periods=40).mean()
    h_tail = hist_df.tail(100).reset_index(drop=True)

    history_before = {
        "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in h_tail["date"]],
        "open": [_fmt_px(float(x), is_idx) for x in h_tail["open"]],
        "high": [_fmt_px(float(x), is_idx) for x in h_tail["high"]],
        "low": [_fmt_px(float(x), is_idx) for x in h_tail["low"]],
        "close": [_fmt_px(float(x), is_idx) for x in h_tail["close"]],
        "volume": [round(float(x), 0) for x in h_tail["volume"]],
        "ma50": [_fmt_px(float(x), is_idx) if pd.notna(x) else None for x in h_tail["ma50"]],
        "ma200": [_fmt_px(float(x), is_idx) if pd.notna(x) else None for x in h_tail["ma200"]],
    }

    actual_after = {
        "dates": actual_dates_str,
        "open": [_fmt_px(float(x), is_idx) for x in future_df["open"]],
        "high": [_fmt_px(float(x), is_idx) for x in future_df["high"]],
        "low": [_fmt_px(float(x), is_idx) for x in future_df["low"]],
        "close": [_fmt_px(float(x), is_idx) for x in future_df["close"]],
        "volume": [round(float(x), 0) for x in future_df["volume"]],
    }

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    return {
        "symbol": sym,
        "isIndex": is_idx,
        "requestedDate": req_str,
        "effectiveCutoffDate": effective_cutoff_str,
        "actualEndDate": evaluation["actualEndDate"],
        "minCutoffDate": min_cutoff_str,
        "maxCutoffDate": max_cutoff_str,
        "cutoffClose": cutoff_close,
        "predLen": p_len,
        "actualHorizon": evaluation["actualHorizon"],
        "lookbackUsed": kronos.get("lookbackUsed", lb),
        "elapsedMs": elapsed_ms,
        "structure": structure,
        "kronos": kronos,
        "chronos2": chronos2,
        "adaptive": adaptive,
        "aiConsensus": ai_consensus,
        "bestIndicator": best_ind,
        "evaluation": evaluation,
        "historyBefore": history_before,
        "actualAfter": actual_after,
        "forecastOverlay": {
            "dates": overlay_dates,
            "kronosP10": k_p10,
            "kronosP50": k_p50,
            "kronosP90": k_p90,
            "chronosP50": c_p50,
            "adaptiveP50": a_p50,
            "consensusP50": cons_p50,
        },
    }
