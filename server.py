from __future__ import annotations

import datetime as dt
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.data_loader import (
    DEFAULT_VN100_UNIVERSE,
    VN_TZ,
    DataLoaderError,
    fetch_vn100_symbols,
    load_latest_ohlcv,
)
from src.growth_screener import (
    analyze_stock_structure,
    compute_rs_ratings,
    evaluate_market_regime,
    round_hose_tick,
)
from src.adaptive_forecaster import combine_three_ai_ensemble, forecast_adaptive_stock
from src.auto_learner import (
    get_scheduler_status,
    start_auto_learner_scheduler,
    trigger_daily_learning_cycle,
    trigger_master_retrain,
)
from src.chronos_engine import (
    forecast_chronos2_stock,
    get_chronos2_status,
)
from src.indicator_optimizer import optimize_best_indicator_for_stock
from src.kronos_engine import (
    forecast_single_stock,
    get_kronos_status,
    score_candidates_batch,
)
from src.reversal_signals import evaluate_reversal_convergence
from src.learning_ledger import (
    get_learned_model_weights,
    get_ledger_summary,
    record_prediction,
)
from src.market_sector_analysis import _OVERVIEW_CACHE, _OVERVIEW_LOCK, get_market_and_sectors_analysis
from src.master_model import get_master_status, predict_master_vn100_rankings
from src.offhours_research import fetch_global_and_vn_macro_tape, fetch_market_heatmap
from src.paper_sync import (
    fetch_peer_snapshot,
    get_cloud_sync_status,
    load_dotenv_if_present,
)
from src.paper_trading import (
    cancel_paper_order,
    export_paper_snapshot,
    fetch_vndirect_board,
    get_paper_portfolio_state,
    import_paper_snapshot,
    place_paper_order,
    reset_paper_account,
    run_auto_trade_cycle,
    run_offhours_research_cycle,
    start_auto_trade_daemon,
    sync_from_cloud_if_newer,
    update_auto_trade_config,
)

load_dotenv_if_present(Path(__file__).resolve().parent / ".env")
from src.replay_engine import run_historical_replay
from src.stock_fundamentals import (
    get_stock_fundamental_and_market_context,
    synthesize_buy_decision,
)
from src.watchlist_alerts import (
    evaluate_watchlist_with_signals,
    get_peer_comparison,
    scan_and_send_telegram_alerts,
    toggle_watchlist_symbol,
    update_watchlist_alert,
)

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_HTML = BASE_DIR / "frontend" / "index.html"
CACHE_DIR = BASE_DIR / "data_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="VNQuant AI — Cổ Phiếu Tăng Trưởng & Dự Báo Kronos OHLCV",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

LEADERS_CACHE_LOCK = threading.Lock()
LEADERS_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
LEADERS_TTL_SECONDS = 900.0
LEADERS_BG_REFRESHING: set[tuple[Any, ...]] = set()
LEADERS_DISK_CACHE = CACHE_DIR / "leaders_swr_cache.json"


def _load_leaders_disk_cache(cache_key: tuple[Any, ...]) -> Optional[dict[str, Any]]:
    try:
        if not LEADERS_DISK_CACHE.is_file():
            return None
        raw = json.loads(LEADERS_DISK_CACHE.read_text(encoding="utf-8"))
        k_str = "|".join(str(x) for x in cache_key)
        entry = raw.get(k_str)
        if isinstance(entry, dict) and isinstance(entry.get("payload"), dict):
            return entry["payload"]
    except Exception:
        return None
    return None


def _save_leaders_disk_cache(cache_key: tuple[Any, ...], payload: dict[str, Any]) -> None:
    try:
        raw: dict[str, Any] = {}
        if LEADERS_DISK_CACHE.is_file():
            try:
                raw = json.loads(LEADERS_DISK_CACHE.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raw = {}
            except Exception:
                raw = {}
        k_str = "|".join(str(x) for x in cache_key)
        raw[k_str] = {"savedAt": time.time(), "payload": payload}
        tmp = LEADERS_DISK_CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp), str(LEADERS_DISK_CACHE))
    except Exception:
        pass


def _invalidate_all_caches() -> None:
    with LEADERS_CACHE_LOCK:
        LEADERS_CACHE.clear()
    with _OVERVIEW_LOCK:
        _OVERVIEW_CACHE.clear()


@app.on_event("startup")
def _startup_auto_learner():
    start_auto_learner_scheduler(CACHE_DIR, on_cache_invalidate=_invalidate_all_caches)
    start_auto_trade_daemon(CACHE_DIR)


@app.get("/api/ping")
def api_ping():
    return {
        "ok": True,
        "ts": int(time.time()),
        "cloudLite": os.getenv("VNQUANT_CLOUD_LITE") == "1",
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "vnquant-ai",
        "kronos": get_kronos_status(),
        "chronos2": get_chronos2_status(),
        "master": get_master_status(),
        "adaptiveMl": {"available": True},
    }


@app.get("/")
def serve_index():
    if not FRONTEND_HTML.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(FRONTEND_HTML, headers={"Cache-Control": "no-store, max-age=0"})


@app.get("/manifest.json")
def serve_manifest():
    p = BASE_DIR / "frontend" / "manifest.json"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="manifest.json not found")
    return FileResponse(p, media_type="application/manifest+json")


@app.get("/icon.svg")
@app.get("/favicon.ico")
def serve_icon():
    p = BASE_DIR / "frontend" / "icon.svg"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="icon.svg not found")
    return FileResponse(p, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/symbols")
def api_symbols(force_refresh: bool = False):
    try:
        syms = fetch_vn100_symbols(cache_dir=CACHE_DIR, force_refresh=force_refresh)
    except Exception:
        syms = list(DEFAULT_VN100_UNIVERSE)
    return {"symbols": syms}


@app.get("/api/market-overview")
def api_market_overview(
    include_kronos: bool = True,
    model: str = "small",
    lookback: int = 90,
    force_refresh: bool = False,
):
    try:
        return get_market_and_sectors_analysis(
            cache_dir=CACHE_DIR,
            include_kronos=include_kronos,
            model_key=model,
            lookback=lookback,
            force_refresh=force_refresh,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi phân tích thị trường & ngành: {exc}") from exc


def _load_vn100_data(force_refresh: bool = False) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    symbols = fetch_vn100_symbols(cache_dir=CACHE_DIR, force_refresh=force_refresh)
    vnindex_df = load_latest_ohlcv("VNINDEX", cache_dir=CACHE_DIR, force_refresh=force_refresh)
    stock_dfs: dict[str, pd.DataFrame] = {}

    def _fetch_one(sym: str):
        return sym, load_latest_ohlcv(sym, cache_dir=CACHE_DIR, force_refresh=force_refresh)

    workers = 4 if os.getenv("VNQUANT_CLOUD_LITE") == "1" else 12
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_fetch_one, s) for s in symbols]
        for fut in as_completed(futs):
            try:
                sym, df = fut.result()
                if df is not None and len(df) >= 60:
                    stock_dfs[sym] = df
            except Exception:
                continue
    return vnindex_df, stock_dfs


@app.get("/api/leaders")
def api_leaders(
    top_k: int = 10,
    strict: bool = True,
    pred_len: int = 20,
    lookback: int = 90,
    model: str = "small",
    force_refresh: bool = False,
):
    m_key = (model or "small").strip().lower()
    if m_key not in {"small", "mini"}:
        m_key = "small"
    p_len = max(5, min(30, int(pred_len)))
    lb = max(40, min(256, int(lookback)))
    k_limit = max(1, min(20, int(top_k)))
    cache_key = (bool(strict), p_len, lb, m_key, k_limit)

    now = time.monotonic()
    stale_candidate: Optional[dict[str, Any]] = None
    with LEADERS_CACHE_LOCK:
        if not force_refresh and cache_key in LEADERS_CACHE:
            ts, cached = LEADERS_CACHE[cache_key]
            if (now - ts) < LEADERS_TTL_SECONDS:
                return cached
            stale_candidate = cached
    if not force_refresh and stale_candidate is None:
        stale_candidate = _load_leaders_disk_cache(cache_key)

    if not force_refresh and stale_candidate is not None:
        def _bg_revalidate():
            try:
                api_leaders(top_k=k_limit, strict=strict, pred_len=p_len, lookback=lb, model=m_key, force_refresh=True)
            except Exception:
                pass
            finally:
                with LEADERS_CACHE_LOCK:
                    LEADERS_BG_REFRESHING.discard(cache_key)

        with LEADERS_CACHE_LOCK:
            if cache_key not in LEADERS_BG_REFRESHING:
                LEADERS_BG_REFRESHING.add(cache_key)
                threading.Thread(target=_bg_revalidate, daemon=True).start()
        return {**stale_candidate, "stale": True}

    t0 = time.perf_counter()
    try:
        vnindex_df, stock_dfs = _load_vn100_data(force_refresh=force_refresh)
    except DataLoaderError as exc:
        raise HTTPException(status_code=502, detail=f"Lỗi tải dữ liệu VNDirect: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi quét VN100: {exc}") from exc

    regime = evaluate_market_regime(vnindex_df)
    rs_map = compute_rs_ratings(stock_dfs, vnindex_df)
    try:
        master_res = predict_master_vn100_rankings(stock_dfs, vnindex_df)
    except Exception:
        master_res = {"available": False, "rankings": {}, "metrics": {}}
    master_ranks = master_res.get("rankings") or {}

    analyzed: list[dict[str, Any]] = []
    for sym, df in stock_dfs.items():
        try:
            st = analyze_stock_structure(sym, df, vnindex_df=vnindex_df, rs_rating=rs_map.get(sym))
            if st["vcp"]["avgValue20dBn"] >= 5.0:
                m_info = master_ranks.get(sym)
                st["master"] = m_info
                st["_shortlistSort"] = (
                    0.55 * float(st["techScore"]) + 0.45 * float(m_info["masterScore"])
                    if m_info
                    else float(st["techScore"])
                )
                analyzed.append(st)
        except Exception:
            continue

    analyzed.sort(key=lambda x: (x["_shortlistSort"], x["techScore"], x["minerviniPassed"], x["rsRating"]), reverse=True)
    shortlist_size = 10 if os.getenv("VNQUANT_CLOUD_LITE") == "1" else 18
    shortlist = analyzed[:shortlist_size]
    for item in shortlist:
        item.pop("_shortlistSort", None)
    shortlist_dfs = {item["symbol"]: stock_dfs[item["symbol"]] for item in shortlist}

    kronos_scores = score_candidates_batch(
        shortlist_dfs,
        pred_len=p_len,
        n_samples=6,
        model_key=m_key,
        lookback=lb,
        vnindex_df=vnindex_df,
    )

    merged: list[dict[str, Any]] = []
    for item in shortlist:
        sym = item["symbol"]
        k_res = kronos_scores.get(sym) or {
            "expectedPct": 0.0,
            "probUpPct": 50.0,
            "medianPrice": item["lastClose"],
            "p10Pct": 0.0,
            "p90Pct": 0.0,
            "kronosScore": 50.0,
            "verdict": "ĐI NGANG",
        }
        try:
            rev_info = evaluate_reversal_convergence(shortlist_dfs[sym], is_index=False)
        except Exception:
            rev_info = {"direction": "neutral", "bullCount": 0, "bearCount": 0, "verdict": "CHƯA HỘI TỤ ĐỦ"}
        bull_c = int(rev_info.get("bullCount", 0))
        bear_c = int(rev_info.get("bearCount", 0))

        m_info = item.get("master")
        if m_info:
            base_score = 0.40 * float(item["techScore"]) + 0.35 * float(m_info["masterScore"]) + 0.25 * float(k_res["kronosScore"])
        else:
            base_score = 0.55 * float(item["techScore"]) + 0.45 * float(k_res["kronosScore"])

        # Align Tab 1 score with 7-criteria reversal convergence (reward bullish timing, penalize bearish/stalling)
        rev_adj = 0.0
        if bull_c >= 5:
            rev_adj += 6.0
        elif bull_c >= 3:
            rev_adj += 3.0
        elif bull_c == 0 and bear_c >= 1:
            rev_adj -= 4.0
        if bear_c >= 5:
            rev_adj -= 12.0
        elif bear_c >= 3:
            rev_adj -= 6.0

        final_score = round(max(0.0, min(100.0, base_score + rev_adj)), 1)
        qualified = bool(
            item["minerviniPassed"] >= 6
            and item["rsRating"] >= 70
            and float(k_res["expectedPct"]) > 1.5
            and float(k_res["probUpPct"]) >= 55.0
            and bear_c < 4
        )
        merged.append(
            {
                **item,
                "kronos": k_res,
                "reversal": {
                    "direction": rev_info.get("direction", "neutral"),
                    "bullCount": bull_c,
                    "bearCount": bear_c,
                    "verdict": rev_info.get("verdict", ""),
                },
                "finalScore": final_score,
                "qualified": qualified,
            }
        )

    merged.sort(key=lambda x: (x["qualified"], x["finalScore"], x["techScore"]), reverse=True)
    qualified_list = [m for m in merged if m["qualified"]]
    leaders = (qualified_list if strict else merged)[:k_limit]
    for idx, row in enumerate(leaders, start=1):
        row["rank"] = idx

    near_breakout = [m for m in merged if not m["qualified"]][:5]
    for idx, row in enumerate(near_breakout, start=1):
        row["rank"] = idx

    updated_at = pd.Timestamp.now(tz=VN_TZ).strftime("%H:%M:%S • %d/%m/%Y")
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    payload = {
        "updatedAt": updated_at,
        "elapsedMs": elapsed_ms,
        "modelKey": m_key,
        "predLen": p_len,
        "lookback": lb,
        "strict": bool(strict),
        "universeCount": len(stock_dfs),
        "liquidCount": len(analyzed),
        "shortlistCount": len(shortlist),
        "qualifiedCount": len(qualified_list),
        "marketRegime": regime,
        "kronosStatus": get_kronos_status(),
        "masterAvailable": bool(master_res.get("available")),
        "masterMetrics": master_res.get("metrics") or {},
        "leaders": leaders,
        "nearBreakout": near_breakout,
    }
    with LEADERS_CACHE_LOCK:
        LEADERS_CACHE[cache_key] = (time.monotonic(), payload)
    _save_leaders_disk_cache(cache_key, payload)
    return payload


@app.get("/api/analyze/{symbol}")
def api_analyze_symbol(
    symbol: str,
    pred_len: int = 20,
    samples: int = 12,
    lookback: int = 90,
    model: str = "small",
    force_refresh: bool = False,
):
    sym = symbol.strip().upper()
    if not sym:
        raise HTTPException(status_code=400, detail="Mã cổ phiếu không hợp lệ.")
    lb = max(40, min(256, int(lookback)))

    t0 = time.perf_counter()
    try:
        df = load_latest_ohlcv(sym, cache_dir=CACHE_DIR, force_refresh=force_refresh)
        vnindex_df = load_latest_ohlcv("VNINDEX", cache_dir=CACHE_DIR, force_refresh=False)
    except DataLoaderError as exc:
        raise HTTPException(status_code=502, detail=f"Lỗi tải dữ liệu VNDirect cho {sym}: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        structure = analyze_stock_structure(sym, df, vnindex_df=vnindex_df)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    plan = structure["plan"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_kronos = pool.submit(
            forecast_single_stock,
            df,
            pred_len=pred_len,
            n_samples=samples,
            model_key=model,
            lookback=lb,
            vnindex_df=vnindex_df,
            stop_loss=plan["stopLoss"],
            target_price=plan["target1"],
        )
        f_ctx = pool.submit(
            get_stock_fundamental_and_market_context,
            sym,
            vnindex_df=vnindex_df,
            force_refresh=force_refresh,
        )
        f_ad = pool.submit(
            forecast_adaptive_stock,
            df,
            vnindex_df=vnindex_df,
            pred_len=pred_len,
        )
        f_opt = pool.submit(
            optimize_best_indicator_for_stock,
            df,
            symbol=sym,
        )
        kronos = f_kronos.result()
        try:
            ctx = f_ctx.result()
        except Exception:
            ctx = {
                "profile": {"code": sym, "companyName": sym, "shortName": sym, "floor": "HOSE", "indexCode": "", "listedDate": ""},
                "fundamental": {"available": False, "faScore": 50.0, "faVerdict": "Chưa đủ dữ liệu BCTC", "valuationZone": "Chưa rõ", "valuationCode": "fair", "pros": [], "cons": []},
                "marketSector": {"marketSectorScore": 50.0, "marketVerdict": "Trung tính", "sector": {}, "market": {}, "foreign": {"available": False}, "pros": [], "cons": []},
                "news": [],
            }
        try:
            adaptive = f_ad.result()
        except Exception:
            adaptive = None
        try:
            best_indicator = f_opt.result()
        except Exception:
            best_indicator = {"available": False}

    foreign_hist = ((ctx.get("marketSector") or {}).get("foreign") or {}).get("history") or []
    try:
        chronos2 = forecast_chronos2_stock(
            df,
            vnindex_df=vnindex_df,
            foreign_rows=foreign_hist,
            pred_len=pred_len,
            lookback=lb,
        )
    except Exception:
        chronos2 = None

    try:
        learned_w = get_learned_model_weights(sym)
    except Exception:
        learned_w = None

    ai_consensus = combine_three_ai_ensemble(
        kronos, chronos2, adaptive, df=df, learned_weights=learned_w
    )
    try:
        record_prediction(
            sym,
            structure["latestDate"],
            float(structure["lastClose"]),
            int(kronos.get("predLen") or pred_len),
            kronos,
            chronos2,
            adaptive,
            ai_consensus,
        )
    except Exception:
        pass
    synth = synthesize_buy_decision(
        structure,
        kronos,
        ctx["fundamental"],
        ctx["marketSector"],
        ai_consensus=ai_consensus,
        best_indicator=best_indicator,
    )
    final_score = synth["finalScore"]
    decision = synth["decision"]
    decision_reason = synth["decisionReason"]
    guard = kronos.get("regimeGuard") or {}

    # Build clean 180-bar historical series with MA50/MA150/MA200 & VolMA50
    ordered = df.sort_values("date").reset_index(drop=True)
    closes = ordered["close"].astype(float)
    vols = ordered["volume"].astype(float)
    ordered["ma50"] = closes.rolling(50, min_periods=10).mean()
    ordered["ma150"] = closes.rolling(150, min_periods=30).mean()
    ordered["ma200"] = closes.rolling(200, min_periods=40).mean()
    ordered["volMa50"] = vols.rolling(50, min_periods=10).mean()

    hist_tail = ordered.tail(180).reset_index(drop=True)
    history = {
        "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in hist_tail["date"]],
        "open": [round_hose_tick(float(x)) for x in hist_tail["open"]],
        "high": [round_hose_tick(float(x)) for x in hist_tail["high"]],
        "low": [round_hose_tick(float(x)) for x in hist_tail["low"]],
        "close": [round_hose_tick(float(x)) for x in hist_tail["close"]],
        "volume": [round(float(x), 0) for x in hist_tail["volume"]],
        "ma50": [round_hose_tick(float(x)) if pd.notna(x) else None for x in hist_tail["ma50"]],
        "ma150": [round_hose_tick(float(x)) if pd.notna(x) else None for x in hist_tail["ma150"]],
        "ma200": [round_hose_tick(float(x)) if pd.notna(x) else None for x in hist_tail["ma200"]],
        "volMa50": [round(float(x), 0) if pd.notna(x) else None for x in hist_tail["volMa50"]],
    }

    cal = kronos.get("calibration") or {}
    cal_bullet = None
    if cal.get("applied"):
        cal_bullet = (
            f"Hiệu chuẩn Walk-Forward ({cal.get('folds', 0)} kỳ × {cal.get('evalHorizon', 10)}p): "
            f"Độ lệch gốc {cal.get('measuredBiasPct', 0):+.2f}% → đã bù {cal.get('appliedCorrectionPct', 0):+.2f}%, "
            f"MAE {cal.get('maePct', 0):.2f}%, đúng chiều {cal.get('directionHitPct', 0):.0f}%."
        )

    summary_bullets = [
        *structure["strengths"][:2],
        f"Kronos AI ({kronos['modelLabel']} • {kronos['nSamples']} kịch bản • Lookback {kronos['lookbackUsed']}p, T={kronos.get('temperature', 0.65)}): Trung vị {pred_len} phiên {kronos['expectedPctFinal']:+.2f}% (gốc {kronos.get('rawExpectedPctFinal', kronos['expectedPctFinal']):+.2f}%, dải {kronos['p10PctFinal']:+.1f}% đến {kronos['p90PctFinal']:+.1f}%), xác suất tăng {kronos['probUpPct']:.0f}%.",
        *([cal_bullet] if cal_bullet else []),
        *([guard["warning"]] if guard.get("warning") else []),
        f"Xác suất chạm Mục tiêu 1 ({plan['target1']:,.0f}đ) trước Cắt lỗ ({plan['stopLoss']:,.0f}đ): {kronos['winProbBeforeSl']:.0f}% (R:R = {plan['riskReward']:.2f}).",
        *structure["risks"][:2],
    ]

    mkt_ctx = ctx.get("marketSector") or {}
    reversal_signals = evaluate_reversal_convergence(
        df,
        is_index=False,
        valuation_info=ctx.get("fundamental") or {},
        breadth_info=mkt_ctx.get("breadth") if isinstance(mkt_ctx.get("breadth"), dict) else None,
        foreign_info=mkt_ctx.get("foreign") if isinstance(mkt_ctx.get("foreign"), dict) else None,
        sector_rrg=mkt_ctx.get("sectorRrg") if isinstance(mkt_ctx.get("sectorRrg"), dict) else None,
    )

    return {
        "symbol": sym,
        "updatedAt": pd.Timestamp.now(tz=VN_TZ).strftime("%H:%M:%S • %d/%m/%Y"),
        "elapsedMs": int(round((time.perf_counter() - t0) * 1000)),
        "finalScore": final_score,
        "decision": decision,
        "decisionReason": decision_reason,
        "pillars": synth["pillars"],
        "twoTrackAdvice": synth["twoTrackAdvice"],
        "buyReasons": synth["buyReasons"],
        "riskReasons": synth["riskReasons"],
        "summaryBullets": summary_bullets,
        "profile": ctx.get("profile") or {},
        "fundamental": ctx.get("fundamental") or {},
        "marketSector": mkt_ctx,
        "news": ctx.get("news") or [],
        "reversalSignals": reversal_signals,
        "structure": structure,
        "kronos": kronos,
        "chronos2": chronos2,
        "adaptive": adaptive,
        "aiConsensus": ai_consensus,
        "bestIndicator": best_indicator,
        "history": history,
    }


@app.get("/api/replay/{symbol}")
def api_replay_symbol(
    symbol: str,
    cutoff_date: Optional[str] = None,
    pred_len: int = 20,
    lookback: int = 90,
    samples: int = 12,
    model: str = "small",
    force_refresh: bool = False,
):
    sym = symbol.strip().upper()
    if not sym:
        raise HTTPException(status_code=400, detail="Mã cổ phiếu không hợp lệ.")

    try:
        df = load_latest_ohlcv(sym, cache_dir=CACHE_DIR, force_refresh=force_refresh)
        vnindex_df = load_latest_ohlcv("VNINDEX", cache_dir=CACHE_DIR, force_refresh=False)
    except DataLoaderError as exc:
        raise HTTPException(status_code=502, detail=f"Lỗi tải dữ liệu VNDirect cho {sym}: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        return run_historical_replay(
            sym,
            df,
            vnindex_df,
            cutoff_date=cutoff_date,
            pred_len=pred_len,
            lookback=lookback,
            samples=samples,
            model_key=model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/learning/status")
def api_learning_status(limit: int = 20):
    return {
        "scheduler": get_scheduler_status(),
        "ledger": get_ledger_summary(limit=max(5, min(100, int(limit)))),
    }


@app.post("/api/learning/run-daily")
def api_learning_run_daily():
    return trigger_daily_learning_cycle(
        CACHE_DIR,
        on_cache_invalidate=_invalidate_all_caches,
        background=True,
    )


@app.post("/api/learning/retrain-master")
def api_learning_retrain_master():
    return trigger_master_retrain(
        CACHE_DIR,
        on_cache_invalidate=_invalidate_all_caches,
        background=True,
    )


class PaperOrderReq(BaseModel):
    symbol: str
    side: str
    orderType: str = "LO"
    price: float = 0.0
    qty: int = 100


class PaperResetReq(BaseModel):
    initialCash: float = 500_000_000.0


class PaperAutoConfigReq(BaseModel):
    enabled: bool = True
    maxPosPct: float = 20.0
    maxPositions: int = 5
    stopLossPct: float = 7.0
    takeProfitPct: float = 15.0
    strategyMode: str = "best_indicator"
    marketGuard: bool = True
    enforceT25: bool = True
    watchlistCsv: str = "FPT,VCB,HPG,MWG,SSI,TCB,MBB,ACB,CTG,VCI"
    intervalMinutes: int = 5
    activeStartHour: int = 7
    activeEndHour: int = 19
    offhoursResearch: bool = True


@app.get("/api/paper/board")
def api_paper_board(
    basket: str = "VN30",
    symbols: str = "",
    force_refresh: bool = False,
):
    custom = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None
    try:
        return fetch_vndirect_board(
            basket=basket,
            custom_symbols=custom,
            force_refresh=force_refresh,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Lỗi tải bảng giá VNDirect: {exc}") from exc


@app.get("/api/paper/state")
def api_paper_state():
    return get_paper_portfolio_state()


@app.post("/api/paper/order")
def api_paper_order(req: PaperOrderReq):
    try:
        res = place_paper_order(
            req.symbol,
            req.side,
            req.orderType,
            req.price,
            req.qty,
        )
        return {"order": res, "state": get_paper_portfolio_state()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/paper/order/{order_id}/cancel")
def api_paper_cancel(order_id: int):
    try:
        res = cancel_paper_order(order_id)
        return {"cancelled": res, "state": get_paper_portfolio_state()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/paper/reset")
def api_paper_reset(req: PaperResetReq):
    return reset_paper_account(initial_cash=req.initialCash)


@app.post("/api/paper/auto/config")
def api_paper_auto_config(req: PaperAutoConfigReq):
    cfg = update_auto_trade_config(req.model_dump())
    return {"autoConfig": cfg, "state": get_paper_portfolio_state()}


@app.post("/api/paper/auto/run")
def api_paper_auto_run():
    return run_auto_trade_cycle(CACHE_DIR)


@app.post("/api/paper/research/run")
def api_paper_research_run():
    return run_offhours_research_cycle(CACHE_DIR)


@app.get("/api/macro-tape")
def api_macro_tape(force_refresh: bool = False):
    return fetch_global_and_vn_macro_tape(force_refresh=force_refresh)


@app.get("/api/market-heatmap")
def api_market_heatmap(force_refresh: bool = False):
    return fetch_market_heatmap(force_refresh=force_refresh)


class PaperSnapshotRestoreReq(BaseModel):
    snapshot: dict[str, Any]
    force: bool = False


class PaperPeerPullReq(BaseModel):
    sourceUrl: str
    force: bool = False


@app.get("/api/paper/snapshot")
def api_paper_snapshot():
    return export_paper_snapshot()


@app.post("/api/paper/snapshot/restore")
def api_paper_snapshot_restore(req: PaperSnapshotRestoreReq):
    try:
        return import_paper_snapshot(req.snapshot, force=req.force)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/paper/sync/pull-from-url")
def api_paper_sync_pull_from_url(req: PaperPeerPullReq):
    try:
        snap = fetch_peer_snapshot(req.sourceUrl)
        return import_paper_snapshot(snap, force=req.force)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Lỗi đồng bộ từ link nguồn: {exc}") from exc


@app.post("/api/paper/sync/cloud")
def api_paper_sync_cloud():
    res = sync_from_cloud_if_newer(force=True)
    return {
        "sync": res,
        "syncStatus": get_cloud_sync_status(),
        "state": get_paper_portfolio_state(skip_cloud_pull=True),
    }


class WatchlistToggleReq(BaseModel):
    symbol: str


class WatchlistAlertReq(BaseModel):
    symbol: str
    buyAlertPrice: float = 0.0
    slAlertPrice: float = 0.0
    note: str = ""


@app.get("/api/watchlist")
def api_get_watchlist():
    return evaluate_watchlist_with_signals(cache_dir=CACHE_DIR)


@app.post("/api/watchlist/toggle")
def api_toggle_watchlist(req: WatchlistToggleReq):
    try:
        res = toggle_watchlist_symbol(req.symbol)
        return {**res, "watchlist": evaluate_watchlist_with_signals(cache_dir=CACHE_DIR)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/watchlist/alert")
def api_update_watchlist_alert(req: WatchlistAlertReq):
    try:
        item = update_watchlist_alert(
            req.symbol,
            buy_alert_price=req.buyAlertPrice,
            sl_alert_price=req.slAlertPrice,
            note=req.note,
        )
        return {"item": item, "watchlist": evaluate_watchlist_with_signals(cache_dir=CACHE_DIR)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/watchlist/scan-telegram")
def api_scan_watchlist_telegram(force_notify: bool = True):
    return scan_and_send_telegram_alerts(cache_dir=CACHE_DIR, force_notify=force_notify)


@app.get("/api/peers/{symbol}")
def api_sector_peers(symbol: str):
    sym = symbol.strip().upper()
    if not sym:
        raise HTTPException(status_code=400, detail="Mã cổ phiếu không hợp lệ.")
    return get_peer_comparison(sym, cache_dir=CACHE_DIR)
