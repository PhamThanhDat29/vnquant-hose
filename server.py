from __future__ import annotations

import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.ai_analyst import ai_env_status, generate_ai_macro_brief
from src.data_loader import (
    DataLoaderError,
    get_latest_date_str,
    is_index_symbol,
    load_csv,
    load_data,
    read_watchlist,
    resample_ohlcv,
)
from src.engine import BacktestConfig, run_backtest
from src.forecaster import get_trend_forecast_board
from src.market_monitor import get_realtime_market_monitor
from src.macro_market import (
    fetch_symbol_live_news,
    get_macro_market_snapshot,
    get_symbol_sector_info,
)
from src.optimizer import STRATEGY_LABELS, run_strategy_analysis
from src.pattern_analog import find_pattern_analogs
from src.recommender import recommend_top_stocks
from src.scanner import scan_watchlist
from src.strategies import get_strategy
from src.telegram_bot import generate_bot_reply, process_telegram_update
from src.telegram_notifier import (
    TelegramError,
    detect_latest_chat_id,
    format_recommendations_message,
    format_scanner_message,
    get_telegram_bot_profile,
    get_telegram_credentials,
    get_telegram_webhook_info,
    send_telegram_message,
    set_telegram_bot_commands,
    set_telegram_webhook,
    telegram_env_status,
)

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_HTML = BASE_DIR / "frontend" / "index.html"
WATCHLIST_PATH = BASE_DIR / "watchlist.txt"
CACHE_DIR = BASE_DIR / "data_cache"

app = FastAPI(title="VNQuant Backtest & Signal Scanner API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory store for uploaded offline CSV datasets keyed by csv_id
CSV_STORE: dict[str, dict[str, Any]] = {}

# In-memory TTL cache for optimized Top-5 stock recommendations
RECOMMENDATION_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
RECOMMENDATION_TTL_SECONDS = 1800.0
RECOMMENDATION_LOCK = threading.Lock()
RECOMMENDATION_JOBS: dict[str, dict[str, Any]] = {}
RECOMMENDATION_KEY_TO_JOB: dict[tuple[Any, ...], str] = {}


class BacktestRequest(BaseModel):
    symbol: str = "FPT"
    resolution: str = "D"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    strategy: str = "sma"
    params: dict[str, Any] = Field(default_factory=dict)
    capital: float = 100_000_000.0
    buy_fee_pct: float = 0.15
    sell_fee_pct: float = 0.15
    sell_tax_pct: float = 0.10
    slippage_pct: float = 0.00
    csv_id: Optional[str] = None
    force_refresh: bool = False
    auto_optimize: bool = False


class ScanRequest(BaseModel):
    strategy: str = "sma"
    params: dict[str, Any] = Field(default_factory=dict)
    resolution: str = "D"
    alloc_capital: float = 50_000_000.0
    capital: float = 100_000_000.0
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    buy_fee_pct: float = 0.15
    sell_fee_pct: float = 0.15
    sell_tax_pct: float = 0.10
    slippage_pct: float = 0.00
    force_refresh: bool = False


class RefreshRequest(BaseModel):
    symbol: str = "FPT"
    resolution: str = "D"


class PatternAnalogRequest(BaseModel):
    symbol: str = "FPT"
    resolution: str = "D"
    window: int = 20
    horizon: int = 20
    top_k: int = 8
    mode: str = "seasonal"
    seasonal_days: int = 45
    csv_id: Optional[str] = None


class AnalysisRequest(BaseModel):
    symbol: str = "FPT"
    resolution: str = "D"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    metric: str = "totalRet"
    strategy_filter: str = "all"
    min_trades: int = 1
    top_n: int = 15
    capital: float = 100_000_000.0
    buy_fee_pct: float = 0.15
    sell_fee_pct: float = 0.15
    sell_tax_pct: float = 0.10
    slippage_pct: float = 0.00
    csv_id: Optional[str] = None


class RecommendationRequest(BaseModel):
    horizon: str = "short"
    top_k: int = 5
    capital: float = 100_000_000.0
    buy_fee_pct: float = 0.15
    sell_fee_pct: float = 0.15
    sell_tax_pct: float = 0.10
    slippage_pct: float = 0.00
    force_refresh: bool = False


class TelegramDetectRequest(BaseModel):
    bot_token: Optional[str] = None


class TelegramWebhookSetupRequest(BaseModel):
    bot_token: Optional[str] = None
    public_url: Optional[str] = None


class TelegramTestRequest(BaseModel):
    bot_token: Optional[str] = None
    chat_id: Optional[str] = None


class AiAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=600)


class TelegramAlertRequest(BaseModel):
    mode: str = "recommendations"
    horizon: str = "short"
    strategy: str = "sma"
    params: dict[str, Any] = Field(default_factory=dict)
    resolution: str = "D"
    capital: float = 100_000_000.0
    alloc_capital: float = 50_000_000.0
    buy_fee_pct: float = 0.15
    sell_fee_pct: float = 0.15
    sell_tax_pct: float = 0.10
    slippage_pct: float = 0.00
    force_refresh: bool = False
    bot_token: Optional[str] = None
    chat_id: Optional[str] = None


def _resolve_date_window(
    df: pd.DataFrame, start_date: Optional[str], end_date: Optional[str], resolution: str = "D"
) -> tuple[str, str]:
    latest = get_latest_date_str(df)
    earliest = pd.Timestamp(df["date"].iloc[0]).strftime("%Y-%m-%d")
    resolved_end = end_date.strip() if end_date and end_date.strip() else latest
    if start_date and start_date.strip():
        resolved_start = start_date.strip()
    else:
        res_code = (resolution or "D").strip().upper()
        lookback_years = 5 if res_code in {"D", "W"} else 10
        lookback_date = (pd.Timestamp(resolved_end) - pd.DateOffset(years=lookback_years)).strftime("%Y-%m-%d")
        resolved_start = max(earliest, lookback_date)
    return resolved_start, resolved_end


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "vnquant"}


@app.get("/")
def serve_index():
    if not FRONTEND_HTML.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(
        FRONTEND_HTML,
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/api/watchlist")
def api_watchlist():
    return {"symbols": read_watchlist(WATCHLIST_PATH)}


@app.post("/api/backtest")
def api_backtest(req: BacktestRequest):
    sym = req.symbol.strip().upper() or "FPT"
    res_code = (req.resolution or "D").strip().upper()
    try:
        if req.csv_id:
            entry = CSV_STORE.get(req.csv_id)
            if not entry:
                raise HTTPException(status_code=404, detail="Dữ liệu CSV đã hết hạn, vui lòng tải lại.")
            df = resample_ohlcv(entry["df"], res_code)
            sym = entry.get("symbol", sym)
        else:
            df = load_data(
                symbol=sym,
                resolution=res_code,
                force_refresh=req.force_refresh,
                cache_dir=CACHE_DIR,
            )
    except DataLoaderError as exc:
        raise HTTPException(status_code=502, detail=f"Lỗi tải dữ liệu VNDirect: {exc}") from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    start_d, end_d = _resolve_date_window(df, req.start_date, req.end_date, resolution=res_code)
    cfg = BacktestConfig(
        initial_capital=req.capital,
        buy_fee_pct=req.buy_fee_pct,
        sell_fee_pct=req.sell_fee_pct,
        sell_tax_pct=req.sell_tax_pct,
        slippage_pct=req.slippage_pct,
        resolution=res_code,
    )

    used_strategy = req.strategy
    used_params = dict(req.params or {})
    used_strategy_name = STRATEGY_LABELS.get(used_strategy, used_strategy)
    used_params_label: Optional[str] = None
    auto_optimized = False
    evaluated_configs = 0

    if req.auto_optimize:
        try:
            analysis = run_strategy_analysis(
                df=df,
                symbol=sym,
                resolution=res_code,
                start_date=start_d,
                end_date=end_d,
                metric="totalRet",
                strategy_filter="all",
                min_trades=1,
                top_n=1,
                config=cfg,
            )
            best = analysis.get("best")
            if best and best.get("strategy"):
                used_strategy = best["strategy"]
                used_params = dict(best.get("params") or {})
                used_strategy_name = best.get("strategyName") or STRATEGY_LABELS.get(used_strategy, used_strategy)
                used_params_label = best.get("paramsLabel")
                evaluated_configs = int(analysis.get("evaluatedCount") or analysis.get("evaluatedConfigs") or 0)
                auto_optimized = True
        except Exception:
            pass

    try:
        result = run_backtest(
            df=df,
            strategy_key=used_strategy,
            params=used_params,
            start_date=start_d,
            end_date=end_d,
            config=cfg,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi chạy backtest: {exc}") from exc

    return {
        "symbol": sym,
        "resolution": res_code,
        "isIndex": is_index_symbol(sym),
        "latestDate": get_latest_date_str(df),
        "startDate": start_d,
        "endDate": end_d,
        "usedStrategy": used_strategy,
        "usedStrategyName": used_strategy_name,
        "usedParams": used_params,
        "usedParamsLabel": used_params_label,
        "autoOptimized": auto_optimized,
        "evaluatedConfigs": evaluated_configs,
        **result,
    }


@app.post("/api/scan")
def api_scan(req: ScanRequest):
    try:
        rows = scan_watchlist(
            strategy_key=req.strategy,
            params=req.params,
            alloc_capital=req.alloc_capital,
            capital=req.capital,
            start_date=req.start_date,
            end_date=req.end_date,
            buy_fee_pct=req.buy_fee_pct,
            sell_fee_pct=req.sell_fee_pct,
            sell_tax_pct=req.sell_tax_pct,
            slippage_pct=req.slippage_pct,
            watchlist_path=WATCHLIST_PATH,
            cache_dir=CACHE_DIR,
            force_refresh=req.force_refresh,
            resolution=req.resolution,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi quét watchlist: {exc}") from exc

    latest_dates = [r["date"] for r in rows if r.get("date")]
    latest_date = max(latest_dates) if latest_dates else ""
    return {
        "latestDate": latest_date,
        "rows": rows,
    }


@app.post("/api/refresh")
def api_refresh(req: RefreshRequest):
    sym = req.symbol.strip().upper() or "FPT"
    try:
        df = load_data(
            symbol=sym,
            resolution=req.resolution,
            force_refresh=True,
            cache_dir=CACHE_DIR,
        )
    except DataLoaderError as exc:
        raise HTTPException(status_code=502, detail=f"Không thể cập nhật từ VNDirect: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    RECOMMENDATION_CACHE.clear()
    return {
        "symbol": sym,
        "latestDate": get_latest_date_str(df),
        "rows": len(df),
        "latestClose": round(float(df["close"].iloc[-1]), 2),
    }


@app.post("/api/upload-csv")
async def api_upload_csv(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        df = load_csv(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    csv_id = uuid.uuid4().hex[:12]
    stem = Path(file.filename or "CUSTOM").stem.upper()[:12] or "CUSTOM"
    CSV_STORE[csv_id] = {"df": df, "filename": file.filename, "symbol": stem}

    start_d = pd.Timestamp(df["date"].iloc[0]).strftime("%Y-%m-%d")
    end_d = get_latest_date_str(df)
    return {
        "csv_id": csv_id,
        "filename": file.filename,
        "symbol": stem,
        "rows": len(df),
        "start_date": start_d,
        "end_date": end_d,
    }


@app.post("/api/pattern-analog")
def api_pattern_analog(req: PatternAnalogRequest):
    sym = req.symbol.strip().upper() or "FPT"
    res_code = (req.resolution or "D").strip().upper()
    try:
        if req.csv_id:
            entry = CSV_STORE.get(req.csv_id)
            if not entry:
                raise HTTPException(
                    status_code=404, detail="Dữ liệu CSV đã hết hạn, vui lòng tải lại."
                )
            df = resample_ohlcv(entry["df"], res_code)
            sym = entry.get("symbol", sym)
        else:
            df = load_data(symbol=sym, resolution=res_code, cache_dir=CACHE_DIR)
    except DataLoaderError as exc:
        raise HTTPException(status_code=502, detail=f"Lỗi tải dữ liệu VNDirect: {exc}") from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        res_data = find_pattern_analogs(
            df=df,
            window=req.window,
            horizon=req.horizon,
            top_k=req.top_k,
            mode=req.mode,
            seasonal_days=req.seasonal_days,
            symbol=sym,
        )
        res_data["resolution"] = res_code
        return res_data
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/analysis")
def api_analysis(req: AnalysisRequest):
    sym = req.symbol.strip().upper() or "FPT"
    res_code = (req.resolution or "D").strip().upper()
    try:
        if req.csv_id:
            entry = CSV_STORE.get(req.csv_id)
            if not entry:
                raise HTTPException(
                    status_code=404, detail="Dữ liệu CSV đã hết hạn, vui lòng tải lại."
                )
            df = resample_ohlcv(entry["df"], res_code)
            sym = entry.get("symbol", sym)
        else:
            df = load_data(symbol=sym, resolution=res_code, cache_dir=CACHE_DIR)
    except DataLoaderError as exc:
        raise HTTPException(status_code=502, detail=f"Lỗi tải dữ liệu VNDirect: {exc}") from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    start_d, end_d = _resolve_date_window(df, req.start_date, req.end_date, resolution=res_code)
    cfg = BacktestConfig(
        initial_capital=req.capital,
        buy_fee_pct=req.buy_fee_pct,
        sell_fee_pct=req.sell_fee_pct,
        sell_tax_pct=req.sell_tax_pct,
        slippage_pct=req.slippage_pct,
        resolution=res_code,
    )
    try:
        return run_strategy_analysis(
            df=df,
            symbol=sym,
            resolution=res_code,
            start_date=start_d,
            end_date=end_d,
            metric=req.metric,
            strategy_filter=req.strategy_filter,
            min_trades=req.min_trades,
            top_n=req.top_n,
            config=cfg,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _rec_cache_key(
    horizon: str,
    top_k: int,
    capital: float,
    buy_fee_pct: float,
    sell_fee_pct: float,
    sell_tax_pct: float,
    slippage_pct: float,
) -> tuple[Any, ...]:
    h_key = (horizon or "short").strip().lower()
    if h_key not in {"short", "medium", "long", "5y", "7y", "10y"}:
        h_key = "short"
    k = max(1, min(10, int(top_k)))
    return (
        h_key,
        k,
        round(float(capital), 0),
        round(float(buy_fee_pct), 4),
        round(float(sell_fee_pct), 4),
        round(float(sell_tax_pct), 4),
        round(float(slippage_pct), 4),
    )


def _get_or_compute_recommendations(
    *,
    horizon: str,
    top_k: int = 5,
    capital: float = 100_000_000.0,
    buy_fee_pct: float = 0.15,
    sell_fee_pct: float = 0.15,
    sell_tax_pct: float = 0.10,
    slippage_pct: float = 0.00,
    force_refresh: bool = False,
    progress_cb: Any = None,
) -> dict[str, Any]:
    cache_key = _rec_cache_key(
        horizon, top_k, capital, buy_fee_pct, sell_fee_pct, sell_tax_pct, slippage_pct
    )
    h_key, k = cache_key[0], cache_key[1]

    now = time.monotonic()
    with RECOMMENDATION_LOCK:
        if not force_refresh and cache_key in RECOMMENDATION_CACHE:
            cached_ts, cached_payload = RECOMMENDATION_CACHE[cache_key]
            if now - cached_ts < RECOMMENDATION_TTL_SECONDS:
                return cached_payload

    cfg = BacktestConfig(
        initial_capital=capital,
        buy_fee_pct=buy_fee_pct,
        sell_fee_pct=sell_fee_pct,
        sell_tax_pct=sell_tax_pct,
        slippage_pct=slippage_pct,
    )
    try:
        macro_snap = get_macro_market_snapshot(cache_dir=CACHE_DIR, force_refresh=force_refresh)
    except Exception:
        macro_snap = None

    payload = recommend_top_stocks(
        horizon=h_key,
        top_k=k,
        config=cfg,
        watchlist_path=WATCHLIST_PATH,
        cache_dir=CACHE_DIR,
        force_refresh=force_refresh,
        progress_cb=progress_cb,
        macro_snapshot=macro_snap,
    )
    with RECOMMENDATION_LOCK:
        RECOMMENDATION_CACHE[cache_key] = (time.monotonic(), payload)
    return payload


@app.get("/api/macro-market")
def api_macro_market(force_refresh: bool = False):
    try:
        snap = get_macro_market_snapshot(cache_dir=CACHE_DIR, force_refresh=force_refresh)
        return {
            **snap,
            "aiBrief": generate_ai_macro_brief(snap, env_path=BASE_DIR / ".env"),
            "aiStatus": ai_env_status(env_path=BASE_DIR / ".env"),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tải dữ liệu vĩ mô & thị trường: {exc}") from exc


@app.get("/api/symbol-intel/{symbol}")
def api_symbol_intel(symbol: str):
    sym = (symbol or "").strip().upper()
    if not sym:
        raise HTTPException(status_code=400, detail="Thiếu mã cổ phiếu.")
    try:
        snap = get_macro_market_snapshot(cache_dir=CACHE_DIR, force_refresh=False)
        sec = get_symbol_sector_info(sym)
        sectors = snap.get("globalSectors") or {}
        macro = snap.get("macro") or {}
        peer_etf = sectors.get(sec["globalPeerKey"]) or macro.get(sec["globalPeerKey"])
        sym_rt = ((snap.get("market") or {}).get("perSymbol") or {}).get(sym)
        news_items = fetch_symbol_live_news(sym, limit=5)
        return {
            "symbol": sym,
            "sector": sec,
            "globalPeerEtf": peer_etf,
            "realtime": sym_rt,
            "news": news_items,
            "regime": snap.get("regime"),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tải thông tin ngành & tin tức mã {sym}: {exc}") from exc


@app.get("/api/ai/status")
def api_ai_status():
    return ai_env_status(env_path=BASE_DIR / ".env")


@app.get("/api/trend-forecast")
def api_trend_forecast(
    scope: str = "vn30",
    custom_symbols: str = "",
    force_refresh: bool = False,
):
    custom_list = [s.strip().upper() for s in (custom_symbols or "").replace(";", ",").split(",") if s.strip()]
    try:
        return get_trend_forecast_board(
            scope=scope,
            custom_symbols=custom_list,
            cache_dir=CACHE_DIR,
            watchlist_path=WATCHLIST_PATH,
            force_refresh=force_refresh,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tải bảng dự đoán xu hướng: {exc}") from exc


@app.get("/api/market-monitor")
def api_market_monitor(
    index: str = "VNINDEX",
    resolution: str = "D",
    force_refresh: bool = False,
):
    try:
        return get_realtime_market_monitor(
            index_key=index,
            resolution=resolution,
            cache_dir=CACHE_DIR,
            force_refresh=force_refresh,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tải dữ liệu thị trường realtime: {exc}") from exc


@app.post("/api/ai/ask")
def api_ai_ask(req: AiAskRequest):
    try:
        ans_html = generate_bot_reply(
            req.question,
            get_recommendations_fn=lambda h: _get_or_compute_recommendations(horizon=h, top_k=5),
            get_macro_fn=lambda: get_macro_market_snapshot(cache_dir=CACHE_DIR),
            cache_dir=CACHE_DIR,
            watchlist_path=WATCHLIST_PATH,
            app_url=_resolve_public_url(),
            env_path=BASE_DIR / ".env",
        )
        return {
            "question": req.question,
            "answerHtml": ans_html,
            "aiStatus": ai_env_status(env_path=BASE_DIR / ".env"),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý câu hỏi phân tích: {exc}") from exc


@app.post("/api/recommendations")
def api_recommendations(req: RecommendationRequest):
    try:
        return _get_or_compute_recommendations(
            horizon=req.horizon,
            top_k=req.top_k,
            capital=req.capital,
            buy_fee_pct=req.buy_fee_pct,
            sell_fee_pct=req.sell_fee_pct,
            sell_tax_pct=req.sell_tax_pct,
            slippage_pct=req.slippage_pct,
            force_refresh=req.force_refresh,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi phân tích đề xuất cổ phiếu: {exc}") from exc


def _run_recommendation_job(job_id: str, cache_key: tuple[Any, ...], req: RecommendationRequest) -> None:
    def _on_progress(prog: dict[str, Any]) -> None:
        with RECOMMENDATION_LOCK:
            job = RECOMMENDATION_JOBS.get(job_id)
            if job and job["status"] == "running":
                job["progress"] = prog

    try:
        payload = _get_or_compute_recommendations(
            horizon=req.horizon,
            top_k=req.top_k,
            capital=req.capital,
            buy_fee_pct=req.buy_fee_pct,
            sell_fee_pct=req.sell_fee_pct,
            sell_tax_pct=req.sell_tax_pct,
            slippage_pct=req.slippage_pct,
            force_refresh=req.force_refresh,
            progress_cb=_on_progress,
        )
        with RECOMMENDATION_LOCK:
            job = RECOMMENDATION_JOBS.get(job_id)
            if job:
                job["status"] = "done"
                job["data"] = payload
                job["progress"] = {
                    "phase": "done",
                    "done": payload.get("universeCount", 100),
                    "total": payload.get("universeCount", 100),
                    "pct": 100,
                    "message": f"Hoàn tất phân tích {payload.get('universeCount', 100)} mã VN100!",
                }
            if RECOMMENDATION_KEY_TO_JOB.get(cache_key) == job_id:
                RECOMMENDATION_KEY_TO_JOB.pop(cache_key, None)
    except Exception as exc:
        with RECOMMENDATION_LOCK:
            job = RECOMMENDATION_JOBS.get(job_id)
            if job:
                job["status"] = "error"
                job["error"] = str(exc)
            if RECOMMENDATION_KEY_TO_JOB.get(cache_key) == job_id:
                RECOMMENDATION_KEY_TO_JOB.pop(cache_key, None)


@app.post("/api/recommendations/start")
def api_recommendations_start(req: RecommendationRequest):
    cache_key = _rec_cache_key(
        req.horizon,
        req.top_k,
        req.capital,
        req.buy_fee_pct,
        req.sell_fee_pct,
        req.sell_tax_pct,
        req.slippage_pct,
    )
    now = time.monotonic()

    with RECOMMENDATION_LOCK:
        if not req.force_refresh and cache_key in RECOMMENDATION_CACHE:
            cached_ts, cached_payload = RECOMMENDATION_CACHE[cache_key]
            if now - cached_ts < RECOMMENDATION_TTL_SECONDS:
                return {
                    "status": "done",
                    "jobId": "cached",
                    "progress": {"phase": "done", "done": 100, "total": 100, "pct": 100, "message": "Đã tải từ bộ nhớ đệm"},
                    "data": cached_payload,
                }

        existing_id = RECOMMENDATION_KEY_TO_JOB.get(cache_key)
        if existing_id and existing_id in RECOMMENDATION_JOBS and not req.force_refresh:
            existing_job = RECOMMENDATION_JOBS[existing_id]
            if existing_job["status"] == "running":
                return {
                    "status": "running",
                    "jobId": existing_id,
                    "progress": existing_job["progress"],
                }

        # Prune oldest completed jobs to bound memory
        if len(RECOMMENDATION_JOBS) >= 20:
            finished_ids = [jid for jid, j in RECOMMENDATION_JOBS.items() if j["status"] != "running"]
            for jid in finished_ids[:10]:
                RECOMMENDATION_JOBS.pop(jid, None)

        job_id = uuid.uuid4().hex[:12]
        init_prog = {
            "phase": "starting",
            "done": 0,
            "total": 100,
            "pct": 2,
            "message": "Đang khởi tạo quét 100 mã rổ VN100...",
        }
        RECOMMENDATION_JOBS[job_id] = {
            "status": "running",
            "progress": init_prog,
            "data": None,
            "error": None,
        }
        RECOMMENDATION_KEY_TO_JOB[cache_key] = job_id

    t = threading.Thread(
        target=_run_recommendation_job,
        args=(job_id, cache_key, req),
        daemon=True,
    )
    t.start()
    return {"status": "running", "jobId": job_id, "progress": init_prog}


@app.get("/api/recommendations/job/{job_id}")
def api_recommendations_job(job_id: str):
    with RECOMMENDATION_LOCK:
        job = RECOMMENDATION_JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ phân tích VN100.")
        return {
            "status": job["status"],
            "jobId": job_id,
            "progress": job["progress"],
            "data": job.get("data"),
            "error": job.get("error"),
        }


@app.get("/api/telegram/status")
def api_telegram_status():
    return telegram_env_status(env_path=BASE_DIR / ".env")


@app.post("/api/telegram/detect-chat-id")
def api_telegram_detect_chat_id(req: TelegramDetectRequest):
    try:
        return detect_latest_chat_id(bot_token=req.bot_token)
    except TelegramError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/telegram/test")
def api_telegram_test(req: TelegramTestRequest):
    sample_msg = (
        "<b>✅ Kết nối VNQuant Telegram Bot thành công!</b>\n"
        "Bạn sẽ nhận được cảnh báo tín hiệu 🟢 MUA / 🔴 BÁN và Top 5 cổ phiếu tối ưu hóa "
        "(kèm % NAV, vùng giá mua &amp; cắt lỗ -7%) trực tiếp tại đây."
    )
    try:
        return send_telegram_message(sample_msg, bot_token=req.bot_token, chat_id=req.chat_id)
    except TelegramError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/telegram/send-alert")
def api_telegram_send_alert(req: TelegramAlertRequest):
    mode = (req.mode or "recommendations").strip().lower()
    if mode not in {"recommendations", "scanner", "all"}:
        mode = "recommendations"

    parts: list[str] = []
    try:
        if mode in {"recommendations", "all"}:
            horizons = ["short", "medium", "long"] if req.horizon == "all" else [req.horizon]
            payloads = [
                _get_or_compute_recommendations(
                    horizon=h,
                    top_k=5,
                    capital=req.capital,
                    buy_fee_pct=req.buy_fee_pct,
                    sell_fee_pct=req.sell_fee_pct,
                    sell_tax_pct=req.sell_tax_pct,
                    slippage_pct=req.slippage_pct,
                    force_refresh=(req.force_refresh and idx == 0),
                )
                for idx, h in enumerate(horizons)
            ]
            parts.append(format_recommendations_message(payloads))

        if mode in {"scanner", "all"}:
            strat = get_strategy(req.strategy, req.params)
            rows = scan_watchlist(
                strategy_key=req.strategy,
                params=req.params,
                alloc_capital=req.alloc_capital,
                capital=req.capital,
                buy_fee_pct=req.buy_fee_pct,
                sell_fee_pct=req.sell_fee_pct,
                sell_tax_pct=req.sell_tax_pct,
                slippage_pct=req.slippage_pct,
                watchlist_path=WATCHLIST_PATH,
                cache_dir=CACHE_DIR,
                force_refresh=(req.force_refresh and mode == "scanner"),
                resolution=req.resolution,
            )
            parts.append(
                format_scanner_message(
                    rows=rows,
                    strategy_name=strat.name,
                    resolution=req.resolution,
                )
            )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tạo báo cáo Telegram: {exc}") from exc

    total_sent = 0
    last_chat_id = ""
    try:
        for body in parts:
            res = send_telegram_message(body, bot_token=req.bot_token, chat_id=req.chat_id)
            total_sent += int(res.get("messagesSent", 1))
            last_chat_id = str(res.get("chatId", ""))
    except TelegramError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    full_preview = "\n\n".join(parts)
    return {
        "ok": True,
        "messagesSent": total_sent,
        "chatId": last_chat_id,
        "preview": full_preview[:600],
    }


def _resolve_public_url(explicit: Optional[str] = None) -> str:
    url = (
        (explicit or "").strip()
        or os.environ.get("RENDER_EXTERNAL_URL", "").strip()
        or os.environ.get("APP_PUBLIC_URL", "").strip()
        or "https://vnquant-hose.onrender.com"
    )
    return url.rstrip("/")


@app.post("/api/telegram/webhook")
async def api_telegram_webhook(request: Request):
    secret_env = os.environ.get("TELEGRAM_WEBHOOK_SECRET", "").strip()
    if secret_env:
        header_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if header_secret != secret_env:
            raise HTTPException(status_code=403, detail="Invalid webhook secret")

    try:
        update = await request.json()
    except Exception:
        return {"ok": True}

    app_url = _resolve_public_url()
    try:
        bot_profile = get_telegram_bot_profile()
    except Exception:
        bot_profile = {}
    threading.Thread(
        target=process_telegram_update,
        kwargs={
            "update": update,
            "get_recommendations_fn": lambda h: _get_or_compute_recommendations(horizon=h, top_k=5),
            "get_macro_fn": lambda: get_macro_market_snapshot(cache_dir=CACHE_DIR),
            "cache_dir": CACHE_DIR,
            "watchlist_path": WATCHLIST_PATH,
            "app_url": app_url,
            "bot_username": bot_profile.get("username") or None,
            "bot_id": bot_profile.get("id") or None,
        },
        daemon=True,
    ).start()
    return {"ok": True}


@app.post("/api/telegram/setup-webhook")
def api_telegram_setup_webhook(req: TelegramWebhookSetupRequest):
    public_url = _resolve_public_url(req.public_url)
    webhook_url = f"{public_url}/api/telegram/webhook"
    secret = os.environ.get("TELEGRAM_WEBHOOK_SECRET", "").strip() or None
    try:
        wh = set_telegram_webhook(webhook_url, bot_token=req.bot_token, secret_token=secret)
        cmds = set_telegram_bot_commands(bot_token=req.bot_token)
        return {
            "ok": True,
            "webhookUrl": wh["webhookUrl"],
            "commandsRegistered": True,
            "commandsCount": cmds["commandsCount"],
        }
    except TelegramError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/telegram/webhook-info")
def api_telegram_webhook_info():
    try:
        return get_telegram_webhook_info()
    except TelegramError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.on_event("startup")
def _auto_register_telegram_webhook_on_startup():
    pub = (
        os.environ.get("RENDER_EXTERNAL_URL", "").strip()
        or os.environ.get("APP_PUBLIC_URL", "").strip()
    )
    tok, _ = get_telegram_credentials(env_path=BASE_DIR / ".env")
    if pub and tok and pub.startswith("https://"):
        def _bg():
            try:
                secret = os.environ.get("TELEGRAM_WEBHOOK_SECRET", "").strip() or None
                set_telegram_webhook(f"{pub.rstrip('/')}/api/telegram/webhook", bot_token=tok, secret_token=secret)
                set_telegram_bot_commands(bot_token=tok)
            except Exception:
                pass
        threading.Thread(target=_bg, daemon=True).start()
