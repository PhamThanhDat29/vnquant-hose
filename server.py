from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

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
from src.optimizer import run_strategy_analysis
from src.pattern_analog import find_pattern_analogs
from src.recommender import recommend_top_stocks
from src.scanner import scan_watchlist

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
RECOMMENDATION_TTL_SECONDS = 900.0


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
        lookback_years = 1 if res_code == "D" else (3 if res_code == "W" else 10)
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

    try:
        result = run_backtest(
            df=df,
            strategy_key=req.strategy,
            params=req.params,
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


@app.post("/api/recommendations")
def api_recommendations(req: RecommendationRequest):
    horizon = (req.horizon or "short").strip().lower()
    if horizon not in {"short", "medium", "long"}:
        horizon = "short"
    top_k = max(1, min(10, int(req.top_k)))
    cache_key = (
        horizon,
        top_k,
        round(float(req.capital), 0),
        round(float(req.buy_fee_pct), 4),
        round(float(req.sell_fee_pct), 4),
        round(float(req.sell_tax_pct), 4),
        round(float(req.slippage_pct), 4),
    )

    now = time.monotonic()
    if not req.force_refresh and cache_key in RECOMMENDATION_CACHE:
        cached_ts, cached_payload = RECOMMENDATION_CACHE[cache_key]
        if now - cached_ts < RECOMMENDATION_TTL_SECONDS:
            return cached_payload

    cfg = BacktestConfig(
        initial_capital=req.capital,
        buy_fee_pct=req.buy_fee_pct,
        sell_fee_pct=req.sell_fee_pct,
        sell_tax_pct=req.sell_tax_pct,
        slippage_pct=req.slippage_pct,
    )
    try:
        payload = recommend_top_stocks(
            horizon=horizon,
            top_k=top_k,
            config=cfg,
            watchlist_path=WATCHLIST_PATH,
            cache_dir=CACHE_DIR,
            force_refresh=req.force_refresh,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi phân tích đề xuất cổ phiếu: {exc}") from exc

    RECOMMENDATION_CACHE[cache_key] = (now, payload)
    return payload
