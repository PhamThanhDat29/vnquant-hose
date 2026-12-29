from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

from src.data_loader import VN_TZ, fetch_vn100_symbols, load_latest_ohlcv
from src.learning_ledger import (
    DEFAULT_LEDGER_DB,
    evaluate_matured_predictions,
    log_job_finish,
    log_job_start,
)

_SCHED_LOCK = threading.Lock()
_JOB_LOCK = threading.Lock()

_SCHED_STATE: dict[str, Any] = {
    "schedulerActive": False,
    "runningJob": None,
    "lastDailyDate": None,
    "lastRetrainWeek": None,
    "lastError": None,
    "dailySchedule": "15:35 (Thứ 2 – Thứ 6)",
    "weeklySchedule": "09:00 (Thứ 7 hàng tuần)",
}


def get_scheduler_status() -> dict[str, Any]:
    with _SCHED_LOCK:
        return dict(_SCHED_STATE)


def _refresh_all_vn100(cache_dir: Path | str) -> dict[str, Any]:
    symbols = fetch_vn100_symbols(cache_dir=cache_dir, force_refresh=False)
    refreshed = 0
    failed = 0
    try:
        load_latest_ohlcv("VNINDEX", cache_dir=cache_dir, force_refresh=True)
        refreshed += 1
    except Exception:
        failed += 1

    def _one(sym: str) -> bool:
        load_latest_ohlcv(sym, cache_dir=cache_dir, force_refresh=True)
        return True

    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_one, s) for s in symbols]
        for fut in as_completed(futs):
            try:
                if fut.result():
                    refreshed += 1
            except Exception:
                failed += 1
    return {"refreshedSymbols": refreshed, "failedSymbols": failed}


def _run_daily_cycle_sync(
    cache_dir: Path | str,
    on_cache_invalidate: Optional[Callable[[], None]] = None,
    db_path: Path | str = DEFAULT_LEDGER_DB,
) -> dict[str, Any]:
    with _JOB_LOCK:
        with _SCHED_LOCK:
            _SCHED_STATE["runningJob"] = "daily_eod_learning"
            _SCHED_STATE["lastError"] = None

        job_id = log_job_start("daily_eod_learning", db_path=db_path)
        try:
            ref_info = _refresh_all_vn100(cache_dir)
            eval_info = evaluate_matured_predictions(cache_dir=cache_dir, db_path=db_path)
            if on_cache_invalidate is not None:
                try:
                    on_cache_invalidate()
                except Exception:
                    pass
            summary = {**ref_info, **eval_info}
            log_job_finish(job_id, "success", summary, db_path=db_path)
            with _SCHED_LOCK:
                _SCHED_STATE["lastDailyDate"] = pd.Timestamp.now(tz=VN_TZ).strftime("%Y-%m-%d")
            return {"status": "success", "jobId": job_id, "summary": summary}
        except Exception as exc:
            err_msg = str(exc)
            log_job_finish(job_id, "failed", {"error": err_msg}, db_path=db_path)
            with _SCHED_LOCK:
                _SCHED_STATE["lastError"] = err_msg
            return {"status": "failed", "jobId": job_id, "error": err_msg}
        finally:
            with _SCHED_LOCK:
                _SCHED_STATE["runningJob"] = None


def _run_master_retrain_sync(
    cache_dir: Path | str,
    on_cache_invalidate: Optional[Callable[[], None]] = None,
    db_path: Path | str = DEFAULT_LEDGER_DB,
) -> dict[str, Any]:
    with _JOB_LOCK:
        with _SCHED_LOCK:
            _SCHED_STATE["runningJob"] = "weekly_master_retrain"
            _SCHED_STATE["lastError"] = None

        job_id = log_job_start("weekly_master_retrain", db_path=db_path)
        try:
            from train_master import train_and_evaluate

            metrics = train_and_evaluate(refresh=True)
            if on_cache_invalidate is not None:
                try:
                    on_cache_invalidate()
                except Exception:
                    pass
            oos = metrics.get("outOfSampleTest") or {}
            summary = {
                "universeSize": metrics.get("universeSize"),
                "testRange": metrics.get("testRange"),
                "oosRankIc": oos.get("rankIc"),
                "oosTop10Pct": oos.get("top10ReturnPct"),
            }
            log_job_finish(job_id, "success", summary, db_path=db_path)
            now_vn = pd.Timestamp.now(tz=VN_TZ)
            iso = now_vn.isocalendar()
            with _SCHED_LOCK:
                _SCHED_STATE["lastRetrainWeek"] = f"{iso.year}-W{iso.week:02d}"
            return {"status": "success", "jobId": job_id, "summary": summary}
        except Exception as exc:
            err_msg = str(exc)
            log_job_finish(job_id, "failed", {"error": err_msg}, db_path=db_path)
            with _SCHED_LOCK:
                _SCHED_STATE["lastError"] = err_msg
            return {"status": "failed", "jobId": job_id, "error": err_msg}
        finally:
            with _SCHED_LOCK:
                _SCHED_STATE["runningJob"] = None


def trigger_daily_learning_cycle(
    cache_dir: Path | str,
    on_cache_invalidate: Optional[Callable[[], None]] = None,
    *,
    background: bool = True,
    db_path: Path | str = DEFAULT_LEDGER_DB,
) -> dict[str, Any]:
    with _SCHED_LOCK:
        if _SCHED_STATE["runningJob"] is not None:
            return {"status": "already_running", "runningJob": _SCHED_STATE["runningJob"]}

    if not background:
        return _run_daily_cycle_sync(cache_dir, on_cache_invalidate=on_cache_invalidate, db_path=db_path)

    t = threading.Thread(
        target=_run_daily_cycle_sync,
        args=(cache_dir, on_cache_invalidate, db_path),
        daemon=True,
        name="vnquant-daily-learner",
    )
    t.start()
    return {"status": "started", "jobType": "daily_eod_learning"}


def trigger_master_retrain(
    cache_dir: Path | str,
    on_cache_invalidate: Optional[Callable[[], None]] = None,
    *,
    background: bool = True,
    db_path: Path | str = DEFAULT_LEDGER_DB,
) -> dict[str, Any]:
    with _SCHED_LOCK:
        if _SCHED_STATE["runningJob"] is not None:
            return {"status": "already_running", "runningJob": _SCHED_STATE["runningJob"]}

    if not background:
        return _run_master_retrain_sync(cache_dir, on_cache_invalidate=on_cache_invalidate, db_path=db_path)

    t = threading.Thread(
        target=_run_master_retrain_sync,
        args=(cache_dir, on_cache_invalidate, db_path),
        daemon=True,
        name="vnquant-master-retrain",
    )
    t.start()
    return {"status": "started", "jobType": "weekly_master_retrain"}


def start_auto_learner_scheduler(
    cache_dir: Path | str,
    on_cache_invalidate: Optional[Callable[[], None]] = None,
    db_path: Path | str = DEFAULT_LEDGER_DB,
) -> None:
    """Start singleton daemon thread for 15:35 Mon-Fri EOD learning & Sat 09:00 MASTER retrain."""
    with _SCHED_LOCK:
        if _SCHED_STATE["schedulerActive"]:
            return
        _SCHED_STATE["schedulerActive"] = True

    def _loop() -> None:
        while True:
            try:
                now_vn = pd.Timestamp.now(tz=VN_TZ)
                wd = now_vn.weekday()  # 0=Mon .. 4=Fri, 5=Sat, 6=Sun
                hhmm = now_vn.hour * 60 + now_vn.minute
                today_str = now_vn.strftime("%Y-%m-%d")
                iso = now_vn.isocalendar()
                week_str = f"{iso.year}-W{iso.week:02d}"

                with _SCHED_LOCK:
                    last_daily = _SCHED_STATE["lastDailyDate"]
                    last_week = _SCHED_STATE["lastRetrainWeek"]
                    busy = _SCHED_STATE["runningJob"] is not None

                if not busy:
                    # 1. Daily 15:35 Mon-Fri EOD refresh + ledger maturation check
                    if wd <= 4 and hhmm >= (15 * 60 + 35) and last_daily != today_str:
                        _run_daily_cycle_sync(cache_dir, on_cache_invalidate=on_cache_invalidate, db_path=db_path)
                    # 2. Weekly Saturday 09:00 rolling MASTER retrain
                    elif wd == 5 and hhmm >= (9 * 60) and last_week != week_str:
                        _run_master_retrain_sync(cache_dir, on_cache_invalidate=on_cache_invalidate, db_path=db_path)

                # 3. Periodic Auto-Trade Paper Bot check when enabled
                try:
                    from src.paper_trading import get_paper_portfolio_state, run_auto_trade_cycle

                    pt_state = get_paper_portfolio_state()
                    acfg = pt_state.get("autoConfig") or {}
                    if acfg.get("enabled"):
                        last_run = acfg.get("lastRunAt")
                        interval_s = int(acfg.get("intervalMinutes") or 5) * 60.0
                        due = True
                        if last_run:
                            elapsed = (now_vn.tz_localize(None) - pd.Timestamp(last_run)).total_seconds()
                            due = elapsed >= interval_s
                        if due:
                            run_auto_trade_cycle(cache_dir)
                except Exception:
                    pass
            except Exception as exc:
                with _SCHED_LOCK:
                    _SCHED_STATE["lastError"] = str(exc)

            time.sleep(60.0)

    t = threading.Thread(target=_loop, daemon=True, name="vnquant-auto-learner-scheduler")
    t.start()
