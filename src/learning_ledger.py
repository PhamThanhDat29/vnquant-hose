from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from src.data_loader import VN_TZ, load_latest_ohlcv

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER_DB = BASE_DIR / "data_cache" / "learning_ledger.sqlite3"

_LEDGER_LOCK = threading.Lock()


def _connect(db_path: Path | str = DEFAULT_LEDGER_DB) -> sqlite3.Connection:
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_ledger_db(db_path: Path | str = DEFAULT_LEDGER_DB) -> None:
    """Create SQLite tables for live prediction ledger and learning job history."""
    with _LEDGER_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    cutoff_date TEXT NOT NULL,
                    horizon INTEGER NOT NULL,
                    cutoff_close REAL NOT NULL,
                    kronos_pred_pct REAL,
                    chronos2_pred_pct REAL,
                    adaptive_pred_pct REAL,
                    ensemble_pred_pct REAL,
                    actual_close REAL,
                    actual_pct REAL,
                    evaluated_at TEXT,
                    UNIQUE(symbol, cutoff_date, horizon)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS learning_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_type TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    status TEXT NOT NULL,
                    summary_json TEXT
                )
                """
            )
            conn.commit()


def _now_str() -> str:
    return pd.Timestamp.now(tz=VN_TZ).strftime("%Y-%m-%d %H:%M:%S")


def record_prediction(
    symbol: str,
    cutoff_date: str,
    cutoff_close: float,
    horizon: int,
    kronos: Optional[dict[str, Any]],
    chronos2: Optional[dict[str, Any]],
    adaptive: Optional[dict[str, Any]],
    ai_consensus: Optional[dict[str, Any]],
    *,
    db_path: Path | str = DEFAULT_LEDGER_DB,
) -> None:
    """Record or update a point-in-time prediction snapshot for later maturation grading."""
    sym = symbol.strip().upper()
    c_date = str(cutoff_date or "")[:10]
    if not sym or not c_date or cutoff_close <= 0:
        return

    init_ledger_db(db_path)
    k_pct = float(kronos["expectedPctFinal"]) if (kronos and kronos.get("expectedPctFinal") is not None) else None
    c2_pct = float(chronos2["expectedPctFinal"]) if (chronos2 and chronos2.get("available") and chronos2.get("expectedPctFinal") is not None) else None
    ad_pct = float(adaptive["expectedPctFinal"]) if (adaptive and adaptive.get("available") and adaptive.get("expectedPctFinal") is not None) else None
    ens_pct = float(ai_consensus["consensusExpectedPct"]) if (ai_consensus and ai_consensus.get("consensusExpectedPct") is not None) else k_pct

    with _LEDGER_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    created_at, symbol, cutoff_date, horizon, cutoff_close,
                    kronos_pred_pct, chronos2_pred_pct, adaptive_pred_pct, ensemble_pred_pct
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, cutoff_date, horizon) DO UPDATE SET
                    created_at = excluded.created_at,
                    cutoff_close = excluded.cutoff_close,
                    kronos_pred_pct = excluded.kronos_pred_pct,
                    chronos2_pred_pct = excluded.chronos2_pred_pct,
                    adaptive_pred_pct = excluded.adaptive_pred_pct,
                    ensemble_pred_pct = excluded.ensemble_pred_pct
                WHERE actual_pct IS NULL
                """,
                (_now_str(), sym, c_date, int(horizon), float(cutoff_close), k_pct, c2_pct, ad_pct, ens_pct),
            )
            conn.commit()


def evaluate_matured_predictions(
    cache_dir: Path | str = BASE_DIR / "data_cache",
    *,
    db_path: Path | str = DEFAULT_LEDGER_DB,
    loader_fn: Optional[Callable[[str], pd.DataFrame]] = None,
) -> dict[str, int]:
    """Check pending predictions whose horizon has matured and record realized outcomes."""
    init_ledger_db(db_path)
    with _LEDGER_LOCK:
        with _connect(db_path) as conn:
            pending_rows = conn.execute(
                "SELECT id, symbol, cutoff_date, horizon, cutoff_close FROM predictions WHERE actual_pct IS NULL"
            ).fetchall()

    if not pending_rows:
        return {"checked": 0, "newlyEvaluated": 0, "pending": 0}

    df_cache: dict[str, pd.DataFrame] = {}
    updates: list[tuple[float, float, str, int]] = []
    eval_ts = _now_str()

    for row in pending_rows:
        sym = str(row["symbol"]).upper()
        if sym not in df_cache:
            try:
                if loader_fn is not None:
                    df_cache[sym] = loader_fn(sym)
                else:
                    df_cache[sym] = load_latest_ohlcv(sym, cache_dir=cache_dir, force_refresh=False)
            except Exception:
                df_cache[sym] = pd.DataFrame()

        df = df_cache[sym]
        if df.empty:
            continue

        d_strs = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d").to_list()
        cutoff_str = str(row["cutoff_date"])[:10]
        if cutoff_str not in d_strs:
            # Find latest trading day <= cutoff_date
            eligible = [i for i, d in enumerate(d_strs) if d <= cutoff_str]
            if not eligible:
                continue
            c_idx = eligible[-1]
        else:
            c_idx = d_strs.index(cutoff_str)

        target_idx = c_idx + int(row["horizon"])
        if target_idx < len(df):
            act_close = float(df["close"].iloc[target_idx])
            cut_close = float(row["cutoff_close"])
            if cut_close > 0:
                act_pct = round(((act_close / cut_close) - 1.0) * 100.0, 2)
                updates.append((round(act_close, 2), act_pct, eval_ts, int(row["id"])))

    if updates:
        with _LEDGER_LOCK:
            with _connect(db_path) as conn:
                conn.executemany(
                    "UPDATE predictions SET actual_close = ?, actual_pct = ?, evaluated_at = ? WHERE id = ?",
                    updates,
                )
                conn.commit()

    return {
        "checked": len(pending_rows),
        "newlyEvaluated": len(updates),
        "pending": len(pending_rows) - len(updates),
    }


def _calc_model_stats(rows: list[sqlite3.Row], col: str) -> dict[str, Any]:
    pairs = [(float(r[col]), float(r["actual_pct"])) for r in rows if r[col] is not None and r["actual_pct"] is not None]
    if not pairs:
        return {"sampleCount": 0, "maePct": None, "dirAccPct": None, "biasPct": None}
    preds = np.array([p[0] for p in pairs], dtype=float)
    actuals = np.array([p[1] for p in pairs], dtype=float)
    mae = round(float(np.mean(np.abs(preds - actuals))), 2)
    bias = round(float(np.mean(preds - actuals)), 2)
    dir_acc = round(float(np.mean((preds >= 0.0) == (actuals >= 0.0))) * 100.0, 1)
    return {"sampleCount": len(pairs), "maePct": mae, "dirAccPct": dir_acc, "biasPct": bias}


def get_learned_model_weights(
    symbol: Optional[str] = None,
    *,
    db_path: Path | str = DEFAULT_LEDGER_DB,
) -> dict[str, Any]:
    """Compute empirical inverse-MAE * direction-accuracy weights from matured predictions."""
    init_ledger_db(db_path)
    with _LEDGER_LOCK:
        with _connect(db_path) as conn:
            all_eval = conn.execute(
                "SELECT * FROM predictions WHERE actual_pct IS NOT NULL ORDER BY evaluated_at DESC LIMIT 500"
            ).fetchall()

    sym_u = symbol.strip().upper() if symbol else None
    sym_rows = [r for r in all_eval if str(r["symbol"]).upper() == sym_u] if sym_u else []

    if len(sym_rows) >= 5:
        use_rows = sym_rows
        scope = f"symbol:{sym_u}"
    elif len(all_eval) >= 5:
        use_rows = all_eval
        scope = "global"
    else:
        return {"applied": False, "sampleCount": len(all_eval), "scope": "insufficient"}

    raw_scores: dict[str, float] = {}
    for key, col in (("kronos", "kronos_pred_pct"), ("chronos2", "chronos2_pred_pct"), ("adaptive", "adaptive_pred_pct")):
        st = _calc_model_stats(use_rows, col)
        if st["sampleCount"] >= 3 and st["maePct"] is not None and st["dirAccPct"] is not None:
            inv_mae = 1.0 / max(1.0, float(st["maePct"]))
            acc_mult = max(0.25, float(st["dirAccPct"]) / 100.0)
            raw_scores[key] = inv_mae * acc_mult
        else:
            raw_scores[key] = 0.08  # neutral prior if one model lacks rows

    tot = sum(raw_scores.values()) or 1.0
    return {
        "applied": True,
        "sampleCount": len(use_rows),
        "scope": scope,
        "kronos": round(raw_scores["kronos"] / tot, 3),
        "chronos2": round(raw_scores["chronos2"] / tot, 3),
        "adaptive": round(raw_scores["adaptive"] / tot, 3),
    }


def log_job_start(job_type: str, *, db_path: Path | str = DEFAULT_LEDGER_DB) -> int:
    init_ledger_db(db_path)
    with _LEDGER_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute(
                "INSERT INTO learning_jobs (job_type, started_at, status) VALUES (?, ?, ?)",
                (job_type, _now_str(), "running"),
            )
            conn.commit()
            return int(cur.lastrowid)


def log_job_finish(
    job_id: int,
    status: str,
    summary: dict[str, Any],
    *,
    db_path: Path | str = DEFAULT_LEDGER_DB,
) -> None:
    init_ledger_db(db_path)
    with _LEDGER_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                "UPDATE learning_jobs SET finished_at = ?, status = ?, summary_json = ? WHERE id = ?",
                (_now_str(), status, json.dumps(summary, ensure_ascii=False), int(job_id)),
            )
            conn.commit()


def get_ledger_summary(
    limit: int = 20,
    *,
    db_path: Path | str = DEFAULT_LEDGER_DB,
) -> dict[str, Any]:
    """Return full ledger summary, per-model leaderboard, learned weights, and recent jobs."""
    init_ledger_db(db_path)
    with _LEDGER_LOCK:
        with _connect(db_path) as conn:
            total_logged = int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
            eval_rows = conn.execute(
                "SELECT * FROM predictions WHERE actual_pct IS NOT NULL ORDER BY evaluated_at DESC LIMIT 500"
            ).fetchall()
            recent_rows = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            job_rows = conn.execute(
                "SELECT * FROM learning_jobs ORDER BY id DESC LIMIT 10"
            ).fetchall()

    eval_cnt = len(eval_rows)
    leaderboard = []
    for label, col in (
        ("Kronos-small", "kronos_pred_pct"),
        ("Amazon Chronos-2", "chronos2_pred_pct"),
        ("Adaptive ML", "adaptive_pred_pct"),
        ("Tổng hợp 3 AI", "ensemble_pred_pct"),
    ):
        st = _calc_model_stats(eval_rows, col)
        leaderboard.append({"model": label, **st})

    recent_preds = [
        {
            "id": int(r["id"]),
            "createdAt": r["created_at"],
            "symbol": r["symbol"],
            "cutoffDate": r["cutoff_date"],
            "horizon": int(r["horizon"]),
            "cutoffClose": float(r["cutoff_close"]),
            "kronosPredPct": r["kronos_pred_pct"],
            "chronos2PredPct": r["chronos2_pred_pct"],
            "adaptivePredPct": r["adaptive_pred_pct"],
            "ensemblePredPct": r["ensemble_pred_pct"],
            "actualClose": r["actual_close"],
            "actualPct": r["actual_pct"],
            "evaluatedAt": r["evaluated_at"],
        }
        for r in recent_rows
    ]

    recent_jobs = []
    for j in job_rows:
        try:
            summ = json.loads(j["summary_json"]) if j["summary_json"] else {}
        except Exception:
            summ = {}
        recent_jobs.append(
            {
                "id": int(j["id"]),
                "jobType": j["job_type"],
                "startedAt": j["started_at"],
                "finishedAt": j["finished_at"],
                "status": j["status"],
                "summary": summ,
            }
        )

    return {
        "totalLogged": total_logged,
        "evaluatedCount": eval_cnt,
        "pendingCount": max(0, total_logged - eval_cnt),
        "modelLeaderboard": leaderboard,
        "learnedWeights": get_learned_model_weights(None, db_path=db_path),
        "recentPredictions": recent_preds,
        "recentJobs": recent_jobs,
    }
