from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data_loader import fetch_vn100_symbols, load_latest_ohlcv
from src.master_model import (
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    HORIZON,
    NUM_MARKET_FEATURES,
    NUM_STOCK_FEATURES,
    SEQ_LEN,
    MasterStockTransformer,
    _pearson_corr_torch,
    _pearson_ic,
    _spearman_rank_ic,
    build_master_panel,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_all_vn100(cache_dir: Path, refresh: bool = True) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    symbols = fetch_vn100_symbols(cache_dir=cache_dir, force_refresh=False)
    vnindex_df = load_latest_ohlcv("VNINDEX", cache_dir=cache_dir, force_refresh=refresh)
    stock_dfs: dict[str, pd.DataFrame] = {}

    def _one(sym: str):
        return sym, load_latest_ohlcv(sym, cache_dir=cache_dir, force_refresh=refresh)

    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_one, s) for s in symbols]
        for fut in as_completed(futs):
            try:
                sym, df = fut.result()
                if df is not None and len(df) >= 200:
                    stock_dfs[sym] = df
            except Exception:
                continue
    return vnindex_df, stock_dfs


def _build_day_indices(panel: dict[str, Any], start_date: str, end_date: str) -> list[int]:
    dates = panel["dates"]
    valid_mask = panel["valid_mask"]
    y_z = panel["Y_z"]
    out: list[int] = []
    t_start = pd.Timestamp(start_date)
    t_end = pd.Timestamp(end_date)
    for t in range(SEQ_LEN, len(dates) - HORIZON):
        d = pd.Timestamp(dates[t])
        if d < t_start or d > t_end:
            continue
        ok = np.all(valid_mask[t - SEQ_LEN + 1 : t + 1], axis=0) & np.isfinite(y_z[t])
        if int(ok.sum()) >= 25:
            out.append(t)
    return out


def _eval_split(
    model: MasterStockTransformer,
    panel: dict[str, Any],
    day_indices: list[int],
    device: str,
) -> dict[str, Any]:
    model.eval()
    ics: list[float] = []
    rank_ics: list[float] = []
    day_preds: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    with torch.no_grad():
        for t in day_indices:
            ok = np.all(panel["valid_mask"][t - SEQ_LEN + 1 : t + 1], axis=0) & np.isfinite(panel["Y_z"][t])
            idx = np.where(ok)[0]
            if len(idx) < 20:
                continue
            x_seq = np.transpose(panel["X_norm"][t - SEQ_LEN + 1 : t + 1, idx, :], (1, 0, 2))
            m_vec = panel["M_mat"][t]
            preds = model(torch.from_numpy(x_seq).to(device), torch.from_numpy(m_vec).to(device)).cpu().numpy()
            y_raw = panel["Y_raw"][t, idx]
            ics.append(_pearson_ic(preds, y_raw))
            rank_ics.append(_spearman_rank_ic(preds, y_raw))
            day_preds[t] = (idx, preds)

    mean_ic = float(np.mean(ics)) if ics else 0.0
    std_ic = float(np.std(ics)) if ics else 1.0
    mean_ric = float(np.mean(rank_ics)) if rank_ics else 0.0
    std_ric = float(np.std(rank_ics)) if rank_ics else 1.0

    # Non-overlapping 10-day rebalanced Top-10 Long-Only backtest (0.25% round-trip fee+tax)
    fee = 0.0025
    top10_eq = 1.0
    ew_eq = 1.0
    vni_eq = 1.0
    rebal_days = [t for i, t in enumerate(day_indices) if i % HORIZON == 0]
    wins = 0
    periods = 0
    for t in rebal_days:
        if t not in day_preds:
            continue
        idx, preds = day_preds[t]
        order = np.argsort(-preds)
        top_idx = idx[order[:10]]
        top_rets = panel["Y_raw"][t, top_idx]
        all_rets = panel["Y_raw"][t, idx]
        p_top = float(np.nanmean(top_rets)) - fee
        p_ew = float(np.nanmean(all_rets)) - fee
        v0 = panel["vni_close"][t]
        v1 = panel["vni_close"][min(len(panel["vni_close"]) - 1, t + HORIZON)]
        p_vni = ((v1 / v0) - 1.0) if v0 > 0 else 0.0

        top10_eq *= 1.0 + p_top
        ew_eq *= 1.0 + p_ew
        vni_eq *= 1.0 + p_vni
        if p_top > p_ew:
            wins += 1
        periods += 1

    return {
        "days": len(ics),
        "ic": round(mean_ic, 4),
        "icir": round(mean_ic / (std_ic + 1e-9), 3),
        "rankIc": round(mean_ric, 4),
        "rankIcir": round(mean_ric / (std_ric + 1e-9), 3),
        "top10ReturnPct": round((top10_eq - 1.0) * 100.0, 2),
        "vn100EqualWeightPct": round((ew_eq - 1.0) * 100.0, 2),
        "vnindexReturnPct": round((vni_eq - 1.0) * 100.0, 2),
        "excessVsVnindexPct": round(((top10_eq - vni_eq) * 100.0), 2),
        "winRateVsEwPct": round((wins / max(1, periods)) * 100.0, 1),
        "rebalancePeriods": periods,
    }


def train_and_evaluate(refresh: bool = True) -> dict[str, Any]:
    set_seed(42)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[MASTER] Using device: {device}")

    cache_dir = Path("data_cache")
    print("[MASTER] Refreshing VN100 + VNINDEX daily OHLCV...")
    vnindex_df, stock_dfs = load_all_vn100(cache_dir, refresh=refresh)
    latest_dt = pd.Timestamp(vnindex_df["date"].iloc[-1]).tz_localize(None).normalize()
    print(f"[MASTER] Loaded {len(stock_dfs)} VN100 stocks, VNINDEX {len(vnindex_df)} rows up to {latest_dt.strftime('%Y-%m-%d')}")

    # Dynamic rolling splits relative to latest available trading date
    test_end = latest_dt - pd.Timedelta(days=15)
    test_start = test_end - pd.Timedelta(days=365)
    val_end = test_start - pd.Timedelta(days=1)
    val_start = val_end - pd.Timedelta(days=270)
    train_end = val_start - pd.Timedelta(days=1)
    train_start = train_end - pd.Timedelta(days=5 * 365)

    train_range_str = f"{train_start.strftime('%Y-%m-%d')} -> {train_end.strftime('%Y-%m-%d')}"
    val_range_str = f"{val_start.strftime('%Y-%m-%d')} -> {val_end.strftime('%Y-%m-%d')}"
    test_range_str = f"{test_start.strftime('%Y-%m-%d')} -> {test_end.strftime('%Y-%m-%d')}"

    panel = build_master_panel(stock_dfs, vnindex_df, horizon=HORIZON)
    train_days = _build_day_indices(panel, train_start.strftime("%Y-%m-%d"), train_end.strftime("%Y-%m-%d"))
    val_days = _build_day_indices(panel, val_start.strftime("%Y-%m-%d"), val_end.strftime("%Y-%m-%d"))
    test_days = _build_day_indices(panel, test_start.strftime("%Y-%m-%d"), test_end.strftime("%Y-%m-%d"))
    print(f"[MASTER] Rolling Splits -> Train: {len(train_days)}d | Val: {len(val_days)}d | Test (OOS): {len(test_days)}d")

    cfg = {
        "num_features": NUM_STOCK_FEATURES,
        "num_market": NUM_MARKET_FEATURES,
        "seq_len": SEQ_LEN,
        "d_model": 96,
        "nhead": 4,
        "dropout": 0.2,
    }
    model = MasterStockTransformer(**cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25, eta_min=5e-5)

    best_val_ric = -999.0
    best_state: dict[str, Any] | None = None
    patience = 6
    no_improve = 0

    for epoch in range(1, 26):
        model.train()
        shuffled = list(train_days)
        random.shuffle(shuffled)
        losses: list[float] = []

        for t in shuffled:
            ok = np.all(panel["valid_mask"][t - SEQ_LEN + 1 : t + 1], axis=0) & np.isfinite(panel["Y_z"][t])
            idx = np.where(ok)[0]
            if len(idx) < 25:
                continue
            x_seq = np.transpose(panel["X_norm"][t - SEQ_LEN + 1 : t + 1, idx, :], (1, 0, 2))
            m_vec = panel["M_mat"][t]
            y_target = panel["Y_z"][t, idx]

            x_t = torch.from_numpy(x_seq).to(device)
            m_t = torch.from_numpy(m_vec).to(device)
            y_t = torch.from_numpy(y_target).to(device)

            optimizer.zero_grad()
            pred = model(x_t, m_t)
            mse_loss = torch.mean((pred - y_t) ** 2)
            ic_loss = 1.0 - _pearson_corr_torch(pred, y_t)
            loss = 0.45 * mse_loss + 0.55 * ic_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        scheduler.step()
        val_res = _eval_split(model, panel, val_days, device)
        print(f"Epoch {epoch:02d} | Loss={np.mean(losses):.4f} | Val RankIC={val_res['rankIc']:+.4f} (Top10={val_res['top10ReturnPct']:+.2f}% vs VNI={val_res['vnindexReturnPct']:+.2f}%)")

        if val_res["rankIc"] > best_val_ric:
            best_val_ric = val_res["rankIc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience and epoch >= 10:
                print(f"[MASTER] Early stopping at epoch {epoch}")
                break

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_final = _eval_split(model, panel, val_days, device)
    test_final = _eval_split(model, panel, test_days, device)
    print(f"[MASTER] OOS TEST -> RankIC={test_final['rankIc']:+.4f} | IC={test_final['ic']:+.4f} | Top10={test_final['top10ReturnPct']:+.2f}% vs VNI={test_final['vnindexReturnPct']:+.2f}% (EW={test_final['vn100EqualWeightPct']:+.2f}%)")

    DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "state_dict": best_state}, DEFAULT_MODEL_PATH)

    metrics = {
        "architecture": "MASTER (Market-Guided Stock Transformer)",
        "universeSize": len(stock_dfs),
        "horizonSessions": HORIZON,
        "seqLen": SEQ_LEN,
        "trainRange": train_range_str,
        "valRange": val_range_str,
        "testRange": test_range_str,
        "val": val_final,
        "outOfSampleTest": test_final,
    }
    DEFAULT_METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Hot-reload in-memory MASTER cache so running server picks up fresh weights immediately
    import src.master_model as mm
    with mm._MASTER_LOCK:
        mm._MASTER_CACHE.clear()

    print(f"[MASTER] Saved checkpoint -> {DEFAULT_MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
