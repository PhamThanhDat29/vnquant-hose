from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

SEQ_LEN = 10
HORIZON = 10
NUM_STOCK_FEATURES = 28
NUM_MARKET_FEATURES = 16

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "master_vn100.pt"
DEFAULT_METRICS_PATH = BASE_DIR / "models" / "master_vn100_metrics.json"

_MASTER_LOCK = threading.Lock()
_MASTER_CACHE: dict[str, Any] = {}


if TORCH_AVAILABLE:
    class MarketGuidedGate(nn.Module):
        """Market-guided feature gating mechanism from MASTER (AAAI 2024)."""

        def __init__(self, num_features: int, num_market: int, hidden: int = 48) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(num_market, hidden),
                nn.GELU(),
                nn.Linear(hidden, num_features),
            )
            self.scale = float(num_features)

        def forward(self, x_seq: torch.Tensor, m_vec: torch.Tensor) -> torch.Tensor:
            # x_seq: (N, T, F), m_vec: (M,) or (1, M)
            if m_vec.dim() == 1:
                m_vec = m_vec.unsqueeze(0)
            weights = torch.softmax(self.net(m_vec), dim=-1) * self.scale  # (1, F)
            return x_seq * weights.unsqueeze(1)


    class MasterStockTransformer(nn.Module):
        """Market-Guided Stock Transformer (Intra-Stock Temporal + Inter-Stock Cross-Sectional Attention)."""

        def __init__(
            self,
            num_features: int = NUM_STOCK_FEATURES,
            num_market: int = NUM_MARKET_FEATURES,
            seq_len: int = SEQ_LEN,
            d_model: int = 96,
            nhead: int = 4,
            dropout: float = 0.2,
        ) -> None:
            super().__init__()
            self.num_features = num_features
            self.num_market = num_market
            self.seq_len = seq_len
            self.d_model = d_model

            self.gate = MarketGuidedGate(num_features, num_market)
            self.input_proj = nn.Sequential(
                nn.Linear(num_features, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

            intra_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.intra_attn = nn.TransformerEncoder(intra_layer, num_layers=2)
            self.temp_pool = nn.Linear(d_model, 1)

            inter_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.inter_attn = nn.TransformerEncoder(inter_layer, num_layers=1)

            self.head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1),
            )

        def forward(self, x_seq: torch.Tensor, m_vec: torch.Tensor) -> torch.Tensor:
            gated = self.gate(x_seq, m_vec)
            h = self.input_proj(gated) + self.pos_emb[:, : gated.size(1), :]
            h = self.intra_attn(h)
            attn_w = torch.softmax(self.temp_pool(h), dim=1)
            z = (h * attn_w).sum(dim=1)
            z_cross = self.inter_attn(z.unsqueeze(0)).squeeze(0)
            out = self.head(z + 0.5 * z_cross).squeeze(-1)
            return out
else:
    MarketGuidedGate = None  # type: ignore[assignment,misc]
    MasterStockTransformer = None  # type: ignore[assignment,misc]


def _rsi_series(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / (loss + 1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_single_stock_frame(
    df: pd.DataFrame,
    common_dates: pd.DatetimeIndex,
    vni_ret5: pd.Series,
    vni_ret20: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align a single stock to common_dates and compute (T, F) raw features, mask, open, close."""
    d = df.copy()
    d["d_norm"] = pd.to_datetime(d["date"]).dt.tz_localize(None).dt.normalize()
    d = d.drop_duplicates(subset=["d_norm"], keep="last").set_index("d_norm")
    aligned = d.reindex(common_dates)

    o = aligned["open"].astype(float)
    h = aligned["high"].astype(float)
    l = aligned["low"].astype(float)
    c = aligned["close"].astype(float)
    v = aligned["volume"].astype(float).clip(lower=0.0)

    # Forward-fill small gaps only for indicator continuity, but keep original tradeable mask
    has_bar = c.notna() & o.notna() & (c > 0) & (o > 0)
    c_f = c.ffill()
    o_f = o.ffill()
    h_f = h.ffill()
    l_f = l.ffill()
    v_f = v.fillna(0.0)

    ret_1 = c_f.pct_change(1)
    ret_2 = c_f.pct_change(2)
    ret_3 = c_f.pct_change(3)
    ret_5 = c_f.pct_change(5)
    ret_10 = c_f.pct_change(10)
    ret_20 = c_f.pct_change(20)
    ret_60 = c_f.pct_change(60)

    oc_ret = (c_f - o_f) / (o_f + 1e-9)
    hl_range = (h_f - l_f) / (c_f + 1e-9)
    close_pos = (c_f - l_f) / ((h_f - l_f) + 1e-9)

    ma5 = c_f.rolling(5, min_periods=3).mean()
    ma10 = c_f.rolling(10, min_periods=5).mean()
    ma20 = c_f.rolling(20, min_periods=10).mean()
    ma50 = c_f.rolling(50, min_periods=20).mean()
    ma200 = c_f.rolling(200, min_periods=60).mean()

    rsi14 = (_rsi_series(c_f, 14) - 50.0) / 50.0
    ema12 = c_f.ewm(span=12, adjust=False).mean()
    ema26 = c_f.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_norm = macd / (c_f + 1e-9)
    macd_hist_norm = (macd - macd_sig) / (c_f + 1e-9)

    prev_c = c_f.shift(1)
    tr = pd.concat([(h_f - l_f), (h_f - prev_c).abs(), (l_f - prev_c).abs()], axis=1).max(axis=1)
    atr14_pct = tr.rolling(14, min_periods=5).mean() / (c_f + 1e-9)

    vol_5d = ret_1.rolling(5, min_periods=3).std()
    vol_20d = ret_1.rolling(20, min_periods=10).std()

    hh60 = h_f.rolling(60, min_periods=15).max()
    ll60 = l_f.rolling(60, min_periods=15).min()
    dist_h60 = (c_f / (hh60 + 1e-9)) - 1.0
    dist_l60 = (c_f / (ll60 + 1e-9)) - 1.0

    v_ma5 = v_f.rolling(5, min_periods=2).mean()
    v_ma20 = v_f.rolling(20, min_periods=5).mean()
    vol_r5 = (v_f / (v_ma5 + 1.0)) - 1.0
    vol_r20 = (v_f / (v_ma20 + 1.0)) - 1.0
    signed_vol = np.sign(c_f - o_f) * (v_f / (v_ma20 + 1.0))

    rel_vni_5 = ret_5 - vni_ret5
    rel_vni_20 = ret_20 - vni_ret20

    feats = pd.DataFrame(
        {
            "ret_1": ret_1,
            "ret_2": ret_2,
            "ret_3": ret_3,
            "ret_5": ret_5,
            "ret_10": ret_10,
            "ret_20": ret_20,
            "ret_60": ret_60,
            "oc_ret": oc_ret,
            "hl_range": hl_range,
            "close_pos": close_pos,
            "ma5": (c_f / (ma5 + 1e-9)) - 1.0,
            "ma10": (c_f / (ma10 + 1e-9)) - 1.0,
            "ma20": (c_f / (ma20 + 1e-9)) - 1.0,
            "ma50": (c_f / (ma50 + 1e-9)) - 1.0,
            "ma200": (c_f / (ma200 + 1e-9)) - 1.0,
            "rsi14": rsi14,
            "macd_norm": macd_norm,
            "macd_hist_norm": macd_hist_norm,
            "atr14_pct": atr14_pct,
            "vol_5d": vol_5d,
            "vol_20d": vol_20d,
            "dist_h60": dist_h60,
            "dist_l60": dist_l60,
            "vol_r5": vol_r5,
            "vol_r20": vol_r20,
            "signed_vol": signed_vol,
            "rel_vni_5": rel_vni_5,
            "rel_vni_20": rel_vni_20,
        },
        index=common_dates,
    )

    valid = (has_bar & ret_20.notna()).to_numpy(dtype=bool)
    arr = feats.to_numpy(dtype=np.float32)
    return arr, valid, o.to_numpy(dtype=np.float64), c.to_numpy(dtype=np.float64)


def build_master_panel(
    stock_dfs: dict[str, pd.DataFrame],
    vnindex_df: pd.DataFrame,
    *,
    horizon: int = HORIZON,
    min_history_days: int = 260,
) -> dict[str, Any]:
    """Build cross-sectionally standardized feature panel & zero-lookahead market state."""
    vni = vnindex_df.copy()
    vni["d_norm"] = pd.to_datetime(vni["date"]).dt.tz_localize(None).dt.normalize()
    vni = vni.drop_duplicates(subset=["d_norm"], keep="last").sort_values("d_norm")
    if len(vni) > min_history_days:
        # Keep full history when training, or callers can pass trimmed vnindex_df for fast inference
        pass
    common_dates = pd.DatetimeIndex(vni["d_norm"])
    vni = vni.set_index("d_norm")

    v_c = vni["close"].astype(float)
    v_h = vni["high"].astype(float)
    v_l = vni["low"].astype(float)
    v_ret1 = v_c.pct_change(1)
    v_ret3 = v_c.pct_change(3)
    v_ret5 = v_c.pct_change(5)
    v_ret10 = v_c.pct_change(10)
    v_ret20 = v_c.pct_change(20)
    v_ret60 = v_c.pct_change(60)

    symbols = sorted(stock_dfs.keys())
    T = len(common_dates)
    N = len(symbols)
    X_raw = np.zeros((T, N, NUM_STOCK_FEATURES), dtype=np.float32)
    valid_mask = np.zeros((T, N), dtype=bool)
    opens_mat = np.full((T, N), np.nan, dtype=np.float64)
    closes_mat = np.full((T, N), np.nan, dtype=np.float64)

    for idx, sym in enumerate(symbols):
        arr, mask, o_arr, c_arr = _compute_single_stock_frame(stock_dfs[sym], common_dates, v_ret5, v_ret20)
        X_raw[:, idx, :] = arr
        valid_mask[:, idx] = mask
        opens_mat[:, idx] = o_arr
        closes_mat[:, idx] = c_arr

    # Cross-sectional z-score per trading day (zero look-ahead)
    X_norm = np.zeros_like(X_raw, dtype=np.float32)
    for t in range(T):
        m = valid_mask[t]
        if m.sum() < 5:
            continue
        sub = X_raw[t, m, :]  # (n_val, F)
        sub = np.where(np.isfinite(sub), sub, np.nan)
        mean = np.nanmean(sub, axis=0)
        std = np.nanstd(sub, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
        z = (sub - mean) / std
        z = np.where(np.isfinite(z), np.clip(z, -4.0, 4.0), 0.0)
        X_norm[t, m, :] = z.astype(np.float32)

    # Market state features (VN-Index + VN100 cross-sectional breadth)
    v_ma20 = v_c.rolling(20, min_periods=10).mean()
    v_ma50 = v_c.rolling(50, min_periods=20).mean()
    v_ma200 = v_c.rolling(200, min_periods=60).mean()
    v_rsi14 = (_rsi_series(v_c, 14) - 50.0) / 50.0
    v_vol20 = v_ret1.rolling(20, min_periods=10).std()
    v_prev_c = v_c.shift(1)
    v_tr = pd.concat([(v_h - v_l), (v_h - v_prev_c).abs(), (v_l - v_prev_c).abs()], axis=1).max(axis=1)
    v_atr14 = v_tr.rolling(14, min_periods=5).mean() / (v_c + 1e-9)

    # Cross-sectional breadth from raw features: index 12=ma20, 13=ma50, 0=ret_1
    pct_above_ma20 = np.zeros(T, dtype=np.float32)
    pct_above_ma50 = np.zeros(T, dtype=np.float32)
    cs_ret1_mean = np.zeros(T, dtype=np.float32)
    cs_ret1_std = np.zeros(T, dtype=np.float32)
    for t in range(T):
        m = valid_mask[t]
        if m.sum() >= 5:
            ma20_r = X_raw[t, m, 12]
            ma50_r = X_raw[t, m, 13]
            r1 = X_raw[t, m, 0]
            pct_above_ma20[t] = float(np.nanmean(ma20_r > 0)) - 0.5
            pct_above_ma50[t] = float(np.nanmean(ma50_r > 0)) - 0.5
            cs_ret1_mean[t] = float(np.nanmean(r1))
            cs_ret1_std[t] = float(np.nanstd(r1))

    m_df = pd.DataFrame(
        {
            "v_ret1": v_ret1 * 20.0,
            "v_ret3": v_ret3 * 12.0,
            "v_ret5": v_ret5 * 10.0,
            "v_ret10": v_ret10 * 7.0,
            "v_ret20": v_ret20 * 5.0,
            "v_ret60": v_ret60 * 3.0,
            "v_ma20": ((v_c / (v_ma20 + 1e-9)) - 1.0) * 10.0,
            "v_ma50": ((v_c / (v_ma50 + 1e-9)) - 1.0) * 8.0,
            "v_ma200": ((v_c / (v_ma200 + 1e-9)) - 1.0) * 5.0,
            "v_rsi14": v_rsi14,
            "v_vol20": v_vol20 * 50.0,
            "v_atr14": v_atr14 * 40.0,
            "pct_above_ma20": pct_above_ma20 * 2.0,
            "pct_above_ma50": pct_above_ma50 * 2.0,
            "cs_ret1_mean": cs_ret1_mean * 25.0,
            "cs_ret1_std": cs_ret1_std * 25.0,
        },
        index=common_dates,
    )
    M_mat = m_df.to_numpy(dtype=np.float32)
    M_mat = np.where(np.isfinite(M_mat), np.clip(M_mat, -4.0, 4.0), 0.0).astype(np.float32)

    # Forward excess return target: Open(t+1) -> Close(t+horizon)
    Y_raw = np.full((T, N), np.nan, dtype=np.float64)
    Y_z = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T - horizon):
        entry_px = opens_mat[t + 1]
        exit_px = closes_mat[t + horizon]
        ok = valid_mask[t] & np.isfinite(entry_px) & np.isfinite(exit_px) & (entry_px > 0) & (exit_px > 0)
        if ok.sum() < 10:
            continue
        ret = np.full(N, np.nan, dtype=np.float64)
        ret[ok] = (exit_px[ok] / entry_px[ok]) - 1.0
        Y_raw[t] = ret

        excess = ret[ok] - np.nanmean(ret[ok])
        std = np.nanstd(excess)
        if std > 1e-6:
            z = np.clip(excess / std, -4.0, 4.0)
        else:
            z = np.zeros_like(excess)
        Y_z[t, ok] = z.astype(np.float32)

    return {
        "dates": common_dates,
        "symbols": symbols,
        "X_norm": X_norm,
        "M_mat": M_mat,
        "valid_mask": valid_mask,
        "opens": opens_mat,
        "closes": closes_mat,
        "Y_raw": Y_raw,
        "Y_z": Y_z,
        "vni_close": v_c.to_numpy(dtype=np.float64),
    }


def _pearson_corr_torch(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    px = pred - pred.mean()
    tx = target - target.mean()
    denom = torch.sqrt((px.pow(2).sum() + 1e-8) * (tx.pow(2).sum() + 1e-8))
    return (px * tx).sum() / denom


def _spearman_rank_ic(pred: np.ndarray, target: np.ndarray) -> float:
    if len(pred) < 10:
        return 0.0
    p_rank = pd.Series(pred).rank().to_numpy(dtype=float)
    t_rank = pd.Series(target).rank().to_numpy(dtype=float)
    px = p_rank - p_rank.mean()
    tx = t_rank - t_rank.mean()
    denom = math.sqrt(float((px ** 2).sum() * (tx ** 2).sum()))
    return float((px * tx).sum() / denom) if denom > 1e-9 else 0.0


def _pearson_ic(pred: np.ndarray, target: np.ndarray) -> float:
    if len(pred) < 10:
        return 0.0
    px = pred - pred.mean()
    tx = target - target.mean()
    denom = math.sqrt(float((px ** 2).sum() * (tx ** 2).sum()))
    return float((px * tx).sum() / denom) if denom > 1e-9 else 0.0


def get_master_status(model_path: Path = DEFAULT_MODEL_PATH, metrics_path: Path = DEFAULT_METRICS_PATH) -> dict[str, Any]:
    """Return MASTER model availability and saved out-of-sample verification metrics."""
    if os.getenv("VNQUANT_CLOUD_LITE") == "1" or not TORCH_AVAILABLE:
        return {
            "available": False,
            "loaded": False,
            "modelPath": str(model_path),
            "metrics": {},
        }
    available = model_path.exists()
    metrics: dict[str, Any] = {}
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}
    return {
        "available": available,
        "loaded": "model" in _MASTER_CACHE,
        "modelPath": str(model_path),
        "metrics": metrics,
    }


def _load_master_bundle(
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> tuple[Optional[Any], dict[str, Any], str]:
    if os.getenv("VNQUANT_CLOUD_LITE") == "1" or not TORCH_AVAILABLE:
        return None, {}, "cpu"
    with _MASTER_LOCK:
        if "model" in _MASTER_CACHE:
            return _MASTER_CACHE["model"], _MASTER_CACHE["metrics"], _MASTER_CACHE["device"]

        if not model_path.exists():
            return None, {}, "cpu"

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        cfg = ckpt.get("config") or {}
        model = MasterStockTransformer(
            num_features=int(cfg.get("num_features", NUM_STOCK_FEATURES)),
            num_market=int(cfg.get("num_market", NUM_MARKET_FEATURES)),
            seq_len=int(cfg.get("seq_len", SEQ_LEN)),
            d_model=int(cfg.get("d_model", 96)),
            nhead=int(cfg.get("nhead", 4)),
            dropout=float(cfg.get("dropout", 0.2)),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        metrics: dict[str, Any] = {}
        if metrics_path.exists():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception:
                metrics = {}

        _MASTER_CACHE["model"] = model
        _MASTER_CACHE["metrics"] = metrics
        _MASTER_CACHE["device"] = device
        return model, metrics, device


def predict_master_vn100_rankings(
    stock_dfs: dict[str, pd.DataFrame],
    vnindex_df: pd.DataFrame,
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict[str, Any]:
    """Run trained MASTER inference on the latest trading day across all VN100 stocks."""
    model, metrics, device = _load_master_bundle(model_path=model_path, metrics_path=metrics_path)
    if model is None or not stock_dfs or vnindex_df is None or vnindex_df.empty:
        return {"available": False, "rankings": {}, "metrics": metrics}

    # Trim history to last 280 trading days for ultra-fast feature calculation (~0.2s)
    v_ord = vnindex_df.sort_values("date").tail(280).reset_index(drop=True)
    panel = build_master_panel(stock_dfs, v_ord, horizon=HORIZON)
    T = len(panel["dates"])
    if T < SEQ_LEN + 5:
        return {"available": False, "rankings": {}, "metrics": metrics}

    t = T - 1
    valid_stocks = np.where(np.all(panel["valid_mask"][t - SEQ_LEN + 1 : t + 1], axis=0))[0]
    if len(valid_stocks) < 10:
        return {"available": False, "rankings": {}, "metrics": metrics}

    x_seq = np.transpose(panel["X_norm"][t - SEQ_LEN + 1 : t + 1, valid_stocks, :], (1, 0, 2))  # (N_val, T, F)
    m_vec = panel["M_mat"][t]

    with torch.no_grad():
        x_t = torch.from_numpy(x_seq).to(device)
        m_t = torch.from_numpy(m_vec).to(device)
        raw_scores = model(x_t, m_t).detach().cpu().numpy()

    mean_s = float(np.mean(raw_scores))
    std_s = float(np.std(raw_scores)) or 1.0
    z_scores = (raw_scores - mean_s) / std_s

    order = np.argsort(-raw_scores)
    total_n = len(order)
    rankings: dict[str, dict[str, Any]] = {}
    for rank_idx, pos in enumerate(order, start=1):
        sym = panel["symbols"][int(valid_stocks[pos])]
        pct = round(((total_n - rank_idx) / max(1, total_n - 1)) * 100.0, 1)
        z_val = float(z_scores[pos])
        score_100 = round(max(0.0, min(100.0, 50.0 + z_val * 16.0)), 1)
        rankings[sym] = {
            "rank": rank_idx,
            "totalUniverse": total_n,
            "alphaZ": round(z_val, 3),
            "masterScore": score_100,
            "percentile": pct,
        }

    return {
        "available": True,
        "asOfDate": pd.Timestamp(panel["dates"][t]).strftime("%Y-%m-%d"),
        "device": device,
        "rankings": rankings,
        "metrics": metrics,
    }
