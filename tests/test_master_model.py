from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.master_model import (
    HORIZON,
    NUM_MARKET_FEATURES,
    NUM_STOCK_FEATURES,
    SEQ_LEN,
    MasterStockTransformer,
    build_master_panel,
    predict_master_vn100_rankings,
)


def _mock_series(n: int = 120, slope: float = 0.001, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=n, freq="B", tz="Asia/Ho_Chi_Minh")
    rets = slope + rng.normal(0.0, 0.012, size=n)
    closes = 30_000.0 * np.cumprod(1.0 + rets)
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes * (1.0 - 0.003),
            "high": closes * (1.0 + 0.01),
            "low": closes * (1.0 - 0.01),
            "close": closes,
            "volume": rng.uniform(500_000.0, 2_500_000.0, size=n),
        }
    )


def test_build_master_panel_and_forward_shapes():
    vni = _mock_series(120, slope=0.0004, seed=99)
    stocks = {f"SYM{i:02d}": _mock_series(120, slope=0.0005 * ((i % 5) - 2), seed=i) for i in range(15)}

    panel = build_master_panel(stocks, vni, horizon=HORIZON)
    assert panel["X_norm"].shape == (120, 15, NUM_STOCK_FEATURES)
    assert panel["M_mat"].shape == (120, NUM_MARKET_FEATURES)
    assert np.isfinite(panel["X_norm"]).all()
    assert np.isfinite(panel["M_mat"]).all()

    model = MasterStockTransformer()
    t = 80
    ok = np.where(np.all(panel["valid_mask"][t - SEQ_LEN + 1 : t + 1], axis=0))[0]
    x_seq = np.transpose(panel["X_norm"][t - SEQ_LEN + 1 : t + 1, ok, :], (1, 0, 2))
    out = model(torch.from_numpy(x_seq), torch.from_numpy(panel["M_mat"][t]))
    assert out.shape == (len(ok),)
    assert torch.isfinite(out).all()


def test_predict_master_vn100_rankings_from_checkpoint(tmp_path: Path):
    ckpt_path = tmp_path / "master_test.pt"
    metrics_path = tmp_path / "master_metrics.json"
    cfg = {
        "num_features": NUM_STOCK_FEATURES,
        "num_market": NUM_MARKET_FEATURES,
        "seq_len": SEQ_LEN,
        "d_model": 32,
        "nhead": 4,
        "dropout": 0.1,
    }
    model = MasterStockTransformer(**cfg)
    torch.save({"config": cfg, "state_dict": model.state_dict()}, ckpt_path)
    metrics_path.write_text(json.dumps({"outOfSampleTest": {"rankIc": 0.08}}), encoding="utf-8")

    vni = _mock_series(120, slope=0.0004, seed=101)
    stocks = {f"S{i:02d}": _mock_series(120, slope=0.0003 * (i % 4), seed=200 + i) for i in range(14)}

    # Clear global cache so tmp checkpoint is loaded cleanly
    import src.master_model as mm
    mm._MASTER_CACHE.clear()
    res = predict_master_vn100_rankings(stocks, vni, model_path=ckpt_path, metrics_path=metrics_path)
    mm._MASTER_CACHE.clear()

    assert res["available"] is True
    assert len(res["rankings"]) == 14
    ranks = sorted(v["rank"] for v in res["rankings"].values())
    assert ranks == list(range(1, 15))
    assert res["metrics"]["outOfSampleTest"]["rankIc"] == 0.08
