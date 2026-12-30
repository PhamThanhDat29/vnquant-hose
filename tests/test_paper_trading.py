from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.chronos_engine import forecast_chronos2_stock, get_chronos2_status
from src.kronos_engine import forecast_single_stock, get_kronos_status
from src.master_model import get_master_status
from src.paper_trading import (
    cancel_paper_order,
    export_paper_snapshot,
    get_auto_trade_runtime,
    get_paper_portfolio_state,
    import_paper_snapshot,
    init_paper_db,
    match_pending_orders,
    place_paper_order,
    reset_paper_account,
    run_auto_trade_cycle,
    start_auto_trade_daemon,
    stop_auto_trade_daemon,
    sync_from_cloud_if_newer,
    update_auto_trade_config,
)


def _quote(sym: str = "FPT", match_vnd: float = 50_000.0) -> dict:
    return {
        "symbol": sym,
        "matchVnd": match_vnd,
        "refVnd": match_vnd,
        "ceilVnd": match_vnd * 1.07,
        "floorVnd": match_vnd * 0.93,
    }


def _mock_df(n: int = 240, slope: float = 0.0018, base: float = 35_000.0) -> pd.DataFrame:
    dates = pd.date_range("2025-06-01", periods=n, freq="B", tz="Asia/Ho_Chi_Minh")
    closes = np.array([base * ((1.0 + slope) ** i) * (1.0 + 0.015 * math.sin(i / 12.0)) for i in range(n)], dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes * 0.996,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": np.full(n, 2_000_000.0, dtype=float),
        }
    )


def test_paper_trading_rules_lot100_t25_limits_and_cancel(tmp_path: Path):
    db = tmp_path / "pt.sqlite3"
    st0 = reset_paper_account(500_000_000.0, db_path=db)
    assert st0["account"]["nav"] == 500_000_000.0

    q = _quote("FPT", 50_000.0)

    # Lot-100 validation
    with pytest.raises(ValueError, match="bội số chẵn của 100"):
        place_paper_order("FPT", "BUY", "LO", 50_000.0, 150, live_quote=q, db_path=db)

    # Outside ceiling/floor rejected
    with pytest.raises(ValueError, match="biên độ"):
        place_paper_order("FPT", "BUY", "LO", 60_000.0, 100, live_quote=q, db_path=db)

    # Marketable BUY fills immediately
    res_buy = place_paper_order("FPT", "BUY", "LO", 50_000.0, 1_000, live_quote=q, db_path=db)
    assert res_buy["status"] == "FILLED"

    # Same-day sell blocked by T+2.5
    with pytest.raises(ValueError, match="T\\+2.5"):
        place_paper_order("FPT", "SELL", "MP", 50_000.0, 500, live_quote=q, db_path=db)

    # Disable T+2.5 -> sell succeeds with realized PnL & fee/tax
    update_auto_trade_config({"enforceT25": False}, db_path=db)
    q_up = _quote("FPT", 55_000.0)
    res_sell = place_paper_order("FPT", "SELL", "MP", 55_000.0, 500, live_quote=q_up, db_path=db)
    assert res_sell["status"] == "FILLED"

    st1 = get_paper_portfolio_state(live_quotes={"FPT": q_up}, db_path=db)
    assert st1["positions"][0]["totalQty"] == 500
    assert st1["account"]["realizedPnl"] > 0

    # Pending LO order & cancel refunds cash
    cash_before = st1["account"]["cash"]
    res_pend = place_paper_order("FPT", "BUY", "LO", 48_000.0, 200, live_quote=q, db_path=db)
    assert res_pend["status"] == "PENDING"
    st2 = get_paper_portfolio_state(live_quotes={"FPT": q_up}, db_path=db)
    assert st2["account"]["cash"] < cash_before

    cancel_paper_order(res_pend["orderId"], db_path=db)
    st3 = get_paper_portfolio_state(live_quotes={"FPT": q_up}, db_path=db)
    assert abs(st3["account"]["cash"] - cash_before) < 1.0


def test_auto_trade_cycle_stop_loss_and_entry(tmp_path: Path):
    db = tmp_path / "pt_auto.sqlite3"
    reset_paper_account(500_000_000.0, db_path=db)
    update_auto_trade_config(
        {
            "enabled": True,
            "enforceT25": False,
            "stopLossPct": 7.0,
            "takeProfitPct": 15.0,
            "watchlistCsv": "FPT",
            "marketGuard": True,
        },
        db_path=db,
    )

    # Buy VCB at 60,000 then price drops -10% -> Auto-Trade must trigger SL SELL
    place_paper_order("VCB", "BUY", "MP", 60_000.0, 1_000, live_quote=_quote("VCB", 60_000.0), db_path=db)
    df_up = _mock_df(240, slope=0.002, base=35_000.0)
    vni_up = _mock_df(240, slope=0.001, base=1_200.0)

    out = run_auto_trade_cycle(
        db_path=db,
        quote_map_override={"VCB": _quote("VCB", 53_000.0), "FPT": _quote("FPT", 45_000.0)},
        ohlcv_loader_override=lambda sym: vni_up if sym == "VNINDEX" else df_up,
    )
    assert any(a["symbol"] == "VCB" and a["action"] == "SELL" for a in out["actions"])


def test_cloud_lite_graceful_degradation(monkeypatch):
    monkeypatch.setenv("VNQUANT_CLOUD_LITE", "1")
    assert get_kronos_status()["device"] == "cloud-lite"
    assert get_chronos2_status()["device"] == "cloud-lite"
    assert get_master_status()["available"] is False

    df = _mock_df(160, slope=0.0015, base=40_000.0)
    vni = _mock_df(160, slope=0.0005, base=1_200.0)
    k_res = forecast_single_stock(df, pred_len=10, vnindex_df=vni)
    assert k_res["device"] == "cpu-lite"
    assert len(k_res["bands"]["p50"]) == 10

    c2_res = forecast_chronos2_stock(df, pred_len=10)
    assert c2_res["available"] is False


def test_match_pending_limit_orders_executes_when_price_crosses(tmp_path: Path):
    db = tmp_path / "pt_pending.sqlite3"
    reset_paper_account(500_000_000.0, db_path=db)

    q_init = _quote("FPT", 50_000.0)
    pend = place_paper_order("FPT", "BUY", "LO", 48_500.0, 1_000, live_quote=q_init, db_path=db)
    assert pend["status"] == "PENDING"

    # Price drops to 48,000 -> pending BUY LO must fill at 48,000 with cash improvement refund
    filled = match_pending_orders({"FPT": _quote("FPT", 48_000.0)}, db_path=db)
    assert len(filled) == 1
    assert filled[0]["action"] == "FILL_PENDING"
    assert filled[0]["side"] == "BUY"

    st = get_paper_portfolio_state(live_quotes={"FPT": _quote("FPT", 48_000.0)}, db_path=db)
    assert len(st["openOrders"]) == 0
    assert st["positions"][0]["totalQty"] == 1_000


def test_auto_trade_continuous_daemon_runs_and_stops(tmp_path: Path):
    import time

    db = tmp_path / "pt_daemon.sqlite3"
    reset_paper_account(500_000_000.0, db_path=db)
    update_auto_trade_config(
        {
            "enabled": True,
            "enforceT25": False,
            "watchlistCsv": "FPT",
            "marketGuard": True,
        },
        db_path=db,
    )
    df_up = _mock_df(240, slope=0.002, base=35_000.0)
    vni_up = _mock_df(240, slope=0.001, base=1_200.0)

    try:
        start_auto_trade_daemon(
            db_path=db,
            interval_override_sec=0.15,
            quote_map_override={"FPT": _quote("FPT", 45_000.0)},
            ohlcv_loader_override=lambda sym: vni_up if sym == "VNINDEX" else df_up,
        )
        deadline = time.monotonic() + 5.0
        rt = get_auto_trade_runtime()
        while time.monotonic() < deadline and int(rt.get("cyclesCompleted", 0)) < 1:
            time.sleep(0.1)
            rt = get_auto_trade_runtime()

        assert rt["workerRunning"] is True
        assert int(rt["cyclesCompleted"]) >= 1
        assert rt["lastCycleAt"] is not None
        st = get_paper_portfolio_state(live_quotes={"FPT": _quote("FPT", 45_000.0)}, db_path=db)
        assert st["autoRuntime"]["workerRunning"] is True
        assert len(st["autoLogs"]) >= 1
    finally:
        stop_auto_trade_daemon(timeout=3.0)
        assert get_auto_trade_runtime()["workerRunning"] is False


def test_snapshot_export_import_and_mirror_auto_restore(tmp_path: Path):
    db = tmp_path / "pt_persist.sqlite3"
    reset_paper_account(500_000_000.0, db_path=db)
    place_paper_order("FPT", "BUY", "MP", 50_000.0, 1_000, live_quote=_quote("FPT", 50_000.0), db_path=db)
    update_auto_trade_config({"enabled": True, "intervalMinutes": 3}, db_path=db)

    snap = export_paper_snapshot(db_path=db)
    assert snap["stateRevision"] >= 3
    assert len(snap["orders"]) == 1
    assert len(snap["positions"]) == 1
    assert snap["autoConfig"]["enabled"] is True

    # Mirror file must exist and recover state automatically if sqlite file is deleted
    mirror = tmp_path / "pt_persist_snapshot.json"
    assert mirror.is_file()
    db.unlink()

    init_paper_db(db_path=db)
    recovered = get_paper_portfolio_state(live_quotes={"FPT": _quote("FPT", 50_000.0)}, db_path=db)
    assert recovered["stateRevision"] >= 3
    assert len(recovered["orders"]) == 1
    assert recovered["positions"][0]["totalQty"] == 1_000
    assert recovered["autoConfig"]["enabled"] is True

    # Older snapshot cannot overwrite newer state unless force=True
    older = dict(snap)
    older["stateRevision"] = 1
    res_skip = import_paper_snapshot(older, db_path=db, force=False, push_cloud=False)
    assert res_skip["applied"] is False

    res_force = import_paper_snapshot(older, db_path=db, force=True, push_cloud=False)
    assert res_force["applied"] is True


def test_cloud_sync_github_gist_mocked(tmp_path: Path, monkeypatch):
    import json
    from unittest.mock import MagicMock

    import src.paper_sync as ps

    monkeypatch.setenv("PAPER_SYNC_GITHUB_TOKEN", "ghp_test_token_123")
    monkeypatch.setenv("PAPER_SYNC_GIST_ID", "gist_abc_123")

    db1 = tmp_path / "node1.sqlite3"
    reset_paper_account(500_000_000.0, db_path=db1)
    place_paper_order("VCB", "BUY", "MP", 60_000.0, 500, live_quote=_quote("VCB", 60_000.0), db_path=db1)
    snap1 = export_paper_snapshot(db_path=db1)

    patch_resp = MagicMock(ok=True, status_code=200)
    patch_resp.json.return_value = {"id": "gist_abc_123"}
    monkeypatch.setattr(ps.requests, "patch", lambda *a, **kw: patch_resp)
    assert ps.push_cloud_snapshot(snap1) is True

    # Simulate a second fresh instance (e.g. Render after restart) pulling from Gist
    get_resp = MagicMock(ok=True, status_code=200)
    get_resp.json.return_value = {
        "files": {ps.GIST_FILENAME: {"content": json.dumps(snap1)}}
    }
    monkeypatch.setattr(ps.requests, "get", lambda *a, **kw: get_resp)

    db2 = tmp_path / "node2.sqlite3"
    init_paper_db(db_path=db2)
    sync_res = sync_from_cloud_if_newer(db_path=db2, force=True)
    assert sync_res["synced"] is True
    st2 = get_paper_portfolio_state(live_quotes={"VCB": _quote("VCB", 60_000.0)}, db_path=db2)
    assert len(st2["orders"]) == 1
    assert st2["positions"][0]["symbol"] == "VCB"
    assert st2["positions"][0]["totalQty"] == 500
