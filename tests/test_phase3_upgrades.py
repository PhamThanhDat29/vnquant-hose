from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

import src.watchlist_alerts as wa
from src.paper_trading import (
    export_paper_snapshot,
    get_paper_portfolio_state,
    import_paper_snapshot,
    place_paper_order,
    reset_paper_account,
    update_auto_trade_config,
)


def _mock_df(n: int = 80, slope: float = 0.002, base: float = 40_000.0) -> pd.DataFrame:
    dates = pd.date_range("2026-06-01", periods=n, freq="B", tz="Asia/Ho_Chi_Minh")
    closes = np.array([base * ((1.0 + slope) ** i) * (1.0 + 0.01 * math.sin(i / 6.0)) for i in range(n)], dtype=float)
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


def _quote(sym: str, px: float) -> dict:
    return {"symbol": sym, "matchVnd": px, "refVnd": px, "ceilVnd": px * 1.07, "floorVnd": px * 0.93}


def test_paper_trading_equity_curve_and_analytics(tmp_path: Path):
    db = tmp_path / "pt_eq.sqlite3"
    reset_paper_account(500_000_000.0, db_path=db)
    update_auto_trade_config({"enforceT25": False}, db_path=db)

    place_paper_order("FPT", "BUY", "MP", 50_000.0, 1_000, live_quote=_quote("FPT", 50_000.0), db_path=db)
    place_paper_order("FPT", "SELL", "MP", 55_000.0, 1_000, live_quote=_quote("FPT", 55_000.0), db_path=db)

    st = get_paper_portfolio_state(live_quotes={"FPT": _quote("FPT", 55_000.0)}, db_path=db)
    an = st["analytics"]
    assert an["filledTrades"] == 2
    assert an["closedTrades"] == 1
    assert an["winRatePct"] == 100.0
    assert len(an["equityCurve"]) >= 2
    assert an["totalReturnPct"] > 0

    snap = export_paper_snapshot(db_path=db)
    assert len(snap["equityHistory"]) >= 2

    db2 = tmp_path / "pt_eq_restored.sqlite3"
    res = import_paper_snapshot(snap, db_path=db2, force=True, push_cloud=False)
    assert res["applied"] is True
    assert len(res["state"]["analytics"]["equityCurve"]) >= 2


def test_watchlist_toggle_alert_and_telegram_mocked(tmp_path: Path, monkeypatch):
    wl_file = tmp_path / "wl.json"
    t1 = wa.toggle_watchlist_symbol("TCB", path=wl_file)
    assert t1["starred"] is True
    assert "TCB" in t1["symbols"]

    wa.update_watchlist_alert("TCB", buy_alert_price=60_000.0, sl_alert_price=0.0, note="Test", path=wl_file)
    df = _mock_df(80, slope=0.001, base=40_000.0)
    ev = wa.evaluate_watchlist_with_signals(path=wl_file, ohlcv_loader_override=lambda _s: df)
    tcb_item = next(x for x in ev["items"] if x["symbol"] == "TCB")
    assert any("Chạm vùng Mua" in t for t in tcb_item["triggers"])

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot_test")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456")
    post_resp = MagicMock(ok=True, status_code=200)
    monkeypatch.setattr(wa.requests, "post", lambda *a, **kw: post_resp)
    sent = wa.scan_and_send_telegram_alerts(path=wl_file, force_notify=False, ohlcv_loader_override=lambda _s: df)
    assert sent["sent"] is True
    assert sent["triggeredCount"] >= 1


def test_peer_comparison_returns_same_sector_peers(monkeypatch):
    monkeypatch.setattr(wa, "_fetch_ratios_batch", lambda syms: {s: {"PRICE_TO_EARNINGS": 12.5, "PRICE_TO_BOOK": 1.8, "ROAE_TR_AVG5Q": 0.21, "MARKETCAP": 150e12} for s in syms})
    df = _mock_df(80, slope=0.002, base=50_000.0)
    res = wa.get_peer_comparison("FPT", ohlcv_loader_override=lambda _s: df)
    assert res["symbol"] == "FPT"
    assert len(res["peers"]) == 5
    assert res["peers"][0]["isTarget"] is True
    assert res["peers"][0]["pe"] == 12.5
    assert res["peers"][0]["roePct"] == 21.0
