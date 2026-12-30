from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.offhours_research import build_offhours_research_and_plan, classify_vn_market_session
from src.paper_trading import (
    export_paper_snapshot,
    get_auto_trade_runtime,
    get_paper_portfolio_state,
    import_paper_snapshot,
    init_paper_db,
    reset_paper_account,
    run_offhours_research_cycle,
    start_auto_trade_daemon,
    stop_auto_trade_daemon,
    update_auto_trade_config,
)


def _mock_df(n: int = 240, slope: float = 0.0020, base: float = 35_000.0) -> pd.DataFrame:
    dates = pd.date_range("2025-06-01", periods=n, freq="B", tz="Asia/Ho_Chi_Minh")
    closes = np.array([base * ((1.0 + slope) ** i) * (1.0 + 0.012 * math.sin(i / 10.0)) for i in range(n)], dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes * 0.996,
            "high": closes * 1.012,
            "low": closes * 0.988,
            "close": closes,
            "volume": np.full(n, 2_500_000.0, dtype=float),
        }
    )


def test_classify_vn_market_session_all_phases():
    # Monday 2026-04-20 in Vietnam time
    s_night = classify_vn_market_session(dt.datetime(2026, 4, 20, 3, 15))
    assert s_night["code"] == "STANDBY_NIGHT"
    assert s_night["isActiveWindow"] is False
    assert s_night["shouldTrade"] is False
    assert s_night["shouldResearch"] is False

    s_pre = classify_vn_market_session(dt.datetime(2026, 4, 20, 7, 30))
    assert s_pre["code"] == "PRE_MARKET_RESEARCH"
    assert s_pre["isActiveWindow"] is True
    assert s_pre["shouldTrade"] is False
    assert s_pre["shouldResearch"] is True

    s_live_am = classify_vn_market_session(dt.datetime(2026, 4, 20, 10, 15))
    assert s_live_am["code"] == "LIVE_TRADING"
    assert s_live_am["isMarketOpen"] is True
    assert s_live_am["shouldTrade"] is True
    assert s_live_am["shouldResearch"] is False

    s_mid = classify_vn_market_session(dt.datetime(2026, 4, 20, 12, 10))
    assert s_mid["code"] == "MIDDAY_REVIEW"
    assert s_mid["shouldTrade"] is False
    assert s_mid["shouldResearch"] is True

    s_live_pm = classify_vn_market_session(dt.datetime(2026, 4, 20, 13, 45))
    assert s_live_pm["code"] == "LIVE_TRADING"
    assert s_live_pm["shouldTrade"] is True

    s_post = classify_vn_market_session(dt.datetime(2026, 4, 20, 16, 30))
    assert s_post["code"] == "POST_MARKET_RESEARCH"
    assert s_post["shouldTrade"] is False
    assert s_post["shouldResearch"] is True

    # Saturday 10:00 -> within 07:00-19:00 active window -> off-hours research
    s_wknd = classify_vn_market_session(dt.datetime(2026, 4, 25, 10, 0))
    assert s_wknd["code"] == "POST_MARKET_RESEARCH"
    assert s_wknd["shouldTrade"] is False
    assert s_wknd["shouldResearch"] is True

    # Late evening 20:00 -> night standby
    s_late = classify_vn_market_session(dt.datetime(2026, 4, 20, 20, 0))
    assert s_late["code"] == "STANDBY_NIGHT"


def test_default_auto_trade_enabled_and_07_19_schedule(tmp_path: Path):
    db = tmp_path / "pt_default.sqlite3"
    init_paper_db(db)
    st = get_paper_portfolio_state(db_path=db, skip_cloud_pull=True)
    cfg = st["autoConfig"]
    assert cfg["enabled"] is True
    assert cfg["activeStartHour"] == 7
    assert cfg["activeEndHour"] == 19
    assert cfg["offhoursResearch"] is True
    assert "marketSession" in st
    assert st["marketSession"]["code"] in {
        "STANDBY_NIGHT",
        "PRE_MARKET_RESEARCH",
        "LIVE_TRADING",
        "MIDDAY_REVIEW",
        "POST_MARKET_RESEARCH",
    }

    # Updating schedule persists properly
    cfg2 = update_auto_trade_config({"activeStartHour": 8, "activeEndHour": 18, "offhoursResearch": True}, db_path=db)
    assert cfg2["activeStartHour"] == 8
    assert cfg2["activeEndHour"] == 18


def test_offhours_research_cycle_persists_and_survives_snapshot(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    db = tmp_path / "pt_research.sqlite3"
    reset_paper_account(500_000_000.0, db_path=db)
    update_auto_trade_config({"watchlistCsv": "FPT,VCB", "enabled": True}, db_path=db)

    df_up = _mock_df(240, slope=0.0022, base=40_000.0)
    vni_up = _mock_df(240, slope=0.0010, base=1_200.0)
    fake_macro = {
        "updatedAt": "08:00:00 • 20/04/2026",
        "items": [
            {"symbol": "VNINDEX", "label": "VNINDEX", "group": "VN", "price": 1280.5, "pctChange": 0.85},
            {"symbol": "^GSPC", "label": "S&P 500", "group": "GLOBAL", "price": 5600.0, "pctChange": 0.65},
        ],
    }
    fake_news = [
        {"title": "FPT báo lãi tăng trưởng kỷ lục quý mới", "source": "VNDirect", "date": "2026-04-20", "url": "", "symbol": "FPT", "sentiment": "positive"},
        {"title": "Khối ngoại mua ròng trở lại nhóm ngân hàng", "source": "CafeF", "date": "2026-04-20", "url": "", "symbol": "VCB", "sentiment": "positive"},
    ]
    pre_sess = classify_vn_market_session(dt.datetime(2026, 4, 20, 8, 0))

    res = run_offhours_research_cycle(
        db_path=db,
        session_override=pre_sess,
        ohlcv_loader_override=lambda sym: vni_up if sym == "VNINDEX" else df_up,
        macro_override=fake_macro,
        news_override=fake_news,
    )
    rep = res["report"]
    assert rep["sessionCode"] == "PRE_MARKET_RESEARCH"
    assert len(rep["newsDigest"]) == 2
    assert isinstance(rep["strategyThesis"], str) and len(rep["strategyThesis"]) > 20
    assert len(rep["plannedBuys"]) >= 1
    assert rep["plannedBuys"][0]["qty"] >= 100 and rep["plannedBuys"][0]["qty"] % 100 == 0

    st = res["state"]
    assert st["latestResearch"] is not None
    assert st["latestResearch"]["sessionCode"] == "PRE_MARKET_RESEARCH"
    assert any(l["action"] == "RESEARCH" for l in st["autoLogs"])

    # Snapshot export & import into a fresh DB must preserve latestResearch & schedule
    snap = export_paper_snapshot(db_path=db)
    assert snap["latestResearch"]["sessionCode"] == "PRE_MARKET_RESEARCH"
    assert snap["autoConfig"]["activeStartHour"] == 7
    assert snap["autoConfig"]["activeEndHour"] == 19

    db2 = tmp_path / "pt_restored.sqlite3"
    init_paper_db(db2)
    imp = import_paper_snapshot(snap, db_path=db2, force=True, push_cloud=False)
    assert imp["applied"] is True
    assert imp["state"]["latestResearch"]["sessionCode"] == "PRE_MARKET_RESEARCH"
    assert len(imp["state"]["latestResearch"]["plannedBuys"]) == len(rep["plannedBuys"])


def test_daemon_runs_offhours_research_outside_hose_hours(tmp_path: Path, monkeypatch):
    import time
    import src.offhours_research as ohr

    monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(ohr, "fetch_global_and_vn_macro_tape", lambda force_refresh=False: {"updatedAt": "16:15", "items": []})
    monkeypatch.setattr(ohr, "fetch_market_and_stock_news", lambda syms, limit=10: [])

    db = tmp_path / "pt_daemon_offhours.sqlite3"
    reset_paper_account(500_000_000.0, db_path=db)
    update_auto_trade_config({"watchlistCsv": "FPT", "enabled": True, "offhoursResearch": True}, db_path=db)
    df_up = _mock_df(240, slope=0.0020, base=40_000.0)
    vni_up = _mock_df(240, slope=0.0010, base=1_200.0)
    post_sess = classify_vn_market_session(dt.datetime(2026, 4, 20, 16, 15))

    try:
        start_auto_trade_daemon(
            db_path=db,
            interval_override_sec=0.25,
            session_override=post_sess,
            ohlcv_loader_override=lambda sym: vni_up if sym == "VNINDEX" else df_up,
        )
        deadline = time.monotonic() + 8.0
        rt = get_auto_trade_runtime()
        while time.monotonic() < deadline and rt.get("lastResearchAt") is None:
            time.sleep(0.15)
            rt = get_auto_trade_runtime()

        assert rt["workerRunning"] is True
        assert rt["currentPhase"] == "POST_MARKET_RESEARCH"
        assert rt["lastResearchAt"] is not None
        st = get_paper_portfolio_state(db_path=db, skip_cloud_pull=True)
        assert st["latestResearch"] is not None
        assert st["latestResearch"]["sessionCode"] == "POST_MARKET_RESEARCH"
    finally:
        stop_auto_trade_daemon(timeout=3.0)
