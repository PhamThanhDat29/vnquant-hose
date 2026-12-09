from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.telegram_notifier import (
    TelegramError,
    _split_message,
    detect_latest_chat_id,
    format_recommendations_message,
    format_scanner_message,
    send_telegram_message,
)


def test_split_message_and_send_multiple_chunks():
    """Verify long messages split cleanly and send_telegram_message posts each chunk."""
    lines = [f"Line {i}: FPT MUA @ 50,000" for i in range(250)]
    long_text = "\n".join(lines)
    chunks = _split_message(long_text, max_len=1000)
    assert len(chunks) > 2
    assert all(len(c) <= 1000 for c in chunks)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"ok": True, "result": {"message_id": 1}}

    with patch("src.telegram_notifier.requests.post", return_value=mock_resp) as mock_post:
        res = send_telegram_message(
            "\n".join(["Hello"] * 1200),
            bot_token="123:ABC",
            chat_id="999",
        )
        assert res["ok"] is True
        assert res["messagesSent"] == mock_post.call_count
        assert res["messagesSent"] >= 2
        assert res["chatId"] == "999"


def test_detect_latest_chat_id_success_and_empty_error():
    """Verify getUpdates parsing for latest Chat ID and clear Vietnamese error when empty."""
    resp_ok = MagicMock()
    resp_ok.status_code = 200
    resp_ok.json.return_value = {
        "ok": True,
        "result": [
            {"update_id": 1, "message": {"chat": {"id": 111, "first_name": "Old"}}},
            {"update_id": 2, "message": {"chat": {"id": 888999, "first_name": "Dat", "last_name": "Pham"}}},
        ],
    }
    with patch("src.telegram_notifier.requests.get", return_value=resp_ok):
        out = detect_latest_chat_id(bot_token="123:ABC")
        assert out["chatId"] == "888999"
        assert "Dat" in out["chatName"]

    resp_empty = MagicMock()
    resp_empty.status_code = 200
    resp_empty.json.return_value = {"ok": True, "result": []}
    with patch("src.telegram_notifier.requests.get", return_value=resp_empty):
        with pytest.raises(TelegramError, match="/start"):
            detect_latest_chat_id(bot_token="123:ABC")


def test_missing_telegram_credentials_raises(monkeypatch, tmp_path):
    """Verify clear error when token or chat_id is missing."""
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(TelegramError, match="TELEGRAM_BOT_TOKEN"):
        send_telegram_message("test")

    with pytest.raises(TelegramError, match="TELEGRAM_CHAT_ID"):
        send_telegram_message("test", bot_token="123:ABC")


def test_format_recommendations_and_scanner_escape_html():
    """Verify HTML entity escaping and key portfolio fields in formatted Telegram reports."""
    rec_payload = {
        "horizon": "short",
        "horizonLabel": "Ngắn hạn (3 tháng)",
        "universeSource": "Watchlist + Rổ 15 mã HOSE",
        "universeCount": 15,
        "totalAllocatedNavPct": 20,
        "recommendations": [
            {
                "rank": 1,
                "symbol": "FPT",
                "signal": "MUA",
                "score": 92.4,
                "latestClose": 50000,
                "dayChgPct": 2.5,
                "navPct": 20,
                "suggestedAllocVnd": 20000000,
                "suggestedShares": 400,
                "buyPriceLow": 49500,
                "buyPriceHigh": 51000,
                "stopLoss": 46500,
                "bestStrategyName": "Trend Pullback <SMA+RSI>",
                "paramsLabel": "SMA100 & RSI <= 30",
                "totalRet": 18.4,
                "bhRet": 5.2,
                "winRate": 75.0,
                "buyPriceNote": "Canh mua quanh tham chiếu",
            }
        ],
    }
    rec_text = format_recommendations_message([rec_payload])
    assert "20% NAV" in rec_text
    assert "49,500 – 51,000" in rec_text
    assert "46,500" in rec_text
    assert "&lt;SMA+RSI&gt;" in rec_text
    assert "RSI &lt;= 30" in rec_text
    assert "🟢 MUA" in rec_text

    scan_rows = [
        {
            "symbol": "VCB",
            "isIndex": False,
            "date": "2026-12-09",
            "close": 48800,
            "dayChg": 1.2,
            "signal": "MUA",
            "winRate": 66.7,
            "totalRet": 14.5,
            "stopLoss": 45384,
            "suggestedShares": 1000,
            "error": None,
        },
        {
            "symbol": "VNINDEX",
            "isIndex": True,
            "date": "2026-12-09",
            "close": 1265.5,
            "dayChg": -0.3,
            "signal": "GIỮ",
            "winRate": 50.0,
            "totalRet": 4.2,
            "stopLoss": None,
            "suggestedShares": None,
            "error": None,
        },
    ]
    scan_text = format_scanner_message(scan_rows, strategy_name="SMA <Fast/Slow>", resolution="D")
    assert "🟢 MUA <b>VCB</b>" in scan_text
    assert "1,000 CP" in scan_text
    assert "SMA &lt;Fast/Slow&gt;" in scan_text
    assert "Chỉ số" in scan_text
