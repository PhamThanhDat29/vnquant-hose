from __future__ import annotations

from unittest.mock import MagicMock, patch

import math
import numpy as np
import pandas as pd
import pytest

from src.data_loader import VN_TZ
from src.telegram_bot import (
    extract_symbols_from_text,
    generate_bot_reply,
    process_telegram_update,
)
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


def _mock_stock_df(sym: str = "FPT", n: int = 360) -> pd.DataFrame:
    dates = pd.date_range("2025-05-01", periods=n, freq="B", tz=VN_TZ)
    closes = [50_000.0 + i * 65.0 + math.sin(i / 6.0) * 1_600.0 for i in range(n)]
    return pd.DataFrame(
        {
            "date": dates,
            "open": [c * 0.996 for c in closes],
            "high": [c * 1.015 for c in closes],
            "low": [c * 0.985 for c in closes],
            "close": closes,
            "volume": [1_800_000.0] * n,
        }
    )


def test_extract_symbols_ignores_vietnamese_words_and_currency_vnd():
    assert extract_symbols_from_text("Ngắn hạn với 100 triệu VND nên mua mã nào?") == []
    assert extract_symbols_from_text("Giá mã VND và FPT hôm nay thế nào?") == ["VND", "FPT"]
    assert extract_symbols_from_text("/gia XYZ") == ["XYZ"]
    assert extract_symbols_from_text("So sánh HPG và MWG giúp tôi") == ["HPG", "MWG"]


def test_generate_bot_reply_covers_all_app_data_intents(tmp_path, monkeypatch):
    for env_k in ("GEMINI_API_KEYS", "GEMINI_API_KEY", "GEMINI_API_KEY_2", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(env_k, raising=False)
    empty_env = tmp_path / "no.env"
    df_fpt = _mock_stock_df("FPT", 360)
    df_hpg = _mock_stock_df("HPG", 360)

    def _mock_loader(sym, resolution="D", cache_dir="data_cache"):
        return df_hpg if sym.upper() == "HPG" else df_fpt

    def _mock_recs(horizon):
        return {
            "horizon": horizon,
            "horizonLabel": f"Mock {horizon}",
            "universeSource": "Rổ VN100 chính thức (HOSE)",
            "universeCount": 100,
            "totalAllocatedNavPct": 22,
            "recommendations": [
                {
                    "rank": 1,
                    "symbol": "SZC",
                    "signal": "MUA",
                    "score": 91.0,
                    "latestClose": 40000,
                    "dayChgPct": 1.8,
                    "navPct": 22,
                    "suggestedAllocVnd": 22000000,
                    "suggestedShares": 500,
                    "buyPriceLow": 39600,
                    "buyPriceHigh": 40800,
                    "stopLoss": 37200,
                    "bestStrategyName": "SuperTrend (ATR)",
                    "paramsLabel": "SuperTrend(10, 2.5×ATR)",
                    "totalRet": 24.5,
                    "bhRet": 6.1,
                    "winRate": 80.0,
                    "buyPriceNote": "Canh mua mở cửa",
                }
            ],
        }

    # 1. Help & Knowledge
    assert "VNQuant Bot" in generate_bot_reply("/help")
    assert "tăng trưởng kép" in generate_bot_reply("CAGR là gì?")
    assert "T+2.5" in generate_bot_reply("Quy tắc T+2.5 và biên độ trần sàn")

    # 2. Top 5 VN100
    top5_reply = generate_bot_reply("Ngắn hạn nên mua mã nào?", get_recommendations_fn=_mock_recs, env_path=empty_env)
    assert "SZC" in top5_reply and "22% NAV" in top5_reply and "100 mã" in top5_reply

    # 3. Price Snapshot
    price_reply = generate_bot_reply("/gia FPT", load_data_fn=_mock_loader, env_path=empty_env)
    assert "FPT" in price_reply and "RSI(14)" in price_reply and "SL -7%" in price_reply

    # 4. Optimize 1 stock
    opt_reply = generate_bot_reply("HPG có nên mua không? Khi nào bán?", load_data_fn=_mock_loader, env_path=empty_env)
    assert "TỐI ƯU HÓA CHIẾN LƯỢC — HPG" in opt_reply
    assert "Khi nào MUA" in opt_reply and "Khi nào BÁN" in opt_reply

    # 5. Pattern Analog Forecast
    pat_reply = generate_bot_reply("Dự đoán mẫu hình quá khứ FPT sắp tới", load_data_fn=_mock_loader, env_path=empty_env)
    assert "MẪU HÌNH QUÁ KHỨ — FPT" in pat_reply and "Xác suất tăng" in pat_reply

    # 6. Compare 2 stocks (deterministic without AI key)
    cmp_reply = generate_bot_reply("So sánh FPT và HPG", load_data_fn=_mock_loader, env_path=empty_env)
    assert "SO SÁNH FPT vs HPG" in cmp_reply

    # 6b. Hybrid AI Q&A path when Gemini key is configured (mocked)
    with patch("src.telegram_bot.get_ai_config", return_value={"configured": True, "provider": "gemini"}), \
         patch("src.telegram_bot.answer_with_ai", return_value="<b>AI:</b> FPT và HPG cùng triển vọng.") as p_ai:
        ai_cmp = generate_bot_reply("So sánh FPT và HPG", get_macro_fn=lambda: {}, load_data_fn=_mock_loader)
        assert "AI:" in ai_cmp and p_ai.call_count == 1

    # 7. Real-Time Macro & Foreign Flow
    mock_macro = {
        "updatedAt": "2026-12-09 16:40:00",
        "regime": {
            "score": 68.5,
            "code": "bullish",
            "label": "THUẬN LỢI (Risk-On)",
            "recommendedMaxNavPct": 90,
            "summaryText": "Điểm vĩ mô đạt 68/100.",
            "highlights": [],
        },
        "vnindex": {"close": 1275.4, "dayChgPct": 0.9, "trendLabel": "Uptrend"},
        "market": {
            "advancers": 62,
            "decliners": 25,
            "breadthPct": 71.3,
            "totalValueBn": 18500.0,
            "foreignBuyBn": 900.0,
            "foreignSellBn": 650.0,
            "foreignNetBn": 250.0,
            "topForeignBuy": [{"symbol": "FPT", "netBn": 120.0}],
            "topForeignSell": [{"symbol": "HPG", "netBn": -40.0}],
        },
        "vcbFx": {"sell": 26140.0},
        "macro": {"dxy": {"label": "Chỉ số USD (DXY)", "price": 104.5, "chg20dPct": 1.2}},
        "news": {
            "sentimentLabel": "Tích cực",
            "items": [{"source": "CafeF", "title": "Khối ngoại mua ròng mạnh FPT", "sentiment": "Tích cực"}],
        },
    }
    macro_reply1 = generate_bot_reply("/vimo", get_macro_fn=lambda: mock_macro, env_path=empty_env)
    macro_reply2 = generate_bot_reply("Khối ngoại hôm nay mua bán gì?", get_macro_fn=lambda: mock_macro, env_path=empty_env)
    assert "VĨ MÔ" in macro_reply1
    assert "90% NAV" in macro_reply1 and "FPT(+120.0tỷ)" in macro_reply2

    # 7b. Policy, Commodities/Crypto & Deep Stock Analysis
    rich_macro = {
        **mock_macro,
        "govPolicy": {
            "usIndicators": {
                "fedFunds": {"value": 3.88, "date": "2026-11-01"},
                "usCpiYoY": {"value": 2.65, "prev": 2.75, "date": "2026-10-01"},
                "yieldCurve10y2y": {"value": 0.18, "inverted": False, "date": "2026-12-08"},
            },
            "vnHeadlines": [{"source": "NHNN", "title": "NHNN giữ ổn định lãi suất điều hành", "sentiment": "Tích cực"}],
            "usHeadlines": [{"source": "Fed Monetary", "title": "FOMC statement", "sentiment": "Trung tính"}],
        },
        "commodities": {"gold": {"label": "Vàng", "price": 2700.0, "dayChgPct": 0.5, "chg20dPct": 3.2}},
        "crypto": {"btc": {"label": "Bitcoin", "price": 50000.0, "dayChgPct": 1.2, "chg20dPct": 6.5}},
        "globalSectors": {"xlk": {"symbol": "XLK", "label": "Công nghệ Mỹ (XLK)", "price": 159.5, "dayChgPct": 0.4, "chg20dPct": 4.1}},
    }
    pol_reply = generate_bot_reply("Chính sách tiền tệ Fed và NHNN thế nào?", get_macro_fn=lambda: rich_macro, use_ai=False)
    assert "3.88%" in pol_reply and "NHNN" in pol_reply
    hh_reply = generate_bot_reply("/hanghoa", get_macro_fn=lambda: rich_macro, use_ai=False)
    assert "50,000.00" in hh_reply and "XLK" in hh_reply
    deep_fpt = generate_bot_reply(
        "Phân tích FPT và cổ phiếu cùng ngành thế giới",
        get_macro_fn=lambda: rich_macro,
        load_data_fn=_mock_loader,
        use_ai=False,
    )
    assert "PHÂN TÍCH ĐA CHIỀU — FPT" in deep_fpt and "XLK" in deep_fpt

    # 8. Unrelated fallback
    fb_reply = generate_bot_reply("Hôm nay thời tiết thế nào?", use_ai=False)
    assert "/top5" in fb_reply and "/gia FPT" in fb_reply


def test_process_telegram_update_whitelist_and_reply():
    df_fpt = _mock_stock_df("FPT", 360)
    unauth = process_telegram_update(
        {"message": {"chat": {"id": 999, "type": "private"}, "text": "/gia FPT"}},
        bot_token="123:ABC",
        allowed_chat_ids={"1685834846"},
        load_data_fn=lambda *a, **kw: df_fpt,
    )
    assert unauth and unauth["skipped"] is True

    mock_post = MagicMock()
    mock_post.status_code = 200
    mock_post.json.return_value = {"ok": True}
    with (
        patch("src.telegram_notifier.requests.post", return_value=mock_post) as p_post,
    ):
        res = process_telegram_update(
            {"message": {"chat": {"id": 1685834846, "type": "private"}, "text": "/gia FPT"}},
            bot_token="123:ABC",
            allowed_chat_ids={"1685834846"},
            load_data_fn=lambda *a, **kw: df_fpt,
        )
        assert res and res["ok"] is True
        # At least sendChatAction + sendMessage called
        assert p_post.call_count >= 2

        # Group chat with unknown negative chat_id must reply when @bot is mentioned
        p_post.reset_mock()
        grp_res = process_telegram_update(
            {
                "message": {
                    "message_id": 77,
                    "chat": {"id": -100999888, "type": "supergroup"},
                    "text": "@Phimlenh29794_Bot /gia FPT",
                    "entities": [{"type": "mention", "offset": 0, "length": 18}],
                }
            },
            bot_token="123:ABC",
            allowed_chat_ids={"1685834846"},
            bot_username="Phimlenh29794_Bot",
            bot_id=9249987391,
            load_data_fn=lambda *a, **kw: df_fpt,
        )
        assert grp_res and grp_res["ok"] is True
        sent_json = p_post.call_args_list[-1].kwargs["json"]
        assert sent_json["reply_to_message_id"] == 77

        # Group chatter without @mention/command/reply must be ignored
        ign = process_telegram_update(
            {"message": {"message_id": 78, "chat": {"id": -100999888, "type": "group"}, "text": "Nói chuyện phiếm"}},
            bot_token="123:ABC",
            allowed_chat_ids={"1685834846"},
            bot_username="Phimlenh29794_Bot",
            bot_id=9249987391,
            load_data_fn=lambda *a, **kw: df_fpt,
        )
        assert ign and ign["reason"] == "group_not_addressed"

        # Inline query support
        p_post.reset_mock()
        iq_res = process_telegram_update(
            {"inline_query": {"id": "iq123", "query": "/gia FPT"}},
            bot_token="123:ABC",
            bot_username="Phimlenh29794_Bot",
            load_data_fn=lambda *a, **kw: df_fpt,
        )
        assert iq_res and iq_res["ok"] is True
        assert "answerInlineQuery" in p_post.call_args_list[-1].args[0]
