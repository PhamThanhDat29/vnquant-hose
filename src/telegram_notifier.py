from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any, Optional, Union

import requests

TELEGRAM_API_BASE = "https://api.telegram.org"


class TelegramError(RuntimeError):
    """Raised when Telegram Bot API configuration or delivery fails."""


def _load_local_env(env_path: Union[str, Path] = ".env") -> dict[str, str]:
    """Parse key=value pairs from a local .env file without overriding os.environ."""
    p = Path(env_path)
    if not p.exists():
        return {}
    parsed: dict[str, str] = {}
    for raw_line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key:
            parsed[key] = val
    return parsed


def get_telegram_credentials(
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
    env_path: Union[str, Path] = ".env",
) -> tuple[str, str]:
    """Resolve (bot_token, chat_id) from explicit args -> os.environ -> local .env."""
    file_env = _load_local_env(env_path)
    token = (
        (bot_token or "").strip()
        or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        or file_env.get("TELEGRAM_BOT_TOKEN", "").strip()
    )
    cid = (
        (chat_id or "").strip()
        or os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        or file_env.get("TELEGRAM_CHAT_ID", "").strip()
    )
    return token, cid


def telegram_env_status(env_path: Union[str, Path] = ".env") -> dict[str, bool]:
    """Return boolean server configuration flags without exposing secret values."""
    token, cid = get_telegram_credentials(env_path=env_path)
    return {
        "configured": bool(token and cid),
        "hasToken": bool(token),
        "hasChatId": bool(cid),
    }


def _split_message(text: str, max_len: int = 3900) -> list[str]:
    """Split a long Telegram message cleanly on newline boundaries."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_len:
        return [cleaned]

    chunks: list[str] = []
    cur_lines: list[str] = []
    cur_len = 0

    for line in cleaned.splitlines():
        line_len = len(line) + 1
        if len(line) > max_len:
            if cur_lines:
                chunks.append("\n".join(cur_lines))
                cur_lines = []
                cur_len = 0
            for idx in range(0, len(line), max_len):
                chunks.append(line[idx : idx + max_len])
            continue

        if cur_len + line_len > max_len and cur_lines:
            chunks.append("\n".join(cur_lines))
            cur_lines = [line]
            cur_len = len(line)
        else:
            cur_lines.append(line)
            cur_len = line_len if not cur_len else cur_len + line_len

    if cur_lines:
        chunks.append("\n".join(cur_lines))
    return chunks


def send_telegram_message(
    text: str,
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
    parse_mode: str = "HTML",
    timeout: int = 15,
) -> dict[str, Any]:
    """Send one or more Telegram messages using Bot API sendMessage."""
    token, cid = get_telegram_credentials(bot_token=bot_token, chat_id=chat_id)
    if not token:
        raise TelegramError("Thiếu TELEGRAM_BOT_TOKEN. Hãy tạo Bot với @BotFather và nhập Token.")
    if not cid:
        raise TelegramError(
            "Thiếu TELEGRAM_CHAT_ID. Hãy nhắn /start cho Bot rồi bấm 'Tự lấy Chat ID'."
        )

    chunks = _split_message(text)
    if not chunks:
        raise TelegramError("Nội dung tin nhắn trống.")

    url = f"{TELEGRAM_API_BASE}/bot{token}/sendMessage"
    for chunk in chunks:
        try:
            resp = requests.post(
                url,
                json={
                    "chat_id": cid,
                    "text": chunk,
                    "parse_mode": parse_mode,
                    "disable_web_page_preview": True,
                },
                timeout=timeout,
            )
            data = resp.json()
        except requests.RequestException as exc:
            raise TelegramError(f"Lỗi kết nối Telegram API: {exc}") from exc
        except ValueError as exc:
            raise TelegramError(f"Telegram phản hồi không hợp lệ (HTTP {resp.status_code}).") from exc

        if resp.status_code >= 400 or not data.get("ok"):
            desc = data.get("description") or f"HTTP {resp.status_code}"
            raise TelegramError(f"Telegram từ chối gửi tin: {desc}")

    return {"ok": True, "messagesSent": len(chunks), "chatId": cid}


def detect_latest_chat_id(
    bot_token: Optional[str] = None, timeout: int = 15
) -> dict[str, str]:
    """Fetch recent getUpdates events and extract the most recent sender/group Chat ID."""
    token, _ = get_telegram_credentials(bot_token=bot_token)
    if not token:
        raise TelegramError("Vui lòng nhập Bot Token trước khi dò Chat ID.")

    url = f"{TELEGRAM_API_BASE}/bot{token}/getUpdates"
    try:
        resp = requests.get(url, params={"limit": 20}, timeout=timeout)
        data = resp.json()
    except requests.RequestException as exc:
        raise TelegramError(f"Không thể kết nối Telegram API: {exc}") from exc
    except ValueError as exc:
        raise TelegramError(f"Telegram phản hồi không hợp lệ (HTTP {resp.status_code}).") from exc

    if resp.status_code >= 400 or not data.get("ok"):
        desc = data.get("description") or f"HTTP {resp.status_code}"
        raise TelegramError(f"Bot Token không hợp lệ hoặc bị từ chối: {desc}")

    updates = data.get("result") or []
    for upd in reversed(updates):
        msg = (
            upd.get("message")
            or upd.get("edited_message")
            or upd.get("channel_post")
            or upd.get("my_chat_member")
        )
        if not isinstance(msg, dict):
            continue
        chat = msg.get("chat")
        if isinstance(chat, dict) and chat.get("id") is not None:
            title = (
                chat.get("title")
                or " ".join(p for p in [chat.get("first_name"), chat.get("last_name")] if p)
                or chat.get("username")
                or str(chat["id"])
            )
            return {"chatId": str(chat["id"]), "chatName": str(title)}

    raise TelegramError(
        "Chưa thấy tin nhắn nào gửi tới Bot. Hãy mở Telegram, tìm Bot của bạn và bấm /start trước rồi thử lại."
    )


def send_telegram_chat_action(
    chat_id: str,
    action: str = "typing",
    bot_token: Optional[str] = None,
    timeout: int = 8,
) -> None:
    """Best-effort typing indicator so the user sees the bot is analyzing."""
    token, cid = get_telegram_credentials(bot_token=bot_token, chat_id=chat_id)
    if not token or not cid:
        return
    try:
        requests.post(
            f"{TELEGRAM_API_BASE}/bot{token}/sendChatAction",
            json={"chat_id": cid, "action": action},
            timeout=timeout,
        )
    except Exception:
        pass


def set_telegram_webhook(
    webhook_url: str,
    bot_token: Optional[str] = None,
    secret_token: Optional[str] = None,
    timeout: int = 15,
) -> dict[str, Any]:
    """Register a public HTTPS Webhook URL with Telegram Bot API."""
    token, _ = get_telegram_credentials(bot_token=bot_token)
    if not token:
        raise TelegramError("Thiếu TELEGRAM_BOT_TOKEN để cài đặt Webhook.")
    clean_url = (webhook_url or "").strip()
    if not clean_url.startswith("https://"):
        raise TelegramError("Webhook URL bắt buộc phải dùng HTTPS.")

    payload: dict[str, Any] = {
        "url": clean_url,
        "drop_pending_updates": False,
        "allowed_updates": ["message", "edited_message"],
    }
    if secret_token and secret_token.strip():
        payload["secret_token"] = secret_token.strip()

    try:
        resp = requests.post(
            f"{TELEGRAM_API_BASE}/bot{token}/setWebhook",
            json=payload,
            timeout=timeout,
        )
        data = resp.json()
    except requests.RequestException as exc:
        raise TelegramError(f"Lỗi kết nối Telegram API khi setWebhook: {exc}") from exc
    except ValueError as exc:
        raise TelegramError(f"Telegram phản hồi không hợp lệ (HTTP {resp.status_code}).") from exc

    if resp.status_code >= 400 or not data.get("ok"):
        desc = data.get("description") or f"HTTP {resp.status_code}"
        raise TelegramError(f"Không thể bật Webhook: {desc}")

    return {"ok": True, "webhookUrl": clean_url, "description": data.get("description", "Webhook was set")}


def get_telegram_webhook_info(
    bot_token: Optional[str] = None, timeout: int = 15
) -> dict[str, Any]:
    """Inspect current Telegram Bot Webhook status via getWebhookInfo."""
    token, _ = get_telegram_credentials(bot_token=bot_token)
    if not token:
        raise TelegramError("Thiếu TELEGRAM_BOT_TOKEN để kiểm tra Webhook.")
    try:
        resp = requests.get(f"{TELEGRAM_API_BASE}/bot{token}/getWebhookInfo", timeout=timeout)
        data = resp.json()
    except requests.RequestException as exc:
        raise TelegramError(f"Lỗi kết nối Telegram API: {exc}") from exc
    except ValueError as exc:
        raise TelegramError(f"Telegram phản hồi không hợp lệ (HTTP {resp.status_code}).") from exc

    if resp.status_code >= 400 or not data.get("ok"):
        desc = data.get("description") or f"HTTP {resp.status_code}"
        raise TelegramError(f"Lỗi getWebhookInfo: {desc}")

    res = data.get("result") or {}
    return {
        "ok": True,
        "url": res.get("url", ""),
        "pendingUpdateCount": int(res.get("pending_update_count", 0)),
        "lastErrorMessage": res.get("last_error_message", ""),
    }


def set_telegram_bot_commands(
    bot_token: Optional[str] = None, timeout: int = 15
) -> dict[str, Any]:
    """Register the '/' slash command menu inside Telegram Bot UI."""
    token, _ = get_telegram_credentials(bot_token=bot_token)
    if not token:
        raise TelegramError("Thiếu TELEGRAM_BOT_TOKEN để đăng ký menu lệnh.")

    commands = [
        {"command": "top5", "description": "Top 5 cổ phiếu VN100 tối ưu (Ngắn hạn)"},
        {"command": "nganhan", "description": "Top 5 VN100 Ngắn hạn (3 tháng)"},
        {"command": "trunghan", "description": "Top 5 VN100 Trung hạn (1 năm)"},
        {"command": "daihan", "description": "Top 5 VN100 Dài hạn (3 năm)"},
        {"command": "gia", "description": "Xem giá & kỹ thuật 1 mã (VD: /gia FPT)"},
        {"command": "toiuu", "description": "Tìm chiến lược tối ưu & điểm mua/bán (VD: /toiuu HPG)"},
        {"command": "dudoan", "description": "Mẫu hình quá khứ & dự phóng (VD: /dudoan VCB)"},
        {"command": "quet", "description": "Quét tín hiệu Watchlist hiện tại"},
        {"command": "help", "description": "Xem hướng dẫn & các câu hỏi mẫu"},
    ]
    try:
        resp = requests.post(
            f"{TELEGRAM_API_BASE}/bot{token}/setMyCommands",
            json={"commands": commands},
            timeout=timeout,
        )
        data = resp.json()
    except requests.RequestException as exc:
        raise TelegramError(f"Lỗi kết nối Telegram API khi setMyCommands: {exc}") from exc
    except ValueError as exc:
        raise TelegramError(f"Telegram phản hồi không hợp lệ (HTTP {resp.status_code}).") from exc

    if resp.status_code >= 400 or not data.get("ok"):
        desc = data.get("description") or f"HTTP {resp.status_code}"
        raise TelegramError(f"Không thể đăng ký menu lệnh: {desc}")

    return {"ok": True, "commandsCount": len(commands)}


def _sig_emoji(sig: str) -> str:
    if sig == "MUA":
        return "🟢 MUA"
    if sig == "BÁN":
        return "🔴 BÁN"
    return "⚪ GIỮ"


def _fmt_num(val: float) -> str:
    return f"{int(round(float(val))):,}"


def format_recommendations_message(
    payloads: list[dict[str, Any]],
    app_url: str = "https://vnquant-hose.onrender.com",
) -> str:
    """Format optimized Top-5 recommendations across one or more horizons into Telegram HTML."""
    if not payloads:
        return "VNQuant: Chưa có dữ liệu đề xuất cổ phiếu."

    sections: list[str] = [
        "<b>📊 VNQuant — ĐỀ XUẤT TOP 5 CỔ PHIẾU TỐI ƯU HOÁ</b>",
    ]
    first = payloads[0]
    src = html.escape(str(first.get("universeSource", "Rổ HOSE thanh khoản cao")))
    sections.append(f"<i>Phạm vi: {src} ({int(first.get('universeCount', 0))} mã)</i>")

    for payload in payloads:
        h_label = html.escape(str(payload.get("horizonLabel", payload.get("horizon", ""))))
        alloc_total = int(payload.get("totalAllocatedNavPct", 0))
        lines: list[str] = [
            f"\n<b>━━ {h_label} (Tổng phân bổ: {alloc_total}% NAV) ━━</b>"
        ]
        recs = payload.get("recommendations") or []
        if not recs:
            lines.append("• Không có ứng viên đạt điều kiện.")
        for item in recs:
            sym = html.escape(str(item.get("symbol", "")))
            sig = str(item.get("signal", "GIỮ"))
            sig_tag = _sig_emoji(sig)
            close_px = _fmt_num(item.get("latestClose", 0))
            day_chg = float(item.get("dayChgPct", 0.0))
            nav_pct = int(item.get("navPct", 0))
            alloc_vnd = _fmt_num(item.get("suggestedAllocVnd", 0))
            shares = _fmt_num(item.get("suggestedShares", 0))
            buy_lo = _fmt_num(item.get("buyPriceLow", 0))
            buy_hi = _fmt_num(item.get("buyPriceHigh", 0))
            stop_loss = _fmt_num(item.get("stopLoss", 0))
            strat_name = html.escape(str(item.get("bestStrategyName", "")))
            params_lbl = html.escape(str(item.get("paramsLabel", "")))
            tot_ret = float(item.get("totalRet", 0.0))
            bh_ret = float(item.get("bhRet", 0.0))
            win_rate = float(item.get("winRate", 0.0))
            note = html.escape(str(item.get("buyPriceNote", "")))

            nav_txt = f"<b>{nav_pct}% NAV</b> ({alloc_vnd}đ • {shares} CP)" if nav_pct > 0 else "<b>0% NAV (Chờ)</b>"
            lines.append(
                f"<b>#{item.get('rank')} {sym}</b> — {sig_tag} • Điểm {float(item.get('score', 0)):.0f}/100\n"
                f"• Giá: <code>{close_px}</code> ({day_chg:+.2f}%) | SL -7%: <code>{stop_loss}</code>\n"
                f"• Tỷ trọng: {nav_txt}\n"
                f"• Vùng mua: <code>{buy_lo} – {buy_hi}</code> ({note})\n"
                f"• Tối ưu: {strat_name} (<i>{params_lbl}</i>) → <b>{tot_ret:+.1f}%</b> (B&amp;H {bh_ret:+.1f}%, Win {win_rate:.0f}%)"
            )
        sections.append("\n".join(lines))

    sections.append(
        f"\n🌐 Xem biểu đồ chi tiết: {html.escape(app_url)}\n"
        "<i>Lưu ý: Tín hiệu định lượng chỉ mang tính tham khảo kỹ thuật, không phải khuyến nghị đầu tư.</i>"
    )
    return "\n".join(sections)


def format_scanner_message(
    rows: list[dict[str, Any]],
    strategy_name: str,
    resolution: str = "D",
    app_url: str = "https://vnquant-hose.onrender.com",
) -> str:
    """Format Watchlist BUY/SELL/HOLD scan results into Telegram HTML."""
    res_label = "Tuần" if resolution == "W" else ("Tháng" if resolution == "M" else "Ngày")
    strat_esc = html.escape(strategy_name)
    valid_rows = [r for r in rows if not r.get("error")]
    priority = {"MUA": 0, "BÁN": 1, "GIỮ": 2}
    ordered = sorted(
        valid_rows,
        key=lambda r: (priority.get(str(r.get("signal", "GIỮ")), 3), -float(r.get("totalRet", 0.0))),
    )

    latest_date = max((str(r.get("date", "")) for r in ordered), default="")
    lines: list[str] = [
        f"<b>🔍 VNQuant — QUÉT TÍN HIỆU WATCHLIST ({html.escape(latest_date)})</b>",
        f"<i>Chiến lược: {strat_esc} • Khung {res_label}</i>\n",
    ]
    if not ordered:
        lines.append("Không có mã nào trả về dữ liệu hợp lệ.")
    for r in ordered:
        sym = html.escape(str(r.get("symbol", "")))
        sig = str(r.get("signal", "GIỮ"))
        close_px = (
            f"{float(r['close']):,.2f}" if r.get("isIndex") else _fmt_num(r.get("close", 0))
        )
        day_chg = float(r.get("dayChg", 0.0))
        tot_ret = float(r.get("totalRet", 0.0))
        win_rate = float(r.get("winRate", 0.0))
        sl_txt = f"SL {_fmt_num(r['stopLoss'])}" if r.get("stopLoss") else "Chỉ số"
        shares_txt = f" • Gợi ý {_fmt_num(r['suggestedShares'])} CP" if r.get("suggestedShares") else ""
        lines.append(
            f"{_sig_emoji(sig)} <b>{sym}</b>: <code>{close_px}</code> ({day_chg:+.2f}%) | "
            f"LN {tot_ret:+.1f}% • Win {win_rate:.0f}% • {sl_txt}{shares_txt}"
        )

    lines.append(
        f"\n🌐 Xem chi tiết: {html.escape(app_url)}\n"
        "<i>Tín hiệu chỉ mang tính tham khảo kỹ thuật theo quy tắc định lượng.</i>"
    )
    return "\n".join(lines)
