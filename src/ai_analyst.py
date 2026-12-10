from __future__ import annotations

import html
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional, Union

import requests

from src.telegram_notifier import _load_local_env

AI_BRIEF_LOCK = threading.Lock()
AI_BRIEF_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
AI_BRIEF_TTL_SECONDS = 600.0
_GEMINI_RR_INDEX = 0

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
FALLBACK_GEMINI_MODELS = ("gemini-3.5-flash", "gemini-3.5-flash-lite")


def _parse_key_list(*raw_values: str) -> list[str]:
    """Split comma/whitespace/newline separated API keys and deduplicate preserving order."""
    keys: list[str] = []
    seen: set[str] = set()
    for val in raw_values:
        if not val:
            continue
        for part in re.split(r"[\s,;]+", val.strip()):
            k = part.strip()
            if k and k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


def get_ai_config(env_path: Union[str, Path] = ".env") -> dict[str, Any]:
    """Resolve optional Gemini (supports multi-key rotation) or OpenAI credentials without exposing secrets."""
    file_env = _load_local_env(env_path)

    def _get(key: str, default: str = "") -> str:
        return (os.environ.get(key, "").strip() or file_env.get(key, "").strip() or default).strip()

    gemini_keys = _parse_key_list(
        _get("GEMINI_API_KEYS"),
        _get("GEMINI_API_KEY"),
        _get("GEMINI_API_KEY_2"),
        _get("GOOGLE_API_KEY"),
    )
    openai_key = _get("OPENAI_API_KEY")

    if gemini_keys:
        model = _get("GEMINI_MODEL") or _get("AI_MODEL") or DEFAULT_GEMINI_MODEL
        models = [model] + [m for m in FALLBACK_GEMINI_MODELS if m != model]
        return {
            "configured": True,
            "provider": "gemini",
            "apiKey": gemini_keys[0],
            "apiKeys": gemini_keys,
            "keyCount": len(gemini_keys),
            "model": model,
            "models": models,
            "baseUrl": "https://generativelanguage.googleapis.com/v1beta",
            "modeLabel": f"Gemini AI ({model})",
        }
    if openai_key:
        model = _get("OPENAI_MODEL") or _get("AI_MODEL") or "gpt-4o-mini"
        base_url = _get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        return {
            "configured": True,
            "provider": "openai",
            "apiKey": openai_key,
            "apiKeys": [openai_key],
            "keyCount": 1,
            "model": model,
            "models": [model],
            "baseUrl": base_url.rstrip("/"),
            "modeLabel": f"Hybrid AI ({model})",
        }
    return {
        "configured": False,
        "provider": "quant_synthesizer",
        "apiKey": "",
        "apiKeys": [],
        "keyCount": 0,
        "model": "Rule + Cross-Market Quant v2",
        "models": [],
        "baseUrl": "",
        "modeLabel": "Định lượng Đa nguồn (Sẵn sàng gắn Gemini AI)",
    }


def ai_env_status(env_path: Union[str, Path] = ".env") -> dict[str, Any]:
    """Return safe AI configuration metadata without exposing any key material."""
    cfg = get_ai_config(env_path=env_path)
    return {
        "configured": bool(cfg["configured"]),
        "provider": str(cfg["provider"]),
        "model": str(cfg["model"]),
        "keyCount": int(cfg.get("keyCount", 0)),
        "modeLabel": str(cfg["modeLabel"]),
    }


def sanitize_telegram_html(raw_text: str) -> str:
    """Convert markdown/raw LLM output into safe Telegram HTML supporting <b>, <i>, <code>."""
    txt = (raw_text or "").strip()
    if not txt:
        return ""
    txt = re.sub(r"<br\s*/?>", "\n", txt, flags=re.IGNORECASE)
    # Preserve supported tags cleanly across html.escape
    placeholders = {
        "<b>": "__TG_B_OPEN__",
        "</b>": "__TG_B_CLOSE__",
        "<strong>": "__TG_B_OPEN__",
        "</strong>": "__TG_B_CLOSE__",
        "<i>": "__TG_I_OPEN__",
        "</i>": "__TG_I_CLOSE__",
        "<em>": "__TG_I_OPEN__",
        "</em>": "__TG_I_CLOSE__",
        "<code>": "__TG_C_OPEN__",
        "</code>": "__TG_C_CLOSE__",
    }
    # Convert simple markdown bold **text** and inline `code`
    txt = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", txt)
    txt = re.sub(r"`([^`\n]+?)`", r"<code>\1</code>", txt)

    for tag, tok in placeholders.items():
        txt = re.sub(re.escape(tag), tok, txt, flags=re.IGNORECASE)
    txt = html.escape(txt)
    txt = (
        txt.replace("__TG_B_OPEN__", "<b>")
        .replace("__TG_B_CLOSE__", "</b>")
        .replace("__TG_I_OPEN__", "<i>")
        .replace("__TG_I_CLOSE__", "</i>")
        .replace("__TG_C_OPEN__", "<code>")
        .replace("__TG_C_CLOSE__", "</code>")
    )
    return txt


def _call_gemini(
    system_prompt: str,
    user_prompt: str,
    api_keys: Union[str, list[str]],
    model: Union[str, list[str]] = DEFAULT_GEMINI_MODEL,
    timeout: int = 20,
) -> Optional[str]:
    """Call Gemini REST API via x-goog-api-key header with round-robin key rotation & failover."""
    global _GEMINI_RR_INDEX
    keys = [api_keys] if isinstance(api_keys, str) else list(api_keys or [])
    keys = [k.strip() for k in keys if k and k.strip()]
    if not keys:
        return None

    models = [model] if isinstance(model, str) else list(model or [DEFAULT_GEMINI_MODEL])
    models = [m.strip() for m in models if m and m.strip()]
    if not models:
        models = list(FALLBACK_GEMINI_MODELS)

    with AI_BRIEF_LOCK:
        start_idx = _GEMINI_RR_INDEX % len(keys)
        _GEMINI_RR_INDEX = (_GEMINI_RR_INDEX + 1) % len(keys)
    ordered_keys = keys[start_idx:] + keys[:start_idx]

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.25,
            "maxOutputTokens": 2048,
        },
    }

    for mod_name in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{mod_name}:generateContent"
        try_next_model = False
        per_call_timeout = min(int(timeout), 14)
        for key in ordered_keys:
            try:
                resp = requests.post(
                    url,
                    headers={
                        "x-goog-api-key": key,
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=per_call_timeout,
                )
                if resp.status_code == 404:
                    try_next_model = True
                    break
                if resp.status_code in (401, 403, 429) or resp.status_code >= 500 or not resp.ok:
                    continue
                data = resp.json() or {}
                cands = data.get("candidates") or []
                if not cands:
                    continue
                parts = ((cands[0].get("content") or {}).get("parts") or [])
                visible = [str(p.get("text", "")) for p in parts if p.get("text") and not p.get("thought")]
                if not visible:
                    visible = [str(p.get("text", "")) for p in parts if p.get("text")]
                text = "\n".join(visible).strip()
                if text:
                    return text
            except Exception:
                continue
        if not try_next_model and not any(m != mod_name for m in models):
            break
    return None


def _call_openai_compat(
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    base_url: str = "https://api.openai.com/v1",
    model: str = "gpt-4o-mini",
    timeout: int = 20,
) -> Optional[str]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.25,
        "max_tokens": 900,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        resp = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        if not resp.ok:
            return None
        data = resp.json() or {}
        choices = data.get("choices") or []
        if not choices:
            return None
        msg = (choices[0].get("message") or {}).get("content") or ""
        return str(msg).strip() or None
    except Exception:
        return None


def build_cross_market_brief(macro_snapshot: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic multi-factor macro & cross-market synthesis grounded in real snapshot metrics."""
    if not macro_snapshot:
        return {
            "engine": "quant_synthesizer",
            "title": "Tổng hợp Vĩ mô & Liên thị trường",
            "summary": "Chưa có dữ liệu vĩ mô thời gian thực.",
            "bullets": [],
        }

    reg = macro_snapshot.get("regime") or {}
    idx = macro_snapshot.get("vnindex") or {}
    mkt = macro_snapshot.get("market") or {}
    vcb = macro_snapshot.get("vcbFx") or {}
    macro = macro_snapshot.get("macro") or {}
    gov = macro_snapshot.get("govPolicy") or {}
    us_ind = gov.get("usIndicators") or {}
    sectors = macro_snapshot.get("globalSectors") or {}
    comms = macro_snapshot.get("commodities") or {}
    crypto = macro_snapshot.get("crypto") or {}

    bullets: list[str] = []

    # 1. Policy & Rates
    pol_parts: list[str] = []
    if us_ind.get("fedFunds"):
        ff = us_ind["fedFunds"]
        pol_parts.append(f"FedFunds {ff['value']:.2f}%")
    if us_ind.get("usCpiYoY"):
        pol_parts.append(f"CPI Mỹ {us_ind['usCpiYoY']['value']:.2f}% YoY")
    if us_ind.get("yieldCurve10y2y"):
        yc = us_ind["yieldCurve10y2y"]
        pol_parts.append(f"10Y-2Y {yc['value']:+.2f}%")
    if vcb:
        pol_parts.append(f"VCB USD/VND bán {vcb['sell']:,.0f}đ")
    if macro.get("dxy"):
        dxy = macro["dxy"]
        pol_parts.append(f"DXY {dxy['price']} ({dxy['chg20dPct']:+.1f}%/1T)")
    if pol_parts:
        bullets.append("Chính sách tiền tệ & Tỷ giá: " + " | ".join(pol_parts) + ".")

    # 2. VN Equity & Foreign Flow
    if idx or mkt:
        vn_parts: list[str] = []
        if idx:
            vn_parts.append(f"VN-Index {idx['close']:,.2f} ({idx['dayChgPct']:+.2f}%, {idx['trendLabel']})")
        if mkt:
            vn_parts.append(
                f"VN100 rộng {mkt['breadthPct']:.0f}% ({mkt['advancers']}↑/{mkt['decliners']}↓), "
                f"Khối ngoại ròng {mkt['foreignNetBn']:+.1f} tỷ"
            )
        if macro.get("vnm_etf"):
            vnm = macro["vnm_etf"]
            vn_parts.append(f"VNM ETF {vnm['chg20dPct']:+.1f}%/1T")
        bullets.append("Nội tại HOSE: " + " • ".join(vn_parts) + ".")

    # 3. Global Sector Leaders / Laggards
    if sectors:
        ordered_sec = sorted(sectors.values(), key=lambda x: float(x.get("chg20dPct", 0.0)), reverse=True)
        lead = ordered_sec[0]
        lag = ordered_sec[-1]
        bullets.append(
            f"Cổ phiếu ngành toàn cầu (1T): Dẫn dắt {lead['label']} ({lead['chg20dPct']:+.1f}%), "
            f"yếu nhất {lag['label']} ({lag['chg20dPct']:+.1f}%)."
        )

    # 4. Commodities, Gold & Crypto Risk Appetite
    risk_parts: list[str] = []
    if comms.get("brent"):
        b = comms["brent"]
        risk_parts.append(f"Brent ${b['price']} ({b['chg20dPct']:+.1f}%/1T)")
    if comms.get("gold"):
        g = comms["gold"]
        risk_parts.append(f"Vàng ${g['price']:,.0f} ({g['chg20dPct']:+.1f}%/1T)")
    if comms.get("copper"):
        cp = comms["copper"]
        risk_parts.append(f"Đồng ${cp['price']} ({cp['chg20dPct']:+.1f}%/1T)")
    if crypto.get("btc"):
        btc = crypto["btc"]
        risk_parts.append(f"BTC ${btc['price']:,.0f} ({btc['chg20dPct']:+.1f}%/1T)")
    if macro.get("vix"):
        risk_parts.append(f"VIX {macro['vix']['price']}")
    if risk_parts:
        bullets.append("Hàng hóa, Vàng & Crypto: " + " | ".join(risk_parts) + ".")

    # 5. Latest Gov Headlines
    vn_h = gov.get("vnHeadlines") or []
    us_h = gov.get("usHeadlines") or []
    if vn_h:
        bullets.append(f"Tin Chính sách VN: {vn_h[0]['title']}")
    if us_h:
        bullets.append(f"Tin Fed / Chính phủ Mỹ: {us_h[0]['title']}")

    summary = (
        f"{reg.get('summaryText', '')} "
        f"Khuyến nghị ưu tiên nhóm dẫn dắt dòng tiền ngoại và đồng pha ngành toàn cầu."
    ).strip()
    return {
        "engine": "quant_synthesizer",
        "title": "Tổng hợp Đa nguồn (Chính sách Mỹ-VN • Ngành Global • Hàng hóa • Crypto)",
        "summary": summary,
        "bullets": bullets[:6],
    }


def _snapshot_to_compact_context(macro_snapshot: dict[str, Any]) -> str:
    """Serialize snapshot highlights into compact grounded text for LLM context."""
    brief = build_cross_market_brief(macro_snapshot)
    gov = macro_snapshot.get("govPolicy") or {}
    news = macro_snapshot.get("news") or {}
    lines = [brief["summary"], *brief["bullets"]]
    for it in (gov.get("vnHeadlines") or [])[:3]:
        lines.append(f"- [VN Gov] {it['title']}")
    for it in (gov.get("usHeadlines") or [])[:3]:
        lines.append(f"- [US Gov] {it['title']}")
    for it in (news.get("items") or [])[:4]:
        lines.append(f"- [{it['source']}] {it['title']} ({it['sentiment']})")
    return "\n".join(lines)


def generate_ai_macro_brief(
    macro_snapshot: Optional[dict[str, Any]],
    env_path: Union[str, Path] = ".env",
) -> dict[str, Any]:
    """Return cached Hybrid AI narrative macro brief (Gemini/OpenAI if key configured, else Quant Synthesizer)."""
    base = build_cross_market_brief(macro_snapshot)
    cfg = get_ai_config(env_path=env_path)
    if not macro_snapshot or not cfg["configured"]:
        return base

    upd = str(macro_snapshot.get("updatedAt", ""))
    cache_key = f"{cfg['provider']}:{cfg['model']}:{upd}"
    now = time.monotonic()
    with AI_BRIEF_LOCK:
        cached = AI_BRIEF_CACHE.get(cache_key)
        if cached and (now - cached[0]) < AI_BRIEF_TTL_SECONDS:
            return cached[1]

    system_prompt = (
        "Bạn là Chuyên gia Vĩ mô & Chiến lược Định lượng chứng khoán Việt Nam (HOSE). "
        "Chỉ dựa vào dữ liệu thực tế được cung cấp, viết bản tóm tắt tiếng Việt súc tích gồm:\n"
        "1) 1 đoạn đánh giá ngắn tác động của chính sách tiền tệ/tài khóa Mỹ-Việt, tỷ giá, hàng hóa/crypto đến VN-Index;\n"
        "2) 3 gạch đầu dòng ngắn ('- ...') nêu rõ nhóm ngành hưởng lợi/rủi ro và chiến lược giải ngân % NAV."
    )
    ctx = _snapshot_to_compact_context(macro_snapshot)
    raw: Optional[str] = None
    if cfg["provider"] == "gemini":
        raw = _call_gemini(
            system_prompt,
            ctx,
            cfg.get("apiKeys") or cfg["apiKey"],
            cfg.get("models") or cfg["model"],
            timeout=16,
        )
    elif cfg["provider"] == "openai":
        raw = _call_openai_compat(system_prompt, ctx, cfg["apiKey"], cfg["baseUrl"], cfg["model"], timeout=16)

    if not raw:
        return base

    raw_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    bullets = [ln.lstrip("-•* ").strip() for ln in raw_lines if ln.startswith(("-", "•", "*"))]
    summary_lines = [ln for ln in raw_lines if not ln.startswith(("-", "•", "*"))]
    result = {
        "engine": cfg["provider"],
        "title": f"Nhận định Vĩ mô AI ({cfg['model']})",
        "summary": " ".join(summary_lines) if summary_lines else base["summary"],
        "bullets": bullets[:5] if bullets else base["bullets"],
    }
    with AI_BRIEF_LOCK:
        AI_BRIEF_CACHE[cache_key] = (now, result)
    return result


def answer_with_ai(
    question: str,
    context_text: str,
    *,
    env_path: Union[str, Path] = ".env",
    timeout: int = 22,
) -> Optional[str]:
    """Use Gemini/OpenAI if configured to synthesize a grounded Vietnamese Telegram/Web answer."""
    cfg = get_ai_config(env_path=env_path)
    if not cfg["configured"]:
        return None

    system_prompt = (
        "Bạn là Trợ lý Định lượng & Vĩ mô VNQuant (chứng khoán Việt Nam HOSE). "
        "NGUYÊN TẮC BẮT BUỘC:\n"
        "1. Chỉ sử dụng số liệu thực tế nằm trong phần DỮ LIỆU HỆ THỐNG bên dưới; tuyệt đối không bịa giá cổ phiếu hay chỉ số.\n"
        "2. Trả lời bằng tiếng Việt rõ ràng, khách quan, đi thẳng vào câu hỏi của người dùng, giải thích mối liên hệ giữa chính sách tài khóa/tiền tệ Mỹ-Việt Nam, cổ phiếu cùng ngành thế giới, hàng hóa/vàng/crypto, dòng tiền khối ngoại và tín hiệu kỹ thuật.\n"
        "3. Luôn kết thúc bằng mức quản trị rủi ro / vùng cắt lỗ nếu có khuyến nghị cổ phiếu và lưu ý tham khảo.\n"
        "4. Chỉ xuất nội dung trả lời cuối cùng bằng tiếng Việt, dùng text đơn giản hoặc các thẻ HTML Telegram hợp lệ gồm <b>, <i>, <code> (tuyệt đối không xuất ghi chú nháp, tiếng Anh hay bảng markdown)."
    )
    user_prompt = f"CÂU HỎI NGƯỜI DÙNG:\n{question}\n\nDỮ LIỆU HỆ THỐNG THỜI GIAN THỰC:\n{context_text}"

    raw: Optional[str] = None
    if cfg["provider"] == "gemini":
        raw = _call_gemini(
            system_prompt,
            user_prompt,
            cfg.get("apiKeys") or cfg["apiKey"],
            cfg.get("models") or cfg["model"],
            timeout=timeout,
        )
    elif cfg["provider"] == "openai":
        raw = _call_openai_compat(system_prompt, user_prompt, cfg["apiKey"], cfg["baseUrl"], cfg["model"], timeout=timeout)

    if not raw:
        return None
    return sanitize_telegram_html(raw)
