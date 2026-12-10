from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from src.ai_analyst import (
    _call_gemini,
    ai_env_status,
    get_ai_config,
    sanitize_telegram_html,
)


def test_get_ai_config_multi_key_and_safe_status(tmp_path: Path, monkeypatch):
    """Verify multi-key parsing, deduplication, default gemini-3.5-flash, and secret-free status."""
    for env_k in ("GEMINI_API_KEYS", "GEMINI_API_KEY", "GEMINI_API_KEY_2", "GOOGLE_API_KEY", "OPENAI_API_KEY", "GEMINI_MODEL", "AI_MODEL"):
        monkeypatch.delenv(env_k, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEYS=dummy_key_alpha,dummy_key_beta,dummy_key_alpha\nGEMINI_MODEL=gemini-3.5-flash\n",
        encoding="utf-8",
    )
    cfg = get_ai_config(env_path=env_file)
    assert cfg["configured"] is True
    assert cfg["provider"] == "gemini"
    assert cfg["model"] == "gemini-3.5-flash"
    assert cfg["apiKeys"] == ["dummy_key_alpha", "dummy_key_beta"]
    assert cfg["keyCount"] == 2

    st = ai_env_status(env_path=env_file)
    assert st["configured"] is True
    assert st["keyCount"] == 2
    assert "dummy_key_alpha" not in str(st)
    assert "dummy_key_beta" not in str(st)


def test_call_gemini_header_auth_and_failover(monkeypatch):
    """Ensure API key is sent in x-goog-api-key header (not URL) and fails over from 429 to 200."""
    import src.ai_analyst as mod

    monkeypatch.setattr(mod, "_GEMINI_RR_INDEX", 0)

    r_429 = MagicMock(status_code=429, ok=False)
    r_200 = MagicMock(status_code=200, ok=True)
    r_200.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "internal thought", "thought": True},
                        {"text": "Phân tích chuẩn xác từ Gemini AI."},
                    ]
                }
            }
        ]
    }

    with patch("src.ai_analyst.requests.post", side_effect=[r_429, r_200]) as p_post:
        out = _call_gemini(
            "sys",
            "usr",
            ["k_first_secret", "k_second_secret"],
            model=["gemini-3.5-flash"],
        )

    assert out == "Phân tích chuẩn xác từ Gemini AI."
    assert p_post.call_count == 2
    first_call = p_post.call_args_list[0].kwargs
    second_call = p_post.call_args_list[1].kwargs
    assert "params" not in first_call
    assert first_call["headers"]["x-goog-api-key"] == "k_first_secret"
    assert second_call["headers"]["x-goog-api-key"] == "k_second_secret"


def test_sanitize_telegram_html():
    raw = "**VN-Index** giữ hỗ trợ <script>alert(1)</script> tại `1,672` & ổn định."
    cleaned = sanitize_telegram_html(raw)
    assert "<b>VN-Index</b>" in cleaned
    assert "<code>1,672</code>" in cleaned
    assert "&lt;script&gt;" in cleaned and "<script>" not in cleaned
    assert "&amp;" in cleaned
