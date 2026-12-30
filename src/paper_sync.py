from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import requests

GIST_FILENAME = "vnquant_paper_state.json"
VN_TZ = "Asia/Ho_Chi_Minh"

_SYNC_LOCK = threading.Lock()
_SYNC_STATE: dict[str, Any] = {
    "lastPullAt": None,
    "lastPushAt": None,
    "lastPullMono": 0.0,
    "lastError": None,
    "runtimeGistId": None,
}


def load_dotenv_if_present(env_path: Path | str) -> None:
    """Load KEY=VALUE pairs from .env without overriding existing process env vars."""
    p = Path(env_path)
    if not p.is_file():
        return
    try:
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            k = key.strip()
            v = val.strip()
            if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
                v = v[1:-1]
            if k:
                os.environ.setdefault(k, v)
    except Exception:
        pass


def _now_str() -> str:
    return pd.Timestamp.now(tz=VN_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _get_token() -> str:
    return (os.getenv("PAPER_SYNC_GITHUB_TOKEN") or "").strip()


def _get_gist_id() -> str:
    env_id = (os.getenv("PAPER_SYNC_GIST_ID") or "").strip()
    if env_id:
        return env_id
    with _SYNC_LOCK:
        return str(_SYNC_STATE.get("runtimeGistId") or "")


def is_cloud_sync_configured() -> bool:
    return bool(_get_token())


def get_cloud_sync_status() -> dict[str, Any]:
    token = _get_token()
    gist_id = _get_gist_id()
    with _SYNC_LOCK:
        return {
            "configured": bool(token and gist_id),
            "tokenPresent": bool(token),
            "provider": "github_gist" if token else "none",
            "gistId": gist_id or None,
            "lastPullAt": _SYNC_STATE.get("lastPullAt"),
            "lastPushAt": _SYNC_STATE.get("lastPushAt"),
            "lastError": _SYNC_STATE.get("lastError"),
        }


def _gist_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "VNQuant-PaperSync/1.0",
    }


def pull_cloud_snapshot(*, force: bool = False, min_interval_sec: float = 8.0) -> Optional[dict[str, Any]]:
    """Pull paper trading snapshot from private GitHub Gist if configured."""
    token = _get_token()
    gist_id = _get_gist_id()
    if not token or not gist_id:
        return None

    now_mono = time.monotonic()
    with _SYNC_LOCK:
        if not force and (now_mono - float(_SYNC_STATE.get("lastPullMono") or 0.0)) < min_interval_sec:
            return None
        _SYNC_STATE["lastPullMono"] = now_mono

    try:
        resp = requests.get(
            f"https://api.github.com/gists/{gist_id}",
            headers=_gist_headers(token),
            timeout=6.0,
        )
        if not resp.ok:
            with _SYNC_LOCK:
                _SYNC_STATE["lastError"] = f"GitHub Gist pull HTTP {resp.status_code}"
            return None
        data = resp.json()
        file_obj = (data.get("files") or {}).get(GIST_FILENAME)
        if not file_obj:
            return None
        content = file_obj.get("content")
        if not content and file_obj.get("raw_url"):
            raw_resp = requests.get(file_obj["raw_url"], headers=_gist_headers(token), timeout=6.0)
            if raw_resp.ok:
                content = raw_resp.text
        if not content:
            return None
        snap = json.loads(content)
        if not isinstance(snap, dict) or "account" not in snap:
            return None
        with _SYNC_LOCK:
            _SYNC_STATE["lastPullAt"] = _now_str()
            _SYNC_STATE["lastError"] = None
        return snap
    except Exception as exc:
        with _SYNC_LOCK:
            _SYNC_STATE["lastError"] = f"Pull error: {type(exc).__name__}"
        return None


def push_cloud_snapshot(snapshot: dict[str, Any]) -> bool:
    """Push paper trading snapshot to private GitHub Gist if configured."""
    token = _get_token()
    if not token:
        return False

    rev = int(snapshot.get("stateRevision") or 0)
    orders = snapshot.get("orders") or []
    positions = snapshot.get("positions") or []
    if rev == 0 and len(orders) == 0 and len(positions) == 0:
        return False

    gist_id = _get_gist_id()
    body = {
        "description": "VNQuant Paper Trading & Auto-Trade Persistent State",
        "files": {
            GIST_FILENAME: {
                "content": json.dumps(snapshot, ensure_ascii=False, indent=2),
            }
        },
    }
    try:
        if gist_id:
            resp = requests.patch(
                f"https://api.github.com/gists/{gist_id}",
                headers=_gist_headers(token),
                json=body,
                timeout=6.0,
            )
        else:
            body["public"] = False
            resp = requests.post(
                "https://api.github.com/gists",
                headers=_gist_headers(token),
                json=body,
                timeout=6.0,
            )
        if not resp.ok:
            with _SYNC_LOCK:
                _SYNC_STATE["lastError"] = f"GitHub Gist push HTTP {resp.status_code}"
            return False

        res_json = resp.json()
        new_id = str(res_json.get("id") or gist_id or "")
        with _SYNC_LOCK:
            if new_id:
                _SYNC_STATE["runtimeGistId"] = new_id
            _SYNC_STATE["lastPushAt"] = _now_str()
            _SYNC_STATE["lastError"] = None
        return True
    except Exception as exc:
        with _SYNC_LOCK:
            _SYNC_STATE["lastError"] = f"Push error: {type(exc).__name__}"
        return False


def fetch_peer_snapshot(source_url: str, timeout: float = 15.0) -> dict[str, Any]:
    """Fetch a paper trading snapshot from another VNQuant instance URL."""
    url = (source_url or "").strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError("URL nguồn phải bắt đầu bằng http:// hoặc https://")
    endpoint = f"{url.rstrip('/')}/api/paper/snapshot"
    resp = requests.get(endpoint, headers={"Accept": "application/json"}, timeout=timeout)
    if not resp.ok:
        raise ValueError(f"Không tải được snapshot từ {url} (HTTP {resp.status_code}).")
    data = resp.json()
    if not isinstance(data, dict) or "account" not in data or "schemaVersion" not in data:
        raise ValueError("Dữ liệu snapshot từ link nguồn không hợp lệ.")
    return data
