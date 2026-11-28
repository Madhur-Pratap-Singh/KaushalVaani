"""Shared Groq API client with automatic primary -> backup key failover."""

from __future__ import annotations

import os
import time
from typing import Any

import requests

_GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
_GROQ_AUDIO_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


def get_groq_keys() -> list[str]:
    """Return configured Groq API keys in priority order (primary, then backup)."""
    keys: list[str] = []
    for env_name in ("GROQ_API_KEY", "GROQ_API_KEY_BACKUP"):
        val = (os.getenv(env_name) or "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


def has_groq_key() -> bool:
    """Return True if at least one Groq API key is configured."""
    return bool(get_groq_keys())


def _post_with_failover(
    url: str,
    timeout: int,
    *,
    json_payload: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
) -> requests.Response:
    """Send a POST request to Groq, failing over to GROQ_API_KEY_BACKUP on errors or 429."""
    keys = get_groq_keys()
    if not keys:
        raise RuntimeError("No Groq API key configured.")

    last_resp: requests.Response | None = None
    last_exc: Exception | None = None

    for idx, api_key in enumerate(keys):
        headers = {"Authorization": f"Bearer {api_key}"}
        if json_payload is not None:
            headers["Content-Type"] = "application/json"

        attempts = 2 if len(keys) == 1 else 1
        for attempt in range(attempts):
            try:
                resp = requests.post(
                    url,
                    headers=headers,
                    json=json_payload,
                    files=files,
                    data=data,
                    timeout=timeout,
                )
                last_resp = resp
                if resp.status_code == 200:
                    return resp
                if resp.status_code == 429 and attempt == 0 and attempts > 1:
                    time.sleep(2.0)
                    continue
                # Non-200 (401/403/429/5xx): try next backup key
                break
            except requests.RequestException as exc:
                last_exc = exc
                break

    if last_resp is not None:
        last_resp.raise_for_status()
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Groq request failed across all configured keys.")


def groq_chat_completion(payload: dict[str, Any], timeout: int = 20) -> requests.Response:
    """Call Groq chat completions with automatic primary -> backup key failover."""
    return _post_with_failover(_GROQ_CHAT_URL, timeout, json_payload=payload)


def groq_transcribe(files: dict[str, Any], data: dict[str, Any], timeout: int = 30) -> requests.Response:
    """Call Groq Whisper audio transcription with automatic primary -> backup key failover."""
    return _post_with_failover(_GROQ_AUDIO_URL, timeout, files=files, data=data)
