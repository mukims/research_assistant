"""Vertex AI OpenAI-compatible endpoint URL builder and access-token cache."""
from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from typing import Any

REFRESH_MARGIN_S: int = 300
_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"

_LOCK = threading.Lock()
_CREDS: Any = None


def vertex_base_url(project: str | None, location: str = "global") -> str:
    """Return Vertex AI's OpenAI-compatible base URL for *project* and *location*."""
    proj = (project or "").strip()
    if not proj:
        raise ValueError(
            "VERTEX_PROJECT (or GOOGLE_CLOUD_PROJECT) must be set when using LLM_BACKEND='vertex'"
        )
    loc = (location or "").strip() or "global"
    return f"https://aiplatform.googleapis.com/v1/projects/{proj}/locations/{loc}/endpoints/openapi"


def _needs_refresh(creds: Any, force_refresh: bool) -> bool:
    if force_refresh:
        return True
    token = getattr(creds, "token", None)
    if not token:
        return True
    expiry = getattr(creds, "expiry", None)
    if expiry is None:
        return False
    exp_naive = (
        expiry.astimezone(timezone.utc).replace(tzinfo=None)
        if getattr(expiry, "tzinfo", None) is not None
        else expiry
    )
    now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
    return exp_naive <= now_naive + timedelta(seconds=REFRESH_MARGIN_S)


def get_access_token(force_refresh: bool = False) -> str:
    """Return a valid Google Cloud access token, refreshing early near expiry."""
    global _CREDS
    with _LOCK:
        if _CREDS is None:
            import google.auth

            _CREDS, _ = google.auth.default(scopes=[_CLOUD_PLATFORM_SCOPE])
        if _needs_refresh(_CREDS, force_refresh):
            import google.auth.transport.requests

            _CREDS.refresh(google.auth.transport.requests.Request())
        token = getattr(_CREDS, "token", None)
        if not token:
            raise RuntimeError("Vertex AI credentials refresh produced an empty access token")
        return str(token)


def reset_cache() -> None:
    """Clear the cached credentials object (for unit tests)."""
    global _CREDS
    with _LOCK:
        _CREDS = None
