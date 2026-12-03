"""Auth, the cached search index, and the small helpers every tab shares."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import tempfile
import time

import streamlit as st

from research_assistant import config
from research_assistant.shared import pipeline_status

AUTH_COOKIE_NAME = "marvin_auth"
AUTH_COOKIE_TTL_SECONDS = 7 * 24 * 3600
_AUTH_COOKIE_IFRAME_ALT = "Marvin session sync"
_AUTH_COOKIE_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]+\.[0-9a-f]{64}")

_SESSION_CLEAR_KEYS = (
    "authenticated",
    "current_user",
    "current_user_display",
    "_pending_auth_cookie",
    "active_job",
    "active_job_origin",
    "audit_result",
    "audit_query",
    "build_result",
    "build_query",
    "idea_result",
    "idea_query",
    "idea_prefilled_query",
    "batch_result",
    "batch_upload",
    "batch_paste",
    "batch_out",
    "chat_agent",
    "chat_scratchpad",
    "chat_pending_query",
    "latest_transfer_result",
    "transfer_prefilled_query",
    "transfer_query_input",
    "transfer_saved_run_picker",
    "planner_active_graph",
    "planner_last_report",
    "grobid_feedback",
    "chat_model",
    "chat_backend",
    "llm_model",
    "llm_backend",
    "selected_model",
    "selected_backend",
    "custom_ollama_model",
    "sidebar_chat_model_selector",
    "sidebar_custom_ollama_input",
)
_SESSION_CLEAR_PREFIXES = (
    "verification:",
    "processed_upload_",
    "show_team_runs_",
    "recent_runs_",
)


def is_cloud_multiuser_mode() -> bool:
    return bool(os.environ.get("K_SERVICE")) or config.LLM_BACKEND == "vertex"


def normalise_user_name(raw: str) -> tuple[str, str]:
    display = " ".join(str(raw or "").strip().split())[:40]
    slug = re.sub(r"[^a-z0-9]+", "-", display.lower()).strip("-")[:32].strip("-")
    return slug, display


def get_current_user() -> tuple[str, str]:
    slug = str(st.session_state.get("current_user") or "").strip()
    display = str(st.session_state.get("current_user_display") or "").strip()
    if slug:
        return slug, display or slug
    return ("local", "Local User")


def _sign_cookie_payload(payload_b64: str, secret: str) -> str:
    clean_secret = str(secret).strip()
    key = f"marvin-auth-v1:{clean_secret}".encode("utf-8")
    return hmac.new(key, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()


def create_auth_cookie(
    slug: str,
    display: str,
    secret: str,
    *,
    ttl_seconds: int = AUTH_COOKIE_TTL_SECONDS,
    now: float | None = None,
) -> str:
    """Create a 7-day HMAC-SHA256 signed session cookie without storing the raw password."""
    norm_slug, _ = normalise_user_name(slug)
    _, norm_display = normalise_user_name(display or slug)
    if not norm_slug:
        raise ValueError("Cannot issue auth cookie for empty user slug")
    clean_secret = str(secret or "").strip()
    if not clean_secret:
        raise ValueError("Cannot issue auth cookie with empty secret")
    issued_at = int(now if now is not None else time.time())
    exp = issued_at + max(1, int(ttl_seconds))
    payload_bytes = json.dumps(
        {"v": 1, "u": norm_slug, "d": norm_display or norm_slug, "exp": exp},
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
    sig = _sign_cookie_payload(payload_b64, clean_secret)
    return f"{payload_b64}.{sig}"


def verify_auth_cookie(
    token: str | None,
    secret: str,
    *,
    now: float | None = None,
) -> tuple[str, str] | None:
    """Verify an HMAC-SHA256 signed session cookie and return (slug, display) or None."""
    if not token or not isinstance(token, str):
        return None
    clean_secret = str(secret or "").strip()
    if not clean_secret:
        return None
    cleaned = token.strip()
    if not _AUTH_COOKIE_TOKEN_RE.fullmatch(cleaned):
        return None
    payload_b64, sig = cleaned.split(".", 1)
    expected_sig = _sign_cookie_payload(payload_b64, clean_secret)
    if not hmac.compare_digest(expected_sig, sig):
        return None
    padded = payload_b64 + ("=" * (-len(payload_b64) % 4))
    try:
        raw_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("v") != 1:
        return None
    exp = data.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, int):
        return None
    current_ts = int(now if now is not None else time.time())
    if exp <= current_ts:
        return None
    norm_slug, _ = normalise_user_name(str(data.get("u") or ""))
    _, norm_display = normalise_user_name(str(data.get("d") or "") or norm_slug)
    if not norm_slug:
        return None
    return norm_slug, norm_display or norm_slug


def _read_request_cookies() -> dict[str, str]:
    try:
        ctx = getattr(st, "context", None)
        cookies = getattr(ctx, "cookies", None)
        if cookies is None:
            return {}
        return {str(k): str(v) for k, v in dict(cookies).items()}
    except Exception:
        return {}


def _build_cookie_iframe_html(cookie_value: str, max_age: int) -> str:
    safe_val = str(cookie_value or "").strip()
    if safe_val and not _AUTH_COOKIE_TOKEN_RE.fullmatch(safe_val):
        raise ValueError("Refusing to emit malformed auth cookie token")
    ttl = max(0, int(max_age))
    expires_part = "; Expires=Thu, 01 Jan 1970 00:00:00 GMT" if ttl == 0 else ""
    cookie_prefix = f"{AUTH_COOKIE_NAME}={safe_val}; Path=/; Max-Age={ttl}{expires_part}; SameSite=Lax"
    js_prefix = json.dumps(cookie_prefix)
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        "<style>html,body{margin:0;padding:0;overflow:hidden;background:transparent;}</style>"
        "</head><body><script>"
        "(function(){"
        f"var base={js_prefix};"
        "try{"
        "var isHttps=(window.parent&&window.parent.location&&window.parent.location.protocol==='https:');"
        "var full=base+(isHttps?'; Secure':'');"
        "if(window.parent&&window.parent.document){window.parent.document.cookie=full;return;}"
        "}catch(e){}"
        "try{"
        "var fullLocal=base+(window.location.protocol==='https:'?'; Secure':'');"
        "document.cookie=fullLocal;"
        "}catch(e2){}"
        "})();"
        "</script></body></html>"
    )


def _emit_cookie_iframe(cookie_value: str, max_age: int) -> None:
    html_doc = _build_cookie_iframe_html(cookie_value, max_age)
    st.markdown(
        "<style>"
        'div[data-testid="stElementContainer"]:has(iframe[title="Marvin session sync"]) {'
        " position: fixed; bottom: 0; right: 0; width: 1px; height: 1px;"
        " opacity: 0; pointer-events: none; overflow: hidden; margin: 0; padding: 0;"
        "}"
        "</style>",
        unsafe_allow_html=True,
    )
    iframe_fn = getattr(st, "iframe", None)
    if callable(iframe_fn):
        iframe_fn(html_doc, height=1, tab_index=-1, alt=_AUTH_COOKIE_IFRAME_ALT)


def _sync_auth_cookie() -> None:
    pending = st.session_state.get("_pending_auth_cookie")
    if not pending or not isinstance(pending, str):
        return
    if _read_request_cookies().get(AUTH_COOKIE_NAME) == pending:
        st.session_state.pop("_pending_auth_cookie", None)
        return
    _emit_cookie_iframe(pending, AUTH_COOKIE_TTL_SECONDS)


def _clear_user_session_state() -> None:
    """Clear this browser session's auth, active job pointer, and tab state without cancelling server jobs."""
    for key in _SESSION_CLEAR_KEYS:
        st.session_state.pop(key, None)
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(_SESSION_CLEAR_PREFIXES):
            st.session_state.pop(key, None)
    st.session_state["_logged_out_clear_cookie"] = True
    st.query_params.pop("job", None)


def _check_auth() -> bool:
    app_pwd = os.environ.get("APP_PASSWORD")
    if not app_pwd:
        try:
            if hasattr(st, "secrets") and "password" in st.secrets:
                app_pwd = st.secrets["password"]
        except Exception:
            app_pwd = None

    if not app_pwd or not str(app_pwd).strip():
        return True

    clean_pwd = str(app_pwd).strip()
    if st.session_state.get("authenticated", False) and st.session_state.get("current_user"):
        _sync_auth_cookie()
        return True

    logged_out = bool(st.session_state.get("_logged_out_clear_cookie", False))
    cookie_token = _read_request_cookies().get(AUTH_COOKIE_NAME)

    if logged_out:
        _emit_cookie_iframe("", 0)
    elif cookie_token:
        verified = verify_auth_cookie(cookie_token, clean_pwd)
        if verified is not None:
            slug, display = verified
            st.session_state["authenticated"] = True
            st.session_state["current_user"] = slug
            st.session_state["current_user_display"] = display
            return True
        _emit_cookie_iframe("", 0)

    st.markdown("### Marvin — Sign in")
    st.caption(
        "Enter your name and the team access code to open the shared research workspace."
    )
    with st.form("auth_form", clear_on_submit=False):
        entered_name = st.text_input("Your Name", placeholder="e.g. Alice Smith")
        entered = st.text_input("Access Code", type="password", placeholder="Enter access password")
        submitted = st.form_submit_button("Unlock", type="primary")
        if submitted:
            slug, display = normalise_user_name(entered_name)
            if not slug:
                st.error("Please enter your name (letters or numbers) before unlocking.")
            elif (entered or "").strip() == clean_pwd:
                st.session_state.pop("_logged_out_clear_cookie", None)
                st.session_state["authenticated"] = True
                st.session_state["current_user"] = slug
                st.session_state["current_user_display"] = display
                st.session_state["_pending_auth_cookie"] = create_auth_cookie(
                    slug, display, clean_pwd
                )
                st.rerun()
            else:
                st.error("Invalid access code. Please verify the code and try again.")
    return False


def _render_sidebar_user_badge() -> None:
    """Render signed-in researcher badge and Switch user button without using st.subheader."""
    has_auth = bool(st.session_state.get("current_user") or st.session_state.get("authenticated"))
    if not has_auth and not is_cloud_multiuser_mode():
        return
    _slug, display = get_current_user()
    st.caption("Signed in as")
    st.markdown(f"**{display}**")
    if has_auth:
        if st.button("Switch user", key="sidebar_switch_user_btn", use_container_width=True):
            _clear_user_session_state()
            st.rerun()
    st.divider()


@st.cache_resource(show_spinner=False)
def get_cached_search_resources(mtime: float):
    """Load ChromaDB collection and BM25 index once into memory for all sessions.
    
    Keyed on the modification time of BM25_INDEX_PATH so re-indexing automatically
    refreshes the shared cache without needing server restarts.
    """
    from research_assistant.shared.db import load_search_resources
    return load_search_resources()


def _get_resources_mtime() -> float:
    if "://" in str(config.LANCEDB_PATH):
        return 0.0
    table_dir = os.path.join(config.LANCEDB_PATH, f"{config.COLLECTION_NAME}.lance")
    if os.path.exists(table_dir):
        return os.path.getmtime(table_dir)
    if os.path.exists(config.LANCEDB_PATH):
        return os.path.getmtime(config.LANCEDB_PATH)
    return 0.0


def _is_ingest_locked() -> bool:
    return pipeline_status._is_ingest_locked()


def _graph():
    # Rebuilt per run so each build starts from a clean checkpointer.
    # orchestrate.py is a root-level entry point, not a package module —
    # it must be imported bare, not as research_assistant.orchestrate.
    import orchestrate

    return orchestrate.build_graph()


@st.cache_data(ttl=30, show_spinner=False)
def _corpus_stats():
    """(chunks, papers) — cheap, tolerant of a missing/empty store."""

    chunks = 0
    try:
        from research_assistant.shared.db import open_store

        chunks = (
            open_store()
            .get_collection(config.COLLECTION_NAME)
            .count()
        )
    except Exception:
        pass

    papers = 0
    for path in (config.SEED_PAPERS_PATH, config.DOWNLOADED_JSON_PATH):
        try:
            with open(path) as fh:
                papers += len(json.load(fh))
        except Exception:
            pass

    try:
        from research_assistant.shared import manifest
        manifest_count = len(manifest.load())
        papers = max(papers, manifest_count)
    except Exception:
        pass
    return chunks, papers


def _manifest(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return {}


def _render_passages(passages, label="Retrieved context"):
    """The retrieved-chunk expander, shared by every tab that shows one."""
    if not passages:
        return
    with st.expander(f"{label} · {len(passages)} passage(s)"):
        for i, p in enumerate(passages, 1):
            m = p.get("metadata") or {}
            st.caption(
                f"{i}. **{m.get('citation_source', '?')}** — "
                f"{m.get('document', '?')} · p.{m.get('page', '?')}"
            )
            st.text((p.get("text") or "")[:900])
            if i < len(passages):
                st.divider()


def _stage_upload(uploaded_file) -> str:
    """Write an uploaded PDF somewhere the pipeline can seed from, and return it.

    Agent 0 copies the paper into RAW_DIR under a key derived from its DOI,
    arXiv id or content hash, so this staging copy is pure duplication — it
    exists only because the graph's state carries a path, not bytes. So it goes
    to a temp file the caller deletes once the run finishes, rather than under
    DATA_DIR where copies would pile up and two uploads sharing a filename
    would overwrite each other.
    """
    fd, path = tempfile.mkstemp(prefix="seed_upload_", suffix=".pdf")
    with os.fdopen(fd, "wb") as fh:
        fh.write(uploaded_file.getbuffer())
    return path


def _get_model_choices():
    """Build list of available chat models, prioritizing cloud on Cloud Run or local Ollama locally."""
    if config.LLM_BACKEND == "vertex":
        return [
            {
                "label": f"✨ Gemma 4 26B (Vertex): {config.CHAT_MODEL}",
                "model": config.CHAT_MODEL,
                "backend": "vertex",
            }
        ]

    cloud_only = bool(os.environ.get("K_SERVICE")) and not os.environ.get("OLLAMA_HOST")

    hosted_choices = []
    if config.GEMINI_API_KEY:
        fast, deep = config.GEMINI_CHAT_MODELS
        hosted_choices.append({"label": f"✨ Gemini: {fast} (fast)", "model": fast, "backend": "openai"})
        hosted_choices.append({"label": f"✨ Gemini: {deep} (deep reasoning)", "model": deep, "backend": "openai"})
    elif config.OPENAI_API_KEY:
        hosted_choices.append({"label": "🌐 OpenAI: gpt-4o-mini", "model": "gpt-4o-mini", "backend": "openai"})
    else:
        hosted_choices.append({"label": f"✨ Gemini: {config.DEFAULT_GEMINI_MODEL}", "model": config.DEFAULT_GEMINI_MODEL, "backend": "openai"})

    if cloud_only:
        return hosted_choices

    from research_assistant.shared.llm import list_ollama_models

    choices = []

    # 1. Local installed Ollama models (detected from daemon)
    for m in list_ollama_models():
        choices.append({"label": f"🦙 Ollama: {m} (installed)", "model": m, "backend": "ollama"})

    # 2. Recommended / popular Ollama models
    for m in config.OLLAMA_CHAT_MODELS:
        if not any(c["model"] == m for c in choices):
            choices.append({"label": f"🦙 Ollama: {m}", "model": m, "backend": "ollama"})

    # 3. Hosted / Gemini / OpenAI options
    choices.extend(hosted_choices)

    # 4. Custom Ollama model entry
    choices.append({"label": "⚙️ Custom Ollama model…", "model": "__custom__", "backend": "ollama"})
    return choices


def _render_sidebar_backend_controls():
    """Render chat model selector (with Ollama models) and embedding info in sidebar."""
    choices = _get_model_choices()
    labels = [c["label"] for c in choices]
    active_m = st.session_state.get("chat_model") or config.CHAT_MODEL
    default_idx = 0
    for idx, c in enumerate(choices):
        if c["model"] == active_m:
            default_idx = idx
            break

    if (
        "sidebar_chat_model_selector" in st.session_state
        and st.session_state["sidebar_chat_model_selector"] not in labels
    ):
        del st.session_state["sidebar_chat_model_selector"]

    sel_label = st.selectbox(
        "Chat Model Engine",
        options=labels,
        index=default_idx,
        key="sidebar_chat_model_selector",
        help="Select LLM: pick from local Ollama models or cloud endpoints.",
    )
    chosen = next((c for c in choices if c["label"] == sel_label), choices[0])

    if chosen["model"] == "__custom__":
        custom_name = st.text_input(
            "Custom Ollama Name",
            value=st.session_state.get("custom_ollama_model", config.DEFAULT_OLLAMA_MODEL),
            key="sidebar_custom_ollama_input",
            placeholder="e.g. phi3:mini",
        )
        final_model = custom_name.strip() or config.DEFAULT_OLLAMA_MODEL
        final_backend = "ollama"
        st.session_state["custom_ollama_model"] = final_model
    else:
        final_model = chosen["model"]
        final_backend = chosen["backend"]

    st.session_state["chat_model"] = final_model
    st.session_state["chat_backend"] = final_backend
    st.session_state["llm_model"] = final_model
    st.session_state["llm_backend"] = final_backend
    st.session_state["selected_model"] = final_model
    st.session_state["selected_backend"] = final_backend

    if "chat_agent" in st.session_state and st.session_state["chat_agent"] is not None:
        agent = st.session_state["chat_agent"]
        if getattr(agent, "model", None) != final_model or getattr(agent, "backend", None) != final_backend:
            agent.set_model(final_model, backend=final_backend)

    b_badge = "🦙 Ollama Local" if final_backend == "ollama" else "✨ Cloud API"
    st.caption(f"**Backend:** {b_badge}")
    st.caption(
        "Applies to chat, synthesis and the planner. "
        f"Citation verdicts use {config.JUDGEMENT_MODEL or config.LLM_MODEL}; "
        f"paper summaries use {config.SUMMARY_MODEL or config.LLM_MODEL}."
    )
    st.caption(f"**Embeddings** — `{config.EMBED_MODEL}` · {config.EMBED_BACKEND}")

