"""
Backend-agnostic LLM + embedding access.

Every model call in the pipeline goes through ``chat()``, ``chat_stream()`` or
``get_embeddings()`` here rather than a provider SDK directly, so a deployment
switches backend by setting environment variables (see config.py):

    LLM_BACKEND   = ollama | openai
    EMBED_BACKEND = ollama | openai | huggingface

``ollama`` is the default and needs a local daemon. ``openai`` talks to any
OpenAI-compatible endpoint (OPENAI_BASE_URL / OPENAI_API_KEY) — on Hugging Face
Spaces that is the HF router. ``huggingface`` embeddings use
``huggingface_hub.InferenceClient`` feature-extraction.

Heavy provider SDKs are imported lazily inside each backend so a checkout using
only one of them does not need the others installed.
"""

import os
import threading
from dataclasses import dataclass

from research_assistant.config import (
    DEFAULT_OLLAMA_MODEL,
    LLM_BACKEND,
    EMBED_BACKEND,
    LLM_MODEL,
    CHAT_MODEL,
    EMBED_MODEL,
    OPENAI_BASE_URL,
    OPENAI_API_KEY,
    GEMINI_API_KEY,
    HF_TOKEN,
    INDEX_VERSION,
    OLLAMA_REQUEST_TIMEOUT,
)
from research_assistant.shared.log import get_logger

logger = get_logger("llm")


from typing import Any

try:
    from pydantic import BaseModel
except ImportError:
    BaseModel = None


@dataclass
class ChatResult:
    content: str
    prompt_tokens: object = "N/A"
    completion_tokens: object = "N/A"
    # The model id the provider says served the reply — often a dated or
    # versioned form of the one requested (a "-001" suffix, say). None
    # when the response carries none.
    model: str | None = None


def _served_model(resp) -> str | None:
    """The response's own ``model`` field, or None. Only a non-empty str counts:
    test doubles and odd gateways hand back other objects there."""
    value = resp.get("model") if isinstance(resp, dict) else getattr(resp, "model", None)
    return value if isinstance(value, str) and value else None


_CLIENT_CACHE: dict[tuple, Any] = {}
_CLIENT_CACHE_LOCK = threading.Lock()


def _get_openai_client(
    base_url: str,
    api_key: str,
    timeout: float = 60.0,
    max_retries: int | None = None,
):
    from research_assistant import config

    retries = max(
        0,
        int(getattr(config, "LLM_MAX_RETRIES", 5) if max_retries is None else max_retries),
    )
    cache_key = (
        (base_url, api_key, timeout)
        if max_retries is None
        else (base_url, api_key, timeout, retries)
    )
    with _CLIENT_CACHE_LOCK:
        client = _CLIENT_CACHE.get(cache_key)
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=timeout,
                max_retries=retries,
            )
            _CLIENT_CACHE[cache_key] = client
        return client


def _ollama_client():
    """The shared ``ollama.Client``, carrying the request timeout. The module-level
    ``ollama.chat`` has none, so a stuck model would hang the caller forever."""
    host = _ollama_host()
    cache_key = ("ollama", host, OLLAMA_REQUEST_TIMEOUT)
    with _CLIENT_CACHE_LOCK:
        client = _CLIENT_CACHE.get(cache_key)
        if client is None:
            import ollama

            client = ollama.Client(host=host, timeout=OLLAMA_REQUEST_TIMEOUT)
            _CLIENT_CACHE[cache_key] = client
        return client


def list_ollama_models() -> list[str]:
    """Return names of locally pulled Ollama models (excluding pure embedding models)."""
    try:
        res = _ollama_client().list()
        raw = res.get("models", []) if isinstance(res, dict) else getattr(res, "models", [])
        names = []
        for m in raw:
            name = (
                m.get("name")
                if isinstance(m, dict)
                else getattr(m, "model", getattr(m, "name", ""))
            )
            if name and not any(k in name.lower() for k in ("embed", "bge")):
                names.append(name)
        return names
    except Exception as exc:
        logger.debug("Could not list local Ollama models from %s: %s", _ollama_host(), exc)
        return []


# Cache of (base_url, api_key) pairs that failed with permanent auth/billing errors
# (missing API key, HTTP 401/402/403, depleted prepayment credits) so subsequent
# calls in the same process route directly to local Ollama without wasted round-trips.
_UNUSABLE_CLOUD_KEYS: set[tuple[str, str]] = set()


def _cloud_endpoint_and_key(model: str | None) -> tuple[str, str | None]:
    base_url = OPENAI_BASE_URL
    api_key = OPENAI_API_KEY
    m = str(model or "").lower()
    if (m.startswith("gemini-") or m.startswith("models/gemini-")) and GEMINI_API_KEY:
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        api_key = GEMINI_API_KEY
    return base_url, api_key


def _ollama_fallback_allowed(backend) -> bool:
    """Return True when a failed cloud call may fall back to local Ollama.

    Disabled when the caller explicitly requested a backend, when
    CITATION_DISABLE_OLLAMA_FALLBACK=1 is set, or inside Cloud Run containers
    (K_SERVICE set) where no local Ollama daemon exists unless OLLAMA_HOST is
    explicitly configured.
    """
    if backend is not None:
        return False
    if os.environ.get("CITATION_DISABLE_OLLAMA_FALLBACK") == "1":
        return False
    if os.environ.get("K_SERVICE") and not os.environ.get("OLLAMA_HOST"):
        return False
    return True


def _is_hard_auth_or_billing_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status in (401, 402, 403):
        return True
    msg = str(exc).lower()
    hard_markers = (
        "error code: 401",
        "error code: 402",
        "error code: 403",
        "credits are depleted",
        "prepayment credits",
        "api_key client option must be set",
        "api key not valid",
        "api_key_invalid",
        "incorrect api key",
    )
    return any(m in msg for m in hard_markers)


def _resolve_ollama_fallback_model() -> str:
    env_override = os.environ.get("CITATION_OLLAMA_FALLBACK_MODEL", "").strip()
    if env_override:
        return env_override
    available = list_ollama_models()
    if available:
        for name in available:
            if name == DEFAULT_OLLAMA_MODEL or name.split(":")[0] == DEFAULT_OLLAMA_MODEL.split(":")[0]:
                if name == DEFAULT_OLLAMA_MODEL:
                    return name
        for name in available:
            if name.startswith(DEFAULT_OLLAMA_MODEL):
                return name
        return available[0]
    return DEFAULT_OLLAMA_MODEL



def _infer_backend(model: str | None, backend: str | None) -> str:
    if backend:
        return backend.lower()
    if model:
        m_lower = model.lower()
        if "-maas" in m_lower or m_lower.startswith("google/"):
            return "vertex"
        if m_lower.startswith(("gemini", "gpt-", "o1", "o3", "text-embedding")):
            return "openai"
        if ":" in m_lower or m_lower.startswith(("gemma", "llama", "mistral", "qwen", "deepseek", "phi")):
            return "ollama"
    return LLM_BACKEND.lower()


def _evict_cached_openai_client(base_url: str, api_key: str) -> None:
    with _CLIENT_CACHE_LOCK:
        for k in [
            k
            for k in list(_CLIENT_CACHE.keys())
            if len(k) >= 2 and k[0] == base_url and k[1] == api_key
        ]:
            _CLIENT_CACHE.pop(k, None)


def _is_vertex_auth_error(exc: Exception) -> bool:
    import openai

    auth_cls = getattr(openai, "AuthenticationError", None)
    return isinstance(auth_cls, type) and isinstance(exc, auth_cls)


# ─── Chat ────────────────────────────────────────────────────────────────────


def chat(
    messages,
    model=None,
    images=None,
    temperature=None,
    options=None,
    backend=None,
    response_format=None,
    schema=None,
    think=None,
) -> ChatResult:
    """Run a chat completion.

    Args:
        messages: list of ``{"role", "content"}`` dicts.
        model:    model id; defaults to config.LLM_MODEL.
        images:   optional list of local image paths for a vision request
                  (attached to the last user message).
        temperature: sampling temperature. None leaves the provider's own
                  default in place, so existing callers are unaffected.
        options:  ollama runtime options (e.g. JUDGEMENT_OLLAMA_OPTIONS).
                  The openai backend has no equivalent and ignores it.
        backend:  explicit backend ("ollama", "openai" or "vertex"). None
                  falls back to config.LLM_BACKEND.
        response_format: optional format dict, e.g. {"type": "json_object"}
        schema:   optional Pydantic model or JSON schema dict for structured output.
    """
    eff_backend = _infer_backend(model, backend)

    model = model or LLM_MODEL
    opts = dict(options) if options is not None else {}
    opts.setdefault("num_ctx", 4096)
    if opts.get("num_thread", 0) > 2:
        logger.warning("Clamping excessive num_thread %d to CPU-safe bound (1)", opts["num_thread"])
        opts["num_thread"] = 1
    from research_assistant.shared.metrics import track_tool

    with track_tool("llm", "llm_chat", {"backend": eff_backend, "model": model}):
        if eff_backend == "vertex":
            return _vertex_chat(
                messages, model, images, temperature=temperature,
                response_format=response_format, schema=schema,
            )
        if eff_backend == "openai":
            fallback_allowed = _ollama_fallback_allowed(backend)
            base_url, api_key = _cloud_endpoint_and_key(model)
            if fallback_allowed and api_key and (base_url, str(api_key)) in _UNUSABLE_CLOUD_KEYS:
                fb_model = _resolve_ollama_fallback_model()
                logger.info(
                    "Cloud LLM key previously marked unusable; routing directly to local Ollama (%s).",
                    fb_model,
                )
                return _ollama_chat(
                    messages, fb_model, images, temperature, opts,
                    response_format=response_format, schema=schema, think=think,
                )
            try:
                return _openai_chat(
                    messages, model, images, temperature,
                    response_format=response_format, schema=schema,
                )
            except Exception as exc:
                if api_key and _is_hard_auth_or_billing_error(exc):
                    _UNUSABLE_CLOUD_KEYS.add((base_url, str(api_key)))
                if not fallback_allowed:
                    raise
                fb_model = _resolve_ollama_fallback_model()
                logger.warning(
                    "Cloud LLM (%s) unavailable (%s); falling back to local Ollama (%s).",
                    model, exc, fb_model,
                )
                try:
                    return _ollama_chat(
                        messages, fb_model, images, temperature, opts,
                        response_format=response_format, schema=schema, think=think,
                    )
                except Exception as ollama_exc:
                    logger.warning("Local Ollama fallback (%s) also failed: %s", fb_model, ollama_exc)
                    raise exc
        if eff_backend == "ollama":
            return _ollama_chat(
                messages, model, images, temperature, opts,
                response_format=response_format, schema=schema, think=think,
            )
        raise ValueError(f"Unknown LLM_BACKEND {eff_backend!r} (expected 'ollama', 'openai' or 'vertex')")


def _ollama_chat(
    messages,
    model,
    images,
    temperature=None,
    options=None,
    response_format=None,
    schema=None,
    think=None,
) -> ChatResult:
    if images:
        messages = list(messages)
        messages[-1] = {**messages[-1], "images": list(images)}

    # Copied, not mutated: callers pass a module-level config dict.
    opts = dict(options) if options is not None else {}
    explicit_think = opts.pop("think", None)
    if think is not None:
        explicit_think = think
    opts.setdefault("num_ctx", 4096)
    if opts.get("num_thread", 0) > 2:
        logger.warning("Clamping excessive num_thread %d to CPU-safe bound (1)", opts["num_thread"])
        opts["num_thread"] = 1
    if temperature is not None:
        opts["temperature"] = temperature

    kwargs: dict[str, Any] = {"model": model, "messages": messages, "stream": False, "options": opts}
    if explicit_think is not None:
        kwargs["think"] = bool(explicit_think)
    if schema is not None:
        if BaseModel is not None and isinstance(schema, type) and issubclass(schema, BaseModel):
            kwargs["format"] = schema.model_json_schema() if hasattr(schema, "model_json_schema") else schema.schema()
        else:
            kwargs["format"] = schema
    elif response_format is not None:
        if isinstance(response_format, dict):
            if response_format.get("type") == "json_schema" and "json_schema" in response_format:
                kwargs["format"] = response_format["json_schema"].get("schema", "json")
            else:
                kwargs["format"] = "json"
        elif response_format == "json":
            kwargs["format"] = "json"

    try:
        resp = _ollama_client().chat(**kwargs)
    except TypeError:
        if "think" in kwargs:
            kwargs.pop("think")
            resp = _ollama_client().chat(**kwargs)
        else:
            raise
    try:
        content = resp.message.content
    except AttributeError:
        content = resp["message"]["content"]
    return ChatResult(
        content=content,
        prompt_tokens=getattr(resp, "prompt_eval_count", "N/A"),
        completion_tokens=getattr(resp, "eval_count", "N/A"),
        model=_served_model(resp),
    )


def _b64_data_url(path):
    import base64
    import io
    import mimetypes

    # Vertex Gemma 4 MaaS rejects grayscale PNGs (including RGB-mode PNGs where R==G==B on every pixel).
    try:
        from PIL import Image
        import numpy as np

        with Image.open(path) as im:
            rgb = im.convert("RGB") if im.mode != "RGB" else im
            arr = np.asarray(rgb).copy()
            pure_gray_rgb = bool(
                arr.ndim == 3
                and arr.shape[2] == 3
                and arr.size > 0
                and np.array_equal(arr[:, :, 0], arr[:, :, 1])
                and np.array_equal(arr[:, :, 0], arr[:, :, 2])
            )
            if im.mode != "RGB" or pure_gray_rgb:
                if pure_gray_rgb:
                    arr[0, 0, 2] = np.uint8(int(arr[0, 0, 2]) ^ 1)
                buf = io.BytesIO()
                Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
                return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"
    except Exception:
        pass

    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as fh:
        return f"data:{mime};base64,{base64.b64encode(fh.read()).decode()}"


def _vertex_chat(
    messages,
    model,
    images,
    temperature=None,
    response_format=None,
    schema=None,
) -> ChatResult:
    from research_assistant import config
    from research_assistant.shared import vertex_auth

    base_url = vertex_auth.vertex_base_url(config.VERTEX_PROJECT, config.VERTEX_LOCATION)
    token = vertex_auth.get_access_token()
    try:
        return _openai_chat(
            messages,
            model,
            images,
            temperature=temperature,
            response_format=response_format,
            schema=schema,
            endpoint=(base_url, token),
        )
    except Exception as exc:
        if not _is_vertex_auth_error(exc):
            raise
        _evict_cached_openai_client(base_url, token)
        fresh_token = vertex_auth.get_access_token(force_refresh=True)
        return _openai_chat(
            messages,
            model,
            images,
            temperature=temperature,
            response_format=response_format,
            schema=schema,
            endpoint=(base_url, fresh_token),
        )


def _openai_chat(
    messages,
    model,
    images,
    temperature=None,
    response_format=None,
    schema=None,
    endpoint: tuple[str, str] | None = None,
) -> ChatResult:
    from research_assistant import config

    base_url, api_key = endpoint if endpoint is not None else _cloud_endpoint_and_key(model)

    timeout_val = float(getattr(config, "LLM_REQUEST_TIMEOUT", 60.0))
    client = _get_openai_client(base_url=base_url, api_key=api_key, timeout=timeout_val)

    if images:
        messages = list(messages)
        last = messages[-1]
        parts = [{"type": "text", "text": last["content"]}]
        parts += [
            {"type": "image_url", "image_url": {"url": _b64_data_url(p)}} for p in images
        ]
        messages[-1] = {**last, "content": parts}

    kwargs: dict[str, Any] = {"model": model, "messages": messages, "stream": False, "timeout": timeout_val}
    if temperature is not None:
        kwargs["temperature"] = temperature

    if schema is not None:
        if BaseModel is not None and isinstance(schema, type) and issubclass(schema, BaseModel):
            schema_name = getattr(schema, "__name__", "StructuredResponse")
            schema_dict = schema.model_json_schema() if hasattr(schema, "model_json_schema") else schema.schema()
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema_dict},
            }
        elif isinstance(schema, dict):
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "StructuredResponse", "schema": schema},
            }
        else:
            kwargs["response_format"] = {"type": "json_object"}
    elif response_format is not None:
        kwargs["response_format"] = response_format

    resp = client.chat.completions.create(**kwargs)
    usage = getattr(resp, "usage", None)
    return ChatResult(
        content=resp.choices[0].message.content,
        prompt_tokens=getattr(usage, "prompt_tokens", "N/A"),
        completion_tokens=getattr(usage, "completion_tokens", "N/A"),
        model=_served_model(resp),
    )


# ─── Streaming chat ──────────────────────────────────────────────────────────
# Agent 7 streams token-by-token. Kept behind the same backend switch as chat()
# so no agent has to import a provider SDK to do it.


def chat_stream(messages, model=None, options=None, temperature=None, backend=None):
    """Yield content deltas as plain strings.

    Args:
        messages: list of ``{"role", "content"}`` dicts.
        model:    model id; defaults to config.LLM_MODEL.
        options:  ollama runtime options (e.g. CHAT_OLLAMA_OPTIONS). The
                  OpenAI-compatible backend has no equivalent and ignores it.
        temperature: sampling temperature; None leaves the provider default.
        backend:  explicit backend ("ollama", "openai" or "vertex"). None
                  falls back to config.LLM_BACKEND.

    Deliberately not a generator itself, so an unknown backend raises at the
    call rather than on the first ``next()``.
    """
    eff_backend = _infer_backend(model, backend)

    model = model or CHAT_MODEL
    opts = dict(options) if options is not None else {}
    opts.setdefault("num_ctx", 4096)
    if opts.get("num_thread", 0) > 2:
        logger.warning("Clamping excessive num_thread %d to CPU-safe bound (1)", opts["num_thread"])
        opts["num_thread"] = 1
    if eff_backend == "vertex":
        return _vertex_stream(messages, model, temperature=temperature)
    if eff_backend == "openai":
        fallback_allowed = _ollama_fallback_allowed(backend)
        if not fallback_allowed:
            return _openai_stream(messages, model, temperature=temperature)
        return _openai_stream_with_fallback(messages, model, opts, temperature=temperature)
    if eff_backend == "ollama":
        return _ollama_stream(messages, model, opts, temperature=temperature)
    raise ValueError(
        f"Unknown LLM_BACKEND {eff_backend!r} (expected 'ollama', 'openai' or 'vertex')"
    )


def _vertex_stream(messages, model, temperature=None):
    from research_assistant import config
    from research_assistant.shared import vertex_auth

    base_url = vertex_auth.vertex_base_url(config.VERTEX_PROJECT, config.VERTEX_LOCATION)
    token = vertex_auth.get_access_token()
    yielded_any = False
    try:
        for chunk in _openai_stream(
            messages, model, temperature=temperature, endpoint=(base_url, token)
        ):
            yielded_any = True
            yield chunk
        return
    except Exception as exc:
        if yielded_any or not _is_vertex_auth_error(exc):
            raise
    _evict_cached_openai_client(base_url, token)
    fresh_token = vertex_auth.get_access_token(force_refresh=True)
    yield from _openai_stream(
        messages, model, temperature=temperature, endpoint=(base_url, fresh_token)
    )


def _openai_stream_with_fallback(messages, model, opts, temperature=None):
    base_url, api_key = _cloud_endpoint_and_key(model)
    if api_key and (base_url, str(api_key)) in _UNUSABLE_CLOUD_KEYS:
        fb_model = _resolve_ollama_fallback_model()
        yield from _ollama_stream(messages, fb_model, opts, temperature=temperature)
        return

    yielded_any = False
    try:
        for chunk in _openai_stream(messages, model, temperature=temperature):
            yielded_any = True
            yield chunk
    except Exception as exc:
        if yielded_any:
            raise
        if api_key and _is_hard_auth_or_billing_error(exc):
            _UNUSABLE_CLOUD_KEYS.add((base_url, str(api_key)))
        fb_model = _resolve_ollama_fallback_model()
        logger.warning(
            "Cloud LLM stream (%s) unavailable (%s); falling back to local Ollama (%s).",
            model, exc, fb_model,
        )
        try:
            yield from _ollama_stream(messages, fb_model, opts, temperature=temperature)
        except Exception:
            raise exc


def _ollama_stream(messages, model, options=None, temperature=None):
    opts = dict(options) if options is not None else {}
    opts.setdefault("num_ctx", 4096)
    if opts.get("num_thread", 0) > 2:
        logger.warning("Clamping excessive num_thread %d to CPU-safe bound (1)", opts["num_thread"])
        opts["num_thread"] = 1
    if temperature is not None:
        opts["temperature"] = temperature

    kwargs = {"model": model, "messages": messages, "stream": True, "options": opts}
    for chunk in _ollama_client().chat(**kwargs):
        try:
            content = chunk.message.content
        except AttributeError:
            content = (chunk.get("message") or {}).get("content")
        if content:
            yield content


def _openai_stream(messages, model, temperature=None, endpoint: tuple[str, str] | None = None):
    from research_assistant import config

    base_url, api_key = endpoint if endpoint is not None else _cloud_endpoint_and_key(model)

    timeout_val = float(getattr(config, "LLM_REQUEST_TIMEOUT", 60.0))
    client = _get_openai_client(base_url=base_url, api_key=api_key, timeout=timeout_val)
    kwargs = {"model": model, "messages": messages, "stream": True, "timeout": timeout_val}
    if temperature is not None:
        kwargs["temperature"] = temperature
    stream = client.chat.completions.create(**kwargs)
    for chunk in stream:
        # Role-only opening frames and usage-only terminal frames carry no text.
        if not getattr(chunk, "choices", None):
            continue
        content = getattr(chunk.choices[0].delta, "content", None)
        if content:
            yield content


# ─── Embeddings ──────────────────────────────────────────────────────────────
# Returns an object implementing the LangChain Embeddings interface
# (embed_documents / embed_query).


class _InferenceClientEmbeddings:
    """huggingface_hub.InferenceClient feature-extraction as a LangChain Embeddings."""

    def __init__(self, model):
        from huggingface_hub import InferenceClient

        self._model = model
        self._client = InferenceClient(token=HF_TOKEN)

    def embed_documents(self, texts):
        out = self._client.feature_extraction(list(texts), model=self._model)
        return [row.tolist() if hasattr(row, "tolist") else list(row) for row in out]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class _OpenAIEmbeddings:
    """OpenAI-compatible /embeddings endpoint as a LangChain Embeddings."""

    def __init__(self, model):
        from research_assistant import config

        self._model = model
        base_url, api_key = _cloud_endpoint_and_key(model)
        timeout_val = float(getattr(config, "LLM_REQUEST_TIMEOUT", 60.0))
        self._client = _get_openai_client(base_url=base_url, api_key=api_key, timeout=timeout_val)

    def embed_documents(self, texts):
        items = list(texts)
        if not items:
            return []
        resp = self._client.embeddings.create(model=self._model, input=items)
        data = sorted(resp.data, key=lambda d: getattr(d, "index", 0))
        return [d.embedding for d in data]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


NOMIC_DOC_PREFIX = "search_document: "
NOMIC_QUERY_PREFIX = "search_query: "


class _PrefixedEmbeddings:
    """nomic-embed-text's task prefixes. Applied only to a v2 index: v1 vectors
    were computed without them, and prefixed queries against unprefixed
    documents are worse than neither."""

    def __init__(self, inner, doc_prefix, query_prefix):
        self._inner = inner
        self._dp = doc_prefix
        self._qp = query_prefix

    def embed_documents(self, texts):
        return self._inner.embed_documents([self._dp + t for t in texts])

    def embed_query(self, text):
        return self._inner.embed_query(self._qp + text)


GEMMA_QUERY_PREFIX = "task: search result | query: "
GEMMA_DOC_PREFIX = "title: none | text: "
# Ollama silently ignores an image sent in the wrong field (it returns a
# text-only vector for the empty text with prompt_eval_count None or <= 4).
# A valid image crop in embeddinggemma-2 produces ~70-260 tokens depending on
# aspect ratio and size. Any count far below ~20 means the image was ignored.
_MIN_IMAGE_TOKENS = 20


def _ollama_host():
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").strip().rstrip("/")
    return host if "://" in host else f"http://{host}"


class _GemmaEmbeddings:
    """embeddinggemma-2 through Ollama's /api/embed: text and images, one space.

    Text takes the model's task prefixes (a query and a document are embedded
    differently; without them it retrieves measurably worse). An image is sent
    as ``input=[{"text": "", "image": <base64>}]`` and takes no prefix. The
    ``images=`` field and the older /api/embeddings endpoint are not used: both
    ignore the image without an error.
    """

    def __init__(self, model):
        self._model = model

    def _post(self, inputs):
        import requests

        resp = requests.post(
            f"{_ollama_host()}/api/embed",
            json={"model": self._model, "input": inputs, "truncate": True},
            timeout=600,
        )
        if resp.status_code != 200:
            error_msg = resp.text.strip()
            raise RuntimeError(f"Ollama /api/embed error {resp.status_code}: {error_msg}")
        return resp.json()

    def embed_documents(self, texts):
        texts = list(texts)
        if not texts:
            return []
        return self._post([GEMMA_DOC_PREFIX + t for t in texts])["embeddings"]

    def embed_query(self, text):
        return self._post([GEMMA_QUERY_PREFIX + text])["embeddings"][0]

    def build_id(self):
        """Short digest of the local model build, or None when Ollama will not say.

        `embeddinggemma-2:latest` is a moving name: a machine that pulled it later,
        or a different quantisation, embeds slightly differently. Vectors from one
        build queried with another degrade retrieval without any error."""
        import requests

        try:
            tags = requests.get(f"{_ollama_host()}/api/tags", timeout=5).json()
        except Exception:                                      # noqa: BLE001
            return None
        for entry in tags.get("models", []):
            name = entry.get("name", "")
            if name == self._model or name.startswith(self._model + ":"):
                return (entry.get("digest") or "")[:12] or None
        return None

    def embed_image(self, image_path):
        import base64

        with open(image_path, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode()
        data = self._post([{"text": "", "image": b64}])
        tokens = data.get("prompt_eval_count")
        if tokens is not None and tokens < _MIN_IMAGE_TOKENS:
            raise RuntimeError(
                f"{self._model} embedded {image_path} as {tokens} tokens: the image "
                "did not reach the model (is this Ollama build multimodal?)"
            )
        return data["embeddings"][0]


class _OllamaDenseEmbeddings:
    """High-context dense text embedder (e.g. bge-m3, 1024-d, 8192-token context) via Ollama /api/embed."""

    def __init__(self, model: str, num_ctx: int = 8192, num_thread: int | None = None):
        self._model = model
        self._num_ctx = int(num_ctx)
        self._num_thread = None if num_thread is None else max(0, int(num_thread))

    def _options(self) -> dict[str, int]:
        from research_assistant import config

        opts: dict[str, int] = {"num_ctx": self._num_ctx}
        nt = (
            self._num_thread
            if self._num_thread is not None
            else int(getattr(config, "EMBED_NUM_THREADS", 0) or 0)
        )
        if nt > 0:
            opts["num_thread"] = nt
        return opts

    def _post(self, inputs: list[str]) -> dict:
        import requests

        resp = requests.post(
            f"{_ollama_host()}/api/embed",
            json={
                "model": self._model,
                "input": inputs,
                "truncate": True,
                "options": self._options(),
            },
            timeout=600,
        )
        if resp.status_code != 200:
            error_msg = resp.text.strip()
            raise RuntimeError(f"Ollama /api/embed error {resp.status_code}: {error_msg}")
        return resp.json()

    def embed_documents(self, texts):
        items = list(texts)
        if not items:
            return []
        return self._post(items)["embeddings"]

    def embed_query(self, text):
        return self._post([text])["embeddings"][0]

    def build_id(self):
        """Short digest of the local model build, or None when Ollama is unreachable."""
        import requests

        try:
            tags = requests.get(f"{_ollama_host()}/api/tags", timeout=5).json()
        except Exception:  # noqa: BLE001
            return None
        for entry in tags.get("models", []):
            name = entry.get("name", "")
            if name == self._model or name.startswith(self._model + ":"):
                return (entry.get("digest") or "")[:12] or None
        return None


_embeddings_singleton = None
# (embeddings object, width) keyed by id(); the object is kept so its id is never reused.
_dim_cache: dict = {}
_embeddings_lock = threading.Lock()


def embedding_dim(embeddings) -> int:
    """The vector width of an embeddings object, probed once per object (thread-safe).

    LanceDB tables are created at a fixed width, so the width must come from the
    embedder that will fill them rather than a constant.
    """
    key = id(embeddings)
    with _embeddings_lock:
        cached = _dim_cache.get(key)
        if cached is not None and cached[0] is embeddings:
            return cached[1]
    width = len(embeddings.embed_query("dimension probe"))
    with _embeddings_lock:
        _dim_cache[key] = (embeddings, width)
    return width


def get_embeddings(model=None):
    """Return a process-wide singleton embeddings object for EMBED_BACKEND (thread-safe)."""
    global _embeddings_singleton
    if _embeddings_singleton is not None:
        return _embeddings_singleton
    with _embeddings_lock:
        if _embeddings_singleton is None:
            model = model or EMBED_MODEL
            if EMBED_BACKEND == "huggingface":
                logger.info("Embeddings: huggingface InferenceClient (%s)", model)
                instance = _InferenceClientEmbeddings(model)
            elif EMBED_BACKEND == "openai":
                logger.info("Embeddings: OpenAI-compatible endpoint (%s)", model)
                instance = _OpenAIEmbeddings(model)
            elif EMBED_BACKEND == "ollama" and model.startswith("embeddinggemma"):
                logger.info("Embeddings: %s (text and images) via Ollama", model)
                instance = _GemmaEmbeddings(model)
            elif EMBED_BACKEND == "ollama" and model.startswith("bge-m3"):
                logger.info("Embeddings: %s (1024-d dense text, 8192 ctx) via Ollama", model)
                instance = _OllamaDenseEmbeddings(model, num_ctx=8192)
            elif EMBED_BACKEND == "ollama":
                from langchain_ollama import OllamaEmbeddings

                try:
                    instance = OllamaEmbeddings(model=model, num_ctx=4096)
                except TypeError:
                    instance = OllamaEmbeddings(model=model)
            else:
                raise ValueError(
                    f"Unknown EMBED_BACKEND {EMBED_BACKEND!r} "
                    "(expected 'ollama', 'openai' or 'huggingface')"
                )
            if INDEX_VERSION >= 2 and model.startswith("nomic-embed"):
                logger.info("Embeddings: nomic task prefixes on (index v%d)", INDEX_VERSION)
                instance = _PrefixedEmbeddings(
                    instance, NOMIC_DOC_PREFIX, NOMIC_QUERY_PREFIX
                )
            _embeddings_singleton = instance
    return _embeddings_singleton
