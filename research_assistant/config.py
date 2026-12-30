"""
Central configuration for the Research Assistant pipeline.

All model names, paths and tunable constants live here so that changing a model
or a path only requires editing one file.
"""

import os
from collections.abc import MutableMapping


def load_env_files(paths: list[str], protected: frozenset[str],
                   environ: MutableMapping[str, str] = os.environ) -> None:
    """Merge .env files into `environ`, in order; later files win over earlier ones.

    Keys in `protected` (the real environment at startup) are never overwritten, so a
    variable the caller exported beats every file. Before 2026-11-02 this was
    load_dotenv(override=True), which let a stale `.env` clobber the real environment, and a
    live GEMINI_API_KEY in the maintainer's `.env` switched every test run to paid API calls.
    A missing file, or no python-dotenv, is a no-op.
    """
    try:
        from dotenv import dotenv_values
    except ImportError:
        return
    for path in paths:
        if not os.path.isfile(path):
            continue
        for key, value in dotenv_values(path).items():
            if value is not None and key not in protected:
                environ[key] = value


# ─── Roots ───────────────────────────────────────────────────────────────────
# config.py now lives inside the package, so the project root is two levels up.
PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PACKAGE_ROOT)

# What the process was started with. Real environment > DATA_DIR/.env > project .env > ~/.env.
# CITATION_DISABLE_DOTENV=1 skips every .env file (the test suite sets it).
_REAL_ENV = globals().get("_REAL_ENV") or frozenset(os.environ)
_DOTENV_ENABLED = os.environ.get("CITATION_DISABLE_DOTENV") != "1"
_DOTENV_LOADED_KEYS: set[str] = set()
_AUTO_SET_MODEL_ENV_KEYS: set[str] = set()


def _home_dotenv_paths() -> list[str]:
    home = os.environ.get("HOME")
    if not home:
        return []
    cand = os.path.join(home, ".env")
    if os.path.abspath(cand) == os.path.abspath(os.path.join(PROJECT_ROOT, ".env")):
        return []
    return [cand]


if _DOTENV_ENABLED:
    _before_proj_env = dict(os.environ)
    load_env_files([*_home_dotenv_paths(), os.path.join(PROJECT_ROOT, ".env")], _REAL_ENV)
    for _k, _v in os.environ.items():
        if _k not in _REAL_ENV and _before_proj_env.get(_k) != _v:
            _DOTENV_LOADED_KEYS.add(_k)

# Everything the pipeline *writes* is anchored here, separate from the source
# tree. Set CITATION_DATA_DIR to a writable path (e.g. /data) on a read-only or
# ephemeral host. Resolved after the project .env so that file can set it.
DATA_DIR = os.environ.get("CITATION_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))

if _DOTENV_ENABLED:
    _before_data_env = dict(os.environ)
    load_env_files([os.path.join(DATA_DIR, ".env")], _REAL_ENV)
    for _k, _v in os.environ.items():
        if _k not in _REAL_ENV and _before_data_env.get(_k) != _v:
            _DOTENV_LOADED_KEYS.add(_k)


def _dotenv_paths() -> list[str]:
    return [*_home_dotenv_paths(), os.path.join(PROJECT_ROOT, ".env"), os.path.join(DATA_DIR, ".env")]


def _dotenv_signature(paths: list[str]) -> tuple:
    sig = []
    for path in paths:
        try:
            st_res = os.stat(path)
            sig.append((path, st_res.st_mtime_ns, st_res.st_size))
        except OSError:
            sig.append((path, None, None))
    return tuple(sig)


_LAST_DOTENV_SIG = _dotenv_signature(_dotenv_paths()) if _DOTENV_ENABLED else ()


# ─── Hardware CPU Guardrails ─────────────────────────────────────────────────
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")

try:
    import torch
    torch.set_num_threads(1)
except Exception:
    pass


# ─── Env helpers ─────────────────────────────────────────────────────────────

def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# ─── LLM / Embedding Backend ─────────────────────────────────────────────────
# "ollama" (default) talks to a local Ollama daemon. "openai" talks to any
# OpenAI-compatible chat endpoint (including Google Gemini) — set OPENAI_BASE_URL
# and OPENAI_API_KEY, or set GEMINI_API_KEY.
GEMINI_API_KEY  = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

LLM_BACKEND     = os.environ.get("LLM_BACKEND")
if LLM_BACKEND is None:
    # When GEMINI_API_KEY is supplied, default to OpenAI-compatible Gemini endpoint
    LLM_BACKEND = "openai" if GEMINI_API_KEY else "ollama"
LLM_BACKEND     = LLM_BACKEND.lower()

# ─── Default models ──────────────────────────────────────────────────────────
# The one place a model name is written down. The docs tell users to
# `ollama pull` exactly DEFAULT_OLLAMA_MODEL and DEFAULT_EMBED_MODEL, and
# tests/test_defaults.py fails if either a doc or another module disagrees.
DEFAULT_OLLAMA_MODEL = "gemma4:e2b"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_VERTEX_MODEL = "google/gemma-4-26b-a4b-it-maas"
DEFAULT_EMBED_MODEL  = "embeddinggemma-2"
DEFAULT_V5_EMBED_MODEL = "bge-m3"
DEFAULT_GEMINI_EMBED_MODEL = "gemini-embedding-001"
HOSTED_BACKENDS      = ("openai", "vertex")
VERTEX_PROJECT       = (os.environ.get("VERTEX_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip() or None
VERTEX_LOCATION      = (os.environ.get("VERTEX_LOCATION") or "").strip() or "global"
# Hosted Gemini models offered in the UI model pickers, cheapest first.
GEMINI_CHAT_MODELS = (DEFAULT_GEMINI_MODEL, "gemini-3.5-pro")
# True when running inside Google Cloud Run (K_SERVICE is injected by the runtime).
IS_CLOUD_RUN = bool(os.environ.get("K_SERVICE"))
# Spelling used by installs from before 2026-11-02, when the default was the
# MLX build; an env var still holding either spelling means "use the default".
_LEGACY_DEFAULT_OLLAMA_MODELS = (DEFAULT_OLLAMA_MODEL, f"{DEFAULT_OLLAMA_MODEL}-mlx")


def _resolve_model_var(name: str, default: str, ignore_legacy: bool) -> str:
    raw = os.environ.get(name)
    if raw is None or (ignore_legacy and (raw == "" or raw in _LEGACY_DEFAULT_OLLAMA_MODELS)):
        return default
    return raw


# ─── Index version ───────────────────────────────────────────────────────────
# Every on-disk name the index uses is derived from this, so an index built
# with a different embedder lives beside the others and never opens one of
# theirs for writing. 1 = unsuffixed (the original semantic-chunk index),
# 2 = GROBID chunks embedded with nomic, 3 = GROBID chunks and figure images
# embedded with embeddinggemma-2, 4 = Cloud Run Gemini embeddings,
# 5 = Universal Extractor + VLM Figure Readout + bge-m3 (1024-d).
# Indexes 1 and 2 are read-only history: nothing in this package writes to them any more.
INDEX_VERSION = _env_int("CITATION_INDEX_VERSION", 3)
_INDEX_SUFFIX = f"_v{INDEX_VERSION}"
_DEFAULT_LOCAL_EMBED_MODEL = DEFAULT_V5_EMBED_MODEL if INDEX_VERSION >= 5 else DEFAULT_EMBED_MODEL


# When Gemini is used, default to the official Google OpenAI-compatible endpoint
# and gemini-3.5-flash-lite, but keep EMBED_BACKEND="ollama" by default locally so
# existing chunks work without re-indexing. On Cloud Run (no local Ollama daemon
# unless OLLAMA_HOST is explicitly set), default to hosted Gemini embeddings.
LLM_REQUEST_TIMEOUT = _env_int("LLM_REQUEST_TIMEOUT", 60)

# Seconds an Ollama request may take before the client gives up. Without one a
# wedged local model hangs a pipeline job forever, and since only one job runs
# at a time that blocks every other. Generous by default: a cold load of a big
# model plus a long judgement prompt on CPU legitimately takes minutes.
OLLAMA_REQUEST_TIMEOUT = _env_int("CITATION_OLLAMA_TIMEOUT", 600)

if LLM_BACKEND == "vertex":
    _default_base_url = (
        f"https://aiplatform.googleapis.com/v1/projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}/endpoints/openapi"
        if VERTEX_PROJECT
        else "https://router.huggingface.co/v1"
    )
    _default_llm_model = DEFAULT_VERTEX_MODEL
    _default_embed_backend = "ollama"
    _default_embed_model = _DEFAULT_LOCAL_EMBED_MODEL
elif LLM_BACKEND == "openai" and GEMINI_API_KEY:
    _default_base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    _default_llm_model = DEFAULT_GEMINI_MODEL
    if IS_CLOUD_RUN and not os.environ.get("OLLAMA_HOST"):
        _default_embed_backend = "openai"
        _default_embed_model = DEFAULT_GEMINI_EMBED_MODEL
    else:
        _default_embed_backend = "ollama"
        _default_embed_model = _DEFAULT_LOCAL_EMBED_MODEL
    if os.environ.get("CITATION_LLM_MODEL") in (None, "", *_LEGACY_DEFAULT_OLLAMA_MODELS):
        os.environ["CITATION_LLM_MODEL"] = _default_llm_model
        _AUTO_SET_MODEL_ENV_KEYS.add("CITATION_LLM_MODEL")
    if os.environ.get("CITATION_CHAT_MODEL") in (None, "", *_LEGACY_DEFAULT_OLLAMA_MODELS):
        os.environ["CITATION_CHAT_MODEL"] = _default_llm_model
        _AUTO_SET_MODEL_ENV_KEYS.add("CITATION_CHAT_MODEL")
else:
    _default_base_url = "https://router.huggingface.co/v1"
    _default_llm_model = DEFAULT_OLLAMA_MODEL
    _default_embed_backend = LLM_BACKEND
    _default_embed_model = _DEFAULT_LOCAL_EMBED_MODEL

EMBED_BACKEND   = os.environ.get("CITATION_EMBED_BACKEND", _default_embed_backend).lower()

OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", _default_base_url)
if "generativelanguage.googleapis.com" in OPENAI_BASE_URL and GEMINI_API_KEY:
    OPENAI_API_KEY = GEMINI_API_KEY
else:
    OPENAI_API_KEY  = os.environ.get("OPENAI_API_KEY") or os.environ.get("HF_TOKEN") or GEMINI_API_KEY
HF_TOKEN        = os.environ.get("HF_TOKEN") or OPENAI_API_KEY

# ─── Models ──────────────────────────────────────────────────────────────────
LLM_MODEL       = _resolve_model_var("CITATION_LLM_MODEL", _default_llm_model, LLM_BACKEND == "vertex")
CHAT_MODEL      = _resolve_model_var("CITATION_CHAT_MODEL", _default_llm_model, LLM_BACKEND == "vertex")
OLLAMA_CHAT_MODELS = (
    DEFAULT_OLLAMA_MODEL,
    "llama3.2:latest",
    "mistral:latest",
    "qwen2.5:latest",
    "deepseek-r1:8b",
)

# embeddinggemma-2 embeds text and images into one space, which is what lets a
# text query find a figure. Any other embedder indexes text only (no figure
# images) and must be set together with a fresh CITATION_INDEX_VERSION.
EMBED_MODEL     = os.environ.get("CITATION_EMBED_MODEL", _default_embed_model)
EMBED_IMAGES    = EMBED_BACKEND == "ollama" and EMBED_MODEL.startswith("embeddinggemma-2")


# ─── Chat Model Runtime Options ──────────────────────────────────────────────
CHAT_OLLAMA_OPTIONS = {
    "num_ctx": _env_int("CITATION_CHAT_NUM_CTX", 4096),           # Context window
}
TASK_OLLAMA_OPTIONS = {"num_ctx": _env_int("CITATION_TASK_NUM_CTX", 4096)}
CHAT_WINDOW_TOKENS          = _env_int(
    "CITATION_CHAT_WINDOW_TOKENS",
    32768 if LLM_BACKEND in HOSTED_BACKENDS else CHAT_OLLAMA_OPTIONS.get("num_ctx", 4096),
)
CHAT_CONDENSE               = _env_bool("CITATION_CHAT_CONDENSE", True)
CHAT_CONTEXT_MAX_CHARS      = _env_int("CITATION_CHAT_CONTEXT_MAX_CHARS", 7000)
CHAT_ANSWER_RESERVE_TOKENS  = _env_int("CITATION_CHAT_ANSWER_RESERVE_TOKENS", 700)
CHAT_PER_DOC_CAP            = _env_int("CITATION_CHAT_PER_DOC_CAP", 3)
CHAT_FOCUS_TOP_K            = _env_int("CITATION_CHAT_FOCUS_TOP_K", 2)
CHAT_TEMPERATURE            = float(os.environ.get("CITATION_CHAT_TEMPERATURE", "0.3"))


# ─── Vector & Columnar Database (LanceDB Native) ───────────────────────────
LANCEDB_PATH     = os.environ.get("CITATION_LANCEDB_PATH", os.path.join(DATA_DIR, "lancedb"))
COLLECTION_NAME  = f"physics_papers{_INDEX_SUFFIX}"       # detail chunks (stage-2 retrieval)
SUMMARY_COLLECTION_NAME = f"physics_summaries{_INDEX_SUFFIX}"   # one summary per document (stage 1)
LANCE_TABLE_NAME = COLLECTION_NAME
LANCE_SUMMARY_TABLE_NAME = SUMMARY_COLLECTION_NAME
QUARANTINE_TABLE_NAME    = f"quarantine_chunks{_INDEX_SUFFIX}"

# ─── Docling Document Conversion Settings ────────────────────────────────────
DOCLING_PDF_BACKEND           = os.environ.get("CITATION_DOCLING_PDF_BACKEND", "pypdfium2")
DOCLING_IMAGE_SCALE           = float(os.environ.get("CITATION_DOCLING_IMAGE_SCALE", "2.0"))
DOCLING_MIN_FIG_PX            = _env_int("CITATION_DOCLING_MIN_FIG_PX", 60)
DOCLING_FIGURE_PADDING        = float(os.environ.get("CITATION_DOCLING_FIGURE_PADDING", "14.0"))
DOCLING_CACHE_DIR             = os.path.join(DATA_DIR, "docling_cache")
DOCLING_DO_TABLE_STRUCTURE    = _env_bool("CITATION_DOCLING_TABLE_STRUCTURE", True)
DOCLING_DO_FORMULA_ENRICHMENT = _env_bool("CITATION_DOCLING_FORMULA_ENRICHMENT", True)
DOCLING_FORMULA_ENGINE        = os.environ.get("CITATION_DOCLING_FORMULA_ENGINE", "auto").strip().lower() or "auto"
DOCLING_BATCH_SIZE            = max(1, _env_int("CITATION_DOCLING_BATCH_SIZE", 1))
DOCLING_QUEUE_MAX_SIZE        = max(2, _env_int("CITATION_DOCLING_QUEUE_MAX_SIZE", 4))
DOCLING_NUM_THREADS           = max(1, _env_int("CITATION_DOCLING_NUM_THREADS", 2))

FORMULA_VLM_BATCH_SIZE        = max(1, _env_int("CITATION_FORMULA_VLM_BATCH_SIZE", 10))
FORMULA_VLM_MAX_STRIP_HEIGHT  = max(400, _env_int("CITATION_FORMULA_VLM_MAX_STRIP_HEIGHT", 1800))
FORMULA_VLM_CONCURRENCY       = max(1, _env_int("CITATION_FORMULA_VLM_CONCURRENCY", 2))

# ─── Agentic Multi-Panel VLM Figure Extractor Settings ───────────────────────
FIGURE_VLM_BACKEND   = os.environ.get(
    "CITATION_FIGURE_VLM_BACKEND",
    "vertex" if LLM_BACKEND == "vertex" else "ollama",
).strip().lower()
FIGURE_VLM_MODEL     = os.environ.get("CITATION_FIGURE_VLM_MODEL", "").strip()
FIGURE_VLM_ENABLED   = _env_bool("CITATION_FIGURE_VLM_ENABLED", INDEX_VERSION >= 5)
# Whether ingestion eagerly runs live VLM extraction on every figure in every parsed PDF.
# Default False: figures are cropped and any cached figure_vlm_cache/ readouts are attached
# at ingest time, while citation judging hydrates uncached cited figures lazily on demand.
INGEST_FIGURE_VLM    = _env_bool("CITATION_INGEST_FIGURE_VLM", False)
FIGURE_VLM_CACHE_DIR = os.environ.get(
    "CITATION_FIGURE_VLM_CACHE_DIR", os.path.join(DATA_DIR, "figure_vlm_cache")
)
FIGURE_VLM_CONCURRENCY = max(
    1,
    _env_int(
        "CITATION_FIGURE_VLM_CONCURRENCY",
        3 if FIGURE_VLM_BACKEND in ("vertex", "openai", "gemini", "cloud") else 4,
    ),
)

# ─── Directories ──────────────────────────────────────────────────────────────
RAW_DIR          = os.path.join(DATA_DIR, "raw")
DRAFTS_DIR       = os.path.join(DATA_DIR, "drafts")
PULLED_PDFS_DIR  = os.path.join(DATA_DIR, "pulled_pdfs")
# Figure/table crops written during ingestion. Each crop is handed straight to
# the VLM and never read back — only the generated description enters the
# corpus — so this is a debugging artefact, not corpus data, and is safe to
# delete between runs. It previously resolved to ../extracted_data/images, a
# sibling of the project, which put the output outside the repo, outside
# version control and outside any backup taken of it.
IMAGES_DIR       = os.environ.get(
    "CITATION_IMAGES_DIR", os.path.join(DATA_DIR, "images")
)

# ─── Data Files ───────────────────────────────────────────────────────────────
EXTRACTED_CITATIONS_PATH = os.path.join(DATA_DIR, "extracted_citations.json")
DOWNLOADED_JSON_PATH     = os.path.join(DATA_DIR, "downloaded.json")
FAILED_DOWNLOADS_PATH    = os.path.join(DATA_DIR, "failed_downloads.json")
# Agent 0's manifest: one record per research query it has seeded from, keyed
# by the query string. Same crash-safe rewrite-after-each-write pattern as
# downloaded.json.
SEED_PAPERS_PATH         = os.path.join(DATA_DIR, "seed_papers.json")
INGESTED_MANIFEST_PATH   = os.environ.get(
    "CITATION_INGESTED_MANIFEST_PATH",
    os.path.join(DATA_DIR, f"ingested{_INDEX_SUFFIX}.json"),
)
PIPELINE_STATUS_PATH     = os.path.join(DATA_DIR, "pipeline_status.json")
INGEST_LOCK_PATH         = os.path.join(DATA_DIR, "ingest.lock")
PAPER_INDEX_PATH         = os.path.join(DATA_DIR, "paper_index.json")
DEDUPE_REPORT_PATH       = os.path.join(DATA_DIR, "dedupe_report.json")

# ─── Ingestion Tunables ───────────────────────────────────────────────────────
CHUNK_MIN_LENGTH         = 10       # Discard text chunks shorter than this
EMBED_BATCH_SIZE         = _env_int("CITATION_EMBED_BATCH_SIZE", 64)     # ChromaDB upsert batch size (64 safe for Ollama runner)
EMBED_MAX_CHARS          = _env_int("CITATION_EMBED_MAX_CHARS", 8000 if INDEX_VERSION >= 5 else 4000)


def _default_embed_concurrency(embed_backend: str) -> int:
    if embed_backend in ("openai", "huggingface"):
        return 4
    return min(4, max(1, (os.cpu_count() or 2) // 4))


def _default_embed_num_threads(llm_backend: str, embed_backend: str, embed_concurrency: int) -> int:
    if embed_backend != "ollama" or llm_backend not in HOSTED_BACKENDS:
        return 0
    cpus = os.cpu_count() or 4
    if cpus < 8:
        return 0
    return max(2, min(4, (cpus - 4) // max(1, embed_concurrency)))


EMBED_CONCURRENCY        = max(1, _env_int("CITATION_EMBED_CONCURRENCY", _default_embed_concurrency(EMBED_BACKEND)))
EMBED_NUM_THREADS        = max(
    0,
    _env_int(
        "CITATION_EMBED_NUM_THREADS",
        _default_embed_num_threads(LLM_BACKEND, EMBED_BACKEND, EMBED_CONCURRENCY),
    ),
)

# v2 chunker (INDEX_VERSION >= 2): sentence windows packed within a section.
# ~1,200 chars is ~300 tokens; six of them fill ~1,800 tokens of a 4k window.
CHUNK_TARGET_CHARS       = _env_int("CITATION_CHUNK_TARGET_CHARS", 1200)
CHUNK_MAX_CHARS          = _env_int("CITATION_CHUNK_MAX_CHARS", 1800)
CHUNK_MIN_CHARS          = 200      # shorter windows are dropped (captions exempt)
CHUNK_MIN_ALPHA          = 0.6      # alphabetic ratio below this is font-map garbage

# Figure/table handling. Every figure is cropped from GROBID's box, its caption
# is indexed as text, and (with EMBED_IMAGES) the crop itself is embedded so a
# text query can find it. No model describes the image: a figure is evidence of
# nothing the judge can read, so it is searchable but never cited.
FIGURE_CROP_DPI          = _env_int("CITATION_FIGURE_CROP_DPI", 90)
# Entry types that are found by search but never quoted, cited or judged.
# figure_description is the old VLM text, still present in index v2.
EXCLUDED_FROM_EVIDENCE   = frozenset({"figure_image", "figure_description"})

# Per-document summary written to SUMMARY_COLLECTION_NAME at ingest time — the
# stage-1 "is this paper even relevant" index. One model call per paper.
SUMMARY_MODEL            = os.environ.get("CITATION_SUMMARY_MODEL", "") or None  # None → LLM_MODEL
SUMMARY_FALLBACK_MODEL   = os.environ.get("CITATION_SUMMARY_FALLBACK_MODEL", DEFAULT_OLLAMA_MODEL)
SUMMARY_FALLBACK_BACKEND = os.environ.get("CITATION_SUMMARY_FALLBACK_BACKEND", "ollama")
SUMMARY_MAX_CHARS        = _env_int("CITATION_SUMMARY_MAX_CHARS", 8000)

# ─── Agent 5 — Batch Citer ───────────────────────────────────────────────────
# Sentences per citation-need request. One request for a whole draft makes the
# entire run hostage to a single malformed reply; smaller batches confine that
# to the batch. Too small wastes calls, since each one re-sends the framing.
CITATION_CHECK_BATCH_SIZE = 20

# ─── Agent 8 — Verifier (judgement) ──────────────────────────────────────────
# Default citation check model: Gemma 4 MaaS in vertex mode, gemini-3.5-flash-lite in openai+Gemini mode
if LLM_BACKEND == "vertex":
    _default_judgement_model = DEFAULT_VERTEX_MODEL
elif LLM_BACKEND == "openai" and GEMINI_API_KEY:
    _default_judgement_model = DEFAULT_GEMINI_MODEL
else:
    _default_judgement_model = None
JUDGEMENT_MODEL       = os.environ.get("CITATION_JUDGEMENT_MODEL") or _default_judgement_model or None
# The judgement prompt is a rubric, not a generation task, and its regression
# cases assert exact verdicts — sampling makes both meaningless.
JUDGEMENT_TEMPERATURE = 0.0
# Some hosted models (the default gemini-3.5-flash-lite among them) ignore a
# custom temperature, so temperature 0.0 does not make a verdict repeatable.
# Set CITATION_JUDGEMENT_VOTES above 1 to judge each claim that many times and
# take the majority verdict. Always odd, so a two-way vote cannot tie: an even
# value is raised to the next odd number.
JUDGEMENT_VOTES       = max(1, _env_int("CITATION_JUDGEMENT_VOTES", 1))
if JUDGEMENT_VOTES % 2 == 0:
    JUDGEMENT_VOTES += 1
# When JUDGEMENT_VOTES == 1, cast two tie-breaking votes selectively only when pass 1
# returns a disputed/hedged verdict (Contradicts, Does not support, Partially supports).
JUDGEMENT_SELECTIVE_VOTES = _env_bool("CITATION_JUDGEMENT_SELECTIVE_VOTES", True)
# Chunks judged per cited source. 3 = judge top 3 matching chunks.
JUDGEMENT_TOP_K       = _env_int("CITATION_JUDGEMENT_TOP_K", 3)
# Evidence escalation. The top JUDGEMENT_TOP_K hit(s), each with
# JUDGEMENT_NEIGHBOUR_WINDOW adjacent chunks, are judged first. If that
# verdict reports it did not see enough (sufficiency != sufficient, or
# Unclear / Does not support), the top JUDGEMENT_ESCALATE_TOP_K hits are
# judged once more. 0 disables the second look. The assembled evidence is
# capped so prompt (~5.4k tokens) + evidence stays inside num_ctx below.
JUDGEMENT_ESCALATE_TOP_K     = _env_int("CITATION_JUDGEMENT_ESCALATE_TOP_K", 6)
JUDGEMENT_NEIGHBOUR_WINDOW   = _env_int("CITATION_JUDGEMENT_NEIGHBOUR_WINDOW", 1)
JUDGEMENT_EVIDENCE_MAX_CHARS = _env_int("CITATION_JUDGEMENT_EVIDENCE_MAX_CHARS", 6000)
# Wider full-text evidence budgets. Short papers (e.g. 4-9 page PRL/Nature/PNAS/Optica
# articles up to JUDGEMENT_SHORT_PAPER_MAX_CHARS) are fed in full reading order so
# retrieval misses cannot drop a key definition or equation. Local Ollama runs are
# dynamically capped inside effective_evidence_max_chars() so num_ctx is never overflowed.
JUDGEMENT_SHORT_PAPER_MIN_CHARS = _env_int("CITATION_JUDGEMENT_SHORT_PAPER_MIN_CHARS", 1500)
JUDGEMENT_SHORT_PAPER_MAX_CHARS = _env_int("CITATION_JUDGEMENT_SHORT_PAPER_MAX_CHARS", 45000)
JUDGEMENT_PASS1_MAX_CHARS       = _env_int("CITATION_JUDGEMENT_PASS1_MAX_CHARS", 12000)
JUDGEMENT_ESCALATE_MAX_CHARS    = _env_int("CITATION_JUDGEMENT_ESCALATE_MAX_CHARS", 24000)
JUDGEMENT_SECTION_ESCALATE_MAX_CHARS = _env_int("CITATION_JUDGEMENT_SECTION_ESCALATE_MAX_CHARS", 36000)
# Multimodal figure & plot verification in the citation judge:
# attaches up to JUDGEMENT_MAX_FIGURE_IMAGES cropped figure images (plus cached or
# on-demand [VLM Visual Readout] blocks) when evaluating figure- or plot-backed claims.
JUDGEMENT_MULTIMODAL_FIGURES    = _env_bool("CITATION_JUDGEMENT_MULTIMODAL_FIGURES", True)
JUDGEMENT_MAX_FIGURE_IMAGES     = max(0, _env_int("CITATION_JUDGEMENT_MAX_FIGURE_IMAGES", 2))
JUDGEMENT_ON_DEMAND_FIGURE_VLM  = _env_bool("CITATION_JUDGEMENT_ON_DEMAND_FIGURE_VLM", False)
# The V1.6 rubric is ~5,400 tokens and a full evidence block adds ~1,500 more,
# so the old 4096 no longer held even the prompt: Ollama truncates it —
# silently, from the tail, where the worked examples and the output schema
# live — and the model answers with a bare code fence that fails to parse.
# 24576 leaves headroom for the ~5.4k-token rubric plus full short-paper text
# (up to JUDGEMENT_SHORT_PAPER_MAX_CHARS) on local Ollama models like gemma4:e2b
# without silent truncation. Ignored by the openai backend.
# Optional Ollama thinking toggle (CITATION_JUDGEMENT_OLLAMA_THINK=0/1).
# Default None preserves each model's native behavior — critical for gemma4:e2b,
# which requires thinking enabled to ground verbatim supporting_span quotes
# instead of echoing the claim, while remaining compatible with non-thinking models
# like qwen2.5:7b.
_raw_ollama_think = os.environ.get("CITATION_JUDGEMENT_OLLAMA_THINK", "").strip().lower()
JUDGEMENT_OLLAMA_THINK = (
    True if _raw_ollama_think in ("1", "true", "yes", "on")
    else False if _raw_ollama_think in ("0", "false", "no", "off")
    else None
)
JUDGEMENT_OLLAMA_OPTIONS = {"num_ctx": _env_int("CITATION_JUDGEMENT_NUM_CTX", 24576)}
if JUDGEMENT_OLLAMA_THINK is not None:
    JUDGEMENT_OLLAMA_OPTIONS["think"] = JUDGEMENT_OLLAMA_THINK
# Claims judged per seed-paper audit. The cap bounds cost and runtime;
# set to 0 (or a negative value) for unlimited claims so audits never cut off.
# 100 covers comprehensive seed audits; prioritise_claims orders the spend.
CITATION_AUDIT_MAX_CLAIMS = _env_int("CITATION_AUDIT_MAX_CLAIMS", 100)
# Maximum citation claims per sentence evaluated in seed audit before cluster_skipped.
# Set to 0 to disable per-sentence capping and audit all citations by default.
CITATION_AUDIT_MAX_PAIRS_PER_SENTENCE = _env_int("CITATION_AUDIT_MAX_PAIRS_PER_SENTENCE", 0)

# Paragraph missing references ratio threshold for deferral (e.g. 0.90 for 90%).
# Paragraphs where > this fraction of references are missing are deferred; otherwise,
# available citations are evaluated directly ("worked out").
CITATION_AUDIT_DEFERRED_PAYWALL_THRESHOLD = float(os.environ.get("CITATION_AUDIT_DEFERRED_PAYWALL_THRESHOLD", "0.90"))

# Second-pass adjudication evaluation: automatically re-evaluate citations
# that result in "Unclear / insufficient evidence" or "Low" confidence.
CITATION_JUDGEMENT_SECOND_PASS = _env_bool("CITATION_JUDGEMENT_SECOND_PASS", True)

# The citer accepts a candidate source only if the auditor's judge would
# accept the citation: Supports (or Partially supports, flagged) with a
# verbatim supporting span. On since 2026-09-18: precision 18→21%, end_to_end
# 13→12% (within the 1.6–4.7 pt noise floor), declined 6→25, 2 runs on 64
# cited sentences. Cost: up to three judge calls (the full rubric prompt) per
# sentence that needs a citation, in place of one rewrite call; set
# CITATION_CITER_JUDGE=0 to get the old path.
CITATION_CITER_JUDGE = _env_bool("CITATION_CITER_JUDGE", True)
# The citer searches with a query written from the sentence's paragraph —
# pronouns and "this approach" resolved — instead of the bare sentence, the
# way the audit already does. Off: gate B on 2026-09-18 (raw vs
# contextualized, judge on, 2 runs) moved sentence_hit 34→33% and
# target_precision 22→22% — inside the noise floor, but the rule needs a
# rise. Re-gate with the citer's own prompt before trying again.
# Reuses the audit's contextualizer, so CITATION_AUDIT_CONTEXTUALIZE_QUERIES=False makes this a no-op.
CITATION_CITER_CONTEXTUALIZE = _env_bool("CITATION_CITER_CONTEXTUALIZE", False)
CITATION_AUDIT_CONTEXTUALIZE_QUERIES = _env_bool("CITATION_AUDIT_CONTEXTUALIZE_QUERIES", True)
# Optional advisory pass scanning uncited body sentences for factual claims that may need attribution.
CITATION_AUDIT_CHECK_UNCITED = _env_bool("CITATION_AUDIT_CHECK_UNCITED", False)
CITATION_AUDIT_MAX_UNCITED_SENTENCES = _env_int("CITATION_AUDIT_MAX_UNCITED_SENTENCES", 60)
# CrossRef/OpenAlex bibliography metadata verification pass (detects wrong venues,
# years, missing co-authors, and unverified/potentially fabricated references).
CITATION_AUDIT_VERIFY_BIBLIOGRAPHY = _env_bool("CITATION_AUDIT_VERIFY_BIBLIOGRAPHY", True)


# ─── Search Tunables ──────────────────────────────────────────────────────────
RRF_K            = 60               # Reciprocal Rank Fusion constant
DEFAULT_TOP_K    = 3                # Default number of results to return

# Two-stage retrieval: rank documents by summary similarity, keep the top
# DOC_SELECT_K, optionally have the LLM drop the off-topic ones (DOC_GATE),
# then run the detail search only over what survives.
DOC_SELECT_K     = _env_int("CITATION_DOC_SELECT_K", 6)
# ...plus up to DOC_FLAT_K more papers: those behind the best whole-corpus
# hybrid chunks that summary search missed. Summary top-6 alone put an
# author-cited paper on the shortlist 22-30% of the time; with 6 flat papers
# added, 45-48% (64 cited sentences, 2026-11-10). 0 = summaries only.
DOC_FLAT_K       = _env_int("CITATION_DOC_FLAT_K", 6)
DOC_GATE         = _env_bool("CITATION_DOC_GATE", True)
# One gate call listing every shortlisted summary instead of one call per
# summary. Falls back to per-summary calls when the reply cannot be aligned.
GATE_BATCHED     = _env_bool("CITATION_GATE_BATCHED", True)

# ─── Synthesis (Tab 1 related work) ───────────────────────────────────────────
# map_reduce: per-paper notes, then one synthesis over the notes (1 + N + 1
# calls). single: one call over per-paper passages. Both at a low
# temperature — the model's default of 1.0 is for creative writing, not for a
# grounded overview. The reduce runs at 8k context (as the judge does) so
# eight papers' notes plus a 600-token answer fit.
SYNTHESIS_MODE                = os.environ.get("CITATION_SYNTHESIS_MODE", "map_reduce").lower()
SYNTHESIS_PER_PAPER_CHUNKS    = _env_int("CITATION_SYNTHESIS_PER_PAPER_CHUNKS", 4)
SYNTHESIS_PER_PAPER_MAX_CHARS = _env_int("CITATION_SYNTHESIS_PER_PAPER_MAX_CHARS", 5000)
SYNTHESIS_TEMPERATURE         = float(os.environ.get("CITATION_SYNTHESIS_TEMPERATURE", "0.1"))
SYNTHESIS_OLLAMA_OPTIONS      = {"num_ctx": _env_int("CITATION_SYNTHESIS_NUM_CTX", 8192)}
# The gate keeps ~9 of a 12-paper shortlist; synthesis reads at most this many
# (summary hits first), one notes call each, and 8 is what the reduce context fits.
SYNTHESIS_MAX_PAPERS          = _env_int("CITATION_SYNTHESIS_MAX_PAPERS", 8)


# ─── Technique transfer ───────────────────────────────────────────────────────
TRANSFER_DIR                      = os.path.join(DATA_DIR, "transfer")
TRANSFER_BOTTLENECKS              = _env_int("CITATION_TRANSFER_BOTTLENECKS", 3)
TRANSFER_CARDS_PER_QUERY          = _env_int("CITATION_TRANSFER_CARDS_PER_QUERY", 5)
TRANSFER_TECHNIQUES_PER_BOTTLENECK = _env_int("CITATION_TRANSFER_TECHNIQUES_PER_BOTTLENECK", 5)
TRANSFER_MIN_NEAR_PAPERS          = _env_int("CITATION_TRANSFER_MIN_NEAR_PAPERS", 3)
TRANSFER_NEAR_PASSAGES            = _env_int("CITATION_TRANSFER_NEAR_PASSAGES", 8)
TRANSFER_SOURCE_PASSAGES          = _env_int("CITATION_TRANSFER_SOURCE_PASSAGES", 3)
TRANSFER_PASSAGE_MAX_CHARS        = _env_int("CITATION_TRANSFER_PASSAGE_MAX_CHARS", 7000)
TRANSFER_CARD_MAX_CHARS           = _env_int("CITATION_TRANSFER_CARD_MAX_CHARS", 9000)
TRANSFER_CARD_MAX_TECHNIQUES      = _env_int("CITATION_TRANSFER_CARD_MAX_TECHNIQUES", 3)
# A card names no technique unless it says how it works. Gate F1 failed on vague
# cards ("combine microscopy with DFT"); a one-line "mechanism" is the same label again.
TRANSFER_CARD_MIN_MECHANISM_STEPS = _env_int("CITATION_TRANSFER_CARD_MIN_MECHANISM_STEPS", 2)
TRANSFER_TEMPERATURE             = float(os.environ.get("CITATION_TRANSFER_TEMPERATURE", "0.7"))
TRANSFER_BOTTLENECK_TEMPERATURE   = float(os.environ.get("CITATION_TRANSFER_BOTTLENECK_TEMPERATURE", "0.3"))
TRANSFER_CRITIC_MODEL             = os.environ.get("CITATION_TRANSFER_CRITIC_MODEL") or None
TRANSFER_OLLAMA_OPTIONS           = {"num_ctx": _env_int("CITATION_TRANSFER_NUM_CTX", 8192)}
TRANSFER_PRIOR_ART_DONE            = float(os.environ.get("CITATION_TRANSFER_PRIOR_ART_DONE", "0.85"))
TRANSFER_PRIOR_ART_PARTIAL         = float(os.environ.get("CITATION_TRANSFER_PRIOR_ART_PARTIAL", "0.75"))
TRANSFER_PRIOR_ART_BONUS           = float(os.environ.get("CITATION_TRANSFER_PRIOR_ART_BONUS", "0.25"))
# Reward lost per core row the critic says breaks and the reviser rebuts without conceding.
TRANSFER_CONTESTED_PENALTY         = float(os.environ.get("CITATION_TRANSFER_CONTESTED_PENALTY", "0.2"))
# Reward lost when the critic reports only a partial problem-shape match.
TRANSFER_PARTIAL_SHAPE_PENALTY     = float(os.environ.get("CITATION_TRANSFER_PARTIAL_SHAPE_PENALTY", "0.15"))
# Reward lost by a transfer the critic says only tunes the current method.
TRANSFER_TUNE_PENALTY              = float(os.environ.get("CITATION_TRANSFER_TUNE_PENALTY", "0.5"))
# Worker threads for parallel transfer candidate development.
TRANSFER_MAX_WORKERS               = _env_int("CITATION_TRANSFER_MAX_WORKERS", 3)
# Max open-access papers downloaded & ingested per topic during LLM-guided scouting.
TRANSFER_SCOUT_MAX_PAPERS          = _env_int("CITATION_TRANSFER_SCOUT_MAX_PAPERS", 3)



# ─── Orchestrator Tunables ────────────────────────────────────────────────────
PDF_COOLDOWN_SECONDS     = 30
DRAFT_COOLDOWN_SECONDS   = 2
MANUAL_COOLDOWN_SECONDS  = 5
DEFAULT_WORKERS          = 1
INGEST_WORKERS           = max(1, _env_int("CITATION_INGEST_WORKERS", 1))
MAX_CONCURRENT_PIPELINES     = max(1, _env_int("CITATION_MAX_CONCURRENT_PIPELINES", 1))
MAX_CONCURRENT_READONLY_JOBS = max(1, _env_int("CITATION_MAX_CONCURRENT_READONLY_JOBS", 5))
MAX_QUEUED_JOBS_PER_USER     = max(1, _env_int("CITATION_MAX_QUEUED_JOBS_PER_USER", 3))
LLM_MAX_RETRIES              = max(0, _env_int("CITATION_LLM_MAX_RETRIES", 5))
AUTO_RESUME_TIMED_OUT        = _env_bool("CITATION_AUTO_RESUME_TIMED_OUT", True)
STAGE_WATCHDOG_SECONDS       = max(0, _env_int("CITATION_STAGE_WATCHDOG_SECONDS", 1800))
def _default_verify_concurrency(llm_backend: str) -> int:
    return 3 if llm_backend in HOSTED_BACKENDS else 1


INGEST_CHECKPOINT_BATCH      = max(1, _env_int("CITATION_INGEST_CHECKPOINT_BATCH", 8))
AUDIT_CHECKPOINT_EVERY       = max(1, _env_int("CITATION_AUDIT_CHECKPOINT_EVERY", 5))
VERIFY_CONCURRENCY           = max(
    1,
    _env_int("CITATION_VERIFY_CONCURRENCY", _default_verify_concurrency(LLM_BACKEND)),
)

# ─── Contact Address and User-Agent ──────────────────────────────────────────
# Unpaywall requires a contact email on every request; OpenAlex and Crossref
# use it to route you to their faster "polite" pools. Set UNPAYWALL_EMAIL in
# your environment. Unset it is None, never a placeholder: a made-up address
# would be sent to third parties on your behalf (and was, until 2026-11-02), so
# Unpaywall lookups are skipped and the other APIs fall back to their shared
# pool until you supply a real one.
PROJECT_URL       = "https://github.com/mukims/research_assistant"
UNPAYWALL_EMAIL   = os.environ.get("UNPAYWALL_EMAIL") or None
# What every outbound scholarly-API request identifies itself as.
# The contact goes inside the parentheses: the convention Crossref and OpenAlex
# read their polite-pool address from.
USER_AGENT        = "research_assistant/0.2 (+" + PROJECT_URL + (
    f"; mailto:{UNPAYWALL_EMAIL}" if UNPAYWALL_EMAIL else ""
) + ")"

# ─── Agent 0 — Discoverer ────────────────────────────────────────────────────
# Agent 0 searches a scholarly index whose results come back ranked by
# relevance to a natural-language query and already carry an open-access PDF
# URL — so it never has to resolve a DOI or guess a download location the way
# Agent 2 does for reference chains.
#
# Providers are tried in order until one yields a result whose PDF actually
# downloads. arXiv is first: for a physics tool its preprints are almost always
# what you want and the PDF never 404s, whereas OpenAlex's top hits are often
# paywalled publisher links. OpenAlex (better metadata, no rate limit) and
# Semantic Scholar (keyless pool heavily throttled — set S2_API_KEY) back it up.
SEARCH_PROVIDERS  = os.environ.get(
    "CITATION_SEARCH_PROVIDERS", "arxiv,openalex,semanticscholar"
).split(",")
SEARCH_LIMIT      = 15    # Candidates to rank through looking for an OA PDF
SEED_TOP_K        = max(1, _env_int("CITATION_SEED_TOP_K", 1))  # Seeds to download per query
USE_CROSS_ENCODER = _env_bool("CITATION_USE_CROSS_ENCODER", False)
CROSS_ENCODER_MODEL = os.environ.get(
    "CITATION_CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
CROSS_ENCODER_LOCAL_DIR = os.environ.get(
    "CITATION_CROSS_ENCODER_LOCAL_DIR", os.path.join(DATA_DIR, "models", "cross-encoder")
)

OPENALEX_URL         = "https://api.openalex.org/works"
OPENALEX_CONTENT_URL = "https://content.openalex.org"
# OpenAlex gives requests that supply a contact address the faster "polite"
# pool, and OPENALEX_API_KEY unlocks dedicated rate limits (30 req/s, $1/day free
# tier) plus full-text PDF downloads from content.openalex.org.
OPENALEX_MAILTO   = os.environ.get("OPENALEX_MAILTO") or UNPAYWALL_EMAIL
OPENALEX_API_KEY  = os.environ.get("OPENALEX_API_KEY") or None

S2_API_KEY        = os.environ.get("S2_API_KEY")
S2_SEARCH_URL     = "https://api.semanticscholar.org/graph/v1/paper/search"

# ─── Agent 1 — Extractor (GROBID) ───────────────────────────────────────────
# Default is a GROBID service on localhost:8070 (Docker, see GROBID_DOCKER_IMAGE).
# Point GROBID_SERVER elsewhere to use a remote instance; a shared public one is
# rate-limited and sees your PDFs.
GROBID_SERVER            = os.environ.get("GROBID_SERVER","http://localhost:8070")
GROBID_BATCH_CONCURRENCY = _env_int("GROBID_BATCH_CONCURRENCY", 2)
GROBID_DOCKER_IMAGE      = os.environ.get("GROBID_DOCKER_IMAGE", "grobid/grobid:0.8.1")
GROBID_CONTAINER_NAME    = os.environ.get("GROBID_CONTAINER_NAME", "grobid")
GROBID_START_COMMAND     = os.environ.get("GROBID_START_COMMAND", "")
GROBID_JAR_PATH          = os.environ.get("GROBID_JAR_PATH", "")

# v2 ingestion sends every PDF to processFulltextDocument. One TEI per PDF is
# cached here — the same directory Agent 1 writes, so a seed paper it has
# already processed is never sent twice.
GROBID_TEI_DIR           = os.path.join(RAW_DIR, "grobid_output")
GROBID_FULLTEXT_TIMEOUT  = _env_int("GROBID_FULLTEXT_TIMEOUT", 300)

# ─── OCR Settings ─────────────────────────────────────────────────────────────
# Optical Character Recognition for scanned research papers and handwritten/typed notes
OCR_ENABLED              = _env_bool("CITATION_ENABLE_OCR", True)
OCR_ENGINE               = os.environ.get("CITATION_OCR_ENGINE", "easyocr")  # easyocr | vlm
OCR_DPI                  = _env_int("CITATION_OCR_DPI", 150)
OCR_MIN_CHARS_PER_PAGE   = _env_int("CITATION_OCR_MIN_CHARS_PER_PAGE", 50)
OCR_MODEL_DIR            = os.environ.get("CITATION_OCR_MODEL_DIR", os.path.join(DATA_DIR, "models", "ocr"))
OCR_LANGS                = tuple(
    x.strip() for x in os.environ.get("CITATION_OCR_LANGS", "en").split(",") if x.strip()
) or ("en",)

# ─── Agent 2 — Fetcher ───────────────────────────────────────────────────────
MAX_CITATION_LEN   = 500   # Skip citations longer than this (likely malformed)
ARXIV_RATE_LIMIT   = 3     # Seconds between arXiv requests
UNPAYWALL_SLEEP    = 0.5   # Courtesy sleep after Unpaywall downloads
FETCH_WORKERS      = max(1, _env_int("CITATION_FETCH_WORKERS", 4))   # Concurrent reference fetch workers
FETCH_MAX_PAPERS   = max(0, _env_int("CITATION_FETCH_MAX_PAPERS", 0)) # 0 = unlimited; >0 = top-N by relevance


# ─── Live .env Refresh ───────────────────────────────────────────────────────
_REFRESHABLE_ATTRS = (
    "GEMINI_API_KEY",
    "LLM_BACKEND",
    "VERTEX_PROJECT",
    "VERTEX_LOCATION",
    "EMBED_BACKEND",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "HF_TOKEN",
    "LLM_MODEL",
    "CHAT_MODEL",
    "EMBED_MODEL",
    "EMBED_IMAGES",
    "CHAT_WINDOW_TOKENS",
    "JUDGEMENT_MODEL",
    "INGEST_WORKERS",
    "MAX_CONCURRENT_PIPELINES",
    "MAX_CONCURRENT_READONLY_JOBS",
    "MAX_QUEUED_JOBS_PER_USER",
    "LLM_MAX_RETRIES",
    "AUTO_RESUME_TIMED_OUT",
    "STAGE_WATCHDOG_SECONDS",
    "EMBED_CONCURRENCY",
    "EMBED_NUM_THREADS",
    "INGEST_FIGURE_VLM",
    "INGEST_CHECKPOINT_BATCH",
    "AUDIT_CHECKPOINT_EVERY",
    "VERIFY_CONCURRENCY",
    "UNPAYWALL_EMAIL",
    "USER_AGENT",
    "OPENALEX_MAILTO",
    "OPENALEX_API_KEY",
    "S2_API_KEY",
)


def _apply_env_settings() -> None:
    """Recompute credential, backend and contact settings from os.environ."""
    global GEMINI_API_KEY, LLM_BACKEND, VERTEX_PROJECT, VERTEX_LOCATION
    global EMBED_BACKEND, OPENAI_BASE_URL, OPENAI_API_KEY
    global HF_TOKEN, LLM_MODEL, CHAT_MODEL, EMBED_MODEL, EMBED_IMAGES, CHAT_WINDOW_TOKENS
    global JUDGEMENT_MODEL, INGEST_WORKERS, UNPAYWALL_EMAIL, USER_AGENT, OPENALEX_MAILTO, OPENALEX_API_KEY, S2_API_KEY
    global MAX_CONCURRENT_PIPELINES, MAX_CONCURRENT_READONLY_JOBS, MAX_QUEUED_JOBS_PER_USER, LLM_MAX_RETRIES
    global AUTO_RESUME_TIMED_OUT, STAGE_WATCHDOG_SECONDS, INGEST_CHECKPOINT_BATCH, AUDIT_CHECKPOINT_EVERY
    global EMBED_CONCURRENCY, EMBED_NUM_THREADS, INGEST_FIGURE_VLM, VERIFY_CONCURRENCY

    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    VERTEX_PROJECT = (os.environ.get("VERTEX_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip() or None
    VERTEX_LOCATION = (os.environ.get("VERTEX_LOCATION") or "").strip() or "global"
    llm_backend = os.environ.get("LLM_BACKEND")
    if llm_backend is None:
        llm_backend = "openai" if GEMINI_API_KEY else "ollama"
    LLM_BACKEND = llm_backend.lower()

    default_local_embed = DEFAULT_V5_EMBED_MODEL if INDEX_VERSION >= 5 else DEFAULT_EMBED_MODEL
    if LLM_BACKEND == "vertex":
        default_base_url = (
            f"https://aiplatform.googleapis.com/v1/projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}/endpoints/openapi"
            if VERTEX_PROJECT
            else "https://router.huggingface.co/v1"
        )
        default_llm_model = DEFAULT_VERTEX_MODEL
        default_embed_backend = "ollama"
        default_embed_model = default_local_embed
    elif LLM_BACKEND == "openai" and GEMINI_API_KEY:
        default_base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        default_llm_model = DEFAULT_GEMINI_MODEL
        if IS_CLOUD_RUN and not os.environ.get("OLLAMA_HOST"):
            default_embed_backend = "openai"
            default_embed_model = DEFAULT_GEMINI_EMBED_MODEL
        else:
            default_embed_backend = "ollama"
            default_embed_model = default_local_embed
        if os.environ.get("CITATION_LLM_MODEL") in (None, "", *_LEGACY_DEFAULT_OLLAMA_MODELS):
            os.environ["CITATION_LLM_MODEL"] = default_llm_model
            _AUTO_SET_MODEL_ENV_KEYS.add("CITATION_LLM_MODEL")
        if os.environ.get("CITATION_CHAT_MODEL") in (None, "", *_LEGACY_DEFAULT_OLLAMA_MODELS):
            os.environ["CITATION_CHAT_MODEL"] = default_llm_model
            _AUTO_SET_MODEL_ENV_KEYS.add("CITATION_CHAT_MODEL")
    else:
        default_base_url = "https://router.huggingface.co/v1"
        default_llm_model = DEFAULT_OLLAMA_MODEL
        default_embed_backend = LLM_BACKEND
        default_embed_model = default_local_embed

    EMBED_BACKEND = os.environ.get("CITATION_EMBED_BACKEND", default_embed_backend).lower()
    OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", default_base_url)
    if "generativelanguage.googleapis.com" in OPENAI_BASE_URL and GEMINI_API_KEY:
        OPENAI_API_KEY = GEMINI_API_KEY
    else:
        OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY") or os.environ.get("HF_TOKEN") or GEMINI_API_KEY
    HF_TOKEN = os.environ.get("HF_TOKEN") or OPENAI_API_KEY

    LLM_MODEL = _resolve_model_var("CITATION_LLM_MODEL", default_llm_model, LLM_BACKEND == "vertex")
    CHAT_MODEL = _resolve_model_var("CITATION_CHAT_MODEL", default_llm_model, LLM_BACKEND == "vertex")
    EMBED_MODEL = os.environ.get("CITATION_EMBED_MODEL", default_embed_model)
    EMBED_IMAGES = EMBED_BACKEND == "ollama" and EMBED_MODEL.startswith("embeddinggemma-2")
    CHAT_WINDOW_TOKENS = _env_int(
        "CITATION_CHAT_WINDOW_TOKENS",
        32768 if LLM_BACKEND in HOSTED_BACKENDS else CHAT_OLLAMA_OPTIONS.get("num_ctx", 4096),
    )
    if LLM_BACKEND == "vertex":
        default_judgement = DEFAULT_VERTEX_MODEL
    elif LLM_BACKEND == "openai" and GEMINI_API_KEY:
        default_judgement = DEFAULT_GEMINI_MODEL
    else:
        default_judgement = None
    JUDGEMENT_MODEL = os.environ.get("CITATION_JUDGEMENT_MODEL") or default_judgement or None
    INGEST_WORKERS = max(1, _env_int("CITATION_INGEST_WORKERS", 1))
    MAX_CONCURRENT_PIPELINES = max(1, _env_int("CITATION_MAX_CONCURRENT_PIPELINES", 1))
    MAX_CONCURRENT_READONLY_JOBS = max(1, _env_int("CITATION_MAX_CONCURRENT_READONLY_JOBS", 5))
    MAX_QUEUED_JOBS_PER_USER = max(1, _env_int("CITATION_MAX_QUEUED_JOBS_PER_USER", 3))
    LLM_MAX_RETRIES = max(0, _env_int("CITATION_LLM_MAX_RETRIES", 5))
    AUTO_RESUME_TIMED_OUT = _env_bool("CITATION_AUTO_RESUME_TIMED_OUT", True)
    STAGE_WATCHDOG_SECONDS = max(0, _env_int("CITATION_STAGE_WATCHDOG_SECONDS", 1800))
    INGEST_CHECKPOINT_BATCH = max(1, _env_int("CITATION_INGEST_CHECKPOINT_BATCH", 8))
    AUDIT_CHECKPOINT_EVERY = max(1, _env_int("CITATION_AUDIT_CHECKPOINT_EVERY", 5))
    VERIFY_CONCURRENCY = max(
        1,
        _env_int("CITATION_VERIFY_CONCURRENCY", _default_verify_concurrency(LLM_BACKEND)),
    )
    EMBED_CONCURRENCY = max(
        1,
        _env_int("CITATION_EMBED_CONCURRENCY", _default_embed_concurrency(EMBED_BACKEND)),
    )
    EMBED_NUM_THREADS = max(
        0,
        _env_int(
            "CITATION_EMBED_NUM_THREADS",
            _default_embed_num_threads(LLM_BACKEND, EMBED_BACKEND, EMBED_CONCURRENCY),
        ),
    )
    INGEST_FIGURE_VLM = _env_bool("CITATION_INGEST_FIGURE_VLM", False)

    UNPAYWALL_EMAIL = os.environ.get("UNPAYWALL_EMAIL") or None
    USER_AGENT = "research_assistant/0.2 (+" + PROJECT_URL + (
        f"; mailto:{UNPAYWALL_EMAIL}" if UNPAYWALL_EMAIL else ""
    ) + ")"
    OPENALEX_MAILTO = os.environ.get("OPENALEX_MAILTO") or UNPAYWALL_EMAIL
    OPENALEX_API_KEY = os.environ.get("OPENALEX_API_KEY") or None
    S2_API_KEY = os.environ.get("S2_API_KEY")


def _propagate_config_changes(old_values: dict[str, object]) -> None:
    """Update bindings imported from config across already-loaded package modules."""
    import sys

    changed = {
        k: globals()[k]
        for k in _REFRESHABLE_ATTRS
        if k in old_values and globals().get(k) != old_values[k]
    }
    if not changed:
        return
    for name, mod in list(sys.modules.items()):
        if mod is None or mod is sys.modules.get(__name__):
            continue
        if not (name.startswith("research_assistant.") or name == "orchestrate"):
            continue
        for attr, new_val in changed.items():
            if hasattr(mod, attr) and getattr(mod, attr) == old_values[attr]:
                setattr(mod, attr, new_val)
        if "USER_AGENT" in changed:
            for hdr_attr in ("HEADERS", "DEFAULT_HEADERS"):
                hdrs = getattr(mod, hdr_attr, None)
                if isinstance(hdrs, dict) and hdrs.get("User-Agent") == old_values["USER_AGENT"]:
                    hdrs["User-Agent"] = changed["USER_AGENT"]
    llm_mod = sys.modules.get("research_assistant.shared.llm")
    if llm_mod is not None and hasattr(llm_mod, "_CLIENT_CACHE"):
        lock = getattr(llm_mod, "_CLIENT_CACHE_LOCK", None)
        if lock is not None:
            with lock:
                llm_mod._CLIENT_CACHE.clear()
        else:
            llm_mod._CLIENT_CACHE.clear()


def refresh_dotenv() -> bool:
    """Re-read .env files when modified after startup (e.g. during a Streamlit session).

    Returns True if any exported config attribute changed. No-op when
    CITATION_DISABLE_DOTENV=1 (tests) or when .env file metadata is unchanged.
    """
    global _LAST_DOTENV_SIG
    if not _DOTENV_ENABLED:
        return False
    paths = _dotenv_paths()
    sig = _dotenv_signature(paths)
    if sig == _LAST_DOTENV_SIG:
        return False
    _LAST_DOTENV_SIG = sig

    old_values = {k: globals().get(k) for k in _REFRESHABLE_ATTRS}
    for key in list(_DOTENV_LOADED_KEYS):
        if key not in _REAL_ENV:
            os.environ.pop(key, None)
    _DOTENV_LOADED_KEYS.clear()
    for auto_key in list(_AUTO_SET_MODEL_ENV_KEYS):
        if auto_key not in _REAL_ENV:
            os.environ.pop(auto_key, None)
    _AUTO_SET_MODEL_ENV_KEYS.clear()

    before = dict(os.environ)
    load_env_files(paths, _REAL_ENV)
    for key, val in os.environ.items():
        if key not in _REAL_ENV and before.get(key) != val:
            _DOTENV_LOADED_KEYS.add(key)

    _apply_env_settings()
    _propagate_config_changes(old_values)
    return any(globals().get(k) != old_values[k] for k in _REFRESHABLE_ATTRS)
