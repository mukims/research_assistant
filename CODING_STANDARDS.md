# Coding Standards

Engineering rules, module boundaries, runtime invariants, and testing conventions for **Marvin the Citebot** (`research-assistant`).

Where [ARCHITECTURE.md](ARCHITECTURE.md) explains *why* the system is designed the way it is and [PIPELINE.md](PIPELINE.md) documents *what* each agent, manifest, and environment variable does, this document specifies **how code is written, structured, persisted, and verified** across the repository.

---

## Core Principles

### 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.
- Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

- When editing existing code:
  - Don't "improve" adjacent code, comments, or formatting.
  - Don't refactor things that aren't broken.
  - Match existing style, even if you'd do it differently.
  - If you notice unrelated dead code, mention it - don't delete it.
- When your changes create orphans:
  - Remove imports/variables/functions that YOUR changes made unused.
  - Don't remove pre-existing dead code unless asked.
- **The test**: Every changed line should trace directly to the user's request.

### 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

- Transform tasks into verifiable goals:
  - "Add validation" → "Write tests for invalid inputs, then make them pass"
  - "Fix the bug" → "Write a test that reproduces it, then make it pass"
  - "Refactor X" → "Ensure tests pass before and after"
- For multi-step tasks, state a brief plan:

```text
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

- Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

## 1. Automated Guardrails at a Glance

This repository does not rely on an external linter step in CI; instead, structural, compatibility, security, and packaging invariants are enforced directly by fast AST, `symtable`, and hermetic guard tests under [`tests/`](tests/):

| Invariant | Guard Test | What Breaks It |
|---|---|---|
| Python 3.10 syntax & f-string compatibility | [tests/test_python_compat.py](tests/test_python_compat.py) | Syntax unsupported on 3.10, or PEP 701 f-string fields with backslashes or reused quotes |
| Lightweight module-scope imports | [tests/test_imports.py](tests/test_imports.py) + [tests.yml](.github/workflows/tests.yml) | Top-level imports of heavy/optional ML stacks (`torch`, `docling`, `easyocr`, `chromadb`) or broken imports in `app.py`, `orchestrate.py`, `watch.py` |
| Bound symbols in Streamlit UI | [tests/test_ui_modules.py](tests/test_ui_modules.py), [tests/test_app_names.py](tests/test_app_names.py) | Referencing or calling an undefined/unimported global inside `app.py` or `research_assistant/ui/*.py` |
| Single source of truth for defaults & HTTP headers | [tests/test_defaults.py](tests/test_defaults.py) | Hardcoding `"gemma4:..."` or `"gemini-..."` outside `config.py`, mismatched `User-Agent`, sending empty `mailto`, or docs pulling non-default models |
| Wheel & non-editable package data | [tests/test_packaging.py](tests/test_packaging.py) | Reading non-Python files (`.md`, `.jsonl`) at runtime without declaring them in `[tool.setuptools.package-data]` |
| Hermetic test isolation & `unittest` compatibility | [tests/test_isolation.py](tests/test_isolation.py), [tests/test_challenger_m4_storage.py](tests/test_challenger_m4_storage.py) | Any `import pytest` / `from pytest` in `tests/test_*.py`, outbound/localhost TCP in tests, or workspaces pointing inside `DATA_DIR` / `LANCEDB_PATH` |
| CPU thread & context-window bounds | [tests/test_challenger_m4_guardrails.py](tests/test_challenger_m4_guardrails.py) | Allowing BLAS/PyTorch threads `> 1`, Ollama `num_thread > 2`, or missing default `num_ctx: 4096` |
| Local launcher & container hygiene | [tests/test_deploy_scripts.py](tests/test_deploy_scripts.py) | Binding `app.py` to `0.0.0.0` in `deploy/local.sh` or touching non-GROBID containers |

---

## 2. Python Version & Language Compatibility

`pyproject.toml` declares `requires-python = ">=3.10,<3.13"`, and CI runs the full suite on **Python 3.10** and **Python 3.12** ([.github/workflows/tests.yml](.github/workflows/tests.yml)).

### 2.1 Allowed Modern Constructs (Python 3.10+)
- **PEP 604 union types**: `str | None`, `int | slice` are standard across modules (`schemas.py`, `transfer/`, `shared/`). Use `from __future__ import annotations` when forward references or postponed evaluation are needed.
- **Built-in generic annotations**: Prefer `list[str]`, `dict[str, Any]`, `tuple[str, ...]` over `typing.List` / `typing.Dict` in new code.
- **Dataclasses**: Use `@dataclass` (and `@dataclass(frozen=True)` for immutable value/contract records).

### 2.2 Forbidden 3.11+ / 3.12+ Constructs
Developers working locally on Python 3.12 will not get a local `SyntaxError` for 3.12-only features unless tests run. Avoid:
1. **PEP 701 f-string expressions (Python 3.12+)**: Never put backslashes (`\n`, `\"`, regex escapes) inside `{...}` replacement fields, and never reuse the outer f-string's quote character inside `{...}`. Extract an intermediate variable first:
   ```python
   # Bad — fails on Python 3.10 and trips test_python_compat.py on 3.12
   msg = f"Joined: {', '.join(x.strip('\"') for x in items)}"

   # Good
   cleaned = ", ".join(x.strip('"') for x in items)
   msg = f"Joined: {cleaned}"
   ```
2. **Python 3.11+ standard library additions**:
   - Use `datetime.now(timezone.utc)`, **not** `datetime.UTC`.
   - Use `class Role(str, Enum):`, **not** `enum.StrEnum`.
   - Do **not** use `tomllib`, `typing.Self`, `typing.Never`, `ExceptionGroup` / `except*`, or PEP 695 `type Alias = ...` / `def fn[T]():` syntax.

---

## 3. Repository Layout & Module Boundaries

```text
├── app.py                        # Root Streamlit entry point (page config, sidebar, tab wiring)
├── orchestrate.py                # Root CLI & LangGraph state machine for Pipeline 1 (Agents 0–3 + synthesis)
├── orchestrate_tasks.py          # Root CLI for Pipeline 2 (Paper-to-Agent Task Planner)
├── watch.py                      # Root CLI file-watcher daemon driving ingestion & citing
├── research_assistant/           # Installable Python package
│   ├── config.py                 # Single source of truth for env vars, models, paths, and tunables
│   ├── prompts.py                # Shared prompt templates for core agents
│   ├── schemas.py                # Frozen JSON manifest contracts between pipeline stages
│   ├── shared/                   # Reusable infrastructure (LLM, LanceDB, search, OCR, atomic I/O, logs)
│   ├── agents/                   # Stage scripts (agent0_discoverer … agent8_verifier, grobid_controller)
│   ├── audit/                    # Published-paper bibliography alignment, extraction, and reporting
│   ├── judgement/                # Claim–evidence rubric judge, source reliability policy, eval cases
│   ├── tasks/                    # Pipeline 2: paper deconstruction, two-level critics, runner, sandbox
│   ├── transfer/                 # Pipeline 3: technique cards, operator matching, scouting, reward scoring
│   ├── eval/                     # Citer and technique-transfer evaluation metrics & gold JSONL cases
│   └── ui/                       # Modular Streamlit tabs and shared front-end helpers
├── scripts/                      # Standalone maintenance, card-building, and evaluation CLIs
├── deploy/                       # Local loopback launcher and Cloud Run / GPU VM deployment scripts
└── tests/                        # Hermetic unittest suite + conftest.py isolation harness
```

### 3.1 Architectural Rules
- **Root entry points are top-level modules, not package members**: `app.py`, `orchestrate.py`, `orchestrate_tasks.py`, and `watch.py` are declared under `py-modules` in `pyproject.toml`. Import them bare (`import orchestrate`), **never** as `from research_assistant import orchestrate`.
- **One implementation per capability in `research_assistant/shared/`**: Chunking, PDF/Docling extraction, LanceDB storage, hybrid search, LLM access, `source_key` derivation, atomic file writes, logging, retries, and metrics each live once in `shared/`. Do not copy helpers or prompts between agents and evaluation scripts.
- **Agents couple through file contracts, not cross-agent imports**: `agent0`–`agent8` read and write JSON manifests validated via [research_assistant/schemas.py](research_assistant/schemas.py) rather than calling each other's internals directly.
- **UI separation**: Keep [app.py](app.py) thin (config refresh, auth gate, sidebar orchestration, and `st.tabs` layout). Put per-tab rendering in `research_assistant/ui/*_tab.py` (or `tasks/ui.py`) and shared state/widgets in `ui/common.py`, `ui/jobs.py`, `ui/status.py`, and `ui/results.py`.
- **Declare runtime data files in `pyproject.toml`**: Any non-Python asset read from inside `research_assistant/` (e.g., `judgement/prompt.md`, `judgement/cases/*.jsonl`, `eval/cases/*.jsonl`) **must** be listed under `[tool.setuptools.package-data]` in [pyproject.toml](pyproject.toml), especially if its directory has no `__init__.py`.

---

## 4. Imports & Dependency Discipline

### 4.1 Keep Module-Scope Imports Lightweight
CI runs `tests/test_imports.py` and `python -c "import app, orchestrate, watch"` against [requirements-test.txt](requirements-test.txt), which deliberately **omits** heavy ML, OCR, and document-conversion stacks (`torch`, `docling`, `easyocr`, `chromadb`, `huggingface-hub`, `langchain-ollama`).

- **Defer heavy or optional imports into the functions that execute them**, or guard optional module-scope imports with `try ... except ImportError`:
  ```python
  # Good — module imports cleanly on light CI installs
  try:
      import lancedb
      import pyarrow as pa
  except ImportError:
      lancedb = None
      pa = None

  def _ollama_client():
      import ollama
      return ollama.Client(host=_ollama_host(), timeout=OLLAMA_REQUEST_TIMEOUT)
  ```
- **Never perform side effects on the filesystem or network at import time**: Opening files for writing, creating directories, starting background threads, or making HTTP/LLM calls at module scope breaks hermetic imports and read-only hosts. (Static read-only package resources like `PROMPT_PATH.read_text(encoding="utf-8")` are allowed only when backed by `[tool.setuptools.package-data]`.)

### 4.2 Import Ordering
Group imports in three blocks separated by a single blank line:
1. Standard library (`os`, `json`, `dataclasses`, `pathlib`, `typing`, …)
2. Third-party libraries (`numpy`, `requests`, `streamlit`, …)
3. First-party modules (`from research_assistant import config`, `from research_assistant.shared.log import get_logger`, …)

Never use wildcard imports (`from module import *`).

### 4.3 Dependency Pinning
- Keep [pyproject.toml](pyproject.toml), [requirements.txt](requirements.txt), and [requirements-test.txt](requirements-test.txt) synchronized when adding or upgrading packages.
- Every dependency in `requirements.txt` must resolve to binary wheels on Python 3.10, 3.11, and 3.12 (`linux/x86_64` and `macOS/arm64`). Notably, `numpy` is held at `2.2.x` because `numpy>=2.3` drops Python 3.10.
- Only add pure-Python or strictly necessary lightweight binary wheels to `requirements-test.txt`, with a comment explaining what test or import path requires them.

---

## 5. Configuration, Environment & Single Sources of Truth

All configuration lives in [research_assistant/config.py](research_assistant/config.py).

- **No hardcoded model IDs or User-Agents outside `config.py`**:
  - Default models (`DEFAULT_OLLAMA_MODEL`, `DEFAULT_GEMINI_MODEL`, `DEFAULT_VERTEX_MODEL`, `DEFAULT_EMBED_MODEL`, `DEFAULT_V5_EMBED_MODEL`, `DEFAULT_GEMINI_EMBED_MODEL`) are defined once in `config.py`. Writing string literals matching `gemma4:...` or `gemini-<digit>...` anywhere else in `research_assistant/` fails `tests/test_defaults.py`.
  - Documentation (`README.md`, `HOW_TO_USE.md`, `PIPELINE.md`, `deploy/README.md`) and `deploy/*.sh` scripts may only instruct `ollama pull` for `DEFAULT_OLLAMA_MODEL`, `DEFAULT_EMBED_MODEL`, and `DEFAULT_V5_EMBED_MODEL`.
  - Every outbound HTTP request (`requests.get` / `requests.Session`) must send `config.USER_AGENT`. Never send placeholder emails: omit `mailto` parameters on Crossref/OpenAlex when `OPENALEX_MAILTO` / `UNPAYWALL_EMAIL` is unset, and skip Unpaywall cleanly when `UNPAYWALL_EMAIL` is missing.
- **Environment variable naming & parsing**:
  - Prefix pipeline tunables with `CITATION_` (e.g., `CITATION_DATA_DIR`, `CITATION_LLM_MODEL`, `CITATION_CITER_JUDGE`).
  - Parse booleans and integers through `_env_bool(name, default)` and `_env_int(name, default)` in `config.py` so malformed values fall back safely instead of crashing at import time.
- **`.env` precedence & non-clobbering**:
  - Precedence is strictly: **exported process environment > `DATA_DIR/.env` > `<repo>/.env` > `~/.env`**.
  - Always load `.env` files via `config.load_env_files(..., protected=_REAL_ENV)`. **Never** call `dotenv.load_dotenv(override=True)`, which clobbers caller-exported variables and leaks developer API keys into test runs.
  - Honor `CITATION_DISABLE_DOTENV=1` to bypass all `.env` files in tests and sandboxed child processes.
- **Anchor all runtime writes under `DATA_DIR` (or `CITATION_WORKSPACE_DIR`)**:
  - Never write logs, caches, manifests, or intermediate artifacts inside `research_assistant/` or sibling directories outside the repo. Redirecting `CITATION_DATA_DIR` alone must relocate every runtime write on read-only or containerized hosts.
  - Stage transient user uploads via `tempfile.mkstemp` / `TemporaryDirectory` and remove them when the operation completes.

---

## 6. Naming, Style & Data Modeling

### 6.1 Naming & Formatting Conventions
- **Modules & packages**: `snake_case.py` (agents prefixed `agent0_discoverer.py` … `agent8_verifier.py`; UI tabs suffixed `*_tab.py`; tests prefixed `test_*.py`).
- **Functions, methods & variables**: `snake_case`. Prefix module-internal helpers, locks, and caches with a single underscore (`_cache_lock`, `_CLIENT_CACHE`, `_env_int`).
- **Classes, dataclasses & exceptions**: `PascalCase` (`DownloadedPaper`, `TaskGraph`, `RetrievalError`, `SchemaError`).
- **Constants**: `UPPER_SNAKE_CASE`.
- **Line width & readability**: Keep code readable around ~100 characters (up to ~115 where unavoidable for URLs, table rows, or descriptive error strings). Use 4-space indentation and UTF-8 encoding everywhere.

### 6.2 Comments & Docstrings
Write comments and module docstrings that explain **why** a constraint, invariant, or edge case exists — including what broke previously when it was absent — rather than restating what the Python syntax already says:
```python
# Good — documents the non-obvious failure mode
# tuple() happily explodes a bare string "Smith, J." into a 9-tuple of single
# characters, producing a different source_key than a list of author names.
if isinstance(kwargs.get("authors"), str):
    raise SchemaError(...)
```

### 6.3 Schemas, Dataclasses & Deterministic Identities
- **Stage boundary schemas ([research_assistant/schemas.py](research_assistant/schemas.py))**:
  - Define inter-agent manifest entries as `@dataclass(frozen=True)` subclasses of `_Record` (`to_dict()` / `from_dict()`).
  - Validate required fields strictly at deserialization time (raising `SchemaError`), drop `None` on optional keys so dataclass defaults apply, and **ignore unknown keys** so manifests written by older/newer versions load cleanly.
- **Subsystem domain models (`tasks/models.py`, `transfer/models.py`)**:
  - Use `@dataclass` with `field(default_factory=list)` (never mutable default arguments) and explicit `to_dict()` / `from_dict()` methods that normalize loose LLM output shapes gracefully.
- **Canonical identities & path derivation**:
  - Derive document identities exclusively through `research_assistant/shared/source_key.py` (`doi:…`, `arxiv:…`, `pmid:…`, `url:<hash>`, `title:<hash>`, `raw:<hash>`).
  - Identify chunks by deterministic content-addressed SHA-256 IDs (`compute_chunk_id`) and `(document, seq)` pairs — **never** treat transient list offsets (`chunk_index`) as durable identities across store compactions or deletes.
  - Derive output sidecar filenames (`_citations.json`, `_citation_evidence.json`, `_report.md`, `_verification.md`) via `sidecar_path()` (`Path.with_name()`), **never** `path.replace(".txt", ...)`, which overwrites `.md` and `.tex` drafts when `--out` is non-`.txt`.

---

## 7. LLM, Storage, Concurrency & Hardware Guardrails

### 7.1 Backend-Agnostic Model Calls
- Route **all** chat completions, streaming responses, and embeddings through [research_assistant/shared/llm.py](research_assistant/shared/llm.py):
  - `llm.chat(...)`
  - `llm.chat_stream(...)`
  - `llm.get_embeddings(...)`
- Never call `ollama.chat(...)` or `openai.OpenAI(...)` directly inside agents, tasks, audit, judgement, or transfer modules. Always go through `llm.py` so backend switching (`ollama` ↔ `openai` / Gemini ↔ `vertex`), client pooling, Vertex ADC token refresh, request timeouts (`OLLAMA_REQUEST_TIMEOUT`, `LLM_REQUEST_TIMEOUT`), structured output parsing, cloud-key fallback, and `track_tool("llm", ...)` telemetry work uniformly.

### 7.2 Hardware & CPU Thread Guardrails
Marvin runs multi-worker pipelines and generated verification scripts on developer laptops and single-node VMs where unconstrained BLAS/OpenMP pools cause severe CPU thrashing:
- `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, and `TORCH_NUM_THREADS` must remain `"1"`, and `torch.set_num_threads(1)` is enforced when `torch` is imported.
- Ollama calls default `options["num_ctx"]` to `4096` (`CHAT_OLLAMA_OPTIONS`, `TASK_OLLAMA_OPTIONS`) and clamp any `num_thread > 2` down to `1` (`tests/test_challenger_m4_guardrails.py`).

### 7.3 Crash-Safe Atomic Persistence
Every JSON manifest (`downloaded.json`, `failed_downloads.json`, `seed_papers.json`, `ingested_v3.json`, `paper_index.json`, `pipeline_status.json`) is a resume checkpoint. Because readers treat corrupt/truncated JSON as empty state, **never** overwrite persistent JSON files with bare `open(path, "w")`.
- Always use `atomic_write` or `atomic_write_json` from [research_assistant/shared/atomic.py](research_assistant/shared/atomic.py) (writes a sibling `.tmp` file in the same directory, `flush()` + `os.fsync()`, then `os.replace()`):
  ```python
  from research_assistant.shared.atomic import atomic_write_json

  atomic_write_json(config.DOWNLOADED_JSON_PATH, records)
  ```
- When persisting failure ledgers (`failed_downloads.json`), distinguish **definitive** failures (404, paywalled, not indexed — skipped on resume) from **transient** failures (timeout, HTTP 429, HTTP 5xx, truncated stream — retried on resume).

### 7.4 Single-Writer Ingestion & Cooperative Cancellation
- **Ingestion locking**: Mutations to LanceDB tables and ingestion manifests must hold the dual lock in `shared/ingestion.py` / `shared/pipeline_status.py` (in-process `threading.RLock` + advisory `fcntl.flock` on `data/ingest.lock`, degrading gracefully on FUSE mounts returning `ENOTSUP` / `EOPNOTSUPP` / `ENOSYS` / `EINVAL`).
- **Cooperative cancellation**: Poll `pipeline_status.is_cancel_requested()` at **discrete item boundaries** (between graph nodes, individual downloads, PDF parses, or sentence judgements — never inside an in-flight HTTP/LLM call) and raise `PipelineCancelledError`.
- **Never swallow cancellation or control-flow exceptions**: When writing broad `except Exception:` or `except BaseException:` handlers, check `pipeline_status.is_cancellation(exc)` first and re-raise immediately so `KeyboardInterrupt`, `SystemExit`, `PipelineCancelledError`, and Streamlit `StopException` / `RerunException` unwind cleanly.

### 7.5 LanceDB & Storage Protection
- Escape single quotes (`'` → `''`) in all LanceDB SQL filter predicates (`_build_where_sql`) and escape Tantivy query syntax characters via `escape_tantivy_query()` before FTS queries.
- Distinguish **broken/unavailable stores** (raise `RetrievalError` or `StoreUnavailable`) from **legitimate zero-hit searches** (return `[]`).
- Any runner or workspace manager that writes generated artifacts (`TaskRunner` in `tasks/runner.py`) **must** resolve paths (`os.path.realpath` / `os.path.abspath`) and raise `ValueError("Safety violation: ... cannot point to persistent data storage ...")` if `workspace_dir` equals or is nested inside `DATA_DIR` or `LANCEDB_PATH`.

---

## 8. Logging, Error Handling & Telemetry

- **Structured logging ([research_assistant/shared/log.py](research_assistant/shared/log.py))**:
  - Instantiate module loggers with `logger = get_logger("module_name")`. Do not call `logging.basicConfig()` (which duplicates lines when LangGraph/Streamlit attach root handlers) and do not use `print()` in library modules.
  - Use lazy `%`-formatting in logger calls (`logger.info("Indexed %s (%d chunks)", doc, count)`) rather than f-strings so suppressed log levels pay zero formatting cost.
  - Keep `delay=True` on file handlers so importing a module never touches the disk, and set `CITATION_LOG_FILE=0` in test and CI commands.
- **Tool telemetry ([research_assistant/shared/metrics.py](research_assistant/shared/metrics.py))**:
  - Instrument top-level tool operations with `with track_tool(category, tool_name, meta):`.
  - Telemetry code must be strictly non-fatal: catch I/O and serialization errors internally so metrics collection can never crash a user workflow.
- **Actionable error messages**:
  - Use `pipeline_status.format_exception_detail(exc)` when recording or surfacing errors so exceptions with empty messages still report `type(exc).__name__`.

---

## 9. Security & Untrusted Input Boundaries

Papers, BibTeX/TEI metadata, URLs, ZIP archives, and LLM outputs are **untrusted inputs**.

- **Filesystem & archive safety ([research_assistant/shared/batch_uploader.py](research_assistant/shared/batch_uploader.py))**:
  - Validate user-supplied filesystem paths with `is_safe_path()` (rejecting null bytes, symlink escapes, system roots, and paths outside allowed roots).
  - Enforce strict archive extraction bounds in `unpack_and_stage_uploads()`: `MAX_ZIP_FILE_COUNT = 500`, `MAX_SINGLE_FILE_SIZE = 100 MB`, `MAX_TOTAL_UNCOMPRESSED_SIZE = 500 MB`, and sanitize entry names via `_safe_filename()`.
- **Network & SSRF protection (`shared/batch_uploader.py`, `shared/fetch.py`)**:
  - Validate user-provided URLs with `is_safe_url()` before fetching (blocking `127.0.0.0/8`, `::1`, RFC 1918 private ranges, `169.254.0.0/16` cloud metadata, RFC 6598 CGNAT `100.64.0.0/10`, non-`http(s)` schemes, and DNS-rebinding targets).
  - Verify `%PDF-` magic bytes on the initial streamed bytes in `shared/fetch.py` before writing downloaded files to disk.
- **UI & XSS sanitization (`research_assistant/ui/`, `tasks/ui.py`)**:
  - Escape every external or model-generated string (titles, authors, venues, verbatim spans, rationales, error messages) with `html.escape(..., quote=True)` before interpolating into `st.markdown(..., unsafe_allow_html=True)` or custom HTML components.
  - Configure Mermaid diagrams with `securityLevel: 'strict'` and `htmlLabels: false`.
- **Untrusted code execution & deserialization (`tasks/sandbox.py`, `tasks/harness.py`)**:
  - Launch generated Python subprocesses exclusively with `python_argv()` (`sys.executable -E -s`) and `sandbox_env(workspace_dir)` (allowlisting only safe OS locale/path variables and stripping all `*_API_KEY`, `*_TOKEN`, and `APP_PASSWORD`, plus setting `CITATION_DISABLE_DOTENV=1`).
  - Gate autonomous code execution behind explicit user consent (`--allow-untrusted-code` on CLI, explicit confirmation in UI). Never label simulation dry-runs as `CERTIFIED_REPLICABLE` (use `DRY_RUN_VALIDATED`).
  - Always pass `weights_only=True` to `torch.load()` in generated test harnesses and model loaders.
  - Bind local servers (`deploy/local.sh`, `docker-compose.yml`) to `127.0.0.1`, never `0.0.0.0`, unless deliberately building a Cloud Run container entrypoint.

---

## 10. Testing Standards

Run the offline suite before every commit:

```bash
make test
# Equivalent to:
CITATION_LOG_FILE=0 python3 -m pytest tests/ -v
CITATION_LOG_FILE=0 python3 -c "import app, orchestrate, watch"
```

### 10.1 Mandatory `unittest` Authoring Rule (Zero `pytest` Imports)
- Every test file matching `tests/test_*.py` **must** use Python's standard `unittest` (`unittest.TestCase`, `unittest.mock.patch`, `unittest.mock.MagicMock`) and end with:
  ```python
  if __name__ == "__main__":
      unittest.main()
  ```
- **Never write `import pytest` or `from pytest import ...` inside `tests/test_*.py`**. `tests/test_challenger_m4_storage.py` parses the AST and source lines of every `tests/test_*.py` file and fails the build if `pytest` is imported anywhere outside `tests/conftest.py`. (`pytest` is used as the CLI test runner and fixture host in `conftest.py`, while every test module stays runnable via `python -m unittest`.)

### 10.2 Hermeticity by Construction
[tests/conftest.py](tests/conftest.py) enforces strict isolation across all tests:
1. **No network**: Outbound and localhost `AF_INET` / `AF_INET6` sockets and `socket.getaddrinfo` raise `OSError("network disabled in tests")`. Mock HTTP (`requests.get`), GROBID, and LLM calls at module boundaries instead of hitting live services.
2. **No `.env` or live credentials**: `CITATION_DISABLE_DOTENV=1` is set, API keys are stripped from `os.environ`, and `OLLAMA_HOST` / `OPENAI_BASE_URL` / `GROBID_SERVER` point to closed port `9` so child processes fail fast rather than spending money or hanging.
3. **Ephemeral storage & cache reset**: `CITATION_DATA_DIR` and `CITATION_WORKSPACE_DIR` point to temporary directories whose contents are wiped after **every** test, alongside module-level caches (`db`, `llm._CLIENT_CACHE`, `run_jobs._JOBS`, `pipeline_status`, `streamlit` caches).
4. **Optional & real-store skip decorators**: Import `@requires_torch` and `@requires_real_store` from [tests/optional_deps.py](tests/optional_deps.py). Never import `torch` or open the maintainer's real corpus unconditionally at the top of a test module. Real-store tests run only when `CITATION_TEST_REAL_STORE=1` and Marvin/GROBID are stopped.
5. **Testing shell scripts**: Test `deploy/*.sh` scripts using executable bash stubs in a temporary `PATH` ([tests/test_deploy_scripts.py](tests/test_deploy_scripts.py)), recording invoked commands without touching the host's Docker daemon or cloud project.

---

## 11. CLI Scripts, Shell Scripts & Git Workflow

### 11.1 Python CLI Scripts (`scripts/*.py`, `orchestrate*.py`)
- Expose `def main(argv=None) -> int:` parsed with `argparse.ArgumentParser`, returning explicit exit codes (`0` success, `1` runtime failure, `2` busy/locked via `BusyError`, `3` insufficient corpus coverage) and `raise SystemExit(main())` under `if __name__ == "__main__":`.
- Check single-flight busy guards (`engine.ensure_idle()`) **before** loading heavy search resources or clearing stale cancellation flags (`pipeline_status.clear_cancel_request()`).
- Write status/error diagnostics to `sys.stderr` so `sys.stdout` stays clean for report paths or machine-readable output.
- Any maintenance script that mutates LanceDB or manifests (`scripts/repair_reference_leak.py`, `scripts/dedupe_store.py`) must default to a non-destructive dry run (or provide `--dry-run` / `--apply`) and verify row counts before committing replacements.

### 11.2 Shell Scripts (`deploy/*.sh`)
- Begin with `#!/usr/bin/env bash` and `set -u` (or `set -euo pipefail`).
- Anchor paths to `ROOT="$(cd "$(dirname "$0")/.." && pwd)"` rather than assuming the caller's working directory.
- Parameterize binaries, ports, and cloud targets via `${VAR:-default}` environment variables and provide `--dry-run` flags on cloud/VM provisioning scripts (`deploy/gcp_deploy.sh`, `deploy/gcp_gpu_vm.sh`).

### 11.3 Commit Messages & Documentation Sync
- Use **Conventional Commits** in imperative mood:
  - `feat(<scope>): ...` — new user-facing or pipeline capability (`feat(transfer): ...`, `feat(config): ...`)
  - `fix(<scope>): ...` — bug fix or edge-case hardening (`fix(audit): ...`, `fix(store): ...`, `fix(ingest): ...`)
  - `docs(<scope>): ...` — documentation updates
  - `test(<scope>): ...` / `refactor(<scope>): ...` / `chore(<scope>): ...` — tests, internal restructuring, packaging/deps
- Keep documentation synchronized with code changes: when adding or renaming environment variables, CLI flags, pipeline stages, or default models, update `.env.example`, [README.md](README.md), [PIPELINE.md](PIPELINE.md), [HOW_TO_USE.md](HOW_TO_USE.md), and [ARCHITECTURE.md](ARCHITECTURE.md) in the same change.
