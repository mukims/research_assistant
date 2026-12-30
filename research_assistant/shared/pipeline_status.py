"""
pipeline_status.py — Real-time pipeline status tracking and telemetry recorder.

Provides thread-safe and process-safe telemetry for background pipeline activity:
seed indexing, reference extraction, paper fetching, LLM summarization,
chunk embedding, and BM25 index rebuilding.

State is persisted to data/pipeline_status.json using atomic writes
(atomic_write_json) so readers never see partial or truncated JSON.
"""

from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import errno
import json
import os
import threading
import time
from typing import Any, Callable, Optional
import uuid

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore

# Errnos raised by FUSE/object-storage mounts (e.g. Cloud Run GCS FUSE) where
# advisory POSIX flock is unsupported; in-process locks remain active.
_FLOCK_UNSUPPORTED_ERRNOS = frozenset(
    e for e in (
        getattr(errno, "ENOTSUP", None),
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "ENOSYS", None),
        getattr(errno, "EINVAL", None),
    )
    if e is not None
)

from research_assistant.shared.atomic import atomic_write_json
from research_assistant.shared.log import get_logger

logger = get_logger("pipeline_status")


class PipelineCancelledError(Exception):
    """Raised when a pipeline stage or step is stopped by the user."""
    pass


class PipelineTimeoutError(PipelineCancelledError):
    """Raised when a pipeline stage or job times out and unwinds cooperatively."""
    pass


def is_timeout(exc: BaseException) -> bool:
    """Return True if *exc* represents a stage/job timeout rather than a user cancel."""
    if isinstance(exc, (PipelineTimeoutError, TimeoutError)):
        return True
    for base in type(exc).__mro__:
        if base.__name__ in ("PipelineTimeoutError", "TimeoutExpired"):
            return True
    return False


def is_cancellation(exc: BaseException) -> bool:
    """Return True if exc represents a user cancel, interrupt, or Streamlit rerun/stop."""
    if isinstance(exc, (KeyboardInterrupt, SystemExit, PipelineCancelledError)):
        return True
    cls_name = type(exc).__name__
    if cls_name in ("StopException", "RerunException", "ScriptControlException", "PipelineCancelledError"):
        return True
    for base in type(exc).__mro__:
        if base.__name__ in ("ScriptControlException", "PipelineCancelledError"):
            return True
    return False


def format_exception_detail(exc: BaseException) -> str:
    """Format an exception into a human-readable string, never returning empty."""
    msg = str(exc).strip()
    if msg:
        return msg
    return type(exc).__name__


def short_text(text: Any, limit: int = 65) -> str:
    """Collapse whitespace and truncate cleanly on a word boundary with an ellipsis."""
    if text is None:
        return ""
    cleaned = " ".join(str(text).split())
    if limit <= 0:
        return ""
    if len(cleaned) <= limit:
        return cleaned
    if limit == 1:
        return "…"
    budget = limit - 1
    candidate = cleaned[:budget]
    # Prefer cutting at the last whitespace in the second half so words are not sliced in half
    min_word_break = max(10, budget // 2)
    last_space = candidate.rfind(" ")
    if last_space >= min_word_break:
        candidate = candidate[:last_space]
    candidate = candidate.rstrip(" ,;:-–—/·")
    if not candidate:
        candidate = cleaned[:budget].rstrip()
    return f"{candidate}…"


def pluralize(
    count: int,
    singular: str,
    plural: Optional[str] = None,
    *,
    thousands: bool = False,
) -> str:
    """Format an integer count with accurate singular/plural agreement."""
    try:
        n = int(count)
    except (TypeError, ValueError):
        n = 0
    word = singular if abs(n) == 1 else (plural or f"{singular}s")
    num_str = f"{n:,}" if thousands else str(n)
    return f"{num_str} {word}"


def build_pipeline_workflow_steps(
    *,
    has_file: bool = False,
    has_url: bool = False,
    ask: bool = False,
    audit_citations: bool = False,
    skip_seed_ingest: Optional[bool] = None,
) -> list[dict[str, Any]]:
    """Build an accurate, sequential stage roadmap matching the active pipeline configuration."""
    if skip_seed_ingest is None:
        skip_seed_ingest = bool(audit_citations and not ask)

    if has_file:
        discover_lbl = "Prepare manuscript" if audit_citations else "Load uploaded paper"
        seed_ingest_lbl = "Index uploaded paper"
    elif has_url:
        discover_lbl = "Download manuscript from link" if audit_citations else "Download seed paper"
        seed_ingest_lbl = "Index seed paper"
    else:
        discover_lbl = "Find seed paper" if audit_citations else "Discover seed literature"
        seed_ingest_lbl = "Index seed paper"

    raw_steps: list[tuple[str, str]] = [("discover", discover_lbl)]
    if not skip_seed_ingest:
        raw_steps.append(("ingest_seed", seed_ingest_lbl))

    if audit_citations:
        raw_steps.append(("extract", "Extract bibliography & check catalog"))
        raw_steps.append(("fetch", "Retrieve cited papers"))
        raw_steps.append(("ingest_refs", "Read & index new references"))
    else:
        raw_steps.append(("extract", "Extract reference list"))
        raw_steps.append(("fetch", "Fetch referenced papers"))
        raw_steps.append(("ingest_refs", "Read & summarize referenced papers"))

    if ask and audit_citations:
        raw_steps.append(("respond", "Synthesize related work & verify citations"))
    elif audit_citations:
        raw_steps.append(("respond", "Verify in-text citations"))
    elif ask:
        raw_steps.append(("respond", "Synthesize related-work answer"))

    return [
        {
            "key": key,
            "step": idx,
            "label": label,
            "state": "pending",
            "summary": "",
        }
        for idx, (key, label) in enumerate(raw_steps, start=1)
    ]


MAX_RECENT_EVENTS = 15
MAX_EVENT_LOG_ENTRIES = 60
STALE_TIMEOUT_SECONDS = 300  # 5 minutes
PROCESS_INSTANCE_ID: str = uuid.uuid4().hex[:12]

VALID_STAGES = {
    "idle",
    "discover",
    "ingest_seed",
    "extract",
    "fetch",
    "ingest_refs",
    "respond",
    "task_planning",
    "task_execution",
    "transfer",
}

STAGE_METADATA: dict[str, tuple[int, str]] = {
    "idle": (0, "Idle"),
    "discover": (1, "Finding seed paper"),
    "ingest_seed": (2, "Indexing seed paper"),
    "extract": (3, "Extracting reference list"),
    "fetch": (4, "Fetching referenced papers"),
    "ingest_refs": (5, "Ingesting and summarizing papers"),
    "respond": (5, "Synthesizing answer"),
    "task_planning": (6, "Deconstructing paper into tasks"),
    "task_execution": (7, "Executing agent task graph"),
    "transfer": (8, "Running cross-disciplinary technique transfer"),
}

DEFAULT_STATUS: dict[str, Any] = {
    "active": False,
    "stage": "idle",
    "stage_label": "Idle",
    "current_step": 0,
    "total_steps": 5,
    "item_current": 0,
    "item_total": 0,
    "item_unit": "",
    "current_item_name": "",
    "substage": "",
    "detail": "",
    "started_at": "",
    "progress_started_at": "",
    "progress_t0": 0.0,
    "active_doc": None,
    "updated_at": "",
    "last_progress_at": "",
    "recent_events": [],
    "event_log": [],
    "workflow_steps": [],
    "pid": None,
    "instance_id": None,
    "last_completed_at": "",
    "last_summary": "",
    "cancel_requested": False,
    "timed_out": False,
    "last_interrupted": None,
}

STATUS_PATH_OVERRIDE: Optional[str] = None
_thread_lock = threading.RLock()
_lock_depth = 0
_lock_handle: Optional[Any] = None

# Per-canonical-path re-entrant locks for multi-job concurrency
_PATH_LOCKS: dict[str, threading.RLock] = {}
_PATH_LOCKS_MUTEX = threading.Lock()
_PATH_DEPTHS: dict[str, int] = {}
_PATH_HANDLES: dict[str, Any] = {}


def _get_path_lock(canonical_path: str) -> threading.RLock:
    with _PATH_LOCKS_MUTEX:
        if canonical_path not in _PATH_LOCKS:
            _PATH_LOCKS[canonical_path] = threading.RLock()
        return _PATH_LOCKS[canonical_path]


# Progress callback support
_local = threading.local()
_global_callbacks: list[Callable[[dict[str, Any]], None]] = []
_global_callbacks_lock = threading.Lock()


def _reset_at_fork() -> None:
    """Reset lock state in forked child processes so they acquire independent locks."""
    global _lock_depth, _lock_handle, _thread_lock, _PATH_LOCKS, _PATH_DEPTHS, _PATH_HANDLES, PROCESS_INSTANCE_ID
    _lock_depth = 0
    _lock_handle = None
    _thread_lock = threading.RLock()
    PROCESS_INSTANCE_ID = uuid.uuid4().hex[:12]
    with _PATH_LOCKS_MUTEX:
        _PATH_LOCKS.clear()
        _PATH_DEPTHS.clear()
        _PATH_HANDLES.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_at_fork)


def register_progress_callback(
    cb: Callable[[dict[str, Any]], None],
    current_thread_only: bool = True,
) -> Callable[[], None]:
    """Register a callback invoked synchronously on update_progress or set_status.

    If current_thread_only is True (default), the callback is bound to the
    calling thread (e.g. Streamlit's script execution thread), preventing
    cross-thread session context collisions.
    """
    if current_thread_only:
        if not hasattr(_local, "callbacks"):
            _local.callbacks = []
        _local.callbacks.append(cb)

        def unregister():
            if hasattr(_local, "callbacks") and cb in _local.callbacks:
                _local.callbacks.remove(cb)

        unregister._cb = cb
        return unregister
    else:
        with _global_callbacks_lock:
            _global_callbacks.append(cb)

        def unregister():
            with _global_callbacks_lock:
                if cb in _global_callbacks:
                    _global_callbacks.remove(cb)

        unregister._cb = cb
        return unregister


def unregister_progress_callback(callback: Any) -> None:
    """Safely unregister a progress callback.

    Accepts either the original callback function or the unregister closure
    returned by register_progress_callback. Thread-safe and tolerant to
    already-unregistered callbacks.
    """
    if callback is None:
        return

    # 1. If callback is the unregister closure returned by register_progress_callback
    if callable(callback) and getattr(callback, "__name__", "") == "unregister":
        try:
            callback()
            return
        except Exception:
            pass

    # Target callback to remove (either callback directly or callback._cb)
    target = getattr(callback, "_cb", callback)

    # 2. Check and remove from thread-local callbacks
    if hasattr(_local, "callbacks") and isinstance(_local.callbacks, list):
        while target in _local.callbacks:
            try:
                _local.callbacks.remove(target)
            except ValueError:
                break
        while callback in _local.callbacks:
            try:
                _local.callbacks.remove(callback)
            except ValueError:
                break

    # 3. Check and remove from global callbacks
    with _global_callbacks_lock:
        while target in _global_callbacks:
            try:
                _global_callbacks.remove(target)
            except ValueError:
                break
        while callback in _global_callbacks:
            try:
                _global_callbacks.remove(callback)
            except ValueError:
                break

    # 4. If callback is any zero-argument callable, invoke it as final fallback
    if callable(callback):
        try:
            import inspect
            sig = inspect.signature(callback)
            if len(sig.parameters) == 0:
                callback()
        except Exception:
            pass


def _notify_callbacks(status: dict[str, Any]) -> None:
    """Notify registered callbacks synchronously with a copy of status."""
    st_copy = dict(status)
    # 1. Thread-local callbacks
    local_cbs = getattr(_local, "callbacks", None)
    if local_cbs:
        for cb in list(local_cbs):
            try:
                cb(st_copy)
            except BaseException:
                pass
    # 2. Global callbacks
    with _global_callbacks_lock:
        global_cbs = list(_global_callbacks)
    for cb in global_cbs:
        try:
            cb(st_copy)
        except BaseException:
            pass


_UNIT_SINGULARS: dict[str, str] = {
    "chunks": "chunk",
    "papers": "paper",
    "summaries": "summary",
    "references": "ref",
    "citations": "citation",
    "sentences": "sentence",
    "search passes": "pass",
    "manuscripts": "manuscript",
    "abstracts": "abstract",
    "items": "item",
}


def format_tqdm_clock(seconds: float | int | None) -> str:
    """Format elapsed/ETA seconds in standard tqdm clock notation (MM:SS or H:MM:SS)."""
    if seconds is None:
        return "?"
    try:
        total_sec = max(0, int(round(float(seconds))))
    except (TypeError, ValueError):
        return "?"
    if total_sec >= 3600:
        hrs = total_sec // 3600
        mins = (total_sec % 3600) // 60
        secs = total_sec % 60
        return f"{hrs}:{mins:02d}:{secs:02d}"
    mins = total_sec // 60
    secs = total_sec % 60
    return f"{mins:02d}:{secs:02d}"


def _singular_unit(unit: str) -> str:
    u = (unit or "").strip().lower()
    if not u:
        return "it"
    if u in _UNIT_SINGULARS:
        return _UNIT_SINGULARS[u]
    if u.endswith("ies") and len(u) > 3:
        return u[:-3] + "y"
    if u.endswith("ses") and len(u) > 3:
        return u[:-2]
    if u.endswith("s") and len(u) > 1:
        return u[:-1]
    return u


def _resolve_progress_elapsed_seconds(status: dict[str, Any], now_epoch: Optional[float] = None) -> float:
    now_val = float(now_epoch) if now_epoch is not None else time.time()
    raw_t0 = status.get("progress_t0")
    if isinstance(raw_t0, (int, float)) and raw_t0 > 0:
        return max(0.0, now_val - float(raw_t0))
    for ts_key in ("progress_started_at", "started_at"):
        ts_val = status.get(ts_key)
        if not ts_val:
            continue
        try:
            dt = datetime.fromisoformat(str(ts_val).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return max(0.0, now_val - dt.timestamp())
        except Exception:
            continue
    return 0.0


def compute_tqdm_metrics(
    status: dict[str, Any],
    *,
    unit_override: str = "",
    now_epoch: Optional[float] = None,
    bar_slots: int = 18,
) -> dict[str, Any]:
    """Compute tqdm-style progress bar metrics ([elapsed<ETA, rate], percentage, ASCII bar)."""
    try:
        curr_step = max(1, int(status.get("current_step") or 1))
    except (TypeError, ValueError):
        curr_step = 1
    try:
        tot_steps = max(1, int(status.get("total_steps") or 5))
    except (TypeError, ValueError):
        tot_steps = 5
    try:
        item_c = max(0, int(status.get("item_current") or 0))
        item_t = max(0, int(status.get("item_total") or 0))
    except (TypeError, ValueError):
        item_c, item_t = 0, 0

    unit = (unit_override or str(status.get("item_unit") or "")).strip()
    singular = _singular_unit(unit)
    elapsed_sec = _resolve_progress_elapsed_seconds(status, now_epoch=now_epoch)
    elapsed_str = format_tqdm_clock(elapsed_sec)
    has_items = item_t > 0

    if has_items:
        pct = min(1.0, max(0.0, item_c / item_t))
        if item_c >= item_t:
            pct_int = 100
        elif item_c <= 0:
            pct_int = 0
        else:
            pct_int = min(99, max(1, int(round(pct * 100))))

        if item_c <= 0:
            eta_sec = None
            eta_str = "?"
            rate_val = 0.0
            rate_str = "warming up"
            bracket = f"[{elapsed_str}<?, warming up]"
        else:
            eff_elapsed = max(0.05, elapsed_sec)
            rate_val = item_c / eff_elapsed
            rem = max(0, item_t - item_c)
            eta_sec = 0.0 if rem == 0 else (rem / rate_val)
            eta_str = format_tqdm_clock(eta_sec)
            if rate_val >= 1.0:
                unit_lbl = unit or "it"
                rate_str = f"{rate_val:.1f} {unit_lbl}/s"
            else:
                rate_str = f"{(1.0 / rate_val):.1f}s/{singular}"
            bracket = f"[{elapsed_str}<{eta_str}, {rate_str}]"

        slots = max(6, int(bar_slots))
        filled = int(round(pct * slots))
        ascii_bar = "[" + ("█" * filled) + ("░" * max(0, slots - filled)) + "]"
        unit_part = f" {unit}" if unit else ""
        readout = f"{pct_int}% | {item_c:,}/{item_t:,}{unit_part} {bracket}"
        return {
            "has_items": True,
            "pct": pct,
            "pct_int": pct_int,
            "item_current": item_c,
            "item_total": item_t,
            "unit": unit,
            "singular_unit": singular,
            "elapsed_sec": elapsed_sec,
            "elapsed_str": elapsed_str,
            "eta_sec": eta_sec,
            "eta_str": eta_str,
            "rate": rate_val,
            "rate_str": rate_str,
            "clock_bracket": bracket,
            "ascii_bar": ascii_bar,
            "readout": readout,
        }

    pct = 0.15 if tot_steps <= 1 else min(0.95, max(0.05, (curr_step - 0.5) / tot_steps))
    pct_int = int(round(pct * 100))
    slots = max(6, int(bar_slots))
    filled = int(round(pct * slots))
    ascii_bar = "[" + ("█" * filled) + ("░" * max(0, slots - filled)) + "]"
    bracket = f"[{elapsed_str} elapsed]"
    readout = f"Step {curr_step}/{tot_steps} {bracket}"
    return {
        "has_items": False,
        "pct": pct,
        "pct_int": pct_int,
        "item_current": 0,
        "item_total": 0,
        "unit": unit,
        "singular_unit": singular,
        "elapsed_sec": elapsed_sec,
        "elapsed_str": elapsed_str,
        "eta_sec": None,
        "eta_str": "?",
        "rate": 0.0,
        "rate_str": "",
        "clock_bracket": bracket,
        "ascii_bar": ascii_bar,
        "readout": readout,
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_hms_utc() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S UTC")


def _infer_event_level(msg: str, explicit_level: Optional[str] = None) -> str:
    if explicit_level in ("info", "success", "warn", "error"):
        return explicit_level
    s = (msg or "").lstrip()
    if s.startswith("❌"):
        return "error"
    if s.startswith(("⚠️", "⏹️")):
        return "warn"
    if s.startswith(("✅", "✓", "🏆")):
        return "success"
    return "info"


def _make_event_entry(
    msg: str,
    *,
    stage: Optional[str] = None,
    level: Optional[str] = None,
    now_iso: Optional[str] = None,
) -> dict[str, str]:
    return {
        "ts": _now_hms_utc(),
        "iso": now_iso or _now_iso(),
        "stage": str(stage or "idle"),
        "level": _infer_event_level(str(msg), level),
        "message": str(msg),
    }


def get_job_status_dir(job_id: str) -> str:
    """Return the filesystem directory for a specific job's status."""
    try:
        from research_assistant import config
        base = getattr(config, "DATA_DIR", "data")
    except Exception:
        base = "data"
    return os.path.join(base, "jobs", job_id)


def get_job_status_path(job_id: str) -> str:
    """Return the filesystem path for a specific job's status.json ledger."""
    return os.path.join(get_job_status_dir(job_id), "status.json")


def get_status_path(job_id: Optional[str] = None) -> str:
    """Return the filesystem path to pipeline_status.json (or job-scoped status.json)."""
    if STATUS_PATH_OVERRIDE is not None:
        return STATUS_PATH_OVERRIDE
    target_job = job_id or getattr(_local, "current_job_id", None)
    if target_job:
        return get_job_status_path(target_job)
    try:
        from research_assistant import config

        return getattr(
            config,
            "PIPELINE_STATUS_PATH",
            os.path.join(config.DATA_DIR, "pipeline_status.json"),
        )
    except Exception:
        return os.path.join("data", "pipeline_status.json")


@contextlib.contextmanager
def job_status_context(job_id: str):
    """Context manager binding current thread to a job-scoped status ledger."""
    prev_job = getattr(_local, "current_job_id", None)
    _local.current_job_id = job_id
    try:
        yield
    finally:
        _local.current_job_id = prev_job


def set_status_path(path: Optional[str]) -> None:
    """Override the status path (useful for testing)."""
    global STATUS_PATH_OVERRIDE
    STATUS_PATH_OVERRIDE = path


def _get_lock_path() -> str:
    return get_status_path() + ".lock"


@contextlib.contextmanager
def _status_lock(custom_path: Optional[str] = None):
    """Acquire thread and process locks for reading/modifying status state.

    Per-canonical-path locking prevents cross-job serialization while guaranteeing
    re-entrancy for nested status operations on the same ledger.
    """
    global _lock_depth, _lock_handle
    raw_lock_file = custom_path or _get_lock_path()
    canonical_lock = os.path.realpath(os.path.abspath(raw_lock_file))
    t_lock = _get_path_lock(canonical_lock)

    with t_lock:
        with _PATH_LOCKS_MUTEX:
            depth = _PATH_DEPTHS.get(canonical_lock, 0)
            if depth == 0:
                os.makedirs(os.path.dirname(canonical_lock) or ".", exist_ok=True)
                if fcntl is not None:
                    handle = None
                    try:
                        handle = open(canonical_lock, "a")
                        fcntl.flock(handle, fcntl.LOCK_EX)
                        _PATH_HANDLES[canonical_lock] = handle
                        _lock_handle = handle
                    except OSError as exc:
                        if handle is not None:
                            try:
                                handle.close()
                            except OSError:
                                pass
                        _PATH_HANDLES.pop(canonical_lock, None)
                        if exc.errno in _FLOCK_UNSUPPORTED_ERRNOS:
                            logger.debug(
                                "flock unsupported on %s (%s); using in-process status lock only.",
                                canonical_lock,
                                exc,
                            )
                        else:
                            raise
                    except BaseException:
                        if handle is not None:
                            try:
                                handle.close()
                            except OSError:
                                pass
                        _PATH_HANDLES.pop(canonical_lock, None)
                        raise
            _PATH_DEPTHS[canonical_lock] = depth + 1
            _lock_depth = _PATH_DEPTHS[canonical_lock]

        try:
            yield
        finally:
            with _PATH_LOCKS_MUTEX:
                cur_depth = _PATH_DEPTHS.get(canonical_lock, 1) - 1
                if cur_depth <= 0:
                    _PATH_DEPTHS.pop(canonical_lock, None)
                    handle = _PATH_HANDLES.pop(canonical_lock, None)
                    if handle is not None:
                        if fcntl is not None:
                            try:
                                fcntl.flock(handle, fcntl.LOCK_UN)
                            except OSError:
                                pass
                        try:
                            handle.close()
                        except OSError:
                            pass
                    _lock_depth = 0
                    _lock_handle = None
                else:
                    _PATH_DEPTHS[canonical_lock] = cur_depth
                    _lock_depth = cur_depth


def _is_ingest_locked() -> bool:
    """Check whether ingest.lock is currently held by any process."""
    try:
        from research_assistant.shared import ingestion

        lock = getattr(ingestion, "_ingest_thread_lock", None)
        if lock is not None:
            if getattr(lock, "_is_owned", lambda: False)():
                return True
            if not lock.acquire(blocking=False):
                return True
            lock.release()
    except Exception:
        pass

    if fcntl is None:
        return False

    try:
        from research_assistant import config

        lock_path = getattr(
            config,
            "INGEST_LOCK_PATH",
            os.path.join(config.DATA_DIR, "ingest.lock"),
        )
    except Exception:
        lock_path = os.path.join("data", "ingest.lock")

    if not os.path.exists(lock_path):
        return False
    try:
        with open(lock_path, "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f, fcntl.LOCK_UN)
                return False
            except OSError as exc:
                if exc.errno in _FLOCK_UNSUPPORTED_ERRNOS:
                    return False
                return True
    except Exception:
        return False


def _is_pid_running(pid: Any) -> bool:
    """Check if process with pid is running."""
    if not pid:
        return False
    try:
        pid_int = int(pid)
        if pid_int <= 0:
            return False
        os.kill(pid_int, 0)
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _load_status_from_disk(custom_path: Optional[str] = None) -> dict[str, Any]:
    """Read the status file from disk without applying stale resolution."""
    path = custom_path or get_status_path()
    if not os.path.exists(path):
        res = dict(DEFAULT_STATUS)
        res["recent_events"] = []
        res["event_log"] = []
        res["workflow_steps"] = []
        return res
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if not isinstance(data, dict):
                res = dict(DEFAULT_STATUS)
                res["recent_events"] = []
                res["event_log"] = []
                res["workflow_steps"] = []
                return res
            merged = dict(DEFAULT_STATUS)
            merged.update(data)
            if not isinstance(merged["recent_events"], list):
                merged["recent_events"] = []
            else:
                merged["recent_events"] = list(merged["recent_events"])
            if not isinstance(merged.get("event_log"), list):
                merged["event_log"] = []
            else:
                merged["event_log"] = [dict(e) for e in merged["event_log"] if isinstance(e, dict)]
            if not isinstance(merged.get("workflow_steps"), list):
                merged["workflow_steps"] = []
            else:
                merged["workflow_steps"] = [dict(s) for s in merged["workflow_steps"] if isinstance(s, dict)]
            if merged.get("active_doc") is not None and not isinstance(merged.get("active_doc"), dict):
                merged["active_doc"] = None
            elif isinstance(merged.get("active_doc"), dict):
                merged["active_doc"] = dict(merged["active_doc"])
            return merged
    except (json.JSONDecodeError, OSError, ValueError):
        res = dict(DEFAULT_STATUS)
        res["recent_events"] = []
        res["event_log"] = []
        res["workflow_steps"] = []
        return res


def _persist_status_locked(status: dict[str, Any], allow_clear_cancel: bool = False) -> None:
    """Write status atomically. Must be called while holding _status_lock or atomic."""
    path = get_status_path()

    # Prevent in-flight progress ticks from overwriting cancel_requested: True with False
    if not allow_clear_cancel and not status.get("cancel_requested", False) and os.path.exists(path):
        try:
            disk_prev = _load_status_from_disk(path)
            if disk_prev.get("cancel_requested", False):
                status["cancel_requested"] = True
                status["active"] = False
        except Exception:
            pass

    active_job = getattr(_local, "current_job_id", None)
    global_path = None
    if STATUS_PATH_OVERRIDE is None:
        try:
            from research_assistant import config
            global_path = getattr(config, "PIPELINE_STATUS_PATH", os.path.join(config.DATA_DIR, "pipeline_status.json"))
            if not allow_clear_cancel and not status.get("cancel_requested", False) and global_path != path and os.path.exists(global_path):
                global_prev = _load_status_from_disk(global_path)
                global_job = global_prev.get("current_job_id")
                if global_prev.get("cancel_requested", False) and (not global_job or global_job == active_job):
                    status["cancel_requested"] = True
                    status["active"] = False
        except Exception:
            pass

    atomic_write_json(path, status, ensure_ascii=False, default=str)

    # If writing to a job-scoped status file, also update global aggregate ledger
    if active_job and STATUS_PATH_OVERRIDE is None and global_path:
        try:
            global_prev = _load_status_from_disk(global_path) if os.path.exists(global_path) else {}
            global_job = global_prev.get("current_job_id")
            # Do not let an old cancelled/finishing job clobber a newer active job's global status
            if global_prev.get("active", False) and global_job and global_job != active_job and not status.get("active", False):
                return
            summary_status = dict(status)
            summary_status["current_job_id"] = active_job
            if (
                not allow_clear_cancel
                and not summary_status.get("cancel_requested", False)
                and global_prev.get("cancel_requested", False)
                and (not global_job or global_job == active_job)
            ):
                summary_status["cancel_requested"] = True
                summary_status["active"] = False
            atomic_write_json(global_path, summary_status, ensure_ascii=False, default=str)
        except Exception as exc:
            logger.debug("Failed updating global summary ledger from job status: %s", exc)


def _snapshot_interrupted_status(
    status: dict[str, Any],
    reason: str,
    timed_out_at: Optional[str] = None,
    job_id: Optional[str] = None,
) -> dict[str, Any]:
    """Capture the exact stage, step, and item counters before resetting an active ledger."""
    return {
        "job_id": job_id or status.get("current_job_id") or getattr(_local, "current_job_id", None),
        "stage": status.get("stage", "idle"),
        "stage_label": status.get("stage_label", "Idle"),
        "current_step": status.get("current_step", 0),
        "total_steps": status.get("total_steps", 5),
        "item_current": status.get("item_current", 0),
        "item_total": status.get("item_total", 0),
        "current_item_name": status.get("current_item_name", ""),
        "detail": status.get("detail", ""),
        "started_at": status.get("started_at", ""),
        "timed_out_at": timed_out_at or _now_iso(),
        "reason": reason,
    }


def _evaluate_staleness(status: dict[str, Any]) -> tuple[bool, str]:
    """Return (is_stale, reason) for an active status dict."""
    if not status.get("active", False):
        return False, ""

    pid = status.get("pid")
    rec_instance = status.get("instance_id")
    if rec_instance and rec_instance != PROCESS_INSTANCE_ID:
        # A different server incarnation recorded this run. In Docker/VM restarts
        # the container often reuses PID 1 (same numeric PID as os.getpid()), or
        # the old PID no longer exists: either proves the previous process died.
        same_pid_reused = False
        try:
            same_pid_reused = bool(pid is not None and int(pid) == os.getpid())
        except (TypeError, ValueError):
            same_pid_reused = False
        if not _is_ingest_locked() and (same_pid_reused or not _is_pid_running(pid)):
            return True, "server_restart"

    updated_at_str = status.get("updated_at")
    if not updated_at_str:
        if not _is_ingest_locked() and not _is_pid_running(pid):
            return True, "stale_process"
        return False, ""

    try:
        cleaned = updated_at_str.replace("Z", "+00:00")
        updated_time = datetime.fromisoformat(cleaned)
        if updated_time.tzinfo is None:
            updated_time = updated_time.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        age = (now - updated_time).total_seconds()
        if age > STALE_TIMEOUT_SECONDS:
            if not _is_ingest_locked() and (not _is_pid_running(pid) or age > STALE_TIMEOUT_SECONDS * 2):
                return True, "stale_process"
    except (ValueError, TypeError):
        if not _is_ingest_locked() and not _is_pid_running(pid):
            return True, "stale_process"
    return False, ""


def _check_and_resolve_stale(status: dict[str, Any]) -> dict[str, Any]:
    """Detect and reset stale active status if the process died or timed out."""
    if not status.get("active", False):
        return status

    is_stale, _stale_reason = _evaluate_staleness(status)

    if is_stale:
        with _status_lock():
            # Re-read status under lock to avoid clobbering a newly started active process
            disk_status = _load_status_from_disk()
            if not disk_status.get("active", False):
                return disk_status

            disk_stale, disk_reason = _evaluate_staleness(disk_status)
            if not disk_stale:
                return disk_status

            now_iso = _now_iso()
            disk_status["last_interrupted"] = _snapshot_interrupted_status(
                disk_status, reason=disk_reason, timed_out_at=now_iso
            )
            disk_status["timed_out"] = False
            disk_status["active"] = False
            disk_status["stage"] = "idle"
            disk_status["stage_label"] = "Idle"
            disk_status["detail"] = "Pipeline timed out (stale process detected)"
            disk_status["started_at"] = ""
            disk_status["pid"] = None
            disk_status["instance_id"] = None
            events = list(disk_status.get("recent_events", []))
            stale_msg = "⚠️ Previous run timed out (no active process)"
            events.append(stale_msg)
            disk_status["recent_events"] = events[-MAX_RECENT_EVENTS:]
            ev_log = list(disk_status.get("event_log", []))
            ev_log.append(_make_event_entry(stale_msg, stage="idle", level="warn", now_iso=now_iso))
            disk_status["event_log"] = ev_log[-MAX_EVENT_LOG_ENTRIES:]
            disk_status["updated_at"] = now_iso
            _persist_status_locked(disk_status)
            res = dict(disk_status)

        _notify_callbacks(res)
        return res

    return status


def get_status(job_id: Optional[str] = None) -> dict[str, Any]:
    """Return pipeline status (for current or specified job_id), handling missing/corrupt files and staleness."""
    if job_id:
        with job_status_context(job_id):
            status = _load_status_from_disk()
            return _check_and_resolve_stale(status)
    status = _load_status_from_disk()
    return _check_and_resolve_stale(status)


def _sync_workflow_steps_for_stage(status: dict[str, Any], active_stage: str) -> Optional[dict[str, Any]]:
    """Advance workflow_steps to *active_stage* if present and return the matching step dict."""
    steps = status.get("workflow_steps")
    if not isinstance(steps, list) or not steps:
        return None
    target_idx = None
    for idx, entry in enumerate(steps):
        if isinstance(entry, dict) and entry.get("key") == active_stage:
            target_idx = idx
            break
    if target_idx is None:
        return None
    for idx, entry in enumerate(steps):
        if not isinstance(entry, dict):
            continue
        if idx < target_idx:
            if entry.get("state") not in ("done", "skipped"):
                entry["state"] = "done"
        elif idx == target_idx:
            entry["state"] = "active"
    return steps[target_idx]


def set_status(**kwargs) -> dict[str, Any]:
    """Update status fields atomically and return the updated status dictionary."""
    with _status_lock():
        status = _load_status_from_disk()
        was_active = status.get("active", False)
        was_cancel_requested = status.get("cancel_requested", False)
        allow_clear_cancel = bool(kwargs.pop("allow_clear_cancel", False))
        reset_log = bool(kwargs.pop("reset_log", False))
        heartbeat_only = bool(kwargs.pop("_heartbeat_only", False)) or (set(kwargs.keys()) <= {"updated_at"})
        now_active = kwargs.get("active", was_active)

        step_arg = kwargs.get("current_step")
        item_current = kwargs.get("item_current")
        item_total = kwargs.get("item_total")
        is_clean_pipeline_start = (
            now_active
            and not was_active
            and kwargs.get("stage") == "discover"
            and (step_arg is None or step_arg <= 1)
            and (item_current is None or item_current == 0)
            and (item_total is None or item_total == 0)
        )
        can_clear_cancel = allow_clear_cancel or (kwargs.get("cancel_requested") is False) or is_clean_pipeline_start

        prev_progress_tuple = (
            status.get("stage"),
            status.get("current_step"),
            status.get("item_current"),
            status.get("item_total"),
            status.get("item_unit"),
            status.get("current_item_name"),
            status.get("substage"),
            status.get("detail"),
        )

        prev_stage = status.get("stage")
        prev_unit = str(status.get("item_unit") or "")
        try:
            prev_curr = int(status.get("item_current") or 0)
            prev_tot = int(status.get("item_total") or 0)
        except (TypeError, ValueError):
            prev_curr, prev_tot = 0, 0

        if reset_log:
            status["recent_events"] = []
            status["event_log"] = []

        for k, v in kwargs.items():
            if k == "active_doc":
                status["active_doc"] = dict(v) if isinstance(v, dict) else None
            else:
                status[k] = v

        new_stage = status.get("stage")
        if (
            "stage" in kwargs
            and new_stage != prev_stage
            and "active_doc" not in kwargs
            and new_stage in ("idle", "fetch", "respond", "task_planning", "task_execution", "transfer")
        ):
            status["active_doc"] = None

        if was_cancel_requested and not can_clear_cancel:
            status["cancel_requested"] = True
            status["active"] = False
            now_active = False
        elif can_clear_cancel:
            status["cancel_requested"] = False
            if "timed_out" not in kwargs:
                status["timed_out"] = False

        if now_active and not was_active:
            # Fresh start: record new started_at unless caller explicitly provided one
            now_ep = time.time()
            now_str = _now_iso()
            if "started_at" not in kwargs:
                status["started_at"] = now_str
            if "progress_started_at" not in kwargs:
                status["progress_started_at"] = now_str
            if "progress_t0" not in kwargs:
                status["progress_t0"] = now_ep
            if "pid" not in kwargs:
                status["pid"] = os.getpid()
            if "instance_id" not in kwargs:
                status["instance_id"] = PROCESS_INSTANCE_ID
            if "timed_out" not in kwargs:
                status["timed_out"] = False
            if "last_progress_at" not in kwargs:
                status["last_progress_at"] = now_str
        elif now_active:
            if not status.get("started_at"):
                status["started_at"] = kwargs.get("started_at") or _now_iso()
            new_unit = str(status.get("item_unit") or "")
            try:
                new_curr = int(status.get("item_current") or 0)
                new_tot = int(status.get("item_total") or 0)
            except (TypeError, ValueError):
                new_curr, new_tot = 0, 0
            should_reset_prog_clock = (
                not heartbeat_only
                and "progress_t0" not in kwargs
                and "progress_started_at" not in kwargs
                and (
                    (not status.get("progress_t0") and not status.get("progress_started_at"))
                    or ("stage" in kwargs and new_stage != prev_stage)
                    or (bool(new_unit) and bool(prev_unit) and new_unit != prev_unit)
                    or ("item_current" in kwargs and new_curr < prev_curr)
                    or ("item_current" in kwargs and new_curr == 0 and (prev_curr > 0 or new_tot != prev_tot))
                )
            )
            if should_reset_prog_clock:
                status["progress_t0"] = time.time()
                status["progress_started_at"] = _now_iso()
            if ("active" in kwargs or not status.get("pid")) and "pid" not in kwargs:
                status["pid"] = os.getpid()
            if ("active" in kwargs or not status.get("instance_id")) and "instance_id" not in kwargs:
                status["instance_id"] = PROCESS_INSTANCE_ID
            new_progress_tuple = (
                status.get("stage"),
                status.get("current_step"),
                status.get("item_current"),
                status.get("item_total"),
                status.get("item_unit"),
                status.get("current_item_name"),
                status.get("substage"),
                status.get("detail"),
            )
            if not heartbeat_only and (
                not status.get("last_progress_at") or new_progress_tuple != prev_progress_tuple
            ):
                if "last_progress_at" not in kwargs:
                    status["last_progress_at"] = _now_iso()
        else:
            # Idle / inactive
            if "started_at" not in kwargs:
                status["started_at"] = ""
            if "progress_started_at" not in kwargs:
                status["progress_started_at"] = ""
            if "progress_t0" not in kwargs:
                status["progress_t0"] = 0.0
            if "active_doc" not in kwargs:
                status["active_doc"] = None
            if "pid" not in kwargs:
                status["pid"] = None
            if "instance_id" not in kwargs:
                status["instance_id"] = None
            if "substage" not in kwargs:
                status["substage"] = ""
            if "stage" not in kwargs:
                status["stage"] = "idle"
                status["stage_label"] = "Idle"
                status["current_step"] = 0
            elif status.get("stage") == "idle":
                if "current_step" not in kwargs:
                    status["current_step"] = 0
                if "stage_label" not in kwargs:
                    status["stage_label"] = "Idle"

        # Validate stage and fill sensible defaults if omitted
        stage = status.get("stage", "idle")
        if "stage" in kwargs:
            if stage not in VALID_STAGES:
                stage = "idle"
                status["stage"] = "idle"
            matched_wf = _sync_workflow_steps_for_stage(status, stage) if now_active and stage != "idle" else None
            if matched_wf is not None:
                wf_steps = status.get("workflow_steps") or []
                status["total_steps"] = len(wf_steps)
                status["current_step"] = int(matched_wf.get("step") or 1)
                if not kwargs.get("_preserve_custom_stage_label"):
                    status["stage_label"] = str(matched_wf.get("label") or STAGE_METADATA.get(stage, (1, stage))[1])
            else:
                if "stage_label" not in kwargs and stage in STAGE_METADATA:
                    status["stage_label"] = STAGE_METADATA[stage][1]
                if "current_step" not in kwargs and stage in STAGE_METADATA:
                    status["current_step"] = STAGE_METADATA[stage][0]
        status.pop("_preserve_custom_stage_label", None)

        if "workflow_steps" in kwargs:
            raw_wf = kwargs["workflow_steps"]
            if isinstance(raw_wf, list):
                status["workflow_steps"] = [dict(s) for s in raw_wf if isinstance(s, dict)]
                if now_active and stage != "idle":
                    matched_wf = _sync_workflow_steps_for_stage(status, stage)
                    if matched_wf is not None:
                        status["total_steps"] = len(status["workflow_steps"])
                        status["current_step"] = int(matched_wf.get("step") or status.get("current_step") or 1)
                        if "stage_label" not in kwargs:
                            status["stage_label"] = str(matched_wf.get("label") or status.get("stage_label") or "")
            else:
                status["workflow_steps"] = []
        elif not isinstance(status.get("workflow_steps"), list):
            status["workflow_steps"] = []

        if "recent_events" in kwargs:
            raw_ev = kwargs["recent_events"]
            if isinstance(raw_ev, list):
                status["recent_events"] = list(raw_ev)[-MAX_RECENT_EVENTS:]
            else:
                status["recent_events"] = []
        elif not isinstance(status.get("recent_events"), list):
            status["recent_events"] = []
        else:
            status["recent_events"] = status["recent_events"][-MAX_RECENT_EVENTS:]

        if "event_log" in kwargs:
            raw_log = kwargs["event_log"]
            if isinstance(raw_log, list):
                status["event_log"] = [dict(e) for e in raw_log if isinstance(e, dict)][-MAX_EVENT_LOG_ENTRIES:]
            else:
                status["event_log"] = []
        elif not isinstance(status.get("event_log"), list):
            status["event_log"] = []
        else:
            status["event_log"] = status["event_log"][-MAX_EVENT_LOG_ENTRIES:]

        if "updated_at" not in kwargs:
            status["updated_at"] = _now_iso()

        _persist_status_locked(status, allow_clear_cancel=can_clear_cancel)
        result = dict(status)

    _notify_callbacks(result)
    return result


def update_progress(
    item_current: Optional[int] = None,
    item_total: Optional[int] = None,
    current_item_name: Optional[str] = None,
    detail: Optional[str] = None,
    *,
    item_unit: Optional[str] = None,
    substage: Optional[str] = None,
    active_doc: Any = ...,
    **kwargs,
) -> dict[str, Any]:
    """Convenience helper to record item-by-item progress."""
    updates: dict[str, Any] = dict(kwargs)
    if item_current is not None:
        updates["item_current"] = item_current
    if item_total is not None:
        updates["item_total"] = item_total
    if item_unit is not None:
        updates["item_unit"] = item_unit
    if current_item_name is not None:
        updates["current_item_name"] = current_item_name
    if substage is not None:
        updates["substage"] = substage
    if detail is not None:
        updates["detail"] = detail
    if active_doc is not ...:
        updates["active_doc"] = active_doc
    return set_status(**updates)


def complete_workflow_step(
    step_key: str,
    summary: str = "",
    *,
    state: str = "done",
) -> dict[str, Any]:
    """Mark a workflow step completed (or skipped) with an optional concise outcome summary."""
    with _status_lock():
        status = _load_status_from_disk()
        steps = list(status.get("workflow_steps") or [])
        changed = False
        for entry in steps:
            if isinstance(entry, dict) and entry.get("key") == step_key:
                entry["state"] = state
                if summary:
                    entry["summary"] = summary
                changed = True
                break
        if changed:
            status["workflow_steps"] = steps
            status["updated_at"] = _now_iso()
            _persist_status_locked(status)
        result = dict(status)
    if changed:
        _notify_callbacks(result)
    return result


def add_event(
    msg: str,
    *,
    level: Optional[str] = None,
    stage: Optional[str] = None,
) -> None:
    """Append a user-facing event to recent_events and timestamped event_log."""
    if not msg:
        return
    with _status_lock():
        status = _load_status_from_disk()
        now_iso = _now_iso()
        eff_stage = stage or status.get("stage") or "idle"
        events = list(status.get("recent_events", []))
        events.append(str(msg))
        status["recent_events"] = events[-MAX_RECENT_EVENTS:]
        ev_log = list(status.get("event_log", []))
        ev_log.append(_make_event_entry(str(msg), stage=eff_stage, level=level, now_iso=now_iso))
        status["event_log"] = ev_log[-MAX_EVENT_LOG_ENTRIES:]
        status["updated_at"] = now_iso
        _persist_status_locked(status)
        result = dict(status)
    _notify_callbacks(result)


def clear_status(keep_events: bool = True) -> dict[str, Any]:
    """Reset status back to idle, optionally preserving recent events."""
    with _status_lock():
        status = _load_status_from_disk()
        events = status.get("recent_events", []) if keep_events else []
        ev_log = status.get("event_log", []) if keep_events else []
        last_completed = status.get("last_completed_at", "")
        last_summary = status.get("last_summary", "")

        reset = dict(DEFAULT_STATUS)
        reset["recent_events"] = events[-MAX_RECENT_EVENTS:] if events else []
        reset["event_log"] = ev_log[-MAX_EVENT_LOG_ENTRIES:] if ev_log else []
        reset["workflow_steps"] = []
        reset["last_completed_at"] = last_completed
        reset["last_summary"] = last_summary
        reset["updated_at"] = _now_iso()

        _persist_status_locked(reset, allow_clear_cancel=True)
        result = dict(reset)
    _notify_callbacks(result)
    return result


def request_cancel(
    reason: Optional[str] = None,
    job_id: Optional[str] = None,
    **kwargs,
) -> dict[str, Any]:
    """Flag pipeline cancellation and immediately transition to stopping/idle state.
    Writes cancel_requested: True to both data/pipeline_status.json and
    job-specific data/jobs/<job_id>/status.json if job_id is provided or active.
    """
    if reason is None:
        reason = "User requested stop via UI"

    cur_job = getattr(_local, "current_job_id", None)
    scoped_job = job_id or cur_job
    target_jobs = set()
    if job_id:
        target_jobs.add(job_id)
    if cur_job:
        target_jobs.add(cur_job)

    # Only fall back to global_path's current_job_id for unscoped cancellations.
    if not target_jobs:
        try:
            from research_assistant import config
            global_path = getattr(config, "PIPELINE_STATUS_PATH", os.path.join(getattr(config, "DATA_DIR", "data"), "pipeline_status.json"))
            if os.path.exists(global_path):
                g_st = _load_status_from_disk(global_path)
                if g_st.get("current_job_id"):
                    target_jobs.add(g_st["current_job_id"])
        except Exception:
            pass

    # Update job-specific ledger files
    last_job_status: Optional[dict[str, Any]] = None
    for j_id in target_jobs:
        try:
            j_path = get_job_status_path(j_id)
            with _status_lock(j_path + ".lock"):
                j_status = _load_status_from_disk(j_path)
                j_status["cancel_requested"] = True
                j_status["timed_out"] = False
                j_status["current_job_id"] = j_id
                j_status["active"] = False
                j_status["stage"] = "idle"
                j_status["stage_label"] = "Idle"
                j_status["current_step"] = 0
                j_status["item_current"] = 0
                j_status["item_total"] = 0
                j_status["detail"] = f"Stopped: {reason}"
                j_status["substage"] = ""
                j_status["pid"] = None
                now_cancel = _now_iso()
                stop_msg = f"⏹️ Pipeline stopped by user via UI ({reason})"
                events = list(j_status.get("recent_events", []))
                events.append(stop_msg)
                j_status["recent_events"] = events[-MAX_RECENT_EVENTS:]
                ev_log = list(j_status.get("event_log", []))
                ev_log.append(_make_event_entry(stop_msg, stage="idle", level="warn", now_iso=now_cancel))
                j_status["event_log"] = ev_log[-MAX_EVENT_LOG_ENTRIES:]
                j_status["updated_at"] = now_cancel
                atomic_write_json(j_path, j_status, ensure_ascii=False, default=str)
                last_job_status = dict(j_status)
        except Exception as e:
            logger.warning("Failed writing cancel to job status %s: %s", j_id, e)

    # Update global aggregate file (or STATUS_PATH_OVERRIDE) only if it does not
    # belong to a different active job.
    result: Optional[dict[str, Any]] = None
    with _status_lock():
        status = _load_status_from_disk()
        g_job = status.get("current_job_id")
        skip_global = (
            STATUS_PATH_OVERRIDE is None
            and scoped_job
            and bool(status.get("active", False))
            and bool(g_job)
            and g_job != scoped_job
        )
        if not skip_global:
            status["cancel_requested"] = True
            status["timed_out"] = False
            if scoped_job:
                status["current_job_id"] = scoped_job
            status["active"] = False
            status["stage"] = "idle"
            status["stage_label"] = "Idle"
            status["current_step"] = 0
            status["item_current"] = 0
            status["item_total"] = 0
            status["detail"] = f"Stopped: {reason}"
            status["substage"] = ""
            status["pid"] = None
            now_cancel = _now_iso()
            stop_msg = f"⏹️ Pipeline stopped by user via UI ({reason})"
            events = list(status.get("recent_events", []))
            events.append(stop_msg)
            status["recent_events"] = events[-MAX_RECENT_EVENTS:]
            ev_log = list(status.get("event_log", []))
            ev_log.append(_make_event_entry(stop_msg, stage="idle", level="warn", now_iso=now_cancel))
            status["event_log"] = ev_log[-MAX_EVENT_LOG_ENTRIES:]
            status["updated_at"] = now_cancel
            _persist_status_locked(status)
            result = dict(status)
        elif last_job_status is not None:
            result = last_job_status
        else:
            result = dict(status)

    _notify_callbacks(result)
    logger.info("Pipeline cancellation requested: %s", reason)
    return result


def is_cancel_requested(job_id: Optional[str] = None) -> bool:
    """Return True if pipeline cancellation was requested for specified job or globally."""
    # 1. If explicit job_id provided, check job status
    if job_id:
        try:
            j_path = get_job_status_path(job_id)
            if os.path.exists(j_path):
                j_st = _load_status_from_disk(j_path)
                if j_st.get("cancel_requested"):
                    return True
        except Exception:
            pass

    # 2. Check thread-local active job if set
    active_job = getattr(_local, "current_job_id", None)
    if active_job and active_job != job_id:
        try:
            j_path = get_job_status_path(active_job)
            if os.path.exists(j_path):
                j_st = _load_status_from_disk(j_path)
                if j_st.get("cancel_requested"):
                    return True
        except Exception:
            pass

    scoped_job = job_id or active_job

    # 3. Check current status path
    cur_path = get_status_path()
    status = _load_status_from_disk(cur_path)
    if status.get("cancel_requested"):
        cur_job = status.get("current_job_id")
        if not scoped_job or not cur_job or cur_job == scoped_job:
            return True

    # 4. If currently on a job-specific path, also check global status when it applies to this job
    if scoped_job and STATUS_PATH_OVERRIDE is None:
        try:
            from research_assistant import config
            global_path = getattr(config, "PIPELINE_STATUS_PATH", os.path.join(getattr(config, "DATA_DIR", "data"), "pipeline_status.json"))
            if global_path != cur_path and os.path.exists(global_path):
                g_st = _load_status_from_disk(global_path)
                g_job = g_st.get("current_job_id")
                if g_st.get("cancel_requested") and (not g_job or g_job == scoped_job):
                    return True
        except Exception:
            pass

    return False


def request_timeout(
    reason: Optional[str] = None,
    job_id: Optional[str] = None,
) -> dict[str, Any]:
    """Flag a stage/job timeout so in-flight loops cooperatively halt and checkpoint as 'timed_out'."""
    if reason is None:
        reason = "Previous run timed out (stage watchdog exceeded)"

    cur_job = getattr(_local, "current_job_id", None)
    scoped_job = job_id or cur_job
    target_jobs = set()
    if job_id:
        target_jobs.add(job_id)
    if cur_job:
        target_jobs.add(cur_job)

    now_iso = _now_iso()
    last_job_status: Optional[dict[str, Any]] = None
    for j_id in target_jobs:
        try:
            j_path = get_job_status_path(j_id)
            with _status_lock(j_path + ".lock"):
                j_status = _load_status_from_disk(j_path)
                if j_status.get("active", False) or not j_status.get("last_interrupted"):
                    j_status["last_interrupted"] = _snapshot_interrupted_status(
                        j_status, reason="stage_watchdog", timed_out_at=now_iso, job_id=j_id
                    )
                j_status["timed_out"] = True
                j_status["cancel_requested"] = True
                j_status["current_job_id"] = j_id
                j_status["active"] = False
                j_status["stage"] = "idle"
                j_status["stage_label"] = "Idle"
                j_status["detail"] = f"Timed out: {reason}"
                j_status["substage"] = ""
                j_status["pid"] = None
                j_status["instance_id"] = None
                to_msg = f"⚠️ {reason}"
                events = list(j_status.get("recent_events", []))
                events.append(to_msg)
                j_status["recent_events"] = events[-MAX_RECENT_EVENTS:]
                ev_log = list(j_status.get("event_log", []))
                ev_log.append(_make_event_entry(to_msg, stage="idle", level="warn", now_iso=now_iso))
                j_status["event_log"] = ev_log[-MAX_EVENT_LOG_ENTRIES:]
                j_status["updated_at"] = now_iso
                atomic_write_json(j_path, j_status, ensure_ascii=False, default=str)
                last_job_status = dict(j_status)
        except Exception as exc:
            logger.warning("Failed writing timeout to job status %s: %s", j_id, exc)

    result: Optional[dict[str, Any]] = None
    with _status_lock():
        status = _load_status_from_disk()
        g_job = status.get("current_job_id")
        skip_global = (
            STATUS_PATH_OVERRIDE is None
            and scoped_job
            and bool(status.get("active", False))
            and bool(g_job)
            and g_job != scoped_job
        )
        if not skip_global:
            if status.get("active", False) or not status.get("last_interrupted"):
                status["last_interrupted"] = _snapshot_interrupted_status(
                    status, reason="stage_watchdog", timed_out_at=now_iso, job_id=scoped_job
                )
            status["timed_out"] = True
            status["cancel_requested"] = True
            if scoped_job:
                status["current_job_id"] = scoped_job
            status["active"] = False
            status["stage"] = "idle"
            status["stage_label"] = "Idle"
            status["detail"] = f"Timed out: {reason}"
            status["substage"] = ""
            status["pid"] = None
            status["instance_id"] = None
            to_msg = f"⚠️ {reason}"
            events = list(status.get("recent_events", []))
            events.append(to_msg)
            status["recent_events"] = events[-MAX_RECENT_EVENTS:]
            ev_log = list(status.get("event_log", []))
            ev_log.append(_make_event_entry(to_msg, stage="idle", level="warn", now_iso=now_iso))
            status["event_log"] = ev_log[-MAX_EVENT_LOG_ENTRIES:]
            status["updated_at"] = now_iso
            _persist_status_locked(status)
            result = dict(status)
        elif last_job_status is not None:
            result = last_job_status
        else:
            result = dict(status)

    _notify_callbacks(result)
    logger.warning("Pipeline timeout flagged: %s", reason)
    return result


def is_timed_out_requested(job_id: Optional[str] = None) -> bool:
    """Return True if an active timeout cancellation request is pending for *job_id* or current context."""
    if job_id:
        try:
            j_path = get_job_status_path(job_id)
            if os.path.exists(j_path):
                j_st = _load_status_from_disk(j_path)
                if j_st.get("timed_out") and j_st.get("cancel_requested"):
                    return True
        except Exception:
            pass

    active_job = getattr(_local, "current_job_id", None)
    if active_job and active_job != job_id:
        try:
            j_path = get_job_status_path(active_job)
            if os.path.exists(j_path):
                j_st = _load_status_from_disk(j_path)
                if j_st.get("timed_out") and j_st.get("cancel_requested"):
                    return True
        except Exception:
            pass

    scoped_job = job_id or active_job
    cur_path = get_status_path()
    status = _load_status_from_disk(cur_path)
    if status.get("timed_out") and status.get("cancel_requested"):
        cur_job = status.get("current_job_id")
        if not scoped_job or not cur_job or cur_job == scoped_job:
            return True

    if scoped_job and STATUS_PATH_OVERRIDE is None:
        try:
            from research_assistant import config
            global_path = getattr(config, "PIPELINE_STATUS_PATH", os.path.join(getattr(config, "DATA_DIR", "data"), "pipeline_status.json"))
            if global_path != cur_path and os.path.exists(global_path):
                g_st = _load_status_from_disk(global_path)
                g_job = g_st.get("current_job_id")
                if g_st.get("timed_out") and g_st.get("cancel_requested") and (not g_job or g_job == scoped_job):
                    return True
        except Exception:
            pass

    return False


def clear_cancel_request(job_id: Optional[str] = None) -> None:
    """Clear the cancellation and timeout flags on active/global and optional job-scoped status."""
    cur_job = getattr(_local, "current_job_id", None)
    scoped_job = job_id or cur_job
    target_jobs = set()
    if job_id:
        target_jobs.add(job_id)
    if cur_job:
        target_jobs.add(cur_job)

    # 1. Clear on all targeted job status ledgers
    for j_id in target_jobs:
        try:
            j_path = get_job_status_path(j_id)
            if os.path.exists(j_path):
                with _status_lock(j_path + ".lock"):
                    j_st = _load_status_from_disk(j_path)
                    if j_st.get("cancel_requested") or j_st.get("timed_out"):
                        j_st["cancel_requested"] = False
                        j_st["timed_out"] = False
                        j_st["updated_at"] = _now_iso()
                        atomic_write_json(j_path, j_st, ensure_ascii=False, default=str)
        except Exception as e:
            logger.warning("Failed clearing cancel on job status %s: %s", j_id, e)

    # 2. Clear global pipeline_status.json only when unscoped or owned by scoped_job
    try:
        from research_assistant import config
        global_path = getattr(config, "PIPELINE_STATUS_PATH", os.path.join(getattr(config, "DATA_DIR", "data"), "pipeline_status.json"))
        if os.path.exists(global_path):
            with _status_lock(global_path + ".lock"):
                g_st = _load_status_from_disk(global_path)
                g_job = g_st.get("current_job_id")
                if (g_st.get("cancel_requested") or g_st.get("timed_out")) and (
                    STATUS_PATH_OVERRIDE is not None or not scoped_job or not g_job or g_job == scoped_job
                ):
                    g_st["cancel_requested"] = False
                    g_st["timed_out"] = False
                    g_st["updated_at"] = _now_iso()
                    atomic_write_json(global_path, g_st, ensure_ascii=False, default=str)
    except Exception as e:
        logger.warning("Failed clearing cancel on global status: %s", e)

    # 3. Also clear on the active status ledger for current context (if owned or unscoped)
    with _status_lock():
        status = _load_status_from_disk()
        s_job = status.get("current_job_id")
        if (status.get("cancel_requested") or status.get("timed_out")) and (
            STATUS_PATH_OVERRIDE is not None or not scoped_job or not s_job or s_job == scoped_job
        ):
            status["cancel_requested"] = False
            status["timed_out"] = False
            status["updated_at"] = _now_iso()
            _persist_status_locked(status, allow_clear_cancel=True)
            result = dict(status)
            _notify_callbacks(result)


def _get_stage_watchdog_seconds() -> int:
    try:
        from research_assistant import config
        return max(0, int(getattr(config, "STAGE_WATCHDOG_SECONDS", 1800)))
    except Exception:
        return 1800


def _heartbeat_tick(hb_job_id: Optional[str]) -> bool:
    """Refresh liveness timestamp while verifying forward stage progress against watchdog."""
    status = _load_status_from_disk()
    if not status.get("active", False) or status.get("cancel_requested", False):
        return True
    watchdog_sec = _get_stage_watchdog_seconds()
    if watchdog_sec > 0:
        prog_str = status.get("last_progress_at") or status.get("started_at") or status.get("updated_at")
        if prog_str:
            try:
                p_dt = datetime.fromisoformat(str(prog_str).replace("Z", "+00:00"))
                if p_dt.tzinfo is None:
                    p_dt = p_dt.replace(tzinfo=timezone.utc)
                prog_age = (datetime.now(timezone.utc) - p_dt).total_seconds()
                if prog_age > watchdog_sec:
                    stg_lbl = status.get("stage_label") or status.get("stage") or "Pipeline"
                    request_timeout(
                        reason=f"Previous run timed out in {stg_lbl} ({int(prog_age)}s without progress)",
                        job_id=hb_job_id,
                    )
                    return False
            except (ValueError, TypeError):
                pass
    set_status(updated_at=_now_iso())
    return True


@contextlib.contextmanager
def job_execution_heartbeat(job_id: Optional[str] = None, interval_seconds: float = 15.0):
    """Maintain a background liveness heartbeat + stage progress watchdog for an executing job."""
    if getattr(_local, "heartbeat_active", False):
        yield
        return

    eff_job_id = job_id or getattr(_local, "current_job_id", None)
    stop_heartbeat = threading.Event()
    _local.heartbeat_active = True

    def _heartbeat():
        ctx = job_status_context(eff_job_id) if eff_job_id else contextlib.nullcontext()
        with ctx:
            while not stop_heartbeat.wait(timeout=max(0.05, float(interval_seconds))):
                try:
                    if not _heartbeat_tick(eff_job_id):
                        break
                except Exception:
                    pass

    hb_thread = threading.Thread(target=_heartbeat, daemon=True, name="pipeline_heartbeat")
    hb_thread.start()
    try:
        yield
    finally:
        stop_heartbeat.set()
        _local.heartbeat_active = False
        if hb_thread.is_alive():
            hb_thread.join(timeout=1.0)


@contextlib.contextmanager
def track_stage(
    stage: str,
    stage_label: Optional[str] = None,
    total_steps: int = 5,
    current_step: Optional[int] = None,
    detail: str = "",
    item_total: int = 0,
    mark_idle_on_exit: bool = False,
    last_summary: Optional[str] = None,
    *,
    item_unit: str = "",
    substage: str = "",
    current_item_name: str = "",
    preserve_custom_stage_label: bool = False,
):
    """Context manager for safely tracking execution of a pipeline stage."""
    meta_step, meta_label = STAGE_METADATA.get(stage, (0, stage.replace("_", " ").capitalize()))
    eff_step = current_step if current_step is not None else meta_step
    eff_label = stage_label or meta_label

    if is_cancel_requested():
        logger.info("track_stage('%s') skipped because cancellation was requested", stage)
        yield
        return

    updated_st = set_status(
        active=True,
        stage=stage,
        stage_label=eff_label,
        total_steps=total_steps,
        current_step=eff_step,
        detail=detail,
        item_total=item_total,
        item_current=0,
        item_unit=item_unit,
        substage=substage,
        current_item_name=current_item_name,
        _preserve_custom_stage_label=preserve_custom_stage_label,
    )
    eff_label = str(updated_st.get("stage_label") or eff_label)

    hb_job_id = getattr(_local, "current_job_id", None)
    with job_execution_heartbeat(hb_job_id, interval_seconds=15.0):
        try:
            yield
        except BaseException as exc:
            if is_timeout(exc) or is_timed_out_requested(hb_job_id):
                err_msg = f"⚠️ {eff_label} timed out"
                detail_msg = f"Timed out in {eff_label}"
                logger.warning("%s: %s", eff_label, err_msg)
            elif isinstance(exc, PipelineCancelledError):
                err_msg = f"⏹️ {eff_label} stopped by user via UI"
                detail_msg = f"Stopped in {eff_label}"
                logger.info("%s: %s", eff_label, err_msg)
            elif isinstance(exc, KeyboardInterrupt):
                err_msg = f"⚠️ {eff_label} cancelled by user (SIGINT)"
                detail_msg = f"Cancelled in {eff_label}"
                logger.info("%s: %s", eff_label, err_msg)
            elif isinstance(exc, SystemExit):
                err_msg = f"⚠️ {eff_label} stopped (SystemExit)"
                detail_msg = f"Stopped in {eff_label}"
                logger.info("%s: %s", eff_label, err_msg)
            elif is_cancellation(exc):
                err_msg = f"⚠️ {eff_label} cancelled (session reloaded or stopped)"
                detail_msg = f"Cancelled in {eff_label}"
                logger.info("%s: %s", eff_label, err_msg)
            else:
                detail_str = format_exception_detail(exc)
                err_msg = f"❌ Error in {eff_label}: {detail_str}"
                detail_msg = f"Failed in {eff_label}: {detail_str}"
                logger.exception("Error in stage '%s': %s", eff_label, exc)
            try:
                status = _load_status_from_disk()
                events = status.get("recent_events", [])
                if not events or events[-1] != err_msg:
                    add_event(err_msg)
            except BaseException:
                pass
            finally:
                try:
                    set_status(
                        active=False,
                        stage="idle",
                        stage_label="Idle",
                        detail=detail_msg,
                    )
                except BaseException:
                    pass
            raise
        else:
            if is_timed_out_requested(hb_job_id):
                set_status(
                    active=False,
                    stage="idle",
                    stage_label="Idle",
                    detail="Pipeline timed out",
                )
            elif is_cancel_requested():
                set_status(
                    active=False,
                    stage="idle",
                    stage_label="Idle",
                    detail="Pipeline stopped",
                )
            elif mark_idle_on_exit:
                summary = last_summary or (f"+{item_total} papers indexed" if item_total else "Stage completed")
                set_status(
                    active=False,
                    stage="idle",
                    stage_label="Idle",
                    detail="Stage completed",
                    last_completed_at=_now_iso(),
                    last_summary=summary,
                )
            else:
                set_status(updated_at=_now_iso(), _heartbeat_only=True)
