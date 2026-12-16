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
from typing import Any, Callable, Optional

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

MAX_RECENT_EVENTS = 15
STALE_TIMEOUT_SECONDS = 300  # 5 minutes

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
    "current_item_name": "",
    "detail": "",
    "started_at": "",
    "updated_at": "",
    "recent_events": [],
    "pid": None,
    "last_completed_at": "",
    "last_summary": "",
    "cancel_requested": False,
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
    global _lock_depth, _lock_handle, _thread_lock, _PATH_LOCKS, _PATH_DEPTHS, _PATH_HANDLES
    _lock_depth = 0
    _lock_handle = None
    _thread_lock = threading.RLock()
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


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
        return res
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if not isinstance(data, dict):
                res = dict(DEFAULT_STATUS)
                res["recent_events"] = []
                return res
            merged = dict(DEFAULT_STATUS)
            merged.update(data)
            if not isinstance(merged["recent_events"], list):
                merged["recent_events"] = []
            else:
                merged["recent_events"] = list(merged["recent_events"])
            return merged
    except (json.JSONDecodeError, OSError, ValueError):
        res = dict(DEFAULT_STATUS)
        res["recent_events"] = []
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


def _check_and_resolve_stale(status: dict[str, Any]) -> dict[str, Any]:
    """Detect and reset stale active status if the process died or timed out."""
    if not status.get("active", False):
        return status

    updated_at_str = status.get("updated_at")
    pid = status.get("pid")
    is_stale = False

    if not updated_at_str:
        is_stale = not _is_ingest_locked() and not _is_pid_running(pid)
    else:
        try:
            cleaned = updated_at_str.replace("Z", "+00:00")
            updated_time = datetime.fromisoformat(cleaned)
            if updated_time.tzinfo is None:
                updated_time = updated_time.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            age = (now - updated_time).total_seconds()
            if age > STALE_TIMEOUT_SECONDS:
                is_stale = not _is_ingest_locked() and (not _is_pid_running(pid) or age > STALE_TIMEOUT_SECONDS * 2)
        except (ValueError, TypeError):
            is_stale = not _is_ingest_locked() and not _is_pid_running(pid)

    if is_stale:
        with _status_lock():
            # Re-read status under lock to avoid clobbering a newly started active process
            disk_status = _load_status_from_disk()
            if not disk_status.get("active", False):
                return disk_status

            disk_updated_at = disk_status.get("updated_at")
            disk_pid = disk_status.get("pid")
            disk_stale = False
            if not disk_updated_at:
                disk_stale = not _is_ingest_locked() and not _is_pid_running(disk_pid)
            else:
                try:
                    c = disk_updated_at.replace("Z", "+00:00")
                    u_t = datetime.fromisoformat(c)
                    if u_t.tzinfo is None:
                        u_t = u_t.replace(tzinfo=timezone.utc)
                    disk_age = (datetime.now(timezone.utc) - u_t).total_seconds()
                    if disk_age > STALE_TIMEOUT_SECONDS:
                        disk_stale = not _is_ingest_locked() and (not _is_pid_running(disk_pid) or disk_age > STALE_TIMEOUT_SECONDS * 2)
                except (ValueError, TypeError):
                    disk_stale = not _is_ingest_locked() and not _is_pid_running(disk_pid)

            if not disk_stale:
                return disk_status

            disk_status["active"] = False
            disk_status["stage"] = "idle"
            disk_status["stage_label"] = "Idle"
            disk_status["detail"] = "Pipeline timed out (stale process detected)"
            disk_status["started_at"] = ""
            disk_status["pid"] = None
            events = list(disk_status.get("recent_events", []))
            events.append("⚠️ Previous run timed out (no active process)")
            disk_status["recent_events"] = events[-MAX_RECENT_EVENTS:]
            disk_status["updated_at"] = _now_iso()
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


def set_status(**kwargs) -> dict[str, Any]:
    """Update status fields atomically and return the updated status dictionary."""
    with _status_lock():
        status = _load_status_from_disk()
        was_active = status.get("active", False)
        was_cancel_requested = status.get("cancel_requested", False)
        allow_clear_cancel = bool(kwargs.pop("allow_clear_cancel", False))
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

        for k, v in kwargs.items():
            status[k] = v

        if was_cancel_requested and not can_clear_cancel:
            status["cancel_requested"] = True
            status["active"] = False
            now_active = False
        elif can_clear_cancel:
            status["cancel_requested"] = False

        if now_active and not was_active:
            # Fresh start: record new started_at unless caller explicitly provided one
            if "started_at" not in kwargs:
                status["started_at"] = _now_iso()
            if "pid" not in kwargs:
                status["pid"] = os.getpid()
        elif now_active:
            if not status.get("started_at"):
                status["started_at"] = kwargs.get("started_at") or _now_iso()
            if not status.get("pid") and "pid" not in kwargs:
                status["pid"] = os.getpid()
        else:
            # Idle / inactive
            if "started_at" not in kwargs:
                status["started_at"] = ""
            if "pid" not in kwargs:
                status["pid"] = None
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
            if "stage_label" not in kwargs and stage in STAGE_METADATA:
                status["stage_label"] = STAGE_METADATA[stage][1]
            if "current_step" not in kwargs and stage in STAGE_METADATA:
                status["current_step"] = STAGE_METADATA[stage][0]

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
    **kwargs,
) -> dict[str, Any]:
    """Convenience helper to record item-by-item progress."""
    updates: dict[str, Any] = dict(kwargs)
    if item_current is not None:
        updates["item_current"] = item_current
    if item_total is not None:
        updates["item_total"] = item_total
    if current_item_name is not None:
        updates["current_item_name"] = current_item_name
    if detail is not None:
        updates["detail"] = detail
    return set_status(**updates)


def add_event(msg: str) -> None:
    """Append a user-facing event to recent_events (FIFO capped at MAX_RECENT_EVENTS)."""
    if not msg:
        return
    with _status_lock():
        status = _load_status_from_disk()
        events = list(status.get("recent_events", []))
        events.append(str(msg))
        status["recent_events"] = events[-MAX_RECENT_EVENTS:]
        status["updated_at"] = _now_iso()
        _persist_status_locked(status)
        result = dict(status)
    _notify_callbacks(result)


def clear_status(keep_events: bool = True) -> dict[str, Any]:
    """Reset status back to idle, optionally preserving recent events."""
    with _status_lock():
        status = _load_status_from_disk()
        events = status.get("recent_events", []) if keep_events else []
        last_completed = status.get("last_completed_at", "")
        last_summary = status.get("last_summary", "")

        reset = dict(DEFAULT_STATUS)
        reset["recent_events"] = events[-MAX_RECENT_EVENTS:] if events else []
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
                j_status["current_job_id"] = j_id
                j_status["active"] = False
                j_status["stage"] = "idle"
                j_status["stage_label"] = "Idle"
                j_status["current_step"] = 0
                j_status["item_current"] = 0
                j_status["item_total"] = 0
                j_status["detail"] = f"Stopped: {reason}"
                j_status["pid"] = None
                events = list(j_status.get("recent_events", []))
                events.append(f"⏹️ Pipeline stopped by user via UI ({reason})")
                j_status["recent_events"] = events[-MAX_RECENT_EVENTS:]
                j_status["updated_at"] = _now_iso()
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
            if scoped_job:
                status["current_job_id"] = scoped_job
            status["active"] = False
            status["stage"] = "idle"
            status["stage_label"] = "Idle"
            status["current_step"] = 0
            status["item_current"] = 0
            status["item_total"] = 0
            status["detail"] = f"Stopped: {reason}"
            status["pid"] = None
            events = list(status.get("recent_events", []))
            events.append(f"⏹️ Pipeline stopped by user via UI ({reason})")
            status["recent_events"] = events[-MAX_RECENT_EVENTS:]
            status["updated_at"] = _now_iso()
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


def clear_cancel_request(job_id: Optional[str] = None) -> None:
    """Clear the cancellation flag on active/global and optional job-scoped status."""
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
                    if j_st.get("cancel_requested"):
                        j_st["cancel_requested"] = False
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
                if g_st.get("cancel_requested") and (
                    STATUS_PATH_OVERRIDE is not None or not scoped_job or not g_job or g_job == scoped_job
                ):
                    g_st["cancel_requested"] = False
                    g_st["updated_at"] = _now_iso()
                    atomic_write_json(global_path, g_st, ensure_ascii=False, default=str)
    except Exception as e:
        logger.warning("Failed clearing cancel on global status: %s", e)

    # 3. Also clear on the active status ledger for current context (if owned or unscoped)
    with _status_lock():
        status = _load_status_from_disk()
        s_job = status.get("current_job_id")
        if status.get("cancel_requested") and (
            STATUS_PATH_OVERRIDE is not None or not scoped_job or not s_job or s_job == scoped_job
        ):
            status["cancel_requested"] = False
            status["updated_at"] = _now_iso()
            _persist_status_locked(status, allow_clear_cancel=True)
            result = dict(status)
            _notify_callbacks(result)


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
):
    """Context manager for safely tracking execution of a pipeline stage."""
    meta_step, meta_label = STAGE_METADATA.get(stage, (0, stage.replace("_", " ").capitalize()))
    eff_step = current_step if current_step is not None else meta_step
    eff_label = stage_label or meta_label

    if is_cancel_requested():
        logger.info("track_stage('%s') skipped because cancellation was requested", stage)
        yield
        return

    set_status(
        active=True,
        stage=stage,
        stage_label=eff_label,
        total_steps=total_steps,
        current_step=eff_step,
        detail=detail,
        item_total=item_total,
        item_current=0,
    )

    stop_heartbeat = threading.Event()
    hb_job_id = getattr(_local, "current_job_id", None)

    def _heartbeat():
        ctx = job_status_context(hb_job_id) if hb_job_id else contextlib.nullcontext()
        with ctx:
            while not stop_heartbeat.wait(timeout=15.0):
                try:
                    set_status(updated_at=_now_iso())
                except Exception:
                    pass

    hb_thread = threading.Thread(target=_heartbeat, daemon=True, name="pipeline_heartbeat")
    hb_thread.start()

    try:
        yield
    except BaseException as exc:
        stop_heartbeat.set()
        if hb_thread.is_alive():
            hb_thread.join(timeout=1.0)
        if isinstance(exc, PipelineCancelledError):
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
        stop_heartbeat.set()
        if hb_thread.is_alive():
            hb_thread.join(timeout=1.0)
        if is_cancel_requested():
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
            set_status(updated_at=_now_iso())
    finally:
        stop_heartbeat.set()
        if hb_thread.is_alive():
            hb_thread.join(timeout=1.0)
