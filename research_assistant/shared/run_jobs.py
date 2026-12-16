"""Pipeline runs that outlive the browser session.

A browser refresh ends a Streamlit session, and Streamlit stops that
session's script at its next widget call. When the ten-minute pipeline ran
inside the session — and reported progress through the session's own
progress bar from deep inside `pipeline_status.update_progress` — that next
widget call was the pipeline's, and the run died wherever it stood. The
result had only ever lived in the session's state, so even a run that had
finished was gone with the tab.

Here a run is a daemon thread in the server process. It talks to the UI
only through `pipeline_status` (a file every session already polls) and
this registry, and its result is written to disk under a job id that the
UI keeps in the query string, so the session that started it, the same
session after a refresh, or another browser can all pick it up.

Nothing in this module may touch Streamlit: a job thread has no
ScriptRunContext.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import traceback
from datetime import datetime
from typing import Callable, Literal, Optional

from research_assistant import config
from research_assistant.shared import pipeline_status
from research_assistant.shared.atomic import atomic_write_json
from research_assistant.shared.log import get_logger

logger = get_logger("run_jobs")

JobState = Literal["queued", "running", "done", "failed", "cancelled"]
JobLane = Literal["pipeline", "readonly"]

_LOCK = threading.Lock()
_CONDITION = threading.Condition(_LOCK)
_JOBS: dict[str, "Job"] = {}
_QUEUES: dict[JobLane, list[str]] = {"pipeline": [], "readonly": []}
_DISPATCH_SEQ: int = 0
_OWNER_LAST_SEQ: dict[JobLane, dict[str, int]] = {"pipeline": {}, "readonly": {}}
_SLOT_HOLDERS: dict[JobLane, set[str]] = {"pipeline": set(), "readonly": set()}
_SLOT_META: dict[JobLane, dict[str, dict]] = {"pipeline": {}, "readonly": {}}
_IN_FLIGHT_THREADS: dict[str, "Job"] = {}
_IN_FLIGHT_IDS: dict[JobLane, set[str]] = {"pipeline": set(), "readonly": set()}


class JobBusy(RuntimeError):
    """Another run is active and queuing was not requested."""

    def __init__(self, job: "Job"):
        super().__init__(f"A run is already active: {job.label}")
        self.job = job


class JobQueueLimitReached(RuntimeError):
    """Raised when a user already has MAX_QUEUED_JOBS_PER_USER queued in a lane."""

    def __init__(self, limit: int):
        self.limit = limit
        super().__init__(f"Queue limit reached ({limit} queued runs per user)")


class Job:
    def __init__(
        self,
        job_id: str,
        label: str,
        origin: str,
        metadata: Optional[dict] = None,
        lane: JobLane = "pipeline",
        owner: str = "",
        owner_display: str = "",
        state: JobState = "running",
        runner: Optional[Callable] = None,
    ):
        self.job_id = job_id
        self.label = label
        self.origin = origin
        self.metadata = metadata or {}
        self.lane: JobLane = lane
        self.owner = owner
        self.owner_display = owner_display or owner
        self.state: JobState = state   # queued | running | done | failed | cancelled
        now = _now()
        self.queued_at: str = now
        self.started_at: Optional[str] = now if state == "running" else None
        self.finished_at: Optional[str] = None
        self.result: Optional[dict] = None
        self.error: Optional[str] = None
        self.snapshot: dict = {}        # the latest partial pipeline state, for a live view
        self.thread: Optional[threading.Thread] = None
        self._runner = runner
        self._thread_exited: bool = False

    def as_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "label": self.label,
            "origin": self.origin,
            "lane": self.lane,
            "owner": self.owner,
            "owner_display": self.owner_display,
            "state": self.state,
            "queued_at": self.queued_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "metadata": self.metadata,
        }


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def job_id_for(seed: str, owner: str = "") -> str:
    """Deterministic id for a run — the same sha1 prefix the graph uses as
    its checkpoint thread id, scoped by *owner* for named cloud users."""
    effective = seed if owner in ("", "local") else f"{owner}:{seed}"
    return hashlib.sha1(effective.encode()).hexdigest()[:16]


def _normalize_lane(lane: str) -> JobLane:
    if lane not in ("pipeline", "readonly"):
        raise ValueError(f"Unknown job lane: {lane!r}")
    return lane  # type: ignore[return-value]


def _lane_capacity(lane: JobLane) -> int:
    if lane == "readonly":
        val = getattr(config, "MAX_CONCURRENT_READONLY_JOBS", 5)
    else:
        val = getattr(config, "MAX_CONCURRENT_PIPELINES", 1)
    try:
        return max(1, int(val))
    except (TypeError, ValueError):
        return 5 if lane == "readonly" else 1


def _max_queued_per_user() -> int:
    val = getattr(config, "MAX_QUEUED_JOBS_PER_USER", 3)
    try:
        return max(1, int(val))
    except (TypeError, ValueError):
        return 3


def _active_lane_count_locked(lane: JobLane, include_unwinding_cancelled: bool = True) -> int:
    running_ids = {j.job_id for j in _JOBS.values() if j.lane == lane and j.state == "running"}
    holders = _SLOT_HOLDERS.get(lane, set())
    if include_unwinding_cancelled:
        return len(running_ids | _IN_FLIGHT_IDS.get(lane, set()) | holders)
    return len(running_ids | holders)


def lane_active_count(lane: JobLane) -> int:
    """Return the number of active slots (running jobs + unwinding threads + lane slot holders) in *lane*."""
    norm = _normalize_lane(lane)
    with _CONDITION:
        return _active_lane_count_locked(norm, include_unwinding_cancelled=True)


def is_job_unwinding(job_id: str) -> bool:
    """Return True if a thread for *job_id* is still executing/unwinding."""
    with _CONDITION:
        j = _IN_FLIGHT_THREADS.get(job_id)
        return j is not None and not j._thread_exited


def _pop_next_fair_job_locked(lane: JobLane) -> Optional[Job]:
    queue = _QUEUES[lane]
    queue[:] = [qid for qid in queue if qid in _JOBS and _JOBS[qid].state == "queued"]
    if not queue:
        return None

    running_owners = {j.owner for j in _JOBS.values() if j.lane == lane and j.state == "running"}
    for sm in _SLOT_META.get(lane, {}).values():
        slot_owner = sm.get("owner")
        if slot_owner:
            running_owners.add(slot_owner)

    seq_map = _OWNER_LAST_SEQ.get(lane, {})
    tier1 = [
        (seq_map.get(_JOBS[qid].owner, 0), idx)
        for idx, qid in enumerate(queue)
        if _JOBS[qid].owner not in running_owners
    ]
    if tier1:
        _, chosen_idx = min(tier1)
    else:
        tier2 = [
            (seq_map.get(_JOBS[qid].owner, 0), idx)
            for idx, qid in enumerate(queue)
        ]
        _, chosen_idx = min(tier2)

    chosen_id = queue.pop(chosen_idx)
    return _JOBS[chosen_id]


def _spawn_job_thread_locked(job: Job) -> None:
    """Transition *job* to 'running' and launch its daemon thread. Must hold _CONDITION."""
    global _DISPATCH_SEQ
    job.state = "running"
    job.started_at = _now()
    job._thread_exited = False
    _DISPATCH_SEQ += 1
    _OWNER_LAST_SEQ[job.lane][job.owner] = _DISPATCH_SEQ
    _IN_FLIGHT_THREADS[job.job_id] = job
    _IN_FLIGHT_IDS[job.lane].add(job.job_id)
    runner = job._runner
    job_id = job.job_id
    label = job.label
    origin = job.origin

    def _run():
        end_state: JobState = "failed"
        with pipeline_status.job_status_context(job_id):
            try:
                if pipeline_status.is_cancel_requested(job_id):
                    raise pipeline_status.PipelineCancelledError(f"Run {job_id} cancelled before execution")
                final = _call_runner(runner, job)
                with _CONDITION:
                    already_cancelled = (job.state == "cancelled") or pipeline_status.is_cancel_requested(job_id)
                    is_current = _JOBS.get(job_id) is job
                if already_cancelled:
                    raise pipeline_status.PipelineCancelledError(f"Run {job_id} cancelled during execution")
                job.result = final if isinstance(final, dict) else {}
                if is_current:
                    try:
                        save_run(
                            job_id,
                            job.result,
                            label=label,
                            origin=origin,
                            metadata=job.metadata,
                            state="done",
                            owner=job.owner,
                            owner_display=job.owner_display,
                        )
                    except Exception as exc:  # the run succeeded; only its record failed
                        logger.warning("Could not save run %s: %s", job_id, exc)
                with _CONDITION:
                    post_cancelled = (job.state == "cancelled") or pipeline_status.is_cancel_requested(job_id)
                if post_cancelled:
                    raise pipeline_status.PipelineCancelledError(f"Run {job_id} cancelled during completion")
                end_state = "done"
            except BaseException as exc:  # noqa: BLE001 — a thread must never die silently
                with _CONDITION:
                    already_cancelled = (
                        (job.state == "cancelled")
                        or pipeline_status.is_cancellation(exc)
                        or pipeline_status.is_cancel_requested(job_id)
                    )
                    is_current = _JOBS.get(job_id) is job
                if already_cancelled:
                    end_state = "cancelled"
                    job.error = job.error or pipeline_status.format_exception_detail(exc)
                else:
                    end_state = "failed"
                    job.error = pipeline_status.format_exception_detail(exc)
                    logger.error("Run %s failed: %s\n%s", job_id, job.error, traceback.format_exc())
                if is_current:
                    try:
                        save_run(
                            job_id,
                            job.snapshot or {"stopped": job.error},
                            label=label,
                            origin=origin,
                            metadata=job.metadata,
                            state=end_state,
                            error=job.error,
                            owner=job.owner,
                            owner_display=job.owner_display,
                        )
                    except Exception as save_err:
                        logger.warning("Could not save interrupted run %s: %s", job_id, save_err)
            finally:
                with _CONDITION:
                    if job.state != "cancelled":
                        job.state = end_state
                    job.finished_at = _now()
                    job._thread_exited = True
                    if _IN_FLIGHT_THREADS.get(job_id) is job:
                        _IN_FLIGHT_THREADS.pop(job_id, None)
                        _IN_FLIGHT_IDS[job.lane].discard(job_id)
                    _dispatch_queued_locked(job.lane)
                    _CONDITION.notify_all()

    job.thread = threading.Thread(target=_run, name=f"run-{job_id}", daemon=True)
    try:
        job.thread.start()
    except BaseException:
        job._thread_exited = True
        if _IN_FLIGHT_THREADS.get(job_id) is job:
            _IN_FLIGHT_THREADS.pop(job_id, None)
            _IN_FLIGHT_IDS[job.lane].discard(job_id)
        raise


def _dispatch_queued_locked(lane: JobLane) -> None:
    """Start fair-queued jobs while lane capacity allows. Must hold _CONDITION."""
    cap = _lane_capacity(lane)
    while _active_lane_count_locked(lane, include_unwinding_cancelled=True) < cap:
        next_job = _pop_next_fair_job_locked(lane)
        if next_job is None:
            break
        _spawn_job_thread_locked(next_job)


def get_job(job_id: str) -> Optional[Job]:
    with _CONDITION:
        return _JOBS.get(job_id)


def active_job() -> Optional[Job]:
    with _CONDITION:
        for job in _JOBS.values():
            if job.state == "running":
                return job
    return None


def list_active_jobs(owner: Optional[str] = None, lane: Optional[str] = None) -> list[Job]:
    """Return active ('running' or 'queued') jobs, optionally filtered by owner and lane."""
    norm_lane = _normalize_lane(lane) if lane is not None else None
    with _CONDITION:
        result: list[Job] = []
        for job in _JOBS.values():
            if job.state not in ("running", "queued"):
                continue
            if owner is not None and job.owner != owner:
                continue
            if norm_lane is not None and job.lane != norm_lane:
                continue
            result.append(job)
        return result


def queue_position(job_id: str) -> Optional[int]:
    """Return 1-based queue position for a queued job, or None if not queued."""
    with _CONDITION:
        job = _JOBS.get(job_id)
        if job is None or job.state != "queued":
            return None
        queue = _QUEUES[job.lane]
        queue[:] = [qid for qid in queue if qid in _JOBS and _JOBS[qid].state == "queued"]
        try:
            return queue.index(job_id) + 1
        except ValueError:
            return None


@contextlib.contextmanager
def acquire_lane_slot(
    lane: JobLane,
    job_id: str,
    *,
    owner: str = "",
    owner_display: str = "",
    label: str = "",
):
    """Reserve an execution slot in *lane* for an inline/batch operation."""
    norm_lane = _normalize_lane(lane)
    with _CONDITION:
        while (
            job_id in _SLOT_HOLDERS[norm_lane]
            or _active_lane_count_locked(norm_lane, include_unwinding_cancelled=True) >= _lane_capacity(norm_lane)
        ):
            _CONDITION.wait()
        _SLOT_HOLDERS[norm_lane].add(job_id)
        _SLOT_META[norm_lane][job_id] = {
            "job_id": job_id,
            "lane": norm_lane,
            "owner": owner,
            "owner_display": owner_display or owner,
            "label": label or "Batch ingestion",
        }
    try:
        yield
    finally:
        with _CONDITION:
            _SLOT_HOLDERS[norm_lane].discard(job_id)
            _SLOT_META[norm_lane].pop(job_id, None)
            _dispatch_queued_locked(norm_lane)
            _CONDITION.notify_all()


def list_active_slots(owner: Optional[str] = None, lane: Optional[str] = None) -> list[dict]:
    """Return active lane slot holder metadata dicts, optionally filtered by owner and lane."""
    norm_lane = _normalize_lane(lane) if lane is not None else None
    with _CONDITION:
        lanes = (norm_lane,) if norm_lane is not None else ("pipeline", "readonly")
        result: list[dict] = []
        for ln in lanes:
            for jid in _SLOT_HOLDERS.get(ln, set()):
                meta = _SLOT_META.get(ln, {}).get(jid)
                if meta is None:
                    meta = {
                        "job_id": jid,
                        "lane": ln,
                        "owner": "",
                        "owner_display": "",
                        "label": "Batch ingestion",
                    }
                if owner is not None and meta.get("owner", "") != owner:
                    continue
                result.append(dict(meta))
        return result


def cancel_job(job_id: str, reason: str = "Cancelled by user") -> bool:
    """Cancel a queued, running, or active slot-holder job. Returns True if cancelled, False otherwise."""
    with _CONDITION:
        job = _JOBS.get(job_id)
        if job is None:
            if job_id in _SLOT_HOLDERS["pipeline"] or job_id in _SLOT_HOLDERS["readonly"]:
                pipeline_status.request_cancel(reason=reason, job_id=job_id)
                _CONDITION.notify_all()
                return True
            return False
        if job.state in ("done", "failed", "cancelled"):
            return False
        if job.state == "queued":
            queue = _QUEUES[job.lane]
            if job_id in queue:
                queue.remove(job_id)
            try:
                save_run(
                    job_id,
                    job.snapshot or {"stopped": reason},
                    label=job.label,
                    origin=job.origin,
                    metadata=job.metadata,
                    state="cancelled",
                    error=reason,
                    owner=job.owner,
                    owner_display=job.owner_display,
                )
            except Exception as save_err:
                logger.warning("Could not save cancelled queued run %s: %s", job_id, save_err)
            job.state = "cancelled"
            job.error = reason
            job.finished_at = _now()
            _CONDITION.notify_all()
            return True
        if job.state == "running":
            pipeline_status.request_cancel(reason=reason, job_id=job_id)
            job.state = "cancelled"
            job.error = reason
            _CONDITION.notify_all()
            return True
        return False


def remove_job(job_id: str) -> None:
    """Remove a job from the in-memory registry."""
    with _CONDITION:
        job = _JOBS.pop(job_id, None)
        if job is not None and job_id in _QUEUES[job.lane]:
            _QUEUES[job.lane].remove(job_id)
        _CONDITION.notify_all()


def start_job(
    job_id: str,
    label: str,
    runner: Callable,
    origin: str = "audit",
    metadata: Optional[dict] = None,
    clear_cancel: bool = False,
    lane: JobLane = "pipeline",
    queue: bool = False,
    owner: str = "",
    owner_display: str = "",
) -> Job:
    """Run *runner* in a daemon thread (or queue it fairly) under *job_id*.

    *runner* is called with no arguments, or with ``on_snapshot`` if it
    accepts one — a callable the runner may feed partial state to for the
    live view. It returns the final state dict, which is saved to disk on
    success. A job with the same id that is still running or queued is
    returned as-is (a re-submit attaches rather than restarts). When the
    target lane is at capacity:
      - If ``queue=False``, raises ``JobBusy``.
      - If ``queue=True``, enforces ``MAX_QUEUED_JOBS_PER_USER`` per owner
        in that lane (raising ``JobQueueLimitReached``) and queues the job
        for fair per-user round-robin dispatch.
    """
    norm_lane = _normalize_lane(lane)
    with _CONDITION:
        existing = _JOBS.get(job_id)
        if existing is not None and existing.state in ("running", "queued"):
            return existing

        existing_live = _IN_FLIGHT_THREADS.get(job_id)
        if existing_live is not None and not existing_live._thread_exited:
            raise JobBusy(existing_live)

        q_list = _QUEUES[norm_lane]
        q_list[:] = [qid for qid in q_list if qid in _JOBS and _JOBS[qid].state == "queued"]
        has_queued = bool(q_list)

        cap = _lane_capacity(norm_lane)
        can_admit_directly = (
            not has_queued
            and _active_lane_count_locked(norm_lane, include_unwinding_cancelled=queue) < cap
        )
        if can_admit_directly:
            job = Job(
                job_id,
                label,
                origin,
                metadata=metadata,
                lane=norm_lane,
                owner=owner,
                owner_display=owner_display,
                state="running",
                runner=runner,
            )
            _JOBS[job_id] = job
            if clear_cancel:
                # Clear any stale cancellation from an earlier run only after admission
                # succeeds so a JobBusy/limit refusal never un-cancels an active run.
                pipeline_status.clear_cancel_request(job_id=job_id)
            _spawn_job_thread_locked(job)
            return job

        if not queue:
            other = next(
                (j for j in _JOBS.values() if j.lane == norm_lane and j.state == "running"),
                None,
            )
            if other is None and has_queued:
                other = _JOBS.get(q_list[0])
            if other is None:
                in_flight_id = next(iter(_IN_FLIGHT_IDS.get(norm_lane, set())), None)
                if in_flight_id is not None:
                    other = _IN_FLIGHT_THREADS.get(in_flight_id) or _JOBS.get(in_flight_id)
            if other is None:
                holder_id = next(iter(_SLOT_HOLDERS[norm_lane]), "batch")
                smeta = _SLOT_META[norm_lane].get(holder_id, {})
                other = Job(
                    holder_id,
                    smeta.get("label") or "Batch ingestion",
                    "corpus",
                    lane=norm_lane,
                    owner=smeta.get("owner", ""),
                    owner_display=smeta.get("owner_display", ""),
                )
            raise JobBusy(other)

        limit = _max_queued_per_user()
        queued_for_owner = sum(
            1
            for qid in q_list
            if qid in _JOBS and _JOBS[qid].state == "queued" and _JOBS[qid].owner == owner
        )
        if queued_for_owner >= limit:
            raise JobQueueLimitReached(limit)

        job = Job(
            job_id,
            label,
            origin,
            metadata=metadata,
            lane=norm_lane,
            owner=owner,
            owner_display=owner_display,
            state="queued",
            runner=runner,
        )
        _JOBS[job_id] = job
        q_list.append(job_id)
        if clear_cancel:
            pipeline_status.clear_cancel_request(job_id=job_id)
        _dispatch_queued_locked(norm_lane)
        _CONDITION.notify_all()
        return job


def _call_runner(runner: Callable, job: Job):
    import inspect

    def on_snapshot(partial: dict) -> None:
        job.snapshot = dict(partial or {})

    try:
        params = inspect.signature(runner).parameters
    except (TypeError, ValueError):
        params = {}
    if "on_snapshot" in params:
        return runner(on_snapshot=on_snapshot)
    return runner()


# ─── On disk ─────────────────────────────────────────────────────────────────

def runs_dir() -> str:
    """Beside the seed audits, so one directory holds everything a run
    produced. Read at call time so a test can redirect it."""
    from research_assistant.shared.seed_audit import AUDIT_DIR
    return os.path.join(AUDIT_DIR, "runs")


def run_path(job_id: str) -> str:
    return os.path.join(runs_dir(), f"{job_id}.json")


def save_run(
    job_id: str,
    final: dict,
    label: str,
    origin: str,
    metadata: Optional[dict] = None,
    state: str = "done",
    error: Optional[str] = None,
    owner: str = "",
    owner_display: str = "",
) -> str:
    """The run's final state, JSON-safe: anything json can't take is stored
    as its str(), because losing one odd value must not lose the run."""
    os.makedirs(runs_dir(), exist_ok=True)
    record = {
        "job_id": job_id,
        "label": label,
        "origin": origin,
        "owner": owner,
        "owner_display": owner_display or owner,
        "state": state,
        "error": error,
        "metadata": metadata or {},
        "saved_at": _now(),
        "seed_name": os.path.basename(final.get("seed_path") or "") if isinstance(final, dict) else "",
        "final": final,
    }
    path = run_path(job_id)
    # atomic_write_json serialises with json.dump; make the payload safe first.
    safe = json.loads(json.dumps(record, default=str))
    atomic_write_json(path, safe)
    return path


def load_run(job_id: str) -> Optional[dict]:
    path = run_path(job_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:
        logger.warning("Unreadable run record %s: %s", path, exc)
        return None


def list_runs(
    limit: int = 20,
    states: Optional[tuple[str, ...]] = ("done",),
    origin: Optional[str] = None,
    owner: Optional[str] = None,
) -> list[dict]:
    """Newest first: what the "Recent runs" picker shows.

    Only finished runs by default: failed and cancelled runs are saved too (the UI
    reads them after a restart to say what happened), but they are not runs to open.
    states=None lists every state. A record saved before states existed counts as done.
    origin keeps one tab's runs, before the limit: every cite/verify job is saved as a
    run, so cutting first let 20 draft runs empty the auditor and idea pickers.
    owner filters to a single user's runs before the limit when provided."""
    directory = runs_dir()
    if not os.path.isdir(directory):
        return []
    entries = []
    for name in os.listdir(directory):
        if not name.endswith(".json"):
            continue
        path = os.path.join(directory, name)
        record = load_run(name[:-5])
        if not record:
            continue
        if states is not None and record.get("state", "done") not in states:
            continue
        if origin is not None and record.get("origin", "") != origin:
            continue
        if owner is not None and record.get("owner", "") != owner:
            continue
        entries.append({
            "job_id": record.get("job_id", name[:-5]),
            "label": record.get("label", ""),
            "origin": record.get("origin", ""),
            "owner": record.get("owner", ""),
            "owner_display": record.get("owner_display", ""),
            "seed_name": record.get("seed_name", ""),
            "saved_at": record.get("saved_at", ""),
            "mtime": os.path.getmtime(path),
            "path": path,
        })
    entries.sort(key=lambda e: e["mtime"], reverse=True)
    return entries[:limit]


def _reset_registry_for_tests() -> None:
    global _DISPATCH_SEQ
    with _CONDITION:
        _JOBS.clear()
        for q in _QUEUES.values():
            q.clear()
        _DISPATCH_SEQ = 0
        for owner_seq in _OWNER_LAST_SEQ.values():
            owner_seq.clear()
        for holders in _SLOT_HOLDERS.values():
            holders.clear()
        for meta in _SLOT_META.values():
            meta.clear()
        _IN_FLIGHT_THREADS.clear()
        for ids in _IN_FLIGHT_IDS.values():
            ids.clear()
        _CONDITION.notify_all()
