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
import shutil
import threading
import time
import traceback
from datetime import datetime
from typing import Callable, Literal, Optional

from research_assistant import config
from research_assistant.shared import pipeline_status
from research_assistant.shared.atomic import atomic_write_json
from research_assistant.shared.log import get_logger

logger = get_logger("run_jobs")

JobState = Literal["queued", "running", "timed_out", "done", "failed", "cancelled"]
JobLane = Literal["pipeline", "readonly"]
MAX_AUTO_RESUME_ATTEMPTS = 2
_RECONCILE_TLS = threading.local()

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
        initial_snapshot: Optional[dict] = None,
    ):
        self.job_id = job_id
        self.label = label
        self.origin = origin
        self.metadata = metadata or {}
        self.lane: JobLane = lane
        self.owner = owner
        self.owner_display = owner_display or owner
        self.state: JobState = state   # queued | running | timed_out | done | failed | cancelled
        now = _now()
        self.queued_at: str = now
        self.started_at: Optional[str] = now if state == "running" else None
        self.finished_at: Optional[str] = None
        self.result: Optional[dict] = None
        self.error: Optional[str] = None
        self.snapshot: dict = dict(initial_snapshot or {})  # latest partial pipeline state, for live view & resume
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

    try:
        save_run(
            job_id,
            dict(job.snapshot),
            label=label,
            origin=origin,
            metadata=job.metadata,
            state="running",
            owner=job.owner,
            owner_display=job.owner_display,
            lane=job.lane,
            instance_id=pipeline_status.PROCESS_INSTANCE_ID,
        )
    except Exception as pre_err:
        logger.warning("Could not write initial running checkpoint for %s: %s", job_id, pre_err)

    def _run():
        end_state: JobState = "failed"
        should_auto_resume = False
        with pipeline_status.job_status_context(job_id):
            try:
                if pipeline_status.is_timed_out_requested(job_id):
                    raise pipeline_status.PipelineTimeoutError(f"Run {job_id} timed out before execution")
                if pipeline_status.is_cancel_requested(job_id):
                    raise pipeline_status.PipelineCancelledError(f"Run {job_id} cancelled before execution")
                with pipeline_status.job_execution_heartbeat(job_id):
                    final = _call_runner(runner, job)
                with _CONDITION:
                    timed_out_flag = pipeline_status.is_timed_out_requested(job_id)
                    already_cancelled = (job.state == "cancelled") or pipeline_status.is_cancel_requested(job_id)
                    is_current = _JOBS.get(job_id) is job
                if timed_out_flag and job.state != "cancelled":
                    raise pipeline_status.PipelineTimeoutError(f"Run {job_id} timed out during execution")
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
                            lane=job.lane,
                        )
                    except Exception as exc:  # the run succeeded; only its record failed
                        logger.warning("Could not save run %s: %s", job_id, exc)
                with _CONDITION:
                    post_timed_out = pipeline_status.is_timed_out_requested(job_id)
                    post_cancelled = (job.state == "cancelled") or pipeline_status.is_cancel_requested(job_id)
                if post_timed_out and job.state != "cancelled":
                    raise pipeline_status.PipelineTimeoutError(f"Run {job_id} timed out during completion")
                if post_cancelled:
                    raise pipeline_status.PipelineCancelledError(f"Run {job_id} cancelled during completion")
                end_state = "done"
                if not job.result.get("stopped"):
                    cleanup_job_inputs(job_id)
            except BaseException as exc:  # noqa: BLE001 — a thread must never die silently
                with _CONDITION:
                    user_cancelled = job.state == "cancelled"
                    timed_out_now = (
                        not user_cancelled
                        and (pipeline_status.is_timeout(exc) or pipeline_status.is_timed_out_requested(job_id))
                    )
                    already_cancelled = (
                        user_cancelled
                        or pipeline_status.is_cancellation(exc)
                        or pipeline_status.is_cancel_requested(job_id)
                    )
                    is_current = _JOBS.get(job_id) is job
                interrupted_meta = None
                if timed_out_now:
                    end_state = "timed_out"
                    job.error = pipeline_status.format_exception_detail(exc)
                    try:
                        status_ledger = pipeline_status.get_status(job_id=job_id)
                        interrupted_meta = status_ledger.get("last_interrupted")
                    except Exception:
                        interrupted_meta = None
                    logger.warning("Run %s timed out; checkpoint saved for resume: %s", job_id, job.error)
                elif already_cancelled:
                    end_state = "cancelled"
                    job.error = job.error or pipeline_status.format_exception_detail(exc)
                else:
                    end_state = "failed"
                    job.error = pipeline_status.format_exception_detail(exc)
                    logger.error("Run %s failed: %s\n%s", job_id, job.error, traceback.format_exc())
                if is_current:
                    saved_payload = dict(job.snapshot) if job.snapshot else {"stopped": job.error}
                    try:
                        save_run(
                            job_id,
                            saved_payload,
                            label=label,
                            origin=origin,
                            metadata=job.metadata,
                            state=end_state,
                            error=job.error,
                            owner=job.owner,
                            owner_display=job.owner_display,
                            lane=job.lane,
                            interrupted=interrupted_meta,
                        )
                        if (
                            end_state == "timed_out"
                            and getattr(config, "AUTO_RESUME_TIMED_OUT", True)
                            and int((job.metadata or {}).get("auto_resume_count", 0) or 0) < MAX_AUTO_RESUME_ATTEMPTS
                        ):
                            should_auto_resume = True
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
                if should_auto_resume:
                    try:
                        resume_job(job_id, manual=False)
                    except Exception as res_err:
                        logger.warning("Auto-resume after timeout did not start for %s: %s", job_id, res_err)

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
    initial_snapshot: Optional[dict] = None,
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
                initial_snapshot=initial_snapshot,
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
            initial_snapshot=initial_snapshot,
        )
        _JOBS[job_id] = job
        q_list.append(job_id)
        if clear_cancel:
            pipeline_status.clear_cancel_request(job_id=job_id)
        try:
            save_run(
                job_id,
                dict(job.snapshot),
                label=label,
                origin=origin,
                metadata=job.metadata,
                state="queued",
                owner=owner,
                owner_display=owner_display,
                lane=norm_lane,
                instance_id=pipeline_status.PROCESS_INSTANCE_ID,
            )
        except Exception as q_err:
            logger.warning("Could not write queued checkpoint for %s: %s", job_id, q_err)
        _dispatch_queued_locked(norm_lane)
        _CONDITION.notify_all()
        return job


def _call_runner(runner: Callable, job: Job):
    import inspect

    def on_snapshot(partial: dict) -> None:
        snap = dict(partial or {})
        job.snapshot = snap
        with _CONDITION:
            still_running = _JOBS.get(job.job_id) is job and job.state == "running"
        if still_running:
            try:
                save_run(
                    job.job_id,
                    snap,
                    label=job.label,
                    origin=job.origin,
                    metadata=job.metadata,
                    state="running",
                    owner=job.owner,
                    owner_display=job.owner_display,
                    lane=job.lane,
                    instance_id=pipeline_status.PROCESS_INSTANCE_ID,
                )
            except Exception as snap_err:
                logger.debug("Snapshot checkpoint write failed for %s: %s", job.job_id, snap_err)

    try:
        params = inspect.signature(runner).parameters
    except (TypeError, ValueError):
        params = {}
    if "on_snapshot" in params:
        return runner(on_snapshot=on_snapshot)
    return runner()


# ─── On disk & Recovery ──────────────────────────────────────────────────────

def runs_dir() -> str:
    """Beside the seed audits, so one directory holds everything a run
    produced. Read at call time so a test can redirect it."""
    from research_assistant.shared.seed_audit import AUDIT_DIR
    return os.path.join(AUDIT_DIR, "runs")


def run_path(job_id: str) -> str:
    return os.path.join(runs_dir(), f"{job_id}.json")


def job_inputs_dir(job_id: str) -> str:
    """Persistent job-scoped directory for staged user uploads until the run completes."""
    return os.path.join(pipeline_status.get_job_status_dir(job_id), "inputs")


def stage_job_input_bytes(job_id: str, filename: str, raw_bytes: bytes) -> str:
    """Persist uploaded seed bytes inside DATA_DIR/jobs/<job_id>/inputs/ across container restarts."""
    inp_dir = job_inputs_dir(job_id)
    os.makedirs(inp_dir, exist_ok=True)
    safe_base = os.path.basename(filename or "seed_upload.pdf").strip().replace(" ", "_") or "seed_upload.pdf"
    if not safe_base.lower().endswith(".pdf"):
        safe_base += ".pdf"
    dest = os.path.join(inp_dir, safe_base)
    from research_assistant.shared.atomic import atomic_write

    with atomic_write(dest, binary=True) as fh:
        fh.write(raw_bytes)
    return dest


def cleanup_job_inputs(job_id: str) -> None:
    """Delete staged input copies for *job_id* once the run finishes cleanly or is dismissed."""
    inp_dir = job_inputs_dir(job_id)
    if os.path.isdir(inp_dir):
        shutil.rmtree(inp_dir, ignore_errors=True)


def sweep_orphan_part_files() -> int:
    """Remove incomplete '.*.part' download files and orphan '.part.*' tempfiles left by a killed process."""
    removed = 0
    candidate_dirs = [
        getattr(config, "PULLED_PDFS_DIR", ""),
        getattr(config, "RAW_DIR", ""),
    ]
    try:
        from research_assistant.shared import seed_audit as _sa
        candidate_dirs.extend([getattr(_sa, "AUDIT_DIR", ""), runs_dir()])
    except Exception:
        pass
    has_live_jobs = bool(list_active_jobs())
    now_ts = time.time()
    for target_dir in candidate_dirs:
        if not target_dir or not os.path.isdir(target_dir):
            continue
        try:
            names = list(os.listdir(target_dir))
        except OSError:
            continue
        for fname in names:
            is_dl_part = fname.startswith(".") and fname.endswith(".part")
            is_atomic_part = ".part." in fname
            if not (is_dl_part or is_atomic_part):
                continue
            fpath = os.path.join(target_dir, fname)
            try:
                if not os.path.isfile(fpath):
                    continue
                if has_live_jobs and (now_ts - os.path.getmtime(fpath)) < 60.0:
                    continue
                os.unlink(fpath)
                removed += 1
            except OSError:
                pass
    return removed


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
    lane: str = "pipeline",
    instance_id: Optional[str] = None,
    interrupted: Optional[dict] = None,
    dismissed: bool = False,
) -> str:
    """The run's state on disk, JSON-safe: anything json can't take is stored
    as its str(), because losing one odd value must not lose the run."""
    os.makedirs(runs_dir(), exist_ok=True)
    record = {
        "job_id": job_id,
        "label": label,
        "origin": origin,
        "lane": lane if lane in ("pipeline", "readonly") else "pipeline",
        "owner": owner,
        "owner_display": owner_display or owner,
        "state": state,
        "error": error,
        "instance_id": instance_id,
        "interrupted": interrupted,
        "dismissed": bool(dismissed),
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


def _load_run_raw(job_id: str) -> Optional[dict]:
    path = run_path(job_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("Unreadable run record %s: %s", path, exc)
        return None


def _is_job_live_in_memory(job_id: str) -> bool:
    with _CONDITION:
        mem_job = _JOBS.get(job_id)
        if mem_job is not None and mem_job.state in ("running", "queued"):
            return True
        live_thr = _IN_FLIGHT_THREADS.get(job_id)
        if live_thr is not None and not live_thr._thread_exited:
            return True
    return False


def _reconcile_single_record(job_id: str, record: dict) -> tuple[dict, bool]:
    """If *record* claims to be running/queued on disk while no live worker owns it, mark timed_out."""
    rec_state = record.get("state", "done")
    if rec_state not in ("running", "queued"):
        return record, False
    if _is_job_live_in_memory(job_id):
        return record, False

    rec_inst = record.get("instance_id")
    status_ledger = pipeline_status.get_status(job_id=job_id)
    # If another OS process (e.g. CLI orchestrate.py) actively owns this status ledger, leave it running.
    if (
        rec_inst
        and rec_inst != pipeline_status.PROCESS_INSTANCE_ID
        and status_ledger.get("active", False)
        and status_ledger.get("instance_id") == rec_inst
    ):
        return record, False

    interrupted = status_ledger.get("last_interrupted")
    if not interrupted:
        global_ledger = pipeline_status.get_status()
        if global_ledger.get("current_job_id") == job_id and global_ledger.get("last_interrupted"):
            interrupted = global_ledger.get("last_interrupted")
    if not interrupted:
        final_snap = record.get("final") if isinstance(record.get("final"), dict) else {}
        last_node = final_snap.get("_last_node") or "discover"
        step_n, step_lbl = pipeline_status.STAGE_METADATA.get(str(last_node), (1, "Pipeline"))
        interrupted = {
            "job_id": job_id,
            "stage": str(last_node),
            "stage_label": step_lbl,
            "current_step": step_n,
            "total_steps": 5,
            "item_current": status_ledger.get("item_current", 0),
            "item_total": status_ledger.get("item_total", 0),
            "current_item_name": status_ledger.get("current_item_name", ""),
            "timed_out_at": _now(),
            "reason": "server_restart" if rec_inst and rec_inst != pipeline_status.PROCESS_INSTANCE_ID else "stale_process",
        }

    updated = dict(record)
    updated["state"] = "timed_out"
    updated["error"] = record.get("error") or "Previous run timed out (no active process)"
    updated["interrupted"] = interrupted
    updated["instance_id"] = None
    updated["saved_at"] = _now()
    try:
        safe = json.loads(json.dumps(updated, default=str))
        atomic_write_json(run_path(job_id), safe)
    except Exception as exc:
        logger.warning("Failed persisting timed_out transition for %s: %s", job_id, exc)
    return updated, True


def load_run(job_id: str) -> Optional[dict]:
    record = _load_run_raw(job_id)
    if not record:
        return None
    if record.get("state") in ("running", "queued"):
        record, _ = _reconcile_single_record(job_id, record)
    return record


def _resolve_seed_path_safe(seed_path: Optional[str]) -> Optional[str]:
    if not seed_path:
        return None
    if os.path.isfile(seed_path):
        return seed_path
    try:
        import orchestrate
        resolved = orchestrate.resolve_seed_pdf_path(seed_path)
        if resolved and os.path.isfile(resolved):
            return resolved
    except Exception:
        pass
    return None


def can_rehydrate_job(record: Optional[dict]) -> bool:
    """Return True if *record* contains durable inputs sufficient to rebuild and run its worker."""
    if not isinstance(record, dict) or record.get("dismissed"):
        return False
    origin = record.get("origin") or "audit"
    meta = record.get("metadata") or {}
    final_snap = record.get("final") if isinstance(record.get("final"), dict) else {}

    if origin == "draft":
        kind = meta.get("kind")
        draft_path = meta.get("draft_path") or final_snap.get("written")
        return bool(kind in ("cite", "verify") and draft_path and os.path.isfile(draft_path))

    if meta.get("audit_only"):
        seed_p = meta.get("seed_file_path") or final_snap.get("seed_path")
        return bool(_resolve_seed_path_safe(seed_p))

    inputs = meta.get("inputs")
    if not isinstance(inputs, dict) or not inputs:
        return False
    seed_file = inputs.get("seed_file") or meta.get("seed_file_path") or final_snap.get("seed_path")
    if seed_file and _resolve_seed_path_safe(seed_file):
        return True
    if (inputs.get("query") or "").strip() or (inputs.get("seed_url") or "").strip():
        return True
    return False


def build_resumed_runner(record: dict, *, force: bool = False) -> Optional[Callable]:
    """Reconstruct a headless job runner callable from an on-disk run record."""
    if not can_rehydrate_job(record):
        return None
    job_id = record.get("job_id") or "run"
    label = record.get("label") or job_id
    origin = record.get("origin") or "audit"
    meta = record.get("metadata") or {}
    final_snap = record.get("final") if isinstance(record.get("final"), dict) else {}

    if origin == "draft":
        kind = meta.get("kind")
        draft_path = meta.get("draft_path") or final_snap.get("written")
        if kind == "cite":
            from research_assistant.shared.draft_input import sidecar_path

            out_path = meta.get("out_path") or sidecar_path(draft_path, "_cited.txt")

            def _draft_cite_runner():
                from research_assistant.agents import agent5_batch_citer

                pipeline_status.set_status(
                    active=True,
                    stage="respond",
                    stage_label="Cite draft sentences",
                    current_step=1,
                    total_steps=1,
                    item_unit="sentences",
                    substage="Resuming draft citation" if not force else "Scanning draft sentences",
                    detail="Grounding draft sentences against shared library…",
                    workflow_steps=[
                        {"key": "respond", "step": 1, "label": "Cite draft sentences", "state": "active", "summary": ""}
                    ],
                    reset_log=bool(force),
                )
                pipeline_status.add_event(
                    "⏩ Resuming draft citation from checkpoint"
                    if not force
                    else "🚀 Restarting draft citation run"
                )
                try:
                    try:
                        written = agent5_batch_citer.run_batch_citer(
                            draft_path, out_path, resume=not force
                        )
                    except TypeError:
                        written = agent5_batch_citer.run_batch_citer(draft_path, out_path)
                    if written and not pipeline_status.is_cancel_requested(job_id):
                        pipeline_status.add_event("✅ Draft citing complete")
                        pipeline_status.complete_workflow_step("respond", summary="Draft cited")
                    return {"written": written}
                finally:
                    if not pipeline_status.is_cancel_requested(job_id):
                        pipeline_status.set_status(
                            active=False, stage="idle", stage_label="Idle", detail="Draft citing complete"
                        )

            return _draft_cite_runner

        def _draft_verify_runner():
            from research_assistant.agents.agent8_verifier import verify_draft

            pipeline_status.set_status(
                active=True,
                stage="respond",
                stage_label="Verify draft citations",
                current_step=1,
                total_steps=1,
                item_unit="citations",
                substage="Resuming citation verification" if not force else "Extracting cited claims",
                detail="Verifying inserted citations against primary passages…",
                workflow_steps=[
                    {"key": "respond", "step": 1, "label": "Verify draft citations", "state": "active", "summary": ""}
                ],
                reset_log=bool(force),
            )
            pipeline_status.add_event(
                "⏩ Resuming draft citation verification from checkpoint"
                if not force
                else "🚀 Restarting draft citation verification"
            )
            try:
                try:
                    ver_rep = verify_draft(draft_path, resume=not force)
                except TypeError:
                    ver_rep = verify_draft(draft_path)
                if not pipeline_status.is_cancel_requested(job_id):
                    pipeline_status.add_event("✅ Draft citation verification complete")
                    pipeline_status.complete_workflow_step("respond", summary="Verification complete")
                return {"verification": ver_rep, "written": draft_path}
            finally:
                if not pipeline_status.is_cancel_requested(job_id):
                    pipeline_status.set_status(
                        active=False, stage="idle", stage_label="Idle", detail="Draft verification complete"
                    )

        return _draft_verify_runner

    if meta.get("audit_only"):
        raw_seed = meta.get("seed_file_path") or final_snap.get("seed_path")
        resolved_seed = _resolve_seed_path_safe(raw_seed) or raw_seed

        def _audit_only_runner():
            from research_assistant.shared import seed_audit

            if force:
                seed_audit.clear_partial_seed_audit(resolved_seed)
            short_lbl = pipeline_status.short_text(label, 55)
            pipeline_status.set_status(
                active=True,
                stage="respond",
                stage_label="Verify in-text citations",
                current_step=1,
                total_steps=1,
                item_unit="citations",
                substage="Resuming citation verification" if not force else "Extracting & matching in-text citations",
                detail=f"Resuming citation audit for: {short_lbl}" if not force else f"Auditing citations for: {short_lbl}",
                workflow_steps=[
                    {"key": "respond", "step": 1, "label": "Verify in-text citations", "state": "active", "summary": ""}
                ],
                reset_log=bool(force),
            )
            pipeline_status.add_event(
                f"⏩ Resuming citation audit from checkpoint: {short_lbl}"
                if not force
                else f"🔍 Auditing citations: {short_lbl}"
            )
            try:
                audit = seed_audit.audit_seed_citations(
                    resolved_seed,
                    force=force,
                    skip_if_cached=False,
                )
                if pipeline_status.is_timed_out_requested(job_id):
                    raise pipeline_status.PipelineTimeoutError("Citation audit timed out")
                if pipeline_status.is_cancel_requested(job_id):
                    raise pipeline_status.PipelineCancelledError("Citation audit cancelled")
                pipeline_status.add_event("✅ Seed citation audit complete")
                pipeline_status.complete_workflow_step("respond", summary="Citation audit complete")
                res = dict(final_snap)
                res.update({
                    "seed_path": resolved_seed,
                    "seed_label": label,
                    "citation_audit": audit,
                    "audit_only": True,
                })
                res.pop("stopped", None)
                return res
            finally:
                if not pipeline_status.is_cancel_requested(job_id):
                    pipeline_status.set_status(
                        active=False, stage="idle", stage_label="Idle", detail="Audit complete"
                    )

        return _audit_only_runner

    raw_inputs = dict(meta.get("inputs") or {})
    raw_inputs["force"] = bool(force)
    if raw_inputs.get("seed_file"):
        resolved_sf = _resolve_seed_path_safe(raw_inputs["seed_file"])
        if resolved_sf:
            raw_inputs["seed_file"] = resolved_sf
    elif meta.get("seed_file_path"):
        resolved_sf = _resolve_seed_path_safe(meta["seed_file_path"])
        if resolved_sf:
            raw_inputs["seed_file"] = resolved_sf

    resume_state = None if force else dict(final_snap)
    cfg = {"configurable": {"thread_id": job_id}}

    def _pipeline_runner(on_snapshot):
        import orchestrate

        if force and raw_inputs.get("seed_file"):
            try:
                from research_assistant.shared import seed_audit
                seed_audit.clear_partial_seed_audit(raw_inputs["seed_file"])
            except Exception:
                pass
        return orchestrate.execute_pipeline_run(
            raw_inputs,
            cfg,
            label,
            resume_state=resume_state,
            on_snapshot=on_snapshot,
        )

    return _pipeline_runner


def resume_job(
    job_id: str,
    *,
    manual: bool = True,
    force: bool = False,
) -> Optional[Job]:
    """Resume a timed-out or interrupted job cleanly from its last saved checkpoint."""
    existing = get_job(job_id)
    if existing is not None and existing.state in ("running", "queued"):
        return existing

    record = load_run(job_id)
    if not record:
        return None
    if force:
        record = dict(record)
        record["dismissed"] = False
    elif record.get("dismissed") and not manual:
        return None

    runner = build_resumed_runner(record, force=force)
    if runner is None:
        return None

    meta = dict(record.get("metadata") or {})
    if manual:
        meta["auto_resume_count"] = 0
    else:
        prev_cnt = int(meta.get("auto_resume_count", 0) or 0)
        if prev_cnt >= MAX_AUTO_RESUME_ATTEMPTS:
            return None
        meta["auto_resume_count"] = prev_cnt + 1
    meta["resumed_at"] = _now()

    raw_lane = record.get("lane") or ("readonly" if record.get("origin") == "draft" else "pipeline")
    lane: JobLane = "readonly" if raw_lane == "readonly" else "pipeline"
    owner = record.get("owner") or ""
    owner_display = record.get("owner_display") or owner
    label = record.get("label") or job_id
    origin = record.get("origin") or "audit"
    init_snap = {} if force else (dict(record.get("final") or {}) if isinstance(record.get("final"), dict) else {})
    init_snap.pop("stopped", None)

    return start_job(
        job_id,
        label,
        runner,
        origin=origin,
        metadata=meta,
        clear_cancel=True,
        lane=lane,
        queue=True,
        owner=owner,
        owner_display=owner_display,
        initial_snapshot=init_snap,
    )


def dismiss_run(job_id: str) -> bool:
    """Dismiss a timed-out/interrupted run record and clean up its staged upload inputs."""
    record = _load_run_raw(job_id)
    cleanup_job_inputs(job_id)
    remove_job(job_id)
    if not record:
        return False
    record["dismissed"] = True
    if record.get("state") in ("running", "queued"):
        record["state"] = "cancelled"
    record["saved_at"] = _now()
    try:
        safe = json.loads(json.dumps(record, default=str))
        atomic_write_json(run_path(job_id), safe)
        return True
    except Exception as exc:
        logger.warning("Could not mark run %s dismissed: %s", job_id, exc)
        return False


def reconcile_stale_runs(auto_resume: Optional[bool] = None) -> list[str]:
    """Transition orphaned on-disk running/queued jobs to 'timed_out' and optionally auto-resume them."""
    if getattr(_RECONCILE_TLS, "active", False):
        return []
    _RECONCILE_TLS.active = True
    try:
        directory = runs_dir()
        if not os.path.isdir(directory):
            return []
        eff_auto = getattr(config, "AUTO_RESUME_TIMED_OUT", True) if auto_resume is None else bool(auto_resume)
        transitioned: list[str] = []
        candidates_to_resume: list[tuple[float, str]] = []

        for name in os.listdir(directory):
            if not name.endswith(".json"):
                continue
            jid = name[:-5]
            path = os.path.join(directory, name)
            raw = _load_run_raw(jid)
            if not raw:
                continue
            rec, changed = _reconcile_single_record(jid, raw)
            if changed:
                transitioned.append(jid)
            if (
                eff_auto
                and rec.get("state") == "timed_out"
                and not rec.get("dismissed")
                and not _is_job_live_in_memory(jid)
                and int((rec.get("metadata") or {}).get("auto_resume_count", 0) or 0) < MAX_AUTO_RESUME_ATTEMPTS
                and can_rehydrate_job(rec)
            ):
                try:
                    mtime = os.path.getmtime(path)
                except OSError:
                    mtime = 0.0
                candidates_to_resume.append((mtime, jid))

        if transitioned and lane_active_count("pipeline") == 0:
            sweep_orphan_part_files()

        if eff_auto and candidates_to_resume:
            # Oldest interrupted job first so fair-queue order is preserved on boot.
            candidates_to_resume.sort(key=lambda pair: pair[0])
            for _mtime, jid in candidates_to_resume:
                try:
                    resumed = resume_job(jid, manual=False, force=False)
                    if resumed is not None:
                        logger.info("Automatically resumed timed-out job %s (%s)", jid, resumed.label)
                except (JobBusy, JobQueueLimitReached) as cap_exc:
                    logger.info("Deferred auto-resume for %s (%s)", jid, cap_exc)
                except Exception as exc:
                    logger.warning("Failed auto-resuming timed-out job %s: %s", jid, exc)

        return transitioned
    finally:
        _RECONCILE_TLS.active = False


def list_resumable_runs(
    limit: int = 10,
    origin: Optional[str] = None,
    owner: Optional[str] = None,
    include_failed: bool = False,
) -> list[dict]:
    """Return undismissed timed-out (and optionally failed/cancelled) runs eligible for resume."""
    reconcile_stale_runs(auto_resume=False)
    target_states = ("timed_out", "failed", "cancelled") if include_failed else ("timed_out",)
    directory = runs_dir()
    if not os.path.isdir(directory):
        return []
    entries: list[dict] = []
    for name in os.listdir(directory):
        if not name.endswith(".json"):
            continue
        jid = name[:-5]
        if _is_job_live_in_memory(jid):
            continue
        path = os.path.join(directory, name)
        record = _load_run_raw(jid)
        if not record or record.get("dismissed"):
            continue
        rec_state = record.get("state", "done")
        if rec_state not in target_states:
            continue
        if origin is not None and record.get("origin", "") != origin:
            continue
        if owner is not None and (record.get("owner", "") or "local") != (owner or "local"):
            continue
        if not can_rehydrate_job(record):
            continue
        entries.append({
            "job_id": record.get("job_id", jid),
            "label": record.get("label", ""),
            "origin": record.get("origin", ""),
            "lane": record.get("lane", "pipeline"),
            "owner": record.get("owner", ""),
            "owner_display": record.get("owner_display", ""),
            "state": rec_state,
            "error": record.get("error", ""),
            "interrupted": record.get("interrupted"),
            "seed_name": record.get("seed_name", ""),
            "saved_at": record.get("saved_at", ""),
            "mtime": os.path.getmtime(path),
            "path": path,
        })
    entries.sort(key=lambda e: e["mtime"], reverse=True)
    return entries[:limit]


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


_RECONCILED_INSTANCE_ID: Optional[str] = None
_ENABLE_UI_DISCOVERY_IN_TESTS: bool = False


def ensure_startup_reconciled(*, auto_resume: Optional[bool] = None) -> list[str]:
    """Run stale-run reconciliation once for the current server process incarnation."""
    global _RECONCILED_INSTANCE_ID
    curr_inst = pipeline_status.PROCESS_INSTANCE_ID
    if _RECONCILED_INSTANCE_ID == curr_inst:
        return []
    _RECONCILED_INSTANCE_ID = curr_inst
    return reconcile_stale_runs(auto_resume=auto_resume)


def _reset_registry_for_tests() -> None:
    global _DISPATCH_SEQ, _RECONCILED_INSTANCE_ID
    with _CONDITION:
        _RECONCILED_INSTANCE_ID = None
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
