"""Tests for multi-lane fair round-robin scheduler, owner-scoped history,
isolated per-job progress/cancellation, and batch slot locking.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from research_assistant import config
from research_assistant.shared import pipeline_status, run_jobs
import research_assistant.shared.seed_audit as sa
from tests.app_harness import HAVE_STREAMLIT


def _run_app_test(at):
    """Run an AppTest with clean singleton DG form state and restore sys.modules['__main__']."""
    try:
        from streamlit.delta_generator_singletons import context_dg_stack, get_dg_singleton_instance

        inst = get_dg_singleton_instance()
        for dg in (getattr(inst, "main_dg", None), getattr(inst, "sidebar_dg", None), getattr(inst, "event_dg", None)):
            if dg is not None and hasattr(dg, "_form_data"):
                dg._form_data = None
        context_dg_stack.set((inst.main_dg,))
    except Exception:
        pass
    main = sys.modules["__main__"]
    try:
        at.run()
    finally:
        sys.modules["__main__"] = main
    return at


def _wait_state(job: run_jobs.Job, targets: tuple[str, ...], timeout: float = 5.0) -> run_jobs.Job:
    deadline = time.time() + timeout
    while job.state not in targets and time.time() < deadline:
        time.sleep(0.01)
    return job


class _QueueTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.global_status = os.path.join(self.tmp.name, "pipeline_status.json")
        self.audit_dir = os.path.join(self.tmp.name, "audits")
        os.makedirs(self.audit_dir, exist_ok=True)

        p_audit = patch.object(sa, "AUDIT_DIR", self.audit_dir)
        p_data = patch.object(config, "DATA_DIR", self.tmp.name)
        p_path = patch.object(config, "PIPELINE_STATUS_PATH", self.global_status, create=True)
        p_pl = patch.object(config, "MAX_CONCURRENT_PIPELINES", 2)
        p_ro = patch.object(config, "MAX_CONCURRENT_READONLY_JOBS", 5)
        p_ql = patch.object(config, "MAX_QUEUED_JOBS_PER_USER", 3)

        for p in (p_audit, p_data, p_path, p_pl, p_ro, p_ql):
            p.start()
            self.addCleanup(p.stop)

        pipeline_status.set_status_path(None)
        self.addCleanup(pipeline_status.set_status_path, None)
        pipeline_status._local.current_job_id = None
        run_jobs._reset_registry_for_tests()
        self.addCleanup(run_jobs._reset_registry_for_tests)


class TestPipelineConcurrencyAndReadonlyLane(_QueueTestBase):
    def test_pipeline_lane_runs_two_concurrently_and_queues_third(self):
        barrier = threading.Barrier(2, timeout=5)
        release = threading.Event()
        self.addCleanup(release.set)
        lock = threading.Lock()
        active_now = 0
        max_seen = 0

        def make_runner(wait_barrier: bool):
            def _runner():
                nonlocal active_now, max_seen
                with lock:
                    active_now += 1
                    max_seen = max(max_seen, active_now)
                try:
                    if wait_barrier:
                        barrier.wait()
                    release.wait(5)
                    return {"ok": True}
                finally:
                    with lock:
                        active_now -= 1

            return _runner

        j_alice = run_jobs.start_job(
            "pl-alice", "Alice paper", make_runner(True),
            origin="audit", lane="pipeline", queue=True, owner="alice", owner_display="Alice",
        )
        j_bob = run_jobs.start_job(
            "pl-bob", "Bob paper", make_runner(True),
            origin="audit", lane="pipeline", queue=True, owner="bob", owner_display="Bob",
        )
        # Wait until both pipeline runners are inside the barrier
        deadline = time.time() + 5
        while max_seen < 2 and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(max_seen, 2)

        # queue=False refuses while 2 pipeline slots are occupied
        with self.assertRaises(run_jobs.JobBusy):
            run_jobs.start_job(
                "pl-refused", "Refused", lambda: {},
                origin="audit", lane="pipeline", queue=False, owner="dave",
            )

        # 3rd queued job stays queued at position 1
        j_carol = run_jobs.start_job(
            "pl-carol", "Carol paper", make_runner(False),
            origin="audit", lane="pipeline", queue=True, owner="carol", owner_display="Carol",
        )
        self.assertEqual(j_carol.state, "queued")
        self.assertEqual(run_jobs.queue_position(j_carol.job_id), 1)

        release.set()
        for j in (j_alice, j_bob, j_carol):
            _wait_state(j, ("done", "failed", "cancelled"))
            self.assertEqual(j.state, "done")
        self.assertEqual(max_seen, 2)

    def test_readonly_lane_runs_five_concurrently_while_pipeline_lane_is_full(self):
        pl_gate = threading.Event()
        self.addCleanup(pl_gate.set)
        pl_1 = run_jobs.start_job(
            "pl-1", "PL 1", lambda: (pl_gate.wait(5), {})[1],
            origin="audit", lane="pipeline", queue=True, owner="alice",
        )
        pl_2 = run_jobs.start_job(
            "pl-2", "PL 2", lambda: (pl_gate.wait(5), {})[1],
            origin="audit", lane="pipeline", queue=True, owner="bob",
        )
        self.assertEqual(pl_1.state, "running")
        self.assertEqual(pl_2.state, "running")

        ro_barrier = threading.Barrier(5, timeout=5)
        ro_hold = threading.Event()
        self.addCleanup(ro_hold.set)
        lock = threading.Lock()
        ro_active = 0
        ro_max = 0

        def ro_runner():
            nonlocal ro_active, ro_max
            with lock:
                ro_active += 1
                ro_max = max(ro_max, ro_active)
            try:
                ro_barrier.wait()
                ro_hold.wait(5)
                return {"ro": True}
            finally:
                with lock:
                    ro_active -= 1

        ro_jobs = [
            run_jobs.start_job(
                f"ro-{i}", f"Draft {i}", ro_runner,
                origin="draft", lane="readonly", queue=True, owner=f"user{i}",
            )
            for i in range(5)
        ]
        deadline = time.time() + 5
        while ro_max < 5 and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(ro_max, 5)

        # 6th readonly job queues while all 5 slots are active and pipeline lane stays full
        ro_6 = run_jobs.start_job(
            "ro-6", "Draft 6", lambda: {"ro": 6},
            origin="draft", lane="readonly", queue=True, owner="user5",
        )
        self.assertEqual(ro_6.state, "queued")
        self.assertEqual(pl_1.state, "running")
        self.assertEqual(pl_2.state, "running")

        ro_hold.set()
        for j in ro_jobs + [ro_6]:
            _wait_state(j, ("done", "failed", "cancelled"))
            self.assertEqual(j.state, "done")

        pl_gate.set()
        _wait_state(pl_1, ("done",))
        _wait_state(pl_2, ("done",))


class TestFairRoundRobinAndQueueLimits(_QueueTestBase):
    def test_fair_round_robin_prefers_idle_owner_over_running_owners_backlog(self):
        alice_gate = threading.Event()
        bob_gate = threading.Event()
        self.addCleanup(alice_gate.set)
        self.addCleanup(bob_gate.set)

        j_alice = run_jobs.start_job(
            "a0", "Alice 0", lambda: (alice_gate.wait(5), {})[1],
            origin="audit", lane="pipeline", queue=True, owner="alice",
        )
        j_bob = run_jobs.start_job(
            "b0", "Bob 0", lambda: (bob_gate.wait(5), {})[1],
            origin="audit", lane="pipeline", queue=True, owner="bob",
        )

        started_order: list[str] = []
        order_lock = threading.Lock()

        def make_queued(name: str):
            def _run():
                with order_lock:
                    started_order.append(name)
                return {"name": name}

            return _run

        j_a1 = run_jobs.start_job("a1", "Alice 1", make_queued("a1"), lane="pipeline", queue=True, owner="alice")
        j_a2 = run_jobs.start_job("a2", "Alice 2", make_queued("a2"), lane="pipeline", queue=True, owner="alice")
        j_c1 = run_jobs.start_job("c1", "Carol 1", make_queued("c1"), lane="pipeline", queue=True, owner="carol")
        self.assertEqual((j_a1.state, j_a2.state, j_c1.state), ("queued", "queued", "queued"))

        # Release Bob while Alice is still running -> Carol (0 running in lane) must start before Alice's backlog
        bob_gate.set()
        _wait_state(j_bob, ("done",))
        _wait_state(j_c1, ("done",))
        self.assertEqual(started_order[0], "c1")

        alice_gate.set()
        for j in (j_alice, j_a1, j_a2):
            _wait_state(j, ("done",))
        self.assertEqual(started_order, ["c1", "a1", "a2"])

    def test_fair_round_robin_alternates_between_queued_users(self):
        with patch.object(config, "MAX_CONCURRENT_PIPELINES", 1):
            dave_gate = threading.Event()
            self.addCleanup(dave_gate.set)
            j_dave = run_jobs.start_job(
                "d0", "Dave 0", lambda: (dave_gate.wait(5), {})[1],
                lane="pipeline", queue=True, owner="dave",
            )

            started_order: list[str] = []
            gates: dict[str, threading.Event] = {k: threading.Event() for k in ("a1", "a2", "b1", "b2")}
            for ev in gates.values():
                self.addCleanup(ev.set)

            def make_stepped(name: str):
                def _run():
                    started_order.append(name)
                    gates[name].wait(5)
                    return {"name": name}

                return _run

            j_a1 = run_jobs.start_job("qa1", "A1", make_stepped("a1"), lane="pipeline", queue=True, owner="alice")
            j_a2 = run_jobs.start_job("qa2", "A2", make_stepped("a2"), lane="pipeline", queue=True, owner="alice")
            j_b1 = run_jobs.start_job("qb1", "B1", make_stepped("b1"), lane="pipeline", queue=True, owner="bob")
            j_b2 = run_jobs.start_job("qb2", "B2", make_stepped("b2"), lane="pipeline", queue=True, owner="bob")

            dave_gate.set()
            _wait_state(j_dave, ("done",))
            for key, job in (("a1", j_a1), ("b1", j_b1), ("a2", j_a2), ("b2", j_b2)):
                _wait_state(job, ("running", "done"))
                gates[key].set()
                _wait_state(job, ("done",))
            self.assertEqual(started_order, ["a1", "b1", "a2", "b2"])

    def test_fair_round_robin_three_or_more_users_no_starvation(self):
        with patch.object(config, "MAX_CONCURRENT_PIPELINES", 1):
            alice_gate = threading.Event()
            self.addCleanup(alice_gate.set)
            j_alice = run_jobs.start_job(
                "a0-3u", "Alice 0", lambda: (alice_gate.wait(5), {})[1],
                lane="pipeline", queue=True, owner="alice",
            )

            started_order: list[str] = []
            keys = ("c1", "c2", "c3", "d1", "d2", "d3", "e1")
            gates: dict[str, threading.Event] = {k: threading.Event() for k in keys}
            for ev in gates.values():
                self.addCleanup(ev.set)

            def make_stepped(name: str):
                def _run():
                    started_order.append(name)
                    gates[name].wait(5)
                    return {"name": name}

                return _run

            jobs = {
                "c1": run_jobs.start_job("3u-c1", "C1", make_stepped("c1"), lane="pipeline", queue=True, owner="carol"),
                "c2": run_jobs.start_job("3u-c2", "C2", make_stepped("c2"), lane="pipeline", queue=True, owner="carol"),
                "c3": run_jobs.start_job("3u-c3", "C3", make_stepped("c3"), lane="pipeline", queue=True, owner="carol"),
                "d1": run_jobs.start_job("3u-d1", "D1", make_stepped("d1"), lane="pipeline", queue=True, owner="dave"),
                "d2": run_jobs.start_job("3u-d2", "D2", make_stepped("d2"), lane="pipeline", queue=True, owner="dave"),
                "d3": run_jobs.start_job("3u-d3", "D3", make_stepped("d3"), lane="pipeline", queue=True, owner="dave"),
                "e1": run_jobs.start_job("3u-e1", "E1", make_stepped("e1"), lane="pipeline", queue=True, owner="eve"),
            }

            alice_gate.set()
            _wait_state(j_alice, ("done",))
            expected_order = ["c1", "d1", "e1", "c2", "d2", "c3", "d3"]
            for k in expected_order:
                _wait_state(jobs[k], ("running", "done"))
                gates[k].set()
                _wait_state(jobs[k], ("done",))
            self.assertEqual(started_order, expected_order)

    def test_fair_round_robin_accounts_for_slot_holder_owner(self):
        slot_entered = threading.Event()
        slot_release = threading.Event()
        self.addCleanup(slot_release.set)

        def hold_slot():
            with run_jobs.acquire_lane_slot("pipeline", "batch-eve-1", owner="eve", owner_display="Eve"):
                slot_entered.set()
                slot_release.wait(5)

        t_slot = threading.Thread(target=hold_slot, daemon=True)
        t_slot.start()
        self.assertTrue(slot_entered.wait(3))

        bob_gate = threading.Event()
        self.addCleanup(bob_gate.set)
        j_bob = run_jobs.start_job(
            "slot-bob", "Bob", lambda: (bob_gate.wait(5), {})[1],
            lane="pipeline", queue=True, owner="bob",
        )
        started: list[str] = []
        j_eve_q = run_jobs.start_job(
            "slot-eve-q", "Eve Q", lambda: (started.append("eve"), {})[1],
            lane="pipeline", queue=True, owner="eve",
        )
        j_carol_q = run_jobs.start_job(
            "slot-carol-q", "Carol Q", lambda: (started.append("carol"), {})[1],
            lane="pipeline", queue=True, owner="carol",
        )
        self.assertEqual((j_eve_q.state, j_carol_q.state), ("queued", "queued"))

        bob_gate.set()
        _wait_state(j_bob, ("done",))
        _wait_state(j_carol_q, ("done",))
        self.assertEqual(started[0], "carol")

        slot_release.set()
        t_slot.join(timeout=5)
        _wait_state(j_eve_q, ("done",))
        self.assertEqual(started, ["carol", "eve"])

    def test_queue_limit_reached_three_per_user_isolated_across_users_and_lanes(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        run_jobs.start_job("run1", "R1", lambda: (gate.wait(5), {})[1], lane="pipeline", queue=True, owner="carol")
        run_jobs.start_job("run2", "R2", lambda: (gate.wait(5), {})[1], lane="pipeline", queue=True, owner="dave")

        q1 = run_jobs.start_job("aq1", "AQ1", lambda: {}, lane="pipeline", queue=True, owner="alice")
        q2 = run_jobs.start_job("aq2", "AQ2", lambda: {}, lane="pipeline", queue=True, owner="alice")
        q3 = run_jobs.start_job("aq3", "AQ3", lambda: {}, lane="pipeline", queue=True, owner="alice")
        self.assertEqual((q1.state, q2.state, q3.state), ("queued", "queued", "queued"))

        # 4th queued pipeline job for alice raises JobQueueLimitReached(limit=3)
        with self.assertRaises(run_jobs.JobQueueLimitReached) as ctx:
            run_jobs.start_job("aq4", "AQ4", lambda: {}, lane="pipeline", queue=True, owner="alice")
        self.assertEqual(ctx.exception.limit, 3)

        # Re-attaching to an existing queued job succeeds idempotently
        self.assertIs(
            run_jobs.start_job("aq1", "AQ1", lambda: {}, lane="pipeline", queue=True, owner="alice"),
            q1,
        )

        # Bob can still queue 3 pipeline jobs
        for idx in range(3):
            bj = run_jobs.start_job(f"bq{idx}", f"BQ{idx}", lambda: {}, lane="pipeline", queue=True, owner="bob")
            self.assertEqual(bj.state, "queued")

        # Alice can still run in the readonly lane
        ro = run_jobs.start_job("aro1", "ARO1", lambda: {"ok": True}, origin="draft", lane="readonly", queue=True, owner="alice")
        _wait_state(ro, ("done",))
        self.assertEqual(ro.state, "done")

        # Cancelling one of Alice's queued jobs frees a queue slot for aq4
        self.assertTrue(run_jobs.cancel_job("aq2", reason="Alice dropped one"))
        q4 = run_jobs.start_job("aq4", "AQ4", lambda: {}, lane="pipeline", queue=True, owner="alice")
        self.assertEqual(q4.state, "queued")

        gate.set()
        for j in (q1, q3, q4):
            _wait_state(j, ("done", "cancelled"))


class TestCancellationIsolationAndSlots(_QueueTestBase):
    def test_cancel_queued_job_returns_true_and_never_spawns_thread(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        r1 = run_jobs.start_job("r1", "R1", lambda: (gate.wait(5), {})[1], lane="pipeline", queue=True, owner="alice")
        r2 = run_jobs.start_job("r2", "R2", lambda: (gate.wait(5), {})[1], lane="pipeline", queue=True, owner="bob")

        ran_cancelled = threading.Event()
        q_cancel = run_jobs.start_job(
            "q-cancel", "To cancel", lambda: (ran_cancelled.set(), {})[1],
            lane="pipeline", queue=True, owner="carol", owner_display="Carol",
        )
        q_keep = run_jobs.start_job(
            "q-keep", "To run", lambda: {"kept": True},
            lane="pipeline", queue=True, owner="dave", owner_display="Dave",
        )
        self.assertEqual(q_cancel.state, "queued")
        self.assertIsNone(q_cancel.thread)

        self.assertTrue(run_jobs.cancel_job("q-cancel", reason="Changed my mind"))
        self.assertEqual(q_cancel.state, "cancelled")
        self.assertIsNone(q_cancel.thread)
        self.assertIsNone(run_jobs.queue_position("q-cancel"))
        saved = run_jobs.load_run("q-cancel")
        self.assertIsNotNone(saved)
        self.assertEqual(saved["state"], "cancelled")
        self.assertEqual(saved["owner"], "carol")

        # Idempotent / missing returns False
        self.assertFalse(run_jobs.cancel_job("q-cancel"))
        self.assertFalse(run_jobs.cancel_job("does-not-exist"))

        gate.set()
        _wait_state(r1, ("done",))
        _wait_state(r2, ("done",))
        _wait_state(q_keep, ("done",))
        self.assertEqual(q_keep.state, "done")
        self.assertFalse(ran_cancelled.is_set())

    def test_running_cross_user_cancellation_isolation(self):
        both_started = threading.Barrier(2, timeout=5)
        bob_hold = threading.Event()
        self.addCleanup(bob_hold.set)

        def alice_runner():
            both_started.wait()
            deadline = time.time() + 5
            while time.time() < deadline:
                if pipeline_status.is_cancel_requested():
                    raise pipeline_status.PipelineCancelledError("alice stopped")
                time.sleep(0.01)
            return {"alice": "finished"}

        def bob_runner():
            both_started.wait()
            bob_hold.wait(5)
            return {"bob_cancelled": pipeline_status.is_cancel_requested()}

        j_alice = run_jobs.start_job("run-alice", "Alice", alice_runner, lane="pipeline", queue=True, owner="alice")
        j_bob = run_jobs.start_job("run-bob", "Bob", bob_runner, lane="pipeline", queue=True, owner="bob")

        _wait_state(j_alice, ("running", "cancelled", "done"))
        _wait_state(j_bob, ("running", "done"))
        time.sleep(0.05)

        self.assertTrue(run_jobs.cancel_job("run-alice", reason="Stop Alice"))
        _wait_state(j_alice, ("cancelled", "done", "failed"))
        bob_hold.set()
        _wait_state(j_bob, ("done", "cancelled", "failed"))

        self.assertEqual(j_alice.state, "cancelled")
        self.assertEqual(j_bob.state, "done")
        self.assertIs(j_bob.result["bob_cancelled"], False)

    def test_pipeline_status_request_cancel_does_not_poison_sibling_job(self):
        with pipeline_status.job_status_context("job_1"):
            pipeline_status.set_status(active=True, stage="fetch", detail="fetching 1")
        pipeline_status.request_cancel("stop job 2", job_id="job_2")

        self.assertTrue(pipeline_status.is_cancel_requested("job_2"))
        self.assertFalse(pipeline_status.is_cancel_requested("job_1"))
        g = pipeline_status._load_status_from_disk(self.global_status)
        self.assertTrue(g.get("active"))
        self.assertEqual(g.get("current_job_id"), "job_1")
        self.assertFalse(g.get("cancel_requested", False))

    def test_acquire_lane_slot_counts_toward_capacity_and_wakes_queued_jobs(self):
        slot_entered = threading.Event()
        slot_release = threading.Event()
        self.addCleanup(slot_release.set)

        def hold_batch_slot():
            with run_jobs.acquire_lane_slot("pipeline", "batch-1"):
                slot_entered.set()
                slot_release.wait(5)

        t_batch = threading.Thread(target=hold_batch_slot, daemon=True)
        t_batch.start()
        self.assertTrue(slot_entered.wait(3))

        j1_gate = threading.Event()
        self.addCleanup(j1_gate.set)
        j1 = run_jobs.start_job("j1", "J1", lambda: (j1_gate.wait(5), {})[1], lane="pipeline", queue=True, owner="alice")
        self.assertEqual(j1.state, "running")
        self.assertEqual(run_jobs.lane_active_count("pipeline"), 2)

        # With batch-1 + j1 occupying 2 slots, j2 must queue
        j2 = run_jobs.start_job("j2", "J2", lambda: {"ok": True}, lane="pipeline", queue=True, owner="bob")
        self.assertEqual(j2.state, "queued")

        # Release batch slot -> j2 wakes and finishes even while j1 is still running
        slot_release.set()
        t_batch.join(timeout=5)
        _wait_state(j2, ("done",))
        self.assertEqual(j2.state, "done")
        j1_gate.set()
        _wait_state(j1, ("done",))

        # Now occupy both slots with start_job, launch a waiter on acquire_lane_slot,
        # verify it blocks until a slot frees, holds capacity against a new start_job,
        # and wakes a queued job even if the slot body raises.
        g_a = threading.Event()
        g_b = threading.Event()
        self.addCleanup(g_a.set)
        self.addCleanup(g_b.set)
        ja = run_jobs.start_job("ja", "JA", lambda: (g_a.wait(5), {})[1], lane="pipeline", queue=True, owner="alice")
        jb = run_jobs.start_job("jb", "JB", lambda: (g_b.wait(5), {})[1], lane="pipeline", queue=True, owner="bob")

        waiter_acquired = threading.Event()
        waiter_release = threading.Event()
        self.addCleanup(waiter_release.set)

        waiter_caught = []

        def failing_slot_holder():
            try:
                with run_jobs.acquire_lane_slot("pipeline", "batch-2"):
                    waiter_acquired.set()
                    waiter_release.wait(5)
                    raise RuntimeError("boom inside slot")
            except RuntimeError as exc:
                waiter_caught.append(str(exc))

        t_waiter = threading.Thread(target=failing_slot_holder, daemon=True)
        t_waiter.start()
        time.sleep(0.05)
        self.assertFalse(waiter_acquired.is_set())

        g_a.set()
        _wait_state(ja, ("done",))
        self.assertTrue(waiter_acquired.wait(3))
        jc = run_jobs.start_job("jc", "JC", lambda: {"c": 1}, lane="pipeline", queue=True, owner="carol")
        self.assertEqual(jc.state, "queued")

        waiter_release.set()
        t_waiter.join(timeout=5)
        self.assertEqual(waiter_caught, ["boom inside slot"])
        _wait_state(jc, ("done",))
        self.assertEqual(jc.state, "done")
        g_b.set()
        _wait_state(jb, ("done",))

    def test_track_stage_heartbeat_propagates_job_status_context(self):
        orig_wait = threading.Event.wait
        orig_set_status = pipeline_status.set_status
        beat_done = threading.Event()
        calls = {"n": 0}
        hb_contexts: list[str | None] = []

        def spy_set_status(*args, **kwargs):
            if list(kwargs.keys()) == ["updated_at"] and threading.current_thread().name == "pipeline_heartbeat":
                hb_contexts.append(getattr(pipeline_status._local, "current_job_id", None))
            return orig_set_status(*args, **kwargs)

        def fast_wait(ev_self, timeout=None):
            if timeout == 15.0 and calls["n"] == 0:
                calls["n"] += 1
                return False
            if timeout == 15.0:
                beat_done.set()
                return True
            return orig_wait(ev_self, timeout=timeout)

        with patch.object(pipeline_status, "set_status", side_effect=spy_set_status), \
             patch.object(threading.Event, "wait", fast_wait):
            with pipeline_status.job_status_context("hb-job-1"):
                with pipeline_status.track_stage("fetch", "Fetching", mark_idle_on_exit=True):
                    self.assertTrue(beat_done.wait(3))

        self.assertEqual(hb_contexts, ["hb-job-1"])
        job_st = pipeline_status.get_status(job_id="hb-job-1")
        self.assertEqual(job_st.get("stage"), "idle")
        self.assertFalse(job_st.get("active"))

    def test_audit_tab_record_staged_downloads_merges_under_manifest_lock(self):
        import json
        from research_assistant.shared.atomic import atomic_write_json
        from research_assistant.ui import audit_tab

        dl_path = os.path.join(self.tmp.name, "downloaded.json")
        atomic_write_json(dl_path, {"existing_key": {"key": "existing_key", "title": "Existing"}}, ensure_ascii=False)
        with patch.object(config, "DOWNLOADED_JSON_PATH", dl_path):
            audit_tab._record_staged_downloads([
                {"key": "new_key", "title": "New Paper", "path": "/tmp/new.pdf", "doi": "10.1/new"}
            ])
        with open(dl_path, encoding="utf-8") as fh:
            merged = json.load(fh)
        self.assertIn("existing_key", merged)
        self.assertIn("new_key", merged)
        self.assertEqual(merged["new_key"]["source"], "upload")

    def test_cancel_running_job_holds_capacity_prevents_queue_jump_and_completion_race(self):
        lock = threading.Lock()
        phys_now = 0
        phys_max = 0
        entered: list[str] = []

        j1_entered = threading.Event()
        j1_release = threading.Event()
        j2_release = threading.Event()
        self.addCleanup(j1_release.set)
        self.addCleanup(j2_release.set)

        def make_tracked(name: str, gate: threading.Event | None = None):
            def _run():
                nonlocal phys_now, phys_max
                with lock:
                    phys_now += 1
                    phys_max = max(phys_max, phys_now)
                    entered.append(name)
                try:
                    if name == "j1":
                        j1_entered.set()
                    if gate is not None:
                        gate.wait(5)
                    # Return normally even if cancelled to verify _run() cannot revert state to "done"
                    return {"name": name}
                finally:
                    with lock:
                        phys_now -= 1

            return _run

        j1 = run_jobs.start_job("cap-j1", "J1", make_tracked("j1", j1_release), lane="pipeline", queue=True, owner="alice")
        j2 = run_jobs.start_job("cap-j2", "J2", make_tracked("j2", j2_release), lane="pipeline", queue=True, owner="bob")
        self.assertTrue(j1_entered.wait(3))
        jq = run_jobs.start_job("cap-jq", "JQ", make_tracked("jq"), lane="pipeline", queue=True, owner="carol")
        self.assertEqual(jq.state, "queued")

        # Cancel j1 while its thread is still blocked on j1_release
        self.assertTrue(run_jobs.cancel_job("cap-j1", reason="Stopped j1"))
        self.assertEqual(j1.state, "cancelled")
        self.assertTrue(run_jobs.is_job_unwinding("cap-j1"))
        self.assertEqual(run_jobs.lane_active_count("pipeline"), 2)

        # Neither queue=True nor queue=False may jump ahead of jq or breach MAX_CONCURRENT_PIPELINES=2
        j_jumper = run_jobs.start_job(
            "cap-jumper", "Jumper", make_tracked("j_jumper"), lane="pipeline", queue=True, owner="dave"
        )
        self.assertEqual(j_jumper.state, "queued")
        self.assertEqual(jq.state, "queued")
        with self.assertRaises(run_jobs.JobBusy):
            run_jobs.start_job("cap-direct", "Direct", make_tracked("direct"), lane="pipeline", queue=False, owner="eve")
        self.assertLessEqual(phys_max, 2)

        # Let j1 finish normally (returning a dict without raising PipelineCancelledError):
        # _run() must keep j1's state == "cancelled" on both Job and disk, then dispatch jq next.
        j1_release.set()
        j1.thread.join(timeout=5)
        self.assertFalse(run_jobs.is_job_unwinding("cap-j1"))
        self.assertEqual(j1.state, "cancelled")
        saved_j1 = run_jobs.load_run("cap-j1")
        self.assertIsNotNone(saved_j1)
        self.assertEqual(saved_j1["state"], "cancelled")

        _wait_state(jq, ("done",))
        j2_release.set()
        _wait_state(j2, ("done",))
        _wait_state(j_jumper, ("done",))
        self.assertEqual(jq.state, "done")
        self.assertEqual(j_jumper.state, "done")
        self.assertLessEqual(phys_max, 2)
        self.assertLess(entered.index("jq"), entered.index("j_jumper"))

    def test_cancel_running_job_same_id_exclusion_and_unwinding_restart_guard(self):
        old_entered = threading.Event()
        old_release = threading.Event()
        self.addCleanup(old_release.set)
        observed = {"old_cancelled": None, "overlap": 0, "max_overlap": 0}
        olock = threading.Lock()

        def old_runner():
            with olock:
                observed["overlap"] += 1
                observed["max_overlap"] = max(observed["max_overlap"], observed["overlap"])
            try:
                with pipeline_status.track_stage("fetch", "Fetching old", mark_idle_on_exit=True):
                    old_entered.set()
                    old_release.wait(5)
                    observed["old_cancelled"] = pipeline_status.is_cancel_requested()
                return {"run": 1}
            finally:
                with olock:
                    observed["overlap"] -= 1

        j_old = run_jobs.start_job("race-id", "Race paper", old_runner, lane="pipeline", queue=True, owner="alice")
        self.assertTrue(old_entered.wait(3))
        self.assertTrue(run_jobs.cancel_job("race-id", reason="Stop race-id"))
        self.assertTrue(run_jobs.is_job_unwinding("race-id"))

        # Rapid re-submit on same job_id while old thread is unwinding MUST raise JobBusy
        # and MUST NOT clear cancel_requested out from under j_old.
        with self.assertRaises(run_jobs.JobBusy):
            run_jobs.start_job(
                "race-id", "Race paper", lambda: {"run": 2},
                lane="pipeline", queue=True, clear_cancel=True, owner="alice",
            )
        self.assertTrue(pipeline_status.is_cancel_requested("race-id"))

        # Unwind old thread, then same job_id can be restarted cleanly
        old_release.set()
        j_old.thread.join(timeout=5)
        self.assertFalse(run_jobs.is_job_unwinding("race-id"))
        self.assertIs(observed["old_cancelled"], True)
        self.assertEqual(j_old.state, "cancelled")

        j_new = run_jobs.start_job(
            "race-id", "Race paper", lambda: {"run": 2, "c": pipeline_status.is_cancel_requested()},
            lane="pipeline", queue=True, clear_cancel=True, owner="alice",
        )
        _wait_state(j_new, ("done", "failed", "cancelled"))
        self.assertEqual(j_new.state, "done")
        self.assertEqual(j_new.result["run"], 2)
        self.assertIs(j_new.result["c"], False)
        self.assertEqual(observed["max_overlap"], 1)


class TestOwnerScopingAndHistory(_QueueTestBase):
    def test_job_id_for_preserves_local_hash_and_isolates_named_owners(self):
        expected = hashlib.sha1(b"seed.pdf").hexdigest()[:16]
        self.assertEqual(run_jobs.job_id_for("seed.pdf"), expected)
        self.assertEqual(run_jobs.job_id_for("seed.pdf", owner=""), expected)
        self.assertEqual(run_jobs.job_id_for("seed.pdf", owner="local"), expected)

        alice_id = run_jobs.job_id_for("seed.pdf", owner="alice")
        bob_id = run_jobs.job_id_for("seed.pdf", owner="bob")
        self.assertNotEqual(alice_id, expected)
        self.assertNotEqual(bob_id, expected)
        self.assertNotEqual(alice_id, bob_id)

    def test_list_runs_filters_by_owner_before_limit_and_list_active_jobs(self):
        run_jobs.save_run("alice-old", {"seed_path": "a.pdf"}, label="Alice Paper", origin="audit", owner="alice", owner_display="Alice")
        os.utime(run_jobs.run_path("alice-old"), (1_700_000_000, 1_700_000_000))
        for i in range(25):
            jid = f"bob-{i}"
            run_jobs.save_run(jid, {"seed_path": f"b{i}.pdf"}, label=f"Bob {i}", origin="audit", owner="bob", owner_display="Bob")
            os.utime(run_jobs.run_path(jid), (1_700_000_100 + i, 1_700_000_100 + i))

        alice_runs = run_jobs.list_runs(limit=20, origin="audit", owner="alice")
        self.assertEqual([r["job_id"] for r in alice_runs], ["alice-old"])
        self.assertEqual(alice_runs[0]["owner_display"], "Alice")

        bob_runs = run_jobs.list_runs(limit=20, origin="audit", owner="bob")
        self.assertEqual(len(bob_runs), 20)
        self.assertTrue(all(r["owner"] == "bob" for r in bob_runs))

        gate = threading.Event()
        self.addCleanup(gate.set)
        j_a = run_jobs.start_job("act-a", "A", lambda: (gate.wait(5), {})[1], lane="pipeline", queue=True, owner="alice")
        j_b = run_jobs.start_job("act-b", "B", lambda: (gate.wait(5), {})[1], lane="readonly", queue=True, owner="bob")
        self.assertEqual([j.job_id for j in run_jobs.list_active_jobs(owner="alice")], ["act-a"])
        self.assertEqual([j.job_id for j in run_jobs.list_active_jobs(lane="readonly")], ["act-b"])
        self.assertEqual({j.job_id for j in run_jobs.list_active_jobs()}, {"act-a", "act-b"})
        gate.set()
        _wait_state(j_a, ("done",))
        _wait_state(j_b, ("done",))


def _recent_runs_script():
    from research_assistant.ui import jobs as ui_jobs

    ui_jobs._render_recent_runs("audit")


def _job_progress_script():
    import streamlit as st
    from research_assistant.shared import run_jobs
    from research_assistant.ui import jobs as ui_jobs

    jid = st.session_state["_test_job_id"]
    job = run_jobs.get_job(jid)
    if job is not None and job.state in ("queued", "running"):
        render_fn = getattr(ui_jobs._render_job_progress, "__wrapped__", ui_jobs._render_job_progress)
        render_fn(jid)
    else:
        st.session_state["_job_terminal"] = job.state if job else None


def _status_widgets_script():
    import streamlit as st
    from research_assistant.ui import status as ui_status

    with st.sidebar:
        fn_sb = getattr(ui_status._render_sidebar_pipeline_status, "__wrapped__", ui_status._render_sidebar_pipeline_status)
        fn_sb()
    fn_live = getattr(ui_status._render_live_pipeline_status, "__wrapped__", ui_status._render_live_pipeline_status)
    fn_live("tab_audit")


@unittest.skipUnless(HAVE_STREAMLIT, "needs streamlit")
class TestScopedQueueUIWidgets(_QueueTestBase):
    def test_recent_runs_hides_team_runs_by_default_and_shows_with_toggle(self):
        from streamlit.testing.v1 import AppTest

        run_jobs.save_run("a-run", {"seed_path": "a.pdf"}, label="Alice Seed", origin="audit", owner="alice", owner_display="Alice")
        run_jobs.save_run("b-run", {"seed_path": "b.pdf"}, label="Bob Seed", origin="audit", owner="bob", owner_display="Bob")

        at = AppTest.from_function(_recent_runs_script)
        at.session_state["current_user"] = "alice"
        at.session_state["current_user_display"] = "Alice"
        at = _run_app_test(at)
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(len(at.toggle), 1)
        self.assertFalse(at.toggle[0].value)
        opts_personal = list(at.selectbox[0].options)
        self.assertTrue(any("Alice Seed" in o for o in opts_personal))
        self.assertFalse(any("Bob Seed" in o for o in opts_personal))

        at.toggle[0].set_value(True)
        at = _run_app_test(at)
        self.assertEqual([e.value for e in at.exception], [])
        opts_team = list(at.selectbox[0].options)
        self.assertTrue(any("Alice Seed" in o for o in opts_team))
        self.assertTrue(any("Bob Seed" in o for o in opts_team))

        # User with 0 personal runs still sees the Show team runs toggle when teammates have runs
        at_carol = AppTest.from_function(_recent_runs_script)
        at_carol.session_state["current_user"] = "carol"
        at_carol.session_state["current_user_display"] = "Carol"
        at_carol = _run_app_test(at_carol)
        self.assertEqual([e.value for e in at_carol.exception], [])
        self.assertEqual(len(at_carol.toggle), 1)
        self.assertFalse(at_carol.toggle[0].value)
        self.assertEqual(len(at_carol.selectbox), 0)
        at_carol.toggle[0].set_value(True)
        at_carol = _run_app_test(at_carol)
        self.assertTrue(any("Bob Seed" in o for o in list(at_carol.selectbox[0].options)))

    def test_render_job_progress_shows_queue_position_and_stop_button_for_queued_job(self):
        from streamlit.testing.v1 import AppTest

        gate = threading.Event()
        self.addCleanup(gate.set)
        r1 = run_jobs.start_job("r1", "R1", lambda: (gate.wait(5), {})[1], lane="pipeline", queue=True, owner="bob")
        r2 = run_jobs.start_job("r2", "R2", lambda: (gate.wait(5), {})[1], lane="pipeline", queue=True, owner="carol")
        q_alice = run_jobs.start_job("qa", "Alice Queued Paper", lambda: {}, lane="pipeline", queue=True, owner="alice", owner_display="Alice")

        # Foreign user sees owner caption, no Stop button
        at_bob = AppTest.from_function(_job_progress_script)
        at_bob.session_state["_test_job_id"] = q_alice.job_id
        at_bob.session_state["current_user"] = "bob"
        at_bob.session_state["current_user_display"] = "Bob"
        at_bob = _run_app_test(at_bob)
        self.assertEqual([e.value for e in at_bob.exception], [])
        self.assertIn("#1 in fair queue", " ".join(m.value for m in at_bob.markdown))
        self.assertEqual(len(at_bob.button), 0)

        # Owner sees Stop / Cancel button and clicking it cancels the queued job
        at_alice = AppTest.from_function(_job_progress_script)
        at_alice.session_state["_test_job_id"] = q_alice.job_id
        at_alice.session_state["current_user"] = "alice"
        at_alice.session_state["current_user_display"] = "Alice"
        at_alice = _run_app_test(at_alice)
        self.assertEqual([e.value for e in at_alice.exception], [])
        cancel_btn = next(b for b in at_alice.button if "Stop / Cancel my run" in b.label)
        cancel_btn.click()
        at_alice = _run_app_test(at_alice)
        self.assertEqual(q_alice.state, "cancelled")

        gate.set()
        _wait_state(r1, ("done",))
        _wait_state(r2, ("done",))

    def test_status_widgets_scope_to_current_user_and_do_not_expose_other_users_stop(self):
        from streamlit.testing.v1 import AppTest

        gate = threading.Event()
        self.addCleanup(gate.set)
        j_bob = run_jobs.start_job(
            "bob-active", "Bob Active Paper", lambda: (gate.wait(5), {})[1],
            lane="pipeline", queue=True, owner="bob", owner_display="Bob",
        )

        at = AppTest.from_function(_status_widgets_script)
        at.session_state["current_user"] = "alice"
        at.session_state["current_user_display"] = "Alice"
        at = _run_app_test(at)
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(len(at.sidebar.subheader), 0)
        self.assertEqual([b.label for b in at.sidebar.button], [])
        self.assertEqual([b.label for b in at.button], [])
        self.assertIn("Server Capacity", " ".join(c.value for c in at.sidebar.caption))
        self.assertIn("Server Capacity", " ".join(i.value for i in at.info))

        # Now start Alice's own job; Alice sees her own Stop buttons
        j_alice = run_jobs.start_job(
            "alice-active", "Alice Active Paper", lambda: (gate.wait(5), {})[1],
            lane="pipeline", queue=True, owner="alice", owner_display="Alice",
        )
        at2 = AppTest.from_function(_status_widgets_script)
        at2.session_state["current_user"] = "alice"
        at2.session_state["current_user_display"] = "Alice"
        at2 = _run_app_test(at2)
        self.assertEqual([e.value for e in at2.exception], [])
        self.assertIn("Stop Pipeline", [b.label for b in at2.sidebar.button])
        self.assertIn("Stop Pipeline", [b.label for b in at2.button])

        gate.set()
        _wait_state(j_bob, ("done",))
        _wait_state(j_alice, ("done",))

    def test_start_audit_and_draft_jobs_use_readonly_lane_with_owner(self):
        import types
        from research_assistant.ui import audit as ui_audit
        from research_assistant.ui import draft_tab

        gate = threading.Event()
        self.addCleanup(gate.set)
        p1 = run_jobs.start_job("p1", "P1", lambda: (gate.wait(5), {})[1], lane="pipeline", queue=True, owner="bob")
        p2 = run_jobs.start_job("p2", "P2", lambda: (gate.wait(5), {})[1], lane="pipeline", queue=True, owner="carol")

        fake_st = types.SimpleNamespace(
            session_state={"current_user": "alice", "current_user_display": "Alice"},
            query_params={},
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        )
        with patch.object(ui_audit, "st", fake_st), \
             patch("research_assistant.ui.common.st", fake_st), \
             patch.object(draft_tab, "st", fake_st), \
             patch("research_assistant.shared.seed_audit.audit_seed_citations", return_value={"totals": {}}), \
             patch.object(draft_tab, "verify_draft", return_value={"totals": {}}):
            audit_jid = ui_audit._start_audit_job("/tmp/seed_paper.pdf", label="Seed", origin="audit")
            draft_jid = draft_tab._start_draft_job("verify", "/tmp/draft_cited.txt")

            self.assertIsNotNone(audit_jid)
            self.assertIsNotNone(draft_jid)
            aj = run_jobs.get_job(audit_jid)
            dj = run_jobs.get_job(draft_jid)
            self.assertEqual(aj.lane, "readonly")
            self.assertEqual(aj.owner, "alice")
            self.assertEqual(dj.lane, "readonly")
            self.assertEqual(dj.owner, "alice")
            _wait_state(aj, ("done", "failed", "cancelled"))
            _wait_state(dj, ("done", "failed", "cancelled"))
        self.assertEqual(aj.state, "done")
        self.assertEqual(dj.state, "done")

        gate.set()
        _wait_state(p1, ("done",))
        _wait_state(p2, ("done",))

    def test_interrupted_prompt_blocks_restart_while_job_unwinding(self):
        from streamlit.testing.v1 import AppTest

        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def blocked_runner():
            entered.set()
            release.wait(5)
            return {"stopped": "cancelled"}

        jid = run_jobs.job_id_for("unwinding.pdf", owner="alice")
        j = run_jobs.start_job(
            jid,
            "Unwinding Paper",
            blocked_runner,
            origin="audit",
            metadata={"seed_file_path": "/tmp/unwinding.pdf", "label": "Unwinding Paper", "inputs": {"seed_file": "/tmp/unwinding.pdf"}},
            lane="pipeline",
            queue=True,
            owner="alice",
            owner_display="Alice",
        )
        self.assertTrue(entered.wait(3))
        self.assertTrue(run_jobs.cancel_job(jid, reason="Stop now"))
        self.assertTrue(run_jobs.is_job_unwinding(jid))

        def _prompt_script():
            import streamlit as st
            from research_assistant.ui import jobs as ui_jobs

            ui_jobs._render_interrupted_run_prompt(
                origin="audit",
                error="Stop now",
                state="cancelled",
                job_id=st.session_state["_test_jid"],
            )

        at = AppTest.from_function(_prompt_script)
        at.session_state["_test_jid"] = jid
        at.session_state["current_user"] = "alice"
        at.session_state["current_user_display"] = "Alice"
        at = _run_app_test(at)
        self.assertEqual([e.value for e in at.exception], [])

        restart_btn = next(b for b in at.button if "Restart Pipeline" in b.label)
        restart_btn.click()
        at = _run_app_test(at)
        self.assertEqual([e.value for e in at.exception], [])
        self.assertTrue(any("still stopping" in w.value for w in at.warning))
        self.assertTrue(pipeline_status.is_cancel_requested(job_id=jid))
        self.assertIsNotNone(run_jobs.get_job(jid))

        release.set()
        j.thread.join(timeout=5)
        self.assertFalse(run_jobs.is_job_unwinding(jid))

    def test_batch_slot_holder_user_isolation_and_stop_cancellation(self):
        from streamlit.testing.v1 import AppTest

        batch_id = "batch-corpus-alice-deadbeef"
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def run_batch_slot():
            with pipeline_status.job_status_context(batch_id):
                with run_jobs.acquire_lane_slot(
                    "pipeline",
                    batch_id,
                    owner="alice",
                    owner_display="Alice",
                    label="Corpus Batch Ingestion",
                ):
                    with pipeline_status.track_stage(
                        "ingest_refs",
                        "Corpus Batch Ingestion",
                        current_step=1,
                        total_steps=1,
                        item_total=3,
                        detail="Batch ingesting 3 papers",
                        mark_idle_on_exit=True,
                    ):
                        entered.set()
                        release.wait(5)

        t_batch = threading.Thread(target=run_batch_slot, daemon=True)
        t_batch.start()
        self.assertTrue(entered.wait(3))

        # Non-owner Carol must see Server Capacity and ZERO Stop buttons
        at_carol = AppTest.from_function(_status_widgets_script)
        at_carol.session_state["current_user"] = "carol"
        at_carol.session_state["current_user_display"] = "Carol"
        at_carol = _run_app_test(at_carol)
        self.assertEqual([e.value for e in at_carol.exception], [])
        self.assertEqual([b.label for b in at_carol.sidebar.button], [])
        self.assertEqual([b.label for b in at_carol.button], [])
        self.assertIn("Server Capacity", " ".join(c.value for c in at_carol.sidebar.caption))

        # Owner Alice sees her Stop button and clicking it cancels the batch slot holder
        at_alice = AppTest.from_function(_status_widgets_script)
        at_alice.session_state["current_user"] = "alice"
        at_alice.session_state["current_user_display"] = "Alice"
        at_alice = _run_app_test(at_alice)
        self.assertEqual([e.value for e in at_alice.exception], [])
        stop_btn = next(b for b in at_alice.sidebar.button if "Stop Pipeline" in b.label)
        stop_btn.click()
        at_alice = _run_app_test(at_alice)
        self.assertEqual([e.value for e in at_alice.exception], [])
        self.assertTrue(pipeline_status.is_cancel_requested(job_id=batch_id))

        release.set()
        t_batch.join(timeout=5)

        # Fallback Stop branch when only pipeline_status carries current_job_id="batch-*"
        fallback_bid = "batch-audit-alice-cafebabe"
        with pipeline_status.job_status_context(fallback_bid):
            pipeline_status.set_status(
                active=True,
                stage="ingest_refs",
                stage_label="Batch Paper Ingestion",
                current_step=1,
                total_steps=1,
                detail="Batch ingesting",
            )
        at_fb = AppTest.from_function(_status_widgets_script)
        at_fb.session_state["current_user"] = "alice"
        at_fb.session_state["current_user_display"] = "Alice"
        at_fb = _run_app_test(at_fb)
        self.assertEqual([e.value for e in at_fb.exception], [])
        fb_stop = next(b for b in at_fb.button if "Stop Pipeline" in b.label)
        fb_stop.click()
        at_fb = _run_app_test(at_fb)
        self.assertEqual([e.value for e in at_fb.exception], [])
        self.assertTrue(pipeline_status.is_cancel_requested(job_id=fallback_bid))

    def test_audit_tab_cancelled_batch_ingestion_no_unbound_local_error(self):
        import types
        from research_assistant.ui import audit_tab

        class _Ctx:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _StatusBox(_Ctx):
            def __init__(self):
                self.updates = []

            def update(self, **kwargs):
                self.updates.append(kwargs)

        class _Col(_Ctx):
            def __init__(self, submit_value=False):
                self._submit = submit_value

            def toggle(self, *args, **kwargs):
                return kwargs.get("value", False)

            def form_submit_button(self, *args, **kwargs):
                return self._submit

        class _Progress:
            def progress(self, *args, **kwargs):
                pass

        warnings: list[str] = []
        status_box = _StatusBox()
        session_state: dict = {
            "current_user": "alice",
            "current_user_display": "Alice",
            "audit_result": {"keep": True},
        }

        fake_st = types.SimpleNamespace(
            session_state=session_state,
            query_params={},
            subheader=lambda *a, **k: None,
            caption=lambda *a, **k: None,
            markdown=lambda *a, **k: None,
            write=lambda *a, **k: None,
            info=lambda *a, **k: None,
            error=lambda *a, **k: None,
            warning=lambda msg, **k: warnings.append(str(msg)),
            form=lambda *a, **k: _Ctx(),
            file_uploader=lambda *a, **k: [("dummy", "a.pdf")],
            text_input=lambda *a, **k: "",
            columns=lambda spec: [_Col(False), _Col(True), _Col(False)] if isinstance(spec, list) else [_Col(), _Col(), _Col()],
            status=lambda *a, **k: status_box,
            progress=lambda *a, **k: _Progress(),
        )

        staged = [{"path": os.path.join(self.tmp.name, "a.pdf"), "title": "Paper A", "key": "a.pdf"}]

        def fake_ingest_pdfs(candidates, **kwargs):
            cur_job = getattr(pipeline_status._local, "current_job_id", None)
            pipeline_status.request_cancel("User stopped batch", job_id=cur_job)
            return {"processed": 0, "skipped": 0, "inserted": 0}

        with patch.object(audit_tab, "st", fake_st), \
             patch("research_assistant.ui.common.st", fake_st), \
             patch.object(audit_tab, "_render_live_pipeline_status", lambda *a, **k: None), \
             patch.object(audit_tab, "_handle_job_state", return_value=False), \
             patch.object(audit_tab, "_render_build", lambda *a, **k: None), \
             patch.object(audit_tab, "_stage_for_action", return_value=(staged, "library")), \
             patch("research_assistant.shared.ingestion.ingest_pdfs", side_effect=fake_ingest_pdfs):
            audit_tab.render_audit_tab()

        self.assertTrue(any("stopped by user" in w.lower() for w in warnings))
        self.assertTrue(any(u.get("state") == "error" for u in status_box.updates))
        self.assertEqual(session_state["audit_result"], {"keep": True})


if __name__ == "__main__":
    unittest.main()
