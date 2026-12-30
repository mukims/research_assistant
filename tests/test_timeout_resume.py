"""End-to-end tests for clean timeout detection, checkpointing, and resumption."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import orchestrate
from research_assistant import config
from research_assistant.agents import agent2_fetcher, agent5_batch_citer, agent8_verifier
from research_assistant.shared import ingestion, manifest, pipeline_status, run_jobs, seed_audit
from research_assistant.shared.draft_input import sidecar_path
from research_assistant.tasks.models import AgentRole, Task, TaskCategory, TaskGraph, TaskStatus
from research_assistant.tasks.runner import ExecutionMode, TaskRunner


def _minimal_pdf_bytes(tag: str = "doc") -> bytes:
    body = f"%PDF-1.4\n% {tag}\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"
    return body.encode("utf-8")


SAMPLE_MULTI_CLAIM_TEI = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader><fileDesc><titleStmt><title>Seed Test Paper</title></titleStmt></fileDesc></teiHeader>
  <text>
    <body>
      <div><head>Results</head>
        <p xml:id="p_1">
          Suspended graphene flakes exhibit extraordinary carrier mobility at room temperature <ref type="bibr" target="#b0">[1]</ref>.
          Grain boundaries strongly suppress thermal conductance across interfaces <ref type="bibr" target="#b1">[2]</ref>.
          Rippled lattices display a negative Poisson ratio under uniaxial tension <ref type="bibr" target="#b2">[3]</ref>.
          Shear strain opens a measurable transport gap in bilayer devices <ref type="bibr" target="#b3">[4]</ref>.
          Phase coherence persists across micron-scale channels at cryogenic temperatures <ref type="bibr" target="#b4">[5]</ref>.
        </p>
      </div>
    </body>
    <back>
      <listBibl>
        <biblStruct xml:id="b0"><analytic><title>Paper Zero</title></analytic></biblStruct>
        <biblStruct xml:id="b1"><analytic><title>Paper One</title></analytic></biblStruct>
        <biblStruct xml:id="b2"><analytic><title>Paper Two</title></analytic></biblStruct>
        <biblStruct xml:id="b3"><analytic><title>Paper Three</title></analytic></biblStruct>
        <biblStruct xml:id="b4"><analytic><title>Paper Four</title></analytic></biblStruct>
      </listBibl>
    </back>
  </text>
</TEI>
"""


class TestIncarnationAndWatchdog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data_dir = os.path.join(self.tmp.name, "data")
        os.makedirs(self.data_dir, exist_ok=True)
        for p in (
            patch.object(config, "DATA_DIR", self.data_dir),
            patch.object(config, "PIPELINE_STATUS_PATH", os.path.join(self.data_dir, "pipeline_status.json")),
            patch.object(pipeline_status, "STATUS_PATH_OVERRIDE", None),
        ):
            p.start()
            self.addCleanup(p.stop)
        pipeline_status.clear_status()

    def test_docker_pid1_incarnation_mismatch_resolves_stale_and_preserves_last_interrupted(self):
        """Even when pid == os.getpid() (Docker PID-1 restart), a mismatched instance_id
        is immediately detected as a server restart and snapshots last_interrupted."""
        job_id = "pid1-job"
        with pipeline_status.job_status_context(job_id):
            pipeline_status.set_status(
                active=True,
                stage="ingest_refs",
                stage_label="Ingesting and summarizing papers",
                current_step=5,
                total_steps=5,
                item_current=7,
                item_total=20,
                current_item_name="ref_07.pdf",
                detail="Parsing PDF [7/20]: ref_07.pdf",
            )
            # Simulate container restart where PID happens to match os.getpid(),
            # but PROCESS_INSTANCE_ID changed.
            job_status_path = pipeline_status.get_status_path()
            with open(job_status_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            raw["pid"] = os.getpid()
            raw["instance_id"] = "dead-container-incarnation-0001"
            with open(job_status_path, "w", encoding="utf-8") as fh:
                json.dump(raw, fh)

            resolved = pipeline_status.get_status()
            self.assertFalse(resolved["active"])
            self.assertEqual(resolved["stage"], "idle")
            self.assertIn("timed out", resolved["detail"].lower())

            interrupted = resolved.get("last_interrupted")
            self.assertIsInstance(interrupted, dict)
            self.assertEqual(interrupted["stage"], "ingest_refs")
            self.assertEqual(interrupted["current_step"], 5)
            self.assertEqual(interrupted["item_current"], 7)
            self.assertEqual(interrupted["item_total"], 20)
            self.assertEqual(interrupted["current_item_name"], "ref_07.pdf")
            self.assertEqual(interrupted["reason"], "server_restart")

    def test_heartbeat_preserves_last_progress_at_and_watchdog_triggers_timeout(self):
        """Heartbeat updates updated_at without advancing last_progress_at; exceeding
        STAGE_WATCHDOG_SECONDS sets timed_out + cancel_requested."""
        job_id = "watchdog-job"
        with patch.object(config, "STAGE_WATCHDOG_SECONDS", 1), \
             pipeline_status.job_status_context(job_id):
            pipeline_status.set_status(
                active=True,
                stage="fetch",
                stage_label="Fetching referenced papers",
                current_step=4,
                total_steps=5,
                detail="Fetching paper 1",
            )
            initial_progress_ts = pipeline_status.get_status()["last_progress_at"]

            # Heartbeat-only update must NOT bump last_progress_at
            time.sleep(0.05)
            pipeline_status.set_status(updated_at=pipeline_status._now_iso())
            after_hb = pipeline_status.get_status()
            self.assertEqual(after_hb["last_progress_at"], initial_progress_ts)

            # Force last_progress_at into the past beyond STAGE_WATCHDOG_SECONDS=1
            status_path = pipeline_status.get_status_path()
            with open(status_path, "r", encoding="utf-8") as fh:
                st_data = json.load(fh)
            st_data["last_progress_at"] = "2020-01-01T00:00:00Z"
            with open(status_path, "w", encoding="utf-8") as fh:
                json.dump(st_data, fh)

            with pipeline_status.job_execution_heartbeat(job_id, interval_seconds=0.05):
                deadline = time.time() + 2.0
                while not pipeline_status.is_timed_out_requested(job_id) and time.time() < deadline:
                    time.sleep(0.03)

            self.assertTrue(pipeline_status.is_timed_out_requested(job_id))
            self.assertTrue(pipeline_status.is_cancel_requested(job_id))


class TestRunJobsTimeoutAndAutoResume(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data_dir = os.path.join(self.tmp.name, "data")
        self.raw_dir = os.path.join(self.data_dir, "raw_pdfs")
        self.audit_dir = os.path.join(self.raw_dir, "seed_audits")
        self.status_dir = os.path.join(self.data_dir, "status")
        os.makedirs(self.audit_dir, exist_ok=True)
        os.makedirs(self.status_dir, exist_ok=True)

        for p in (
            patch.object(config, "DATA_DIR", self.data_dir),
            patch.object(config, "PIPELINE_STATUS_PATH", os.path.join(self.data_dir, "pipeline_status.json")),
            patch.object(config, "RAW_DIR", self.raw_dir),
            patch.object(seed_audit, "AUDIT_DIR", self.audit_dir),
            patch.object(pipeline_status, "STATUS_PATH_OVERRIDE", None),
        ):
            p.start()
            self.addCleanup(p.stop)

        run_jobs._reset_registry_for_tests()
        self.addCleanup(run_jobs._reset_registry_for_tests)

    def _wait_terminal(self, job_id: str, timeout: float = 5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            job = run_jobs.get_job(job_id)
            rec = run_jobs.load_run(job_id)
            if job is not None and job.state in ("done", "failed", "cancelled", "timed_out"):
                # Ensure auto-resume didn't immediately flip it back to running/queued
                time.sleep(0.05)
                job = run_jobs.get_job(job_id)
                if job is not None and job.state in ("done", "failed", "cancelled", "timed_out"):
                    return job, run_jobs.load_run(job_id)
            elif job is None and rec and rec.get("state") in ("done", "failed", "cancelled", "timed_out"):
                return None, rec
            time.sleep(0.02)
        return run_jobs.get_job(job_id), run_jobs.load_run(job_id)

    def test_in_process_timeout_auto_resumes_and_completes_from_checkpoint(self):
        """When a job times out once and AUTO_RESUME_TIMED_OUT=True, run_jobs checkpoints
        the partial snapshot and automatically re-queues & finishes from that point."""
        seed_pdf = os.path.join(self.raw_dir, "quantum_seed.pdf")
        os.makedirs(self.raw_dir, exist_ok=True)
        with open(seed_pdf, "wb") as fh:
            fh.write(_minimal_pdf_bytes("quantum"))

        attempts = []

        def fake_execute(inputs, cfg, display_q, *, resume_state=None, on_snapshot=None, graph_factory=None):
            attempt_no = len(attempts) + 1
            attempts.append({"attempt": attempt_no, "resume_state": dict(resume_state or {})})
            if attempt_no == 1:
                partial = {
                    "query": inputs.get("query", ""),
                    "seed_path": seed_pdf,
                    "seed_paths": {seed_pdf: "Quantum Seed"},
                    "references_ok": True,
                    "completed_nodes": ["discover", "ingest_seed", "extract"],
                }
                if on_snapshot:
                    on_snapshot(partial)
                raise pipeline_status.PipelineTimeoutError("Stage fetch timed out")
            # Second attempt must receive the partial checkpoint!
            self.assertIsNotNone(resume_state)
            self.assertEqual(
                resume_state.get("completed_nodes"),
                ["discover", "ingest_seed", "extract"],
            )
            return {
                **dict(resume_state or {}),
                "completed_nodes": ["discover", "ingest_seed", "extract", "fetch", "ingest_refs", "respond"],
                "answer": {"suggestion": "Completed cleanly on auto-resume"},
            }

        job_id = run_jobs.job_id_for("quantum_seed.pdf", owner="alice")
        inputs = {"query": "quantum transport", "seed_file": seed_pdf, "ask": True, "force": False}
        meta = {"inputs": inputs, "seed_file_path": seed_pdf, "label": "quantum transport"}

        with patch.object(config, "AUTO_RESUME_TIMED_OUT", True), \
             patch.object(orchestrate, "execute_pipeline_run", side_effect=fake_execute):
            run_jobs.start_job(
                job_id,
                "quantum transport",
                lambda on_snapshot: orchestrate.execute_pipeline_run(
                    inputs,
                    {"configurable": {"thread_id": job_id}},
                    "quantum transport",
                    on_snapshot=on_snapshot,
                ),
                origin="audit",
                metadata=meta,
                owner="alice",
                owner_display="Alice",
            )
            job, rec = self._wait_terminal(job_id)

        self.assertEqual(len(attempts), 2)
        self.assertIsNotNone(job)
        self.assertEqual(job.state, "done")
        self.assertEqual(rec["state"], "done")
        self.assertEqual(rec["final"]["answer"]["suggestion"], "Completed cleanly on auto-resume")

    def test_auto_resume_caps_at_max_attempts_and_parks_in_timed_out(self):
        """Repeated timeouts stop after MAX_AUTO_RESUME_ATTEMPTS and leave state == 'timed_out'."""
        seed_pdf = os.path.join(self.raw_dir, "chronic_timeout.pdf")
        os.makedirs(self.raw_dir, exist_ok=True)
        with open(seed_pdf, "wb") as fh:
            fh.write(_minimal_pdf_bytes("chronic"))

        call_count = 0

        def always_timeout(inputs, cfg, display_q, *, resume_state=None, on_snapshot=None, graph_factory=None):
            nonlocal call_count
            call_count += 1
            if on_snapshot:
                on_snapshot({"seed_path": seed_pdf, "completed_nodes": ["discover"]})
            raise pipeline_status.PipelineTimeoutError("Upstream Vertex endpoint timed out")

        job_id = run_jobs.job_id_for("chronic_timeout.pdf", owner="bob")
        inputs = {"query": "chronic", "seed_file": seed_pdf, "ask": True, "force": False}
        meta = {"inputs": inputs, "seed_file_path": seed_pdf, "label": "chronic"}

        with patch.object(config, "AUTO_RESUME_TIMED_OUT", True), \
             patch.object(orchestrate, "execute_pipeline_run", side_effect=always_timeout):
            run_jobs.start_job(
                job_id,
                "chronic",
                lambda on_snapshot: orchestrate.execute_pipeline_run(
                    inputs,
                    {"configurable": {"thread_id": job_id}},
                    "chronic",
                    on_snapshot=on_snapshot,
                ),
                origin="audit",
                metadata=meta,
                owner="bob",
            )
            job, rec = self._wait_terminal(job_id, timeout=6.0)

        # 1 initial attempt + MAX_AUTO_RESUME_ATTEMPTS (2) = 3 total attempts
        self.assertEqual(call_count, 1 + run_jobs.MAX_AUTO_RESUME_ATTEMPTS)
        self.assertEqual(job.state, "timed_out")
        self.assertEqual(rec["state"], "timed_out")

    def test_server_restart_reconciliation_sweeps_orphan_parts_and_respects_fair_queue(self):
        """reconcile_stale_runs detects dead incarnation records, sweeps orphan .part.* files,
        and enqueues auto-resumed jobs into the multi-user fair queue without blocking other users."""
        orphan_part = os.path.join(self.audit_dir, "stale_write.json.part.99999")
        with open(orphan_part, "w", encoding="utf-8") as fh:
            fh.write("{incomplete")

        seed_pdf = os.path.join(self.raw_dir, "reconcile_seed.pdf")
        os.makedirs(self.raw_dir, exist_ok=True)
        with open(seed_pdf, "wb") as fh:
            fh.write(_minimal_pdf_bytes("reconcile"))

        stale_jid = run_jobs.job_id_for("reconcile_seed.pdf", owner="carol")
        inputs = {"query": "reconcile topic", "seed_file": seed_pdf, "ask": True, "force": False}
        # Persist a write-ahead record from a previous container incarnation with PID == os.getpid()
        run_jobs.save_run(
            stale_jid,
            {"seed_path": seed_pdf, "completed_nodes": ["discover", "ingest_seed"]},
            "reconcile topic",
            origin="idea",
            state="running",
            metadata={"inputs": inputs, "seed_file_path": seed_pdf, "label": "reconcile topic"},
            owner="carol",
            owner_display="Carol",
            lane="pipeline",
            instance_id="previous-container-boot-uuid",
        )

        # First verify auto_resume=False parks the stale record in 'timed_out' and deletes orphan .part.*
        affected = run_jobs.reconcile_stale_runs(auto_resume=False)
        self.assertIn(stale_jid, affected)
        self.assertFalse(os.path.exists(orphan_part))
        parked = run_jobs.load_run(stale_jid)
        self.assertEqual(parked["state"], "timed_out")

        # Now start Dave's active pipeline occupying the single pipeline slot (MAX_CONCURRENT_PIPELINES=1)
        dave_gate = threading.Event()
        dave_started = threading.Event()

        def dave_runner():
            dave_started.set()
            dave_gate.wait(timeout=5.0)
            return {"query": "dave work", "done": True}

        with patch.object(config, "MAX_CONCURRENT_PIPELINES", 1), \
             patch.object(
                 orchestrate,
                 "execute_pipeline_run",
                 return_value={"query": "reconcile topic", "answer": {"suggestion": "Carol resumed"}},
             ) as mock_exec:
            dave_job = run_jobs.start_job(
                "dave-job", "dave work", dave_runner, origin="idea", lane="pipeline", owner="dave"
            )
            self.assertTrue(dave_started.wait(timeout=2.0))
            self.assertEqual(dave_job.state, "running")

            # Resume Carol's timed-out run while Dave holds the slot -> Carol queues cleanly!
            carol_job = run_jobs.resume_job(stale_jid, manual=True, force=False)
            self.assertIsNotNone(carol_job)
            self.assertEqual(carol_job.state, "queued")
            self.assertEqual(dave_job.state, "running")

            # Release Dave -> Carol runs and finishes from her saved resume_state!
            dave_gate.set()
            self._wait_terminal("dave-job")
            carol_done, carol_rec = self._wait_terminal(stale_jid)

            self.assertEqual(carol_done.state, "done")
            self.assertEqual(carol_rec["state"], "done")
            self.assertEqual(
                mock_exec.call_args.kwargs["resume_state"]["completed_nodes"],
                ["discover", "ingest_seed"],
            )

    def test_dismiss_run_cleans_staged_job_inputs(self):
        job_id = "dismiss-test-job"
        staged = run_jobs.stage_job_input_bytes(job_id, "upload.pdf", _minimal_pdf_bytes("upload"))
        self.assertTrue(os.path.isfile(staged))
        run_jobs.save_run(
            job_id,
            {},
            "upload.pdf",
            origin="audit",
            state="timed_out",
            metadata={"seed_file_path": staged},
            owner="alice",
        )
        self.assertTrue(run_jobs.dismiss_run(job_id))
        self.assertFalse(os.path.exists(staged))
        rec = run_jobs.load_run(job_id)
        self.assertTrue(rec.get("dismissed"))
        self.assertEqual(run_jobs.list_resumable_runs(origin="audit", owner="alice"), [])


class TestOrchestrateNodeLevelResume(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data_dir = os.path.join(self.tmp.name, "data")
        self.raw_dir = os.path.join(self.data_dir, "raw_pdfs")
        self.proc_dir = os.path.join(self.raw_dir, "processed")
        self.audit_dir = os.path.join(self.raw_dir, "seed_audits")
        self.man_path = os.path.join(self.data_dir, "ingested.json")
        self.cit_path = os.path.join(self.data_dir, "extracted_citations.json")
        self.status_dir = os.path.join(self.data_dir, "status")
        for d in (self.raw_dir, self.proc_dir, self.audit_dir, self.status_dir):
            os.makedirs(d, exist_ok=True)

        for p in (
            patch.object(config, "DATA_DIR", self.data_dir),
            patch.object(config, "PIPELINE_STATUS_PATH", os.path.join(self.data_dir, "pipeline_status.json")),
            patch.object(config, "RAW_DIR", self.raw_dir),
            patch.object(config, "INGESTED_MANIFEST_PATH", self.man_path),
            patch.object(config, "EXTRACTED_CITATIONS_PATH", self.cit_path),
            patch.object(manifest, "MANIFEST_PATH", self.man_path),
            patch.object(seed_audit, "AUDIT_DIR", self.audit_dir),
            patch.object(pipeline_status, "STATUS_PATH_OVERRIDE", None),
        ):
            p.start()
            self.addCleanup(p.stop)
        pipeline_status.clear_status()

    def test_node_level_resume_skips_completed_stages_even_after_seed_moved_to_processed(self):
        """If a run completed discover -> ingest_seed -> extract -> fetch and timed out in
        ingest_refs (after Stage 3 moved seed.pdf to RAW_DIR/processed/), resuming jumps
        straight to ingest_refs -> respond with zero duplicate calls to earlier agents."""
        orig_seed = os.path.join(self.raw_dir, "moved_paper.pdf")
        moved_seed = os.path.join(self.proc_dir, "moved_paper.pdf")
        with open(moved_seed, "wb") as fh:
            fh.write(_minimal_pdf_bytes("moved"))

        manifest.add_many([ingestion.pdf_key(moved_seed)])
        with open(self.cit_path, "w", encoding="utf-8") as fh:
            json.dump([{"title": "Ref 1", "source_file": "moved_paper.pdf"}], fh)

        saved_checkpoint = {
            "query": "topological superconductivity",
            "seed_path": orig_seed,
            "seed_label": "Moved Seed Paper",
            "seed_paths": {orig_seed: "Moved Seed Paper"},
            "references_ok": True,
            "extraction": {"reference_count": 1, "processed": 1, "failed": 0},
            "fetched_keys": ["doi:10.1000/ref1"],
            "completed_nodes": ["discover", "ingest_seed", "extract", "fetch"],
        }

        inputs = {
            "query": "topological superconductivity",
            "workers": 1,
            "force": False,
            "ask": True,
            "audit_citations": False,
            "seed_file": orig_seed,
        }

        with patch.object(orchestrate, "discover", side_effect=AssertionError("discover must be skipped")), \
             patch.object(orchestrate, "ingest_seed", side_effect=AssertionError("ingest_seed must be skipped")), \
             patch.object(orchestrate, "extract", side_effect=AssertionError("extract must be skipped")), \
             patch.object(orchestrate, "fetch", side_effect=AssertionError("fetch must be skipped")), \
             patch.object(orchestrate.agent3_ingestor, "run_ingestor") as mock_ingestor, \
             patch("research_assistant.shared.retrieve.research_answer", return_value={"suggestion": "Synthesized!"}) as mock_ans:
            final = orchestrate.execute_pipeline_run(
                inputs,
                {"configurable": {"thread_id": "resume-node-test"}},
                "topological superconductivity",
                resume_state=saved_checkpoint,
            )

        mock_ingestor.assert_called_once_with(workers=1, force=False, target_keys=["doi:10.1000/ref1"])
        mock_ans.assert_called_once()
        self.assertEqual(final["resumed_from_node"], "ingest_refs")
        self.assertEqual(final["seed_path"], moved_seed)
        self.assertEqual(final["answer"]["suggestion"], "Synthesized!")
        self.assertIn("ingest_refs", final["completed_nodes"])
        self.assertIn("respond", final["completed_nodes"])

    def test_respond_reuses_checkpointed_synthesis_answer_when_resuming_mid_audit(self):
        """If respond finished research_answer() and timed out during audit_seed_citations(),
        on_snapshot saved answer and the resumed run skips research_answer()."""
        seed_pdf = os.path.join(self.proc_dir, "audit_resume.pdf")
        with open(seed_pdf, "wb") as fh:
            fh.write(_minimal_pdf_bytes("audit_resume"))
        manifest.add_many([ingestion.pdf_key(seed_pdf)])
        with open(self.cit_path, "w", encoding="utf-8") as fh:
            json.dump([{"title": "Ref A", "source_file": "audit_resume.pdf"}], fh)

        snapshots: list[dict] = []
        base_ckpt = {
            "query": "graphene",
            "seed_path": seed_pdf,
            "seed_label": "Graphene Seed",
            "seed_paths": {seed_pdf: "Graphene Seed"},
            "references_ok": True,
            "extraction": {"reference_count": 1},
            "fetched_keys": ["doi:10.1/a"],
            "completed_nodes": ["discover", "ingest_seed", "extract", "fetch", "ingest_refs"],
        }
        inputs = {
            "query": "graphene",
            "workers": 1,
            "force": False,
            "ask": True,
            "audit_citations": True,
            "seed_file": seed_pdf,
        }

        # Run 1: research_answer succeeds, then audit_seed_citations raises PipelineTimeoutError
        with patch("research_assistant.shared.retrieve.research_answer", return_value={"suggestion": "Saved synthesis"}) as mock_synth1, \
             patch.object(seed_audit, "get_cached_seed_audit", return_value=None), \
             patch.object(seed_audit, "audit_seed_citations", side_effect=pipeline_status.PipelineTimeoutError("Judge timed out")):
            with self.assertRaises(pipeline_status.PipelineTimeoutError):
                orchestrate.execute_pipeline_run(
                    inputs,
                    {"configurable": {"thread_id": "mid-respond-1"}},
                    "graphene",
                    resume_state=base_ckpt,
                    on_snapshot=lambda snap: snapshots.append(dict(snap)),
                )
            mock_synth1.assert_called_once()

        self.assertTrue(any(s.get("answer") == {"suggestion": "Saved synthesis"} for s in snapshots))
        latest_snap = snapshots[-1]

        # Run 2: resume from latest_snap -> research_answer MUST NOT be called again!
        fake_audit = {"audit_schema_version": 2, "totals": {"total": 1, "judged": 1}, "results": [{"outcome": "judged"}]}
        with patch("research_assistant.shared.retrieve.research_answer", side_effect=AssertionError("synthesis must not re-run")), \
             patch.object(seed_audit, "get_cached_seed_audit", return_value=None), \
             patch.object(seed_audit, "audit_seed_citations", return_value=fake_audit) as mock_audit2:
            final = orchestrate.execute_pipeline_run(
                inputs,
                {"configurable": {"thread_id": "mid-respond-2"}},
                "graphene",
                resume_state=latest_snap,
            )

        mock_audit2.assert_called_once()
        self.assertEqual(final["answer"], {"suggestion": "Saved synthesis"})
        self.assertEqual(final["citation_audit"], fake_audit)


class TestFineGrainedStageCheckpoints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data_dir = os.path.join(self.tmp.name, "data")
        self.raw_dir = os.path.join(self.data_dir, "raw_pdfs")
        self.pulled_dir = os.path.join(self.data_dir, "pulled_pdfs")
        self.audit_dir = os.path.join(self.raw_dir, "seed_audits")
        self.man_path = os.path.join(self.data_dir, "ingested.json")
        self.idx_path = os.path.join(self.data_dir, "paper_index.json")
        self.dl_path = os.path.join(self.data_dir, "downloaded.json")
        self.fail_path = os.path.join(self.data_dir, "failed_downloads.json")
        self.cit_path = os.path.join(self.data_dir, "extracted_citations.json")
        self.lock_path = os.path.join(self.data_dir, ".ingest.lock")
        self.status_dir = os.path.join(self.data_dir, "status")
        for d in (self.raw_dir, self.pulled_dir, self.audit_dir, self.status_dir):
            os.makedirs(d, exist_ok=True)

        for p in (
            patch.object(config, "DATA_DIR", self.data_dir),
            patch.object(config, "PIPELINE_STATUS_PATH", os.path.join(self.data_dir, "pipeline_status.json")),
            patch.object(config, "RAW_DIR", self.raw_dir),
            patch.object(config, "PULLED_PDFS_DIR", self.pulled_dir),
            patch.object(config, "INGESTED_MANIFEST_PATH", self.man_path),
            patch.object(config, "DOWNLOADED_JSON_PATH", self.dl_path),
            patch.object(config, "EXTRACTED_CITATIONS_PATH", self.cit_path),
            patch.object(manifest, "MANIFEST_PATH", self.man_path),
            patch.object(ingestion, "INGEST_LOCK_PATH", self.lock_path),
            patch.object(ingestion, "PAPER_INDEX_PATH", self.idx_path),
            patch.object(ingestion, "PULLED_PDFS_DIR", self.pulled_dir),
            patch.object(ingestion, "DOWNLOADED_JSON_PATH", self.dl_path),
            patch.object(seed_audit, "AUDIT_DIR", self.audit_dir),
            patch.object(seed_audit, "DOWNLOADED_JSON_PATH", self.dl_path),
            patch.object(pipeline_status, "STATUS_PATH_OVERRIDE", None),
        ):
            p.start()
            self.addCleanup(p.stop)
        pipeline_status.clear_status()

    def test_ingest_pdfs_micro_batch_waves_commit_prior_waves_before_timeout(self):
        """With INGEST_CHECKPOINT_BATCH=3 across 7 PDFs, a timeout on PDF #5 leaves Wave 1
        (PDFs 1-3) durably committed in manifest.json, and resuming processes only PDFs 4-7."""
        pdfs = {}
        for idx in range(1, 8):
            p = os.path.join(self.pulled_dir, f"paper_{idx}.pdf")
            with open(p, "wb") as fh:
                fh.write(_minimal_pdf_bytes(f"p{idx}"))
            pdfs[p] = f"Paper {idx}"

        parsed_run1: list[str] = []

        def process_run1(path, label, *a, **kw):
            name = os.path.basename(path)
            parsed_run1.append(name)
            if name == "paper_5.pdf":
                pipeline_status.request_timeout("Simulated timeout during Wave 2")
            return [{"document": ingestion.pdf_key(path), "type": "text", "content": f"Content of {name} " * 8, "page": 1, "citation": label}]

        with patch.object(config, "INGEST_CHECKPOINT_BATCH", 3), \
             patch.object(ingestion, "is_grobid_alive", return_value=False), \
             patch.object(ingestion, "process_pdf", side_effect=process_run1), \
             patch.object(ingestion, "upsert_corpus", side_effect=lambda c: len(c)), \
             patch.object(ingestion, "rebuild_bm25"), \
             patch.object(ingestion, "run_sweep"), \
             patch("research_assistant.shared.docling_extract.release_converters"):
            ingestion.ingest_pdfs(pdfs, workers=1, skip_ingested=True)

        # Wave 1 (papers 1, 2, 3) MUST be committed in manifest; Wave 2 (interrupted at paper 5) MUST NOT be marked!
        committed_after_timeout = set(manifest.load().keys())
        self.assertEqual(committed_after_timeout, {"paper_1.pdf", "paper_2.pdf", "paper_3.pdf"})

        # Clear timeout and resume ingest_pdfs -> only papers 4, 5, 6, 7 are parsed!
        pipeline_status.clear_cancel_request()
        parsed_run2: list[str] = []

        def process_run2(path, label, *a, **kw):
            name = os.path.basename(path)
            parsed_run2.append(name)
            return [{"document": ingestion.pdf_key(path), "type": "text", "content": f"Content of {name} " * 8, "page": 1, "citation": label}]

        with patch.object(config, "INGEST_CHECKPOINT_BATCH", 3), \
             patch.object(ingestion, "is_grobid_alive", return_value=False), \
             patch.object(ingestion, "process_pdf", side_effect=process_run2), \
             patch.object(ingestion, "upsert_corpus", side_effect=lambda c: len(c)), \
             patch.object(ingestion, "rebuild_bm25") as mock_bm25, \
             patch.object(ingestion, "run_sweep"), \
             patch("research_assistant.shared.docling_extract.release_converters"):
            res2 = ingestion.ingest_pdfs(pdfs, workers=1, skip_ingested=True)

        self.assertEqual(parsed_run2, ["paper_4.pdf", "paper_5.pdf", "paper_6.pdf", "paper_7.pdf"])
        self.assertEqual(res2["skipped"], 3)
        self.assertEqual(res2["processed"], 4)
        mock_bm25.assert_called_once()
        self.assertEqual(
            set(manifest.load().keys()),
            {f"paper_{i}.pdf" for i in range(1, 8)},
        )

    def test_seed_audit_incremental_partial_checkpoint_resumes_exact_claim_and_cleans_up(self):
        """audit_seed_citations saves <stem>_audit.partial.json on timeout after claim 3/5,
        resumes at claim 4/5 with zero duplicate LLM calls for claims 1-3, and removes .partial.json."""
        seed_pdf = os.path.join(self.raw_dir, "graphene_seed.pdf")
        with open(seed_pdf, "wb") as fh:
            fh.write(_minimal_pdf_bytes("graphene_seed"))
        tei_path = os.path.join(self.tmp.name, "graphene_seed.tei.xml")
        with open(tei_path, "w", encoding="utf-8") as fh:
            fh.write(SAMPLE_MULTI_CLAIM_TEI)

        dl_manifest = {}
        for idx in range(5):
            ref_pdf = os.path.join(self.pulled_dir, f"ref_b{idx}.pdf")
            with open(ref_pdf, "wb") as fh:
                fh.write(_minimal_pdf_bytes(f"b{idx}"))
            dl_manifest[f"b{idx}"] = {
                "key": f"b{idx}",
                "path": ref_pdf,
                "xml_id": f"b{idx}",
                "cited_by": "graphene_seed.pdf",
                "title": f"Paper {idx}",
            }
        with open(self.dl_path, "w", encoding="utf-8") as fh:
            json.dump(dl_manifest, fh)

        judged_claims_run1: list[str] = []

        def fake_judge_run1(claim, evidence, context=None):
            judged_claims_run1.append(claim)
            if len(judged_claims_run1) == 3:
                pipeline_status.request_timeout("Timeout after 3rd claim")
            return {
                "judgement": "Supports",
                "confidence": "High",
                "evidence_sufficiency": "sufficient",
                "supporting_span": "verified primary excerpt",
                "span_verified": True,
                "span_cites_others": False,
                "reason": "Directly supported by passage.",
                "rubric_violations": [],
                "slots": {"finding": {"assertion": claim[:30], "verdict": "supported"}},
            }

        fake_hits = [
            {
                "text": "This primary passage contains a verified primary excerpt supporting the finding.",
                "chunk_index": 0,
                "rrf_score": 0.9,
                "metadata": {"document": "ref_b0.pdf", "section": "Results"},
            }
        ]

        with patch.object(config, "AUDIT_CHECKPOINT_EVERY", 2), \
             patch.object(seed_audit, "find_tei_for_seed", return_value=tei_path), \
             patch.object(seed_audit, "attach_cited_summaries"), \
             patch.object(seed_audit, "contextualize_citation_queries"), \
             patch.object(seed_audit, "hybrid_search", return_value=list(fake_hits)), \
             patch.object(seed_audit, "_judge_once", side_effect=fake_judge_run1):
            rep1 = seed_audit.audit_seed_citations(
                seed_pdf,
                search_resources=(MagicMock(), MagicMock(), [], []),
                force=False,
                skip_if_cached=True,
                check_uncited=False,
                verify_bibliography=False,
            )

        self.assertEqual(len(judged_claims_run1), 3)
        self.assertIsNotNone(rep1.get("aborted"))
        partial_file = seed_audit.partial_seed_audit_path(seed_pdf)
        self.assertTrue(os.path.isfile(partial_file))

        # Clear timeout and resume with force=False -> ONLY the remaining 2 claims call _judge_once!
        pipeline_status.clear_cancel_request()
        judged_claims_run2: list[str] = []

        def fake_judge_run2(claim, evidence, context=None):
            judged_claims_run2.append(claim)
            return {
                "judgement": "Supports",
                "confidence": "High",
                "evidence_sufficiency": "sufficient",
                "supporting_span": "verified primary excerpt",
                "span_verified": True,
                "span_cites_others": False,
                "reason": "Directly supported on resume.",
                "rubric_violations": [],
                "slots": {"finding": {"assertion": claim[:30], "verdict": "supported"}},
            }

        with patch.object(config, "AUDIT_CHECKPOINT_EVERY", 2), \
             patch.object(seed_audit, "find_tei_for_seed", return_value=tei_path), \
             patch.object(seed_audit, "attach_cited_summaries"), \
             patch.object(seed_audit, "contextualize_citation_queries"), \
             patch.object(seed_audit, "hybrid_search", return_value=list(fake_hits)), \
             patch.object(seed_audit, "_judge_once", side_effect=fake_judge_run2):
            rep2 = seed_audit.audit_seed_citations(
                seed_pdf,
                search_resources=(MagicMock(), MagicMock(), [], []),
                force=False,
                skip_if_cached=True,
                check_uncited=False,
                verify_bibliography=False,
            )

        self.assertEqual(len(judged_claims_run2), 2)
        self.assertEqual(set(judged_claims_run1) & set(judged_claims_run2), set())
        self.assertIsNone(rep2.get("aborted"))
        self.assertEqual(rep2["totals"]["judged"], 5)
        self.assertFalse(os.path.exists(partial_file))

    def test_agent2_fetcher_checkpoints_completed_downloads_on_early_timeout(self):
        """Even if timeout hits after 2 downloads (below the every-5 periodic threshold),
        the finally block checkpoints those 2 downloads to downloaded.json."""
        citations = {
            "references": [
                {"title": "Paper Alpha", "doi": "10.1000/alpha", "source_file": "seed.pdf", "xml_id": "b1"},
                {"title": "Paper Beta", "doi": "10.1000/beta", "source_file": "seed.pdf", "xml_id": "b2"},
                {"title": "Paper Gamma", "doi": "10.1000/gamma", "source_file": "seed.pdf", "xml_id": "b3"},
            ]
        }
        with open(self.cit_path, "w", encoding="utf-8") as fh:
            json.dump(citations, fh)

        fetched_dois: list[str] = []

        def fake_fetch_single_1(key, ref, **kwargs):
            doi = ref.get("doi")
            fetched_dois.append(doi)
            pdf_out = os.path.join(self.pulled_dir, f"{doi.replace('/', '_')}.pdf")
            with open(pdf_out, "wb") as fh:
                fh.write(_minimal_pdf_bytes(doi))
            if len(fetched_dois) == 2:
                pipeline_status.request_timeout("Timeout after 2 downloads")
            rec = {
                "key": key,
                "title": ref["title"],
                "doi": doi,
                "path": pdf_out,
                "evidence_tier": "full_text",
                "provider": "arxiv",
                "fetched_at": "2026-12-16T00:00:00Z",
            }
            return {
                "key": key,
                "ref": ref,
                "label": ref["title"],
                "saved": True,
                "saved_fulltext": True,
                "record": rec,
                "record_path": pdf_out,
                "provider": "arxiv",
                "doi": doi,
                "how": "grobid",
                "reasons": [],
                "is_upgradable_abstract": False,
            }

        with patch.object(agent2_fetcher, "EXTRACTED_CITATIONS_PATH", self.cit_path), \
             patch.object(agent2_fetcher, "DOWNLOADED_JSON_PATH", self.dl_path), \
             patch.object(agent2_fetcher, "FAILED_DOWNLOADS_PATH", self.fail_path), \
             patch.object(agent2_fetcher, "PULLED_PDFS_DIR", self.pulled_dir), \
             patch.object(agent2_fetcher, "PAPER_INDEX_PATH", self.idx_path), \
             patch.object(agent2_fetcher, "run_sweep"), \
             patch.object(agent2_fetcher, "FETCH_WORKERS", 1), \
             patch.object(agent2_fetcher, "_fetch_single_reference", side_effect=fake_fetch_single_1):
            agent2_fetcher.fetch_papers(source_file="seed.pdf", workers=1)

        self.assertEqual(len(fetched_dois), 2)
        with open(self.dl_path, "r", encoding="utf-8") as fh:
            saved_dl = json.load(fh)
        self.assertEqual(len(saved_dl), 2)

        # Resume after clearing timeout -> ONLY Paper Gamma is fetched!
        pipeline_status.clear_cancel_request()
        fetched_dois_resume: list[str] = []

        def fake_fetch_single_2(key, ref, **kwargs):
            doi = ref.get("doi")
            fetched_dois_resume.append(doi)
            pdf_out = os.path.join(self.pulled_dir, f"{doi.replace('/', '_')}.pdf")
            with open(pdf_out, "wb") as fh:
                fh.write(_minimal_pdf_bytes(doi))
            rec = {
                "key": key,
                "title": ref["title"],
                "doi": doi,
                "path": pdf_out,
                "evidence_tier": "full_text",
                "provider": "arxiv",
                "fetched_at": "2026-12-16T00:00:00Z",
            }
            return {
                "key": key,
                "ref": ref,
                "label": ref["title"],
                "saved": True,
                "saved_fulltext": True,
                "record": rec,
                "record_path": pdf_out,
                "provider": "arxiv",
                "doi": doi,
                "how": "grobid",
                "reasons": [],
                "is_upgradable_abstract": False,
            }

        with patch.object(agent2_fetcher, "EXTRACTED_CITATIONS_PATH", self.cit_path), \
             patch.object(agent2_fetcher, "DOWNLOADED_JSON_PATH", self.dl_path), \
             patch.object(agent2_fetcher, "FAILED_DOWNLOADS_PATH", self.fail_path), \
             patch.object(agent2_fetcher, "PULLED_PDFS_DIR", self.pulled_dir), \
             patch.object(agent2_fetcher, "PAPER_INDEX_PATH", self.idx_path), \
             patch.object(agent2_fetcher, "run_sweep"), \
             patch.object(agent2_fetcher, "FETCH_WORKERS", 1), \
             patch.object(agent2_fetcher, "_fetch_single_reference", side_effect=fake_fetch_single_2):
            agent2_fetcher.fetch_papers(source_file="seed.pdf", workers=1)

        self.assertEqual(fetched_dois_resume, ["10.1000/gamma"])

    def test_agent5_batch_citer_and_agent8_verifier_resume_from_partial_sidecars(self):
        """Draft citing and draft verification each checkpoint per-item progress on timeout
        and resume without repeating completed items."""
        draft_path = os.path.join(self.tmp.name, "draft.txt")
        out_path = os.path.join(self.tmp.name, "draft_cited.txt")
        sentences = [
            "Suspended graphene exhibits ballistic transport over micron distances.",
            "Hexagonal boron nitride substrates reduce charge puddle disorder significantly.",
            "Magic-angle twisted bilayer graphene hosts correlated insulating states.",
        ]
        with open(draft_path, "w", encoding="utf-8") as fh:
            fh.write(" ".join(sentences))

        cited_calls_run1: list[str] = []

        def fake_cite_run1(sentence, resources, key_registry, **kwargs):
            cited_calls_run1.append(sentence)
            key_registry.setdefault("Paper Source A", "cite_1")
            if len(cited_calls_run1) == 2:
                pipeline_status.request_timeout("Citer timed out after sentence 2")
            return agent5_batch_citer.CiteResult(
                original=sentence,
                cited_text=f"{sentence[:-1]} \\cite{{cite_1}}.",
                keys=["cite_1"],
                candidates=[{"key": "cite_1", "citation": "Paper Source A", "document": "a.pdf"}],
                reasoning="Supported.",
            )

        with patch.object(agent5_batch_citer, "LLM_BACKEND", "ollama"), \
             patch.object(agent5_batch_citer, "CITATION_CITER_CONTEXTUALIZE", False), \
             patch.object(agent5_batch_citer, "_batch_needs_citation", return_value=[True, True, True]), \
             patch.object(agent5_batch_citer, "cite_sentence", side_effect=fake_cite_run1):
            with self.assertRaises(pipeline_status.PipelineTimeoutError):
                agent5_batch_citer.run_batch_citer(
                    draft_path, out_path, search_resources=(MagicMock(), None, [], []), resume=True
                )

        partial_cite = sidecar_path(out_path, "_cite_partial.json")
        self.assertTrue(os.path.isfile(partial_cite))
        self.assertEqual(len(cited_calls_run1), 2)

        # Resume run_batch_citer -> _batch_needs_citation is skipped and ONLY sentence 3 calls cite_sentence!
        pipeline_status.clear_cancel_request()
        cited_calls_run2: list[str] = []

        def fake_cite_run2(sentence, resources, key_registry, **kwargs):
            cited_calls_run2.append(sentence)
            key_registry.setdefault("Paper Source A", "cite_1")
            return agent5_batch_citer.CiteResult(
                original=sentence,
                cited_text=f"{sentence[:-1]} \\cite{{cite_1}}.",
                keys=["cite_1"],
                candidates=[{"key": "cite_1", "citation": "Paper Source A", "document": "a.pdf"}],
                reasoning="Supported on resume.",
            )

        with patch.object(agent5_batch_citer, "LLM_BACKEND", "ollama"), \
             patch.object(agent5_batch_citer, "CITATION_CITER_CONTEXTUALIZE", False), \
             patch.object(agent5_batch_citer, "_batch_needs_citation", side_effect=AssertionError("needs_cite must be restored")), \
             patch.object(agent5_batch_citer, "cite_sentence", side_effect=fake_cite_run2):
            written = agent5_batch_citer.run_batch_citer(
                draft_path, out_path, search_resources=(MagicMock(), None, [], []), resume=True
            )

        self.assertEqual(written, out_path)
        self.assertEqual(cited_calls_run2, [sentences[2]])
        self.assertFalse(os.path.exists(partial_cite))

        # Now test Agent 8 verify_draft partial checkpoint + resume on the cited output!
        evidence_path = sidecar_path(out_path, "_citation_evidence.json")
        with open(evidence_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "cite_1": {
                        "key": "cite_1",
                        "citation_source": "Paper Source A",
                        "document": "a.pdf",
                        "chunk_index": 0,
                        "evidence": "Primary passage confirming all three graphene claims.",
                    }
                },
                fh,
            )

        ver_calls_1: list[str] = []

        def fake_ver_judge_1(claim, evidence, context=None):
            ver_calls_1.append(claim)
            if len(ver_calls_1) == 2:
                pipeline_status.request_timeout("Verifier timed out after pair 2")
            return {
                "judgement": "Supports",
                "model_judgement": "Supports",
                "confidence": "High",
                "evidence_sufficiency": "sufficient",
                "supporting_span": "Primary passage confirming",
                "span_verified": True,
                "span_cites_others": False,
                "reason": "Verified.",
                "rubric_violations": [],
                "rubric_mismatch": False,
                "slots": {},
            }

        with patch.object(agent8_verifier, "_judge_once", side_effect=fake_ver_judge_1):
            with self.assertRaises(pipeline_status.PipelineTimeoutError):
                agent8_verifier.verify_draft(out_path, concurrency=1, resume=True)

        partial_ver = sidecar_path(out_path, "_verification_partial.json")
        self.assertTrue(os.path.isfile(partial_ver))
        self.assertEqual(len(ver_calls_1), 2)

        pipeline_status.clear_cancel_request()
        ver_calls_2: list[str] = []

        def fake_ver_judge_2(claim, evidence, context=None):
            ver_calls_2.append(claim)
            return {
                "judgement": "Supports",
                "model_judgement": "Supports",
                "confidence": "High",
                "evidence_sufficiency": "sufficient",
                "supporting_span": "Primary passage confirming",
                "span_verified": True,
                "span_cites_others": False,
                "reason": "Verified on resume.",
                "rubric_violations": [],
                "rubric_mismatch": False,
                "slots": {},
            }

        with patch.object(agent8_verifier, "_judge_once", side_effect=fake_ver_judge_2):
            ver_rep = agent8_verifier.verify_draft(out_path, concurrency=1, resume=True)

        self.assertEqual(len(ver_calls_2), 1)
        self.assertEqual(ver_rep["totals"]["judged"], 3)
        self.assertFalse(os.path.exists(partial_ver))

    def test_task_runner_resumes_completed_waves_from_workspace_checkpoint(self):
        """TaskRunner skips completed tasks with matching SHA-256 outputs on resume,
        and re-executes if an output file was corrupted/modified."""
        ws_dir = os.path.join(self.tmp.name, "task_workspace")
        t1 = Task(
            task_id="t1",
            title="Prepare dataset",
            category=TaskCategory.DATA_PREPROCESSING,
            description="Generate dataset.csv",
            assigned_role=AgentRole.DATA_ENGINEER,
            outputs=["dataset.csv"],
        )
        t2 = Task(
            task_id="t2",
            title="Evaluate metrics",
            category=TaskCategory.METRIC_EVALUATION,
            description="Compute metrics.json from dataset.csv",
            assigned_role=AgentRole.EVALUATION_AGENT,
            dependencies=["t1"],
            inputs=["dataset.csv"],
            outputs=["metrics.json"],
        )
        graph1 = TaskGraph(paper_id="arxiv:2501.00001", paper_title="Test DAG", tasks=[t1, t2])
        runner1 = TaskRunner(graph1, workspace_dir=ws_dir, mode=ExecutionMode.SIMULATION, resume=True)

        executed_ids_1: list[str] = []
        orig_exec_1 = runner1._execute_task

        def spy_exec_1(task):
            executed_ids_1.append(task.task_id)
            res = orig_exec_1(task)
            if task.task_id == "t1":
                pipeline_status.request_timeout("Timeout after t1")
            return res

        with patch.object(runner1, "_execute_task", side_effect=spy_exec_1):
            with self.assertRaises(pipeline_status.PipelineTimeoutError):
                runner1.execute()

        self.assertEqual(executed_ids_1, ["t1"])
        self.assertTrue(os.path.isfile(os.path.join(ws_dir, ".task_checkpoint.json")))

        # Fresh TaskGraph instance (simulating process restart) resumes in same workspace_dir -> skips t1, runs only t2!
        pipeline_status.clear_cancel_request()
        t1_fresh = Task.from_dict(t1.to_dict())
        t1_fresh.status = TaskStatus.PENDING
        t2_fresh = Task.from_dict(t2.to_dict())
        graph2 = TaskGraph(paper_id="arxiv:2501.00001", paper_title="Test DAG", tasks=[t1_fresh, t2_fresh])
        runner2 = TaskRunner(graph2, workspace_dir=ws_dir, mode=ExecutionMode.SIMULATION, resume=True)

        executed_ids_2: list[str] = []
        orig_exec_2 = runner2._execute_task

        def spy_exec_2(task):
            executed_ids_2.append(task.task_id)
            return orig_exec_2(task)

        with patch.object(runner2, "_execute_task", side_effect=spy_exec_2):
            report = runner2.execute()

        self.assertEqual(executed_ids_2, ["t2"])
        self.assertEqual(report.completed_count, 2)


class TestUiTimeoutRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data_dir = os.path.join(self.tmp.name, "data")
        self.raw_dir = os.path.join(self.data_dir, "raw_pdfs")
        self.audit_dir = os.path.join(self.raw_dir, "seed_audits")
        os.makedirs(self.audit_dir, exist_ok=True)
        for p in (
            patch.object(config, "DATA_DIR", self.data_dir),
            patch.object(config, "PIPELINE_STATUS_PATH", os.path.join(self.data_dir, "pipeline_status.json")),
            patch.object(config, "RAW_DIR", self.raw_dir),
            patch.object(seed_audit, "AUDIT_DIR", self.audit_dir),
        ):
            p.start()
            self.addCleanup(p.stop)
        run_jobs._reset_registry_for_tests()
        self.addCleanup(run_jobs._reset_registry_for_tests)

    def test_ephemeral_tmp_seed_is_persisted_into_job_inputs_dir(self):
        from research_assistant.ui import jobs as ui_jobs

        tmp_upload = os.path.join(self.tmp.name, "ephemeral_upload.pdf")
        with open(tmp_upload, "wb") as fh:
            fh.write(_minimal_pdf_bytes("ephemeral"))

        persisted = ui_jobs._stage_ephemeral_seed_for_job(tmp_upload, "job-abc")
        self.assertNotEqual(persisted, tmp_upload)
        self.assertFalse(os.path.exists(tmp_upload))
        self.assertTrue(os.path.isfile(persisted))
        self.assertTrue(persisted.startswith(run_jobs.job_inputs_dir("job-abc")))

    def test_handle_job_state_renders_resume_button_for_timed_out_run(self):
        import streamlit as st
        from research_assistant.ui import jobs as ui_jobs

        seed_pdf = os.path.join(self.raw_dir, "ui_timed_out.pdf")
        with open(seed_pdf, "wb") as fh:
            fh.write(_minimal_pdf_bytes("ui"))

        jid = run_jobs.job_id_for("ui_timed_out.pdf")
        run_jobs.save_run(
            jid,
            {"seed_path": seed_pdf, "completed_nodes": ["discover", "ingest_seed"]},
            "ui_timed_out.pdf",
            origin="idea",
            state="timed_out",
            error="Stage watchdog timed out after 1800s",
            metadata={
                "inputs": {"query": "quantum", "seed_file": seed_pdf, "ask": True},
                "seed_file_path": seed_pdf,
                "label": "quantum",
            },
            interrupted={"stage_label": "Fetching referenced papers", "current_step": 4, "total_steps": 5},
        )

        st.session_state["active_job"] = jid
        self.addCleanup(lambda: st.session_state.pop("active_job", None))

        with patch.object(ui_jobs.st, "container"), \
             patch.object(ui_jobs.st, "warning") as mock_warn, \
             patch.object(ui_jobs.st, "caption"), \
             patch.object(ui_jobs.st, "markdown"), \
             patch.object(ui_jobs.st, "write"), \
             patch.object(ui_jobs.st, "columns", return_value=(MagicMock(), MagicMock())), \
             patch.object(ui_jobs.st, "button", return_value=False) as mock_btn:
            handled = ui_jobs._handle_job_state("idea")

        self.assertTrue(handled)
        mock_warn.assert_called_once()
        self.assertIn("timed out", mock_warn.call_args[0][0].lower())
        btn_labels = [c[0][0] for c in mock_btn.call_args_list]
        self.assertIn("▶️ Resume from Point of Timeout", btn_labels)
        self.assertIn("Restart Pipeline from Beginning", btn_labels)


if __name__ == "__main__":
    unittest.main()
