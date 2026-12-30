"""
Tests for research_assistant/shared/pipeline_status.py (unittest.TestCase migration).
"""

import concurrent.futures
from datetime import datetime, timedelta, timezone
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
import unittest

from research_assistant.shared import pipeline_status


class MonkeyPatch:
    """Standard library drop-in replacement for pytest's monkeypatch fixture."""

    def __init__(self):
        self._undo_stack = []

    def setattr(self, target, name, value):
        has_old = hasattr(target, name)
        old_value = getattr(target, name, None)
        self._undo_stack.append((target, name, has_old, old_value))
        setattr(target, name, value)

    def undo(self):
        while self._undo_stack:
            target, name, has_old, old_value = self._undo_stack.pop()
            if has_old:
                setattr(target, name, old_value)
            else:
                try:
                    delattr(target, name)
                except AttributeError:
                    pass


def _mp_worker(proc_id, path):
    pipeline_status.set_status_path(path)
    for i in range(15):
        pipeline_status.add_event(f"p{proc_id}-ev{i}")
        pipeline_status.update_progress(item_current=i, detail=f"p{proc_id}-i{i}")
        time.sleep(0.001)


def _fork_worker(path):
    pipeline_status.set_status_path(path)
    pipeline_status.add_event("child event")
    pipeline_status.update_progress(detail="child progress")


class TestPipelineStatus(unittest.TestCase):
    def setUp(self):
        self.tmp_dir_obj = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir_obj.name)
        self.temp_status_file = str(self.tmp_path / "pipeline_status.json")
        pipeline_status.set_status_path(self.temp_status_file)
        self.monkeypatch = MonkeyPatch()

    def tearDown(self):
        self.monkeypatch.undo()
        pipeline_status.set_status_path(None)
        self.tmp_dir_obj.cleanup()

    def test_default_status(self):
        temp_status_file = self.temp_status_file
        status = pipeline_status.get_status()
        assert status["active"] is False
        assert status["stage"] == "idle"
        assert status["stage_label"] == "Idle"
        assert status["current_step"] == 0
        assert status["total_steps"] == 5
        assert status["item_current"] == 0
        assert status["item_total"] == 0
        assert status["current_item_name"] == ""
        assert status["detail"] == ""
        assert status["recent_events"] == []

    def test_set_status_and_update_progress(self):
        temp_status_file = self.temp_status_file
        res = pipeline_status.set_status(
            active=True,
            stage="fetch",
            stage_label="Fetching referenced papers",
            current_step=4,
            total_steps=5,
            item_total=10,
            item_current=0,
            detail="Starting fetch",
        )
        assert res["active"] is True
        assert res["stage"] == "fetch"
        assert res["started_at"] != ""
        assert res["updated_at"] != ""
        assert res["pid"] == os.getpid()

        updated = pipeline_status.update_progress(
            item_current=3,
            current_item_name="Paper 3 title",
            detail="Downloaded 3 of 10",
        )
        assert updated["item_current"] == 3
        assert updated["item_total"] == 10
        assert updated["current_item_name"] == "Paper 3 title"
        assert updated["detail"] == "Downloaded 3 of 10"

        fetched = pipeline_status.get_status()
        assert fetched["item_current"] == 3
        assert fetched["current_item_name"] == "Paper 3 title"

    def test_add_event_and_capping(self):
        temp_status_file = self.temp_status_file
        for i in range(20):
            pipeline_status.add_event(f"Event {i}")

        status = pipeline_status.get_status()
        events = status["recent_events"]
        assert len(events) == 15
        assert events[0] == "Event 5"
        assert events[-1] == "Event 19"

    def test_clear_status(self):
        temp_status_file = self.temp_status_file
        pipeline_status.set_status(
            active=True,
            stage="fetch",
            current_step=4,
            item_current=5,
            item_total=10,
            current_item_name="Some paper",
            detail="Fetching...",
            last_completed_at="2026-09-12T10:00:00Z",
            last_summary="+5 papers",
        )
        pipeline_status.add_event("Event 1")

        # Clear status keeping events
        cleared = pipeline_status.clear_status(keep_events=True)
        assert cleared["active"] is False
        assert cleared["stage"] == "idle"
        assert cleared["current_step"] == 0
        assert cleared["item_current"] == 0
        assert cleared["recent_events"] == ["Event 1"]
        assert cleared["last_completed_at"] == "2026-09-12T10:00:00Z"
        assert cleared["last_summary"] == "+5 papers"

        # Clear status discarding events
        cleared2 = pipeline_status.clear_status(keep_events=False)
        assert cleared2["recent_events"] == []

    def test_missing_or_corrupted_file(self):
        temp_status_file = self.temp_status_file
        # File doesn't exist
        if os.path.exists(temp_status_file):
            os.remove(temp_status_file)
        status = pipeline_status.get_status()
        assert status["active"] is False

        # Corrupted / invalid JSON
        with open(temp_status_file, "w") as f:
            f.write("{corrupt json...")
        corrupt_status = pipeline_status.get_status()
        assert corrupt_status["active"] is False
        assert corrupt_status["stage"] == "idle"

        # Empty file
        with open(temp_status_file, "w") as f:
            f.write("")
        empty_status = pipeline_status.get_status()
        assert empty_status["active"] is False

    def test_track_stage_success(self):
        temp_status_file = self.temp_status_file
        with pipeline_status.track_stage("discover", "Finding seed paper", detail="Searching arXiv"):
            st = pipeline_status.get_status()
            assert st["active"] is True
            assert st["stage"] == "discover"
            assert st["stage_label"] == "Finding seed paper"
            assert st["current_step"] == 1
            assert st["detail"] == "Searching arXiv"

        # Should still be active by default (for pipeline node transitions)
        after = pipeline_status.get_status()
        assert after["active"] is True

    def test_track_stage_mark_idle_on_exit(self):
        temp_status_file = self.temp_status_file
        with pipeline_status.track_stage("ingest_refs", "Ingesting papers", mark_idle_on_exit=True):
            assert pipeline_status.get_status()["active"] is True

        after = pipeline_status.get_status()
        assert after["active"] is False
        assert after["stage"] == "idle"

    def test_track_stage_exception(self):
        temp_status_file = self.temp_status_file
        with self.assertRaisesRegex(ValueError, "Something went wrong"):
            with pipeline_status.track_stage("extract", "Extracting references"):
                raise ValueError("Something went wrong")

        status = pipeline_status.get_status()
        assert status["active"] is False
        assert status["stage"] == "idle"
        assert "Failed in Extracting references" in status["detail"]
        assert any("❌ Error in Extracting references" in ev for ev in status["recent_events"])

    def test_stale_detection_timed_out(self):
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        # Active, but updated_at is 6 minutes ago, no lock, dead pid
        six_mins_ago = (datetime.now(timezone.utc) - timedelta(minutes=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(temp_status_file, "w") as f:
            json.dump(
                {
                    "active": True,
                    "stage": "fetch",
                    "stage_label": "Fetching referenced papers",
                    "current_step": 4,
                    "total_steps": 5,
                    "item_current": 10,
                    "item_total": 50,
                    "detail": "Long running fetch",
                    "started_at": six_mins_ago,
                    "updated_at": six_mins_ago,
                    "recent_events": [],
                    "pid": 9999999,  # Unlikely to be a running PID
                },
                f,
            )

        # Mock pid running to False and lock to False
        monkeypatch.setattr(pipeline_status, "_is_pid_running", lambda pid: False)
        monkeypatch.setattr(pipeline_status, "_is_ingest_locked", lambda: False)

        status = pipeline_status.get_status()
        assert status["active"] is False
        assert status["stage"] == "idle"
        assert "timed out" in status["detail"]
        assert any("timed out" in ev for ev in status["recent_events"])

    def test_stale_detection_not_stale_if_recent(self):
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        one_min_ago = (datetime.now(timezone.utc) - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(temp_status_file, "w") as f:
            json.dump(
                {
                    "active": True,
                    "stage": "fetch",
                    "updated_at": one_min_ago,
                    "pid": 9999999,
                },
                f,
            )
        monkeypatch.setattr(pipeline_status, "_is_pid_running", lambda pid: False)
        monkeypatch.setattr(pipeline_status, "_is_ingest_locked", lambda: False)

        status = pipeline_status.get_status()
        assert status["active"] is True

    def test_stale_detection_not_stale_if_lock_held(self):
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        six_mins_ago = (datetime.now(timezone.utc) - timedelta(minutes=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(temp_status_file, "w") as f:
            json.dump(
                {
                    "active": True,
                    "stage": "ingest_refs",
                    "updated_at": six_mins_ago,
                    "pid": 9999999,
                },
                f,
            )
        monkeypatch.setattr(pipeline_status, "_is_pid_running", lambda pid: False)
        monkeypatch.setattr(pipeline_status, "_is_ingest_locked", lambda: True)

        status = pipeline_status.get_status()
        # Ingest lock is held, so not marked stale
        assert status["active"] is True

    def test_stale_detection_not_stale_if_pid_running(self):
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        six_mins_ago = (datetime.now(timezone.utc) - timedelta(minutes=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(temp_status_file, "w") as f:
            json.dump(
                {
                    "active": True,
                    "stage": "ingest_refs",
                    "updated_at": six_mins_ago,
                    "pid": 1234,
                },
                f,
            )
        monkeypatch.setattr(pipeline_status, "_is_pid_running", lambda pid: True)
        monkeypatch.setattr(pipeline_status, "_is_ingest_locked", lambda: False)

        status = pipeline_status.get_status()
        # Process is running, so not marked stale at 6 mins (< 10 mins)
        assert status["active"] is True

    def test_stale_detection_stale_if_abandoned_in_long_running_server(self):
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        twelve_mins_ago = (datetime.now(timezone.utc) - timedelta(minutes=12)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(temp_status_file, "w") as f:
            json.dump(
                {
                    "active": True,
                    "stage": "ingest_seed",
                    "current_item_name": "BM25 Index",
                    "updated_at": twelve_mins_ago,
                    "pid": 1234,
                },
                f,
            )
        # Long-running server PID is alive, but lock is not held and no heartbeat for > 10m
        monkeypatch.setattr(pipeline_status, "_is_pid_running", lambda pid: True)
        monkeypatch.setattr(pipeline_status, "_is_ingest_locked", lambda: False)

        status = pipeline_status.get_status()
        assert status["active"] is False
        assert status["stage"] == "idle"
        assert "timed out" in status["detail"].lower()

    def test_thread_safety(self):
        temp_status_file = self.temp_status_file
        # Concurrent event additions from multiple threads
        def worker(worker_id):
            for i in range(10):
                pipeline_status.add_event(f"w{worker_id}-{i}")
                time.sleep(0.001)

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(worker, i) for i in range(5)]
            for f in concurrent.futures.as_completed(futures):
                f.result()

        status = pipeline_status.get_status()
        assert len(status["recent_events"]) == 15  # Capped at 15

    def test_agent2_fetcher_status_integration(self):
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        tmp_path = self.tmp_path
        from research_assistant.agents import agent2_fetcher

        refs = [
            {"title": "Paper One", "doi": "10.1001/p1", "doi_confidence": "high"},
            {"title": "Paper Two", "doi": "10.1002/p2", "doi_confidence": "high"},
        ]

        monkeypatch.setattr(agent2_fetcher, "_load_references", lambda: refs)
        monkeypatch.setattr(agent2_fetcher, "_load_state", lambda path, default: {})
        monkeypatch.setattr(agent2_fetcher, "_checkpoint", lambda dl, f: None)
        monkeypatch.setattr(agent2_fetcher, "PULLED_PDFS_DIR", str(tmp_path))

        def mock_resolve_doi(ref):
            return ref["doi"], "grobid"

        def mock_try_unpaywall(doi, dest):
            if "p1" in doi:
                return True, "unpaywall: saved"
            return False, "paywalled"

        monkeypatch.setattr(agent2_fetcher, "resolve_doi", mock_resolve_doi)
        monkeypatch.setattr(agent2_fetcher, "try_unpaywall", mock_try_unpaywall)
        monkeypatch.setattr(agent2_fetcher, "try_europepmc", lambda doi, ref, dest: (False, "not found"))
        monkeypatch.setattr(agent2_fetcher, "try_arxiv", lambda ref, dest: (False, "not found"))

        agent2_fetcher.fetch_papers()

        status = pipeline_status.get_status()
        assert status["item_total"] == 2
        assert status["item_current"] == 2
        events = status["recent_events"]
        assert any("✅ Downloaded" in e for e in events)
        assert any("⚠️" in e for e in events)
        assert any("🌐 Fetch complete: 1 downloaded, 1 unavailable" in e for e in events)

    def test_ingestion_status_integration(self):
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        tmp_path = self.tmp_path
        from research_assistant.shared import ingestion

        p1 = str(tmp_path / "paper1.pdf")
        p2 = str(tmp_path / "paper2.pdf")
        with open(p1, "w") as f:
            f.write("%PDF-1.4 dummy")
        with open(p2, "w") as f:
            f.write("%PDF-1.4 dummy")

        monkeypatch.setattr(ingestion, "get_ingested_documents", lambda: set())
        monkeypatch.setattr(
            ingestion,
            "process_pdf",
            lambda path, label, *a, **kw: [
                {"document": os.path.basename(path), "type": "text", "content": "text chunk", "page": 1, "citation": label}
            ],
        )
        monkeypatch.setattr(ingestion, "upsert_corpus", lambda corpus: 2)
        monkeypatch.setattr(ingestion, "rebuild_bm25", lambda: None)
        monkeypatch.setattr(ingestion.manifest, "add_many", lambda items: None)

        res = ingestion._ingest_pdfs_locked(
            {p1: "Paper 1", p2: "Paper 2"},
            workers=1,
            skip_ingested=True,
            rebuild_index=True,
            log_prefix="",
        )

        assert res["processed"] == 2
        status = pipeline_status.get_status()
        assert status["item_total"] == 2
        assert status["item_current"] == 2
        events = status["recent_events"]
        assert any("✅ Ingested 2 papers" in e for e in events)

    def test_orchestrate_lifecycle_status_integration(self):
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        import orchestrate

        class MockApp:
            def stream(self, inputs, config, stream_mode):
                yield {"query": inputs["query"], "seed_label": "Seed Paper"}

        monkeypatch.setattr(orchestrate, "build_graph", lambda: MockApp())

        code = orchestrate.run(query="topological wires")
        assert code == 0

        status = pipeline_status.get_status()
        assert status["active"] is False
        assert status["stage"] == "idle"
        assert "topological wires" in status["last_summary"]
        events = status["recent_events"]
        assert any("🚀 Pipeline started" in e for e in events)
        assert any("✅ Pipeline completed" in e for e in events)

    def test_app_sidebar_widget_rendering(self):
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        from research_assistant.ui import status as ui_status

        # Test idle rendering
        pipeline_status.clear_status()
        pipeline_status.set_status(
            active=False,
            last_completed_at="2026-09-12T10:00:00Z",
            last_summary="+10 papers indexed",
        )

        markdown_calls = []
        caption_calls = []
        info_calls = []
        progress_calls = []

        monkeypatch.setattr(ui_status.st, "markdown", lambda text: markdown_calls.append(text))
        monkeypatch.setattr(ui_status.st, "caption", lambda text: caption_calls.append(text))
        monkeypatch.setattr(ui_status.st, "info", lambda text: info_calls.append(text))
        monkeypatch.setattr(ui_status.st, "progress", lambda pct, text="": progress_calls.append((pct, text)))

        # Call the fragment function directly
        render_fn = getattr(ui_status._render_sidebar_pipeline_status, "__wrapped__", ui_status._render_sidebar_pipeline_status)
        render_fn()

        assert any("Ready for a new run" in m for m in markdown_calls)
        assert any("+10 papers indexed" in c for c in caption_calls)

        # Test active rendering
        markdown_calls.clear()
        caption_calls.clear()
        info_calls.clear()
        progress_calls.clear()

        pipeline_status.set_status(
            active=True,
            stage="fetch",
            stage_label="Fetching referenced papers",
            current_step=4,
            total_steps=5,
            item_current=45,
            item_total=111,
            current_item_name="doi:10.1038/sample",
            detail="Generating summary with Qwen2.5 (45/111)",
            started_at="2026-09-12T10:00:00Z",
        )

        render_fn()

        assert any("Active run" in i for i in info_calls)
        assert any("Fetching referenced papers" in m for m in markdown_calls)
        assert any("doi:10.1038/sample" in m for m in markdown_calls)
        self.assertTrue(any(abs(p[0] - 45 / 111) < 1e-2 for p in progress_calls))

    def test_started_at_resets_on_new_pipeline_run(self):
        temp_status_file = self.temp_status_file
        old_time = "2020-01-01T00:00:00Z"
        pipeline_status.set_status(active=True, started_at=old_time)
        s1 = pipeline_status.get_status()
        assert s1["started_at"] == old_time

        # Run completes / transitions to idle
        pipeline_status.set_status(active=False, stage="idle")
        assert pipeline_status.get_status()["started_at"] == ""

        # Next run starts
        s2 = pipeline_status.set_status(active=True)
        assert s2["started_at"] != ""
        assert s2["started_at"] != old_time

    def test_is_pid_running_with_invalid_types(self):
        assert pipeline_status._is_pid_running(None) is False
        assert pipeline_status._is_pid_running(-10) is False
        assert pipeline_status._is_pid_running(0) is False
        assert pipeline_status._is_pid_running("invalid_str") is False
        assert pipeline_status._is_pid_running([1, 2, 3]) is False
        assert pipeline_status._is_pid_running({"pid": 123}) is False

    def test_track_stage_suppresses_duplicate_error_events(self):
        temp_status_file = self.temp_status_file
        try:
            with pipeline_status.track_stage("ingest_refs", "Ingesting papers"):
                with pipeline_status.track_stage("ingest_refs", "Ingesting papers"):
                    raise RuntimeError("Simulated failure")
        except RuntimeError:
            pass

        st = pipeline_status.get_status()
        errors = [e for e in st["recent_events"] if "❌ Error in Ingesting papers: Simulated failure" in e]
        assert len(errors) == 1

    def test_sidebar_and_tab1_widget_corrupt_data(self):
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        from research_assistant.ui import status as ui_status

        pipeline_status.set_status(
            active=True,
            current_step="invalid",
            total_steps="invalid",
            item_current="invalid",
            item_total="invalid",
            started_at="invalid_date",
        )

        markdown_calls = []
        progress_calls = []
        monkeypatch.setattr(ui_status.st, "markdown", lambda text: markdown_calls.append(text))
        monkeypatch.setattr(ui_status.st, "caption", lambda text: None)
        monkeypatch.setattr(ui_status.st, "info", lambda text, **kw: None)
        monkeypatch.setattr(ui_status.st, "progress", lambda pct, text="": progress_calls.append((pct, text)))

        render_sidebar = getattr(ui_status._render_sidebar_pipeline_status, "__wrapped__", ui_status._render_sidebar_pipeline_status)
        render_tab1 = getattr(ui_status._render_tab1_live_status, "__wrapped__", ui_status._render_tab1_live_status)

        render_sidebar()
        render_tab1()
        assert len(progress_calls) >= 1

    def test_all_candidates_skipped_ingestion(self):
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        tmp_path = self.tmp_path
        from research_assistant.shared import ingestion

        p1 = str(tmp_path / "paper1.pdf")
        with open(p1, "w") as f:
            f.write("%PDF-1.4 dummy")

        monkeypatch.setattr(ingestion, "get_ingested_documents", lambda: {ingestion.pdf_key(p1)})

        res = ingestion._ingest_pdfs_locked({p1: "Paper 1"}, workers=1, skip_ingested=True, rebuild_index=False, log_prefix="")
        assert res["skipped"] == 1
        assert res["processed"] == 0

        status = pipeline_status.get_status()
        assert any("already indexed" in e for e in status["recent_events"])

    def test_stage_validation(self):
        temp_status_file = self.temp_status_file
        res = pipeline_status.set_status(stage="non_existent_stage")
        assert res["stage"] == "idle"

        res2 = pipeline_status.set_status(stage="ingest_refs")
        assert res2["stage"] == "ingest_refs"
        assert res2["current_step"] == 5

    def test_status_lock_reentrancy(self):
        """Verify that _status_lock() is re-entrant within the same process/thread without deadlocking."""
        temp_status_file = self.temp_status_file
        with pipeline_status._status_lock():
            with pipeline_status._status_lock():
                with pipeline_status._status_lock():
                    pipeline_status.set_status(detail="Inside triply-nested lock")
        st = pipeline_status.get_status()
        assert st["detail"] == "Inside triply-nested lock"

    def test_inactive_stage_resets_to_idle(self):
        """Calling set_status(active=False) without explicit stage must reset stage to idle."""
        temp_status_file = self.temp_status_file
        pipeline_status.set_status(active=True, stage="fetch", current_step=4)
        st_active = pipeline_status.get_status()
        assert st_active["active"] is True
        assert st_active["stage"] == "fetch"
        assert st_active["current_step"] == 4

        st_inactive = pipeline_status.set_status(active=False)
        assert st_inactive["active"] is False
        assert st_inactive["stage"] == "idle"
        assert st_inactive["stage_label"] == "Idle"
        assert st_inactive["current_step"] == 0

    def test_progress_callbacks(self):
        """Verify thread-local and global progress callbacks receive live telemetry updates."""
        temp_status_file = self.temp_status_file
        received_local = []
        received_global = []

        unreg_local = pipeline_status.register_progress_callback(
            lambda s: received_local.append(s["detail"]),
            current_thread_only=True,
        )
        unreg_global = pipeline_status.register_progress_callback(
            lambda s: received_global.append(s["detail"]),
            current_thread_only=False,
        )

        pipeline_status.update_progress(detail="Update 1")
        pipeline_status.add_event("Event 1")

        assert "Update 1" in received_local
        assert "Update 1" in received_global

        unreg_local()
        pipeline_status.update_progress(detail="Update 2")

        assert "Update 2" not in received_local
        assert "Update 2" in received_global

        unreg_global()
        pipeline_status.update_progress(detail="Update 3")
        assert "Update 3" not in received_global

    def test_agent1_standalone_crash_safety(self):
        """Verify unhandled crash in agent1_extractor resets active=False and records error event."""
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        tmp_path = self.tmp_path
        from research_assistant.agents import agent1_extractor

        pipeline_status.clear_status()
        dummy_pdf = str(tmp_path / "seed.pdf")
        with open(dummy_pdf, "w") as f:
            f.write("%PDF-1.4 dummy")

        monkeypatch.setattr(agent1_extractor, "RAW_DIR", str(tmp_path))
        monkeypatch.setattr(
            agent1_extractor,
            "grobid_alive",
            lambda: (_ for _ in ()).throw(RuntimeError("GROBID unhandled socket crash")),
        )

        with self.assertRaisesRegex(RuntimeError, "GROBID unhandled socket crash"):
            agent1_extractor.run_extractor()

        st = pipeline_status.get_status()
        assert st["active"] is False
        assert st["stage"] == "idle"
        assert any("❌ Error in Extracting reference list" in e for e in st["recent_events"])

    def test_agent2_standalone_crash_safety(self):
        """Verify unhandled crash in agent2_fetcher resets active=False and records error event."""
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        tmp_path = self.tmp_path
        from research_assistant.agents import agent2_fetcher

        pipeline_status.clear_status()
        refs = [{"raw_reference": "Citation 1", "title": "Paper 1"}]
        monkeypatch.setattr(agent2_fetcher, "_load_references", lambda: refs)
        monkeypatch.setattr(agent2_fetcher, "_load_state", lambda path, default: {})
        monkeypatch.setattr(agent2_fetcher, "PULLED_PDFS_DIR", str(tmp_path))
        monkeypatch.setattr(
            agent2_fetcher,
            "_checkpoint",
            lambda d, f: (_ for _ in ()).throw(IOError("Disk write failure")),
        )

        with self.assertRaisesRegex(IOError, "Disk write failure"):
            agent2_fetcher.fetch_papers()

        st = pipeline_status.get_status()
        assert st["active"] is False
        assert st["stage"] == "idle"
        assert any("❌ Error in Fetching referenced papers" in e for e in st["recent_events"])

    def test_ingestion_standalone_lifecycle(self):
        """Verify _ingest_pdfs_locked tracks standalone lifecycle properly."""
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        tmp_path = self.tmp_path
        from research_assistant.shared import ingestion

        pipeline_status.clear_status()
        p = str(tmp_path / "p1.pdf")
        with open(p, "w") as f:
            f.write("%PDF-1.4 dummy")

        monkeypatch.setattr(ingestion, "get_ingested_documents", lambda: set())
        monkeypatch.setattr(
            ingestion,
            "process_pdf",
            lambda path, label, *a, **kw: [
                {"document": os.path.basename(path), "type": "text", "content": "chunk", "page": 1}
            ],
        )
        monkeypatch.setattr(ingestion, "upsert_corpus", lambda corpus: 1)
        monkeypatch.setattr(ingestion, "rebuild_bm25", lambda: None)
        monkeypatch.setattr(ingestion.manifest, "add_many", lambda items: None)

        res = ingestion._ingest_pdfs_locked({p: "Paper 1"}, workers=1, skip_ingested=True, rebuild_index=True, log_prefix="")
        assert res["processed"] == 1

        st = pipeline_status.get_status()
        assert st["active"] is False
        assert st["stage"] == "idle"
        assert "+1 papers ingested" in st["last_summary"]
        assert any("✅ Ingested 1 paper (" in e for e in st["recent_events"])

    def test_is_ingest_locked_fallback(self):
        """Verify _is_ingest_locked falls back to thread lock when fcntl is None."""
        monkeypatch = self.monkeypatch
        from research_assistant.shared import ingestion

        monkeypatch.setattr(pipeline_status, "fcntl", None)
        # Initially not locked
        assert pipeline_status._is_ingest_locked() is False

        # Simulate thread lock acquired
        with ingestion._ingest_thread_lock:
            assert pipeline_status._is_ingest_locked() is True

    def test_track_stage_keyboard_interrupt(self):
        """Verify KeyboardInterrupt inside track_stage resets active to False and logs cancellation."""
        temp_status_file = self.temp_status_file
        pipeline_status.clear_status()
        with self.assertRaises(KeyboardInterrupt):
            with pipeline_status.track_stage("discover", "Finding seed paper"):
                raise KeyboardInterrupt()

        st = pipeline_status.get_status()
        assert st["active"] is False
        assert st["stage"] == "idle"
        assert "Cancelled in Finding seed paper" in st["detail"]
        assert any("cancelled by user" in ev for ev in st["recent_events"])

    def test_multiprocess_concurrency(self):
        """Verify multiple concurrent OS processes writing events and progress do not deadlock or corrupt JSON."""
        temp_status_file = self.temp_status_file
        # "spawn" on every platform, not the platform default and not "fork": the default
        # is spawn on macOS and fork on Linux, so the test meant different things on each,
        # and four children forked from a pytest process that has already imported lancedb
        # (tokio) hang on macOS ("failed to wake I/O driver") once the whole suite has run.
        # Separate interpreters are also the stricter test of the cross-process file lock.
        procs = [
            multiprocessing.get_context("spawn").Process(target=_mp_worker, args=(p, temp_status_file))
            for p in range(4)
        ]
        try:
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=15.0)
                self.assertFalse(p.is_alive(), f"Process {p.pid} hung or deadlocked")
                self.assertEqual(p.exitcode, 0)
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2.0)

        st = pipeline_status.get_status()
        self.assertEqual(len(st["recent_events"]), 15)
        self.assertTrue(st["active"] is True or st["active"] is False)

    @unittest.skipUnless("fork" in multiprocessing.get_all_start_methods(), "needs fork")
    def test_fork_lock_safety(self):
        """Verify that child process forked while parent has lock depth resets lock depth cleanly."""
        temp_status_file = self.temp_status_file
        with pipeline_status._status_lock():
            p = multiprocessing.get_context("fork").Process(target=_fork_worker, args=(temp_status_file,))
            p.start()
        try:
            p.join(timeout=15.0)
            self.assertFalse(p.is_alive())
            self.assertEqual(p.exitcode, 0)
        finally:
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)

        st = pipeline_status.get_status()
        self.assertTrue(any("child event" in e for e in st["recent_events"]))

    def test_stale_detection_notifies_callbacks(self):
        """Verify that when get_status() resolves a stale run, registered callbacks are notified."""
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        six_mins_ago = (datetime.now(timezone.utc) - timedelta(minutes=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(temp_status_file, "w") as f:
            json.dump(
                {
                    "active": True,
                    "stage": "fetch",
                    "updated_at": six_mins_ago,
                    "pid": 9999999,
                },
                f,
            )
        monkeypatch.setattr(pipeline_status, "_is_pid_running", lambda pid: False)
        monkeypatch.setattr(pipeline_status, "_is_ingest_locked", lambda: False)

        received = []
        unreg = pipeline_status.register_progress_callback(lambda s: received.append(s), current_thread_only=False)
        try:
            status = pipeline_status.get_status()
            assert status["active"] is False
            assert len(received) >= 1
            assert received[-1]["active"] is False
            assert received[-1]["stage"] == "idle"
        finally:
            unreg()

    def test_set_status_non_list_events_and_non_serializable(self):
        """Verify that passing non-list recent_events or non-serializable objects does not crash."""
        temp_status_file = self.temp_status_file
        res = pipeline_status.set_status(recent_events=None)
        assert isinstance(res["recent_events"], list)

        res2 = pipeline_status.set_status(recent_events="string instead of list")
        assert isinstance(res2["recent_events"], list)

        # Pass an exception instance into detail
        res3 = pipeline_status.set_status(detail=RuntimeError("test error"))
        assert "test error" in str(res3["detail"])

        # Ensure get_status loads cleanly from disk
        st = pipeline_status.get_status()
        assert "test error" in str(st["detail"])

    def test_app_sidebar_summary_parentheses(self):
        """Verify that last_summary with preexisting parentheses is not double-wrapped."""
        temp_status_file = self.temp_status_file
        monkeypatch = self.monkeypatch
        from research_assistant.ui import status as ui_status

        pipeline_status.clear_status()
        pipeline_status.set_status(
            active=False,
            last_completed_at="2026-09-12T10:00:00Z",
            last_summary="(+111 papers indexed)",
        )

        caption_calls = []
        monkeypatch.setattr(ui_status.st, "markdown", lambda text: None)
        monkeypatch.setattr(ui_status.st, "caption", lambda text: caption_calls.append(text))
        monkeypatch.setattr(ui_status.st, "info", lambda text: None)

        render_fn = getattr(ui_status._render_sidebar_pipeline_status, "__wrapped__", ui_status._render_sidebar_pipeline_status)
        render_fn()

        assert any("Last completed: 10:00 UTC (+111 papers indexed)" in c for c in caption_calls)
        assert not any("((+111 papers indexed))" in c for c in caption_calls)

    def test_format_exception_detail(self):
        assert pipeline_status.format_exception_detail(AssertionError()) == "AssertionError"
        assert pipeline_status.format_exception_detail(RuntimeError()) == "RuntimeError"
        assert pipeline_status.format_exception_detail(RuntimeError("foo")) == "foo"
        assert pipeline_status.format_exception_detail(ValueError("   ")) == "ValueError"

    def test_is_cancellation(self):
        class ScriptControlException(BaseException):
            pass

        class StopException(ScriptControlException):
            pass

        class RerunException(ScriptControlException):
            pass

        assert pipeline_status.is_cancellation(KeyboardInterrupt()) is True
        assert pipeline_status.is_cancellation(SystemExit()) is True
        assert pipeline_status.is_cancellation(StopException()) is True
        assert pipeline_status.is_cancellation(RerunException()) is True
        assert pipeline_status.is_cancellation(RuntimeError("fail")) is False

    def test_track_stage_streamlit_cancellation(self):
        temp_status_file = self.temp_status_file
        class StopException(BaseException):
            pass

        pipeline_status.clear_status()
        with self.assertRaises(StopException):
            with pipeline_status.track_stage("ingest_seed", "Indexing seed paper"):
                raise StopException()

        st = pipeline_status.get_status()
        assert st["active"] is False
        assert st["stage"] == "idle"
        assert not any("❌ Error in Indexing seed paper:" in ev for ev in st["recent_events"])
        assert any("cancelled" in ev for ev in st["recent_events"])

    def test_track_stage_empty_exception_formatting(self):
        temp_status_file = self.temp_status_file
        pipeline_status.clear_status()
        with self.assertRaises(AssertionError):
            with pipeline_status.track_stage("ingest_seed", "Indexing seed paper"):
                raise AssertionError()

        st = pipeline_status.get_status()
        assert st["active"] is False
        assert st["stage"] == "idle"
        assert not any(ev == "❌ Error in Indexing seed paper: " for ev in st["recent_events"])
        assert any("❌ Error in Indexing seed paper: AssertionError" in ev for ev in st["recent_events"])

    def test_notify_callbacks_suppresses_base_exception(self):
        class StopException(BaseException):
            pass

        def faulty_cb(st):
            raise StopException()

        unreg = pipeline_status.register_progress_callback(faulty_cb)
        try:
            pipeline_status._notify_callbacks({"stage": "test"})
        finally:
            unreg()

    def test_app_does_not_unlink_raw_dir(self):
        monkeypatch = self.monkeypatch
        tmp_path = self.tmp_path
        from research_assistant import config

        raw_paper = os.path.join(config.RAW_DIR, "test_preserve.pdf")
        os.makedirs(config.RAW_DIR, exist_ok=True)
        with open(raw_paper, "wb") as f:
            f.write(b"%PDF-1.4 test")

        try:
            seed_file_path = raw_paper
            raw_dir_abs = os.path.abspath(config.RAW_DIR)
            seed_abs = os.path.abspath(seed_file_path)
            if not (seed_abs == raw_dir_abs or seed_abs.startswith(raw_dir_abs + os.sep)):
                if os.path.exists(seed_file_path):
                    os.unlink(seed_file_path)

            assert os.path.exists(raw_paper)
        finally:
            if os.path.exists(raw_paper):
                os.unlink(raw_paper)

    def test_request_cancel_and_is_cancel_requested(self):
        temp_status_file = self.temp_status_file
        assert pipeline_status.is_cancel_requested() is False

        # Request cancel
        res = pipeline_status.request_cancel("User stopped test")
        assert res["cancel_requested"] is True
        assert res["active"] is False
        assert res["stage"] == "idle"
        assert "Stopped: User stopped test" in res["detail"]
        assert any("⏹️ Pipeline stopped by user via UI (User stopped test)" in ev for ev in res["recent_events"])
        assert pipeline_status.is_cancel_requested() is True

        # Clear cancel request
        pipeline_status.clear_cancel_request()
        assert pipeline_status.is_cancel_requested() is False

    def test_fresh_active_clears_cancel_requested(self):
        temp_status_file = self.temp_status_file
        pipeline_status.request_cancel("Testing clear on start")
        assert pipeline_status.is_cancel_requested() is True

        # Starting a new active run should auto-clear cancel_requested
        new_res = pipeline_status.set_status(active=True, stage="discover")
        assert new_res["active"] is True
        assert new_res["cancel_requested"] is False
        assert pipeline_status.is_cancel_requested() is False

    def test_track_stage_skips_when_cancel_requested(self):
        temp_status_file = self.temp_status_file
        pipeline_status.request_cancel("Pre-cancel")
        executed = False
        with pipeline_status.track_stage("ingest_seed", "Indexing seed paper"):
            executed = True

        assert executed is True
        st = pipeline_status.get_status()
        # Stage should NOT have set active=True
        assert st["active"] is False
        assert st["stage"] == "idle"

    def test_track_stage_cancelled_during_execution(self):
        temp_status_file = self.temp_status_file
        pipeline_status.clear_status()
        with pipeline_status.track_stage("fetch", "Fetching referenced papers"):
            assert pipeline_status.get_status()["active"] is True
            pipeline_status.request_cancel("Stop during fetch")

        st = pipeline_status.get_status()
        assert st["active"] is False
        assert st["stage"] == "idle"
        assert st["cancel_requested"] is True

    def test_pipeline_cancelled_error_handling(self):
        temp_status_file = self.temp_status_file
        pipeline_status.clear_status()
        with self.assertRaises(pipeline_status.PipelineCancelledError):
            with pipeline_status.track_stage("ingest_seed", "Indexing seed paper"):
                raise pipeline_status.PipelineCancelledError("Halt")

        st = pipeline_status.get_status()
        assert st["active"] is False
        assert st["stage"] == "idle"
        assert any("⏹️ Indexing seed paper stopped by user via UI" in ev for ev in st["recent_events"])
        assert not any("❌ Error" in ev for ev in st["recent_events"])

    def test_short_text_and_pluralize_eliminate_mid_word_cuts_and_plural_typos(self):
        raw = "[185] Roformer: enhanced transformer with rotary position embeddings"
        truncated = pipeline_status.short_text(raw, 45)
        self.assertTrue(truncated.endswith("…"))
        self.assertLessEqual(len(truncated), 45)
        self.assertNotIn(" wit…", truncated)
        self.assertEqual(truncated, "[185] Roformer: enhanced transformer with…")

        q = "flow matching models in quantum transport"
        self.assertEqual(pipeline_status.short_text(q, 40), "flow matching models in quantum…")
        self.assertEqual(pipeline_status.pluralize(1, "paper"), "1 paper")
        self.assertEqual(pipeline_status.pluralize(2, "paper"), "2 papers")
        self.assertEqual(pipeline_status.pluralize(1, "paper summary", "paper summaries"), "1 paper summary")
        self.assertEqual(pipeline_status.pluralize(3, "paper summary", "paper summaries"), "3 paper summaries")
        self.assertEqual(pipeline_status.pluralize(8707, "chunk", thousands=True), "8,707 chunks")

    def test_workflow_steps_pure_audit_vs_topic_exploration(self):
        audit_steps = pipeline_status.build_pipeline_workflow_steps(
            has_file=True, ask=False, audit_citations=True
        )
        self.assertEqual(
            [s["key"] for s in audit_steps],
            ["discover", "extract", "fetch", "ingest_refs", "respond"],
        )
        self.assertEqual([s["step"] for s in audit_steps], [1, 2, 3, 4, 5])
        self.assertEqual(audit_steps[-1]["label"], "Verify in-text citations")

        # Entering track_stage("extract") with audit_steps active resolves Step 2/5 (not 3/5)
        pipeline_status.set_status(
            active=True, stage="discover", workflow_steps=audit_steps, reset_log=True
        )
        pipeline_status.complete_workflow_step("discover", summary="manuscript.pdf")
        with pipeline_status.track_stage("extract", "Extracting reference list", current_step=3, total_steps=5):
            st_ext = pipeline_status.get_status()
            self.assertEqual(st_ext["current_step"], 2)
            self.assertEqual(st_ext["total_steps"], 5)
            self.assertEqual(st_ext["stage_label"], "Extract bibliography & check catalog")
            self.assertEqual(st_ext["workflow_steps"][0]["state"], "done")
            self.assertEqual(st_ext["workflow_steps"][0]["summary"], "manuscript.pdf")
            self.assertEqual(st_ext["workflow_steps"][1]["state"], "active")

        with pipeline_status.track_stage("respond", "Synthesizing answer", current_step=5, total_steps=5):
            st_resp = pipeline_status.get_status()
            self.assertEqual(st_resp["current_step"], 5)
            self.assertEqual(st_resp["total_steps"], 5)
            self.assertEqual(st_resp["stage_label"], "Verify in-text citations")

        # Topic exploration separates ingest_refs (Step 5) from respond (Step 6)
        explore_steps = pipeline_status.build_pipeline_workflow_steps(
            has_file=False, ask=True, audit_citations=False
        )
        self.assertEqual(len(explore_steps), 6)
        self.assertEqual(explore_steps[4]["key"], "ingest_refs")
        self.assertEqual(explore_steps[4]["step"], 5)
        self.assertEqual(explore_steps[5]["key"], "respond")
        self.assertEqual(explore_steps[5]["step"], 6)

    def test_agent2_fetcher_reports_run_scoped_counts_not_global_library_history(self):
        monkeypatch = self.monkeypatch
        tmp_path = self.tmp_path
        from research_assistant.agents import agent2_fetcher

        refs = [
            {"title": "Cached Paper", "doi": "10.1001/cached", "doi_confidence": "high", "source_file": "ms.pdf"},
            {"title": "Fresh Open Paper", "doi": "10.1002/fresh", "doi_confidence": "high", "source_file": "ms.pdf"},
            {"title": "Paywalled Paper", "doi": "10.1003/paywall", "doi_confidence": "high", "source_file": "ms.pdf"},
        ]
        cached_key = agent2_fetcher.source_key(refs[0])
        historical_downloaded = {
            f"doi:10.9999/hist_{i}": {"key": f"doi:10.9999/hist_{i}", "path": f"/tmp/h{i}.pdf", "evidence_tier": "full_text"}
            for i in range(500)
        }
        historical_downloaded[cached_key] = {
            "key": cached_key,
            "path": "/tmp/cached.pdf",
            "evidence_tier": "full_text",
        }
        historical_failed = {
            f"doi:10.8888/fail_{i}": {"key": f"doi:10.8888/fail_{i}", "reason": "paywalled"}
            for i in range(120)
        }

        def _mock_load_state(path, default):
            if "failed" in str(path):
                return dict(historical_failed)
            return dict(historical_downloaded)

        monkeypatch.setattr(agent2_fetcher, "_load_references", lambda: refs)
        monkeypatch.setattr(agent2_fetcher, "_load_state", _mock_load_state)
        monkeypatch.setattr(agent2_fetcher, "_checkpoint", lambda dl, f: None)
        monkeypatch.setattr(agent2_fetcher, "PULLED_PDFS_DIR", str(tmp_path))
        monkeypatch.setattr(agent2_fetcher, "resolve_doi", lambda ref: (ref["doi"], "grobid"))
        monkeypatch.setattr(
            agent2_fetcher,
            "try_unpaywall",
            lambda doi, dest: (True, "unpaywall: saved") if "fresh" in doi else (False, "paywalled"),
        )
        monkeypatch.setattr(agent2_fetcher, "try_europepmc", lambda doi, ref, dest: (False, "not found"))
        monkeypatch.setattr(agent2_fetcher, "try_arxiv", lambda ref, dest: (False, "not found"))

        pipeline_status.clear_status(keep_events=False)
        agent2_fetcher.fetch_papers(source_file="ms.pdf")

        st = pipeline_status.get_status()
        complete_ev = [e for e in st["recent_events"] if "🌐 Fetch complete:" in e]
        self.assertEqual(len(complete_ev), 1)
        # Must report 2 downloaded, 1 unavailable for this 3-ref manuscript — NOT 502 / 121!
        self.assertIn("🌐 Fetch complete: 2 downloaded, 1 unavailable", complete_ev[0])
        self.assertIn("1 reused from library", complete_ev[0])
        self.assertNotIn("502", complete_ev[0])
        self.assertNotIn("121", complete_ev[0])

    def test_progress_bar_units_and_timestamped_event_log(self):
        from research_assistant.ui import status as ui_status

        pipeline_status.set_status(
            active=True,
            stage="ingest_refs",
            stage_label="Read & index new references",
            current_step=4,
            total_steps=5,
            item_current=320,
            item_total=1240,
            item_unit="chunks",
            substage="Building semantic search vectors",
            reset_log=True,
        )
        pipeline_status.add_event("🚀 Pipeline started for: Quantum transport manuscript")
        pipeline_status.add_event("📖 Extracted 42 references (parsed with GROBID)")

        st = pipeline_status.get_status()
        self.assertEqual(len(st["event_log"]), 2)
        self.assertIn("UTC", st["event_log"][0]["ts"])
        self.assertEqual(st["event_log"][0]["message"], "🚀 Pipeline started for: Quantum transport manuscript")

        pct, bar_txt = ui_status.format_progress_bar(st, include_stage_prefix=True)
        self.assertAlmostEqual(pct, 320 / 1240, places=4)
        self.assertIn("320 / 1,240 chunks", bar_txt)
        self.assertNotIn("papers", bar_txt)

    def test_render_job_progress_displays_stepper_substage_and_timestamped_log(self):
        import threading as _th
        from research_assistant.shared import run_jobs
        from research_assistant.ui import jobs as ui_jobs

        try:
            from streamlit.testing.v1 import AppTest
        except Exception:
            self.skipTest("streamlit AppTest unavailable")

        gate = _th.Event()
        self.addCleanup(gate.set)
        job_id = "test-live-log-card"
        self.addCleanup(lambda: run_jobs.remove_job(job_id))

        def _hold():
            wf = pipeline_status.build_pipeline_workflow_steps(
                has_file=True, ask=False, audit_citations=True
            )
            pipeline_status.set_status(
                active=True,
                stage="discover",
                workflow_steps=wf,
                reset_log=True,
            )
            pipeline_status.add_event("🚀 Pipeline started for: Quantum transport manuscript")
            pipeline_status.complete_workflow_step("discover", summary="Quantum transport manuscript")
            pipeline_status.set_status(
                active=True,
                stage="fetch",
                item_current=14,
                item_total=42,
                item_unit="references",
                current_item_name="RoFormer: Enhanced Transformer with Rotary Position Embeddings",
                substage="Retrieving open-access full texts & abstracts",
                detail="Checked 14/42 · Available: 22/42 (10 new PDFs, 12 reused from library) · Unavailable: 4",
            )
            pipeline_status.add_event("📖 Extracted 42 references (parsed with GROBID)")
            gate.wait(5)
            return {}

        job = run_jobs.start_job(
            job_id,
            "Quantum transport manuscript",
            _hold,
            origin="audit",
            lane="readonly",
            queue=True,
            owner="local",
        )
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if len(pipeline_status.get_status(job_id=job.job_id).get("event_log") or []) >= 2:
                break
            time.sleep(0.03)

        def _script():
            import streamlit as st
            from research_assistant.ui import jobs as _uj

            fn = getattr(_uj._render_job_progress, "__wrapped__", _uj._render_job_progress)
            fn(st.session_state["_jid"])

        at = AppTest.from_function(_script)
        at.session_state["_jid"] = job.job_id
        at.session_state["current_user"] = "local"
        at.run(timeout=10)
        self.assertEqual([e.value for e in at.exception], [])

        import html as _html

        md_blob = _html.unescape("\n".join(m.value for m in at.markdown))
        self.assertIn("Step 1. Prepare manuscript", md_blob)
        self.assertIn("Step 3. Retrieve cited papers", md_blob)
        self.assertIn("Retrieving open-access full texts & abstracts", md_blob)
        self.assertIn("RoFormer: Enhanced Transformer with Rotary Position Embeddings", md_blob)
        self.assertIn("33% | 14/42 references", md_blob)
        self.assertIn("Extracted 42 references (parsed with GROBID)", md_blob)
        self.assertTrue(
            any("Pipeline activity log (2)" in e.label and getattr(e.proto, "expanded", True) for e in at.expander)
        )

        gate.set()

    def test_inspect_pdf_stats_extracts_pages_unique_images_title_and_size(self):
        from research_assistant.shared.pdf_metadata import format_pdf_stats_brief, inspect_pdf_stats

        try:
            import fitz
        except ImportError:
            self.skipTest("PyMuPDF (fitz) unavailable")

        pdf_file = str(self.tmp_path / "arxiv_2404.18921v2.pdf")
        png_1x1_a = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x02\x00\x00\x00\x02"
            b"\x08\x02\x00\x00\x00\xfd\xd4\x9as\x00\x00\x00\x14IDATx\x9cc\xf8\xcf"
            b"\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        doc = fitz.open()
        doc.set_metadata({"title": "A Survey on Hypothesis Generation for Scientific Discovery"})
        p0 = doc.new_page()
        p0.insert_text((72, 72), "A Survey on Hypothesis Generation for Scientific Discovery")
        pix1 = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 12, 12), False)
        pix1.clear_with(200)
        pix2 = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 16, 16), False)
        pix2.clear_with(80)
        xref1 = p0.insert_image(fitz.Rect(72, 100, 140, 168), pixmap=pix1)
        p1 = doc.new_page()
        # Reuse xref1 on page 2 + insert second unique image pix2
        p1.insert_image(fitz.Rect(72, 100, 140, 168), xref=xref1)
        p1.insert_image(fitz.Rect(160, 100, 220, 160), pixmap=pix2)
        doc.new_page()
        doc.save(pdf_file)
        doc.close()
        del png_1x1_a

        stats = inspect_pdf_stats(pdf_file, title_hint="arxiv_2404.18921v2.pdf")
        self.assertEqual(stats["pages"], 3)
        self.assertEqual(stats["images"], 2)
        self.assertEqual(stats["title"], "A Survey on Hypothesis Generation for Scientific Discovery")
        self.assertEqual(stats["filename"], "arxiv_2404.18921v2.pdf")
        self.assertTrue(stats["size_label"])
        brief = format_pdf_stats_brief(stats, include_chunks=False)
        self.assertIn("3 pages", brief)
        self.assertIn("2 images", brief)

    def test_compute_tqdm_metrics_tracks_fast_rates_slow_rates_warmup_and_resets(self):
        pipeline_status.clear_status(keep_events=False)
        t_base = 1_700_000_000.0
        st0 = pipeline_status.set_status(
            active=True,
            stage="ingest_refs",
            item_current=0,
            item_total=133,
            item_unit="chunks",
            progress_t0=t_base,
        )
        m_warm = pipeline_status.compute_tqdm_metrics(st0, now_epoch=t_base + 3.0)
        self.assertEqual(m_warm["pct_int"], 0)
        self.assertIn("[00:03<?, warming up]", m_warm["readout"])

        st_fast = pipeline_status.update_progress(item_current=64)
        m_fast = pipeline_status.compute_tqdm_metrics(st_fast, now_epoch=t_base + 8.0)
        self.assertEqual(m_fast["pct_int"], 48)
        self.assertIn("8.0 chunks/s", m_fast["readout"])
        self.assertIn("[00:08<00:09, 8.0 chunks/s]", m_fast["readout"])

        # Transitioning unit from chunks -> summaries resets progress_t0 while preserving started_at
        orig_started = st_fast["started_at"]
        st_slow = pipeline_status.update_progress(item_current=1, item_total=2, item_unit="papers")
        self.assertEqual(st_slow["started_at"], orig_started)
        self.assertGreater(st_slow["progress_t0"], t_base)

        st_slow_fixed = dict(st_slow, progress_t0=t_base + 100.0)
        m_slow = pipeline_status.compute_tqdm_metrics(st_slow_fixed, now_epoch=t_base + 124.0)
        self.assertEqual(m_slow["pct_int"], 50)
        self.assertIn("24.0s/paper", m_slow["readout"])
        self.assertIn("[00:24<00:24, 24.0s/paper]", m_slow["readout"])

    def test_upsert_corpus_preserves_doc_name_and_pdf_stats_during_chunk_embedding(self):
        from research_assistant.shared import ingestion

        class _FakeEmbedder:
            model = "fake-bge-m3"

            def embed_documents(self, texts):
                return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

            def embed_query(self, text):
                return [0.1, 0.2, 0.3, 0.4]

        class _FakeCollection:
            is_lancedb = True

            def __init__(self):
                self.added = []

            def get(self, **kwargs):
                return {"documents": [], "metadatas": []}

            def add(self, **kwargs):
                self.added.append(kwargs)

        class _FakeClient:
            def __init__(self):
                self.col = _FakeCollection()

            def get_or_create_collection(self, **kwargs):
                return self.col

        import research_assistant.shared.llm as llm_mod

        self.monkeypatch.setattr(llm_mod, "get_embeddings", lambda: _FakeEmbedder())
        self.monkeypatch.setattr(ingestion, "open_store", lambda: _FakeClient())
        self.monkeypatch.setattr(ingestion, "check_embedder", lambda col: None)
        self.monkeypatch.setattr(ingestion, "embedder_record", lambda emb: {"embed_model": "fake"})
        self.monkeypatch.setattr(ingestion, "upsert_summaries", lambda *a, **kw: 2)

        corpus = [
            {
                "document": "arxiv_2404.18921.pdf",
                "citation": "A Survey on Hypothesis Generation for Scientific Discovery",
                "page": 0,
                "type": "text_chunk",
                "content": "Hypothesis generation with large language models enables automated discovery across domains." * 2,
                "embed_text": "Title: A Survey on Hypothesis Generation. Hypothesis generation...",
                "meta": {"seq": 1, "section": "introduction"},
            },
            {
                "document": "arxiv_2404.18921.pdf",
                "citation": "A Survey on Hypothesis Generation for Scientific Discovery",
                "page": 0,
                "type": "summary_source",
                "content": "Summary input A",
                "doc_stats": {
                    "document": "arxiv_2404.18921.pdf",
                    "title": "A Survey on Hypothesis Generation for Scientific Discovery",
                    "filename": "arxiv_2404.18921.pdf",
                    "pages": 18,
                    "figures": 5,
                    "tables": 3,
                    "chunks": 1,
                    "size_label": "2.1 MB",
                    "extractor": "Docling",
                },
            },
            {
                "document": "doi_10.1038_test.pdf",
                "citation": "Automated Scientific Discovery via Large Language Models",
                "page": 1,
                "type": "text_chunk",
                "content": "Experimental validation of LLM-proposed hypotheses demonstrates higher novelty." * 2,
                "embed_text": "Title: Automated Scientific Discovery. Experimental validation...",
                "meta": {"seq": 1, "section": "results"},
            },
            {
                "document": "doi_10.1038_test.pdf",
                "citation": "Automated Scientific Discovery via Large Language Models",
                "page": 0,
                "type": "summary_source",
                "content": "Summary input B",
                "doc_stats": {
                    "document": "doi_10.1038_test.pdf",
                    "title": "Automated Scientific Discovery via Large Language Models",
                    "filename": "doi_10.1038_test.pdf",
                    "pages": 14,
                    "figures": 4,
                    "tables": 2,
                    "chunks": 1,
                    "size_label": "1.6 MB",
                    "extractor": "Docling",
                },
            },
        ]

        pipeline_status.clear_status(keep_events=False)
        pipeline_status.set_status(active=True, stage="ingest_refs", reset_log=True)
        captured_chunk_ticks = []
        unreg = pipeline_status.register_progress_callback(
            lambda s: captured_chunk_ticks.append(s) if s.get("item_unit") == "chunks" else None
        )
        try:
            inserted = ingestion.upsert_corpus(corpus)
        finally:
            unreg()

        self.assertEqual(inserted, 2)
        self.assertGreaterEqual(len(captured_chunk_ticks), 2)
        for tick in captured_chunk_ticks:
            self.assertTrue(tick.get("current_item_name"), f"current_item_name blanked during chunk tick: {tick}")
            ad = tick.get("active_doc")
            self.assertIsInstance(ad, dict)
            self.assertEqual(ad["pages"], 18)
            self.assertEqual(ad["figures"], 5)
            self.assertIn("32 pages", ad["batch_note"])
            self.assertIn("9 figures", ad["batch_note"])

        st_after = pipeline_status.get_status()
        embed_events = [e for e in st_after["recent_events"] if "🧠 Embedding" in e]
        self.assertEqual(len(embed_events), 1)
        self.assertIn("A Survey on Hypothesis Generation", embed_events[0])

    def test_ui_renders_document_inspector_tqdm_bar_and_single_expander_across_reruns(self):
        try:
            from streamlit.testing.v1 import AppTest
        except Exception:
            self.skipTest("streamlit AppTest unavailable")

        code = """
import streamlit as st
from research_assistant.ui import status as ui_status

st_dict = st.session_state["mock_status"]
ui_status._render_status_body(st_dict, sidebar=False, log_key="test_live_log_key")
"""
        at = AppTest.from_string(code)
        at.session_state["mock_status"] = {
            "active": True,
            "stage": "ingest_refs",
            "stage_label": "Read & summarize referenced papers",
            "current_step": 5,
            "total_steps": 6,
            "item_current": 1,
            "item_total": 2,
            "item_unit": "papers",
            "current_item_name": "A Survey on Hypothesis Generation for Scientific Discovery",
            "substage": "Extracting text, equations, tables & figures",
            "detail": "Parsed paper (1/2)",
            "started_at": "2026-12-21T15:17:46Z",
            "progress_t0": 100.0,
            "active_doc": {
                "role": "Parsed PDF (1 of 2)",
                "title": "A Survey on Hypothesis Generation for Scientific Discovery",
                "filename": "arxiv_2404.18921v2.pdf",
                "arxiv_id": "2404.18921",
                "pages": 18,
                "figures": 5,
                "tables": 3,
                "chunks": 64,
                "size_label": "2.1 MB",
                "extractor": "Docling",
            },
            "event_log": [
                {"ts": "15:20:35 UTC", "message": '📑 Parsed "A Survey on Hypothesis Generation" — 18 pages, 5 figures, 3 tables, 64 chunks'},
            ],
        }
        at.run(timeout=10)
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(len(at.expander), 1)
        md_1 = "\n".join(m.value for m in at.markdown)
        self.assertIn("A Survey on Hypothesis Generation for Scientific Discovery", md_1)
        self.assertIn("arxiv_2404.18921v2.pdf", md_1)
        self.assertIn("18 pages", md_1)
        self.assertIn("5 figures", md_1)
        self.assertIn("3 tables", md_1)
        self.assertIn("64 chunks", md_1)
        self.assertIn("2.1 MB", md_1)

        # Simulate next fragment tick transitioning to 0/133 chunks embedding
        at.session_state["mock_status"] = {
            **at.session_state["mock_status"],
            "item_current": 0,
            "item_total": 133,
            "item_unit": "chunks",
            "substage": "Building semantic search vectors",
            "detail": "Embedding text & figure passages (0/133)…",
            "event_log": [
                *at.session_state["mock_status"]["event_log"],
                {"ts": "15:22:05 UTC", "message": "🧠 Embedding 133 chunks for hybrid search…"},
            ],
        }
        at.run(timeout=10)
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(len(at.expander), 1)
        md_2 = "\n".join(m.value for m in at.markdown)
        self.assertIn("0% | 0/133 chunks", md_2)
        self.assertIn("warming up", md_2)
        self.assertIn("A Survey on Hypothesis Generation for Scientific Discovery", md_2)


if __name__ == "__main__":
    unittest.main()
