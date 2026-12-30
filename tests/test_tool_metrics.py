"""Tests for research_assistant.shared.metrics and scripts/tool_metrics.py."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from io import StringIO
from contextlib import redirect_stdout

from research_assistant.shared import metrics
from research_assistant.shared.search import rerank_candidates
from scripts import tool_metrics as cli


class TestToolMetrics(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.metrics_path = os.path.join(self._tmp.name, "tool_metrics.jsonl")
        metrics.set_metrics_path(self.metrics_path)

    def tearDown(self):
        metrics.set_metrics_path(None)
        self._tmp.cleanup()

    def test_track_tool_records_success_and_error(self):
        with metrics.track_tool("retrieval", "hybrid_search", {"top_k": 5}) as m:
            m["hits"] = 3

        with self.assertRaises(RuntimeError):
            with metrics.track_tool("validation", "citation_judge"):
                raise RuntimeError("backend timeout")

        events = metrics.load_events()
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["category"], "retrieval")
        self.assertEqual(events[0]["tool"], "hybrid_search")
        self.assertTrue(events[0]["ok"])
        self.assertEqual(events[0]["meta"]["hits"], 3)
        self.assertGreaterEqual(events[0]["duration_ms"], 0.0)

        self.assertEqual(events[1]["category"], "validation")
        self.assertFalse(events[1]["ok"])
        self.assertIn("RuntimeError: backend timeout", events[1]["error"])

    def test_summarize_metrics_computes_percentiles_and_quality(self):
        metrics.record_metric("retrieval", "hybrid_search", 10.0, ok=True, meta={"hits": 4})
        metrics.record_metric("retrieval", "hybrid_search", 30.0, ok=True, meta={"hits": 0})
        metrics.record_metric("retrieval", "rerank_candidates", 20.0, ok=True, meta={"hits": 2})
        metrics.record_metric("validation", "citation_judge", 100.0, ok=True, meta={"verdict": "Supports"})
        metrics.record_metric("validation", "citation_judge", 200.0, ok=True, meta={"verdict": "Contradicts"})
        metrics.record_metric("validation", "citation_judge", 150.0, ok=False, error="timeout")
        metrics.record_metric("ingestion", "ingest_pdfs", 500.0, ok=True, meta={"papers": 2, "chunks": 45})
        metrics.record_metric("llm", "llm_chat", 80.0, ok=True, meta={"model": "gemini-flash"})

        summary = metrics.summarize_metrics()
        ov = summary["overall"]
        self.assertEqual(ov["calls"], 8)
        self.assertEqual(ov["ok_count"], 7)
        self.assertEqual(ov["error_count"], 1)
        self.assertAlmostEqual(ov["success_rate"], 7 / 8, places=4)

        ret = summary["by_category"]["retrieval"]
        self.assertEqual(ret["calls"], 3)
        self.assertAlmostEqual(ret["p50_ms"], 20.0, places=2)
        self.assertEqual(ret["quality"]["avg_hits"], 2.0)
        self.assertAlmostEqual(ret["quality"]["empty_hit_rate"], 1 / 3, places=4)

        val = summary["by_category"]["validation"]
        self.assertEqual(val["calls"], 3)
        self.assertEqual(val["error_count"], 1)
        self.assertEqual(val["quality"]["verdicts"], {"Supports": 1, "Contradicts": 1})

        ing = summary["by_category"]["ingestion"]
        self.assertEqual(ing["quality"]["total_papers"], 2)
        self.assertEqual(ing["quality"]["total_chunks"], 45)

        self.assertIn("retrieval.hybrid_search", summary["by_tool"])
        self.assertEqual(summary["by_tool"]["validation.citation_judge"]["last_error"], "timeout")

    def test_load_events_filters_by_category_window_and_skips_corrupt_lines(self):
        old_ts = (datetime.now(timezone.utc) - timedelta(hours=48)).strftime("%Y-%m-%dT%H:%M:%SZ")
        now_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(self.metrics_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": old_ts, "category": "retrieval", "tool": "a", "duration_ms": 5, "ok": True}) + "\n")
            fh.write("{not valid json\n")
            fh.write(json.dumps({"ts": now_ts, "category": "retrieval", "tool": "b", "duration_ms": 12, "ok": True}) + "\n")
            fh.write(json.dumps({"ts": now_ts, "category": "validation", "tool": "c", "duration_ms": 25, "ok": True}) + "\n")

        recent_ret = metrics.load_events(category="retrieval", since_hours=24)
        self.assertEqual(len(recent_ret), 1)
        self.assertEqual(recent_ret[0]["tool"], "b")

    def test_collect_system_snapshot(self):
        data_dir = os.path.join(self._tmp.name, "data")
        eval_dir = os.path.join(data_dir, "eval", "auditor", "results")
        runs_dir = os.path.join(self._tmp.name, "workspace_runs", "run1")
        os.makedirs(eval_dir, exist_ok=True)
        os.makedirs(runs_dir, exist_ok=True)

        with open(os.path.join(data_dir, "downloaded.json"), "w", encoding="utf-8") as fh:
            json.dump({"a": {}, "b": {}, "c": {}}, fh)
        with open(os.path.join(data_dir, "failed_downloads.json"), "w", encoding="utf-8") as fh:
            json.dump({"d": {}}, fh)
        with open(os.path.join(data_dir, "ingested_v3.json"), "w", encoding="utf-8") as fh:
            json.dump({"doc1.pdf": "2026-01-01", "doc2.pdf": "2026-01-02"}, fh)
        with open(os.path.join(eval_dir, "20261126-auditor-eval.json"), "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "generated": "2026-11-26T20:00:00",
                    "metrics": {"intra_doc_retrieval_top1_recall": 0.95},
                    "corpus_tei_telemetry": [
                        {"tei": "a.xml", "total_claims": 10, "resolved": 9},
                    ],
                },
                fh,
            )
        with open(os.path.join(runs_dir, "plan.json"), "w", encoding="utf-8") as fh:
            json.dump({"tasks": [{"id": "t1"}, {"id": "t2"}]}, fh)

        snap = metrics.collect_system_snapshot(data_dir=data_dir, workspace_runs_dir=os.path.join(self._tmp.name, "workspace_runs"))
        self.assertEqual(snap["fetch"]["downloaded"], 3)
        self.assertEqual(snap["fetch"]["failed"], 1)
        self.assertAlmostEqual(snap["fetch"]["success_rate"], 0.75, places=4)
        self.assertEqual(snap["corpus"]["ingested_docs"], 2)
        self.assertEqual(snap["auditor_eval"]["metrics"]["intra_doc_retrieval_top1_recall"], 0.95)
        self.assertAlmostEqual(snap["auditor_eval"]["tei_resolution_rate"], 0.9, places=4)
        self.assertEqual(snap["task_planner"]["runs"], 1)
        self.assertEqual(snap["task_planner"]["total_tasks"], 2)

        rag_dir = os.path.join(data_dir, "eval", "rag", "results")
        os.makedirs(rag_dir, exist_ok=True)
        with open(os.path.join(data_dir, "ingested_v5.json"), "w", encoding="utf-8") as fh:
            json.dump({"doc1.pdf": "1", "doc2.pdf": "2", "doc3.pdf": "3"}, fh)
        with open(os.path.join(rag_dir, "20261229-v5-rag-eval.json"), "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "generated": "2026-12-29T16:30:00Z",
                    "corpus": {"table": "physics_papers_v5", "embedder": "bge-m3", "total_chunks": 225278, "unique_documents": 3316},
                    "open_corpus_document_retrieval": {"raw_query": {"hybrid": {"mrr": 0.22, "at_k": {"10": {"recall": 0.35}}}}},
                    "passage_context_retrieval": {"intra_document": {"delivered_context": {"hybrid": {"mrr": 0.81, "at_k": {"5": {"hit_rate": 0.91}}}}}},
                    "live_judge_held_out": {"strict_acc": 0.88},
                    "synthesis_rag_evaluation": {"key_validity_rate": 1.0, "claim_faithfulness": {"faithful_rate": 0.92}},
                    "multiturn_chat_rag_evaluation": {"condensation_entity_recovery_rate": 0.95, "claim_faithfulness": {"faithful_rate": 0.90}},
                },
                fh,
            )
        snap2 = metrics.collect_system_snapshot(data_dir=data_dir, workspace_runs_dir=os.path.join(self._tmp.name, "workspace_runs"))
        self.assertEqual(snap2["corpus"]["ingested_docs"], 3)
        self.assertIsNotNone(snap2["rag_eval"])
        self.assertEqual(snap2["rag_eval"]["table"], "physics_papers_v5")
        self.assertAlmostEqual(snap2["rag_eval"]["intra_hit5"], 0.91)
        self.assertAlmostEqual(snap2["rag_eval"]["synthesis_faithful_rate"], 0.92)
        self.assertAlmostEqual(snap2["rag_eval"]["chat_condense_recovery"], 0.95)

    def test_rerank_candidates_instrumentation(self):
        cands = [
            {"chunk_index": 0, "text": "quantum localization in disordered systems", "metadata": {"document": "a.pdf"}, "rrf_score": 0.5},
            {"chunk_index": 1, "text": "unrelated cooking recipe", "metadata": {"document": "b.pdf"}, "rrf_score": 0.4},
        ]
        res = rerank_candidates("quantum localization", cands, top_k=2, claim_text="quantum localization")
        self.assertEqual(len(res), 2)
        events = metrics.load_events(category="retrieval")
        self.assertTrue(any(e["tool"] == "rerank_candidates" and e["meta"].get("hits") == 2 for e in events))

    def test_cli_json_and_reset(self):
        metrics.record_metric("retrieval", "hybrid_search", 15.0, ok=True, meta={"hits": 5})
        buf = StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["summary"]["overall"]["calls"], 1)

        buf2 = StringIO()
        with redirect_stdout(buf2):
            rc2 = cli.main(["--reset"])
        self.assertEqual(rc2, 0)
        self.assertEqual(metrics.load_events(), [])


if __name__ == "__main__":
    unittest.main()
