"""Regression and hardening tests for optimizations across Agents 3, 4, 5, 6, 7, and 8."""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from research_assistant.agents import (
    agent3_ingestor,
    agent4_assistant,
    agent5_batch_citer,
    agent6_manual_ingestor,
    agent7_research_chat,
    agent8_verifier,
)


class TestAgent3Hardening(unittest.TestCase):
    def test_corrupt_downloaded_json_degrades_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_manifest = os.path.join(tmp, "downloaded.json")
            with open(bad_manifest, "w", encoding="utf-8") as fh:
                fh.write("{truncated json")

            with patch.object(agent3_ingestor, "DOWNLOADED_JSON_PATH", bad_manifest):
                res = agent3_ingestor.run_ingestor()
            self.assertIsNone(res)

    def test_full_text_only_manifest_skips_abstract_store_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            dl_path = os.path.join(tmp, "downloaded.json")
            pdf_path = os.path.join(tmp, "paper.pdf")
            with open(pdf_path, "wb") as fh:
                fh.write(b"%PDF-1.4 ok")
            with open(dl_path, "w", encoding="utf-8") as fh:
                json.dump({
                    "arxiv:2601.00001": {
                        "key": "arxiv:2601.00001",
                        "path": pdf_path,
                        "provider": "arxiv",
                        "fetched_at": "2026-12-01T00:00:00Z",
                        "evidence_tier": "full_text",
                        "title": "Full Text Paper",
                    }
                }, fh)

            fake_res = {"processed": 1, "skipped": 0, "inserted": 5, "failed": []}
            with patch.object(agent3_ingestor, "DOWNLOADED_JSON_PATH", dl_path), \
                 patch("research_assistant.shared.db.open_store") as mock_store, \
                 patch.object(agent3_ingestor, "ingest_pdfs", return_value=fake_res) as mock_ingest:
                res = agent3_ingestor.run_ingestor()

            mock_store.assert_not_called()
            mock_ingest.assert_called_once()
            self.assertEqual(res["processed"], 1)

    def test_abstract_only_return_counts_papers_not_double_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            dl_path = os.path.join(tmp, "downloaded.json")
            man_path = os.path.join(tmp, "ingested.json")
            with open(dl_path, "w", encoding="utf-8") as fh:
                json.dump({
                    "doi:10.1000/abs1": {
                        "key": "doi:10.1000/abs1",
                        "evidence_tier": "abstract_only",
                        "title": "Abstract Paper 1",
                        "abstract": "Detailed abstract content for paper one in quantum transport.",
                    }
                }, fh)

            with patch.object(agent3_ingestor, "DOWNLOADED_JSON_PATH", dl_path), \
                 patch("research_assistant.shared.manifest.MANIFEST_PATH", man_path), \
                 patch("research_assistant.shared.db.open_store", side_effect=RuntimeError("no store")), \
                 patch("research_assistant.shared.ingestion.upsert_corpus"), \
                 patch("research_assistant.shared.ingestion.last_summary_run", {"failed_docs": []}):
                res = agent3_ingestor.run_ingestor()

            self.assertEqual(res["processed"], 1)
            self.assertEqual(res["inserted"], 2)


class TestAgent4And5Hardening(unittest.TestCase):
    def test_agent4_blank_text_short_circuits_before_db_load(self):
        with patch.object(agent4_assistant, "load_search_resources") as mock_load:
            self.assertIsNone(agent4_assistant.suggest_citation("   \n\t  "))
        mock_load.assert_not_called()

    def test_agent4_verify_runs_hybrid_search_only_once(self):
        fake_hit = {
            "text": "Quantum flow matching preserves unitary phase alignment.",
            "metadata": {"citation_source": "Doe 2026", "document": "doe2026.pdf"},
            "chunk_index": 0,
            "rrf_score": 0.9,
        }
        fake_verdict = {
            "judgement": "Supports",
            "confidence": "High",
            "evidence_sufficiency": "Sufficient",
            "supporting_span": "Quantum flow matching preserves unitary phase alignment.",
            "span_verified": True,
            "reason": "Direct match.",
        }
        resources = (MagicMock(), MagicMock(), [fake_hit["text"]], [fake_hit["metadata"]])

        with patch.object(agent4_assistant, "hybrid_search", return_value=[fake_hit]) as mock_a4_search, \
             patch.object(agent5_batch_citer, "hybrid_search") as mock_a5_search, \
             patch.object(agent5_batch_citer, "rerank_candidates", side_effect=lambda q, h, top_k=3: h[:top_k]), \
             patch.object(agent5_batch_citer, "expand_neighbours"), \
             patch.object(agent5_batch_citer, "_judge_once", return_value=fake_verdict):
            res = agent4_assistant.suggest_citation(
                "Quantum flow matching preserves phase alignment.",
                search_resources=resources,
                verify=True,
            )

        mock_a4_search.assert_called_once()
        mock_a5_search.assert_not_called()
        self.assertTrue(res["verified"])
        self.assertIn("\\cite{cite_1}", res["suggestion"])

    def test_agent5_handles_invalid_concurrency_and_writes_clean_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            draft_path = os.path.join(tmp, "draft.txt")
            out_path = os.path.join(tmp, "cited.txt")
            with open(draft_path, "w", encoding="utf-8") as fh:
                fh.write("Short.\n\nFlow matching accurately simulates quantum transport dynamics.")

            fake_hit = {
                "text": "Flow matching accurately simulates quantum transport dynamics.",
                "metadata": {"citation_source": "Lipman 2026", "document": "lipman2026.pdf"},
                "chunk_index": 0,
                "rrf_score": 0.95,
            }
            fake_reply = SimpleNamespace(
                content="CITED: Flow matching accurately simulates quantum transport dynamics \\cite{cite_1}.\nREASON: Supported.",
                prompt_tokens=10,
                completion_tokens=10,
            )
            resources = (MagicMock(), MagicMock(), [fake_hit["text"]], [fake_hit["metadata"]])

            with patch.dict(os.environ, {"CITATION_CITER_CONCURRENCY": "not_a_number"}), \
                 patch.object(agent5_batch_citer, "CITATION_CITER_CONTEXTUALIZE", False), \
                 patch.object(agent5_batch_citer, "CITATION_CITER_JUDGE", False), \
                 patch.object(agent5_batch_citer, "_batch_needs_citation", return_value=[True]), \
                 patch.object(agent5_batch_citer, "hybrid_search", return_value=[fake_hit]), \
                 patch.object(agent5_batch_citer, "rerank_candidates", side_effect=lambda q, h, top_k=3: h[:top_k]), \
                 patch.object(agent5_batch_citer, "chat", return_value=fake_reply):
                written = agent5_batch_citer.run_batch_citer(draft_path, out_path, search_resources=resources)

            self.assertEqual(written, out_path)
            ev_path = os.path.join(tmp, "cited_citation_evidence.json")
            with open(ev_path, encoding="utf-8") as fh:
                ev = json.load(fh)
            self.assertIn("cite_1", ev)
            self.assertEqual(ev["cite_1"]["citation_source"], "Lipman 2026")


class TestAgent6Hardening(unittest.TestCase):
    def test_ingest_manual_pdf_forwards_force_flag(self):
        with patch.object(agent6_manual_ingestor, "ingest_pdfs", return_value={"processed": 1}) as mock_ingest:
            agent6_manual_ingestor.ingest_manual_pdf("/tmp/a.pdf", citation_string="Label", force=True)
        self.assertFalse(mock_ingest.call_args.kwargs["skip_ingested"])

    def test_manual_handler_skips_non_pdf_and_catches_exceptions(self):
        handler = agent6_manual_ingestor.ManualPDFHandler()
        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, "junk.pdf")
            with open(bad, "wb") as fh:
                fh.write(b"not a pdf")
            with patch.object(agent6_manual_ingestor, "ingest_manual_pdf") as mock_ingest:
                handler._process(bad)
            mock_ingest.assert_not_called()

            good = os.path.join(tmp, "ok.pdf")
            with open(good, "wb") as fh:
                fh.write(b"%PDF-1.4 ok")
            with patch.object(agent6_manual_ingestor, "ingest_manual_pdf", side_effect=RuntimeError("boom")):
                # Must not propagate unhandled exception out of timer thread
                handler._process(good)


class TestAgent7Hardening(unittest.TestCase):
    def test_repl_condenses_only_once_per_follow_up_turn(self):
        agent = agent7_research_chat.ResearchChat(top_k=2, search_resources=(None, None, [], []))
        agent.history = [
            {"role": "user", "content": "Tell me about quantum flow matching"},
            {"role": "assistant", "content": "Quantum flow matching uses pure-state manifolds."},
        ]
        condense_calls = []

        def fake_condense(q):
            condense_calls.append(q)
            return "how does quantum flow matching work on open systems"

        inputs = iter(["how does it work on open systems?", "quit"])
        with patch("builtins.input", side_effect=lambda _: next(inputs)), \
             patch.object(agent7_research_chat, "CHAT_CONDENSE", True), \
             patch.object(agent, "_condense", side_effect=fake_condense), \
             patch.object(agent7_research_chat, "hybrid_search", return_value=[]), \
             patch.object(agent7_research_chat, "chat_stream", return_value=iter(["Answer."])):
            agent7_research_chat.run_repl(agent)

        self.assertEqual(len(condense_calls), 1)
        self.assertEqual(agent.last_query, "how does quantum flow matching work on open systems")

    def test_search_degrades_gracefully_when_index_is_unloaded(self):
        agent = agent7_research_chat.ResearchChat(top_k=2, search_resources=(None, None, [], []))
        with patch.object(agent7_research_chat, "hybrid_search", side_effect=AttributeError("NoneType has no query")):
            self.assertEqual(agent._search("quantum transport"), [])

    def test_fold_memory_caps_memory_length(self):
        agent = agent7_research_chat.ResearchChat(top_k=2, search_resources=(None, None, [], []))
        huge = "word " * 2000
        with patch.object(agent7_research_chat, "chat", return_value=SimpleNamespace(content=huge)):
            agent._fold_memory([{"role": "user", "content": "hi"}])
        self.assertLessEqual(len(agent.memory), agent._MAX_MEMORY_CHARS + 5)


class TestAgent8Hardening(unittest.TestCase):
    def test_second_pass_escalation_does_not_raise_keyerror_in_markdown(self):
        entry = {
            "sentence_index": 0,
            "sentence": "Flow matching scales linearly \\cite{cite_1}.",
            "citation_source": "Doe 2026",
            "cite_key": "cite_1",
            "judgement": "Partially supports",
            "confidence": "Medium",
            "evidence_sufficiency": "Partial",
            "escalated": True,
            "first_pass_verdict": "Unclear / insufficient evidence",
            "evidence_hits": 4,
            "slots": {},
        }
        # Previously raised KeyError: 'first_judgement' and KeyError: 'reason'
        lines = agent8_verifier._entry_block(entry)
        joined = "\n".join(lines)
        self.assertIn("Escalated", joined)
        self.assertIn("Unclear / insufficient evidence", joined)

    def test_replayed_only_draft_skips_loading_search_resources_and_caches_source_assessment(self):
        with tempfile.TemporaryDirectory() as tmp:
            draft = os.path.join(tmp, "draft.txt")
            cites = os.path.join(tmp, "draft_citations.json")
            ev_path = os.path.join(tmp, "draft_citation_evidence.json")
            with open(draft, "w", encoding="utf-8") as fh:
                fh.write("Claim one \\cite{cite_1}. Claim two \\cite{cite_1}.")
            with open(cites, "w", encoding="utf-8") as fh:
                json.dump({"Doe 2026": "cite_1"}, fh)
            with open(ev_path, "w", encoding="utf-8") as fh:
                json.dump({
                    "cite_1": {
                        "key": "cite_1",
                        "citation_source": "Doe 2026",
                        "document": "doe2026.pdf",
                        "evidence": "Claim one and claim two are both shown explicitly.",
                    }
                }, fh)

            verdict = {
                "judgement": "Supports",
                "model_judgement": "Supports",
                "confidence": "High",
                "evidence_sufficiency": "Sufficient",
                "supporting_span": "Claim one and claim two are both shown explicitly.",
                "span_verified": True,
                "reason": "Direct quote.",
                "slots": {},
            }
            fake_eval = {"grade": "A", "badge": "A", "grade_label": "Peer-reviewed", "rationale": "ok"}
            with patch("research_assistant.shared.db.load_search_resources") as mock_load_db, \
                 patch.object(agent8_verifier, "_judge_once", return_value=verdict), \
                 patch.object(agent8_verifier, "_load_downloaded_manifest", return_value={}), \
                 patch.object(agent8_verifier, "assess_source", return_value=fake_eval) as mock_assess, \
                 patch("research_assistant.shared.metrics.record_metric"):
                report = agent8_verifier.verify_draft(draft, citations_path=cites)

            mock_load_db.assert_not_called()
            # Cited twice, assessed once via cache
            mock_assess.assert_called_once()
            self.assertEqual(report["totals"]["judged"], 2)


if __name__ == "__main__":
    unittest.main()
