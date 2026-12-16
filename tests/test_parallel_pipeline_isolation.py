from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import orchestrate
from research_assistant import config
from research_assistant.agents import (
    agent0_discoverer,
    agent1_extractor,
    agent2_fetcher,
    agent3_ingestor,
)
from research_assistant.schemas import Reference
from research_assistant.shared import (
    docling_extract,
    extract as shared_extract,
    ingestion,
    manifest,
    pipeline_status,
)
from research_assistant.shared.paper_header import PaperHeader
from research_assistant.shared.paper_index import PaperIndex
from research_assistant.shared.source_key import pdf_key
from research_assistant.tasks import retrieval


def _minimal_pdf_bytes() -> bytes:
    return b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


class TestAgent0DiscoveryIsolation(unittest.TestCase):
    def test_save_seeds_concurrent_threads_merge_without_losing_queries(self):
        with tempfile.TemporaryDirectory() as tmp:
            seeds_path = os.path.join(tmp, "seed_papers.json")
            real_atomic = agent0_discoverer.atomic_write_json
            barrier = threading.Barrier(2)

            def slow_atomic(path, data, **kwargs):
                time.sleep(0.03)
                return real_atomic(path, data, **kwargs)

            errors: list[BaseException] = []

            def worker(q_key: str, pdf_name: str):
                try:
                    barrier.wait(timeout=5)
                    agent0_discoverer._save_seeds({q_key: {"key": f"file:{q_key}", "path": pdf_name}})
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            with patch.object(agent0_discoverer, "SEED_PAPERS_PATH", seeds_path), \
                 patch.object(agent0_discoverer, "atomic_write_json", side_effect=slow_atomic):
                t1 = threading.Thread(target=worker, args=("query one", "/tmp/p1.pdf"))
                t2 = threading.Thread(target=worker, args=("query two", "/tmp/p2.pdf"))
                t1.start()
                t2.start()
                t1.join(timeout=10)
                t2.join(timeout=10)

            self.assertEqual(errors, [])
            with open(seeds_path, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
            self.assertIn("query one", saved)
            self.assertIn("query two", saved)

    def test_save_discovery_trace_concurrent_threads_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            traces_path = os.path.join(tmp, "discovery_traces.json")
            real_atomic = agent0_discoverer.atomic_write_json
            barrier = threading.Barrier(2)

            def slow_atomic(path, data, **kwargs):
                time.sleep(0.03)
                return real_atomic(path, data, **kwargs)

            errors: list[BaseException] = []

            def worker(q_key: str, step: int):
                try:
                    barrier.wait(timeout=5)
                    agent0_discoverer._save_discovery_trace(q_key, {"step": step})
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            with patch.object(agent0_discoverer, "DISCOVERY_TRACES_PATH", traces_path), \
                 patch.object(agent0_discoverer, "atomic_write_json", side_effect=slow_atomic):
                t1 = threading.Thread(target=worker, args=("trace_a", 1))
                t2 = threading.Thread(target=worker, args=("trace_b", 2))
                t1.start()
                t2.start()
                t1.join(timeout=10)
                t2.join(timeout=10)

            self.assertEqual(errors, [])
            with open(traces_path, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
            self.assertEqual(saved["trace_a"], {"step": 1})
            self.assertEqual(saved["trace_b"], {"step": 2})

    def test_discover_from_file_uses_unique_temp_files_without_part_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = os.path.join(tmp, "raw")
            seeds_path = os.path.join(tmp, "seed_papers.json")
            barrier = threading.Barrier(2)
            results: list[str | None] = []
            errors: list[BaseException] = []

            def worker(q_name: str, payload: bytes, fname: str):
                try:
                    barrier.wait(timeout=5)
                    res = agent0_discoverer.discover_from_file(
                        query=q_name,
                        file_input=payload,
                        filename=fname,
                        force=True,
                    )
                    results.append(res)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            pdf_a = _minimal_pdf_bytes() + b"% paper A\n"
            pdf_b = _minimal_pdf_bytes() + b"% paper B\n"
            with patch.object(agent0_discoverer, "RAW_DIR", raw_dir), \
                 patch.object(agent0_discoverer, "SEED_PAPERS_PATH", seeds_path), \
                 patch.object(agent0_discoverer, "_inspect_pdf", return_value=(None, None, None)):
                t1 = threading.Thread(target=worker, args=("seed alpha", pdf_a, "alpha.pdf"))
                t2 = threading.Thread(target=worker, args=("seed beta", pdf_b, "beta.pdf"))
                t1.start()
                t2.start()
                t1.join(timeout=10)
                t2.join(timeout=10)

            self.assertEqual(errors, [])
            self.assertEqual(len(results), 2)
            self.assertTrue(all(p and os.path.isfile(p) for p in results))
            leftovers = [f for f in os.listdir(raw_dir) if f.endswith((".part", ".tmp"))]
            self.assertEqual(leftovers, [])
            with open(seeds_path, "r", encoding="utf-8") as fh:
                seeds = json.load(fh)
            self.assertIn("seed alpha", seeds)
            self.assertIn("seed beta", seeds)

    def test_iterative_search_propagates_job_status_context(self):
        seen_job_ids: dict[str, str | None] = {}

        def fake_provider_a(q, limit):
            seen_job_ids["prov_a"] = getattr(pipeline_status._local, "current_job_id", None)
            return [{"title": "Paper A", "doi": "10.1000/a", "pdf_url": "https://example.org/a.pdf"}]

        def fake_provider_b(q, limit):
            seen_job_ids["prov_b"] = getattr(pipeline_status._local, "current_job_id", None)
            return [{"title": "Paper B", "doi": "10.1000/b", "pdf_url": "https://example.org/b.pdf"}]

        profile = {"raw_query": "quantum wires", "core_problem": "quantum wires"}
        with patch.object(agent0_discoverer, "_PROVIDERS", {"prov_a": fake_provider_a, "prov_b": fake_provider_b}), \
             patch.object(agent0_discoverer, "chat", side_effect=RuntimeError("skip llm")):
            with pipeline_status.job_status_context("job_agent0_ctx"):
                pipeline_status.set_status(active=True, stage="discover", stage_label="Discover")
                agent0_discoverer.iterative_search(profile, providers=["prov_a", "prov_b"], limit=3)

        self.assertEqual(seen_job_ids.get("prov_a"), "job_agent0_ctx")
        self.assertEqual(seen_job_ids.get("prov_b"), "job_agent0_ctx")


class TestAgent1ExtractorIsolation(unittest.TestCase):
    def test_run_extractor_target_pdfs_stages_temp_dir_and_leaves_sibling_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = os.path.join(tmp, "raw")
            xml_dir = os.path.join(raw_dir, "grobid_output")
            os.makedirs(raw_dir, exist_ok=True)
            seed_a = os.path.join(raw_dir, "seed_a.pdf")
            seed_b = os.path.join(raw_dir, "seed_b.pdf")
            for p in (seed_a, seed_b):
                with open(p, "wb") as fh:
                    fh.write(_minimal_pdf_bytes())

            citations_path = os.path.join(tmp, "extracted_citations.json")
            index_path = os.path.join(tmp, "paper_index.json")
            staged_calls: list[tuple[str, list[str]]] = []

            def fake_grobid_batch(pdf_dir: str, output_dir: str):
                staged_calls.append((pdf_dir, sorted(os.listdir(pdf_dir))))

            ref_a = Reference(
                source_file="seed_a.pdf",
                xml_id="b0",
                title="Cited Ref A",
                doi="10.1000/refa",
                raw_reference="Cited Ref A",
                extraction_method="grobid",
            )

            with patch.object(agent1_extractor, "RAW_DIR", raw_dir), \
                 patch.object(agent1_extractor, "XML_OUTPUT_DIR", xml_dir), \
                 patch.object(agent1_extractor, "EXTRACTED_CITATIONS_PATH", citations_path), \
                 patch.object(agent1_extractor, "PAPER_INDEX_PATH", index_path), \
                 patch.object(agent1_extractor, "grobid_alive", return_value=True), \
                 patch.object(agent1_extractor, "run_grobid_batch", side_effect=fake_grobid_batch), \
                 patch.object(agent1_extractor, "extract_references", return_value=([ref_a], "grobid")), \
                 patch.object(
                     agent1_extractor,
                     "_article_from_grobid",
                     return_value={"source_file": "seed_a.pdf", "title": "Seed A", "doi": None, "authors": []},
                 ):
                res = agent1_extractor.run_extractor(target_pdfs=[seed_a])

            self.assertEqual(res["reference_count"], 1)
            self.assertEqual(res["processed"], 1)
            self.assertEqual(len(staged_calls), 1)
            stage_dir, staged_files = staged_calls[0]
            self.assertNotEqual(os.path.abspath(stage_dir), os.path.abspath(raw_dir))
            self.assertEqual(staged_files, ["seed_a.pdf"])
            self.assertFalse(os.path.exists(stage_dir))
            self.assertTrue(os.path.isfile(os.path.join(raw_dir, "processed", "seed_a.pdf")))
            self.assertTrue(os.path.isfile(seed_b))

    def test_run_extractor_target_pdfs_finds_seed_already_in_processed(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = os.path.join(tmp, "raw")
            processed_dir = os.path.join(raw_dir, "processed")
            xml_dir = os.path.join(raw_dir, "grobid_output")
            os.makedirs(processed_dir, exist_ok=True)
            moved_seed = os.path.join(processed_dir, "seed_a.pdf")
            with open(moved_seed, "wb") as fh:
                fh.write(_minimal_pdf_bytes())

            citations_path = os.path.join(tmp, "extracted_citations.json")
            index_path = os.path.join(tmp, "paper_index.json")
            ref_a = Reference(
                source_file="seed_a.pdf",
                xml_id="b0",
                title="Cited Ref A",
                doi="10.1000/refa",
                raw_reference="Cited Ref A",
                extraction_method="grobid",
            )

            with patch.object(agent1_extractor, "RAW_DIR", raw_dir), \
                 patch.object(agent1_extractor, "XML_OUTPUT_DIR", xml_dir), \
                 patch.object(agent1_extractor, "EXTRACTED_CITATIONS_PATH", citations_path), \
                 patch.object(agent1_extractor, "PAPER_INDEX_PATH", index_path), \
                 patch.object(agent1_extractor, "grobid_alive", return_value=True), \
                 patch.object(agent1_extractor, "run_grobid_batch"), \
                 patch.object(agent1_extractor, "extract_references", return_value=([ref_a], "grobid")), \
                 patch.object(agent1_extractor, "_article_from_grobid", return_value=None):
                res = agent1_extractor.run_extractor(target_pdfs=[os.path.join(raw_dir, "seed_a.pdf")])

            self.assertEqual(res["processed"], 1)
            self.assertEqual(res["reference_count"], 1)
            self.assertTrue(os.path.isfile(moved_seed))
            self.assertFalse(os.path.exists(os.path.join(processed_dir, "seed_a_2.pdf")))

    def test_run_extractor_concurrent_citations_merge_and_dedupes_doi_none_articles(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = os.path.join(tmp, "raw")
            xml_dir = os.path.join(raw_dir, "grobid_output")
            os.makedirs(raw_dir, exist_ok=True)
            seed_a = os.path.join(raw_dir, "seed_a.pdf")
            seed_b = os.path.join(raw_dir, "seed_b.pdf")
            for p in (seed_a, seed_b):
                with open(p, "wb") as fh:
                    fh.write(_minimal_pdf_bytes())

            citations_path = os.path.join(tmp, "extracted_citations.json")
            index_path = os.path.join(tmp, "paper_index.json")
            barrier = threading.Barrier(2)
            errors: list[BaseException] = []

            def fake_extract_refs(pdf_path, grobid_ok):
                base = os.path.basename(pdf_path)
                return (
                    [
                        Reference(
                            source_file=base,
                            xml_id="b0",
                            title=f"Ref for {base}",
                            doi=f"10.1000/{base}",
                            raw_reference=f"Ref for {base}",
                            extraction_method="grobid",
                        )
                    ],
                    "grobid",
                )

            def fake_article(pdf_path):
                base = os.path.basename(pdf_path)
                return {"source_file": base, "title": f"Title {base}", "doi": None, "authors": []}

            def worker(target_pdf: str):
                try:
                    barrier.wait(timeout=5)
                    agent1_extractor.run_extractor(target_pdfs=[target_pdf])
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            with patch.object(agent1_extractor, "RAW_DIR", raw_dir), \
                 patch.object(agent1_extractor, "XML_OUTPUT_DIR", xml_dir), \
                 patch.object(agent1_extractor, "EXTRACTED_CITATIONS_PATH", citations_path), \
                 patch.object(agent1_extractor, "PAPER_INDEX_PATH", index_path), \
                 patch.object(agent1_extractor, "grobid_alive", return_value=True), \
                 patch.object(agent1_extractor, "run_grobid_batch"), \
                 patch.object(agent1_extractor, "extract_references", side_effect=fake_extract_refs), \
                 patch.object(agent1_extractor, "_article_from_grobid", side_effect=fake_article):
                t1 = threading.Thread(target=worker, args=(seed_a,))
                t2 = threading.Thread(target=worker, args=(seed_b,))
                t1.start()
                t2.start()
                t1.join(timeout=10)
                t2.join(timeout=10)

                self.assertEqual(errors, [])
                # Re-running on already-processed seed_a must not duplicate its doi=None article
                agent1_extractor.run_extractor(target_pdfs=[seed_a])

            with open(citations_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(len(payload["references"]), 2)
            self.assertEqual(len(payload["articles"]), 2)
            src_files = {a["source_file"] for a in payload["articles"]}
            self.assertEqual(src_files, {"seed_a.pdf", "seed_b.pdf"})


class TestAgent2FetcherIsolationAndLimiter(unittest.TestCase):
    def test_shared_domain_limiter_spaces_same_domain_not_different_domains(self):
        limiter = agent2_fetcher._SHARED_DOMAIN_LIMITER
        self.assertIsInstance(limiter, agent2_fetcher._DomainRateLimiter)
        limiter.reset()

        barrier = threading.Barrier(2)
        t_start = time.monotonic()

        def hit_same():
            barrier.wait(timeout=5)
            limiter.wait("test_domain_a", 0.08)

        t1 = threading.Thread(target=hit_same)
        t2 = threading.Thread(target=hit_same)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        elapsed_same = time.monotonic() - t_start
        self.assertGreaterEqual(elapsed_same, 0.07)

        t_diff_start = time.monotonic()
        limiter.wait("test_domain_b", 0.5)
        limiter.wait("test_domain_c", 0.5)
        elapsed_diff = time.monotonic() - t_diff_start
        self.assertLess(elapsed_diff, 0.1)

    def test_concurrent_fetch_papers_merge_manifests_and_return_scoped_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            cit_path = os.path.join(tmp, "extracted_citations.json")
            dl_path = os.path.join(tmp, "downloaded.json")
            fail_path = os.path.join(tmp, "failed_downloads.json")
            pulled_dir = os.path.join(tmp, "pulled_pdfs")
            idx_path = os.path.join(tmp, "paper_index.json")

            with open(cit_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "references": [
                            {"source_file": "seed_a.pdf", "xml_id": "b1", "doi": "10.1000/a1", "title": "A1"},
                            {"source_file": "seed_a.pdf", "xml_id": "b2", "doi": "10.1000/a2", "title": "A2"},
                            {"source_file": "seed_b.pdf", "xml_id": "b1", "doi": "10.1000/b1", "title": "B1"},
                            {"source_file": "seed_b.pdf", "xml_id": "b2", "doi": "10.1000/b2", "title": "B2"},
                        ]
                    },
                    fh,
                )

            def fake_single_ref(key, ref, **kwargs):
                time.sleep(0.03)
                ok = key.endswith("1")
                if ok:
                    pdf_file = os.path.join(pulled_dir, f"{key.replace(':', '_')}.pdf")
                    rec = {
                        "key": key,
                        "path": pdf_file,
                        "evidence_tier": "full_text",
                        "title": ref.get("title"),
                        "doi": ref.get("doi"),
                        "provider": "arxiv",
                        "fetched_at": "2026-12-02T00:00:00Z",
                    }
                    return {
                        "key": key,
                        "ref": ref,
                        "label": ref.get("title", key),
                        "saved": True,
                        "saved_fulltext": True,
                        "record": rec,
                        "record_path": pdf_file,
                        "provider": "arxiv",
                        "doi": ref.get("doi"),
                        "how": "grobid",
                        "reasons": [],
                        "is_upgradable_abstract": False,
                    }
                return {
                    "key": key,
                    "ref": ref,
                    "label": ref.get("title", key),
                    "saved": False,
                    "saved_fulltext": False,
                    "record": None,
                    "record_path": "",
                    "provider": None,
                    "doi": ref.get("doi"),
                    "how": "grobid",
                    "reasons": ["404 not found"],
                    "is_upgradable_abstract": False,
                }

            ret_map: dict[str, set[str]] = {}
            errors: list[BaseException] = []
            barrier = threading.Barrier(2)

            def run_fetch(seed_name: str):
                try:
                    barrier.wait(timeout=5)
                    ret_map[seed_name] = agent2_fetcher.fetch_papers(source_file=seed_name, workers=1)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            with patch.object(config, "DATA_DIR", tmp), \
                 patch.object(agent2_fetcher, "EXTRACTED_CITATIONS_PATH", cit_path), \
                 patch.object(agent2_fetcher, "DOWNLOADED_JSON_PATH", dl_path), \
                 patch.object(agent2_fetcher, "FAILED_DOWNLOADS_PATH", fail_path), \
                 patch.object(agent2_fetcher, "PULLED_PDFS_DIR", pulled_dir), \
                 patch.object(agent2_fetcher, "PAPER_INDEX_PATH", idx_path), \
                 patch.object(agent2_fetcher, "run_sweep"), \
                 patch.object(agent2_fetcher, "_fetch_single_reference", side_effect=fake_single_ref):
                t1 = threading.Thread(target=run_fetch, args=("seed_a.pdf",))
                t2 = threading.Thread(target=run_fetch, args=("seed_b.pdf",))
                t1.start()
                t2.start()
                t1.join(timeout=10)
                t2.join(timeout=10)

                self.assertEqual(errors, [])
                self.assertEqual(ret_map["seed_a.pdf"], {"doi:10.1000/a1", "doi:10.1000/a2"})
                self.assertEqual(ret_map["seed_b.pdf"], {"doi:10.1000/b1", "doi:10.1000/b2"})

                # Verify 2-positional-arg _checkpoint compatibility preserves concurrent entries
                agent2_fetcher._checkpoint(
                    {"doi:10.1000/c1": {"key": "doi:10.1000/c1", "path": "/tmp/c1.pdf", "evidence_tier": "full_text"}},
                    {},
                )

            with open(dl_path, "r", encoding="utf-8") as fh:
                dl_data = json.load(fh)
            with open(fail_path, "r", encoding="utf-8") as fh:
                fail_data = json.load(fh)

            self.assertIn("doi:10.1000/a1", dl_data)
            self.assertIn("doi:10.1000/b1", dl_data)
            self.assertIn("doi:10.1000/c1", dl_data)
            self.assertIn("doi:10.1000/a2", fail_data)
            self.assertIn("doi:10.1000/b2", fail_data)

    def test_fetch_papers_empty_scope_does_not_leak_other_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            cit_path = os.path.join(tmp, "extracted_citations.json")
            dl_path = os.path.join(tmp, "downloaded.json")
            fail_path = os.path.join(tmp, "failed_downloads.json")
            pulled_dir = os.path.join(tmp, "pulled_pdfs")
            idx_path = os.path.join(tmp, "paper_index.json")

            with open(cit_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "references": [
                            {
                                "source_file": "seed_other.pdf",
                                "xml_id": "b1",
                                "doi": "10.1000/other1",
                                "title": "Sibling Seed Reference",
                            }
                        ]
                    },
                    fh,
                )

            with patch.object(config, "DATA_DIR", tmp), \
                 patch.object(agent2_fetcher, "EXTRACTED_CITATIONS_PATH", cit_path), \
                 patch.object(agent2_fetcher, "DOWNLOADED_JSON_PATH", dl_path), \
                 patch.object(agent2_fetcher, "FAILED_DOWNLOADS_PATH", fail_path), \
                 patch.object(agent2_fetcher, "PULLED_PDFS_DIR", pulled_dir), \
                 patch.object(agent2_fetcher, "PAPER_INDEX_PATH", idx_path), \
                 patch.object(agent2_fetcher, "run_sweep"), \
                 patch.object(agent2_fetcher, "_fetch_single_reference") as mock_fetch:
                result_keys = agent2_fetcher.fetch_papers(source_file="seed_mine.pdf", workers=1)

            self.assertEqual(result_keys, set())
            mock_fetch.assert_not_called()


class TestAgent3OrchestrateAndRetrievalScoping(unittest.TestCase):
    def test_run_ingestor_target_keys_scopes_pdfs_and_locks_abstract_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            dl_path = os.path.join(tmp, "downloaded.json")
            man_path = os.path.join(tmp, "ingested_v3.json")
            idx_path = os.path.join(tmp, "paper_index.json")
            lock_path = os.path.join(tmp, "ingest.lock")
            pdf1 = os.path.join(tmp, "k1.pdf")
            pdf2 = os.path.join(tmp, "k2.pdf")
            for p in (pdf1, pdf2):
                with open(p, "wb") as fh:
                    fh.write(_minimal_pdf_bytes())

            with open(dl_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "k1": {
                            "key": "k1",
                            "path": pdf1,
                            "evidence_tier": "full_text",
                            "title": "Paper K1",
                            "provider": "arxiv",
                            "fetched_at": "2026-12-02T00:00:00Z",
                        },
                        "k2": {
                            "key": "k2",
                            "path": pdf2,
                            "evidence_tier": "full_text",
                            "title": "Paper K2",
                            "provider": "arxiv",
                            "fetched_at": "2026-12-02T00:00:00Z",
                        },
                        "k3": {
                            "key": "k3",
                            "path": None,
                            "evidence_tier": "abstract_only",
                            "title": "Abstract K3",
                            "abstract": "Abstract text for K3 in topological insulators.",
                        },
                        "k4": {
                            "key": "k4",
                            "path": None,
                            "evidence_tier": "abstract_only",
                            "title": "Abstract K4",
                            "abstract": "Abstract text for K4 in superconducting nanowires.",
                        },
                    },
                    fh,
                )

            lock_states: dict[str, bool] = {}

            def fake_upsert(entries):
                lock_states["abstract_upsert_locked"] = pipeline_status._is_ingest_locked()
                lock_states["abstract_docs"] = sorted({e["document"] for e in entries})
                return len(entries)

            def fake_ingest_pdfs(pdfs_arg, **kwargs):
                lock_states["ingest_pdfs_locked_on_entry"] = pipeline_status._is_ingest_locked()
                lock_states["ingest_pdfs_paths"] = list(pdfs_arg.keys())
                return {"processed": len(pdfs_arg), "skipped": 0, "inserted": 3, "failed": []}

            with patch.object(config, "DATA_DIR", tmp), \
                 patch.object(config, "PAPER_INDEX_PATH", idx_path), \
                 patch.object(agent3_ingestor, "DOWNLOADED_JSON_PATH", dl_path), \
                 patch.object(manifest, "MANIFEST_PATH", man_path), \
                 patch.object(ingestion, "INGEST_LOCK_PATH", lock_path), \
                 patch.object(ingestion, "upsert_corpus", side_effect=fake_upsert), \
                 patch.object(ingestion, "last_summary_run", {"failed_docs": []}), \
                 patch("research_assistant.shared.db.open_store", side_effect=RuntimeError("skip store")), \
                 patch.object(agent3_ingestor, "ingest_pdfs", side_effect=fake_ingest_pdfs):
                res = agent3_ingestor.run_ingestor(workers=2, target_keys={"k1", "k3"})

            self.assertEqual(res["processed"], 1)
            self.assertTrue(lock_states.get("abstract_upsert_locked"))
            self.assertEqual(lock_states.get("abstract_docs"), ["k3"])
            self.assertFalse(lock_states.get("ingest_pdfs_locked_on_entry"))
            self.assertEqual(lock_states.get("ingest_pdfs_paths"), [pdf1])

    def test_orchestrate_extract_fetch_ingest_refs_scoping_and_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = os.path.join(tmp, "raw")
            proc_dir = os.path.join(raw_dir, "processed")
            os.makedirs(proc_dir, exist_ok=True)
            moved_seed = os.path.join(proc_dir, "seed.pdf")
            with open(moved_seed, "wb") as fh:
                fh.write(_minimal_pdf_bytes())

            seen_seed_calls: list[tuple[dict, dict]] = []
            seen_extract_calls: list[dict] = []
            seen_ingestor_calls: list[dict] = []

            def fake_ingest_pdfs(seed_map, **kwargs):
                seen_seed_calls.append((dict(seed_map), dict(kwargs)))
                return {"processed": 1, "skipped": 0, "inserted": 1, "failed": []}

            def fake_run_extractor(**kwargs):
                seen_extract_calls.append(dict(kwargs))
                return {"reference_count": 2, "processed": 1, "failed": 0}

            def fake_run_ingestor(**kwargs):
                seen_ingestor_calls.append(dict(kwargs))
                return {"processed": 1, "skipped": 0, "inserted": 2, "failed": []}

            orig_seed = os.path.join(raw_dir, "seed.pdf")
            with patch.object(config, "RAW_DIR", raw_dir), \
                 patch.object(orchestrate, "ingest_pdfs", side_effect=fake_ingest_pdfs), \
                 patch.object(orchestrate.agent1_extractor, "run_extractor", side_effect=fake_run_extractor), \
                 patch.object(orchestrate.agent2_fetcher, "fetch_papers", return_value={"doi:10.1/b", "doi:10.1/a"}), \
                 patch.object(orchestrate.agent3_ingestor, "run_ingestor", side_effect=fake_run_ingestor):
                orchestrate.ingest_seed({
                    "seed_path": orig_seed,
                    "seed_label": "Seed",
                    "workers": 1,
                    "force": False,
                    "enable_ocr": True,
                })
                orchestrate.extract({"seed_paths": {orig_seed: "Seed"}})
                fetch_out = orchestrate.fetch({"seed_paths": {orig_seed: "Seed"}})
                orchestrate.ingest_refs({"workers": 2, "force": False, "fetched_keys": fetch_out["fetched_keys"]})
                orchestrate.ingest_refs({"workers": 2, "force": False})

            self.assertEqual(seen_seed_calls[0][0], {moved_seed: "Seed"})
            self.assertEqual(seen_seed_calls[0][1], {"workers": 1, "skip_ingested": True, "enable_ocr": True})
            self.assertEqual(seen_extract_calls[0], {"target_pdfs": [orig_seed]})
            self.assertEqual(fetch_out, {"fetched_keys": ["doi:10.1/a", "doi:10.1/b"]})
            self.assertEqual(
                seen_ingestor_calls[0],
                {"workers": 2, "force": False, "target_keys": ["doi:10.1/a", "doi:10.1/b"]},
            )
            self.assertEqual(seen_ingestor_calls[1], {"workers": 2, "force": False})

    def test_retrieval_handles_source_keys_set_and_legacy_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = os.path.join(tmp, "seed.pdf")
            with open(pdf_path, "wb") as fh:
                fh.write(_minimal_pdf_bytes())

            with patch("research_assistant.agents.agent1_extractor.extract_citations_from_pdf", return_value=[]), \
                 patch("research_assistant.agents.agent2_fetcher.fetch_papers", return_value={"doi:10.1000/a"}), \
                 patch.object(retrieval, "ingest_pdfs") as mock_ingest, \
                 patch("research_assistant.agents.agent3_ingestor.run_ingestor") as mock_ingestor:
                retrieval._ensure_references_built_for_pdf(pdf_path)

            mock_ingest.assert_not_called()
            mock_ingestor.assert_called_once_with(
                workers=config.INGEST_WORKERS,
                target_keys={"doi:10.1000/a"},
            )

            legacy_dict = {pdf_path: "Legacy Label"}
            with patch("research_assistant.agents.agent1_extractor.extract_citations_from_pdf", return_value=[]), \
                 patch("research_assistant.agents.agent2_fetcher.fetch_papers", return_value=legacy_dict), \
                 patch.object(retrieval, "ingest_pdfs") as mock_ingest2, \
                 patch("research_assistant.agents.agent3_ingestor.run_ingestor") as mock_ingestor2:
                retrieval._ensure_references_built_for_pdf(pdf_path)

            mock_ingestor2.assert_not_called()
            mock_ingest2.assert_called_once()
            self.assertEqual(mock_ingest2.call_args[0][0], legacy_dict)
            self.assertEqual(mock_ingest2.call_args.kwargs["workers"], config.INGEST_WORKERS)


class TestThreeStageIngestionAndCacheSafety(unittest.TestCase):
    def test_ingest_pdfs_does_not_hold_ingest_lock_during_stage2_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf1 = os.path.join(tmp, "paper1.pdf")
            pdf2 = os.path.join(tmp, "paper2.pdf")
            for p in (pdf1, pdf2):
                with open(p, "wb") as fh:
                    fh.write(_minimal_pdf_bytes())

            lock_path = os.path.join(tmp, "ingest.lock")
            man_path = os.path.join(tmp, "ingested_v3.json")
            idx_path = os.path.join(tmp, "paper_index.json")

            stage2_entered = threading.Event()
            allow_finish = threading.Event()
            lock_state_in_stage2: list[bool] = []
            completion_order: list[str] = []

            def fake_process(path, label, images_dir=None, enable_ocr=None, ocr_engine=None):
                lock_state_in_stage2.append(pipeline_status._is_ingest_locked())
                if os.path.basename(path) == "paper1.pdf":
                    stage2_entered.set()
                    allow_finish.wait(timeout=5)
                return [
                    {
                        "document": pdf_key(path),
                        "citation": label,
                        "page": 0,
                        "type": "text_chunk",
                        "content": f"Content for {label}",
                        "extraction": "docling",
                    }
                ]

            def run_t1():
                ingestion.ingest_pdfs({pdf1: "Paper 1"}, workers=1, rebuild_index=False)
                completion_order.append("t1")

            with patch.object(ingestion, "INGEST_LOCK_PATH", lock_path), \
                 patch.object(ingestion, "PAPER_INDEX_PATH", idx_path), \
                 patch.object(manifest, "MANIFEST_PATH", man_path), \
                 patch.object(ingestion, "is_grobid_alive", return_value=False), \
                 patch.object(ingestion, "process_pdf", side_effect=fake_process), \
                 patch.object(ingestion, "upsert_corpus", side_effect=lambda c: len(c)), \
                 patch.object(ingestion, "run_sweep"), \
                 patch.object(ingestion, "open_store", side_effect=RuntimeError("no store")), \
                 patch.object(docling_extract, "release_converters"):
                t1 = threading.Thread(target=run_t1)
                t1.start()
                self.assertTrue(stage2_entered.wait(timeout=5))

                # Thread 2 completes Stage 1 -> Stage 2 -> Stage 3 while Thread 1 is paused in Stage 2
                res2 = ingestion.ingest_pdfs({pdf2: "Paper 2"}, workers=1, rebuild_index=False)
                completion_order.append("t2")
                self.assertEqual(res2["processed"], 1)

                allow_finish.set()
                t1.join(timeout=5)
                loaded_manifest = manifest.load()

            self.assertEqual(lock_state_in_stage2, [False, False])
            self.assertEqual(completion_order, ["t2", "t1"])
            self.assertIn(pdf_key(pdf1), loaded_manifest)
            self.assertIn(pdf_key(pdf2), loaded_manifest)

    def test_stage3_refilters_document_committed_by_sibling_during_stage2(self):
        with tempfile.TemporaryDirectory() as tmp:
            shared_pdf = os.path.join(tmp, "shared.pdf")
            with open(shared_pdf, "wb") as fh:
                fh.write(_minimal_pdf_bytes())

            lock_path = os.path.join(tmp, "ingest.lock")
            man_path = os.path.join(tmp, "ingested_v3.json")
            idx_path = os.path.join(tmp, "paper_index.json")

            barrier = threading.Barrier(2)
            upsert_calls: list[int] = []
            results: list[dict] = []

            def fake_process(path, label, images_dir=None, enable_ocr=None, ocr_engine=None):
                barrier.wait(timeout=5)
                return [
                    {
                        "document": pdf_key(path),
                        "citation": label,
                        "page": 0,
                        "type": "text_chunk",
                        "content": "Shared text chunk",
                        "extraction": "docling",
                    }
                ]

            def fake_upsert(corpus):
                upsert_calls.append(len(corpus))
                return len(corpus)

            def worker():
                results.append(ingestion.ingest_pdfs({shared_pdf: "Shared"}, workers=1, rebuild_index=False))

            with patch.object(ingestion, "INGEST_LOCK_PATH", lock_path), \
                 patch.object(ingestion, "PAPER_INDEX_PATH", idx_path), \
                 patch.object(manifest, "MANIFEST_PATH", man_path), \
                 patch.object(ingestion, "is_grobid_alive", return_value=False), \
                 patch.object(ingestion, "process_pdf", side_effect=fake_process), \
                 patch.object(ingestion, "upsert_corpus", side_effect=fake_upsert), \
                 patch.object(ingestion, "run_sweep"), \
                 patch.object(ingestion, "open_store", side_effect=RuntimeError("no store")), \
                 patch.object(docling_extract, "release_converters"):
                t1 = threading.Thread(target=worker)
                t2 = threading.Thread(target=worker)
                t1.start()
                t2.start()
                t1.join(timeout=5)
                t2.join(timeout=5)

            self.assertEqual(len(upsert_calls), 1)
            processed_counts = sorted(r["processed"] for r in results)
            skipped_counts = sorted(r["skipped"] for r in results)
            self.assertEqual(processed_counts, [0, 1])
            self.assertEqual(skipped_counts, [0, 1])

    def test_stage3_drops_title_duplicate_committed_by_sibling_during_stage2(self):
        with tempfile.TemporaryDirectory() as tmp:
            pulled_dir = os.path.join(tmp, "pulled_pdfs")
            os.makedirs(pulled_dir, exist_ok=True)
            pdf_keeper = os.path.join(pulled_dir, "doi_10.1000_x.pdf")
            pdf_dup = os.path.join(pulled_dir, "copy_x.pdf")
            for p in (pdf_keeper, pdf_dup):
                with open(p, "wb") as fh:
                    fh.write(_minimal_pdf_bytes())

            lock_path = os.path.join(tmp, "ingest.lock")
            man_path = os.path.join(tmp, "ingested_v3.json")
            idx_path = os.path.join(tmp, "paper_index.json")
            dl_path = os.path.join(tmp, "downloaded.json")

            shared_header = PaperHeader(
                title="Topological Quantum Computation in Disordered Wires",
                first_authors=("Alice Smith",),
                doi="10.1000/x",
                arxiv_id=None,
            )
            stage2_barrier = threading.Barrier(2)
            keeper_committed = threading.Event()
            upserted_docs: list[str] = []

            def fake_process(path, label, images_dir=None, enable_ocr=None, ocr_engine=None):
                stage2_barrier.wait(timeout=5)
                if os.path.basename(path) == "copy_x.pdf":
                    keeper_committed.wait(timeout=5)
                return [
                    {
                        "document": pdf_key(path),
                        "citation": label,
                        "page": 0,
                        "type": "text_chunk",
                        "content": f"Text from {os.path.basename(path)}",
                        "extraction": "docling",
                    }
                ]

            def fake_upsert(corpus):
                for entry in corpus:
                    upserted_docs.append(entry["document"])
                return len(corpus)

            def run_keeper():
                ingestion.ingest_pdfs({pdf_keeper: "Keeper"}, workers=1, rebuild_index=False)
                keeper_committed.set()

            def run_dup():
                ingestion.ingest_pdfs({pdf_dup: "Copy"}, workers=1, rebuild_index=False)

            with patch.object(ingestion, "INGEST_LOCK_PATH", lock_path), \
                 patch.object(ingestion, "PAPER_INDEX_PATH", idx_path), \
                 patch.object(ingestion, "PULLED_PDFS_DIR", pulled_dir), \
                 patch.object(ingestion, "DOWNLOADED_JSON_PATH", dl_path), \
                 patch.object(manifest, "MANIFEST_PATH", man_path), \
                 patch.object(ingestion, "is_grobid_alive", return_value=False), \
                 patch.object(ingestion, "read_header", return_value=shared_header), \
                 patch.object(ingestion, "process_pdf", side_effect=fake_process), \
                 patch.object(ingestion, "upsert_corpus", side_effect=fake_upsert), \
                 patch.object(ingestion, "run_sweep"), \
                 patch.object(ingestion, "open_store", side_effect=RuntimeError("no store")), \
                 patch.object(docling_extract, "release_converters"):
                t1 = threading.Thread(target=run_keeper)
                t2 = threading.Thread(target=run_dup)
                t1.start()
                t2.start()
                t1.join(timeout=5)
                t2.join(timeout=5)

            self.assertEqual(upserted_docs, [pdf_key(pdf_keeper)])
            idx = PaperIndex.load(idx_path)
            resolved = idx.resolve(pdf_key(pdf_dup))
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved.document, pdf_key(pdf_keeper))

    def test_docling_converter_lock_and_active_conversion_release_guard(self):
        sentinel = object()
        orig_digital = docling_extract._DIGITAL_CONVERTER
        orig_ocr = docling_extract._OCR_CONVERTER
        try:
            docling_extract._DIGITAL_CONVERTER = sentinel
            docling_extract._OCR_CONVERTER = None
            with patch.object(docling_extract, "_trim_native_memory") as mock_trim:
                with docling_extract._conversion_session():
                    docling_extract.release_converters()
                    self.assertIs(docling_extract._DIGITAL_CONVERTER, sentinel)
                    mock_trim.assert_not_called()
                docling_extract.release_converters()
                self.assertIsNone(docling_extract._DIGITAL_CONVERTER)
                mock_trim.assert_called_once()
        finally:
            docling_extract._DIGITAL_CONVERTER = orig_digital
            docling_extract._OCR_CONVERTER = orig_ocr

    def test_docling_cache_and_tei_cache_use_atomic_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = os.path.join(tmp, "sample.pdf")
            with open(pdf_path, "wb") as fh:
                fh.write(_minimal_pdf_bytes())

            doc_cache_dir = os.path.join(tmp, "docling_cache")
            images_dir = os.path.join(tmp, "images")
            tei_dir = os.path.join(tmp, "grobid_tei")

            fake_doc = MagicMock()
            fake_doc.name = "Sample Paper"
            fake_doc.texts = [SimpleNamespace(label="text", text="Hello body.", prov=[])]
            fake_doc.pictures = []
            fake_doc.tables = []
            fake_doc.model_dump.return_value = {"name": "Sample Paper", "texts": []}

            fake_conv = MagicMock()
            fake_conv.convert.return_value = SimpleNamespace(document=fake_doc)

            real_atomic = docling_extract.atomic_write
            atomic_calls: list[str] = []

            def spy_docling_atomic(path, *args, **kwargs):
                atomic_calls.append(path)
                return real_atomic(path, *args, **kwargs)

            with patch.object(config, "DOCLING_CACHE_DIR", doc_cache_dir), \
                 patch.object(config, "IMAGES_DIR", images_dir), \
                 patch.object(docling_extract, "needs_ocr", return_value=False), \
                 patch.object(docling_extract, "get_digital_converter", return_value=fake_conv), \
                 patch.object(docling_extract, "atomic_write", side_effect=spy_docling_atomic), \
                 patch.object(docling_extract, "_trim_native_memory"):
                doc_out = docling_extract.extract_docling(pdf_path, key="sample.pdf")

            self.assertEqual(doc_out.title, "Sample Paper")
            self.assertEqual(len(atomic_calls), 1)
            self.assertTrue(os.path.isfile(atomic_calls[0]))
            self.assertEqual([f for f in os.listdir(doc_cache_dir) if f.endswith(".tmp")], [])

            tei_calls: list[tuple[str, bool]] = []
            real_extract_atomic = shared_extract.atomic_write

            def spy_tei_atomic(path, binary=False, **kwargs):
                tei_calls.append((path, binary))
                return real_extract_atomic(path, binary=binary, **kwargs)

            valid_tei = (
                b'<TEI xmlns="http://www.tei-c.org/ns/1.0">'
                b"<teiHeader><fileDesc><titleStmt><title>T</title></titleStmt>"
                b"<sourceDesc><biblStruct><analytic/></biblStruct></sourceDesc></fileDesc>"
                b"<profileDesc><abstract><p>Abs</p></abstract></profileDesc></teiHeader>"
                b"<text><body><div><p>Body paragraph.</p></div></body></text></TEI>"
            )
            with patch.object(shared_extract, "GROBID_TEI_DIR", tei_dir), \
                 patch.object(shared_extract, "grobid_fulltext", return_value=valid_tei), \
                 patch.object(shared_extract, "atomic_write", side_effect=spy_tei_atomic):
                tei_doc = shared_extract.extract(pdf_path, key="sample.pdf")

            self.assertTrue(bool(tei_doc.abstract) or any(s.paragraphs for s in tei_doc.sections))
            self.assertEqual(len(tei_calls), 1)
            self.assertTrue(tei_calls[0][1])
            self.assertTrue(os.path.isfile(tei_calls[0][0]))

    def test_upsert_summaries_propagates_job_id_to_executor_threads(self):
        fake_col = MagicMock()
        fake_col.get.return_value = {"metadatas": []}
        fake_store = MagicMock()
        fake_store.get_or_create_collection.return_value = fake_col

        fake_emb = MagicMock()
        fake_emb.embed_documents.return_value = [[0.1, 0.2], [0.3, 0.4]]

        seen_ctx: list[tuple[str | None, bool]] = []

        def fake_chat(messages, **kwargs):
            seen_ctx.append((
                getattr(pipeline_status._local, "current_job_id", None),
                pipeline_status.is_cancel_requested(),
            ))
            return SimpleNamespace(content="Concise summary.")

        with patch.object(config, "LLM_BACKEND", "vertex"), \
             patch.object(ingestion, "SUMMARY_MODEL", "test-summary-model"), \
             patch.object(ingestion, "open_store", return_value=fake_store), \
             patch.object(ingestion, "check_embedder"), \
             patch("research_assistant.shared.llm.get_embeddings", return_value=fake_emb), \
             patch("research_assistant.shared.llm.chat", side_effect=fake_chat):
            with pipeline_status.job_status_context("job_alpha"):
                pipeline_status.set_status(active=True, stage="ingest_refs", stage_label="Ingest")
                with pipeline_status.job_status_context("job_beta"):
                    pipeline_status.set_status(active=True, stage="ingest_refs", stage_label="Ingest")

                made = ingestion.upsert_summaries(
                    {"doc1": "Paper 1 body text", "doc2": "Paper 2 body text"},
                    {"doc1": "Doc 1", "doc2": "Doc 2"},
                )
                self.assertEqual(made, 2)
                self.assertEqual(len(seen_ctx), 2)
                self.assertTrue(all(jid == "job_alpha" and not cancelled for jid, cancelled in seen_ctx))

                # Cancelling job_alpha only cancels job_alpha, never poisoning job_beta
                pipeline_status.request_cancel("stop alpha", job_id="job_alpha")
                made_cancelled = ingestion.upsert_summaries(
                    {"doc3": "Paper 3 body text"},
                    {"doc3": "Doc 3"},
                )
                self.assertEqual(made_cancelled, 0)

            with pipeline_status.job_status_context("job_beta"):
                self.assertFalse(pipeline_status.is_cancel_requested())

    def test_stage3_skips_failed_stage2_doi_pdf_and_preserves_working_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            pulled_dir = os.path.join(tmp, "pulled_pdfs")
            os.makedirs(pulled_dir, exist_ok=True)
            pdf_fail = os.path.join(pulled_dir, "doi_10.1000_fail.pdf")
            pdf_ok = os.path.join(pulled_dir, "copy_ok.pdf")
            for p in (pdf_fail, pdf_ok):
                with open(p, "wb") as fh:
                    fh.write(_minimal_pdf_bytes())

            lock_path = os.path.join(tmp, "ingest.lock")
            man_path = os.path.join(tmp, "ingested_v3.json")
            idx_path = os.path.join(tmp, "paper_index.json")
            dl_path = os.path.join(tmp, "downloaded.json")

            shared_header = PaperHeader(
                title="Quantum Phase Transitions in One-Dimensional Systems",
                first_authors=("Alice Smith",),
                doi="10.1000/fail",
                arxiv_id=None,
            )
            upserted_docs: list[str] = []

            def fake_process(path, label, images_dir=None, enable_ocr=None, ocr_engine=None):
                if os.path.basename(path) == "doi_10.1000_fail.pdf":
                    raise RuntimeError("Corrupt primary PDF")
                return [
                    {
                        "document": pdf_key(path),
                        "citation": label,
                        "page": 0,
                        "type": "text_chunk",
                        "content": "Valid chunk from copy_ok.pdf",
                        "extraction": "docling",
                    }
                ]

            def fake_upsert(corpus):
                for entry in corpus:
                    upserted_docs.append(entry["document"])
                return len(corpus)

            with patch.object(ingestion, "INGEST_LOCK_PATH", lock_path), \
                 patch.object(ingestion, "PAPER_INDEX_PATH", idx_path), \
                 patch.object(ingestion, "PULLED_PDFS_DIR", pulled_dir), \
                 patch.object(ingestion, "DOWNLOADED_JSON_PATH", dl_path), \
                 patch.object(manifest, "MANIFEST_PATH", man_path), \
                 patch.object(ingestion, "is_grobid_alive", return_value=False), \
                 patch.object(ingestion, "read_header", return_value=shared_header), \
                 patch.object(ingestion, "process_pdf", side_effect=fake_process), \
                 patch.object(ingestion, "upsert_corpus", side_effect=fake_upsert), \
                 patch.object(ingestion, "run_sweep"), \
                 patch.object(ingestion, "open_store", side_effect=RuntimeError("no store")), \
                 patch.object(docling_extract, "release_converters"):
                res = ingestion.ingest_pdfs(
                    {pdf_fail: "Primary", pdf_ok: "Copy"},
                    workers=1,
                    rebuild_index=False,
                )
                loaded_manifest = manifest.load()

            self.assertEqual(res["failed"], [pdf_fail])
            self.assertEqual(res["processed"], 1)
            self.assertEqual(res["duplicates"], [])
            self.assertTrue(os.path.isfile(pdf_ok))
            self.assertEqual(upserted_docs, [pdf_key(pdf_ok)])
            self.assertIn(pdf_key(pdf_ok), loaded_manifest)
            self.assertNotIn(pdf_key(pdf_fail), loaded_manifest)
            idx = PaperIndex.load(idx_path)
            self.assertIsNotNone(idx.get(pdf_key(pdf_ok)))

    def test_ingest_lock_is_reentrant_on_same_thread_and_blocks_second_thread(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = os.path.join(tmp, "ingest.lock")
            inner_entered = threading.Event()
            second_checked = threading.Event()
            second_entered = threading.Event()
            observed_locked: list[bool] = []
            errors: list[BaseException] = []

            def second_thread():
                try:
                    self.assertTrue(inner_entered.wait(timeout=5))
                    observed_locked.append(pipeline_status._is_ingest_locked())
                    second_checked.set()
                    with ingestion._ingest_lock():
                        second_entered.set()
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            with patch.object(ingestion, "INGEST_LOCK_PATH", lock_path):
                t2 = threading.Thread(target=second_thread, daemon=True)
                t2.start()
                with ingestion._ingest_lock():
                    with ingestion._ingest_lock():
                        self.assertEqual(ingestion._ingest_lock_depth, 2)
                        inner_entered.set()
                        self.assertTrue(second_checked.wait(timeout=5))
                    # Still holding outer lock; second thread must wait
                    self.assertEqual(ingestion._ingest_lock_depth, 1)
                    self.assertFalse(second_entered.wait(timeout=0.05))
                self.assertTrue(second_entered.wait(timeout=5))
                t2.join(timeout=5)

            self.assertEqual(errors, [])
            self.assertEqual(observed_locked, [True])
            self.assertEqual(ingestion._ingest_lock_depth, 0)
            self.assertIsNone(ingestion._ingest_lock_handle)


if __name__ == "__main__":
    unittest.main()
