"""Hermetic unit tests for citation-audit and reference-ingestion runtime optimizations:
1. Reuse of Stage-2 triage bibliography_audit in Stage-5 audit_seed_citations.
2. Hosted-backend default VERIFY_CONCURRENCY and single-flight figure VLM cache locking.
3. Multi-slot concurrent _embed_documents_safe and _OllamaDenseEmbeddings num_thread options.
4. Deferred eager figure VLM at ingest time and continuous parse pool overlapped with background wave commit.
"""

from __future__ import annotations

import concurrent.futures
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
from research_assistant.shared import (
    docling_extract,
    extract as shared_extract,
    figure_agent,
    ingest_v2,
    ingestion,
    llm,
    manifest,
    pipeline_status,
    seed_audit,
)
from research_assistant.shared.universal_schema import FigureVisualAnalysis


def _minimal_pdf_bytes(tag: str = "x") -> bytes:
    return f"%PDF-1.4\n% {tag}\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n".encode("utf-8")


def _write_tiny_png(path: str) -> str:
    from PIL import Image
    import numpy as np

    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.full((64, 64, 3), 180, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


class TestBibliographyAuditReuse(unittest.TestCase):
    def test_extract_persists_triage_audit_and_respond_reuses_bibliography_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed_pdf = os.path.join(tmp, "seed.pdf")
            with open(seed_pdf, "wb") as fh:
                fh.write(_minimal_pdf_bytes("seed"))
            tei_path = os.path.join(tmp, "seed.grobid.tei.xml")
            with open(tei_path, "w", encoding="utf-8") as fh:
                fh.write("<TEI/>")

            fake_claim = {
                "claim": "Graphene exhibits high carrier mobility.",
                "sentence": "Graphene exhibits high carrier mobility [1].",
                "cite_text": "[1]",
                "resolved": True,
                "role": "empirical",
                "ref": {"index": 1, "xml_id": "b0", "title": "Electric Field Effect in Atomically Thin Carbon Films"},
            }
            fake_bib_audit = {
                "checked": 1,
                "summary": {"Correct": 1, "Minor inconsistency": 0, "Major inconsistency": 0, "Retracted": 1},
                "entries": [
                    {
                        "index": 1,
                        "ref_id": "b0",
                        "title": "Electric Field Effect in Atomically Thin Carbon Films",
                        "status": "Retracted",
                        "is_retracted": True,
                        "discrepancies": [],
                    }
                ],
            }
            snapshots: list[dict] = []
            saved_env = os.environ.pop("PYTEST_CURRENT_TEST", None)
            try:
                orchestrate._SNAPSHOT_TLS.on_snapshot = lambda payload: snapshots.append(payload)
                with patch.object(
                    orchestrate.agent1_extractor,
                    "run_extractor",
                    return_value={"reference_count": 1, "processed": 1},
                ), patch.object(seed_audit, "find_tei_for_seed", return_value=tei_path), patch.object(
                    seed_audit, "extract_seed_citation_claims", return_value=[dict(fake_claim)]
                ), patch(
                    "research_assistant.audit.biblio_check.verify_bibliography_entries",
                    return_value=fake_bib_audit,
                ) as mock_bib_stage2:
                    ext_out = orchestrate.extract(
                        {
                            "seed_path": seed_pdf,
                            "seed_paths": {seed_pdf: "Graphene"},
                            "audit_citations": True,
                            "ask": False,
                        }
                    )
            finally:
                orchestrate._SNAPSHOT_TLS.on_snapshot = None
                if saved_env is not None:
                    os.environ["PYTEST_CURRENT_TEST"] = saved_env

            self.assertEqual(mock_bib_stage2.call_count, 1)
            self.assertIn("citation_audit", ext_out)
            self.assertEqual(ext_out["citation_audit"]["phase"], "triage")
            self.assertEqual(ext_out["citation_audit"]["bibliography_audit"], fake_bib_audit)

            # Stage 5 respond() forwards precomputed bibliography_audit to audit_seed_citations()
            captured_kwargs: dict = {}

            def fake_audit_seed(path, **kwargs):
                captured_kwargs.update(kwargs)
                return {"totals": {"total": 1, "judged": 1, "Supports": 1}, "results": []}

            with patch.object(seed_audit, "audit_seed_citations", side_effect=fake_audit_seed):
                orchestrate.respond(
                    {
                        "seed_path": seed_pdf,
                        "query": "Graphene",
                        "ask": False,
                        "audit_citations": True,
                        "force": False,
                        "citation_audit": ext_out["citation_audit"],
                    }
                )
            self.assertIs(captured_kwargs.get("bibliography_audit"), fake_bib_audit)

            # And audit_seed_citations() skips verify_bibliography_entries() while propagating retractions
            audit_dir = os.path.join(tmp, "audits")
            dl_path = os.path.join(tmp, "downloaded.json")
            with open(dl_path, "w", encoding="utf-8") as fh:
                json.dump({}, fh)

            with patch.object(seed_audit, "AUDIT_DIR", audit_dir), patch.object(
                seed_audit, "DOWNLOADED_JSON_PATH", dl_path
            ), patch.object(seed_audit, "find_tei_for_seed", return_value=tei_path), patch.object(
                seed_audit, "extract_seed_citation_claims", return_value=[dict(fake_claim)]
            ), patch(
                "research_assistant.audit.biblio_check.verify_bibliography_entries"
            ) as mock_bib_stage5:
                rep = seed_audit.audit_seed_citations(
                    seed_pdf,
                    search_resources=(None, None, [], []),
                    force=True,
                    verify_bibliography=True,
                    bibliography_audit=fake_bib_audit,
                )
            mock_bib_stage5.assert_not_called()
            self.assertEqual(rep.get("bibliography_audit"), fake_bib_audit)
            self.assertTrue(rep["results"][0].get("metadata", {}).get("is_retracted") or rep["results"][0].get("ref", {}).get("is_retracted"))


class TestVerifyConcurrencyAndSingleFlightVlm(unittest.TestCase):
    def test_resolve_verify_concurrency_follows_backend_and_env_override(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CITATION_VERIFY_CONCURRENCY", None)
            with patch.object(config, "LLM_BACKEND", "ollama"), patch.object(
                config, "VERIFY_CONCURRENCY", 1
            ), patch.object(seed_audit, "_judgement_model", return_value=config.DEFAULT_OLLAMA_MODEL):
                self.assertEqual(seed_audit._resolve_verify_concurrency(None), 1)

            with patch.object(config, "LLM_BACKEND", "vertex"), patch.object(
                config, "VERIFY_CONCURRENCY", 3
            ), patch.object(seed_audit, "_judgement_model", return_value=config.DEFAULT_VERTEX_MODEL):
                self.assertEqual(seed_audit._resolve_verify_concurrency(None), 3)
                self.assertEqual(seed_audit._resolve_verify_concurrency(5), 5)

        with patch.dict(os.environ, {"CITATION_VERIFY_CONCURRENCY": "4"}, clear=False):
            self.assertEqual(seed_audit._resolve_verify_concurrency(None), 4)

    def test_single_flight_figure_vlm_deduplicates_concurrent_cache_misses(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = _write_tiny_png(os.path.join(tmp, "fig_shared.png"))
            cache_dir = os.path.join(tmp, "vlm_cache")
            call_counter = {"n": 0}
            counter_lock = threading.Lock()

            def slow_vlm_fn(prompt: str, img_file: str, backend: str, model: str) -> str:
                with counter_lock:
                    call_counter["n"] += 1
                time.sleep(0.06)
                return json.dumps(
                    {
                        "figure_type": "line_plot",
                        "summary": "Shared curve readout.",
                        "axes_and_units": ["x", "y"],
                        "key_findings": ["Peak at 42 eV."],
                        "panels": [],
                        "is_sufficient": True,
                    }
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(
                        figure_agent.extract_figure_readout,
                        img_path,
                        caption="Fig. 1",
                        cache_dir=cache_dir,
                        use_cache=True,
                        vlm_call_fn=slow_vlm_fn,
                    )
                    for _ in range(4)
                ]
                outs = [f.result() for f in futs]

            self.assertEqual(call_counter["n"], 1)
            self.assertTrue(all(isinstance(o, FigureVisualAnalysis) and "42 eV" in o.format_readout() for o in outs))


class TestOllamaEmbeddingThroughput(unittest.TestCase):
    def test_ollama_dense_embeddings_passes_consistent_num_thread_when_configured(self):
        captured: list[dict] = []

        def fake_post(url, json=None, timeout=None):
            captured.append(dict(json or {}))
            n = len((json or {}).get("input") or [])
            return SimpleNamespace(
                status_code=200,
                text="ok",
                json=lambda: {"embeddings": [[0.25, 0.75] for _ in range(n)]},
            )

        emb = llm._OllamaDenseEmbeddings("bge-m3", num_ctx=8192)
        with patch("requests.post", side_effect=fake_post), patch.object(config, "EMBED_NUM_THREADS", 3):
            vecs = emb.embed_documents(["alpha", "beta"])
            qvec = emb.embed_query("gamma")

        self.assertEqual(len(vecs), 2)
        self.assertEqual(qvec, [0.25, 0.75])
        self.assertEqual(captured[0]["options"], {"num_ctx": 8192, "num_thread": 3})
        self.assertEqual(captured[1]["options"], {"num_ctx": 8192, "num_thread": 3})

        captured.clear()
        with patch("requests.post", side_effect=fake_post), patch.object(config, "EMBED_NUM_THREADS", 0):
            emb.embed_query("delta")
        self.assertEqual(captured[0]["options"], {"num_ctx": 8192})

    def test_embed_documents_safe_runs_sub_batches_concurrently_preserving_order_and_fallback(self):
        active = {"cur": 0, "peak": 0}
        lock = threading.Lock()

        class FakeEmbedder:
            def embed_documents(self, batch):
                with lock:
                    active["cur"] += 1
                    active["peak"] = max(active["peak"], active["cur"])
                time.sleep(0.04)
                with lock:
                    active["cur"] -= 1
                if len(batch) > 1 and "FAIL_BATCH" in batch:
                    raise RuntimeError("transient batch failure")
                return [[float(int(t.split("_")[-1])), 1.0] for t in batch if t != "FAIL_BATCH"] if "FAIL_BATCH" not in batch else [[999.0, 1.0]]

            def embed_query(self, text):
                return [-1.0, 1.0]

        texts = [f"item_{i}" for i in range(16)]
        texts[6] = "FAIL_BATCH"
        out = ingestion._embed_documents_safe(FakeEmbedder(), texts, sub_batch_size=4, max_workers=4)
        self.assertEqual(len(out), 16)
        self.assertGreaterEqual(active["peak"], 2)
        for i in range(16):
            expected = [999.0, 1.0] if i == 6 else [float(i), 1.0]
            self.assertEqual(out[i], expected)


class TestDeferredFigureVlmAndPipelinedIngest(unittest.TestCase):
    def test_process_pdf_v2_defers_live_figure_vlm_by_default_until_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = os.path.join(tmp, "ref.pdf")
            with open(pdf_path, "wb") as fh:
                fh.write(_minimal_pdf_bytes("ref"))
            fig_png = _write_tiny_png(os.path.join(tmp, "ref_p1_f0.png"))

            fake_fig = shared_extract.Figure(
                id="fig_0",
                kind="figure",
                label="Figure 1",
                caption="Figure 1. Stability hull.",
                page=1,
                bbox=None,
                image_path=os.path.basename(fig_png),
            )
            fake_doc = shared_extract.Document(
                key="ref.pdf",
                title="Reference Paper",
                extraction="docling",
                abstract=[],
                sections=[
                    shared_extract.Section(
                        heading="Results",
                        kind="results",
                        paragraphs=[
                            shared_extract.Paragraph(
                                text="Crystal stability improves systematically across ternary oxides. " * 6,
                                page=1,
                            )
                        ],
                    )
                ],
                figures=[fake_fig],
            )
            fake_an = FigureVisualAnalysis(
                figure_type="scatter_plot",
                summary="Convex hull energy distribution.",
                key_findings=["2,200 stable polymorphs below hull."],
            )

            with patch("research_assistant.shared.docling_extract.extract_docling", return_value=fake_doc), patch.object(
                config, "FIGURE_VLM_ENABLED", True
            ), patch.object(config, "INGEST_FIGURE_VLM", False), patch(
                "research_assistant.shared.figure_agent.load_cached_figure_analysis", return_value=None
            ), patch(
                "research_assistant.shared.figure_agent.extract_figure_readout", return_value=fake_an
            ) as mock_live_vlm:
                ingest_v2.process_pdf_v2(pdf_path, "Reference Paper", images_dir=tmp)
                mock_live_vlm.assert_not_called()

                # Explicit opt-in runs live VLM
                fake_fig.vlm_readout = ""
                ingest_v2.process_pdf_v2(pdf_path, "Reference Paper", images_dir=tmp, run_figure_vlm=True)
                mock_live_vlm.assert_called_once()

    def test_ingest_pdfs_continuous_pool_avoids_straggler_stall_and_overlaps_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            os.makedirs(data_dir, exist_ok=True)
            man_path = os.path.join(data_dir, "ingested_v5.json")
            idx_path = os.path.join(data_dir, "paper_index.json")
            lock_path = os.path.join(data_dir, "ingest.lock")
            dl_path = os.path.join(data_dir, "downloaded.json")

            pdfs: dict[str, str] = {}
            for i in range(1, 6):
                p = os.path.join(tmp, f"p{i}.pdf")
                with open(p, "wb") as fh:
                    fh.write(_minimal_pdf_bytes(f"p{i}"))
                pdfs[p] = f"Paper {i}"

            straggler_release = threading.Event()
            first_wave_committed = threading.Event()
            events: list[str] = []
            events_lock = threading.Lock()

            def fake_process(path, label, *a, **kw):
                name = os.path.basename(path)
                if name == "p1.pdf":
                    # Straggler PDF #1 blocks Worker 1 until Wave 1 (from Worker 2's fast PDFs) commits!
                    committed_in_parallel = first_wave_committed.wait(timeout=3.0)
                    with events_lock:
                        events.append(f"p1_saw_parallel_commit={committed_in_parallel}")
                    straggler_release.set()
                else:
                    time.sleep(0.01)
                return [
                    {
                        "document": ingestion.pdf_key(path),
                        "type": "text_chunk",
                        "content": f"Unique scientific passage for {name} " * 8,
                        "page": 1,
                        "citation": label,
                        "extraction": "docling",
                    }
                ]

            def fake_upsert(corpus):
                docs = sorted({e["document"] for e in corpus})
                with events_lock:
                    events.append(f"commit:{','.join(docs)}")
                first_wave_committed.set()
                return len(corpus)

            with patch.object(config, "DATA_DIR", data_dir), patch.object(
                config, "INGEST_CHECKPOINT_BATCH", 2
            ), patch.object(manifest, "MANIFEST_PATH", man_path), patch.object(
                ingestion, "INGEST_LOCK_PATH", lock_path
            ), patch.object(
                ingestion, "PAPER_INDEX_PATH", idx_path
            ), patch.object(
                ingestion, "DOWNLOADED_JSON_PATH", dl_path
            ), patch.object(
                ingestion, "is_grobid_alive", return_value=False
            ), patch.object(
                ingestion, "process_pdf", side_effect=fake_process
            ), patch.object(
                ingestion, "upsert_corpus", side_effect=fake_upsert
            ), patch.object(
                ingestion, "rebuild_bm25"
            ) as mock_bm25, patch.object(
                ingestion, "run_sweep"
            ), patch.object(
                docling_extract, "release_converters"
            ), patch.object(
                ingestion.concurrent.futures,
                "ProcessPoolExecutor",
                concurrent.futures.ThreadPoolExecutor,
            ):
                pipeline_status.clear_status()
                res = ingestion.ingest_pdfs(pdfs, workers=2, skip_ingested=True)
                committed_keys = set(manifest.load().keys())

            # Proof of zero wave-barrier straggler stall + true parse/commit pipelining:
            # While p1.pdf was still parsing on Worker 1, Worker 2 moved past Wave 1 into p2 & p3,
            # AND the background committer committed the first completed 2-PDF batch!
            self.assertIn("p1_saw_parallel_commit=True", events)
            self.assertEqual(res["processed"], 5)
            self.assertEqual(res["inserted"], 5)
            self.assertEqual(res["failed"], [])
            mock_bm25.assert_called_once()
            self.assertEqual(committed_keys, {f"p{i}.pdf" for i in range(1, 6)})


if __name__ == "__main__":
    unittest.main()
