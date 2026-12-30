"""Unit tests for:
1. Multimodal figure & plot verification (lazy figure_vlm_cache hydration in search/rerank,
   cropped figure image attachment to judge(), vision-unsupported fallback, and seed_audit/verifier wiring).
2. Embedding-preserving LanceDB v5 section-hierarchy + VLM backfill & legacy v3 table cleanup.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch

from research_assistant import config
from research_assistant.judgement import evidence as j_evidence
from research_assistant.judgement import judge as j_judge
from research_assistant.shared import figure_agent, search, seed_audit
from research_assistant.shared.lance_store import (
    get_lance_connection,
    get_papers_schema,
    list_table_names,
)
from research_assistant.shared.llm import ChatResult
from research_assistant.shared.universal_schema import FigurePanelReadout, FigureVisualAnalysis
from scripts import backfill_v5_corpus_hygiene as hygiene


def _write_tiny_png(path: str, byte_tag: bytes = b"\x01") -> str:
    """Write a minimal valid PNG header + tag payload for SHA-256 caching tests."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + byte_tag * 16
    with open(path, "wb") as fh:
        fh.write(payload)
    return path


class TestMultimodalFigureJudge(unittest.TestCase):
    def setUp(self):
        search._LAZY_VLM_CACHE.clear()

    def test_lazy_vlm_cache_hydration_rescues_figure_in_lexical_search_and_rerank(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = os.path.join(tmp, "images")
            cache_dir = os.path.join(tmp, "figure_vlm_cache")
            fig_path = _write_tiny_png(os.path.join(img_dir, "paper1_fig3.png"), b"\x03")
            sha = figure_agent.compute_image_sha256(fig_path)
            analysis = FigureVisualAnalysis(
                figure_type="line_plot",
                summary="Catalytic CO2 conversion efficiency versus temperature.",
                axes_and_units=["Temperature (C)", "Conversion (%)"],
                key_findings=["Conversion reaches a saturation plateau of 84.2% at 450 C."],
                panels=[
                    FigurePanelReadout(
                        panel_id="b",
                        bbox_norm=(0.0, 0.5, 1.0, 1.0),
                        description="Panel (b) plateaus at 84.2% above 450 C.",
                    )
                ],
            )
            figure_agent.save_cached_figure_analysis(sha, analysis, cache_dir=cache_dir)

            texts = [
                "Introduction discussing general catalyst preparation methods.",
                "Figure 3. Catalytic performance trends.",
            ]
            metas = [
                {"document": "paper1.pdf", "seq": 0, "section": "introduction", "stored_form": "text_chunk"},
                {
                    "document": "paper1.pdf",
                    "seq": 1,
                    "section": "caption",
                    "stored_form": "caption",
                    "figure_label": "Figure 3",
                    "image_path": "paper1_fig3.png",
                },
            ]

            with patch.object(config, "DATA_DIR", tmp), patch.object(config, "IMAGES_DIR", img_dir):
                # 1. format_chunk_for_context lazily hydrates [VLM Visual Readout — Figure 3]
                formatted = search.format_chunk_for_context(texts[1], metas[1])
                self.assertIn("[Author Caption — Figure 3]: Figure 3. Catalytic performance trends.", formatted)
                self.assertIn("[VLM Visual Readout — Figure 3]:", formatted)
                self.assertIn("84.2%", formatted)

                # 2. supplement_intra_doc_lexical_hits rescues Figure 3 via its cached VLM readout numbers
                existing = [{"chunk_index": 0, "text": texts[0], "metadata": metas[0], "rrf_score": 0.02}]
                rescued = search.supplement_intra_doc_lexical_hits(
                    ["CO2 conversion saturation plateau 84.2% at 450 C"],
                    {"paper1.pdf"},
                    None,
                    texts,
                    metas,
                    existing,
                )
                self.assertEqual(len(rescued), 2)
                self.assertEqual(rescued[1]["metadata"]["figure_label"], "Figure 3")

                # 3. rerank_candidates promotes Figure 3 ahead of the generic intro chunk
                reranked = search.rerank_candidates(
                    "conversion saturation plateau 84.2% at 450 C",
                    rescued,
                    top_k=2,
                    claim_text="Conversion saturates at 84.2% above 450 C in panel (b).",
                )
                self.assertEqual(reranked[0]["metadata"]["figure_label"], "Figure 3")

    def test_collect_evidence_figure_images_prioritizes_explicit_mentions_and_hydrates_on_demand(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = os.path.join(tmp, "images")
            fig1 = _write_tiny_png(os.path.join(img_dir, "doc_fig1.png"), b"\x11")
            fig3 = _write_tiny_png(os.path.join(img_dir, "doc_fig3.png"), b"\x33")

            hits = [
                {
                    "chunk_index": 1,
                    "text": "Figure 1. Experimental apparatus schematic.",
                    "metadata": {"document": "doc.pdf", "figure_label": "Figure 1", "image_path": "doc_fig1.png", "page": 2},
                },
                {
                    "chunk_index": 2,
                    "text": "Figure 3. Dose-response survival curves.",
                    "metadata": {"document": "doc.pdf", "figure_label": "Figure 3", "image_path": "doc_fig3.png", "page": 5},
                },
            ]
            fake_an = FigureVisualAnalysis(
                figure_type="line_plot",
                summary="Survival curve by dosage.",
                key_findings=["50 mg/kg arm reaches 78% survival at day 60."],
            )
            with patch.object(config, "DATA_DIR", tmp), \
                 patch.object(config, "IMAGES_DIR", img_dir), \
                 patch("research_assistant.shared.figure_agent.extract_figure_readout", return_value=fake_an) as mock_vlm:
                selected = j_evidence.collect_evidence_figure_images(
                    hits,
                    claim_text="As plotted in Fig. 3b, the 50 mg/kg cohort achieved 78% survival.",
                    max_images=1,
                    hydrate_missing_vlm=True,
                )
                self.assertEqual(len(selected), 1)
                self.assertEqual(selected[0]["label"], "Figure 3")
                self.assertEqual(selected[0]["abs_path"], fig3)
                self.assertNotEqual(selected[0]["abs_path"], fig1)
                mock_vlm.assert_called_once()
                self.assertIn("78% survival", hits[1]["metadata"]["vlm_readout"])

    def test_judge_attaches_multimodal_images_verifies_vlm_span_and_falls_back_on_text_only_models(self):
        evidence_text = (
            "[Author Caption — Figure 3]: Figure 3. Survival curves across dosing arms.\n"
            "[VLM Visual Readout — Figure 3]: Summary: Kaplan-Meier survival plot | "
            "Findings: The 50 mg/kg cohort reaches 78% overall survival at day 60."
        )
        valid_reply = json.dumps({
            "slots": {
                "finding": {"assertion": "cohort reaches 78% overall survival at day 60", "verdict": "Supports"},
                "scope": {"assertion": "50 mg/kg dosing arm", "verdict": "Supports"},
                "strength": {"assertion": "reaches 78%", "verdict": "Not applicable"},
            },
            "judgement": "Supports",
            "evidence_sufficiency": "sufficient",
            "confidence": "High",
            "supporting_span": "The 50 mg/kg cohort reaches 78% overall survival at day 60.",
            "reason": "The Figure 3 visual readout reports 78% overall survival at day 60 for the 50 mg/kg cohort.",
        })

        seen_calls: list[dict] = []

        def fake_chat_vision_ok(messages, **kwargs):
            seen_calls.append({"messages": messages, "kwargs": kwargs})
            return ChatResult(content=valid_reply, model="google/gemma-4-26b-a4b-it-maas")

        with patch.object(j_judge, "chat", side_effect=fake_chat_vision_ok):
            verdict = j_judge.judge(
                "The 50 mg/kg cohort reaches 78% overall survival at day 60.",
                evidence_text,
                images=["/tmp/fig3.png"],
            )
        self.assertEqual(verdict["judgement"], "Supports")
        self.assertTrue(verdict["span_verified"])
        self.assertEqual(verdict["evidence_provenance"], "figure_vlm")
        self.assertEqual(verdict["multimodal_images_used"], 1)
        self.assertEqual(seen_calls[0]["kwargs"].get("images"), ["/tmp/fig3.png"])

        # Fallback test: text-only model rejects image_url -> judge retries automatically without images
        attempt_images: list = []

        def fake_chat_no_vision(messages, **kwargs):
            attempt_images.append(kwargs.get("images"))
            if kwargs.get("images"):
                raise RuntimeError("400 Bad Request: model does not support image_url content")
            return ChatResult(content=valid_reply, model="qwen2.5:7b")

        with patch.object(j_judge, "chat", side_effect=fake_chat_no_vision):
            fb_verdict = j_judge.judge(
                "The 50 mg/kg cohort reaches 78% overall survival at day 60.",
                evidence_text,
                images=["/tmp/fig3.png"],
            )
        self.assertEqual(attempt_images, [["/tmp/fig3.png"], None])
        self.assertEqual(fb_verdict["judgement"], "Supports")
        self.assertNotIn("multimodal_images_used", fb_verdict)

    def test_seed_audit_judge_claim_entry_passes_cropped_figure_images_to_judge_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = os.path.join(tmp, "images")
            fig_abs = _write_tiny_png(os.path.join(img_dir, "study_fig2.png"), b"\x22")
            chunk_txt = "Figure 2. Kaplan-Meier progression-free survival curves."
            chunk_meta = {
                "document": "study.pdf",
                "seq": 0,
                "page": 4,
                "section": "caption",
                "stored_form": "caption",
                "figure_label": "Figure 2",
                "image_path": "study_fig2.png",
                "vlm_readout": "Summary: Survival curve | Findings: Median PFS reached 10.3 months in the pembrolizumab arm.",
            }
            item = {
                "claim": "As shown in Fig. 2, median PFS reached 10.3 months in the pembrolizumab arm.",
                "document": "study.pdf",
                "ref": {"title": "Pembrolizumab Trial", "authors": ["Reck M"], "year": 2016},
            }
            captured_images: list = []

            def fake_judge_once(claim, evidence, context=None, images=None):
                captured_images.append(images)
                return {
                    "judgement": "Supports",
                    "confidence": "High",
                    "evidence_sufficiency": "sufficient",
                    "supporting_span": "Median PFS reached 10.3 months in the pembrolizumab arm.",
                    "reason": "Confirmed in Figure 2.",
                    "slots": {
                        "finding": {"assertion": "median PFS reached 10.3 months", "verdict": "Supports"},
                        "scope": {"assertion": "pembrolizumab arm", "verdict": "Supports"},
                        "strength": {"assertion": "10.3 months", "verdict": "Not applicable"},
                    },
                    "span_verified": True,
                    "evidence_provenance": "figure_vlm",
                    "multimodal_images_used": len(images or []),
                }

            with patch.object(config, "IMAGES_DIR", img_dir), \
                 patch.object(seed_audit, "hybrid_search", return_value=[{"chunk_index": 0, "text": chunk_txt, "metadata": chunk_meta}]), \
                 patch.object(seed_audit, "_judge_once", side_effect=fake_judge_once):
                out = seed_audit._judge_claim_entry(item, None, None, [chunk_txt], [chunk_meta], top_k=2, escalate_k=0)

            self.assertEqual(out["judgement"], "Supports")
            self.assertEqual(out["evidence_provenance"], "figure_vlm")
            self.assertEqual(out["multimodal_images_used"], 1)
            self.assertEqual(captured_images, [[fig_abs]])
            self.assertEqual(out["evidence_figures"][0]["label"], "Figure 2")


class TestV5CorpusBackfillAndHygiene(unittest.TestCase):
    def test_backfill_upgrades_numbered_and_unnumbered_sections_hydrates_vlm_and_preserves_vectors(self):
        import pyarrow as pa

        with tempfile.TemporaryDirectory() as tmp:
            lance_dir = os.path.join(tmp, "lancedb")
            img_dir = os.path.join(tmp, "images")
            cache_dir = os.path.join(tmp, "figure_vlm_cache")

            fig_path = _write_tiny_png(os.path.join(img_dir, "docA_fig1.png"), b"\x55")
            sha = figure_agent.compute_image_sha256(fig_path)
            figure_agent.save_cached_figure_analysis(
                sha,
                FigureVisualAnalysis(
                    figure_type="bar_chart",
                    summary="Throughput comparison.",
                    key_findings=["Speculative decoding reaches 142 tok/s."],
                ),
                cache_dir=cache_dir,
            )

            conn = get_lance_connection(lance_dir)
            schema_meta = {b"embedder": b"ollama:bge-m3", b"embedder_build": b"testbuild123"}
            schema = get_papers_schema(dim=8, schema_metadata=schema_meta)

            vec0 = [float(i) * 0.1 for i in range(8)]
            rows = [
                # 0: Front matter before Introduction -> must stay 'other'
                ("c0", "docA.pdf", "Doc A", "text_chunk", "other", 0, 1, 1, 1, "full_text",
                 "Department of Oncology, University Hospital", "h0", vec0,
                 json.dumps({"section": "other", "section_raw": "Author Affiliations"})),
                # 1: Numbered Methods parent
                ("c1", "docA.pdf", "Doc A", "text_chunk", "methods", 1, 2, 2, 2, "full_text",
                 "Patients were randomized 1:1 across twelve sites.", "h1", vec0,
                 json.dumps({"section": "methods", "section_raw": "2. Methods"})),
                # 2: Numbered subsection currently 'other' -> must upgrade to 'methods'
                ("c2", "docA.pdf", "Doc A", "text_chunk", "other", 2, 2, 2, 2, "full_text",
                 "Peripheral blood samples were sequenced at baseline.", "h2", vec0,
                 json.dumps({"section": "other", "section_raw": "2.1 Biomarker Sample Collection"})),
                # 3: Unnumbered Results parent (Nature/NEJM style)
                ("c3", "docA.pdf", "Doc A", "text_chunk", "results", 3, 3, 3, 3, "full_text",
                 "Overall response rates improved across cohorts.", "h3", vec0,
                 json.dumps({"section": "results", "section_raw": "Results"})),
                # 4: Unnumbered topical subsection currently 'other' -> must upgrade to 'results'
                ("c4", "docA.pdf", "Doc A", "text_chunk", "other", 4, 4, 4, 4, "full_text",
                 "High PD-L1 patients achieved median survival of 30.0 months.", "h4", vec0,
                 json.dumps({"section": "other", "section_raw": "High PD-L1 Subgroup Survival"})),
                # 5: Appendix -> must reset and stay 'other'
                ("c5", "docA.pdf", "Doc A", "text_chunk", "other", 5, 8, 8, 8, "full_text",
                 "Supplementary sensitivity tables.", "h5", vec0,
                 json.dumps({"section": "other", "section_raw": "Appendix A. Additional Tables"})),
                # 6: Caption missing vlm_readout -> must hydrate from figure_vlm_cache
                ("c6", "docA.pdf", "Doc A", "caption", "caption", 6, 4, 4, 4, "full_text",
                 "Figure 1. Inference throughput.", "h6", vec0,
                 json.dumps({"section": "caption", "figure_label": "Figure 1", "image_path": "docA_fig1.png"})),
            ]

            cols = list(zip(*rows))
            pa_tbl = pa.Table.from_arrays(
                [pa.array(cols[i], type=schema.field(i).type) for i in range(len(schema))],
                schema=schema,
            )
            conn.create_table("physics_papers_v5", data=pa_tbl, schema=schema)
            conn.create_table("physics_papers_v3", data=pa_tbl, schema=schema)

            with patch.object(config, "DATA_DIR", tmp), \
                 patch.object(config, "IMAGES_DIR", img_dir), \
                 patch.object(config, "LANCEDB_PATH", lance_dir), \
                 patch.object(config, "COLLECTION_NAME", "physics_papers_v5"), \
                 patch.object(config, "INDEX_VERSION", 5):
                search._LAZY_VLM_CACHE.clear()
                res = hygiene.backfill_v5_sections_and_vlm(lance_dir, "physics_papers_v5", apply=True)
                v3_res = hygiene.drop_legacy_v3_tables(lance_dir, apply=True)

            self.assertTrue(res["applied"])
            self.assertEqual(res["section_upgraded"], 2)
            self.assertEqual(res["vlm_hydrated"], 1)
            self.assertEqual(v3_res["dropped"], ["physics_papers_v3"])
            self.assertNotIn("physics_papers_v3", list_table_names(conn))

            reopened = conn.open_table("physics_papers_v5")
            self.assertEqual(reopened.schema.metadata.get(b"embedder"), b"ollama:bge-m3")
            after_arrow = reopened.to_arrow()
            by_id = {
                cid: (sec, json.loads(mj), vec)
                for cid, sec, mj, vec in zip(
                    after_arrow["chunk_id"].to_pylist(),
                    after_arrow["section"].to_pylist(),
                    after_arrow["metadata_json"].to_pylist(),
                    after_arrow["vector"].to_pylist(),
                )
            }
            self.assertEqual(by_id["c0"][0], "other")
            self.assertEqual(by_id["c2"][0], "methods")
            self.assertEqual(by_id["c2"][1]["discourse_role"], "substantive_body")
            self.assertEqual(by_id["c4"][0], "results")
            self.assertEqual(by_id["c5"][0], "other")
            self.assertIn("142 tok/s", by_id["c6"][1]["vlm_readout"])
            for i_vec, expected_v in enumerate(vec0):
                self.assertAlmostEqual(by_id["c2"][2][i_vec], expected_v, places=6)


if __name__ == "__main__":
    unittest.main()
