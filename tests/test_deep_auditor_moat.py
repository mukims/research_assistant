"""Unit tests for the four Deep Auditor Moat pillars:
1. Secondhand ("telephone-game") citation forensics & primary-source bibliography tracing
2. Sub-panel figure zoom cropping (e.g. Fig. 3b -> zoomed panel (b) PNG) & live VLM hydration
3. Artifact-safe neighbour isolation (no Fig. 1 / Table 1 bleed into Fig. 2) + equation cross-linking + v5 backfill
4. Adaptive off-center two-column gutter + mid-page spanning-band OCR & structured scanned section parsing
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import fitz
import numpy as np
from PIL import Image

from research_assistant import config as _config
from research_assistant.audit.secondhand import (
    _BIB_CACHE,
    extract_outbound_citation_markers,
    format_secondhand_trace,
    trace_secondhand_primary_sources,
)
from research_assistant.judgement.evidence import (
    collect_evidence_figure_images,
    should_hydrate_missing_figure_vlm,
)
from research_assistant.judgement.judge import span_cites_others
from research_assistant.shared import ocr
from research_assistant.shared.chunking import Chunk, _cross_link_chunks
from research_assistant.shared.figure_agent import (
    crop_subpanel_zoom,
    save_cached_figure_analysis,
    compute_image_sha256,
)
from research_assistant.shared.lance_store import (
    LanceTableAdapter,
    compute_chunk_id,
    get_lance_connection,
    get_papers_schema,
)
from research_assistant.shared.search import expand_neighbours, rerank_candidates
from research_assistant.shared.universal_schema import (
    FigurePanelReadout,
    FigureVisualAnalysis,
)
from scripts.backfill_v5_corpus_hygiene import backfill_v5_sections_and_vlm


class TestSecondhandCitationForensics(unittest.TestCase):
    def setUp(self) -> None:
        _BIB_CACHE.clear()

    def test_reranker_prefers_primary_finding_over_single_cite_literature_review(self) -> None:
        claim = "Concentrator perovskite solar cells achieve 42.3% conversion efficiency."
        review_cand = {
            "chunk_index": 1,
            "rrf_score": 0.032,
            "text": (
                "Perovskite solar cells have reached 42.3% conversion efficiency "
                "under concentrator illumination [14]."
            ),
            "metadata": {"document": "paper_b.pdf", "section": "introduction", "seq": 1},
        }
        primary_cand = {
            "chunk_index": 8,
            "rrf_score": 0.030,
            "text": (
                "In our concentrator experiments, we measure a peak conversion efficiency "
                "of 42.3% across five perovskite solar cells (Fig. 3b)."
            ),
            "metadata": {"document": "paper_b.pdf", "section": "results", "seq": 8},
        }
        with patch("research_assistant.shared.search.get_cross_encoder", return_value=None):
            ranked = rerank_candidates(
                claim,
                [review_cand, primary_cand],
                top_k=2,
                claim_text=claim,
            )
        self.assertEqual(ranked[0]["chunk_index"], 8)

    def test_span_cites_others_detects_author_year_and_ignores_unit_intervals(self) -> None:
        positive_spans = [
            "This scaling law was first established (Zhang et al., 2019) in layered oxides.",
            "Patel and Rao (2021) demonstrated a 35% drop in contact resistance.",
            "Comparable behaviour occurs in halides (Lee & Kim, 2020; Gomez, 2018).",
            "The effect is well established [14] in this temperature window.",
            "As reported in Ref. 7, the gap opens below 40 K.",
            "In specific cases, this ergodic hypothesis has been proved 18 .",
        ]
        for sp in positive_spans:
            self.assertTrue(span_cites_others(sp), msg=f"Expected True for: {sp}")

        negative_spans = [
            "The normalized order parameter lies in [0, 1] across all temperatures.",
            "Data collected during (January 2020) followed the standard (ISO 2015) protocol.",
            "We measured a gap of 18 meV at 4 K (Fig. 2b).",
        ]
        for sp in negative_spans:
            self.assertFalse(span_cites_others(sp), msg=f"Expected False for: {sp}")

    def test_trace_secondhand_primary_sources_resolves_numeric_and_author_year(self) -> None:
        span = (
            "Previous work [14] and (Patel & Rao, 2020) reported a 42.3% conversion "
            "efficiency in concentrator perovskite devices."
        )
        markers = extract_outbound_citation_markers(span)
        self.assertIn("[14]", markers)
        self.assertTrue(any("Patel" in m and "2020" in m for m in markers))

        with tempfile.TemporaryDirectory() as tmp:
            ext_cit_path = os.path.join(tmp, "extracted_citations.json")
            payload = {
                "articles": [{"source_file": "review_paper_b.pdf", "title": "Review B"}],
                "references": [
                    {
                        "source_file": "review_paper_b.pdf",
                        "xml_id": "b13",
                        "title": "High-efficiency perovskite concentrator cells",
                        "authors": ["Wei Zhang", "Lin Chen", "Mei Wu"],
                        "year": 2019,
                        "doi": "10.1038/s41560-019-0123-4",
                        "raw_reference": "[14] W. Zhang, L. Chen, M. Wu, Nature Energy 2019.",
                    },
                    {
                        "source_file": "review_paper_b.pdf",
                        "xml_id": "b21",
                        "title": "Low-resistance contacts for halide photovoltaics",
                        "authors": ["Arjun Patel", "Sunita Rao"],
                        "year": 2020,
                        "doi": "10.1126/science.abc9876",
                        "raw_reference": "[22] A. Patel and S. Rao, Science (2020).",
                    },
                ],
            }
            with open(ext_cit_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)

            with (
                patch.object(_config, "RAW_DIR", tmp),
                patch.object(_config, "EXTRACTED_CITATIONS_PATH", ext_cit_path),
            ):
                traced = trace_secondhand_primary_sources(span, "review_paper_b.pdf")

        self.assertEqual(len(traced), 2)
        self.assertTrue(traced[0]["resolved"])
        self.assertEqual(traced[0]["marker"], "[14]")
        self.assertEqual(traced[0]["doi"], "10.1038/s41560-019-0123-4")
        self.assertIn("perovskite concentrator", traced[0]["title"])

        self.assertTrue(traced[1]["resolved"])
        self.assertEqual(traced[1]["doi"], "10.1126/science.abc9876")

        note_md = format_secondhand_trace(traced, markdown_links=True)
        self.assertIn("Traced primary sources cited by passage:", note_md)
        self.assertIn("https://doi.org/10.1038/s41560-019-0123-4", note_md)


class TestSubpanelZoomCropping(unittest.TestCase):
    def test_collect_evidence_figure_images_attaches_zoomed_subpanel_from_vlm_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            images_dir = os.path.join(tmp, "images")
            cache_dir = os.path.join(tmp, "figure_vlm_cache")
            os.makedirs(images_dir, exist_ok=True)
            os.makedirs(cache_dir, exist_ok=True)

            # Create 400x400 2x2 synthetic figure where panel (b) (top-right) is pure green (0, 220, 0)
            arr = np.zeros((400, 400, 3), dtype=np.uint8)
            arr[:200, :200] = [220, 0, 0]    # (a) red
            arr[:200, 200:] = [0, 220, 0]    # (b) green
            arr[200:, :200] = [0, 0, 220]    # (c) blue
            arr[200:, 200:] = [220, 220, 0]  # (d) yellow
            fig_path = os.path.join(images_dir, "fig3.png")
            Image.fromarray(arr).save(fig_path)

            sha = compute_image_sha256(fig_path)
            analysis = FigureVisualAnalysis(
                figure_type="multi_panel",
                summary="Four-panel transport characterisation.",
                axes_and_units=["T (K)", "Mobility (cm2/Vs)"],
                key_findings=["Panel b peaks at 120 K."],
                panels=[
                    FigurePanelReadout(
                        panel_id="b",
                        bbox_norm=(0.0, 0.5, 0.5, 1.0),
                        description="Hall mobility peaks at 120 K.",
                    )
                ],
            )
            save_cached_figure_analysis(sha, analysis, cache_dir=cache_dir)

            hits = [
                {
                    "chunk_index": 5,
                    "text": "Figure 3: Transport data across panels (a)-(d).",
                    "metadata": {
                        "document": "transport.pdf",
                        "stored_form": "caption",
                        "figure_kind": "figure",
                        "figure_label": "Figure 3",
                        "image_path": "fig3.png",
                        "page": 4,
                    },
                }
            ]

            with (
                patch.object(_config, "DATA_DIR", tmp),
                patch.object(_config, "IMAGES_DIR", images_dir),
                patch.object(_config, "JUDGEMENT_MAX_FIGURE_IMAGES", 2),
            ):
                recs = collect_evidence_figure_images(
                    hits,
                    claim_text="As shown in Fig. 3b, the Hall mobility peaks at 120 K.",
                )

            self.assertEqual(len(recs), 2)
            self.assertEqual(recs[0]["label"], "Figure 3")
            self.assertEqual(recs[1]["subpanel"], "b")
            self.assertIn("panel b zoom", recs[1]["label"])
            self.assertTrue(os.path.isfile(recs[1]["abs_path"]))

            with Image.open(recs[1]["abs_path"]) as z_im:
                z_arr = np.asarray(z_im.convert("RGB"))
                # Center of zoomed crop must be the green top-right quadrant
                cy, cx = z_arr.shape[0] // 2, z_arr.shape[1] // 2
                self.assertGreater(int(z_arr[cy, cx, 1]), 200)
                self.assertLess(int(z_arr[cy, cx, 0]), 20)

    def test_crop_subpanel_zoom_whitespace_gutter_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 300x400 side-by-side 2-panel image with a crisp white vertical gutter at x=[190..210]
            arr = np.full((300, 400, 3), 255, dtype=np.uint8)
            arr[20:280, 20:185] = [40, 40, 180]   # left panel (a)
            arr[20:280, 215:380] = [180, 60, 40]  # right panel (b)
            img_path = os.path.join(tmp, "fig4_dual.png")
            Image.fromarray(arr).save(img_path)

            zoom_b = crop_subpanel_zoom(
                img_path,
                "b",
                cache_dir=os.path.join(tmp, "empty_cache"),
                images_dir=tmp,
            )
            self.assertIsNotNone(zoom_b)
            self.assertTrue(os.path.isfile(str(zoom_b)))
            with Image.open(str(zoom_b)) as cropped:
                c_arr = np.asarray(cropped.convert("RGB"))
                self.assertLess(c_arr.shape[1], 240)
                cy, cx = c_arr.shape[0] // 2, c_arr.shape[1] // 2
                self.assertEqual(tuple(int(v) for v in c_arr[cy, cx]), (180, 60, 40))

    def test_should_hydrate_missing_figure_vlm_respects_pytest_guard(self) -> None:
        with (
            patch.object(_config, "JUDGEMENT_ON_DEMAND_FIGURE_VLM", False),
            patch.object(_config, "FIGURE_VLM_ENABLED", True),
            patch.dict(os.environ, {"PYTEST_CURRENT_TEST": "test_case"}, clear=False),
        ):
            self.assertFalse(should_hydrate_missing_figure_vlm())

        with (
            patch.object(_config, "JUDGEMENT_ON_DEMAND_FIGURE_VLM", False),
            patch.object(_config, "FIGURE_VLM_ENABLED", True),
            patch.dict(os.environ, {}, clear=False),
        ):
            saved = os.environ.pop("PYTEST_CURRENT_TEST", None)
            try:
                self.assertTrue(should_hydrate_missing_figure_vlm())
            finally:
                if saved is not None:
                    os.environ["PYTEST_CURRENT_TEST"] = saved


class TestArtifactNeighbourIsolationAndEquationLinks(unittest.TestCase):
    def test_caption_neighbours_do_not_bleed_across_distinct_figures_but_preserve_split_tables(self) -> None:
        texts = [
            "Body paragraph 0 introduction.",
            "Body paragraph 1 discussing Figure 2 peak mobility.",
            "Figure 1: Unrelated schematic of crystal growth.",
            "Figure 2: Temperature dependence of Hall mobility.",
            "Table 1: Device parameters (part 1)\n| Sample | mu |\n| --- | --- |\n| S1 | 120 |",
            "Table 1: Device parameters (part 2)\n| Sample | mu |\n| --- | --- |\n| S2 | 145 |",
        ]
        metadatas = [
            {"document": "d.pdf", "stored_form": "text_chunk", "type": "text", "section": "introduction", "seq": 0},
            {"document": "d.pdf", "stored_form": "text_chunk", "type": "text", "section": "results", "seq": 1, "linked_seqs": "3"},
            {"document": "d.pdf", "stored_form": "caption", "type": "caption", "section": "caption", "seq": 2, "figure_id": "fig_0", "figure_label": "Figure 1"},
            {"document": "d.pdf", "stored_form": "caption", "type": "caption", "section": "caption", "seq": 3, "figure_id": "fig_1", "figure_label": "Figure 2", "linked_seqs": "1"},
            {"document": "d.pdf", "stored_form": "caption", "type": "caption", "section": "caption", "seq": 4, "figure_id": "tab_0", "figure_kind": "table", "figure_label": "Table 1"},
            {"document": "d.pdf", "stored_form": "caption", "type": "caption", "section": "caption", "seq": 5, "figure_id": "tab_0", "figure_kind": "table", "figure_label": "Table 1"},
        ]

        # 1. List-mode expand_neighbours
        res_list = [
            {"chunk_index": 3, "text": texts[3], "metadata": metadatas[3]},
            {"chunk_index": 4, "text": texts[4], "metadata": metadatas[4]},
        ]
        expand_neighbours(res_list, texts, metadatas, window=1)
        self.assertEqual(res_list[0]["context_before"], "")
        self.assertNotIn("Figure 1", res_list[0]["context_before"] + res_list[0]["context_after"])
        self.assertNotIn("Table 1", res_list[0]["context_after"])
        self.assertIn("discussing Figure 2 peak mobility", res_list[0]["context_after"])
        # Split Table 1 (sharing figure_id == 'tab_0') keeps its continuation chunk!
        self.assertIn("part 2", res_list[1]["context_after"])
        self.assertNotIn("Figure 2", res_list[1]["context_before"])

        # 2. LanceTableAdapter.get_neighbours on an embedded LanceDB table
        with tempfile.TemporaryDirectory() as tmp:
            conn = get_lance_connection(tmp)
            schema = get_papers_schema(dim=4)
            rows = []
            for idx, (txt, m) in enumerate(zip(texts, metadatas)):
                sf = m["stored_form"]
                rows.append({
                    "chunk_id": compute_chunk_id("d.pdf", sf, idx, txt),
                    "document": "d.pdf",
                    "citation_source": "Paper D",
                    "stored_form": sf,
                    "section": m["section"],
                    "seq": idx,
                    "page": 1,
                    "page_first": 1,
                    "page_last": 1,
                    "tier": "tier1",
                    "text": txt,
                    "content_hash": f"h{idx}",
                    "vector": [0.1, 0.2, 0.3, 0.4],
                    "metadata_json": json.dumps(m),
                })
            tbl = conn.create_table("test_neighbours_v5", data=rows, schema=schema)
            adapter = LanceTableAdapter(tbl, is_summary=False)

            b_fig2, a_fig2 = adapter.get_neighbours("d.pdf", "caption", 3, window=1, figure_id="fig_1")
            self.assertEqual(b_fig2, "")
            self.assertEqual(a_fig2, "")

            b_tab1, a_tab1 = adapter.get_neighbours("d.pdf", "caption", 4, window=1, figure_id="tab_0")
            self.assertEqual(b_tab1, "")
            self.assertIn("part 2", a_tab1)

    def test_cross_link_chunks_links_subpanel_figures_equations_and_backfills_lancedb(self) -> None:
        c0 = Chunk(
            text="We find that photoconductivity rises by 10% in covalent networks (Figure 1b) and obeys Eq. (3).",
            type="text",
            section="results",
            section_raw="Results",
            page_first=2,
            page_last=2,
            seq=0,
        )
        c1 = Chunk(
            text="Conductivity sigma was extracted from four-probe measurements on page 3.",
            type="text",
            section="methods",
            section_raw="Methods",
            page_first=3,
            page_last=3,
            seq=1,
        )
        c2 = Chunk(
            text="Figure 1: THz spectral analysis. (a) Setup. (b) Photoconductivity dynamics.",
            type="caption",
            section="caption",
            section_raw="Figure 1",
            page_first=2,
            page_last=2,
            seq=2,
            figure_id="fig_0",
            figure_kind="figure",
            figure_label="Figure 1",
        )
        c3 = Chunk(
            text="\\Delta \\sigma(t) = \\sigma_0 \\exp(-t / \\tau) (3)",
            type="formula",
            section="formula",
            section_raw="formula_0",
            page_first=2,
            page_last=2,
            seq=3,
            figure_id="formula_0",
        )
        c4 = Chunk(
            text="sigma = n * e * mu",
            type="formula",
            section="formula",
            section_raw="formula_1",
            page_first=3,
            page_last=3,
            seq=4,
            figure_id="formula_1",
        )
        chunks = [c0, c1, c2, c3, c4]
        _cross_link_chunks(chunks)

        self.assertIn("2", c0.linked_seqs.split(","))
        self.assertIn("3", c0.linked_seqs.split(","))
        self.assertIn("0", c2.linked_seqs.split(","))
        self.assertIn("0", c3.linked_seqs.split(","))
        # Unnumbered formula on page 3 links to same-page prose chunk sharing 'sigma'
        self.assertIn("1", c4.linked_seqs.split(","))

        # Verify embedding-preserving LanceDB v5 backfill populates missing linked_seqs
        with tempfile.TemporaryDirectory() as tmp:
            conn = get_lance_connection(tmp)
            schema = get_papers_schema(dim=4)
            orig_vec = [0.25, -0.5, 0.75, 0.125]
            rows = []
            for ch in chunks:
                sf = "text_chunk" if ch.type == "text" else ch.type
                meta = {
                    "section_raw": ch.section_raw,
                    "figure_id": ch.figure_id,
                    "figure_kind": ch.figure_kind,
                    "figure_label": ch.figure_label,
                }
                rows.append({
                    "chunk_id": compute_chunk_id("quant.pdf", sf, ch.seq, ch.text),
                    "document": "quant.pdf",
                    "citation_source": "Quant Paper",
                    "stored_form": sf,
                    "section": ch.section,
                    "seq": ch.seq,
                    "page": ch.page_first,
                    "page_first": ch.page_first,
                    "page_last": ch.page_last,
                    "tier": "tier1",
                    "text": ch.text,
                    "content_hash": f"qh{ch.seq}",
                    "vector": orig_vec,
                    "metadata_json": json.dumps(meta),
                })
            conn.create_table("backfill_links_v5", data=rows, schema=schema)

            res = backfill_v5_sections_and_vlm(
                lancedb_path=tmp,
                table_name="backfill_links_v5",
                apply=True,
            )
            self.assertTrue(res["applied"])
            self.assertEqual(res["linked_seqs_updated"], 5)

            reopened = conn.open_table("backfill_links_v5").to_arrow()
            for idx in range(reopened.num_rows):
                vec_after = [round(float(v), 4) for v in reopened["vector"][idx].as_py()]
                self.assertEqual(vec_after, orig_vec)
                m_after = json.loads(reopened["metadata_json"][idx].as_py())
                self.assertTrue(bool(m_after.get("linked_seqs")))


class TestAdaptiveTwoColumnOcrAndSections(unittest.TestCase):
    def test_skewed_two_column_page_with_midpage_spanning_header(self) -> None:
        # 1000px-wide shifted scan where whitespace gutter sits at x=590 (left col [140, 560] crosses 0.5*w=500!)
        canvas = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        mock_boxes = [
            ([[140, 30], [920, 30], [920, 70], [140, 70]], "High-Field Magnetoresistance in Weyl Semimetals"),
            ([[620, 120], [940, 120], [940, 220], [620, 220]], "Upper right column paragraph second in upper band."),
            ([[140, 130], [560, 130], [560, 230], [140, 230]], "Upper left column paragraph first in upper band."),
            ([[140, 380], [920, 380], [920, 415], [140, 415]], "II. EXPERIMENTAL METHODS"),
            ([[620, 460], [940, 460], [940, 560], [620, 560]], "Lower right column paragraph second in lower band."),
            ([[140, 470], [560, 470], [560, 570], [140, 570]], "Lower left column paragraph first in lower band."),
        ]
        fake_reader = MagicMock()
        fake_reader.readtext.return_value = mock_boxes
        with patch.object(ocr, "get_ocr_reader", return_value=fake_reader):
            paras = ocr.ocr_page_image(canvas, engine="easyocr")

        self.assertEqual(
            paras,
            [
                "High-Field Magnetoresistance in Weyl Semimetals",
                "Upper left column paragraph first in upper band.",
                "Upper right column paragraph second in upper band.",
                "II. EXPERIMENTAL METHODS",
                "Lower left column paragraph first in lower band.",
                "Lower right column paragraph second in lower band.",
            ],
        )

    def test_extract_ocr_parses_title_abstract_and_hierarchical_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = os.path.join(tmp, "scanned_paper.pdf")
            doc = fitz.open()
            doc.new_page()
            doc.new_page()
            doc.save(pdf_path)
            doc.close()

            page_outputs = [
                [
                    "Quantum Hall Transport in Graphene Heterostructures",
                    "Abstract: We measure quantized Hall plateaus at 4.2 K across six devices.",
                    "1. Introduction",
                    "Two-dimensional Dirac fermions display unconventional Landau levels.",
                    "2. Experimental Setup",
                    "Devices were patterned by electron-beam lithography.",
                    "2.1 Cryogenic Wiring",
                    "Twisted-pair phosphor-bronze leads reduced thermal load.",
                ],
                [
                    "3. Results",
                    "Figure 2 shows quantized plateaus at filling factors nu = 2 and 6.",
                    "References",
                    "[1] K. S. Novoselov et al., Nature 438, 197 (2005).",
                ],
            ]
            call_idx = {"i": 0}

            def _fake_ocr_page(_img, engine="easyocr"):
                out = page_outputs[call_idx["i"]]
                call_idx["i"] += 1
                return out

            with patch.object(ocr, "ocr_page_image", side_effect=_fake_ocr_page):
                parsed = ocr.extract_ocr(pdf_path, key="scanned_paper.pdf", engine="easyocr")

        self.assertEqual(parsed.title, "Quantum Hall Transport in Graphene Heterostructures")
        self.assertEqual(len(parsed.abstract), 1)
        self.assertIn("quantized Hall plateaus", parsed.abstract[0].text)
        self.assertEqual(
            [(s.heading, s.kind) for s in parsed.sections],
            [
                ("1. Introduction", "introduction"),
                ("2. Experimental Setup", "methods"),
                ("2.1 Cryogenic Wiring", "methods"),
                ("3. Results", "results"),
            ],
        )
        self.assertEqual(parsed.n_bib, 1)


if __name__ == "__main__":
    unittest.main()
