"""Hermetic unit & integration tests for Batched Contact-Sheet VLM Formula Enrichment."""

from __future__ import annotations

import glob
import json
import os
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import fitz
import numpy as np
from PIL import Image

from research_assistant import config
from research_assistant.shared import docling_extract
from research_assistant.shared.chunking import chunk_document
from research_assistant.shared.formula_vlm import (
    FormulaTarget,
    build_contact_sheet_batches,
    clean_decoded_latex,
    enrich_docling_formulas_vlm,
    parse_formula_strip_json,
)


def _make_two_page_equation_pdf(path: str) -> None:
    """Create a synthetic 2-page PDF with dark equation bars at known coordinates."""
    pdf = fitz.open()
    try:
        p1 = pdf.new_page(width=612, height=792)
        p1.insert_text((72, 120), "1 Introduction", fontsize=14)
        p1.insert_text((72, 160), "The denoising score matching objective minimizes:", fontsize=11)
        p1.draw_rect(fitz.Rect(110, 190, 480, 225), color=(0, 0, 0), fill=(0.15, 0.15, 0.15))
        p1.insert_text((120, 212), "theta* = argmin sum sigma_t^2", fontsize=12, color=(1, 1, 1))
        p1.insert_text((72, 260), "In contrast, the wrapped normal kernel satisfies:", fontsize=11)
        p1.draw_rect(fitz.Rect(110, 290, 480, 325), color=(0, 0, 0), fill=(0.2, 0.2, 0.2))

        p2 = pdf.new_page(width=612, height=792)
        p2.insert_text((72, 120), "2 Results", fontsize=14)
        p2.draw_rect(fitz.Rect(110, 180, 490, 220), color=(0, 0, 0), fill=(0.12, 0.12, 0.12))
        pdf.save(path)
    finally:
        pdf.close()


def _bbox_bl(x0: float, y0_top: float, x1: float, y1_top: float, page_h: float = 792.0):
    """Build a Docling-style BOTTOMLEFT bbox namespace from PyMuPDF top-left coordinates."""
    return types.SimpleNamespace(
        l=x0,
        t=page_h - y0_top,
        r=x1,
        b=page_h - y1_top,
        coord_origin="BOTTOMLEFT",
    )


def _make_item(label: str, text: str, page_no: int, bbox=None, orig: str = ""):
    prov = [types.SimpleNamespace(page_no=page_no, bbox=bbox)] if bbox is not None else [types.SimpleNamespace(page_no=page_no, bbox=None)]
    return types.SimpleNamespace(
        label=label,
        text=text,
        orig=orig or text,
        prov=prov,
        level=1 if "header" in label else None,
    )


class FakeReadingOrderDoc:
    """Minimal DoclingDocument stand-in preserving reading-order items and JSON dump."""

    def __init__(self, items: list):
        self.name = "synthetic_mattergen"
        self.texts = items
        self.pictures = []
        self.tables = []

    def iterate_items(self):
        for it in self.texts:
            yield it, 1

    def model_dump(self, mode: str = "json") -> dict:
        return {
            "name": self.name,
            "texts": [{"label": it.label, "text": it.text, "orig": it.orig} for it in self.texts],
        }


class TestFormulaVlmJsonAndStrips(unittest.TestCase):
    def test_parse_formula_strip_json_preserves_unescaped_latex_control_macros(self) -> None:
        # Deliberately single-backslash JSON where \frac, \beta, \theta, \nabla, \right, \tau, \nu, \rho
        # would silently corrupt into ASCII control chars (\x0c, \x08, \t, \n, \r) under raw json.loads.
        raw_reply = (
            "```json\n"
            "{\n"
            '  "EQ_01": "$$\\frac{\\beta}{\\theta} + \\nabla \\times \\vec{E} = \\right\\|_{2}^{2}$$",\n'
            '  "[EQ_2]": "\\tau \\cdot \\nu + \\rho + \\upsilon \\u00b1 1",\n'
            '  "eq_03": "\\\\[ M = (A, X, L) \\\\]"\n'
            "}\n"
            "```"
        )
        parsed = parse_formula_strip_json(raw_reply)
        self.assertEqual(
            parsed["EQ_01"],
            r"\frac{\beta}{\theta} + \nabla \times \vec{E} = \right\|_{2}^{2}",
        )
        self.assertEqual(parsed["EQ_02"], "\\tau \\cdot \\nu + \\rho + \\upsilon \u00b1 1")
        self.assertEqual(parsed["EQ_03"], "M = (A, X, L)")
        for val in parsed.values():
            for ctrl in ("\x08", "\x0c", "\t", "\n", "\r"):
                self.assertNotIn(ctrl, val)

    def test_clean_decoded_latex_strips_outer_math_delimiters_only(self) -> None:
        self.assertEqual(clean_decoded_latex("$$ x^2 + y^2 = z^2 $$"), "x^2 + y^2 = z^2")
        self.assertEqual(clean_decoded_latex(r"\[ \alpha + \beta \]"), r"\alpha + \beta")
        self.assertEqual(clean_decoded_latex(r"\( a = b \)"), "a = b")
        self.assertEqual(clean_decoded_latex("$E = mc^2$"), "E = mc^2")

    def test_contact_sheet_batching_height_cap_rgb_gutter_and_temp_cleanup(self) -> None:
        cropped = []
        for idx in range(23):
            im = Image.fromarray(np.full((60, 320, 3), 255, dtype=np.uint8), mode="RGB")
            tgt = FormulaTarget(item=types.SimpleNamespace(text=""), page_0=0, bbox={}, index=idx)
            cropped.append((tgt, im))

        strips = build_contact_sheet_batches(cropped, max_items=10, max_height_px=1800)
        self.assertEqual([len(s.entries) for s in strips], [10, 10, 3])
        # Verify left badge gutter is non-grayscale RGB (protects Vertex Gemma 4 MaaS against R==G==B 400s)
        r, g, b = strips[0].image.getpixel((10, 10))
        self.assertNotEqual(r, g)
        self.assertEqual((r, g, b), (232, 240, 254))

        # Tall crops must split early before exceeding max_height_px
        tall_cropped = [
            (
                FormulaTarget(item=types.SimpleNamespace(text=""), page_0=0, bbox={}, index=i),
                Image.new("RGB", (400, 620), color=(255, 255, 255)),
            )
            for i in range(4)
        ]
        tall_strips = build_contact_sheet_batches(tall_cropped, max_items=10, max_height_px=1400)
        self.assertEqual([len(s.entries) for s in tall_strips], [2, 2])
        self.assertTrue(all(s.image.height <= 1400 for s in tall_strips))

    def test_temp_strip_pngs_cleaned_up_on_vlm_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "eq.pdf")
            _make_two_page_equation_pdf(pdf_path)
            doc = FakeReadingOrderDoc([
                _make_item("formula", "", 1, _bbox_bl(110, 190, 480, 225), orig="a = b"),
            ])

            before = set(glob.glob(os.path.join(tempfile.gettempdir(), "marvin_eq_strip_*.png")))
            enriched, all_ok = enrich_docling_formulas_vlm(
                doc,
                pdf_path,
                vlm_call_fn=lambda *a: (_ for _ in ()).throw(RuntimeError("429 RateLimitError")),
            )
            after = set(glob.glob(os.path.join(tempfile.gettempdir(), "marvin_eq_strip_*.png")))
            self.assertEqual(enriched, 0)
            self.assertFalse(all_ok)
            self.assertEqual(after - before, set())


class TestReadingOrderStitchingAndCacheUpgrade(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = self.tmpdir.name
        self.cache_dir = os.path.join(self.root, "docling_cache")
        self.images_dir = os.path.join(self.root, "images")
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.images_dir, exist_ok=True)
        self.pdf_path = os.path.join(self.root, "mattergen_synth.pdf")
        _make_two_page_equation_pdf(self.pdf_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_reading_order_and_prose_stitching_preserved_with_partial_fallback(self) -> None:
        fake_doc = FakeReadingOrderDoc([
            _make_item("title", "MatterGen Synthetic Manuscript", 1),
            _make_item("section_header", "1 Introduction", 1),
            _make_item("text", "The denoising score matching objective minimizes:", 1),
            _make_item(
                "formula",
                "",
                1,
                _bbox_bl(110, 190, 480, 225),
                orig="theta* = argmin X t=1 sigma_t^2",
            ),
            _make_item("text", "where \\sigma_t denotes the noise variance schedule at step t across all crystalline unit cells.", 1),
            _make_item("text", "In contrast, the wrapped normal transition kernel satisfies:", 1),
            _make_item(
                "formula",
                "",
                1,
                _bbox_bl(110, 290, 480, 325),
                orig="q(x_t | x_{t-1}) \uf0bb N(x_t, sigma^2 I)",
            ),
            _make_item("section_header", "2 Results", 2),
            _make_item("text", "The classifier-free guidance distribution follows:", 2),
            _make_item(
                "formula",
                "",
                2,
                _bbox_bl(110, 180, 490, 220),
                orig="q_gamma(a_0 | a_t, c)",
            ),
            _make_item("text", "with guidance weight \\gamma \\ge 1 controlling target symmetry conditioning strength.", 2),
            _make_item("section_header", "References", 2),
            # Any spurious formula-tagged item inside References must be skipped by VLM
            _make_item("formula", "", 2, _bbox_bl(110, 400, 400, 430), orig="[1] Ho et al. 2020"),
        ])

        vlm_prompts: list[str] = []

        def fake_vlm(prompt: str, img_path: str, backend: str, model: str) -> str:
            vlm_prompts.append(prompt)
            self.assertTrue(os.path.isfile(img_path))
            # Intentionally omit EQ_02 to verify zero positional shift onto EQ_03
            return json.dumps({
                "EQ_01": r"\theta^* = \arg\min_\theta \sum_{t=1}^T \sigma_t^2",
                "EQ_02": "",
                "EQ_03": r"\tilde{q}_\gamma(a_0 \mid a_t, c) \propto q(c \mid a_0, a_t)^\gamma",
            })

        fake_conv = MagicMock()
        fake_conv.convert.return_value = types.SimpleNamespace(document=fake_doc)

        orig_enrich = docling_extract.enrich_docling_formulas_vlm if hasattr(docling_extract, "enrich_docling_formulas_vlm") else None
        del orig_enrich

        with patch.object(config, "DOCLING_CACHE_DIR", self.cache_dir), \
             patch.object(config, "DOCLING_DO_FORMULA_ENRICHMENT", True), \
             patch.object(config, "DOCLING_FORMULA_ENGINE", "vlm"), \
             patch.object(docling_extract, "needs_ocr", return_value=False), \
             patch.object(docling_extract, "get_digital_converter", return_value=fake_conv) as mock_get_dig, \
             patch(
                 "research_assistant.shared.formula_vlm.enrich_docling_formulas_vlm",
                 wraps=lambda d, p, **kw: enrich_docling_formulas_vlm(d, p, vlm_call_fn=fake_vlm, **kw),
             ):
            extracted = docling_extract.extract_docling(
                self.pdf_path,
                key="mattergen_synth.pdf",
                images_dir=self.images_dir,
                enable_ocr=False,
                use_cache=True,
            )

        # 1. Local CodeFormulaV2 was explicitly disabled on the Docling converter
        mock_get_dig.assert_called_once_with(enable_formula=False)
        # 2. All 3 body formulas packed into 1 contact-sheet VLM call; bibliography item excluded
        self.assertEqual(len(vlm_prompts), 1)
        self.assertIn("EQ_01, EQ_02, EQ_03", vlm_prompts[0])
        self.assertNotIn("EQ_04", vlm_prompts[0])

        # 3. Verify exact section & paragraph reading-order placement + atomic prose stitching
        self.assertEqual(len(extracted.sections), 2)
        intro_paras = extracted.sections[0].paragraphs
        results_paras = extracted.sections[1].paragraphs

        self.assertEqual(len(intro_paras), 2)
        # Intro para 0: lead-in + EQ_01 VLM LaTeX + trailing "where \sigma_t..."
        self.assertTrue(intro_paras[0].atomic)
        self.assertIn("The denoising score matching objective minimizes:", intro_paras[0].text)
        self.assertIn(r"$$ \theta^* = \arg\min_\theta \sum_{t=1}^T \sigma_t^2 $$", intro_paras[0].text)
        self.assertIn("where \\sigma_t denotes the noise variance schedule", intro_paras[0].text)

        # Intro para 1: lead-in + EQ_02 deterministic glyph fallback (\uf0bb -> ≈), NO shift from EQ_03!
        self.assertTrue(intro_paras[1].atomic)
        self.assertIn("wrapped normal transition kernel satisfies:", intro_paras[1].text)
        self.assertIn("$$ q(x_t | x_{t-1}) ≈ N(x_t, sigma^2 I) $$", intro_paras[1].text)
        self.assertNotIn("tilde{q}", intro_paras[1].text)

        # Results para 0: lead-in + EQ_03 VLM LaTeX + trailing "with guidance weight..."
        self.assertEqual(len(results_paras), 1)
        self.assertTrue(results_paras[0].atomic)
        self.assertIn("classifier-free guidance distribution follows:", results_paras[0].text)
        self.assertIn(r"$$ \tilde{q}_\gamma(a_0 \mid a_t, c) \propto q(c \mid a_0, a_t)^\gamma $$", results_paras[0].text)
        self.assertIn("with guidance weight \\gamma \\ge 1", results_paras[0].text)

        # 4. Chunking preserves has_formula metadata and exact reading-order sequence
        chunks = chunk_document(extracted, 600, 1000, min_chars=40)
        text_chunks = [c for c in chunks if c.type == "text"]
        self.assertGreaterEqual(len(text_chunks), 2)
        self.assertTrue(all(c.has_formula for c in text_chunks))
        self.assertEqual(text_chunks[0].section, "introduction")
        self.assertEqual(text_chunks[-1].section, "results")

    def test_unenriched_docling_cache_upgraded_in_place_without_reconverting_pdf(self) -> None:
        from tests.optional_deps import available

        if not available("docling_core"):
            self.skipTest("docling_core is not installed")

        from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel, DoclingDocument, ProvenanceItem

        dl_doc = DoclingDocument(name="cached_paper")
        dl_doc.add_heading(text="1 Methods", level=1)
        dl_doc.add_text(label=DocItemLabel.TEXT, text="The lattice Hamiltonian reads:")
        dl_doc.add_text(
            label=DocItemLabel.FORMULA,
            text="",
            orig="H = -J sum s_i s_j",
            prov=ProvenanceItem(
                page_no=1,
                bbox=BoundingBox(l=110, t=602, r=480, b=567, coord_origin=CoordOrigin.BOTTOMLEFT),
                charspan=(0, 18),
            ),
        )
        dl_doc.add_text(label=DocItemLabel.TEXT, text="where J > 0 denotes nearest-neighbor exchange coupling across sites.")

        cache_path = os.path.join(self.cache_dir, "mattergen_synth.v2.docling.json")
        dumped = dl_doc.model_dump(mode="json")
        dumped["_marvin_formula_enriched"] = False
        with open(cache_path, "w", encoding="utf-8") as fh:
            json.dump(dumped, fh)

        calls = []

        def fake_vlm(prompt: str, img_path: str, backend: str, model: str) -> str:
            calls.append(prompt)
            return json.dumps({"EQ_01": r"\mathcal{H} = -J \sum_{\langle i,j \rangle} s_i s_j"})

        with patch.object(config, "DOCLING_CACHE_DIR", self.cache_dir), \
             patch.object(config, "DOCLING_DO_FORMULA_ENRICHMENT", True), \
             patch.object(config, "DOCLING_FORMULA_ENGINE", "vlm"), \
             patch.object(docling_extract, "needs_ocr", return_value=False), \
             patch.object(
                 docling_extract,
                 "get_digital_converter",
                 side_effect=AssertionError("Must not re-run Docling converter when upgrading cache in-place!"),
             ), \
             patch(
                 "research_assistant.shared.formula_vlm.enrich_docling_formulas_vlm",
                 wraps=lambda d, p, **kw: enrich_docling_formulas_vlm(d, p, vlm_call_fn=fake_vlm, **kw),
             ):
            doc1 = docling_extract.extract_docling(self.pdf_path, images_dir=self.images_dir, enable_ocr=False, use_cache=True)
            self.assertEqual(doc1.extraction, "docling_cached")
            self.assertEqual(len(calls), 1)
            self.assertIn(r"\mathcal{H} = -J \sum_{\langle i,j \rangle} s_i s_j", doc1.sections[0].paragraphs[0].text)

            # Second load hits upgraded cache with zero VLM calls
            doc2 = docling_extract.extract_docling(self.pdf_path, images_dir=self.images_dir, enable_ocr=False, use_cache=True)
            self.assertEqual(doc2.extraction, "docling_cached")
            self.assertEqual(len(calls), 1)
            self.assertIn(r"\mathcal{H} = -J \sum_{\langle i,j \rangle} s_i s_j", doc2.sections[0].paragraphs[0].text)

    def test_resolve_formula_engine_auto_and_cpu_float32_guard(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CITATION_DOCLING_FORMULA_ENGINE", None)
            with patch.object(config, "DOCLING_DO_FORMULA_ENRICHMENT", True), \
                 patch.object(config, "DOCLING_FORMULA_ENGINE", "auto"):
                with patch.object(config, "LLM_BACKEND", "vertex"):
                    self.assertEqual(docling_extract.resolve_formula_engine(), "vlm")
                with patch.object(config, "LLM_BACKEND", "openai"):
                    self.assertEqual(docling_extract.resolve_formula_engine(), "vlm")
                with patch.object(config, "LLM_BACKEND", "ollama"):
                    self.assertEqual(docling_extract.resolve_formula_engine(), "docling")
            with patch.object(config, "DOCLING_DO_FORMULA_ENRICHMENT", False):
                self.assertEqual(docling_extract.resolve_formula_engine(), "glyph")

        # Verify CPU-only host overrides CodeFormulaV2 bfloat16 -> float32
        fake_override = types.SimpleNamespace(
            torch_dtype="bfloat16",
            extra_config={"torch_dtype": "bfloat16"},
        )
        fake_opts = types.SimpleNamespace(
            do_formula_enrichment=False,
            heading_hierarchy_options=types.SimpleNamespace(enabled=False),
            code_formula_options=types.SimpleNamespace(
                extract_formulas=False,
                extract_code=True,
                model_spec=types.SimpleNamespace(
                    max_new_tokens=4096,
                    engine_overrides={"transformers": fake_override},
                ),
            ),
        )
        with patch.object(config, "DOCLING_DO_FORMULA_ENRICHMENT", True), \
             patch.object(docling_extract, "_has_gpu_or_mps_accelerator", return_value=False), \
             patch.object(docling_extract, "_patch_docling_code_formula_fast_stop"):
            docling_extract._configure_enrichment_options(fake_opts, enable_formula=True)
        self.assertEqual(fake_override.torch_dtype, "float32")
        self.assertEqual(fake_override.extra_config["torch_dtype"], "float32")
        self.assertEqual(fake_opts.code_formula_options.model_spec.max_new_tokens, 512)


if __name__ == "__main__":
    unittest.main()
