"""Hermetic unit tests for the Universal Document Extractor, Page Triage, OCR layout, and Batch Uploader."""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import zipfile

import numpy as np
from PIL import Image

from research_assistant.shared.batch_uploader import (
    scan_and_stage_universal_directory,
    unpack_and_stage_universal_uploads,
)
from research_assistant.shared.ocr import (
    ocr_page_image,
    preprocess_scan_bitmap,
    triage_page_text,
)
from research_assistant.shared.universal_extractor import (
    detect_document_format,
    extract_any_document,
)
from research_assistant.shared.universal_schema import (
    DiscourseRole,
    infer_discourse_role,
    is_front_matter_metadata_text,
    is_valid_decoded_formula,
    normalize_pdf_math_glyphs,
    split_inline_abstract_prefix,
)


def _build_minimal_docx_bytes(paragraphs: list[tuple[str | None, str]]) -> bytes:
    """Create a valid minimal OOXML .docx archive in memory for hermetic testing."""
    buf = io.BytesIO()
    body_xml_parts = []
    for style, text in paragraphs:
        style_xml = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
        body_xml_parts.append(
            f"<w:p>{style_xml}<w:r><w:t>{text}</w:t></w:r></w:p>"
        )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        + "".join(body_xml_parts)
        + "</w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="xml" ContentType="application/xml"/>'
        "</Types>"
    )
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


class TestUniversalExtractorFormats(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = self.tmpdir.name

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_detect_document_format_magic_bytes_and_extensions(self) -> None:
        pdf_p = os.path.join(self.root, "paper.pdf")
        with open(pdf_p, "wb") as fh:
            fh.write(b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n")
        self.assertEqual(detect_document_format(pdf_p), "pdf")

        img_p = os.path.join(self.root, "scan.png")
        Image.new("RGB", (64, 64), color=(255, 255, 255)).save(img_p, format="PNG")
        self.assertEqual(detect_document_format(img_p), "image")

        docx_p = os.path.join(self.root, "contract.docx")
        with open(docx_p, "wb") as fh:
            fh.write(_build_minimal_docx_bytes([("Heading1", "1. Scope"), (None, "Agreement terms.")]))
        self.assertEqual(detect_document_format(docx_p), "docx")

        bad_txt = os.path.join(self.root, "binary_disguised.txt")
        with open(bad_txt, "wb") as fh:
            fh.write(b"\x00\x01\x02\x03not_text")
        self.assertIsNone(detect_document_format(bad_txt))

    def test_extract_tex_document_preserves_inflow_formulas_and_footnotes(self) -> None:
        tex_src = r"""
\title{Universal Hamiltonian Bounds in Legal and Physical Graphs}
\begin{abstract}
We establish tight spectral bounds across sparse operator networks with explicit error control.
\end{abstract}
\section{Methodology}
The effective operator satisfies the relation\footnote{All norms denote the spectral 2-norm at $T = 4.2$ K.}
\begin{equation}
\mathcal{H}_{\mathrm{eff}} = \sum_{i,j} J_{ij} \sigma_i^z \sigma_j^z - h \sum_i \sigma_i^x
\end{equation}
where $J_{ij}$ denotes the pairwise coupling matrix and $h$ is the transverse field.
\section{Results}
Measurements confirm convergence within $10^{-5}$ across all benchmarks.
"""
        tex_path = os.path.join(self.root, "manuscript.tex")
        with open(tex_path, "w", encoding="utf-8") as fh:
            fh.write(tex_src)

        doc = extract_any_document(tex_path, key="manuscript.tex")
        self.assertEqual(doc.source_format, "tex")
        abs_txt = " ".join(p.text for p in doc.abstract)
        self.assertIn("tight spectral bounds", abs_txt)
        self.assertEqual(len(doc.footnotes), 1)
        self.assertIn("spectral 2-norm", doc.footnotes[0].text)

        method_secs = [s for s in doc.sections if s.kind == "methods"]
        self.assertEqual(len(method_secs), 1)
        joined_method = "\n".join(p.text for p in method_secs[0].paragraphs)
        self.assertIn("$$", joined_method)
        self.assertIn(r"\mathcal{H}_{\mathrm{eff}}", joined_method)
        self.assertIn("[fn1]", joined_method)

    def test_extract_markdown_with_tables_and_discourse_roles(self) -> None:
        md_src = """# Clinical Trial Protocol Outcome Report

## Executive Summary
This randomized controlled study evaluated 480 patients across 12 centers over 24 months.

## Statistical Findings
Primary endpoint hazard ratio improved significantly across the treatment arm:

| Cohort | N | Hazard Ratio | 95% CI | p-value |
| :--- | :--- | :--- | :--- | :--- |
| Treatment | 240 | 0.62 | 0.48-0.81 | < 0.001 |
| Placebo | 240 | 1.00 | Reference | — |

Secondary safety endpoints showed zero treatment-related discontinuations.
"""
        md_path = os.path.join(self.root, "clinical_report.md")
        with open(md_path, "w", encoding="utf-8") as fh:
            fh.write(md_src)

        doc = extract_any_document(md_path, key="clinical_report.md")
        self.assertEqual(doc.title, "Clinical Trial Protocol Outcome Report")
        abs_txt = " ".join(p.text for p in doc.abstract)
        self.assertIn("480 patients", abs_txt)
        self.assertTrue(any("0.62" in (f.table_markdown or f.caption) for f in doc.figures) or any("0.62" in p.text for s in doc.sections for p in s.paragraphs))

    def test_extract_html_and_docx_fallback_paths(self) -> None:
        html_src = """<!DOCTYPE html>
<html>
<head><title>Regulatory Impact Assessment</title></head>
<body>
<nav>Skip navigation menu</nav>
<h1>Regulatory Impact Assessment</h1>
<h2>Abstract</h2>
<p>This assessment quantifies compliance costs under Section 14(b) across small enterprises.</p>
<h2>2. Empirical Cost Analysis</h2>
<p>Median annual compliance expenditure fell by 18.4% following automated reporting adoption.</p>
<table>
  <tr><th>Tier</th><th>Annual Cost</th></tr>
  <tr><td>Micro</td><td>$1,250</td></tr>
</table>
</body>
</html>"""
        html_path = os.path.join(self.root, "assessment.html")
        with open(html_path, "w", encoding="utf-8") as fh:
            fh.write(html_src)

        with patch("research_assistant.shared.universal_extractor._get_generic_docling_converter", return_value=None):
            hdoc = extract_any_document(html_path, key="assessment.html")
            self.assertEqual(hdoc.title, "Regulatory Impact Assessment")
            self.assertIn("Section 14(b)", " ".join(p.text for p in hdoc.abstract))
            self.assertTrue(any("18.4%" in p.text for s in hdoc.sections for p in s.paragraphs))

            docx_path = os.path.join(self.root, "memo.docx")
            docx_bytes = _build_minimal_docx_bytes([
                ("Title", "Board Governance Memorandum"),
                ("Heading1", "1. Background"),
                (None, "Pursuant to Article IV, the audit committee reviewed Q3 capital reserves."),
                ("Heading1", "2. Findings"),
                (None, "Net liquidity ratio reached 1.42x across all operating subsidiaries."),
            ])
            with open(docx_path, "wb") as fh:
                fh.write(docx_bytes)
            ddoc = extract_any_document(docx_path, key="memo.docx")
            self.assertTrue(any("1.42x" in p.text for s in ddoc.sections for p in s.paragraphs))

    def test_extract_standalone_scanned_image_via_ocr(self) -> None:
        scan_path = os.path.join(self.root, "historical_scan.png")
        Image.new("RGB", (400, 300), color=(250, 250, 250)).save(scan_path, format="PNG")

        fake_paras = [
            "ARCHIVAL FIELD MEMORANDUM 1974",
            "Abstract — Measurements of stratospheric ozone density over Halley Bay demonstrate seasonal depletion.",
            "1. Observations",
            "Spectrophotometer readings decreased from 310 DU to 225 DU during October.",
        ]
        with patch("research_assistant.shared.ocr.ocr_page_image", return_value=fake_paras):
            doc = extract_any_document(scan_path, key="historical_scan.png", enable_ocr=True)
        self.assertIn("stratospheric ozone", " ".join(p.text for p in doc.abstract))
        self.assertTrue(any("225 DU" in p.text for s in doc.sections for p in s.paragraphs))


class TestPageTriageAndTwoColumnOcr(unittest.TestCase):
    def test_triage_page_text_distinguishes_clean_scanned_and_corrupt_ocr(self) -> None:
        clean_status, _ = triage_page_text(
            "We derive the exact renormalization group flow for non-equilibrium Markovian systems at finite temperature.",
            has_visuals=True,
        )
        self.assertEqual(clean_status, "digital_clean")

        scan_status, _ = triage_page_text("   ", has_visuals=True)
        self.assertEqual(scan_status, "scanned_image")

        repl_status, _ = triage_page_text(
            "The hamiltonian \ufffd\ufffd\ufffd eigenvalues \ufffd\ufffd converge under perturbation.",
            has_visuals=False,
        )
        self.assertEqual(repl_status, "corrupt_legacy_ocr")

        spaced_letters = " ".join(list("THESELECTRONICSTATESINQUANTUMHALLSYSTEMSEXHIBITTOPOLOGICALORDER"))
        spaced_status, _ = triage_page_text(spaced_letters, has_visuals=False)
        self.assertEqual(spaced_status, "corrupt_legacy_ocr")

    def test_two_column_ocr_reads_left_column_before_right_column(self) -> None:
        canvas = np.full((800, 600, 3), 255, dtype=np.uint8)
        # Simulated EasyOCR paragraph boxes on a 600px-wide 2-column page:
        # Spanning title at top, two left-column blocks, two right-column blocks interleaved vertically
        mock_boxes = [
            ([[60, 20], [540, 20], [540, 55], [60, 55]], "Spanning Document Title Across Both Columns"),
            ([[330, 100], [560, 100], [560, 180], [330, 180]], "Right column top paragraph third in reading order."),
            ([[30, 110], [270, 110], [270, 190], [30, 190]], "Left column top paragraph first in reading order."),
            ([[330, 240], [560, 240], [560, 320], [330, 320]], "Right column bottom paragraph fourth in reading order."),
            ([[30, 250], [270, 250], [270, 330], [30, 330]], "Left column bottom paragraph second in reading order."),
        ]
        fake_reader = MagicMock()
        fake_reader.readtext.return_value = mock_boxes
        with patch("research_assistant.shared.ocr.get_ocr_reader", return_value=fake_reader):
            paras = ocr_page_image(canvas, engine="easyocr")

        self.assertEqual(len(paras), 5)
        self.assertIn("Spanning Document Title", paras[0])
        self.assertIn("Left column top", paras[1])
        self.assertIn("Left column bottom", paras[2])
        self.assertIn("Right column top", paras[3])
        self.assertIn("Right column bottom", paras[4])

    def test_preprocess_scan_bitmap_preserves_rgb_shape(self) -> None:
        noisy = np.random.RandomState(42).randint(80, 210, size=(120, 160, 3), dtype=np.uint8)
        out = preprocess_scan_bitmap(noisy)
        self.assertEqual(out.shape, (120, 160, 3))
        self.assertEqual(out.dtype, np.uint8)


class TestUniversalSchemaFrontMatterAndFormulas(unittest.TestCase):
    def test_front_matter_quarantine_and_inline_abstract_splitting(self) -> None:
        self.assertTrue(is_front_matter_metadata_text("Correspondence to: jane.doe@university.edu"))
        self.assertTrue(is_front_matter_metadata_text("Received 14 March 2025; Accepted 29 May 2025; Published online"))
        self.assertTrue(is_front_matter_metadata_text("PACS numbers: 73.43.-f, 71.10.Pm"))
        self.assertTrue(is_front_matter_metadata_text("Jacob Eapen * , Ju Li + and Sidney Yip ++"))
        self.assertTrue(
            is_front_matter_metadata_text(
                "+ Department of Materials Science and Engineering, Ohio State University, Columbus, OH 43210."
            )
        )
        self.assertFalse(
            is_front_matter_metadata_text(
                "We demonstrate a 34% reduction in hospital readmission rates across 1,240 geriatric patients."
            )
        )

        body = split_inline_abstract_prefix(
            "Abstract — We prove optimal regret bounds for contextual bandits under delayed feedback."
        )
        self.assertIsNotNone(body)
        assert body is not None
        self.assertTrue(body.startswith("We prove optimal regret bounds"))

    def test_formula_validation_and_pua_math_normalization(self) -> None:
        self.assertFalse(is_valid_decoded_formula("<!-- formula-not-decoded -->"))
        self.assertFalse(is_valid_decoded_formula("formula-not-decoded"))
        self.assertTrue(is_valid_decoded_formula(r"E_n = \hbar \omega (n + 1/2)"))
        cleaned = normalize_pdf_math_glyphs("T = 4.2 \uf0b1 0.1 K")
        self.assertNotIn("\uf0b1", cleaned)

    def test_discourse_role_inference_is_domain_agnostic(self) -> None:
        self.assertEqual(infer_discourse_role("Executive Summary", "abstract"), DiscourseRole.EXECUTIVE_OVERVIEW.value)
        self.assertEqual(infer_discourse_role("Related Work", "related_work"), DiscourseRole.FRAMING.value)
        self.assertEqual(infer_discourse_role("3. Empirical Findings", "results"), DiscourseRole.SUBSTANTIVE_BODY.value)
        self.assertEqual(infer_discourse_role("Statutory Appendix A", "appendix"), DiscourseRole.SUBSTANTIVE_BODY.value)


class TestUniversalBatchUploader(unittest.TestCase):
    def test_ooxml_docx_is_staged_as_document_not_unpacked_as_zip_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docx_bytes = _build_minimal_docx_bytes([("Heading1", "1. Terms"), (None, "Clause body text.")])
            md_bytes = b"# Research Note\n\nEmpirical summary of catalyst turnover frequency.\n"

            bundle_buf = io.BytesIO()
            with zipfile.ZipFile(bundle_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("nested/report.md", md_bytes)

            uploads = [
                (docx_bytes, "agreement.docx"),
                (bundle_buf.getvalue(), "archive.zip"),
            ]
            stage_dir = os.path.join(tmp, "staged")
            staged = unpack_and_stage_universal_uploads(uploads, destination_dir=stage_dir)
            self.assertEqual(len(staged), 2)
            exts = sorted(os.path.splitext(rec["path"])[1].lower() for rec in staged)
            self.assertEqual(exts, [".docx", ".md"])

            res_scan = scan_and_stage_universal_directory(stage_dir, destination_dir=os.path.join(tmp, "out"))
            self.assertEqual(len(res_scan), 2)


if __name__ == "__main__":
    unittest.main()
