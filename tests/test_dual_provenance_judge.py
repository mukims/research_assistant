"""Hermetic unit tests for Dual-Provenance Citation Verification, LaTeX Span Alignment, and Audit Badges."""

from __future__ import annotations

import unittest

from research_assistant.audit.report import (
    explain_verdict_steps,
    generate_seed_audit_markdown,
)
from research_assistant.judgement.evidence import assemble_evidence
from research_assistant.judgement.judge import (
    enforce_rubric,
    span_is_verbatim,
    verify_span_with_provenance,
)


def _make_verdict(
    span: str,
    *,
    judgement: str = "Supports",
    finding_assertion: str = "Resistance drops to zero at 42.5 K",
    scope_assertion: str = "pressurized bilayer nickelate crystals",
    confidence: str = "High",
) -> dict:
    return {
        "slots": {
            "finding": {"assertion": finding_assertion, "verdict": "Supports"},
            "scope": {"assertion": scope_assertion, "verdict": "Supports"},
            "strength": {"assertion": "direct measurement", "verdict": "Supports"},
        },
        "judgement": judgement,
        "evidence_sufficiency": "sufficient",
        "confidence": confidence,
        "supporting_span": span,
        "reason": "The figure readout and caption report the zero-resistance transition at 42.5 K.",
    }


class TestDualProvenanceJudgeAndBadges(unittest.TestCase):
    def setUp(self) -> None:
        self.hits = [
            {
                "chunk_index": 4,
                "text": "Transport characterization of pressurized bilayer nickelate crystals under hydrostatic load.",
                "metadata": {
                    "document": "nickelate_2025.pdf",
                    "type": "caption",
                    "stored_form": "caption",
                    "figure_label": "Figure 2",
                    "vlm_readout": (
                        "Multi-panel line plot [a]: Zero-resistance onset occurs at T_c = 42.5 K under 14.2 GPa; "
                        "[b]: Upper critical field extrapolates to B_c2(0) = 31.8 T."
                    ),
                },
                "context_before": "We next examine high-pressure electrical transport across three single-crystal samples.",
                "context_after": "",
            }
        ]
        self.evidence = assemble_evidence(self.hits, max_chars=6000)

    def test_assemble_evidence_keeps_author_caption_and_vlm_readout_distinct(self) -> None:
        self.assertIn("[Author Caption — Figure 2]: Transport characterization", self.evidence)
        self.assertIn("[VLM Visual Readout — Figure 2]: Multi-panel line plot", self.evidence)

    def test_author_prose_or_caption_span_tagged_as_author_verbatim(self) -> None:
        verified, prov = verify_span_with_provenance(
            "Transport characterization of pressurized bilayer nickelate crystals under hydrostatic load.",
            self.evidence,
        )
        self.assertTrue(verified)
        self.assertEqual(prov, "author_verbatim")

        enforced = enforce_rubric(
            _make_verdict("Transport characterization of pressurized bilayer nickelate crystals under hydrostatic load."),
            self.evidence,
        )
        self.assertEqual(enforced["judgement"], "Supports")
        self.assertTrue(enforced["span_verified"])
        self.assertEqual(enforced["evidence_provenance"], "author_verbatim")

    def test_vlm_visual_readout_span_verifies_and_tags_figure_vlm_provenance(self) -> None:
        vlm_span = "Zero-resistance onset occurs at T_c = 42.5 K under 14.2 GPa"
        verified, prov = verify_span_with_provenance(vlm_span, self.evidence)
        self.assertTrue(verified)
        self.assertEqual(prov, "figure_vlm")

        enforced = enforce_rubric(_make_verdict(vlm_span), self.evidence)
        self.assertEqual(enforced["judgement"], "Supports")
        self.assertTrue(enforced["span_verified"])
        self.assertEqual(enforced["evidence_provenance"], "figure_vlm")
        self.assertEqual(enforced["confidence"], "High")

    def test_vlm_numeric_distortion_is_rejected_and_demoted_to_unclear(self) -> None:
        wrong_number_span = "Zero-resistance onset occurs at T_c = 48.0 K under 14.2 GPa"
        verified, prov = verify_span_with_provenance(wrong_number_span, self.evidence)
        self.assertFalse(verified)
        self.assertIsNone(prov)

        enforced = enforce_rubric(_make_verdict(wrong_number_span), self.evidence)
        self.assertFalse(enforced["span_verified"])
        self.assertIsNone(enforced["evidence_provenance"])
        self.assertEqual(enforced["judgement"], "Unclear / insufficient evidence")
        self.assertEqual(enforced["confidence"], "Medium")

    def test_audit_report_renders_figure_derived_vlm_badge_and_step_label(self) -> None:
        vlm_item = {
            "outcome": "judged",
            "judgement": "Supports",
            "confidence": "High",
            "evidence_sufficiency": "sufficient",
            "span_verified": True,
            "evidence_provenance": "figure_vlm",
            "supporting_span": "Zero-resistance onset occurs at T_c = 42.5 K under 14.2 GPa",
            "sentence": "Superconductivity emerges at 42.5 K under 14.2 GPa [1].",
            "claim": "Superconductivity emerges at 42.5 K under 14.2 GPa.",
            "reason": "Panel [a] of Figure 2 shows zero-resistance onset at 42.5 K.",
            "evidence_hits": 1,
            "evidence_sections": ["caption"],
            "evidence_pages": [3],
            "slots": {
                "finding": {"assertion": "zero resistance at 42.5 K", "verdict": "Supports"},
                "scope": {"assertion": "14.2 GPa pressure", "verdict": "Supports"},
                "strength": {"assertion": "measured", "verdict": "Supports"},
            },
            "ref": {"index": 1, "title": "Pressurized Nickelate Transport", "authors": ["Chen, L."], "year": 2025},
        }
        steps = explain_verdict_steps(vlm_item)
        step_labels = [lbl for lbl, _ in steps]
        self.assertIn("Figure-derived (VLM) visual readout", step_labels)
        self.assertNotIn("Verbatim in the cited paper", step_labels)

        md = generate_seed_audit_markdown(
            {
                "seed_name": "test_seed.pdf",
                "model": "test-judge",
                "totals": {"total": 1, "downloaded": 1, "Supports": 1},
                "results": [vlm_item],
            }
        )
        self.assertIn("Figure-derived (VLM)", md)


class TestLatexAndTableBoundedSpanAlignment(unittest.TestCase):
    def test_latex_macro_and_unicode_math_equivalence(self) -> None:
        latex_evidence = (
            r"The photoconductivity shift satisfies $$ \Delta \sigma_{\mathrm{ph}} = -0.52\,\mathrm{eV} $$ "
            r"with relaxation rate $\tau^{-1} = 10^{-5}\,\mathrm{s}^{-1}$."
        )
        self.assertTrue(span_is_verbatim("Δσ_ph = -0.52 eV", latex_evidence))
        self.assertTrue(span_is_verbatim(r"\Delta\sigma_{ph} = -0.52 eV", latex_evidence))
        self.assertTrue(span_is_verbatim("τ^-1 = 10^-5 s^-1", latex_evidence))

        # Sign inversions MUST still fail strictly
        self.assertFalse(span_is_verbatim("Δσ_ph = 0.52 eV", latex_evidence))
        self.assertFalse(span_is_verbatim("τ^-1 = 10^5 s^-1", latex_evidence))

    def test_markdown_table_row_alignment_preserves_strict_numeric_fidelity(self) -> None:
        table_evidence = (
            "| Cohort | Patients N | Hazard Ratio | 95% CI | p-value |\n"
            "| :--- | :--- | :--- | :--- | :--- |\n"
            "| Treatment Arm A | 240 | 0.62 | 0.48 to 0.81 | 0.0003 |\n"
        )
        self.assertTrue(
            span_is_verbatim("Treatment Arm A: 240, 0.62 (0.48 to 0.81), 0.0003", table_evidence)
        )
        # Altered hazard ratio 0.65 instead of 0.62 must fail
        self.assertFalse(
            span_is_verbatim("Treatment Arm A: 240, 0.65 (0.48 to 0.81), 0.0003", table_evidence)
        )


if __name__ == "__main__":
    unittest.main()
