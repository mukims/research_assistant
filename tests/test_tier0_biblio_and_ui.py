"""Unit tests for Tier 0 Citation Auditor & Docling formula-cache upgrades."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research_assistant.audit import biblio_check
from research_assistant.judgement.policy import evaluate_reliability
from research_assistant.judgement.source_assessor import SourceGrade, assess_source
from research_assistant.shared import docling_extract, seed_audit
from research_assistant.ui import audit as ui_audit


class TestTier0BiblioRetractionsAndUI(unittest.TestCase):
    def test_crossref_update_to_retraction_is_detected_and_graded(self):
        cr_item = {
            "DOI": "10.1038/s41586-023-00001-x",
            "title": ["Room-temperature superconductivity in hydrides"],
            "author": [{"given": "R.", "family": "Dias"}],
            "issued": {"date-parts": [[2023]]},
            "container-title": ["Nature"],
            "update-to": [
                {
                    "type": "retraction",
                    "DOI": "10.1038/s41586-023-06774-2",
                    "label": "Retraction",
                }
            ],
        }
        parsed = biblio_check._parse_crossref_item(cr_item)
        self.assertTrue(parsed["is_retracted"])
        self.assertIn("10.1038/s41586-023-06774-2", parsed["retraction_detail"])

        ref = {
            "xml_id": "b1",
            "title": "Room-temperature superconductivity in hydrides",
            "authors": ["R. Dias"],
            "year": 2023,
            "venue": "Nature",
            "doi": "10.1038/s41586-023-00001-x",
        }
        with patch.object(biblio_check, "call_openalex_api", return_value=None), patch.object(
            biblio_check, "_lookup_crossref_doi", return_value=cr_item
        ):
            res = biblio_check.verify_bibliography_entries([ref], workers=1)

        self.assertEqual(res["summary"]["Retracted"], 1)
        self.assertEqual(res["entries"][0]["status"], "Retracted")
        self.assertTrue(res["entries"][0]["is_retracted"])

    def test_propagate_bibliography_retractions_downgrades_claim_reliability(self):
        results = [
            {
                "claim": "The hydride is superconducting at 294 K.",
                "outcome": "judged",
                "judgement": "Supports",
                "confidence": "High",
                "span_verified": True,
                "ref": {
                    "xml_id": "b1",
                    "title": "Room-temperature superconductivity in hydrides",
                    "doi": "10.1038/s41586-023-00001-x",
                    "venue": "Nature",
                },
                "metadata": {"venue": "Nature"},
            }
        ]
        bib_audit = {
            "entries": [
                {
                    "ref_id": "b1",
                    "title": "Room-temperature superconductivity in hydrides",
                    "doi": "10.1038/s41586-023-00001-x",
                    "status": "Retracted",
                    "is_retracted": True,
                    "retraction_detail": "Retraction (doi:10.1038/s41586-023-06774-2)",
                }
            ],
            "summary": {"total": 1, "Retracted": 1, "Correct": 0, "Minor inconsistency": 0, "Major inconsistency": 0, "Skipped": 0},
        }
        seed_audit._propagate_bibliography_retractions(results, bib_audit)
        src_eval = assess_source(metadata=results[0]["metadata"], ref_info=results[0]["ref"])
        self.assertEqual(src_eval["grade"], SourceGrade.RETRACTED_OR_FLAWED.value)
        rel = evaluate_reliability(
            relation=results[0]["judgement"],
            source_grade=src_eval["grade"],
            confidence=results[0]["confidence"],
            span_verified=results[0]["span_verified"],
        )
        self.assertEqual(rel["rating"], "LOW")
        self.assertEqual(rel["rating_label"], "Compromised Source")

    def test_summarize_bibliography_audit_formats_editorial_headline(self):
        bib_audit = {
            "summary": {
                "total": 4,
                "Retracted": 1,
                "Major inconsistency": 1,
                "Minor inconsistency": 0,
                "Correct": 2,
                "Skipped": 0,
            }
        }
        headline = ui_audit.summarize_bibliography_audit(bib_audit)
        self.assertIn("1 retracted", headline)
        self.assertIn("1 unverified or major mismatch", headline)
        self.assertIn("2 verified in Crossref/OpenAlex", headline)

    def test_doc_has_unenriched_formulas_detects_blank_formula_items(self):
        class FakeDoc:
            def __init__(self, items):
                self._items = items

            def iterate_items(self):
                return [(it, 1) for it in self._items]

        stale_doc = FakeDoc([
            SimpleNamespace(label="text", text="Consider the Hamiltonian"),
            SimpleNamespace(label="formula", text=""),
        ])
        self.assertTrue(docling_extract._doc_has_unenriched_formulas(stale_doc))

        enriched_doc = FakeDoc([
            SimpleNamespace(label="text", text="Consider the Hamiltonian"),
            SimpleNamespace(label="formula", text=r"H = \sum_{i} t c_i^\dagger c_{i+1}"),
        ])
        self.assertFalse(docling_extract._doc_has_unenriched_formulas(enriched_doc))

        no_formula_doc = FakeDoc([
            SimpleNamespace(label="text", text="Pure qualitative discussion."),
        ])
        self.assertFalse(docling_extract._doc_has_unenriched_formulas(no_formula_doc))


if __name__ == "__main__":
    unittest.main()
