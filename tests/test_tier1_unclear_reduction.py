"""Unit tests for Tier 1 Unclear-rate reduction upgrades:
1. Clean intra-document search_query (no cited author/year/title front-matter poisoning).
2. Hierarchical section-kind inheritance across numbered & nested subsections.
3. Runtime Figure/Table chunk cross-linking rescue.
4. Section-wide Pass-3 evidence escalation for long papers.
"""

from __future__ import annotations

import unittest

from research_assistant.audit import resolver
from research_assistant.judgement import evidence
from research_assistant.shared.extract import SectionHierarchyTracker
from research_assistant.shared.tex_corpus import parse_markdown_or_text_document, parse_tex_document


class TestTier1UnclearReduction(unittest.TestCase):
    def test_intra_doc_query_strips_cited_author_year_and_title_poison(self):
        ref = {
            "title": "Charge Transport in Layered Perovskite Thin Films",
            "authors": ["Alice Smith", "Bob Jones"],
            "year": 2022,
        }
        raw_q = "Alice Smith 2022 Charge Transport in Layered Perovskite Thin Films: reduces carrier mobility by 40% above 600 K"
        sq = resolver.strip_intra_doc_biblio_noise(raw_q, ref)
        self.assertEqual(sq, "reduces carrier mobility by 40% above 600 K")
        self.assertNotIn("Smith", sq)
        self.assertNotIn("2022", sq)
        self.assertNotIn("Charge Transport", sq)

        # LLM query that echoed author + year strips author and year while keeping technical concepts
        llm_q = "Smith et al. 2022 layered perovskite carrier mobility 600 K annealing"
        cleaned_llm = resolver.strip_intra_doc_biblio_noise(llm_q, ref)
        self.assertNotIn("Smith", cleaned_llm)
        self.assertNotIn("2022", cleaned_llm)
        self.assertIn("carrier mobility 600 K annealing", cleaned_llm)

        # Pronoun-heavy claim retains title topic nouns while still stripping author and year
        pronoun_q = "Alice Smith 2022 Charge Transport in Layered Perovskite Thin Films: However, this method degrades rapidly."
        cleaned_p = resolver.strip_intra_doc_biblio_noise(pronoun_q, ref)
        self.assertNotIn("Smith", cleaned_p)
        self.assertNotIn("2022", cleaned_p)
        self.assertIn("Layered Perovskite", cleaned_p)

    def test_section_hierarchy_tracker_inherits_parent_methods_and_results(self):
        tracker = SectionHierarchyTracker()
        self.assertEqual(tracker.resolve("1. Introduction")[0], "introduction")
        self.assertEqual(tracker.resolve("2. Methods")[0], "methods")
        self.assertEqual(tracker.resolve("2.1 Patient Cohort and Dosing")[0], "methods")
        self.assertEqual(tracker.resolve("2.2.1 Cox Proportional Hazards Model")[0], "methods")
        self.assertEqual(tracker.resolve("3. Results")[0], "results")
        self.assertEqual(tracker.resolve("3.1 Progression-Free Survival")[0], "results")
        self.assertEqual(tracker.resolve("Appendix A. Supplementary Proofs")[0], "other")
        self.assertEqual(tracker.resolve("A.1 Additional Notes")[0], "other")

    def test_tex_and_markdown_subsections_inherit_parent_section_kind(self):
        tex_src = r"""
        \title{Clinical Trial Study}
        \begin{document}
        \section{Methods}
        Primary protocol text.
        \subsection{Biomarker Assay Calibration}
        Detailed ELISA calibration steps.
        \section{Results}
        Overall response rate summary.
        \subsection{Subgroup Hazard Ratios}
        Subgroup outcomes by age and PD-L1 status.
        \end{document}
        """
        tex_doc = parse_tex_document(tex_src, key="trial.tex")
        sec_map = {s.heading: s.kind for s in tex_doc.sections}
        self.assertEqual(sec_map["Biomarker Assay Calibration"], "methods")
        self.assertEqual(sec_map["Subgroup Hazard Ratios"], "results")

        md_src = (
            "# Benchmark Study\n\n"
            "## Experiments\n\nMain benchmark overview.\n\n"
            "### LayerNorm Ablation\n\nRemoving RMSNorm degraded perplexity by 18%.\n"
        )
        md_doc = parse_markdown_or_text_document(md_src, key="bench.md", source_format="md")
        md_map = {s.heading: s.kind for s in md_doc.sections}
        self.assertEqual(md_map["LayerNorm Ablation"], "results")

    def test_supplement_referenced_artifacts_injects_mentioned_table_chunk(self):
        texts = [
            "Abstract overview of the trial.",
            "As detailed in Table 2, median survival reached 18.4 months.",
            "Unrelated discussion paragraph.",
            "Table 2: Subgroup survival outcomes\n\n| Arm | Median OS |\n| --- | --- |\n| Drug | 18.4 mo |",
        ]
        metadatas = [
            {"document": "doc1", "seq": 0, "section": "abstract", "stored_form": "text_chunk"},
            {"document": "doc1", "seq": 1, "section": "results", "section_raw": "3. Results", "stored_form": "text_chunk"},
            {"document": "doc1", "seq": 2, "section": "discussion", "stored_form": "text_chunk"},
            {"document": "doc1", "seq": 3, "section": "caption", "stored_form": "caption", "figure_label": "Table 2"},
        ]
        hits = [{"chunk_index": 1, "text": texts[1], "metadata": metadatas[1]}]
        rescued = evidence.supplement_referenced_artifacts(
            hits,
            claim_text="Median overall survival reached 18.4 months.",
            doc_name="doc1",
            collection=None,
            texts=texts,
            metadatas=metadatas,
        )
        self.assertEqual(len(rescued), 2)
        self.assertIn("18.4 mo", rescued[1]["text"])

    def test_load_best_section_evidence_assembles_full_body_section_and_referenced_table(self):
        texts = [
            "Introduction framing text.",
            "First part of subsection 3.2 introducing the cohort.",
            "Second part of subsection 3.2 pointing to Table 1.",
            "Third part of subsection 3.2 reporting hazard ratio 0.62.",
            "Table 1: Hazard ratios\n\n| Cohort | HR |\n| --- | --- |\n| Overall | 0.62 |",
        ]
        metadatas = [
            {"document": "doc2", "seq": 0, "section": "introduction", "section_raw": "1. Intro", "stored_form": "text_chunk"},
            {"document": "doc2", "seq": 1, "section": "results", "section_raw": "3.2 Efficacy", "stored_form": "text_chunk", "page": 4},
            {"document": "doc2", "seq": 2, "section": "results", "section_raw": "3.2 Efficacy", "stored_form": "text_chunk", "page": 4},
            {"document": "doc2", "seq": 3, "section": "results", "section_raw": "3.2 Efficacy", "stored_form": "text_chunk", "page": 5},
            {"document": "doc2", "seq": 4, "section": "caption", "stored_form": "caption", "figure_label": "Table 1", "page": 5},
        ]
        seed_hits = [{"chunk_index": 1, "text": texts[1], "metadata": metadatas[1]}]
        sec_ev = evidence.load_best_section_evidence(
            "doc2",
            seed_hits,
            collection=None,
            texts=texts,
            metadatas=metadatas,
            claim_text="Hazard ratio was 0.62.",
        )
        self.assertIsNotNone(sec_ev)
        self.assertIn("hazard ratio 0.62", sec_ev["evidence"])
        self.assertIn("Table 1: Hazard ratios", sec_ev["evidence"])
        self.assertNotIn("Introduction framing text", sec_ev["evidence"])


if __name__ == "__main__":
    unittest.main()
