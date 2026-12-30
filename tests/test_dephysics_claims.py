"""Unit tests verifying cross-disciplinary de-physicsing of claims, search tokens, and prompts."""

from __future__ import annotations

import unittest

from research_assistant import prompts
from research_assistant.agents import agent0_discoverer
from research_assistant.shared import claim_text, search


class TestDephysicsClaimsAndPrompts(unittest.TestCase):
    def test_prompts_are_domain_neutral(self):
        self.assertNotIn("specializing in physics", prompts.CITATION_SUGGESTION_SYSTEM)
        self.assertNotIn("You are a physicist", prompts.SYNTHESIS_SYSTEM)
        self.assertNotIn("overly generic physics", prompts.DISCOVERY_REFINE_QUERY_ITER2_USER)
        self.assertIn("senior researcher", prompts.SYNTHESIS_SYSTEM)

    def test_discoverer_fallback_never_injects_physics_for_non_physics_context(self):
        ctx = {
            "core_problem": "CAR-T cytokine release syndrome biomarkers",
            "primary_domain": None,
            "subtopics": [],
            "synonyms": [],
        }
        q = agent0_discoverer._fallback_query_iter2(ctx)
        self.assertNotIn("physics", q.lower())
        self.assertTrue(len(q) > 0)

        empty_q = agent0_discoverer._fallback_query_iter2({})
        self.assertNotIn("physics", empty_q.lower())

    def test_tech_token_extraction_covers_clinical_ml_and_policy_metrics(self):
        clinical = "Treatment at 50 mg/kg reduced IC50 to 12 nM (HR 0.64, 95% CI, p < 0.001)."
        terms = " ".join(search.extract_salient_claim_terms(clinical, max_terms=16))
        self.assertIn("50 mg/kg", terms)
        self.assertIn("IC50", terms)
        self.assertIn("12 nM", terms)

        ml_claim = "Quantization achieved 142 tok/s at 24 GB VRAM with AUROC 0.94 and 18 TFLOPs."
        ml_terms = " ".join(search.extract_salient_claim_terms(ml_claim, max_terms=16))
        self.assertIn("142 tok/s", ml_terms)
        self.assertIn("24 GB", ml_terms)
        self.assertIn("AUROC", ml_terms)

    def test_citation_role_skips_ml_and_bio_software_boilerplate_but_keeps_empirical_claims(self):
        # Routine ML/bio/stats software citations are skipped as non-claims
        self.assertEqual(
            claim_text.classify_citation_role(
                "Differential expression was analyzed using DESeq2 ⟦C0⟧.",
                "⟦C0⟧",
                {"title": "Moderated estimation of fold change and dispersion for RNA-seq data with DESeq2"},
            ),
            "software",
        )
        self.assertEqual(
            claim_text.classify_citation_role(
                "All models were trained in PyTorch ⟦C0⟧ on eight GPUs.",
                "⟦C0⟧",
                {"title": "PyTorch: An Imperative Style, High-Performance Deep Learning Library"},
            ),
            "software",
        )
        self.assertEqual(
            claim_text.classify_citation_role(
                "Statistical analyses were performed in SPSS ⟦C0⟧.",
                "⟦C0⟧",
                {"title": "IBM SPSS Statistics"},
            ),
            "software",
        )
        # Substantive empirical comparison claims remain evidential
        self.assertEqual(
            claim_text.classify_citation_role(
                "Pembrolizumab prolonged progression-free survival compared with chemotherapy ⟦C0⟧.",
                "⟦C0⟧",
                {"title": "Pembrolizumab versus Chemotherapy for PD-L1-Positive NSCLC"},
            ),
            "evidential",
        )


if __name__ == "__main__":
    unittest.main()
