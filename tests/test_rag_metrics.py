"""Unit tests for traditional IR and RAG evaluation metrics."""

from __future__ import annotations

import unittest

from research_assistant.eval.rag_metrics import (
    aggregate_chat_scores,
    aggregate_claim_faithfulness,
    aggregate_query_scores,
    aggregate_synthesis_scores,
    average_precision_at_k,
    bootstrap_ci,
    compare_rag_reports,
    dedupe_ranked,
    extract_keyed_claim_sentences,
    f1_at_k,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    render_rag_report,
    score_single_query,
    summarize_audit_rag_triad,
    summarize_stratified_audits,
)


class TestRagMetrics(unittest.TestCase):
    def test_dedupe_ranked_preserves_first_occurrence(self):
        self.assertEqual(
            dedupe_ranked(["doc_a", "doc_b", "doc_a", "", None, "doc_c", "doc_b"]),
            ["doc_a", "doc_b", "doc_c"],
        )

    def test_core_ir_metrics_exact_values(self):
        ranked = ["d1", "d2", "d3", "d4", "d5"]
        gold = {"d2", "d4"}

        self.assertEqual(hit_rate_at_k(ranked, gold, 1), 0.0)
        self.assertEqual(hit_rate_at_k(ranked, gold, 2), 1.0)
        self.assertAlmostEqual(recall_at_k(ranked, gold, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(ranked, gold, 4), 1.0)
        self.assertAlmostEqual(precision_at_k(ranked, gold, 4), 0.5)
        self.assertAlmostEqual(f1_at_k(ranked, gold, 4), 2.0 * 0.5 * 1.0 / 1.5)
        self.assertAlmostEqual(reciprocal_rank(ranked, gold, k=1), 0.0)
        self.assertAlmostEqual(reciprocal_rank(ranked, gold, k=5), 0.5)
        # Hits at ranks 2 (1/2) and 4 (2/4): AP@5 = (0.5 + 0.5) / 2 = 0.5
        self.assertAlmostEqual(average_precision_at_k(ranked, gold, 5), 0.5)

    def test_graded_ndcg_rewards_exact_over_adjacent_chunk(self):
        graded = {"p.pdf::10": 2.0, "p.pdf::9": 1.0, "p.pdf::11": 1.0}
        ideal_rank = ["p.pdf::10", "p.pdf::9", "p.pdf::11"]
        suboptimal_rank = ["p.pdf::9", "p.pdf::40", "p.pdf::10"]

        self.assertAlmostEqual(ndcg_at_k(ideal_rank, graded, 3), 1.0)
        sub_ndcg = ndcg_at_k(suboptimal_rank, graded, 3)
        self.assertGreater(sub_ndcg, 0.0)
        self.assertLess(sub_ndcg, 1.0)

    def test_aggregate_and_bootstrap_ci(self):
        q1 = score_single_query(["a", "b", "c", "d", "e"], {"a"}, ks=(1, 5, 10))
        q2 = score_single_query(["x", "b", "c", "d", "e"], {"b"}, ks=(1, 5, 10))
        records = [
            {"id": "q1", "case": {"section": "results"}, "latency_ms": 10.0, "metrics": q1},
            {"id": "q2", "case": {"section": "introduction"}, "latency_ms": 30.0, "metrics": q2},
        ]
        agg = aggregate_query_scores(
            records,
            ks=(1, 5, 10),
            slice_extractors={"by_section": lambda r: [r["case"]["section"]]},
            n_boot=200,
        )
        self.assertEqual(agg["n_queries"], 2)
        self.assertAlmostEqual(agg["mrr"], 0.75)
        self.assertAlmostEqual(agg["at_k"]["1"]["hit_rate"], 0.5)
        self.assertAlmostEqual(agg["at_k"]["5"]["recall"], 1.0)
        self.assertEqual(agg["latency"]["p50_ms"], 20.0)
        self.assertIn("results", agg["slices"]["by_section"])

        ci = bootstrap_ci([0.0, 0.5, 1.0], n_boot=200, seed=7)
        self.assertLessEqual(ci["ci_low"], ci["mean"])
        self.assertGreaterEqual(ci["ci_high"], ci["mean"])

    def test_summarize_audit_rag_triad_and_render(self):
        sample_audit = {
            "model": "test-model",
            "results": [
                {
                    "downloaded": True,
                    "outcome": "judged",
                    "evidence_hits": 4,
                    "evidence_sections": ["introduction", "results"],
                    "judgement": "Supports",
                    "reliability": "HIGH",
                    "supporting_span": "Exact verbatim evidence sentence.",
                    "span_verified": True,
                    "span_cites_others": False,
                    "rubric_violations": [],
                    "rubric_mismatch": False,
                },
                {
                    "downloaded": True,
                    "outcome": "judged",
                    "evidence_hits": 2,
                    "evidence_sections": ["introduction"],
                    "judgement": "Unclear / insufficient evidence",
                    "reliability": "UNRESOLVED",
                    "supporting_span": "",
                    "span_verified": None,
                    "span_cites_others": False,
                    "rubric_violations": [],
                    "rubric_mismatch": False,
                },
            ],
        }
        triad = summarize_audit_rag_triad([sample_audit])
        self.assertEqual(triad["n_audits"], 1)
        self.assertEqual(triad["judged"], 2)
        self.assertAlmostEqual(triad["context_retrieval_coverage"], 1.0)
        self.assertAlmostEqual(triad["body_section_grounding_rate"], 0.5)
        self.assertAlmostEqual(triad["context_sufficiency_rate"], 0.5)
        self.assertAlmostEqual(triad["verbatim_quote_faithfulness"], 1.0)
        self.assertAlmostEqual(triad["rubric_compliance_rate"], 1.0)

        payload = {
            "generated": "2026-12-09T17:50:00Z",
            "corpus": {"table": "physics_papers_v3", "total_chunks": 100, "unique_documents": 10, "summary_count": 10},
            "open_corpus_document_retrieval": {"n_cases": 1, "raw_query": {"fts": {"n_queries": 1, "mrr": 1.0, "at_k": {"1": {"hit_rate": 1.0}, "5": {"hit_rate": 1.0, "recall": 1.0, "precision": 0.2, "ndcg": 1.0, "map": 1.0}, "10": {"recall": 1.0, "ndcg": 1.0}}, "latency": {"p50_ms": 2.5}}}},
            "rag_grounding_and_faithfulness": triad,
        }
        md = render_rag_report(payload)
        self.assertIn("Marvin RAG Pipeline", md)
        self.assertIn("`fts`", md)
        diff = compare_rag_reports(payload, payload)
        self.assertIn("`fts`: MRR 1.000 -> 1.000", diff)

    def test_stratified_audits_split_v3_and_v5_and_26b(self):
        v3_aud = {
            "generated": "2026-12-03T01:06:17",
            "model": "google/gemma-4-26b-a4b-it-maas",
            "results": [
                {
                    "downloaded": True,
                    "outcome": "judged",
                    "evidence_hits": 2,
                    "evidence_sections": ["introduction"],
                    "judgement": "Unclear / insufficient evidence",
                    "reliability": "UNRESOLVED",
                    "supporting_span": "",
                    "span_verified": None,
                    "span_cites_others": False,
                }
            ],
        }
        v5_aud = {
            "generated": "2026-12-19T11:56:50",
            "model": "google/gemma-4-26b-a4b-it-maas",
            "results": [
                {
                    "downloaded": True,
                    "outcome": "judged",
                    "evidence_hits": 3,
                    "evidence_sections": ["results", "caption"],
                    "judgement": "Supports",
                    "reliability": "HIGH",
                    "supporting_span": "Verified table value 623 F/g.",
                    "span_verified": True,
                    "span_cites_others": False,
                }
            ],
        }
        strat = summarize_stratified_audits([v3_aud, v5_aud])
        self.assertEqual(strat["index_v3_production_26b"]["intro_only_retrieval_rate"], 1.0)
        self.assertEqual(strat["index_v5_production_26b"]["artifact_grounding_rate"], 1.0)
        self.assertEqual(strat["index_v5_production_26b"]["context_sufficiency_rate"], 1.0)

    def test_triad_disaggregates_full_text_from_abstract_only(self):
        mixed_aud = {
            "generated": "2026-12-20T10:00:00",
            "model": "test-judge",
            "results": [
                {
                    "downloaded": True,
                    "outcome": "judged",
                    "evidence_tier": "full_text",
                    "evidence_hits": 4,
                    "evidence_sections": ["results", "methods"],
                    "judgement": "Supports",
                    "reliability": "HIGH",
                    "supporting_span": "Measured mobility 120 cm2/Vs.",
                    "span_verified": True,
                },
                {
                    "downloaded": True,
                    "outcome": "judged",
                    "evidence_tier": "abstract_only",
                    "evidence_hits": 1,
                    "evidence_sections": ["abstract"],
                    "judgement": "Unclear / insufficient evidence",
                    "reliability": "UNRESOLVED",
                    "supporting_span": "",
                    "span_verified": None,
                },
            ],
        }
        triad = summarize_audit_rag_triad([mixed_aud])
        self.assertEqual(triad["full_text_downloaded"], 1)
        self.assertEqual(triad["abstract_only_downloaded"], 1)
        self.assertAlmostEqual(triad["intro_only_retrieval_rate"], 0.5)
        self.assertAlmostEqual(triad["full_text_intro_only_rate"], 0.0)
        self.assertAlmostEqual(triad["full_text_body_grounding_rate"], 1.0)
        self.assertAlmostEqual(triad["full_text_context_sufficiency_rate"], 1.0)
        self.assertAlmostEqual(triad["abstract_only_context_sufficiency_rate"], 0.0)

    def test_extract_keyed_claims_and_generative_aggregators(self):
        syn_text = (
            "Graph neural networks discovered 2.2 million stable crystals [P1, P2]. "
            "Autonomous furnaces synthesized 41 target powders [P2]. "
            "Hallucinated reference claim [P9].\n\n"
            "### Suggested Next Questions\n"
            "- How do kinetic barriers affect synthesis yield?"
        )
        decomp = extract_keyed_claim_sentences(syn_text, key_prefix="P", valid_keys={"P1", "P2"})
        self.assertEqual(decomp["total_factual_sentences"], 3)
        self.assertEqual(decomp["attributed_sentences"], 3)
        self.assertEqual(decomp["valid_used_keys"], ["P1", "P2"])
        self.assertEqual(decomp["invalid_used_keys"], ["P9"])
        self.assertAlmostEqual(decomp["key_validity_rate"], 2.0 / 3.0)

        verdicts = [
            {"judgement": "Supports", "span_verified": True},
            {"judgement": "Partially supports", "span_verified": True},
            {"judgement": "Does not support", "span_verified": False},
        ]
        cf = aggregate_claim_faithfulness(verdicts)
        self.assertEqual(cf["n_claims_audited"], 3)
        self.assertAlmostEqual(cf["faithful_rate"], 2.0 / 3.0)
        self.assertAlmostEqual(cf["unsupported_rate"], 1.0 / 3.0)

        syn_summary = aggregate_synthesis_scores([
            {
                "id": "syn_1",
                "case": {"domain": "materials_and_chemistry"},
                "shortlist_target_hit": 1.0,
                "shortlist_target_recall": 0.5,
                "post_gate_target_hit": 1.0,
                "post_gate_target_recall": 0.5,
                "gate_target_survival": 1.0,
                "gate_keep_ratio": 0.75,
                "cited_target_hit": 1.0,
                "cited_target_recall": 0.5,
                "key_validity_rate": 1.0,
                "unverified_key_count": 0,
                "irrelevant_cited_count": 0,
                "attribution_density": 0.8,
                "n_papers_cited": 4,
                "gate_ms": 500.0,
                "map_ms": 1200.0,
                "reduce_ms": 900.0,
                "total_ms": 2600.0,
                "claim_verdicts": verdicts,
            }
        ])
        self.assertEqual(syn_summary["n_cases"], 1)
        self.assertEqual(syn_summary["zero_hallucinated_key_rate"], 1.0)
        self.assertAlmostEqual(syn_summary["claim_faithfulness"]["faithful_rate"], 2.0 / 3.0)

        chat_summary = aggregate_chat_scores([
            {
                "id": "chat_1",
                "case": {"domain": "ai_llms_and_cs"},
                "scenario_target_recall": 0.75,
                "turns": [
                    {
                        "turn_index": 1,
                        "was_rewritten": False,
                        "condensation_recovered": None,
                        "focus_retained": None,
                        "target_source_hit": 1.0,
                        "key_validity_rate": 1.0,
                        "warning_count": 0,
                        "budget_ok": True,
                        "attribution_density": 1.0,
                        "latency_ms": 1500.0,
                        "claim_verdicts": [{"judgement": "Supports", "span_verified": True}],
                    },
                    {
                        "turn_index": 2,
                        "was_rewritten": True,
                        "condensation_recovered": 1.0,
                        "focus_retained": 1.0,
                        "target_source_hit": 1.0,
                        "key_validity_rate": 1.0,
                        "warning_count": 0,
                        "budget_ok": True,
                        "attribution_density": 0.9,
                        "latency_ms": 1800.0,
                        "claim_verdicts": [{"judgement": "Supports", "span_verified": True}],
                    },
                ],
            }
        ])
        self.assertEqual(chat_summary["n_scenarios"], 1)
        self.assertEqual(chat_summary["n_turns"], 2)
        self.assertEqual(chat_summary["condensation_entity_recovery_rate"], 1.0)
        self.assertEqual(chat_summary["followup_focus_retention_rate"], 1.0)
        self.assertEqual(chat_summary["claim_faithfulness"]["faithful_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
