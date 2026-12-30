"""Hermetic unit tests for scripts/evaluate_rag.py and committed RAG benchmark cases."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from research_assistant.eval.citer_gold import CASES_DIR
from research_assistant.judgement.evalset import DEFAULT_CASE_FILES, load_cases, split_held_out
from research_assistant.judgement.judge import PROMPT_TEMPLATE
from scripts import evaluate_rag as er


class _FakeTableAdapter:
    """In-memory stub mimicking LanceTableAdapter's neighbour, linked-seq, and chunk-lookup hooks."""

    is_lancedb = True

    def __init__(self, chunks: dict[tuple[str, int], tuple[str, dict]]) -> None:
        self._chunks = chunks

    def get_neighbours(
        self,
        document: str,
        stored_form: str,
        seq: int,
        window: int = 1,
        exclude_types=None,
        figure_id: str | None = None,
    ) -> tuple[str, str]:
        if stored_form in ("caption", "table", "formula", "footnote") and not figure_id:
            return "", ""
        before = []
        after = []
        for d in range(1, window + 1):
            b = self._chunks.get((document, seq - d))
            if b and b[1].get("stored_form", "text_chunk") == stored_form:
                before.insert(0, b[0])
            a = self._chunks.get((document, seq + d))
            if a and a[1].get("stored_form", "text_chunk") == stored_form:
                after.append(a[0])
        return "\n".join(before), "\n".join(after)

    def get_linked_chunks(
        self,
        document: str,
        linked_seqs_csv: str,
        exclude_types=None,
        max_links: int = 2,
    ) -> list[tuple[int, str, dict]]:
        out = []
        for tok in str(linked_seqs_csv).split(","):
            ts = tok.strip()
            if ts.isdigit():
                s_val = int(ts)
                item = self._chunks.get((document, s_val))
                if item:
                    out.append((s_val, item[0], item[1]))
            if len(out) >= max_links:
                break
        return out

    def find_document_chunks(self, document: str, exclude_types=None):
        rows = [
            (seq, txt, meta)
            for (doc, seq), (txt, meta) in sorted(self._chunks.items())
            if doc == document
        ]
        return rows

    def find_chunk_by_seq(self, document: str, seq: int, exclude_types=None):
        item = self._chunks.get((document, seq))
        if not item:
            return None
        return seq, item[0], item[1]


class TestEvaluateRagHarness(unittest.TestCase):
    def test_held_out_judge_split_never_scores_in_prompt_examples(self):
        held, refused = split_held_out(load_cases(DEFAULT_CASE_FILES), PROMPT_TEMPLATE)
        in_prompt = [c for c in refused if c.get("source") == "prompt_example"]
        leaked = [c for c in refused if c.get("source") != "prompt_example"]
        scored = [c for c in held if c.get("source") != "prompt_example"]

        self.assertGreaterEqual(len(in_prompt), 6)
        self.assertEqual(leaked, [])
        self.assertGreaterEqual(len(scored), 70)
        self.assertTrue(all(c.get("source") != "prompt_example" for c in scored))

    def test_real_delivered_context_credits_linked_seqs_table_chunks(self):
        chunks = {
            ("p1.pdf", 4): (
                "As summarized in Table 2, the device achieves high specific capacitance.",
                {"document": "p1.pdf", "stored_form": "text_chunk", "section": "results", "seq": 4, "linked_seqs": "95"},
            ),
            ("p1.pdf", 95): (
                "| Electrode | Electrolyte | Specific Capacitance |\n| MnFe2O4@PANI | 1M H2SO4 | 623 F/g |",
                {"document": "p1.pdf", "stored_form": "caption", "section": "caption", "seq": 95, "figure_label": "Table 2"},
            ),
        }
        adapter = _FakeTableAdapter(chunks)
        hits = [
            {
                "chunk_index": 4,
                "text": chunks[("p1.pdf", 4)][0],
                "metadata": chunks[("p1.pdf", 4)][1],
                "rrf_score": 0.031,
            }
        ]
        # Strict gold is the detached Table 2 chunk at seq=95; prose chunk seq=4 carries linked_seqs="95"
        gold_strict = {"p1.pdf::95"}
        graded = {"p1.pdf::95": 2.0}
        res = er.score_real_delivered_context(
            hits,
            claim_query="MnFe2O4@PANI reaches 623 F/g in 1M H2SO4 in Table 2",
            table_adapter=adapter,
            gold_strict=gold_strict,
            graded_window=graded,
            gold_norm_snippets=["mnfe2o4 pani 1m h2so4 623 f g"],
            ks=(1, 3, 5),
            scoped=True,
        )
        self.assertEqual(res["mrr"], 1.0)
        self.assertEqual(res["at_k"]["1"]["hit_rate"], 1.0)
        self.assertEqual(res["at_k"]["1"]["recall"], 1.0)

    def test_evaluate_synthesis_rag_with_mocked_models(self):
        fake_cases = [
            {
                "id": "syn_test_1",
                "domain": "materials_and_chemistry",
                "query": "How do graph neural networks discover stable inorganic crystals?",
                "target_documents": ["gnome.pdf", "alab.pdf"],
            }
        ]
        fake_shortlist = [
            {"document": "gnome.pdf", "citation": "GNoME 2023", "summary": "Stable crystals."},
            {"document": "other.pdf", "citation": "Other 2022", "summary": "Unrelated."},
        ]
        fake_answer = {
            "suggestion": (
                "Graph neural networks identified 2.2 million stable inorganic crystal structures [P1]. "
                "Active learning improved convex-hull hit rates substantially [P1]."
            ),
            "citations": ["GNoME 2023"],
            "passages": [
                {"key": "P1", "text": "GNoME identified 2.2 million stable inorganic crystal structures via active learning.", "metadata": {"document": "gnome.pdf"}}
            ],
            "selected": [{"key": "P1", "document": "gnome.pdf", "citation": "GNoME 2023", "summary": "Stable crystals."}],
            "keys": {"P1": "GNoME 2023"},
            "unverified_citations": [],
            "irrelevant_cited": [],
            "timings": {"gate": 0.4, "map": 1.1, "reduce": 0.8, "total": 2.3},
        }
        fake_verdict = {
            "judgement": "Supports",
            "span_verified": True,
            "supporting_span": "identified 2.2 million stable inorganic crystal structures",
            "judge_model": "mock-auditor",
        }
        with patch("research_assistant.shared.retrieve.shortlist_documents", return_value=fake_shortlist), \
             patch("research_assistant.shared.retrieve.research_answer", return_value=fake_answer), \
             patch("research_assistant.judgement.judge.judge", return_value=fake_verdict):
            summary = er.evaluate_synthesis_rag(
                fake_cases,
                all_docs={"gnome.pdf", "alab.pdf", "other.pdf"},
                gen_model="mock-gen",
                gen_backend="vertex",
                audit_model="mock-auditor",
                audit_backend="openai",
                max_claims_per_answer=2,
            )
        self.assertEqual(summary["n_cases"], 1)
        self.assertEqual(summary["shortlist_target_hit_rate"], 1.0)
        self.assertEqual(summary["cited_target_hit_rate"], 1.0)
        self.assertEqual(summary["key_validity_rate"], 1.0)
        self.assertEqual(summary["claim_faithfulness"]["faithful_rate"], 1.0)

    def test_committed_benchmark_jsonl_schemas(self):
        for fname, required_keys in (
            ("doc_retrieval_expanded.jsonl", ("id", "seed", "kind", "domain", "sentence", "author_documents")),
            ("passage_verified_v5.jsonl", ("id", "domain", "claim", "expected_judgement", "supporting_span", "document", "evidence_modality")),
            ("synthesis_rag_cases.jsonl", ("id", "domain", "query", "target_documents")),
            ("chat_multiturn_cases.jsonl", ("id", "domain", "target_documents", "turns")),
        ):
            fpath = os.path.join(str(CASES_DIR), fname)
            self.assertTrue(os.path.isfile(fpath), f"Missing benchmark file {fpath}")
            with open(fpath, encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            self.assertGreater(len(rows), 0, f"Empty benchmark file {fpath}")
            seen_ids = set()
            for row in rows:
                for rk in required_keys:
                    self.assertIn(rk, row, f"{fname} row {row.get('id')} missing {rk}")
                self.assertNotIn(row["id"], seen_ids, f"Duplicate id {row['id']} in {fname}")
                seen_ids.add(row["id"])


if __name__ == "__main__":
    unittest.main()
