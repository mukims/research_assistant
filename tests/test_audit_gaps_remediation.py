"""Regression tests for the three citation-audit gap fixes:
1. Citation-to-PDF identity verification (download, ingestion, manifest, resolver).
2. 'Ref. N' / 'For instance, Ref. N' pointer filtering and narrative claim rendering.
3. Wider full-text context for short papers (seed_audit, agent8_verifier, evidence.py).
"""

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from bs4 import BeautifulSoup

from research_assistant import config
from research_assistant.agents import agent2_fetcher, agent8_verifier
from research_assistant.audit.resolver import _load_downloaded_manifest, _match_downloaded_paper
from research_assistant.judgement.evidence import (
    assemble_evidence,
    effective_evidence_max_chars,
    load_short_paper_evidence,
)
from research_assistant.shared import claim_text as ct
from research_assistant.shared import ingestion
from research_assistant.shared.paper_header import PaperHeader
from research_assistant.shared.paper_index import PaperEntry, PaperIndex
from research_assistant.shared.pdf_metadata import verify_pdf_identity
from research_assistant.shared.seed_audit import (
    _judge_claim_entry,
    extract_seed_citation_claims,
)


class TestCitationToPdfIdentityCheck(unittest.TestCase):
    def test_rejects_wrong_paper_sharing_title_words_and_different_author(self):
        ref = {
            "title": "Electronic Transport in Mesoscopic Systems",
            "authors": ["S Datta"],
            "year": 1995,
            "doi": "10.1017/cbo9780511805776",
        }
        wrong_pdf = {
            "title": "Quasiclassical theory of electronic transport in mesoscopic systems: Luttinger liquids revisited",
            "first_authors": ["Eckern"],
            "dois": ["10.1017/cbo9780511805776"],  # poisoned legacy DOI from downloaded.json
            "arxiv_ids": ["cond-mat/0609538v2[cond-mat.mes-hall]"],
            "from_pdf_bytes": False,
        }
        ok, reason = verify_pdf_identity(ref, wrong_pdf)
        self.assertFalse(ok)
        self.assertIn("title_mismatch", reason)

    def test_rejects_wrong_paper_even_with_first_page_text(self):
        ref = {
            "title": "Electronic Transport in Mesoscopic Systems",
            "authors": ["S Datta"],
            "year": 1995,
        }
        wrong_pdf_live = {
            "title": "Quasiclassical theory of electronic transport in mesoscopic systems: Luttinger liquids revisited",
            "first_authors": [],
            "dois": [],
            "arxiv_ids": ["cond-mat/0609538"],
            "first_page_text": (
                "Quasiclassical theory of electronic transport in mesoscopic systems: "
                "Luttinger liquids revisited Ulrich Eckern and Cosima Schuster Abstract..."
            ),
            "from_pdf_bytes": True,
        }
        ok, reason = verify_pdf_identity(ref, wrong_pdf_live)
        self.assertFalse(ok, f"Expected rejection, got ({ok}, {reason})")

    def test_accepts_legitimate_renamed_preprint_with_accented_same_first_author(self):
        ref = {
            "title": "Band gap formation and Anderson localization in disordered photonic materials with structural correlations",
            "authors": ["L S Froufe-Perez", "M Engel", "J J Saenz", "F Scheffold"],
            "year": 2017,
            "doi": "10.1073/pnas.1705130114",
        }
        preprint_pdf = {
            "title": "Transport Phase Diagram and Anderson Localization in Hyperuniform Disordered Photonic Materials",
            "first_authors": ["Froufe-Pérez"],
            "dois": [],
            "arxiv_ids": ["1702.03883"],
            "from_pdf_bytes": False,
        }
        ok, reason = verify_pdf_identity(ref, preprint_pdf)
        self.assertTrue(ok, f"Expected renamed preprint to match, got ({ok}, {reason})")
        self.assertEqual(reason, "renamed_preprint_match")

    def test_rejects_different_paper_by_same_first_author(self):
        ref = {
            "title": "Local density fluctuations, hyperuniformity, and order metrics",
            "authors": ["S Torquato", "F H Stillinger"],
            "year": 2003,
        }
        other_paper_same_author = {
            "title": "Hyperuniform states of matter",
            "first_authors": ["Torquato"],
            "year": 2018,
            "from_pdf_bytes": False,
        }
        ok, _ = verify_pdf_identity(ref, other_paper_same_author)
        self.assertFalse(ok)

    def test_rejects_same_title_with_different_author(self):
        ref = {
            "title": "Quantum transport in disordered nanowires",
            "authors": ["A. Smith"],
            "year": 2020,
        }
        other = {
            "title": "Quantum transport in disordered nanowires",
            "first_authors": ["Zhang"],
            "from_pdf_bytes": False,
        }
        ok, reason = verify_pdf_identity(ref, other)
        self.assertFalse(ok)
        self.assertIn("author_mismatch", reason)

    def test_allows_missing_pdf_metadata_for_scanned_or_stub_pdfs(self):
        ref = {"title": "Electronic Transport in Mesoscopic Systems", "authors": ["S Datta"]}
        ok, reason = verify_pdf_identity(ref, {"title": None, "first_authors": [], "from_pdf_bytes": True})
        self.assertTrue(ok)
        self.assertEqual(reason, "no_pdf_metadata")

    def test_resolver_rejects_legacy_mismatched_pdf_in_manifest_and_paper_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            wrong_pdf_path = os.path.join(tmp, "title_a2addbed1ba36587.pdf")
            with open(wrong_pdf_path, "wb") as fh:
                fh.write(b"%PDF-1.4 stub")

            idx = PaperIndex(os.path.join(tmp, "paper_index.json"))
            idx.add(
                PaperEntry(
                    document="title_a2addbed1ba36587.pdf",
                    path=wrong_pdf_path,
                    title="Quasiclassical theory of electronic transport in mesoscopic systems: Luttinger liquids revisited",
                    first_authors=("Eckern",),
                    dois=("10.1017/cbo9780511805776",),
                    arxiv_ids=("cond-mat/0609538v2",),
                )
            )
            idx.save()

            dl_path = os.path.join(tmp, "downloaded.json")
            with open(dl_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "doi:10.1017/cbo9780511805776": {
                            "key": "doi:10.1017/cbo9780511805776",
                            "path": wrong_pdf_path,
                            "title": "Electronic Transport in Mesoscopic Systems",
                            "doi": "10.1017/cbo9780511805776",
                            "xml_id": "b43",
                            "cited_by": "seed.pdf",
                            "evidence_tier": "full_text",
                        }
                    },
                    fh,
                )

            manifest = _load_downloaded_manifest(dl_path, tmp)
            datta_ref = {
                "xml_id": "b43",
                "title": "Electronic Transport in Mesoscopic Systems",
                "authors": ["S Datta"],
                "year": 1995,
                "doi": "10.1017/cbo9780511805776",
            }
            self.assertIsNone(_match_downloaded_paper(datta_ref, "seed.pdf", manifest))

    def test_fetcher_discards_mismatched_downloaded_pdf_and_rejects_poisoned_corpus_hit(self):
        ref = {
            "title": "Electronic Transport in Mesoscopic Systems",
            "authors": ["S Datta"],
            "year": 1995,
            "doi": "10.1017/cbo9780511805776",
        }
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "bad.pdf")
            with open(dest, "wb") as fh:
                fh.write(b"%PDF-1.4 " + b"x" * 300)

            fake_ident = {
                "title": "Quasiclassical theory of electronic transport in mesoscopic systems: Luttinger liquids revisited",
                "first_authors": ["Eckern"],
                "authors": ["Ulrich Eckern"],
                "doi": None,
                "dois": [],
                "arxiv_id": "cond-mat/0609538",
                "arxiv_ids": ["cond-mat/0609538"],
                "first_page_text": "Quasiclassical theory... Ulrich Eckern",
                "from_pdf_bytes": True,
            }
            with patch("research_assistant.shared.pdf_metadata.inspect_pdf_identity", return_value=fake_ident):
                ok, reason = agent2_fetcher._verify_downloaded_pdf(dest, ref)
            self.assertFalse(ok)
            self.assertIn("mismatch", reason)
            self.assertFalse(os.path.exists(dest), "Mismatched PDF should be deleted from disk")

            poisoned_entry = PaperEntry(
                document="title_a2addbed1ba36587.pdf",
                path=dest,
                title="Quasiclassical theory of electronic transport in mesoscopic systems: Luttinger liquids revisited",
                first_authors=("Eckern",),
                dois=("10.1017/cbo9780511805776",),
            )
            self.assertFalse(agent2_fetcher._corpus_hit_matches_ref(poisoned_entry, ref))

    def test_ingestion_does_not_merge_mismatched_manifest_doi_into_paper_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = os.path.join(tmp, "title_a2addbed1ba36587.pdf")
            with open(pdf_path, "wb") as fh:
                fh.write(b"%PDF-1.4")
            dl_path = os.path.join(tmp, "downloaded.json")
            idx_path = os.path.join(tmp, "paper_index.json")
            with open(dl_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "doi:10.1017/cbo9780511805776": {
                            "key": "doi:10.1017/cbo9780511805776",
                            "path": pdf_path,
                            "title": "Electronic Transport in Mesoscopic Systems",
                            "doi": "10.1017/cbo9780511805776",
                        }
                    },
                    fh,
                )
            hdr = PaperHeader(
                title="Quasiclassical theory of electronic transport in mesoscopic systems: Luttinger liquids revisited",
                first_authors=("Eckern",),
                doi=None,
                arxiv_id="cond-mat/0609538",
            )
            with patch.object(ingestion, "DOWNLOADED_JSON_PATH", dl_path), \
                 patch.object(ingestion, "PAPER_INDEX_PATH", idx_path):
                ingestion._add_ingested_to_paper_index([pdf_path], {pdf_path: hdr})

            idx = PaperIndex.load(idx_path)
            entry = idx.get("title_a2addbed1ba36587.pdf")
            self.assertIsNotNone(entry)
            self.assertEqual(entry.dois, ())
            self.assertIn("cond-mat/0609538", entry.arxiv_ids)


class TestRefPointerFiltering(unittest.TestCase):
    def test_narrative_ref_n_claims_are_evidential_not_pointer(self):
        cases = [
            (
                "Larger structures were achieved in Ref. ⟦C0⟧ , where a three-dimensional "
                "stealthy hyperuniform network containing about 1000 vertices was fabricated in a cubic sample.",
                "⟦C0⟧",
            ),
            (
                "Even larger two-dimensional samples were recently fabricated in Ref. ⟦C0⟧ , "
                "which investigated stealthy-hyperuniform silicon photonic-crystal slabs with 1596 × 1596 sites.",
                "⟦C0⟧",
            ),
            (
                "For instance, ⟦C0⟧ showed that two-dimensional disordered network solids exhibit "
                "a stable photonic band gap only when they are sufficiently stealthy and hyperuniform.",
                "⟦C0⟧",
            ),
            (
                "Interestingly, this generalisation obtains spatial information about impurity "
                "concentration, something that Ref. ⟦C0⟧ lacked.",
                "⟦C0⟧",
            ),
            (
                "In Ref. ⟦C0⟧ , the authors demonstrated a sharp mobility edge in correlated potentials.",
                "⟦C0⟧",
            ),
        ]
        for sent, tok in cases:
            self.assertEqual(
                ct.classify_citation_role(sent, tok, {"title": "Stealthy hyperuniform photonics"}),
                "evidential",
                sent,
            )

    def test_true_pointers_with_ref_n_remain_pointer(self):
        pointers = [
            ("Multi-terminal experiments (see, e.g, Ref. ⟦C0⟧ for an introduction) have played a role.", "⟦C0⟧"),
            ("See Ref. ⟦C0⟧ for details.", "⟦C0⟧"),
            ("We stress that the method applies to 2D systems, see for instance Ref. ⟦C0⟧ .", "⟦C0⟧"),
            ("Multi-probe experiments measure voltages (see, for instance, Ref. ⟦C0⟧ ).", "⟦C0⟧"),
            ("Several 2D materials (for instance, Ref. ⟦C0⟧ ) exhibit this effect.", "⟦C0⟧"),
            ("This applies to carbon materials, for instance Ref. ⟦C0⟧ .", "⟦C0⟧"),
        ]
        for sent, tok in pointers:
            self.assertEqual(
                ct.classify_citation_role(sent, tok, {"title": "Semiconductor Nanostructures"}),
                "pointer",
                sent,
            )

    def test_render_claim_preserves_narrative_ref_n_and_strips_parenthetical(self):
        cites_ref = {0: {"txt": "Ref. 11"}}
        self.assertEqual(
            ct.render_claim("For instance, ⟦C0⟧ showed that 2D networks have a photonic band gap.", cites_ref),
            "For instance, Ref. 11 showed that 2D networks have a photonic band gap.",
        )

        cites_num = {0: {"txt": "35"}}
        self.assertEqual(
            ct.render_claim("Larger structures were achieved in Ref. ⟦C0⟧ , where a 3D network was fabricated.", cites_num),
            "Larger structures were achieved in Ref. [35], where a 3D network was fabricated.",
        )

        # Parenthetical Ref. N is still stripped cleanly
        self.assertEqual(
            ct.render_claim("Disordered media exhibit band gaps (Ref. ⟦C0⟧ ).", cites_num),
            "Disordered media exhibit band gaps.",
        )
        self.assertEqual(
            ct.render_claim("Disordered media exhibit band gaps ( ⟦C0⟧ ).", cites_ref),
            "Disordered media exhibit band gaps.",
        )

    def test_reattach_leading_markers_keeps_sentence_initial_ref_n(self):
        cites = {0: {"txt": "Ref. 11"}, 1: {"txt": "[35]"}}
        sents = ["Previous sentence ends here.", "⟦C0⟧ showed that band gaps remain stable."]
        self.assertEqual(ct.reattach_leading_markers(sents, cites), sents)

        sents_num = ["Previous sentence ends here.", "⟦C1⟧ This small set grows rapidly."]
        self.assertEqual(
            ct.reattach_leading_markers(sents_num, cites),
            ["Previous sentence ends here ⟦C1⟧.", "This small set grows rapidly."],
        )

    def test_extract_seed_citation_claims_keeps_ref_n_sentences_as_evidential(self):
        tei = """<?xml version="1.0" encoding="UTF-8"?>
        <TEI xmlns="http://www.tei-c.org/ns/1.0">
          <text>
            <body>
              <div>
                <head>1. Introduction</head>
                <p>
                  <s>For instance, <ref type="bibr" target="#b10">Ref. 11</ref> showed that two-dimensional disordered network solids exhibit a stable photonic band gap.</s>
                  <s>Larger structures were achieved in Ref. <ref type="bibr" target="#b34">35</ref>, where a three-dimensional stealthy hyperuniform network containing about 1000 vertices was fabricated.</s>
                  <s>For a review of the field, see Ref. <ref type="bibr" target="#b34">35</ref>.</s>
                </p>
              </div>
            </body>
            <back>
              <listBibl>
                <biblStruct xml:id="b10" n="11">
                  <analytic><title>Wave propagation and band tails</title><author><persName><surname>Klatt</surname></persName></author></analytic>
                  <monogr><imprint><date when="2022"/></imprint></monogr>
                </biblStruct>
                <biblStruct xml:id="b34" n="35">
                  <analytic><title>Stealthy isotropic photonic band gap structure in 3D</title><author><persName><surname>Siedentop</surname></persName></author></analytic>
                  <monogr><imprint><date when="2024"/></imprint></monogr>
                </biblStruct>
              </listBibl>
            </back>
          </text>
        </TEI>"""
        claims = extract_seed_citation_claims(BeautifulSoup(tei, "xml"))
        by_prefix = {c["claim"][:20]: c for c in claims}
        self.assertEqual(by_prefix["For instance, Ref. 1"]["role"], "evidential")
        self.assertEqual(by_prefix["Larger structures we"]["role"], "evidential")
        self.assertIn("Ref. [35]", by_prefix["Larger structures we"]["claim"])
        self.assertEqual(by_prefix["For a review of the "]["role"], "pointer")


class TestShortPaperFullTextContext(unittest.TestCase):
    def test_effective_evidence_max_chars_respects_ollama_num_ctx_and_widens_for_hosted(self):
        hosted = effective_evidence_max_chars(45000, llm_backend="openai")
        self.assertEqual(hosted, 45000)

        ollama_12k = effective_evidence_max_chars(45000, llm_backend="ollama", num_ctx=12288)
        self.assertLessEqual(ollama_12k, 17000)
        self.assertGreaterEqual(ollama_12k, config.JUDGEMENT_EVIDENCE_MAX_CHARS)

    def test_assemble_evidence_deduplicates_overlapping_neighbour_chunks(self):
        hits = [
            {"text": "CHUNK_2", "context_before": "CHUNK_1", "context_after": "CHUNK_3"},
            {"text": "CHUNK_3", "context_before": "CHUNK_2", "context_after": "CHUNK_4"},
        ]
        out = assemble_evidence(hits, max_chars=10000)
        self.assertEqual(out.count("CHUNK_2"), 1)
        self.assertEqual(out.count("CHUNK_3"), 1)
        self.assertIn("CHUNK_1", out)
        self.assertIn("CHUNK_4", out)

    def test_load_short_paper_evidence_orders_body_skips_refs_and_rejects_long_papers(self):
        chunks_data = [
            (0, "Abstract text " + "a" * 600, {"document": "short.pdf", "section": "abstract", "page": 1, "type": "text_chunk"}),
            (1, "Intro text " + "b" * 600, {"document": "short.pdf", "section": "introduction", "page": 1, "type": "text_chunk"}),
            (2, "Results text " + "c" * 600, {"document": "short.pdf", "section": "results", "page": 2, "type": "text_chunk"}),
            (3, "Figure 1 caption " + "d" * 200, {"document": "short.pdf", "section": "caption", "page": 2, "type": "caption"}),
            (4, "References [1] Foo et al.", {"document": "short.pdf", "section": "references", "page": 4, "type": "text_chunk"}),
        ]

        class _FakeLance:
            def find_document_chunks(self, doc, exclude_types=None):
                return list(reversed(chunks_data)) if doc == "short.pdf" else []

        with patch.object(config, "LLM_BACKEND", "openai"):
            res = load_short_paper_evidence("short.pdf", _FakeLance(), [], [])
        self.assertIsNotNone(res)
        self.assertEqual(res["chunk_count"], 4)
        self.assertNotIn("References [1]", res["evidence"])
        self.assertLess(res["evidence"].index("Abstract text"), res["evidence"].index("Intro text"))
        self.assertLess(res["evidence"].index("Intro text"), res["evidence"].index("Results text"))
        self.assertEqual(res["pages"], [1, 2])

        # Too long -> None
        with patch.object(config, "LLM_BACKEND", "openai"):
            too_long = load_short_paper_evidence("short.pdf", _FakeLance(), [], [], max_chars=1000)
        # Note: effective_evidence_max_chars floors at JUDGEMENT_EVIDENCE_MAX_CHARS (6000), so build a 70k paper
        big_chunks = [
            (i, f"Paragraph {i} " + ("x" * 2000), {"document": "long.pdf", "section": "results", "type": "text_chunk"})
            for i in range(30)
        ]

        class _FakeBigLance:
            def find_document_chunks(self, doc, exclude_types=None):
                return big_chunks if doc == "long.pdf" else []

        with patch.object(config, "LLM_BACKEND", "openai"):
            self.assertIsNone(load_short_paper_evidence("long.pdf", _FakeBigLance(), [], []))

    def test_seed_audit_feeds_full_short_paper_context_on_pass1(self):
        # 8-chunk short paper (~8k chars); key fact lives in chunk 6, NOT in top-3 retrieved hits.
        texts = [f"Chunk {i}: " + ("background prose " * 60) for i in range(8)]
        texts[6] = (
            "Chunk 6: In our stealthy hyperuniform samples, the structure factor S(k) vanishes "
            "identically for all wavevectors below K, leaving a distinct transmission gap. "
            + ("additional analysis " * 40)
        )
        metas = [{"document": "short_prl.pdf", "section": "results", "page": (i // 2) + 1, "type": "text_chunk"} for i in range(8)]
        retrieved_hits = [
            {"chunk_index": i, "text": texts[i], "metadata": metas[i], "rrf_score": 0.05 - i * 0.01}
            for i in range(3)
        ]
        captured_evidence = []

        def _fake_judge(claim, evidence, context=None):
            captured_evidence.append(evidence)
            return {
                "slots": {
                    "finding": {"assertion": "S(k) vanishes", "verdict": "Supports"},
                    "scope": {"assertion": "stealthy hyperuniform", "verdict": "Supports"},
                    "strength": {"assertion": "exact", "verdict": "Not applicable"},
                },
                "judgement": "Supports",
                "evidence_sufficiency": "sufficient",
                "confidence": "High",
                "supporting_span": "the structure factor S(k) vanishes identically for all wavevectors below K",
                "reason": "Supported by full paper context.",
            }

        item = {
            "claim": "The structure factor S(k) vanishes below K in stealthy hyperuniform samples.",
            "document": "short_prl.pdf",
            "ref": {"title": "Short PRL Paper"},
            "evidence_tier": "full_text",
        }
        with patch.object(config, "LLM_BACKEND", "openai"), \
             patch("research_assistant.shared.seed_audit.hybrid_search", return_value=retrieved_hits), \
             patch("research_assistant.shared.seed_audit._judge_once", side_effect=_fake_judge):
            _judge_claim_entry(item, MagicMock(spec=[]), None, texts, metas, top_k=3, escalate_k=6)

        self.assertEqual(len(captured_evidence), 1)
        self.assertIn("Chunk 6: In our stealthy hyperuniform samples", captured_evidence[0])
        self.assertEqual(item["evidence_scope"], "full_paper")
        self.assertEqual(item["evidence_hits"], 8)
        self.assertFalse(item["escalated"])
        self.assertEqual(item["judgement"], "Supports")

    def test_agent8_verifier_feeds_full_short_paper_context(self):
        texts = [f"Section {i}: " + ("experimental details " * 55) for i in range(7)]
        texts[5] = (
            "Section 5: Graphene conductance exhibits a universal minimum conductivity at the Dirac point. "
            + ("measured across devices " * 40)
        )
        metas = [
            {"document": "short_paper.pdf", "citation_source": "Novoselov 2005", "type": "text_chunk"}
            for _ in range(7)
        ]
        retrieved_hits = [
            {"chunk_index": i, "text": texts[i], "metadata": metas[i], "rrf_score": 0.05 - i * 0.01}
            for i in range(3)
        ]

        class _FakeCol:
            def get(self, where=None, include=None, **kw):
                return {"metadatas": metas}

        captured = []

        def _fake_judge(claim, evidence, context=None):
            captured.append(evidence)
            return {
                "slots": {
                    "finding": {"assertion": "min conductivity", "verdict": "Supports"},
                    "scope": {"assertion": "graphene", "verdict": "Supports"},
                    "strength": {"assertion": "universal", "verdict": "Not applicable"},
                },
                "judgement": "Supports",
                "evidence_sufficiency": "sufficient",
                "confidence": "High",
                "supporting_span": "Graphene conductance exhibits a universal minimum conductivity at the Dirac point.",
                "reason": "Direct support.",
            }

        with tempfile.TemporaryDirectory() as tmp:
            draft_path = os.path.join(tmp, "draft.txt")
            cites_path = os.path.join(tmp, "draft_citations.json")
            with open(draft_path, "w", encoding="utf-8") as fh:
                fh.write("Graphene exhibits a minimum conductivity at the Dirac point \\cite{c1}.")
            with open(cites_path, "w", encoding="utf-8") as fh:
                json.dump({"Novoselov 2005": "c1"}, fh)

            with patch.object(config, "LLM_BACKEND", "openai"), \
                 patch.object(agent8_verifier, "JUDGEMENT_TOP_K", 3), \
                 patch.object(agent8_verifier, "hybrid_search", return_value=retrieved_hits), \
                 patch.object(agent8_verifier, "judge", side_effect=_fake_judge), \
                 patch.object(agent8_verifier, "_load_downloaded_manifest", return_value={}):
                report = agent8_verifier.verify_draft(
                    draft_path,
                    citations_path=cites_path,
                    search_resources=(_FakeCol(), None, texts, metas),
                )

        self.assertEqual(len(captured), 1)
        self.assertIn("Section 5: Graphene conductance exhibits", captured[0])
        self.assertEqual(report["results"][0]["evidence_scope"], "full_paper")
        self.assertEqual(report["results"][0]["evidence_hits"], 7)
        self.assertFalse(report["results"][0]["escalated"])


if __name__ == "__main__":
    unittest.main()
