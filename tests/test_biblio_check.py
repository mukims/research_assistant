"""Unit and regression tests for the 5 Marvin citation-auditor upgrades:
1. Bibliography metadata & fabrication audit (biblio_check.py + report rendering).
2. Local Ollama num_ctx=24576 full-paper budgeting & LLM fallback circuit breaker.
3. Identity guard fixes (renamed bioRxiv preprint + page-1 fallback on truncated paper_index title).
4. OpenAlex-resolved arXiv PDF download in agent2_fetcher.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from research_assistant import config
from research_assistant.agents import agent2_fetcher
from research_assistant.audit.biblio_check import (
    verify_bibliography_entries,
    verify_single_reference,
)
from research_assistant.audit.report import generate_seed_audit_markdown
from research_assistant.audit.resolver import _entry_matches_ref_identity
from research_assistant.judgement.evidence import effective_evidence_max_chars
from research_assistant.shared import llm
from research_assistant.shared.paper_index import PaperIndex
from research_assistant.shared.pdf_metadata import verify_pdf_identity


def _oa_work(title, authors, year, venue, doi, wid="W123456789"):
    return {
        "id": f"https://openalex.org/{wid}",
        "display_name": title,
        "publication_year": year,
        "doi": f"https://doi.org/{doi}" if doi else None,
        "ids": {"doi": f"https://doi.org/{doi}" if doi else None},
        "authorships": [{"author": {"display_name": a}} for a in authors],
        "primary_location": {"source": {"display_name": venue}},
        "locations": [],
        "type": "article",
    }


class TestBiblioCheck(unittest.TestCase):
    def test_correct_match_with_standard_venue_abbreviation(self):
        ref = {
            "xml_id": "b1",
            "title": "Hyperuniform long-range correlations are a signature of disordered jammed hard-particle packings",
            "authors": ["C. E. Zachary", "Y. Jiao", "S. Torquato"],
            "year": 2011,
            "venue": "Phys. Rev. Lett.",
            "doi": "10.1103/PhysRevLett.106.178001",
        }
        oa = _oa_work(
            "Hyperuniform Long-Range Correlations are a Signature of Disordered Jammed Hard-Particle Packings",
            ["Chase E. Zachary", "Yang Jiao", "Salvatore Torquato"],
            2011,
            "Physical Review Letters",
            "10.1103/physrevlett.106.178001",
        )
        with patch("research_assistant.audit.biblio_check.call_openalex_api", return_value=oa), \
             patch("research_assistant.audit.biblio_check._lookup_crossref_doi", return_value=None):
            res = verify_single_reference(ref)
        self.assertEqual(res["status"], "Correct")
        self.assertEqual(res["discrepancies"], [])

    def test_detects_wrong_conference_iclr_vs_icml(self):
        ref = {
            "xml_id": "b30",
            "title": "Some ML Paper",
            "authors": ["A. Researcher"],
            "year": 2024,
            "venue": "Proc. 41st International Conference on Learning Representations",
            "doi": "10.1234/ml.2024",
        }
        oa = _oa_work(
            "Some ML Paper",
            ["Alice Researcher"],
            2024,
            "International Conference on Machine Learning",
            "10.1234/ml.2024",
        )
        with patch("research_assistant.audit.biblio_check.call_openalex_api", return_value=oa), \
             patch("research_assistant.audit.biblio_check._lookup_crossref_doi", return_value=None):
            res = verify_single_reference(ref)
        self.assertEqual(res["status"], "Minor inconsistency")
        self.assertEqual(res["matched_fields"]["venue"]["match"], "no")

    def test_detects_transposed_journal_name(self):
        ref = {
            "xml_id": "b1",
            "title": "Compositional Descriptors for Materials",
            "authors": ["M. Cobelli", "S. Sanvito"],
            "year": 2023,
            "venue": "J. Chem. Phys. Lett.",
            "doi": "10.1021/acs.jpclett.3c00001",
        }
        oa = _oa_work(
            "Compositional Descriptors for Materials",
            ["Matteo Cobelli", "Stefano Sanvito"],
            2023,
            "The Journal of Physical Chemistry Letters",
            "10.1021/acs.jpclett.3c00001",
        )
        with patch("research_assistant.audit.biblio_check.call_openalex_api", return_value=oa), \
             patch("research_assistant.audit.biblio_check._lookup_crossref_doi", return_value=None):
            res = verify_single_reference(ref)
        self.assertEqual(res["status"], "Minor inconsistency")
        self.assertEqual(res["matched_fields"]["venue"]["match"], "no")

    def test_detects_omitted_coauthor_and_year_mismatch(self):
        ref = {
            "xml_id": "b17",
            "title": "Model context protocol (MCP): landscape, security threats, and future research directions",
            "authors": ["X. Hou", "Y. Zhao", "H. Wang"],
            "year": 2022,
            "venue": "arXiv",
        }
        oa_search = {
            "results": [
                _oa_work(
                    "Model context protocol (MCP): landscape, security threats, and future research directions",
                    ["Xinyi Hou", "Yanjie Zhao", "Shenao Wang", "Haoyu Wang"],
                    2025,
                    "arXiv",
                    None,
                )
            ]
        }
        with patch("research_assistant.audit.biblio_check.call_openalex_api", return_value=oa_search), \
             patch("research_assistant.audit.biblio_check.call_crossref_api", return_value=None):
            res = verify_single_reference(ref)
        self.assertEqual(res["status"], "Minor inconsistency")
        self.assertEqual(res["matched_fields"]["authors"]["match"], "partial")
        self.assertEqual(res["matched_fields"]["year"]["match"], "no")

    def test_skips_cheminform_abstracting_service_for_primary_article(self):
        ref = {
            "xml_id": "b5",
            "title": "Cubic AgPbmSbTe2+m: Bulk thermoelectric materials with high figure of merit",
            "authors": ["K. F. Hsu"],
            "year": 2004,
            "venue": "Science",
        }
        cheminform = _oa_work(
            "Cubic AgPbmSbTe2+m: Bulk Thermoelectric Materials with High Figure of Merit",
            ["ChemInform"],
            2004,
            "ChemInform",
            "10.1002/chin.200419001",
            wid="W111111111",
        )
        primary = _oa_work(
            "Cubic AgPbmSbTe2+m: Bulk Thermoelectric Materials with High Figure of Merit",
            ["Kuei Fang Hsu", "Sim Loo", "Fu Guo", "Mercouri G. Kanatzidis"],
            2004,
            "Science",
            "10.1126/science.1092963",
            wid="W222222222",
        )
        with patch("research_assistant.audit.biblio_check.call_openalex_api", return_value={"results": [cheminform, primary]}), \
             patch("research_assistant.audit.biblio_check.call_crossref_api", return_value=None):
            res = verify_single_reference(ref)
        self.assertEqual(res["status"], "Correct")
        self.assertEqual(res["openalex_id"], "W222222222")

    def test_unfound_paper_is_major_and_github_stub_is_skipped(self):
        fake_ref = {"xml_id": "b99", "title": "Completely Fabricated Quantum Paper", "authors": ["J. Nobody"], "year": 2025}
        gh_ref = {"xml_id": "b100", "title": "MyTool", "url": "https://github.com/org/mytool"}
        with patch("research_assistant.audit.biblio_check.call_openalex_api", return_value=None), \
             patch("research_assistant.audit.biblio_check.call_crossref_api", return_value=None):
            out = verify_bibliography_entries([{"ref": fake_ref}, {"ref": gh_ref}], workers=1)
        self.assertEqual(out["summary"]["Major inconsistency"], 1)
        self.assertEqual(out["summary"]["Skipped"], 1)

    def test_markdown_report_renders_bibliography_integrity_section(self):
        rep = {
            "seed_name": "test.pdf",
            "totals": {"total": 0},
            "results": [],
            "bibliography_audit": {
                "summary": {"total": 2, "Correct": 1, "Minor inconsistency": 1, "Major inconsistency": 0, "Skipped": 0},
                "entries": [
                    {"ref_id": "b1", "title": "Good Paper", "status": "Correct", "discrepancies": []},
                    {"ref_id": "b2", "title": "Wrong Venue Paper", "status": "Minor inconsistency", "discrepancies": ["Venue differs: cited 'ICLR', found 'ICML'"]},
                ],
            },
        }
        md = generate_seed_audit_markdown(rep)
        self.assertIn("### Bibliography Integrity (CrossRef / OpenAlex)", md)
        self.assertIn("Wrong Venue Paper", md)
        self.assertIn("Venue differs", md)


class TestUpgradeRegressions(unittest.TestCase):
    def test_default_ollama_num_ctx_unlocks_full_45k_short_paper_budget(self):
        self.assertGreaterEqual(config.JUDGEMENT_OLLAMA_OPTIONS["num_ctx"], 24576)
        eff = effective_evidence_max_chars(45000, llm_backend="ollama")
        self.assertEqual(eff, 45000)

    def test_cloud_billing_key_marked_unusable_even_if_ollama_fallback_fails(self):
        llm._UNUSABLE_CLOUD_KEYS.clear()
        self.addCleanup(llm._UNUSABLE_CLOUD_KEYS.clear)
        err_402 = RuntimeError("Error code: 402 - Your prepayment credits are depleted.")
        with patch.object(llm, "LLM_BACKEND", "openai"), \
             patch.object(llm, "GEMINI_API_KEY", "bad-key-999"), \
             patch.object(llm, "OPENAI_API_KEY", "bad-key-999"), \
             patch.object(llm, "_openai_chat", side_effect=err_402) as mock_cloud, \
             patch.object(llm, "list_ollama_models", return_value=[]), \
             patch.object(llm, "_ollama_chat", side_effect=ConnectionRefusedError("down")):
            with self.assertRaises(RuntimeError):
                llm.chat([{"role": "user", "content": "q1"}], model="gemini-3.5-flash-lite")
            # Second call should NOT re-hit the dead cloud API key
            with self.assertRaises(ConnectionRefusedError):
                llm.chat([{"role": "user", "content": "q2"}], model="gemini-3.5-flash-lite")
        self.assertEqual(mock_cloud.call_count, 1)

    def test_renamed_biorxiv_preprint_with_3_word_phrase_and_matching_author_passes(self):
        ref = {
            "title": "Systematic differences in discovery of genetic effects on gene expression and complex traits",
            "authors": ["H. Mostafavi", "J. P. Spence", "S. Naqvi", "J. K. Pritchard"],
            "year": 2023,
        }
        preprint = {
            "title": "Limited overlap of eQTLs and GWAS hits due to systematic differences in discovery",
            "first_authors": ["Mostafavi"],
            "year": 2022,
            "from_pdf_bytes": False,
        }
        ok, reason = verify_pdf_identity(ref, preprint)
        self.assertTrue(ok, f"Expected renamed preprint match, got ({ok}, {reason})")
        self.assertEqual(reason, "renamed_preprint_match")

    def test_resolver_falls_back_to_live_page1_when_paper_index_title_is_truncated(self):
        ref = {
            "title": "Thermoelectric and phonon transport properties of two-dimensional IV-VI compounds",
            "authors": ["A. Shafique", "Y.-H. Shin"],
            "year": 2017,
        }
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = os.path.join(tmp, "title_68999fb2d50e3472.pdf")
            with open(pdf_path, "wb") as fh:
                fh.write(b"%PDF-1.4 " + b"x" * 300)
            entry = {
                "path": pdf_path,
                "_pdf_identity": {
                    "title": "twodimensional IV-VI compounds",
                    "first_authors": ["Shafique"],
                    "from_pdf_bytes": False,
                },
            }
            live_ident = {
                "title": "twodimensional IV-VI compounds",
                "first_authors": ["Shafique"],
                "first_page_text": (
                    "Thermoelectric and phonon transport properties of two-dimensional IV-VI compounds "
                    "Aamir Shafique and Young-Han Shin Abstract We investigate..."
                ),
                "from_pdf_bytes": True,
            }
            with patch("research_assistant.shared.pdf_metadata.inspect_pdf_identity_cached", return_value=live_ident):
                self.assertTrue(_entry_matches_ref_identity(ref, entry))

    def test_fetcher_downloads_arxiv_pdf_when_openalex_discovers_arxiv_id(self):
        ref = {
            "title": "Some Physics Paper Published in PRB",
            "authors": ["J. Doe"],
            "year": 2024,
            "doi": "10.1103/PhysRevB.109.010101",
            "source_file": "seed.pdf",
        }
        with tempfile.TemporaryDirectory() as tmp:
            idx = PaperIndex(os.path.join(tmp, "paper_index.json"))
            limiter = agent2_fetcher._DomainRateLimiter()

            def _fake_try_arxiv(r, dest):
                if r.get("arxiv_id") == "2401.99999":
                    with open(dest, "wb") as fh:
                        fh.write(b"%PDF-1.4 " + b"a" * 300)
                    return True, "ok"
                return False, "not found"

            with patch.object(agent2_fetcher, "PULLED_PDFS_DIR", tmp), \
                 patch.object(agent2_fetcher, "resolve_doi", return_value=("10.1103/physrevb.109.010101", "grobid")), \
                 patch.object(agent2_fetcher, "_call_try_unpaywall", return_value=(False, "paywalled")), \
                 patch.object(agent2_fetcher, "try_europepmc", return_value=(False, "not in epmc")), \
                 patch.object(agent2_fetcher, "try_arxiv", side_effect=_fake_try_arxiv) as mock_arxiv, \
                 patch.object(agent2_fetcher, "_fetch_biblio_for_ref", return_value={"arxiv_id": "2401.99999", "oa_pdf_urls": []}):
                outcome = agent2_fetcher._fetch_single_reference(
                    "doi:10.1103/physrevb.109.010101",
                    ref,
                    paper_index=idx,
                    existing_rec=None,
                    is_upgradable_abstract=False,
                    limiter=limiter,
                )
            self.assertTrue(outcome["saved_fulltext"])
            self.assertEqual(outcome["provider"], "arxiv")
            self.assertEqual(mock_arxiv.call_count, 2)
            self.assertEqual(mock_arxiv.call_args_list[1].args[0]["arxiv_id"], "2401.99999")

    def test_load_search_resources_does_not_deadlock_on_embedder_build_check(self):
        from research_assistant.shared import db

        db.clear_search_cache()
        db._build_cache.clear()
        self.addCleanup(db.clear_search_cache)
        self.addCleanup(db._build_cache.clear)

        fake_table = MagicMock()
        fake_table.name = "test_table"
        fake_table.metadata = {"embedder": config.EMBED_MODEL, "embedder_build": "abc123"}
        fake_client = MagicMock()
        fake_client.get_collection.return_value = fake_table
        fake_emb = MagicMock()
        fake_emb.build_id.return_value = "abc123"

        with patch.object(db, "open_store", return_value=fake_client), \
             patch("research_assistant.shared.llm.get_embeddings", return_value=fake_emb):
            sr = db.load_search_resources()
        self.assertIs(sr[0], fake_table)

    def test_parse_judgement_recovers_unescaped_latex_backslashes(self):
        from research_assistant.judgement.judge import parse_judgement

        raw = (
            '{"slots": {"finding": {"assertion": "gives E_c = -2 \\cos(\\pi\\chi)", "verdict": "Supports"}, '
            '"scope": {"assertion": "weak disorder W/t \\ll 1", "verdict": "Supports"}, '
            '"strength": {"assertion": "perturbation theory", "verdict": "Supports"}}, '
            '"judgement": "Supports", "evidence_sufficiency": "sufficient", "confidence": "High", '
            '"supporting_span": "For \\Gamma_L and \\underline{k}, E_c = -2 \\cos(\\pi\\chi).", '
            '"reason": "Matches \\chi relation."}'
        )
        parsed = parse_judgement(raw)
        self.assertEqual(parsed["judgement"], "Supports")
        self.assertIn(r"\cos(\pi\chi)", parsed["supporting_span"])

    def test_prompt_places_claim_before_citation_evidence_to_prevent_claim_echoing(self):
        from research_assistant.judgement.judge import build_prompt

        prompt = build_prompt(
            "claim text",
            "FULL CITED PAPER TEXT",
            context="Before. «claim text» After.",
        )
        self.assertLess(prompt.index("**Context"), prompt.index("**Claim:**"))
        self.assertLess(prompt.index("**Claim:**"), prompt.index("**Citation Evidence:**"))
        self.assertLess(prompt.index("claim text"), prompt.index("FULL CITED PAPER TEXT"))

    def test_ollama_chat_promotes_think_option_to_top_level_kwarg(self):
        fake_client = MagicMock()
        fake_resp = MagicMock()
        fake_resp.message.content = "ok"
        fake_resp.prompt_eval_count = 10
        fake_resp.eval_count = 5
        fake_resp.model = "gemma4:e2b"
        fake_client.chat.return_value = fake_resp

        with patch.object(llm, "_ollama_client", return_value=fake_client):
            res = llm._ollama_chat(
                [{"role": "user", "content": "hi"}],
                "gemma4:e2b",
                images=None,
                options={"num_ctx": 24576, "think": False},
            )
        self.assertEqual(res.content, "ok")
        call_kwargs = fake_client.chat.call_args.kwargs
        self.assertIs(call_kwargs["think"], False)
        self.assertNotIn("think", call_kwargs["options"])
        self.assertEqual(call_kwargs["options"]["num_ctx"], 24576)

    def test_ollama_chat_falls_back_if_client_rejects_think_kwarg(self):
        calls = []

        class _LegacyClient:
            def chat(self, model, messages, stream=False, options=None):
                calls.append((model, options))
                resp = MagicMock()
                resp.message.content = "legacy ok"
                resp.prompt_eval_count = 1
                resp.eval_count = 1
                resp.model = model
                return resp

        with patch.object(llm, "_ollama_client", return_value=_LegacyClient()):
            res = llm._ollama_chat(
                [{"role": "user", "content": "hi"}],
                "gemma4:e2b",
                images=None,
                think=False,
            )
        self.assertEqual(res.content, "legacy ok")
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
