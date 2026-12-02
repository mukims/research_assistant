"""Tests for Agent 0's seed manifest, which now routes through SeedPaper.

The one thing actually changed by the port: seeds[query] used to be a bare
dict any caller could grow arbitrary keys into (the old **extra splat on
_download_and_record was a direct route for that). Routing both manifest
sites through SeedPaper(...).to_dict() means a malformed record fails at
write time, and the manifest a caller like orchestrate.py reads back is
always a valid SeedPaper shape.
"""

import json
import os
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import research_assistant.agents.agent0_discoverer as a0
from research_assistant.schemas import SeedPaper
from research_assistant.shared.paper_index import PaperEntry, PaperIndex


class TestDownloadAndRecordSeedPaperWiring(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw_dir_patch = patch.object(a0, "RAW_DIR", self.tmp.name)
        self.seed_path_patch = patch.object(
            a0, "SEED_PAPERS_PATH", os.path.join(self.tmp.name, "seed_papers.json")
        )
        self.raw_dir_patch.start()
        self.seed_path_patch.start()
        self.addCleanup(self.raw_dir_patch.stop)
        self.addCleanup(self.seed_path_patch.stop)

    def test_manifest_record_round_trips_through_seed_paper(self):
        with patch.object(a0, "download_pdf", return_value=(True, None)):
            dest = a0._download_and_record(
                "some query", "arxiv:1234.5678", "https://arxiv.org/pdf/1234.5678",
                {}, force=False, arxiv_id="1234.5678", source="manual-url",
            )
        self.assertIsNotNone(dest)
        seeds = a0._load_seeds()
        record = seeds["some query"]
        # Must be exactly the shape SeedPaper produces, not a hand-rolled dict:
        # a malformed record would raise here instead of round-tripping.
        self.assertEqual(SeedPaper.from_dict(record).to_dict(), record)
        self.assertEqual(record["source"], "manual-url")
        self.assertEqual(record["arxiv_id"], "1234.5678")

    def test_rejects_undeclared_keyword_arguments(self):
        """The **extra splat is gone — an unknown kwarg must now be a TypeError,
        not a key silently smuggled into the manifest."""
        with patch.object(a0, "download_pdf", return_value=(True, None)):
            with self.assertRaises(TypeError):
                a0._download_and_record(
                    "q", "k", "https://example.com/p.pdf", {}, False,
                    unexpected_field="sneaky",
                )


class TestDiscoverFromFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw_dir_patch = patch.object(a0, "RAW_DIR", os.path.join(self.tmp.name, "raw"))
        self.seed_path_patch = patch.object(
            a0, "SEED_PAPERS_PATH", os.path.join(self.tmp.name, "seed_papers.json")
        )
        self.raw_dir_patch.start()
        self.seed_path_patch.start()
        self.addCleanup(self.raw_dir_patch.stop)
        self.addCleanup(self.seed_path_patch.stop)

    def test_discover_from_file_with_query(self):
        # Create a mock valid PDF file
        pdf_content = b"%PDF-1.4 mock content with arxiv:2401.99999 and /Title (Quantum Wires)"
        pdf_path = os.path.join(self.tmp.name, "sample_paper.pdf")
        with open(pdf_path, "wb") as f:
            f.write(pdf_content)

        dest = a0.discover_from_file("topological wires", pdf_path)
        self.assertIsNotNone(dest)
        self.assertTrue(os.path.exists(dest))
        self.assertTrue(dest.startswith(os.path.join(self.tmp.name, "raw")))

        seeds = a0._load_seeds()
        self.assertIn("topological wires", seeds)
        rec = seeds["topological wires"]
        self.assertEqual(rec["source"], "upload")
        self.assertEqual(rec["arxiv_id"], "2401.99999")
        self.assertEqual(rec["title"], "Quantum Wires")
        # Validate SeedPaper schema compliance
        self.assertEqual(SeedPaper.from_dict(rec).to_dict(), rec)

        # Verify get_seed and get_seed_by_path
        self.assertEqual(a0.get_seed("topological wires"), rec)
        found_rec, q = a0.get_seed_by_path(dest)
        self.assertEqual(found_rec, rec)
        self.assertEqual(q, "topological wires")

    def test_discover_from_file_without_query_infers_topic(self):
        # PDF with Title metadata but no user query
        pdf_content = b"%PDF-1.4 mock content with /Title (Superconducting Qubits In Silicon)"
        pdf_path = os.path.join(self.tmp.name, "spin_qubits_2024.pdf")
        with open(pdf_path, "wb") as f:
            f.write(pdf_content)

        dest = a0.discover_from_file("", pdf_path)
        self.assertIsNotNone(dest)
        seeds = a0._load_seeds()
        # Query inferred from title
        self.assertIn("Superconducting Qubits In Silicon", seeds)
        rec = seeds["Superconducting Qubits In Silicon"]
        self.assertEqual(rec["source"], "upload")
        self.assertEqual(rec["title"], "Superconducting Qubits In Silicon")

        found_rec, q = a0.get_seed_by_path(dest)
        self.assertEqual(q, "Superconducting Qubits In Silicon")

    def test_discover_from_file_fallback_to_filename_stem(self):
        # PDF with no title metadata
        pdf_content = b"%PDF-1.4 binary content with no recognizable title tag"
        pdf_path = os.path.join(self.tmp.name, "majorana_zero_modes.pdf")
        with open(pdf_path, "wb") as f:
            f.write(pdf_content)

        dest = a0.discover_from_file("", pdf_path)
        self.assertIsNotNone(dest)
        seeds = a0._load_seeds()
        self.assertIn("majorana zero modes", seeds)
        rec = seeds["majorana zero modes"]
        self.assertEqual(rec["title"], "majorana zero modes")
        self.assertTrue(rec["key"].startswith("file:"))

    def test_discover_from_file_ignores_junk_metadata_title(self):
        # A typesetter job string in /Title must not become the research question.
        pdf_content = b"%PDF-1.4 mock content with /Title (ci5c03109 1..21)"
        pdf_path = os.path.join(self.tmp.name, "mn_oxide_sensors.pdf")
        with open(pdf_path, "wb") as f:
            f.write(pdf_content)

        dest = a0.discover_from_file("", pdf_path)
        self.assertIsNotNone(dest)
        seeds = a0._load_seeds()
        self.assertNotIn("ci5c03109 1..21", seeds)
        self.assertEqual(seeds["mn oxide sensors"]["title"], "mn oxide sensors")

    def test_discover_from_file_bytes_input(self):
        pdf_content = b"%PDF-1.4 uploaded from stream directly"
        dest = a0.discover_from_file("my bytes query", pdf_content, filename="direct_stream.pdf")
        self.assertIsNotNone(dest)
        self.assertTrue(os.path.exists(dest))
        seeds = a0._load_seeds()
        self.assertIn("my bytes query", seeds)

    def test_two_papers_with_the_same_inferred_query_both_keep_a_record(self):
        """An inferred query must not silently overwrite another paper's record.

        The seed manifest is keyed by query. When the caller supplies one that
        is fine — re-running a query is meant to re-seed it. But on a blank
        upload the query is *inferred* from the title or the filename stem, and
        two different papers can infer the same string. Both are written to
        RAW_DIR under distinct content-hash keys, so both must survive in the
        manifest too; otherwise the first paper sits on disk with no seed
        record, the UI shows the wrong seed card, and path -> seed lookup
        fails for it.
        """
        a = a0.discover_from_file("", b"%PDF-1.4 first paper body", filename="paper.pdf")
        b = a0.discover_from_file("", b"%PDF-1.4 second paper body", filename="paper.pdf")

        self.assertNotEqual(a, b, "different content should land in different files")
        seeds = a0._load_seeds()
        self.assertEqual(len(seeds), 2)
        self.assertEqual({s["path"] for s in seeds.values()}, {a, b})

    def test_reuploading_the_same_paper_keeps_a_single_record(self):
        """Same bytes means the same key — idempotent, not a second entry."""
        a = a0.discover_from_file("", b"%PDF-1.4 identical body", filename="paper.pdf")
        b = a0.discover_from_file("", b"%PDF-1.4 identical body", filename="paper.pdf")

        self.assertEqual(a, b)
        self.assertEqual(len(a0._load_seeds()), 1)

    def test_a_supplied_query_still_re_seeds_in_place(self):
        """Only the inferred case disambiguates; an explicit query keeps its slot.

        `discover()` and `discover_from_url()` both rely on `seeds[query]` to
        answer "have I already seeded this query?", so a supplied query has to
        stay a stable key.
        """
        a0.discover_from_file("my topic", b"%PDF-1.4 first paper body", filename="a.pdf")
        a0.discover_from_file("my topic", b"%PDF-1.4 second paper body", filename="b.pdf")

        self.assertEqual(list(a0._load_seeds()), ["my topic"])

    def test_discover_from_file_rejects_invalid_pdf(self):
        not_a_pdf = os.path.join(self.tmp.name, "fake.pdf")
        with open(not_a_pdf, "wb") as f:
            f.write(b"<html>This is an html error page, not a pdf</html>")

        dest = a0.discover_from_file("some query", not_a_pdf)
        self.assertIsNone(dest)
        seeds = a0._load_seeds()
        self.assertEqual(seeds, {})

    def test_discover_from_file_nonexistent_path(self):
        dest = a0.discover_from_file("some query", os.path.join(self.tmp.name, "does_not_exist.pdf"))
        self.assertIsNone(dest)

    def test_discover_from_file_hex_title(self):
        # Hex title for 'Topological Wires'
        pdf_content = b"%PDF-1.4 mock content\n/Title <546F706F6C6F676963616C205769726573>\n"
        pdf_path = os.path.join(self.tmp.name, "hex_title.pdf")
        with open(pdf_path, "wb") as f:
            f.write(pdf_content)

        dest = a0.discover_from_file("", pdf_path)
        self.assertIsNotNone(dest)
        seeds = a0._load_seeds()
        self.assertIn("Topological Wires", seeds)
        self.assertEqual(seeds["Topological Wires"]["title"], "Topological Wires")

    def test_discover_from_file_xmp_dc_title_and_doi(self):
        pdf_content = (
            b"%PDF-1.4 mock content\n"
            b"<x:xmpmeta><rdf:RDF>"
            b"<dc:title><rdf:Alt><rdf:li xml:lang='x-default'>Quantum Error Correction</rdf:li></rdf:Alt></dc:title>"
            b"<prism:doi>10.1103/PhysRevA.99.123456</prism:doi>"
            b"</rdf:RDF></x:xmpmeta>"
        )
        pdf_path = os.path.join(self.tmp.name, "xmp_paper.pdf")
        with open(pdf_path, "wb") as f:
            f.write(pdf_content)

        dest = a0.discover_from_file("", pdf_path)
        self.assertIsNotNone(dest)
        seeds = a0._load_seeds()
        self.assertIn("Quantum Error Correction", seeds)
        rec = seeds["Quantum Error Correction"]
        self.assertEqual(rec["title"], "Quantum Error Correction")
        self.assertEqual(rec["doi"], "10.1103/physreva.99.123456")
        self.assertEqual(rec["key"], "doi:10.1103/physreva.99.123456")

    def test_discover_from_file_ignores_unprefixed_doi_in_bytes(self):
        # Random binary containing 10.1234/something should NOT be picked up as paper DOI
        pdf_content = b"%PDF-1.4 arbitrary text with 10.9999/random_string without doi label"
        pdf_path = os.path.join(self.tmp.name, "no_doi.pdf")
        with open(pdf_path, "wb") as f:
            f.write(pdf_content)

        dest = a0.discover_from_file("", pdf_path)
        self.assertIsNotNone(dest)
        seeds = a0._load_seeds()
        rec = next(iter(seeds.values()))
        self.assertIsNone(rec["doi"])
        self.assertTrue(rec["key"].startswith("file:"))

    def test_get_seed_by_path_returns_most_recent(self):
        seeds = {
            "First Older Topic": {"path": "/path/to/paper.pdf", "title": "Old"},
            "Second Latest Topic": {"path": "/path/to/paper.pdf", "title": "New"},
        }
        with patch.object(a0, "_load_seeds", return_value=seeds):
            rec, q = a0.get_seed_by_path("/path/to/paper.pdf")
            self.assertEqual(q, "Second Latest Topic")
            self.assertEqual(rec["title"], "New")


class TestContextFormulation(unittest.TestCase):
    def test_formulate_context_valid_llm_json(self):
        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "core_problem": "Topological Superconductivity in Majorana Nanowires",
            "primary_domain": "Condensed Matter Physics",
            "subtopics": ["Majorana Zero Modes", "Topological Phase Transitions", "Quantum Wires"],
            "key_concepts": ["Majorana fermions", "topological order", "Andreev bound states"],
            "synonyms": ["Majorana bound states", "topological superconductor"],
            "seed_criteria": "Foundational theoretical framework or experimental signature",
            "ideal_paper_type": "foundational_theory",
        })
        with patch.object(a0, "chat", return_value=mock_response) as mock_chat:
            profile = a0.formulate_context("majorana nanowires")
            self.assertEqual(profile["primary_domain"], "Condensed Matter Physics")
            self.assertEqual(profile["ideal_paper_type"], "foundational_theory")
            self.assertEqual(len(profile["subtopics"]), 3)
            mock_chat.assert_called_once()
            _, kwargs = mock_chat.call_args
            self.assertEqual(kwargs.get("options", {}).get("num_ctx"), 4096)

    def test_formulate_context_code_fence_stripping(self):
        mock_response = MagicMock()
        mock_response.content = """Here is the scientific context profile:
```json
{
    "core_problem": "Lattice Based Cryptography",
    "primary_domain": "Quantum Information & Computing",
    "subtopics": ["Learning With Errors", "Short Integer Solution"],
    "key_concepts": ["LWE", "post-quantum cryptography", "ring-LWE"],
    "synonyms": ["lattice cryptography", "quantum-resistant encryption"],
    "seed_criteria": "Canonical complexity reductions and cryptographic schemes",
    "ideal_paper_type": "foundational_theory"
}
```
Hope this helps!"""
        with patch.object(a0, "chat", return_value=mock_response):
            profile = a0.formulate_context("lattice cryptography")
            self.assertEqual(profile["primary_domain"], "Quantum Information & Computing")
            self.assertIn("LWE", profile["key_concepts"])

    def test_formulate_context_partial_fields_merged_with_heuristic(self):
        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "core_problem": "CRISPR-Cas9 Gene Editing",
            "subtopics": ["Base Editing", "Prime Editing"],
        })
        with patch.object(a0, "chat", return_value=mock_response):
            profile = a0.formulate_context("CRISPR-Cas9 Gene Editing")
            self.assertEqual(profile["core_problem"], "CRISPR-Cas9 Gene Editing")
            self.assertIn("Base Editing", profile["subtopics"])
            self.assertEqual(profile["primary_domain"], "Biophysics & Molecular Biology")
            self.assertTrue(profile["ideal_paper_type"])
            self.assertTrue(profile["seed_criteria"])

    def test_formulate_context_offline_exception_fallback(self):
        with patch.object(a0, "chat", side_effect=RuntimeError("Ollama offline")):
            profile = a0.formulate_context("neural network diffusion models")
            self.assertEqual(profile["primary_domain"], "Machine Learning & Artificial Intelligence")
            self.assertEqual(profile["core_problem"], "neural network diffusion models")
            self.assertTrue(len(profile["key_concepts"]) >= 3)
            self.assertTrue(len(profile["subtopics"]) >= 2)

    def test_formulate_context_domain_classification(self):
        cases = [
            ("superconducting qubit quantum error correction", "Quantum Information & Computing"),
            ("cryo-em structure of ribosome protein folding", "Biophysics & Molecular Biology"),
            ("fourier neural operators for extreme weather prediction", "Machine Learning & Artificial Intelligence"),
            ("dark matter neutrino cosmological inflation", "High Energy Physics & Cosmology"),
        ]
        with patch.object(a0, "chat", side_effect=Exception("offline")):
            for query, expected_domain in cases:
                profile = a0.formulate_context(query)
                self.assertEqual(profile["primary_domain"], expected_domain, f"Failed for query: {query}")


class TestCandidatePoolDeduplication(unittest.TestCase):
    def test_deduplicate_by_doi(self):
        pool = a0.CandidatePool()
        cand1 = {
            "title": "Majorana bound states in semiconductor nanowires",
            "doi": "10.1103/PhysRevLett.105.077001",
            "arxiv_id": "1003.1145",
            "pdf_url": "https://arxiv.org/pdf/1003.1145.pdf",
        }
        cand2 = {
            "title": "Majorana Bound States in Semiconductor Nanowires",
            "doi": "10.1103/physrevlett.105.077001",
            "arxiv_id": None,
            "pdf_url": "https://journals.aps.org/prl/pdf/10.1103/PhysRevLett.105.077001",
        }
        self.assertTrue(pool.add(cand1, provider="openalex", iteration=1))
        self.assertFalse(pool.add(cand2, provider="semanticscholar", iteration=2))
        candidates = pool.to_list()
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["hit_count"], 2)
        self.assertIn("openalex", candidates[0]["providers_seen"])
        self.assertIn("semanticscholar", candidates[0]["providers_seen"])

    def test_deduplicate_by_arxiv_id_stripping_version(self):
        pool = a0.CandidatePool()
        cand1 = {
            "title": "Quantum Supremacy Using a Programmable Superconducting Processor",
            "arxiv_id": "1910.11333v1",
            "pdf_url": "https://arxiv.org/pdf/1910.11333v1.pdf",
        }
        cand2 = {
            "title": "Quantum Supremacy Using a Programmable Superconducting Processor",
            "arxiv_id": "1910.11333v2",
            "pdf_url": "https://arxiv.org/pdf/1910.11333.pdf",
        }
        self.assertTrue(pool.add(cand1, provider="arxiv", iteration=1))
        self.assertFalse(pool.add(cand2, provider="arxiv", iteration=2))
        candidates = pool.to_list()
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["hit_count"], 2)

    def test_deduplicate_by_title_hash_when_no_id(self):
        pool = a0.CandidatePool()
        cand1 = {
            "title": "Introduction to Quantum Error Correction and Fault-Tolerant Quantum Memory",
            "authors": ["Daniel Gottesman"],
            "year": "2010",
            "pdf_url": "https://example.com/gottesman.pdf",
        }
        cand2 = {
            "title": "Introduction to quantum error correction and fault-tolerant quantum memory.",
            "authors": ["D. Gottesman"],
            "year": "2010",
            "pdf_url": "https://example.com/gottesman2.pdf",
        }
        self.assertTrue(pool.add(cand1, provider="openalex", iteration=1))
        self.assertFalse(pool.add(cand2, provider="openalex", iteration=2))
        self.assertEqual(len(pool.to_list()), 1)

    def test_metadata_enrichment_across_iterations(self):
        pool = a0.CandidatePool()
        c1 = {"title": "Equivariant Diffusion", "arxiv_id": "2203.17003", "pdf_url": None}
        c2 = {
            "title": "Equivariant Diffusion for Molecule Generation",
            "arxiv_id": "2203.17003",
            "doi": "10.48550/arXiv.2203.17003",
            "pdf_url": "https://arxiv.org/pdf/2203.17003.pdf",
            "authors": ["Emiel Hoogeboom", "Victor Garcia Satorras"],
            "year": "2022",
        }
        pool.add(c1, provider="openalex", iteration=1)
        pool.add(c2, provider="arxiv", iteration=2)
        res = pool.to_list()[0]
        self.assertEqual(res["doi"], "10.48550/arXiv.2203.17003")
        self.assertEqual(res["pdf_url"], "https://arxiv.org/pdf/2203.17003.pdf")
        self.assertEqual(len(res["authors"]), 2)
        self.assertEqual(res["year"], "2022")


class TestIterativeSearch(unittest.TestCase):
    def test_iterative_search_three_iterations_accumulated(self):
        context = {
            "core_problem": "Topological quantum computation",
            "primary_domain": "Condensed Matter Physics",
            "subtopics": ["Braiding", "Majorana modes"],
            "key_concepts": ["non-abelian anyons", "topological qubit"],
            "synonyms": ["fault-tolerant quantum memory"],
            "ideal_paper_type": "comprehensive_review",
            "seed_criteria": "Foundational review paper",
        }
        mock_p1 = MagicMock(return_value=[
            {"title": "Paper 1", "arxiv_id": "2101.00001", "pdf_url": "https://arxiv.org/pdf/2101.00001.pdf"},
        ])
        mock_p2 = MagicMock(return_value=[
            {"title": "Paper 2", "arxiv_id": "2101.00002", "pdf_url": "https://arxiv.org/pdf/2101.00002.pdf"},
        ])

        with patch.dict(a0._PROVIDERS, {"openalex": mock_p1, "arxiv": mock_p2}), \
             patch.object(a0, "chat", side_effect=Exception("no llm")):
            candidates, trace = a0.iterative_search(context, providers=["openalex", "arxiv"], limit=2)
            self.assertEqual(len(trace["iterations"]), 3)
            self.assertEqual(trace["summary"]["total_iterations"], 3)
            self.assertTrue(len(candidates) >= 2)

    def test_iterative_search_provider_fault_tolerance(self):
        context = {
            "core_problem": "Deep learning architectures",
            "primary_domain": "Machine Learning & Artificial Intelligence",
            "subtopics": ["Transformers"],
            "key_concepts": ["attention"],
            "synonyms": ["self-attention"],
            "ideal_paper_type": "foundational_theory",
            "seed_criteria": "Attention is all you need paper",
        }
        failing_provider = MagicMock(side_effect=Exception("HTTP 500 Internal Error"))
        succeeding_provider = MagicMock(return_value=[
            {"title": "Attention Is All You Need", "arxiv_id": "1706.03762", "pdf_url": "https://arxiv.org/pdf/1706.03762.pdf"}
        ])

        with patch.dict(a0._PROVIDERS, {"openalex": failing_provider, "arxiv": succeeding_provider}), \
             patch.object(a0, "chat", side_effect=Exception("offline")):
            candidates, trace = a0.iterative_search(context, providers=["openalex", "arxiv"], limit=1)
            self.assertEqual(len(candidates), 1)
            self.assertEqual(candidates[0]["arxiv_id"], "1706.03762")
            self.assertTrue(any("openalex" in err for err in trace["summary"]["errors_encountered"]))


class TestCandidateEvaluation(unittest.TestCase):
    def test_evaluate_candidates_llm_scoring(self):
        context = {
            "core_problem": "Quantum key distribution protocols",
            "primary_domain": "Quantum Information & Computing",
            "subtopics": ["BB84 Protocol"],
            "key_concepts": ["quantum cryptography", "photon polarization"],
            "seed_criteria": "Foundational QKD protocol paper",
        }
        candidates = [
            {"title": "Weak QKD implementation", "arxiv_id": "2001.00001", "pdf_url": "https://arxiv.org/pdf/2001.00001.pdf"},
            {"title": "Quantum Cryptography: Public Key Distribution and Coin Tossing", "arxiv_id": "2001.00002", "pdf_url": "https://arxiv.org/pdf/2001.00002.pdf"},
        ]
        mock_reply = MagicMock()
        mock_reply.content = json.dumps([
            {"index": 0, "score": 9.8, "reasoning": "Seminal foundation paper"},
            {"index": 1, "score": 6.5, "reasoning": "Practical but narrow"},
        ])
        with patch.object(a0, "chat", return_value=mock_reply):
            ranked = a0.evaluate_candidates(candidates, context)
            self.assertEqual(len(ranked), 2)
            self.assertGreater(ranked[0]["score"], ranked[1]["score"])
            self.assertEqual(ranked[0]["score"], 9.8)
            self.assertEqual(ranked[0]["eval_method"], "llm")
            self.assertEqual(ranked[1]["score"], 6.5)

    def test_evaluate_candidates_heuristic_fallback(self):
        context = {
            "core_problem": "Topological quantum computing with Majorana nanowires",
            "primary_domain": "Condensed Matter Physics",
            "subtopics": ["Majorana Zero Modes"],
            "key_concepts": ["topological superconductivity", "Majorana nanowires"],
            "synonyms": ["Majorana bound states review"],
            "seed_criteria": "Canonical survey paper",
        }
        candidates = [
            {"title": "Arbitrary un-related paper", "year": "2015", "pdf_url": "https://example.com/p1.pdf"},
            {"title": "A Survey of Majorana Nanowires and Topological Superconductivity", "year": "2024", "arxiv_id": "2401.00001", "pdf_url": "https://arxiv.org/pdf/2401.00001.pdf"},
        ]
        with patch.object(a0, "chat", side_effect=Exception("LLM unavailable")):
            ranked = a0.evaluate_candidates(candidates, context)
            self.assertEqual(ranked[0]["arxiv_id"], "2401.00001")
            self.assertGreater(ranked[0]["score"], ranked[1]["score"])
            self.assertEqual(ranked[0]["eval_method"], "heuristic_fallback")


class TestDownloadSeedCascade(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw_patch = patch.object(a0, "RAW_DIR", self.tmp.name)
        self.raw_patch.start()
        self.addCleanup(self.raw_patch.stop)

    def test_download_seed_cascade_cascades_on_failure(self):
        ranked = [
            {"title": "Paper 1 (broken)", "arxiv_id": "2001.00001", "pdf_url": "https://example.com/404.pdf"},
            {"title": "Paper 2 (working)", "arxiv_id": "2001.00002", "pdf_url": "https://example.com/valid.pdf"},
        ]

        def fake_download(url, dest):
            if "2001.00001" in url or "404.pdf" in url:
                return False, "HTTP 404 Not Found"
            with open(dest, "wb") as f:
                f.write(b"%PDF-1.5 valid content")
            return True, None

        with patch.object(a0, "download_pdf", side_effect=fake_download):
            cand, key, dest = a0.download_seed_cascade(ranked)
            self.assertIsNotNone(dest)
            self.assertEqual(cand["arxiv_id"], "2001.00002")
            self.assertTrue(os.path.exists(dest))

    def test_download_seed_cascade_all_fail_returns_none(self):
        ranked = [
            {"title": "Paper 1", "arxiv_id": "2001.00001", "pdf_url": "https://example.com/fail1.pdf"},
            {"title": "Paper 2", "arxiv_id": "2001.00002", "pdf_url": "https://example.com/fail2.pdf"},
        ]
        with patch.object(a0, "download_pdf", return_value=(False, "Connection timeout")):
            cand, key, dest = a0.download_seed_cascade(ranked)
            self.assertIsNone(cand)
            self.assertIsNone(key)
            self.assertIsNone(dest)


class TestDiscoveryTracePersistence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.trace_patch = patch.object(
            a0, "DISCOVERY_TRACES_PATH", os.path.join(self.tmp.name, "discovery_traces.json")
        )
        self.trace_patch.start()
        self.addCleanup(self.trace_patch.stop)

    def test_save_and_get_discovery_trace(self):
        trace_data = {
            "query": "topological quantum computing",
            "context_profile": {"primary_domain": "Condensed Matter Physics"},
            "ranked_candidates": [{"title": "Paper 1", "score": 9.5}],
        }
        a0._save_discovery_trace("topological quantum computing", trace_data)
        loaded = a0.get_discovery_trace("topological quantum computing")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["context_profile"]["primary_domain"], "Condensed Matter Physics")
        self.assertEqual(a0.get_discovery_trace("nonexistent"), None)


class TestCleanTitle(unittest.TestCase):
    """_clean_title is the one gate every title source passes through, so a junk
    string rejected here never becomes a seed's label or its research question.
    Every string below was found as a title in real PDFs in the maintainer's corpus.
    """

    JUNK = [
        "PAPER • OPEN ACCESS",                   # publisher banner
        "Preprint. Under review.",
        "ARTICLE IN PRESS",
        "Submitted 04/08; Published 04/08",
        "ci5c03109 1..21",                            # typesetter job strings
        "GEO-2020-0640 811..823",
        "PII: S0006-291X(02)02324-0",
        "arXiv:1105.3756v3 [cond-mat.supr-con] 24 Aug 2012",
        "https://doi.org/10.1103/PhysRevB.99.045101",
        "Microsoft Word - Manuscript.20240119.docx",  # word-processor export names
        "Microsoft Word - Ahn_Text",
        "GNR_lowT_NNano_4 with figures.doc",
        "2024-9-4",
        "Chapter 27",
        "!\"#$%\"$#&'(&)*\"+,*+-(.#+)/&0&1(.#23\"/(+0'()#2)&#\"*&4(",
    ]

    REAL = [
        "Topological Wires",
        "Anderson transitions",
        "The Hitch Hiker's Guide to the Galaxy",
        "Disorder information from conductance: a quantum inverse problem",
        "Théorie quantique des champs",
        "量子ホール効果の理論",         # Japanese: no spaces between words
        "量子霍尔效应的理论研究",    # Chinese
        "양자 홀 효과 이론",                        # Korean: short syllable words
        # Contain a banner word or start like a journal name, but are titles.
        "aiXiv: A Next-Generation Open Access Ecosystem for Scientific Discovery",
        "Nature of the quantum Hall plateau transition",
        "Science and technology of graphene",
    ]

    def test_junk_titles_are_rejected(self):
        for title in self.JUNK:
            with self.subTest(title=title):
                self.assertIsNone(a0._clean_title(title))

    def test_real_titles_are_kept(self):
        for title in self.REAL:
            with self.subTest(title=title):
                self.assertEqual(a0._clean_title(title), title)


try:
    import fitz
except ImportError:  # CI installs requirements-test.txt only
    fitz = None


@unittest.skipIf(fitz is None, "PyMuPDF not installed")
class TestInspectPdfTitle(unittest.TestCase):
    """Title choice on real PDF structure: metadata first, then the largest text
    on page 1, then the first plausible line."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _pdf(self, lines, meta_title=None):
        """Draw (text, fontsize, y[, x]) lines on page 1 and return the file path."""
        doc = fitz.open()
        page = doc.new_page()
        for text, size, y, *x in lines:
            page.insert_text((x[0] if x else 72, y), text, fontsize=size)
        if meta_title is not None:
            doc.set_metadata({"title": meta_title})
        path = os.path.join(self.tmp.name, "paper.pdf")
        doc.save(path)
        doc.close()
        return path

    def test_junk_metadata_title_gives_way_to_the_largest_text_on_page_one(self):
        path = self._pdf(
            [
                ("PAPER - OPEN ACCESS", 24, 60),            # biggest, but a banner
                ("Disorder information from", 18, 100),     # the title, wrapped
                ("conductance: a quantum inverse problem", 18, 124),
                ("We study the conductance of disordered wires.", 10, 200),
            ],
            meta_title="ci5c03109 1..21",
        )
        title, _doi, _arxiv = a0._inspect_pdf(path)
        self.assertEqual(title, "Disorder information from conductance: a quantum inverse problem")

    def test_a_sound_metadata_title_is_kept(self):
        path = self._pdf(
            [("Some Much Larger Heading Text", 24, 60), ("body text here", 10, 120)],
            meta_title="Quantum Hall plateaus in graphene",
        )
        title, _doi, _arxiv = a0._inspect_pdf(path)
        self.assertEqual(title, "Quantum Hall plateaus in graphene")

    def test_junk_metadata_and_no_text_gives_no_title(self):
        path = self._pdf([], meta_title="ci5c03109 1..21")
        title, _doi, _arxiv = a0._inspect_pdf(path)
        self.assertIsNone(title)

    def test_spans_of_one_line_join_without_added_spaces(self):
        # "MoS", a smaller subscript "2" and " nanoribbons" are three spans of one
        # line. Joining them must not turn MoS2 into "MoS 2".
        font = fitz.Font("helv")
        head = "Electronic transport in disordered MoS"
        x_sub = 72 + font.text_length(head, fontsize=18)
        x_tail = x_sub + font.text_length("2", fontsize=12)
        path = self._pdf([(head, 18, 100), ("2", 12, 104, x_sub), (" nanoribbons", 18, 100, x_tail)])
        title, _doi, _arxiv = a0._inspect_pdf(path)
        self.assertEqual(title, "Electronic transport in disordered MoS2 nanoribbons")

    def test_body_text_is_never_merged_into_the_title(self):
        # No heading stands out: every line is the same size. The largest-text
        # step must not swallow the page; the first line wins, as before.
        lines = [("Anderson localization in disordered wires", 11, 72)]
        lines += [(f"Body sentence number {i} continues the argument at length.", 11, 72 + 14 * i)
                  for i in range(1, 21)]
        title, _doi, _arxiv = a0._inspect_pdf(self._pdf(lines))
        self.assertEqual(title, "Anderson localization in disordered wires")


class TestSeedAlreadyInCorpus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.corpus_pdf = os.path.join(self.tmp.name, "existing_corpus.pdf")
        with open(self.corpus_pdf, "wb") as f:
            f.write(b"%PDF-1.4 corpus seed bytes")

        self.index_path = os.path.join(self.tmp.name, "paper_index.json")
        self.idx = PaperIndex(self.index_path)
        self.entry = PaperEntry(
            document="doi_10.1038_nature05180.pdf",
            path=self.corpus_pdf,
            dois=("10.1038/nature05180",),
        )
        self.idx.add(self.entry)
        self.idx.save()

        self.raw_dir = os.path.join(self.tmp.name, "raw")
        os.makedirs(self.raw_dir, exist_ok=True)
        self.seed_path = os.path.join(self.tmp.name, "seed_papers.json")

        self.patches = [
            patch.object(a0, "RAW_DIR", self.raw_dir),
            patch.object(a0, "SEED_PAPERS_PATH", self.seed_path),
            patch.object(a0, "PAPER_INDEX_PATH", self.index_path),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def test_seed_candidate_in_corpus_is_not_downloaded(self):
        cand = {
            "doi": "10.1038/nature05180",
            "pdf_url": "https://example.com/paper.pdf",
            "title": "Half-metallic graphene nanoribbons",
        }
        with patch.object(a0, "download_pdf") as mock_download:
            ret_cand, key, path = a0.download_seed_cascade([cand], force=False)
            expected_dest = os.path.join(self.raw_dir, a0.filename_for(key))
            self.assertEqual(path, expected_dest)
            self.assertTrue(os.path.exists(expected_dest))
            with open(expected_dest, "rb") as f:
                self.assertEqual(f.read(), b"%PDF-1.4 corpus seed bytes")
            self.assertEqual(ret_cand["download_status"], "in_corpus")
            mock_download.assert_not_called()

    def test_force_downloads_even_when_in_corpus(self):
        cand = {
            "doi": "10.1038/nature05180",
            "pdf_url": "https://example.com/paper.pdf",
            "title": "Half-metallic graphene nanoribbons",
        }
        with patch.object(a0, "download_pdf", return_value=(True, None)) as mock_download:
            ret_cand, key, path = a0.download_seed_cascade([cand], force=True)
            self.assertEqual(mock_download.call_count, 1)

    def test_manual_url_seed_in_corpus_is_not_downloaded(self):
        with patch.object(a0, "download_pdf") as mock_download:
            path = a0._download_and_record(
                "q", "doi:10.1038/nature05180", "https://example.com/paper.pdf", {}, force=False
            )
            expected_dest = os.path.join(self.raw_dir, a0.filename_for("doi:10.1038/nature05180"))
            self.assertEqual(path, expected_dest)
            self.assertTrue(os.path.exists(expected_dest))
            with open(expected_dest, "rb") as f:
                self.assertEqual(f.read(), b"%PDF-1.4 corpus seed bytes")
            mock_download.assert_not_called()

    def test_corpus_seed_is_visible_to_the_extractor(self):
        cand = {
            "doi": "10.1038/nature05180",
            "pdf_url": "https://example.com/paper.pdf",
            "title": "Half-metallic graphene nanoribbons",
        }
        with patch.object(a0, "download_pdf") as mock_download:
            ret_cand, key, dest = a0.download_seed_cascade([cand], force=False)
            import glob
            self.assertEqual(glob.glob(os.path.join(self.raw_dir, "*.pdf")), [dest])
            mock_download.assert_not_called()


class TestKeywordAndQueryOptimization(unittest.TestCase):
    def test_domain_sensitive_words_and_symbols_preserved_across_domains(self):
        # Content words like 'research', 'analysis', 'conditions', 'systems', 'equation',
        # and 2-char symbols like 'pH' / 'Fe' must never be stripped by static stopword lists.
        for domain_query in (
            "operations research",
            "functional analysis",
            "boundary conditions in open quantum systems",
            "Boltzmann transport equation",
            "Fe corrosion at low pH",
        ):
            cleaned = a0._clean_search_query(domain_query, max_words=6)
            for expected in ("research", "analysis", "conditions", "systems", "equation", "Fe", "pH"):
                if expected.lower() in domain_query.lower():
                    self.assertIn(expected.lower(), cleaned.lower())

        # Redundant parenthetical acronyms are still deduplicated cleanly
        self.assertEqual(
            a0._sanitize_llm_query("Large Language Models (LLMs) open quantum systems", max_words=6),
            "Large Language Models open quantum systems",
        )

    def test_construct_initial_query_uses_required_facets_and_key_concepts(self):
        # Agent-extracted required_facets drive multi-pillar synthesis when initial_query is absent
        profile_facets = {
            "raw_query": "novelty discovery using LLMs",
            "core_problem": "Systematic identification and generation of novel scientific ideas",
            "required_facets": [["novelty detection", "idea generation"], ["large language models", "LLMs"]],
            "key_concepts": ["Novelty Detection", "Generative Language Models"],
            "subtopics": ["Automated Scientific Discovery"],
        }
        q1 = a0._construct_initial_query(profile_facets)
        self.assertIn("novelty", q1.lower())
        self.assertIn("language", q1.lower())

        # Offline fallback without required_facets uses key_concepts + raw_query
        profile_nano = {
            "raw_query": "nano fluid metallic",
            "core_problem": "Dispersion of metallic nanoparticles in base fluids",
            "key_concepts": ["Thermal conductivity enhancement", "Brownian motion"],
            "subtopics": ["Metallic Nanofluids"],
        }
        q3 = a0._construct_initial_query(profile_nano)
        self.assertIn("metallic", q3.lower())
        self.assertIn("thermal", q3.lower())

    def test_construct_initial_query_trusts_agent_initial_query_verbatim(self):
        profile_agent = {
            "raw_query": "open quantum systems with boundary conditions",
            "core_problem": "Non-equilibrium steady states",
            "initial_query": "open quantum systems boundary conditions",
            "key_concepts": ["Lindblad master equation"],
        }
        self.assertEqual(
            a0._construct_initial_query(profile_agent),
            "open quantum systems boundary conditions",
        )

        # Agent-defined synonym pillars score cross-terminology titles accurately
        profile_syn_pillars = {
            "core_problem": "Flow matching in mesoscopic transport",
            "required_facets": [
                ["flow matching", "continuous normalizing flows"],
                ["quantum transport", "mesoscopic conductance"],
            ],
            "key_concepts": ["Flow Matching", "Quantum Transport"],
        }
        synonym_bridge = {
            "title": "Continuous Normalizing Flows for Mesoscopic Conductance",
            "year": 2025,
            "arxiv_id": "2501.00001",
        }
        single_pillar_survey = {
            "title": "Flow Matching for Tabular Data: A Survey",
            "year": 2025,
            "arxiv_id": "2502.17119",
        }
        s_bridge, _ = a0._heuristic_score_candidate(synonym_bridge, profile_syn_pillars)
        s_single, _ = a0._heuristic_score_candidate(single_pillar_survey, profile_syn_pillars)
        self.assertGreater(s_bridge, s_single)

    def test_iterative_search_prevents_duplicate_queries_across_iterations(self):
        context = {
            "raw_query": "diffusion models in sensor design",
            "core_problem": "Generative diffusion models for sensor design",
            "primary_domain": "Machine Learning & Artificial Intelligence",
            "subtopics": ["Photonic Sensors", "Inverse Design"],
            "key_concepts": ["Diffusion Probabilistic Models", "Sensor Optimization", "Physics-Informed Neural Networks"],
            "synonyms": ["generative sensor inverse design", "metamaterial sensor synthesis"],
            "ideal_paper_type": "methodological_benchmark",
            "seed_criteria": "Foundational benchmark",
        }
        captured_queries = []
        captured_prompts = []

        def mock_provider(query, limit):
            captured_queries.append(query)
            return [{"title": f"Paper for {query}", "arxiv_id": f"2401.0000{len(captured_queries)}", "pdf_url": "https://arxiv.org/pdf/2401.00001.pdf"}]

        # Mock LLM returning the EXACT same refined_query on both Iteration 2 and Iteration 3
        dup_reply = MagicMock()
        dup_reply.content = json.dumps({"refined_query": "diffusion models sensor inverse design", "gap_analysis": "gap"})

        def mock_chat(messages, **kwargs):
            captured_prompts.append(" ".join(m.get("content", "") for m in messages))
            return dup_reply

        with patch.dict(a0._PROVIDERS, {"arxiv": mock_provider}, clear=True), \
             patch.object(a0, "chat", side_effect=mock_chat):
            _, trace = a0.iterative_search(context, providers=["arxiv"], limit=3)

        self.assertEqual(len(captured_queries), 3)
        # All 3 executed queries must have distinct stem sets
        stem_sets = [frozenset(a0._query_stem_set(q)) for q in captured_queries]
        self.assertEqual(len(set(stem_sets)), 3, f"Expected 3 distinct queries, got: {captured_queries}")
        self.assertEqual(trace["iterations"][2]["query_source"], "duplicate_guard_fallback")
        # Iteration 3 prompt must explicitly list prior executed queries
        self.assertIn("diffusion models sensor inverse design", captured_prompts[-1])

    def test_arxiv_conjunctive_search_and_broad_fallback(self):
        empty_atom = b'<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'
        hit_atom = (
            b'<?xml version="1.0" encoding="UTF-8"?>'
            b'<feed xmlns="http://www.w3.org/2005/Atom">'
            b'<entry><id>http://arxiv.org/abs/2401.12345v1</id>'
            b'<title>Diffusion Sensor Design</title>'
            b'<published>2024-01-15T00:00:00Z</published>'
            b'<link title="pdf" href="http://arxiv.org/pdf/2401.12345v1"/></entry>'
            b'</feed>'
        )
        r_empty = MagicMock(content=empty_atom)
        r_empty.raise_for_status = MagicMock()
        r_hit = MagicMock(content=hit_atom)
        r_hit.raise_for_status = MagicMock()

        with patch.object(a0.requests, "get", side_effect=[r_empty, r_hit]) as mock_get:
            res = a0._search_arxiv("diffusion sensor inverse design", limit=5)

        self.assertEqual(len(res), 1)
        self.assertEqual(mock_get.call_count, 2)
        first_sq = mock_get.call_args_list[0].kwargs["params"]["search_query"]
        second_sq = mock_get.call_args_list[1].kwargs["params"]["search_query"]
        self.assertEqual(first_sq, "all:diffusion AND all:sensor AND all:inverse AND all:design")
        self.assertEqual(second_sq, "all:diffusion sensor inverse design")

    def test_heuristic_score_acronym_stem_and_citation_beats_offtopic_benchmark(self):
        context = {
            "raw_query": "How can large language models generate novel scientific ideas and research directions?",
            "core_problem": "Systematic methodologies for Large Language Models to generate novel scientific hypotheses",
            "key_concepts": ["Large Language Models", "Novelty Generation", "Scientific Discovery"],
            "subtopics": ["AI for Discovery"],
        }
        landmark = {
            "title": "Can LLMs Generate Novel Research Ideas? A Large-Scale Human Study with 100+ NLP Researchers",
            "year": 2024,
            "citation_count": 320,
            "doi": "10.48550/arxiv.2409.04109",
            "pdf_url": "https://arxiv.org/pdf/2409.04109.pdf",
        }
        offtopic_bench = {
            "title": "FEM-Bench: A Structured Scientific Reasoning Benchmark for Evaluating Code-Generating LLMs",
            "year": 2025,
            "citation_count": 0,
            "arxiv_id": "2512.20732",
            "pdf_url": "https://arxiv.org/pdf/2512.20732.pdf",
        }
        s_landmark, _ = a0._heuristic_score_candidate(landmark, context)
        s_offtopic, _ = a0._heuristic_score_candidate(offtopic_bench, context)
        self.assertGreater(s_landmark, s_offtopic)

    def test_candidate_pool_merges_citation_count_across_providers(self):
        pool = a0.CandidatePool()
        pool.add({"title": "ResearchAgent", "arxiv_id": "2404.07738", "citation_count": None}, provider="arxiv")
        pool.add({"title": "ResearchAgent", "arxiv_id": "2404.07738", "citation_count": 145}, provider="openalex")
        merged = pool.to_list()
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["citation_count"], 145)

    def test_evaluate_candidates_prevents_omitted_heuristic_outranking_llm_top_pick(self):
        context = {
            "core_problem": "Large language models for scientific idea generation",
            "primary_domain": "Machine Learning",
            "subtopics": ["Scientific Discovery"],
            "key_concepts": ["Large Language Models", "Scientific Discovery", "Idea Generation"],
            "seed_criteria": "Foundational ideation framework",
        }
        # C1 gets a very high heuristic score ("Survey" + all concepts + 2025), C2 gets slightly lower heuristic
        c_narrow = {
            "title": "Large Language Models Scientific Discovery Benchmark",
            "arxiv_id": "2504.10415",
            "year": 2025,
            "hit_count": 2,
            "pdf_url": "https://arxiv.org/pdf/2504.10415.pdf",
        }
        c_best = {
            "title": "ResearchAgent: Iterative Research Idea Generation over Scientific Literature with LLMs",
            "arxiv_id": "2404.07738",
            "year": 2024,
            "citation_count": 120,
            "pdf_url": "https://arxiv.org/pdf/2404.07738.pdf",
        }
        # LLM scores C2 at 9.7, and omits C1 completely!
        partial_reply = MagicMock()
        partial_reply.content = json.dumps([
            {"id": "C2", "score": 9.7, "reasoning": "Directly addresses iterative research idea generation."},
        ])
        with patch.object(a0, "chat", return_value=partial_reply):
            ranked = a0.evaluate_candidates([c_narrow, c_best], context)

        self.assertEqual(ranked[0]["arxiv_id"], "2404.07738")
        self.assertEqual(ranked[0]["eval_method"], "llm")
        self.assertEqual(ranked[0]["score"], 9.7)
        self.assertLess(ranked[1]["score"], ranked[0]["score"])

    def test_multi_facet_intersection_prevents_single_facet_survey_hijacking(self):
        # Cross-disciplinary query "<Method A> in <Domain B>"
        profile = a0._heuristic_context("flow matching models in quantum transport")
        # Verify heuristic context preserves full domain clause without single-word explosion
        self.assertIn("flow matching models", [c.lower() for c in profile["key_concepts"]])
        self.assertNotIn("flow", [c.lower() for c in profile["key_concepts"]])
        self.assertIn("quantum transport", [c.lower() for c in profile["key_concepts"]])
        # Verify fallback Iter 3 retains both facets
        q3_fb = a0._fallback_query_iter3(profile)
        self.assertIn("flow", q3_fb.lower())
        self.assertIn("quantum", q3_fb.lower())

        single_facet_survey = {
            "title": "Diffusion and Flow Matching Models for Tabular Data: A Survey",
            "year": 2025,
            "citation_count": 50,
            "arxiv_id": "2502.17119",
            "pdf_url": "https://arxiv.org/pdf/2502.17119.pdf",
        }
        cross_facet_paper = {
            "title": "Intrinsic Flow Matching on Quantum Pure-State Manifolds with Phase-Aligned Transport",
            "year": 2026,
            "citation_count": 0,
            "arxiv_id": "2606.21256",
            "pdf_url": "https://arxiv.org/pdf/2606.21256.pdf",
        }
        cross_facet_paper_2 = {
            "title": "Quantum Flow Matching",
            "year": 2026,
            "citation_count": 11,
            "doi": "10.1103/s6zj-vzdp",
            "pdf_url": "https://arxiv.org/pdf/2508.12413.pdf",
        }
        s_tabular, _ = a0._heuristic_score_candidate(single_facet_survey, profile)
        s_ifm, _ = a0._heuristic_score_candidate(cross_facet_paper, profile)
        s_qfm, _ = a0._heuristic_score_candidate(cross_facet_paper_2, profile)
        self.assertGreater(s_ifm, s_tabular)
        self.assertGreater(s_qfm, s_tabular)


class TestAgent0AdvancedOptimizations(unittest.TestCase):
    """Tests for abstract extraction/scoring, parallel providers + S2 circuit breaker,
    preprint<->journal dedup, and multi-seed top_k discovery."""

    def test_abstract_extraction_across_all_three_providers(self):
        # 1. OpenAlex abstract_inverted_index + DataCite arXiv DOI parsing
        oa_payload = {
            "results": [
                {
                    "display_name": "Quantum Flow Matching",
                    "doi": "https://doi.org/10.48550/arxiv.2508.12413",
                    "publication_year": 2025,
                    "cited_by_count": 14,
                    "abstract_inverted_index": {
                        "We": [0], "introduce": [1], "quantum": [2, 6],
                        "flow": [3], "matching": [4], "for": [5], "transport.": [7],
                    },
                    "authorships": [{"author": {"display_name": "Jane Doe"}}],
                    "best_oa_location": {"pdf_url": "https://arxiv.org/pdf/2508.12413.pdf"},
                }
            ]
        }
        oa_out = a0._parse_openalex_works(oa_payload)
        self.assertEqual(len(oa_out), 1)
        self.assertEqual(oa_out[0]["arxiv_id"], "2508.12413")
        self.assertEqual(oa_out[0]["abstract"], "We introduce quantum flow matching for quantum transport.")

        # 2. arXiv XML <summary>
        arxiv_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>http://arxiv.org/abs/2606.21256v1</id>
            <title>Intrinsic Flow Matching</title>
            <summary>  Phase-aligned   transport on quantum pure-state manifolds.  </summary>
            <published>2026-06-15T00:00:00Z</published>
            <author><name>Alice Smith</name></author>
            <link title="pdf" href="http://arxiv.org/pdf/2606.21256v1" />
          </entry>
        </feed>"""
        arx_out = a0._parse_arxiv_entries(arxiv_xml)
        self.assertEqual(len(arx_out), 1)
        self.assertEqual(arx_out[0]["abstract"], "Phase-aligned transport on quantum pure-state manifolds.")

        # 3. Semantic Scholar abstract field + DataCite arXiv fallback
        s2_resp = MagicMock(status_code=200)
        s2_resp.raise_for_status = MagicMock()
        s2_resp.json.return_value = {
            "data": [{
                "title": "Flow Matching in Open Quantum Systems",
                "year": 2026,
                "citationCount": 9,
                "abstract": "Abstract: Continuous normalizing flows for Lindblad quantum transport.",
                "authors": [{"name": "Bob Lee"}],
                "externalIds": {"DOI": "10.48550/arXiv.2601.00042"},
                "openAccessPdf": {"url": "https://arxiv.org/pdf/2601.00042.pdf"},
            }]
        }
        with patch.object(a0.requests, "get", return_value=s2_resp) as mock_get:
            s2_out = a0._search_semanticscholar("flow matching quantum", limit=5)
        self.assertIn("abstract", mock_get.call_args.kwargs["params"]["fields"])
        self.assertEqual(s2_out[0]["arxiv_id"], "2601.00042")
        self.assertEqual(s2_out[0]["abstract"], "Continuous normalizing flows for Lindblad quantum transport.")

    def test_abstract_rescues_second_pillar_and_flows_into_llm_eval_prompt(self):
        context = {
            "raw_query": "flow matching models in quantum transport",
            "core_problem": "flow matching models in quantum transport",
            "primary_domain": "Physics",
            "subtopics": ["Flow Matching", "Quantum Transport"],
            "key_concepts": ["flow matching", "quantum transport"],
            "required_facets": [["flow matching"], ["quantum transport"]],
            "seed_criteria": "Foundational work bridging both fields.",
        }
        # Paper whose coined title only names pillar 1, while abstract explicitly covers pillar 2
        c_abstract_match = {
            "title": "PhaseFlow: Continuous Flow Matching Architectures",
            "abstract": "We apply flow matching models to non-equilibrium quantum transport in mesoscopic junctions.",
            "year": 2026,
            "arxiv_id": "2605.11111",
            "pdf_url": "https://arxiv.org/pdf/2605.11111.pdf",
        }
        # Pure tabular survey: neither title nor abstract covers quantum transport
        c_offtopic_survey = {
            "title": "Flow Matching Models for Tabular Data: A Survey",
            "abstract": "A comprehensive survey of diffusion and flow matching for tabular datasets.",
            "year": 2026,
            "citation_count": 40,
            "arxiv_id": "2605.22222",
            "pdf_url": "https://arxiv.org/pdf/2605.22222.pdf",
        }
        # Title covers both pillars directly -> should still outrank abstract-only match
        c_both_in_title = {
            "title": "Flow Matching for Quantum Transport",
            "abstract": "We apply flow matching models to non-equilibrium quantum transport in mesoscopic junctions.",
            "year": 2026,
            "arxiv_id": "2605.33333",
            "pdf_url": "https://arxiv.org/pdf/2605.33333.pdf",
        }
        s_abs, _ = a0._heuristic_score_candidate(c_abstract_match, context)
        s_off, _ = a0._heuristic_score_candidate(c_offtopic_survey, context)
        s_title, _ = a0._heuristic_score_candidate(c_both_in_title, context)
        self.assertGreater(s_abs, s_off)
        self.assertGreater(s_title, s_abs)

        captured_prompts = []

        def fake_chat(messages, **kwargs):
            captured_prompts.append(messages[-1]["content"])
            rep = MagicMock()
            rep.content = json.dumps([
                {"id": "C1", "score": 9.2, "reasoning": "Covers both pillars in title and abstract."},
                {"id": "C2", "score": 8.4, "reasoning": "Abstract connects flow matching to quantum transport."},
            ])
            return rep

        with patch.object(a0, "chat", side_effect=fake_chat):
            a0.evaluate_candidates([c_both_in_title, c_abstract_match], context)

        self.assertEqual(len(captured_prompts), 1)
        self.assertIn("Abstract: We apply flow matching models to non-equilibrium quantum transport", captured_prompts[0])

    def test_preprint_and_journal_version_dedup_across_publication_year_lag(self):
        pool = a0.CandidatePool()
        preprint = {
            "title": "Quantum Flow Matching",
            "doi": "10.48550/arXiv.2508.12413",
            "arxiv_id": "2508.12413",
            "authors": ["Ada Lovelace", "Alan Turing"],
            "year": 2025,
            "citation_count": 8,
            "abstract": "Short preprint abstract.",
            "pdf_url": "https://arxiv.org/pdf/2508.12413.pdf",
        }
        journal = {
            "title": "Quantum Flow Matching",
            "doi": "https://doi.org/10.1103/s6zj-vzdp",
            "arxiv_id": None,
            "authors": ["Ada Lovelace", "Alan Turing", "Grace Hopper"],
            "year": 2026,
            "citation_count": 11,
            "abstract": "Extended published Physical Review abstract detailing quantum transport manifolds.",
            "pdf_url": "https://journals.aps.org/prx/pdf/10.1103/s6zj-vzdp",
        }
        # Unrelated paper 20 years earlier with same title & author surname must NOT merge
        ancient = {
            "title": "Quantum Flow Matching",
            "doi": "10.1000/old.2005",
            "authors": ["Ada Lovelace"],
            "year": 2005,
            "pdf_url": "https://example.org/old.pdf",
        }

        self.assertTrue(pool.add(preprint, provider="arxiv", iteration=1))
        self.assertFalse(pool.add(journal, provider="openalex", iteration=1))
        self.assertTrue(pool.add(ancient, provider="openalex", iteration=2))

        merged = pool.to_list()
        self.assertEqual(len(merged), 2)
        qfm = merged[0]
        self.assertEqual(qfm["doi"], "https://doi.org/10.1103/s6zj-vzdp")
        self.assertEqual(qfm["arxiv_id"], "2508.12413")
        self.assertEqual(qfm["citation_count"], 11)
        self.assertEqual(qfm["pdf_url"], "https://arxiv.org/pdf/2508.12413.pdf")
        self.assertIn("https://journals.aps.org/prx/pdf/10.1103/s6zj-vzdp", qfm["all_pdf_urls"])
        self.assertIn("Extended published Physical Review abstract", qfm["abstract"])

    def test_parallel_provider_fanout_and_s2_429_circuit_breaker(self):
        context = a0._heuristic_context("flow matching models in quantum transport")
        s2_calls = 0

        def slow_arxiv(q, lim):
            time.sleep(0.08)
            return [{"title": f"arXiv {q}", "arxiv_id": f"2601.{abs(hash(q)) % 90000:05d}", "pdf_url": "https://arxiv.org/pdf/2601.00001.pdf"}]

        def slow_openalex(q, lim):
            time.sleep(0.08)
            return [{"title": f"OA {q}", "doi": f"10.1000/{abs(hash(q)) % 90000}", "pdf_url": "https://oa.org/paper.pdf"}]

        def failing_s2(q, lim):
            nonlocal s2_calls
            s2_calls += 1
            resp = MagicMock(status_code=429)
            err = a0.requests.HTTPError("429 Client Error: Too Many Requests")
            err.response = resp
            raise err

        t0 = time.monotonic()
        with patch.object(a0, "S2_API_KEY", None), \
             patch.object(a0, "chat", side_effect=RuntimeError("offline")), \
             patch.dict(a0._PROVIDERS, {"arxiv": slow_arxiv, "openalex": slow_openalex, "semanticscholar": failing_s2}, clear=True):
            _, trace = a0.iterative_search(context, providers=["arxiv", "openalex", "semanticscholar"], limit=3)
        elapsed = time.monotonic() - t0

        # Keyless S2 hit 429 in Iter 1 -> circuit breaker skips it in Iter 2 and Iter 3
        self.assertEqual(s2_calls, 1)
        self.assertEqual(trace["iterations"][0]["provider_results"]["semanticscholar"]["status"], "error")
        self.assertEqual(trace["iterations"][1]["provider_results"]["semanticscholar"]["status"], "skipped_rate_limited")
        self.assertEqual(trace["iterations"][2]["provider_results"]["semanticscholar"]["status"], "skipped_rate_limited")
        # 3 iterations x max(0.08, 0.08) ~= 0.24s (serial would be >= 0.48s)
        self.assertLess(elapsed, 0.45)

    def test_multi_seed_download_cascade_and_discover_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = os.path.join(tmp, "raw")
            seeds_path = os.path.join(tmp, "seed_papers.json")
            traces_path = os.path.join(tmp, "discovery_traces.json")
            idx_path = os.path.join(tmp, "paper_index.json")

            cands = [
                {
                    "title": "Seed Paper One",
                    "arxiv_id": "2601.00001",
                    "pdf_url": "https://bad.example.org/broken.pdf",
                    "all_pdf_urls": ["https://bad.example.org/broken.pdf", "https://good.example.org/seed1.pdf"],
                    "score": 9.5,
                },
                {
                    "title": "Seed Paper One",  # Duplicate folded title with different key -> skipped
                    "doi": "10.1000/dup.one",
                    "pdf_url": "https://good.example.org/dup.pdf",
                    "score": 9.4,
                },
                {
                    "title": "Seed Paper Two",
                    "arxiv_id": "2601.00002",
                    "pdf_url": "https://good.example.org/seed2.pdf",
                    "score": 9.0,
                },
                {
                    "title": "Seed Paper Three",
                    "arxiv_id": "2601.00003",
                    "pdf_url": "https://good.example.org/seed3.pdf",
                    "score": 8.5,
                },
            ]

            def fake_download(url, dest):
                if "broken.pdf" in url:
                    return False, "HTTP 404"
                with open(dest, "wb") as f:
                    f.write(b"%PDF-1.4\nfake")
                return True, None

            with patch.object(a0, "RAW_DIR", raw_dir), \
                 patch.object(a0, "SEED_PAPERS_PATH", seeds_path), \
                 patch.object(a0, "DISCOVERY_TRACES_PATH", traces_path), \
                 patch.object(a0, "PAPER_INDEX_PATH", idx_path), \
                 patch.object(a0, "download_pdf", side_effect=fake_download):
                got = a0.download_seeds_cascade(cands, top_k=3, force=True)
                self.assertEqual(len(got), 3)
                self.assertEqual([k for _, k, _ in got], ["arxiv:2601.00001", "arxiv:2601.00002", "arxiv:2601.00003"])
                # Verify alternate URL fallback worked for candidate #1
                self.assertEqual(got[0][0]["pdf_url"], "https://good.example.org/seed1.pdf")

                # Verify discover_seeds persists additional_seeds + selected_seeds and caches cleanly
                with patch.object(a0, "formulate_context", return_value=a0._heuristic_context("quantum flow matching")), \
                     patch.object(a0, "iterative_search", return_value=(cands, {"iterations": []})) as mock_search, \
                     patch.object(a0, "evaluate_candidates", return_value=cands):
                    paths = a0.discover_seeds("quantum flow matching", top_k=2, force=True)
                    self.assertEqual(len(paths), 2)
                    seed_rec = a0.get_seed("quantum flow matching")
                    self.assertEqual(len(seed_rec["additional_seeds"]), 1)
                    trace_rec = a0.get_discovery_trace("quantum flow matching")
                    self.assertEqual(len(trace_rec["selected_seeds"]), 2)

                    # Second call with force=False hits cache without re-searching
                    cached = a0.discover_seeds("quantum flow matching", top_k=2, force=False)
                    self.assertEqual(cached, paths)
                    self.assertEqual(mock_search.call_count, 1)


if __name__ == "__main__":
    unittest.main()
