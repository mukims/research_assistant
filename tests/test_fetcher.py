"""Tests for Agent 2's paper naming and Agent 3's manifest parsing.

Filenames are how the fetcher decides whether it already has a paper. They used
to embed the citation's position in the fetch queue, which is recomputed every
run, so the same work downloaded under a new name each time its reference string
was spelled differently — 21 of the 167 PDFs in the working corpus were
byte-identical duplicates of another file.

fetch_papers() names files with filename_for(source_key(ref)) — TestPaperFilename
exercises that real path directly. An earlier draft carried a standalone naming
function with its own tests; nothing in production ever called it, so it and
its tests were deleted rather than kept as false coverage.

TestManifestParsing and TestFetchPapersSuccessRecord cover the schema wiring
that replaced Agent 3's legacy-manifest-shape shim: `_pdfs_from_manifest` now
builds a `schemas.DownloadedPaper` from each record instead of guessing at the
manifest's shape, and Agent 2's success path must populate every field that
schema declares (`provider` and `fetched_at` in particular did not exist prior
to this schema wiring).
"""

import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from research_assistant.agents import agent2_fetcher
from research_assistant.schemas import DownloadedPaper
from research_assistant.shared.fetch import filename_for
from research_assistant.shared.paper_index import PaperEntry, PaperIndex
from research_assistant.shared.source_key import source_key


class TestArxivQueryTitle(unittest.TestCase):
    """arXiv's title index is matched as an exact phrase, so anything the
    metadata carries that the arXiv title does not — MathML from Crossref,
    HTML entities, a trailing period — makes the paper unfindable. 15 of the
    369 recorded fetch failures have raw <mml:math> in the title."""

    def test_mathml_and_entities_are_stripped(self):
        title = ('The <mml:math xmlns:mml="http://www.w3.org/1998/Math/MathML">'
                 '<mml:msub><mml:mi>T</mml:mi></mml:msub></mml:math> matrix &amp; its use')
        self.assertEqual(agent2_fetcher.arxiv_query_title(title), "The T matrix & its use")

    def test_inline_formatting_closes_up_but_block_markup_separates(self):
        """A subscript is part of the word — "WS<sub>2</sub>" is WS2 on arXiv,
        not "WS 2" — while a MathML block stands between two words."""
        self.assertEqual(
            agent2_fetcher.arxiv_query_title("Electrical properties of tungstenite (WS<sub>2</sub>) crystals"),
            "Electrical properties of tungstenite (WS2) crystals")
        self.assertEqual(agent2_fetcher.arxiv_query_title("MoS<sub>2</sub>/Gold <i>ab</i>-initio"),
                         "MoS2/Gold ab-initio")
        self.assertEqual(agent2_fetcher.arxiv_query_title("The <mml:math><mml:mi>S</mml:mi></mml:math> matrix"),
                         "The S matrix")

    def test_a_clean_title_is_unchanged_apart_from_spacing(self):
        self.assertEqual(
            agent2_fetcher.arxiv_query_title("  Disorder and electronic  transport in graphene  "),
            "Disorder and electronic transport in graphene")

    def test_double_quotes_are_dropped_so_they_cannot_break_the_phrase(self):
        # The query is ti:"<title>"; an embedded quote would terminate it early.
        self.assertEqual(agent2_fetcher.arxiv_query_title('A "quoted" phrase'), "A quoted phrase")

    def test_a_title_that_is_only_markup_yields_nothing(self):
        self.assertEqual(agent2_fetcher.arxiv_query_title("<mml:math><mml:mi>x</mml:mi></mml:math>"), "x")
        self.assertEqual(agent2_fetcher.arxiv_query_title("<br/>"), "")
        self.assertEqual(agent2_fetcher.arxiv_query_title(None), "")

    def test_try_arxiv_searches_the_cleaned_title(self):
        seen = {}

        class _Res:
            status_code = 200
            content = b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
            def raise_for_status(self): pass

        def fake_get(url, **kw):
            seen["url"] = url
            return _Res()

        with patch.object(agent2_fetcher.requests, "get", side_effect=fake_get):
            ok, reason = agent2_fetcher.try_arxiv({"title": "The <mml:mi>T</mml:mi> matrix"}, "/tmp/x.pdf")
        self.assertFalse(ok)
        self.assertEqual(reason, "not found on arXiv")
        self.assertIn("The%20T%20matrix", seen["url"])
        self.assertNotIn("mml", seen["url"])

    def test_a_title_of_pure_markup_falls_back_to_the_raw_reference(self):
        seen = {}

        class _Res:
            status_code = 200
            content = b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
            def raise_for_status(self): pass

        with patch.object(agent2_fetcher.requests, "get", side_effect=lambda url, **kw: (seen.__setitem__("url", url), _Res())[1]):
            agent2_fetcher.try_arxiv({"title": "<br/>", "raw_reference": "Smith, A useful paper, Phys Rev 2019"}, "/tmp/x.pdf")
        self.assertIn("Smith", seen["url"])


class TestPaperFilename(unittest.TestCase):
    """filename_for(source_key(ref)) is what fetch_papers() actually calls to
    build a paper's destination path — these tests exercise that real path,
    not a stand-alone naming function nothing else calls."""

    def test_same_doi_gives_same_name_regardless_of_queue_position(self):
        """The property the old scheme lacked: identity, not fetch order."""
        a = {
            "title": "Half-metallic graphene nanoribbons",
            "doi": "10.1038/nature05180",
            "doi_confidence": "high",
            "raw_reference": "Son, Y. et al. Half-metallic graphene nanoribbons. Nature 2006.",
            "source_file": "seed.pdf",
        }
        b = {
            "title": "Half-metallic graphene nanoribbons",
            "doi": "10.1038/nature05180",
            "doi_confidence": "high",
            "raw_reference": "Y. Son et al., Nature 444, 347 (2006).",
            "source_file": "other.pdf",
        }
        self.assertEqual(filename_for(source_key(a)), filename_for(source_key(b)))

    def test_title_capitalisation_does_not_split_one_paper(self):
        """With no DOI, identity falls back to the folded-title hash, which
        lowercases before hashing — capitalisation must not create a second
        file for the same work."""
        a = {"title": "Half-metallic graphene nanoribbons", "raw_reference": "x", "source_file": "s.pdf"}
        b = {"title": "Half-Metallic Graphene Nanoribbons", "raw_reference": "x", "source_file": "s.pdf"}
        self.assertEqual(filename_for(source_key(a)), filename_for(source_key(b)))

    def test_distinct_papers_get_distinct_names(self):
        a = {"title": "Paper A", "doi": "10.1038/nature05180", "source_file": "s.pdf"}
        b = {"title": "Paper B", "doi": "10.1038/nature12952", "source_file": "s.pdf"}
        self.assertNotEqual(filename_for(source_key(a)), filename_for(source_key(b)))

    def test_same_title_different_doi_stays_distinct(self):
        """Titles collide across papers; the DOI is what disambiguates."""
        a = {"title": "Graphene", "doi": "10.1038/aaa", "source_file": "s.pdf"}
        b = {"title": "Graphene", "doi": "10.1038/bbb", "source_file": "s.pdf"}
        self.assertNotEqual(filename_for(source_key(a)), filename_for(source_key(b)))

    def test_filename_is_a_sanitised_form_of_the_source_key(self):
        ref = {"doi": "10.1038/nature05180", "doi_confidence": "high", "source_file": "s.pdf"}
        key = source_key(ref)
        self.assertEqual(key, "doi:10.1038/nature05180")
        self.assertEqual(filename_for(key), "doi_10.1038_nature05180.pdf")


class _FakeCrossrefResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class TestResolveDoi(unittest.TestCase):
    """Finding I3: `return doi, "grobid-unverified" if doi else (None, None)`
    parses as `return doi, ("grobid-unverified" if doi else (None, None))` —
    a tuple written into what should be a plain (doi, how) pair, so
    doi_source ends up `[null, null]` in downloaded.json. Line 106 was
    already parenthesised correctly; only line 103 had the bug."""

    def _ref(self, **overrides):
        ref = {"doi": "10.1000/xyz", "doi_confidence": "low", "title": "Some title"}
        ref.update(overrides)
        return ref

    def test_crossref_request_failure_returns_a_plain_two_tuple(self):
        import requests as requests_mod

        with patch.object(agent2_fetcher.requests, "get",
                           side_effect=requests_mod.RequestException("boom")):
            result = agent2_fetcher.resolve_doi(self._ref())

        self.assertEqual(result, ("10.1000/xyz", "grobid-unverified"))
        self.assertIsInstance(result[1], str)

    def test_crossref_no_results_returns_a_plain_two_tuple(self):
        with patch.object(agent2_fetcher.requests, "get",
                           return_value=_FakeCrossrefResponse({"message": {"items": []}})):
            result = agent2_fetcher.resolve_doi(self._ref())

        self.assertEqual(result, ("10.1000/xyz", "grobid-unverified"))

    def test_no_doi_and_crossref_failure_returns_none_none(self):
        import requests as requests_mod

        with patch.object(agent2_fetcher.requests, "get",
                           side_effect=requests_mod.RequestException("boom")):
            result = agent2_fetcher.resolve_doi(self._ref(doi=None))

        self.assertEqual(result, (None, None))

    def test_crossref_success_resolves_via_crossref(self):
        with patch.object(agent2_fetcher.requests, "get",
                           return_value=_FakeCrossrefResponse(
                               {"message": {"items": [{"DOI": "10.9999/found", "title": ["Some title"]}]}})):
            result = agent2_fetcher.resolve_doi(self._ref())

        self.assertEqual(result, ("10.9999/found", "crossref"))


class TestManifestParsing(unittest.TestCase):
    def test_malformed_entry_is_skipped_not_treated_as_a_path(self):
        """The old shim turned a record with no path into a missing file."""
        from research_assistant.agents.agent3_ingestor import _pdfs_from_manifest

        pdfs = _pdfs_from_manifest({
            "doi:10.1/good": {
                "key": "doi:10.1/good", "path": "a.pdf",
                "provider": "arxiv", "fetched_at": "t", "title": "Good",
            },
            "doi:10.1/bad": {"key": "doi:10.1/bad", "provider": "arxiv"},
        })
        self.assertEqual(pdfs, {"a.pdf": "Good"})

    def test_title_is_preferred_over_the_opaque_key_as_the_label(self):
        from research_assistant.agents.agent3_ingestor import _pdfs_from_manifest

        pdfs = _pdfs_from_manifest({
            "doi:10.1/x": {
                "key": "doi:10.1/x", "path": "a.pdf", "provider": "arxiv",
                "fetched_at": "t", "title": "Real Title",
                "raw_reference": "Smith et al.",
            },
        })
        self.assertEqual(pdfs, {"a.pdf": "Real Title"})

    def test_record_with_path_but_missing_provider_and_fetched_at_is_skipped(self):
        """The legacy shim accepted any record with a `path`, full stop. The
        schema-validated replacement additionally requires `provider` and
        `fetched_at` (both required DownloadedPaper fields with no default) —
        a record that has `path` but lacks them must still be rejected, not
        silently treated as a well-formed download."""
        from research_assistant.agents.agent3_ingestor import _pdfs_from_manifest

        pdfs = _pdfs_from_manifest({
            "k": {"key": "k", "path": "a.pdf"},
        })
        self.assertEqual(pdfs, {})

    def test_abstract_only_entry_with_no_path_is_skipped(self):
        """Abstract-only records (tier-2 fallback) have path=None and must be
        skipped rather than calling os.path.exists(None)."""
        from research_assistant.agents.agent3_ingestor import _pdfs_from_manifest

        pdfs = _pdfs_from_manifest({
            "doi:10.1/good": {
                "key": "doi:10.1/good", "path": "a.pdf",
                "provider": "arxiv", "fetched_at": "t", "title": "Good",
            },
            "doi:10.1/abstract": {
                "key": "doi:10.1/abstract", "path": None,
                "provider": "openalex", "fetched_at": "t", "title": "Abstract Only",
                "evidence_tier": "abstract_only", "abstract": "Some abstract text...",
            },
        })
        self.assertEqual(pdfs, {"a.pdf": "Good"})


class TestFetchPapersSuccessRecord(unittest.TestCase):
    """Regression guard: fetch_papers()'s success path must populate every
    field DownloadedPaper declares. Unlike a hand-built DownloadedPaper that
    merely round-trips through to_dict/from_dict, this calls fetch_papers()
    itself — mocked at the network and filesystem seams — and inspects the
    record actually written to downloaded.json, so deleting a field
    assignment inside fetch_papers() (e.g. `cited_by=ref.get("source_file")`)
    makes this test fail."""

    def _run_fetch_and_get_record(self):
        ref = {
            "raw_reference": "Son, Y. et al. Half-metallic graphene nanoribbons. Nature 2006.",
            "source_file": "seed.pdf",
            "title": "Half-metallic graphene nanoribbons",
            "doi": "10.1038/nature05180",
            "doi_confidence": "high",
            "arxiv_id": "cond-mat/0611602",
            "xml_id": "b12",
        }

        def fake_unpaywall(doi, dest_path):
            with open(dest_path, "wb") as fh:
                fh.write(b"%PDF-1.4 fake pdf bytes")
            return True, None

        with tempfile.TemporaryDirectory() as tmp:
            downloaded_path = os.path.join(tmp, "downloaded.json")
            failed_path = os.path.join(tmp, "failed_downloads.json")
            pdfs_dir = os.path.join(tmp, "pulled_pdfs")
            citations_path = os.path.join(tmp, "extracted_citations.json")

            with patch.object(agent2_fetcher, "DOWNLOADED_JSON_PATH", downloaded_path), \
                 patch.object(agent2_fetcher, "FAILED_DOWNLOADS_PATH", failed_path), \
                 patch.object(agent2_fetcher, "PULLED_PDFS_DIR", pdfs_dir), \
                 patch.object(agent2_fetcher, "EXTRACTED_CITATIONS_PATH", citations_path), \
                 patch.object(agent2_fetcher, "_load_references", return_value=[ref]), \
                 patch.object(agent2_fetcher, "resolve_doi", return_value=("10.1038/nature05180", "grobid")), \
                 patch.object(agent2_fetcher, "try_unpaywall", side_effect=fake_unpaywall), \
                 patch.object(agent2_fetcher, "try_europepmc", return_value=(False, "not tried")), \
                 patch.object(agent2_fetcher, "try_arxiv", return_value=(False, "not tried")):
                agent2_fetcher.fetch_papers()

            with open(downloaded_path) as f:
                downloaded = json.load(f)

        self.assertEqual(len(downloaded), 1)
        return next(iter(downloaded.values()))

    def test_fetch_papers_populates_every_downloadedpaper_field(self):
        record = self._run_fetch_and_get_record()
        for field_name in DownloadedPaper.__dataclass_fields__:
            with self.subTest(field=field_name):
                self.assertIsNotNone(record.get(field_name))

    def test_fetch_papers_record_matches_the_reference_it_came_from(self):
        record = self._run_fetch_and_get_record()
        self.assertEqual(record["provider"], "unpaywall")
        self.assertEqual(record["doi"], "10.1038/nature05180")
        self.assertEqual(record["doi_source"], "grobid")
        self.assertEqual(record["cited_by"], "seed.pdf")
        self.assertEqual(record["xml_id"], "b12")
        self.assertEqual(record["arxiv_id"], "cond-mat/0611602")
        self.assertTrue(record["authoritative"])


if __name__ == "__main__":
    unittest.main()


class TestFailureRetryPolicy(unittest.TestCase):
    """A failed fetch must not be a life sentence.

    Every key in failed_downloads.json was excluded from the work list forever,
    with no distinction between "this DOI is not open access" and "the network
    dropped for ten seconds". A brief outage during a run therefore removed
    those references from the corpus permanently, recoverable only by editing
    the JSON by hand.
    """

    REF = {
        "raw_reference": "Geim, A. K. Graphene: status and prospects. Science 2009.",
        "source_file": "seed.pdf",
        "title": "Graphene: status and prospects",
        "doi": "10.1126/science.1158877",
        "doi_confidence": "high",
        "xml_id": "b3",
    }

    def _run_twice(self, first_reason):
        """Fail the first run with *first_reason*; report whether run two retried."""
        attempts = []

        def failing_unpaywall(doi, dest_path):
            attempts.append(doi)
            return False, first_reason

        with tempfile.TemporaryDirectory() as tmp:
            patches = [
                patch.object(agent2_fetcher, "DOWNLOADED_JSON_PATH",
                             os.path.join(tmp, "downloaded.json")),
                patch.object(agent2_fetcher, "FAILED_DOWNLOADS_PATH",
                             os.path.join(tmp, "failed.json")),
                patch.object(agent2_fetcher, "PULLED_PDFS_DIR", os.path.join(tmp, "pdfs")),
                patch.object(agent2_fetcher, "_load_references", return_value=[self.REF]),
                patch.object(agent2_fetcher, "resolve_doi",
                             return_value=("10.1126/science.1158877", "grobid")),
                patch.object(agent2_fetcher, "try_unpaywall", side_effect=failing_unpaywall),
                patch.object(agent2_fetcher, "try_europepmc",
                             return_value=(False, "not in Europe PMC")),
                patch.object(agent2_fetcher, "try_arxiv",
                             return_value=(False, "not found on arXiv")),
                patch.object(agent2_fetcher, "fetch_bibliometrics_and_abstract",
                             return_value={}),
                patch.object(agent2_fetcher.time, "sleep", lambda s: None),
            ]
            for p in patches:
                p.start()
            try:
                agent2_fetcher.fetch_papers()
                agent2_fetcher.fetch_papers()
            finally:
                for p in patches:
                    p.stop()

        return len(attempts)

    def test_network_error_is_retried_on_the_next_run(self):
        self.assertEqual(
            self._run_twice("download error: ConnectionError(...)"), 2,
            "a transient network failure blacklisted the reference permanently",
        )

    def test_server_error_is_retried_on_the_next_run(self):
        self.assertEqual(self._run_twice("Unpaywall lookup failed (HTTP 503)"), 2)

    def test_rate_limit_is_retried_on_the_next_run(self):
        self.assertEqual(self._run_twice("HTTP 429"), 2)

    def test_paywalled_paper_is_not_retried(self):
        """A definitive answer must stay cached — retrying it every run is waste."""
        self.assertEqual(self._run_twice("paywalled / not open access"), 1)

    def test_missing_from_every_source_is_not_retried(self):
        self.assertEqual(self._run_twice("HTTP 404"), 1)


class TestRetryableClassification(unittest.TestCase):
    def test_transient_reasons(self):
        for reason in [
            "download error: ReadTimeout",
            "Unpaywall error: ConnectionError",
            "Europe PMC error: timed out",
            "arXiv error: ConnectionResetError",
            "HTTP 500",
            "HTTP 502",
            "HTTP 429",
            "empty response",
        ]:
            with self.subTest(reason=reason):
                self.assertTrue(agent2_fetcher._is_retryable(reason))

    def test_definitive_reasons(self):
        for reason in [
            "paywalled / not open access",
            "not in Europe PMC",
            "not found on arXiv",
            "no DOI resolved",
            "HTTP 404",
            "HTTP 403",
            "not a PDF (content-type text/html)",
            "arXiv match was a different paper",
        ]:
            with self.subTest(reason=reason):
                self.assertFalse(agent2_fetcher._is_retryable(reason))

    def test_a_ladder_with_any_transient_leg_is_retryable(self):
        """reason is every leg's failure joined — one flaky leg means the
        paper might still be reachable next run."""
        self.assertTrue(
            agent2_fetcher._is_retryable(
                "paywalled / not open access | not in Europe PMC | arXiv error: timeout"
            )
        )


class TestAbstractFallback(unittest.TestCase):
    def test_paywalled_paper_with_abstract_saved_as_abstract_tier(self):
        ref = {
            "raw_reference": "Paywalled Author. Paywalled Title. Nature 2020.",
            "source_file": "seed.pdf",
            "title": "Paywalled Title",
            "doi": "10.1038/s41586-020-0000",
            "doi_confidence": "high",
        }
        fake_biblio = {
            "title": "Paywalled Title",
            "abstract": "This is a comprehensive verified abstract with sufficient length to meet the 50 char threshold.",
            "is_retracted": False,
            "citation_count": 42,
            "doi": "10.1038/s41586-020-0000",
        }

        with tempfile.TemporaryDirectory() as tmp:
            downloaded_path = os.path.join(tmp, "downloaded.json")
            failed_path = os.path.join(tmp, "failed_downloads.json")
            pdfs_dir = os.path.join(tmp, "pulled_pdfs")

            with patch.object(agent2_fetcher, "DOWNLOADED_JSON_PATH", downloaded_path), \
                 patch.object(agent2_fetcher, "FAILED_DOWNLOADS_PATH", failed_path), \
                 patch.object(agent2_fetcher, "PULLED_PDFS_DIR", pdfs_dir), \
                 patch.object(agent2_fetcher, "_load_references", return_value=[ref]), \
                 patch.object(agent2_fetcher, "resolve_doi", return_value=("10.1038/s41586-020-0000", "grobid")), \
                 patch.object(agent2_fetcher, "try_unpaywall", return_value=(False, "paywalled")), \
                 patch.object(agent2_fetcher, "try_europepmc", return_value=(False, "not in Europe PMC")), \
                 patch.object(agent2_fetcher, "try_arxiv", return_value=(False, "not found on arXiv")), \
                 patch("research_assistant.shared.academic_apis.fetch_bibliometrics_and_abstract", return_value=fake_biblio):
                agent2_fetcher.fetch_papers()

            with open(downloaded_path) as f:
                downloaded = json.load(f)

            self.assertEqual(len(downloaded), 1)
            record = next(iter(downloaded.values()))
            self.assertEqual(record["evidence_tier"], "abstract_only")
            self.assertIn("comprehensive verified abstract", record["abstract"])
            self.assertEqual(record["citation_count"], 42)
            self.assertFalse(record["is_retracted"])
            self.assertIsNone(record["path"])

    def test_fetch_papers_abstract_fallback_on_transient_failure(self):
        """When full-text download hits a retryable/transient error (e.g. 429 rate limit),
        abstract fallback still executes to ensure tier-2 abstract evidence is captured."""
        with tempfile.TemporaryDirectory() as tmp:
            ref = {
                "key": "doi:10.1038/s41586-020-1111",
                "doi": "10.1038/s41586-020-1111",
                "title": "Quantum Hall Effect Under Pressure",
                "raw_reference": "Ref text",
                "source_file": "seed.pdf",
            }
            fake_biblio = {
                "title": "Quantum Hall Effect Under Pressure",
                "doi": "10.1038/s41586-020-1111",
                "abstract": "We observe robust quantum Hall plateaus under high hydrostatic pressure in bilayer graphene.",
                "citation_count": 88,
                "is_retracted": False,
            }
            downloaded_path = os.path.join(tmp, "downloaded.json")
            failed_path = os.path.join(tmp, "failed.json")
            pdfs_dir = os.path.join(tmp, "pulled_pdfs")

            with patch.object(agent2_fetcher, "DOWNLOADED_JSON_PATH", downloaded_path), \
                 patch.object(agent2_fetcher, "FAILED_DOWNLOADS_PATH", failed_path), \
                 patch.object(agent2_fetcher, "PULLED_PDFS_DIR", pdfs_dir), \
                 patch.object(agent2_fetcher, "_load_references", return_value=[ref]), \
                 patch.object(agent2_fetcher, "resolve_doi", return_value=("10.1038/s41586-020-1111", "grobid")), \
                 patch.object(agent2_fetcher, "try_unpaywall", return_value=(False, "HTTP 429 Too Many Requests")), \
                 patch.object(agent2_fetcher, "try_europepmc", return_value=(False, "connection timeout")), \
                 patch.object(agent2_fetcher, "try_arxiv", return_value=(False, "503 Service Unavailable")), \
                 patch("research_assistant.shared.academic_apis.fetch_bibliometrics_and_abstract", return_value=fake_biblio):
                agent2_fetcher.fetch_papers()

            with open(downloaded_path) as f:
                downloaded = json.load(f)

            self.assertEqual(len(downloaded), 1)
            record = next(iter(downloaded.values()))
            self.assertEqual(record["evidence_tier"], "abstract_only")
            self.assertIn("quantum Hall plateaus under high hydrostatic pressure", record["abstract"])
            self.assertEqual(record["citation_count"], 88)


class TestAlreadyOnDisk(unittest.TestCase):
    """A PDF saved by an earlier run must not be downloaded again.

    fetch_papers() decided "already have it" from downloaded.json alone. When that
    manifest was missing, reset or older than the files (the working corpus had 26
    entries beside 1,522 PDFs), every such paper was fetched a second time: wasted
    Unpaywall, Europe PMC and arXiv calls, and the file at the same path overwritten.
    A file at the path a paper's key names is now taken as that paper, provided it
    really is a PDF.
    """

    KEY = "doi:10.1038/nature05180"
    REF = {
        "raw_reference": "Son, Y. et al. Half-metallic graphene nanoribbons. Nature 2006.",
        "source_file": "seed.pdf",
        "title": "Half-metallic graphene nanoribbons",
        "doi": "10.1038/nature05180",
        "doi_confidence": "high",
        "xml_id": "b12",
    }
    SAVED = b"%PDF-1.4 saved by an earlier run"
    FRESH = b"%PDF-1.4 downloaded just now"

    def _run(self, on_disk=None, failed=None, network_up=True):
        """One fetch_papers() pass. *on_disk* is the bytes already at the paper's
        path (None: no file). Returns what the pass wrote and which providers it hit."""
        calls = []

        def unpaywall(doi, dest_path):
            calls.append("unpaywall")
            if not network_up:
                return False, "download error: ConnectionError"
            with open(dest_path, "wb") as fh:
                fh.write(self.FRESH)
            return True, None

        def europepmc(doi, ref, dest_path):
            calls.append("europepmc")
            return False, "not in Europe PMC"

        def arxiv(ref, dest_path):
            calls.append("arxiv")
            return False, "not found on arXiv"

        with tempfile.TemporaryDirectory() as tmp:
            downloaded_path = os.path.join(tmp, "downloaded.json")
            failed_path = os.path.join(tmp, "failed.json")
            pdfs_dir = os.path.join(tmp, "pulled_pdfs")
            os.makedirs(pdfs_dir)
            dest = os.path.join(pdfs_dir, filename_for(source_key(self.REF)))
            if on_disk is not None:
                with open(dest, "wb") as fh:
                    fh.write(on_disk)
            if failed is not None:
                with open(failed_path, "w") as fh:
                    json.dump(failed, fh)

            with ExitStack() as stack:
                for target, value in (
                    ("DOWNLOADED_JSON_PATH", downloaded_path),
                    ("FAILED_DOWNLOADS_PATH", failed_path),
                    ("PULLED_PDFS_DIR", pdfs_dir),
                ):
                    stack.enter_context(patch.object(agent2_fetcher, target, value))
                stack.enter_context(
                    patch.object(agent2_fetcher, "_load_references", return_value=[self.REF]))
                stack.enter_context(patch.object(
                    agent2_fetcher, "resolve_doi", return_value=("10.1038/nature05180", "grobid")))
                stack.enter_context(patch.object(agent2_fetcher, "try_unpaywall", side_effect=unpaywall))
                stack.enter_context(patch.object(agent2_fetcher, "try_europepmc", side_effect=europepmc))
                stack.enter_context(patch.object(agent2_fetcher, "try_arxiv", side_effect=arxiv))
                stack.enter_context(
                    patch.object(agent2_fetcher, "fetch_bibliometrics_and_abstract", return_value={}))
                stack.enter_context(patch.object(agent2_fetcher.time, "sleep", lambda s: None))
                agent2_fetcher.fetch_papers()

            with open(downloaded_path) as fh:
                downloaded = json.load(fh)
            with open(failed_path) as fh:
                failed_after = json.load(fh)
            content = None
            if os.path.exists(dest):
                with open(dest, "rb") as fh:
                    content = fh.read()

        return SimpleNamespace(
            downloaded=downloaded, failed=failed_after, calls=calls, content=content, dest=dest)

    def test_a_pdf_saved_by_an_earlier_run_is_not_downloaded_again(self):
        run = self._run(on_disk=self.SAVED)
        self.assertEqual(run.calls, [], "a provider was queried for a paper already on disk")
        self.assertEqual(run.content, self.SAVED, "the saved file was overwritten")

    def test_a_pdf_saved_by_an_earlier_run_is_recorded_for_later_stages(self):
        run = self._run(on_disk=self.SAVED)
        record = run.downloaded[self.KEY]
        self.assertEqual(record["path"], run.dest)
        self.assertEqual(record["evidence_tier"], "full_text")
        self.assertEqual(record["provider"], "local_file")
        self.assertEqual(record["cited_by"], "seed.pdf")

    def test_a_file_that_is_not_a_pdf_is_downloaded_normally(self):
        for label, junk in (
            ("an html error page", b"<html>Access denied</html>"),
            ("an empty file", b""),
        ):
            with self.subTest(file=label):
                run = self._run(on_disk=junk)
                self.assertEqual(run.calls, ["unpaywall"])
                self.assertEqual(run.content, self.FRESH)

    def test_a_saved_pdf_clears_a_transient_failure_even_with_the_network_down(self):
        failed = {self.KEY: {"key": self.KEY, "reason": "download error: ConnectionError"}}
        run = self._run(on_disk=self.SAVED, failed=failed, network_up=False)
        self.assertIn(self.KEY, run.downloaded)
        self.assertEqual(run.failed, {})


class TestDoiAlreadyInCorpus(unittest.TestCase):
    KEY = "doi:10.1038/nature05180"
    REF = {
        "raw_reference": "Son, Y. et al. Half-metallic graphene nanoribbons. Nature 2006.",
        "source_file": "seed.pdf",
        "title": "Half-metallic graphene nanoribbons",
        "doi": "10.1038/nature05180",
        "doi_confidence": "high",
        "xml_id": "b12",
    }
    PDF_BYTES = b"%PDF-1.4 existing corpus pdf"

    def _run(self, index_entries=(), ref=None, resolve_return=("10.1038/nature05180", "grobid")):
        calls = []

        def unpaywall(doi, dest_path):
            calls.append("unpaywall")
            with open(dest_path, "wb") as fh:
                fh.write(b"%PDF-1.4 downloaded fresh")
            return True, None

        def europepmc(doi, ref, dest_path):
            calls.append("europepmc")
            return False, "not in Europe PMC"

        def arxiv(ref, dest_path):
            calls.append("arxiv")
            return False, "not found on arXiv"

        target_ref = ref or self.REF

        with tempfile.TemporaryDirectory() as tmp:
            downloaded_path = os.path.join(tmp, "downloaded.json")
            failed_path = os.path.join(tmp, "failed.json")
            pdfs_dir = os.path.join(tmp, "pulled_pdfs")
            os.makedirs(pdfs_dir)
            index_path = os.path.join(tmp, "paper_index.json")
            idx = PaperIndex(index_path)
            for entry in index_entries:
                idx.add(entry)
            idx.save()

            with ExitStack() as stack:
                for target, value in (
                    ("DOWNLOADED_JSON_PATH", downloaded_path),
                    ("FAILED_DOWNLOADS_PATH", failed_path),
                    ("PULLED_PDFS_DIR", pdfs_dir),
                    ("PAPER_INDEX_PATH", index_path),
                ):
                    stack.enter_context(patch.object(agent2_fetcher, target, value))
                stack.enter_context(
                    patch.object(agent2_fetcher, "_load_references", return_value=[target_ref]))
                stack.enter_context(patch.object(
                    agent2_fetcher, "resolve_doi", return_value=resolve_return))
                stack.enter_context(patch.object(agent2_fetcher, "try_unpaywall", side_effect=unpaywall))
                stack.enter_context(patch.object(agent2_fetcher, "try_europepmc", side_effect=europepmc))
                stack.enter_context(patch.object(agent2_fetcher, "try_arxiv", side_effect=arxiv))
                stack.enter_context(
                    patch.object(agent2_fetcher, "fetch_bibliometrics_and_abstract", return_value={}))
                stack.enter_context(patch.object(agent2_fetcher.time, "sleep", lambda s: None))
                agent2_fetcher.fetch_papers()

            with open(downloaded_path) as fh:
                downloaded = json.load(fh)

        return SimpleNamespace(downloaded=downloaded, calls=calls)

    def test_doi_already_in_corpus_is_not_downloaded(self):
        with tempfile.TemporaryDirectory() as ctmp:
            existing_path = os.path.join(ctmp, "existing.pdf")
            with open(existing_path, "wb") as f:
                f.write(self.PDF_BYTES)
            entry = PaperEntry(
                document="doi_10.1038_nature05180.pdf",
                path=existing_path,
                dois=("10.1038/nature05180",),
            )
            run = self._run(index_entries=[entry])
            self.assertEqual(run.calls, [])
            record = run.downloaded[self.KEY]
            self.assertEqual(record["provider"], "corpus")
            self.assertEqual(record["path"], existing_path)

    def test_arxiv_id_in_corpus_counts_as_a_match(self):
        ref = dict(self.REF, doi=None, arxiv_id="2007.12504v1")
        with tempfile.TemporaryDirectory() as ctmp:
            existing_path = os.path.join(ctmp, "existing.pdf")
            with open(existing_path, "wb") as f:
                f.write(self.PDF_BYTES)
            entry = PaperEntry(
                document="arxiv_2007.12504.pdf",
                path=existing_path,
                arxiv_ids=("2007.12504",),
            )
            run = self._run(ref=ref, resolve_return=(None, None), index_entries=[entry])
            self.assertEqual(run.calls, [])

    def test_corpus_entry_whose_file_is_gone_is_downloaded_normally(self):
        missing_path = "/tmp/nonexistent_paper_for_test.pdf"
        entry = PaperEntry(
            document="doi_10.1038_nature05180.pdf",
            path=missing_path,
            dois=("10.1038/nature05180",),
        )
        run = self._run(index_entries=[entry])
        self.assertEqual(run.calls, ["unpaywall"])


class TestAgent2FetcherOptimizations(unittest.TestCase):
    """Tests for local-first short-circuit, arXiv fast-path, relevance ranking/triage,
    multi-seed scoping, and thread-safe parallel fetching."""

    def test_local_file_short_circuits_before_resolve_doi(self):
        ref = {
            "raw_reference": "Doe, J. Local Cached Paper. 2025.",
            "source_file": "seed.pdf",
            "title": "Local Cached Paper",
            "doi": "10.1038/local.2025",
            "doi_confidence": "low",  # Would normally trigger Crossref resolve_doi!
        }
        with tempfile.TemporaryDirectory() as tmp:
            dl_path = os.path.join(tmp, "downloaded.json")
            fail_path = os.path.join(tmp, "failed.json")
            pdfs_dir = os.path.join(tmp, "pdfs")
            idx_path = os.path.join(tmp, "paper_index.json")
            os.makedirs(pdfs_dir)
            dest = os.path.join(pdfs_dir, filename_for(source_key(ref)))
            with open(dest, "wb") as fh:
                fh.write(b"%PDF-1.4 already cached")

            with patch.object(agent2_fetcher, "DOWNLOADED_JSON_PATH", dl_path), \
                 patch.object(agent2_fetcher, "FAILED_DOWNLOADS_PATH", fail_path), \
                 patch.object(agent2_fetcher, "PULLED_PDFS_DIR", pdfs_dir), \
                 patch.object(agent2_fetcher, "PAPER_INDEX_PATH", idx_path), \
                 patch.object(agent2_fetcher, "_load_references", return_value=[ref]), \
                 patch.object(agent2_fetcher, "resolve_doi") as mock_crossref, \
                 patch.object(agent2_fetcher, "fetch_bibliometrics_and_abstract", return_value={}):
                agent2_fetcher.fetch_papers(workers=1)

            mock_crossref.assert_not_called()
            with open(dl_path) as fh:
                dl = json.load(fh)
            self.assertEqual(dl[source_key(ref)]["provider"], "local_file")

    def test_arxiv_fast_path_skips_crossref_unpaywall_and_europepmc(self):
        ref = {
            "raw_reference": "Smith, A. Quantum Flow Matching. arXiv:2508.12413 (2025).",
            "source_file": "seed.pdf",
            "title": "Quantum Flow Matching",
            "arxiv_id": "2508.12413",
            "doi": "10.48550/arXiv.2508.12413",
            "doi_confidence": "low",
        }

        def fake_arxiv(r, dest):
            with open(dest, "wb") as fh:
                fh.write(b"%PDF-1.4 arxiv direct")
            return True, None

        with tempfile.TemporaryDirectory() as tmp:
            dl_path = os.path.join(tmp, "downloaded.json")
            fail_path = os.path.join(tmp, "failed.json")
            pdfs_dir = os.path.join(tmp, "pdfs")
            idx_path = os.path.join(tmp, "paper_index.json")

            with patch.object(agent2_fetcher, "DOWNLOADED_JSON_PATH", dl_path), \
                 patch.object(agent2_fetcher, "FAILED_DOWNLOADS_PATH", fail_path), \
                 patch.object(agent2_fetcher, "PULLED_PDFS_DIR", pdfs_dir), \
                 patch.object(agent2_fetcher, "PAPER_INDEX_PATH", idx_path), \
                 patch.object(agent2_fetcher, "_load_references", return_value=[ref]), \
                 patch.object(agent2_fetcher, "try_arxiv", side_effect=fake_arxiv) as mock_arx, \
                 patch.object(agent2_fetcher, "resolve_doi") as mock_crossref, \
                 patch.object(agent2_fetcher, "try_unpaywall") as mock_upw, \
                 patch.object(agent2_fetcher, "try_europepmc") as mock_epmc, \
                 patch.object(agent2_fetcher, "fetch_bibliometrics_and_abstract", return_value={}):
                agent2_fetcher.fetch_papers(workers=1)

            mock_arx.assert_called_once()
            mock_crossref.assert_not_called()
            mock_upw.assert_not_called()
            mock_epmc.assert_not_called()
            with open(dl_path) as fh:
                dl = json.load(fh)
            self.assertEqual(dl[source_key(ref)]["provider"], "arxiv")

    def test_relevance_ranking_cocitation_priority_and_max_papers_triage(self):
        context_profile = {
            "raw_query": "flow matching models in quantum transport",
            "core_problem": "flow matching models in quantum transport",
            "key_concepts": ["flow matching", "quantum transport"],
            "subtopics": ["Continuous Normalizing Flows", "Non-equilibrium Quantum Transport"],
            "required_facets": [["flow matching", "continuous normalizing flows"], ["quantum transport"]],
        }
        ref_boilerplate = {
            "raw_reference": "Kingma, D. P., & Ba, J. Adam: A method for stochastic optimization. ICLR 2015.",
            "source_file": "seed1.pdf",
            "xml_id": "b1",
            "title": "Adam: A method for stochastic optimization",
            "doi": "10.1000/adam.2015",
        }
        ref_relevant = {
            "raw_reference": "Intrinsic Flow Matching on Quantum Manifolds for Quantum Transport. 2026.",
            "source_file": "seed1.pdf",
            "xml_id": "b2",
            "title": "Intrinsic Flow Matching for Quantum Transport",
            "arxiv_id": "2606.21256",
        }
        ref_cocited_s1 = {
            "raw_reference": "Continuous Normalizing Flows in Open Quantum Systems. 2025.",
            "source_file": "seed1.pdf",
            "xml_id": "b3",
            "title": "Continuous Normalizing Flows in Open Quantum Systems",
            "arxiv_id": "2501.00009",
        }
        ref_cocited_s2 = dict(ref_cocited_s1, source_file="seed2.pdf", xml_id="b7")

        def fake_arxiv(r, dest):
            with open(dest, "wb") as fh:
                fh.write(b"%PDF-1.4 ok")
            return True, None

        with tempfile.TemporaryDirectory() as tmp:
            dl_path = os.path.join(tmp, "downloaded.json")
            fail_path = os.path.join(tmp, "failed.json")
            pdfs_dir = os.path.join(tmp, "pdfs")
            idx_path = os.path.join(tmp, "paper_index.json")

            with patch.object(agent2_fetcher, "DOWNLOADED_JSON_PATH", dl_path), \
                 patch.object(agent2_fetcher, "FAILED_DOWNLOADS_PATH", fail_path), \
                 patch.object(agent2_fetcher, "PULLED_PDFS_DIR", pdfs_dir), \
                 patch.object(agent2_fetcher, "PAPER_INDEX_PATH", idx_path), \
                 patch.object(agent2_fetcher, "ARXIV_RATE_LIMIT", 0), \
                 patch.object(
                     agent2_fetcher,
                     "_load_references",
                     return_value=[ref_boilerplate, ref_relevant, ref_cocited_s1, ref_cocited_s2],
                 ), \
                 patch.object(agent2_fetcher, "try_arxiv", side_effect=fake_arxiv), \
                 patch.object(agent2_fetcher, "fetch_bibliometrics_and_abstract", return_value={}):
                agent2_fetcher.fetch_papers(
                    source_files=["seed1.pdf", "seed2.pdf"],
                    context_profile=context_profile,
                    max_papers=2,
                    workers=1,
                )

            with open(dl_path) as fh:
                dl = json.load(fh)
            with open(fail_path) as fh:
                failed = json.load(fh)

            # Top 2 fetched (co-cited + dual-pillar relevant); boilerplate deferred cleanly (NOT failed!)
            self.assertEqual(set(dl.keys()), {"arxiv:2606.21256", "arxiv:2501.00009"})
            self.assertEqual(failed, {})
            # Cross-seed link preserved on the co-cited reference
            self.assertIn("seed2.pdf:b7", dl["arxiv:2501.00009"].get("cited_refs", []))

    def test_parallel_fetch_workers_speedup_and_thread_safety(self):
        import time as _time

        refs = [
            {
                "raw_reference": f"Author {i}. Parallel Paper {i}. 2025.",
                "source_file": "seed.pdf",
                "title": f"Parallel Paper {i}",
                "doi": f"10.1038/par.{i}",
                "doi_confidence": "high",
            }
            for i in range(4)
        ]

        def slow_unpaywall(doi, dest):
            _time.sleep(0.08)
            with open(dest, "wb") as fh:
                fh.write(b"%PDF-1.4 parallel")
            return True, None

        with tempfile.TemporaryDirectory() as tmp:
            dl_path = os.path.join(tmp, "downloaded.json")
            fail_path = os.path.join(tmp, "failed.json")
            pdfs_dir = os.path.join(tmp, "pdfs")
            idx_path = os.path.join(tmp, "paper_index.json")

            t0 = _time.monotonic()
            with patch.object(agent2_fetcher, "DOWNLOADED_JSON_PATH", dl_path), \
                 patch.object(agent2_fetcher, "FAILED_DOWNLOADS_PATH", fail_path), \
                 patch.object(agent2_fetcher, "PULLED_PDFS_DIR", pdfs_dir), \
                 patch.object(agent2_fetcher, "PAPER_INDEX_PATH", idx_path), \
                 patch.object(agent2_fetcher, "UNPAYWALL_EMAIL", None), \
                 patch.object(agent2_fetcher, "_load_references", return_value=refs), \
                 patch.object(agent2_fetcher, "try_unpaywall", side_effect=slow_unpaywall), \
                 patch.object(agent2_fetcher, "fetch_bibliometrics_and_abstract", return_value={}):
                agent2_fetcher.fetch_papers(workers=4)
            elapsed = _time.monotonic() - t0

            with open(dl_path) as fh:
                dl = json.load(fh)
            self.assertEqual(len(dl), 4)
            # 4 x 0.08s in parallel should finish well under serial 0.32s
            self.assertLess(elapsed, 0.25)



