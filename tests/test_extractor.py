"""Tests for Agent 1.

Two properties matter. Where a PDF is filed after processing is the whole
record of what happened — a paper under processed/ is treated as done and
never looked at again. And extraction must degrade to the regex path rather
than stopping when GROBID is unreachable, because a dead server used to end
the run.

The last group covers the merged run_extractor()'s payload shape: it must
keep "articles" (the citing papers' own metadata) alongside "references",
and its return dict must use "reference_count" rather than reusing
"references" for both a list (on disk) and an int (in the return value).
"""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import research_assistant.agents.agent1_extractor as ex
from research_assistant.schemas import Reference


class TestUniqueDestination(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_uses_the_plain_name_when_free(self):
        self.assertEqual(
            ex._unique_destination(self.tmp.name, "paper.pdf"),
            os.path.join(self.tmp.name, "paper.pdf"),
        )

    def test_suffixes_rather_than_overwriting(self):
        """Two different papers with one filename must not silently collide."""
        open(os.path.join(self.tmp.name, "paper.pdf"), "w").close()
        self.assertNotEqual(
            ex._unique_destination(self.tmp.name, "paper.pdf"),
            os.path.join(self.tmp.name, "paper.pdf"),
        )


class TestRegexReferences(unittest.TestCase):
    def _extract(self, text):
        with patch.object(ex, "_pdftotext", return_value=text):
            return ex._references_from_regex("some.pdf")

    def test_bracket_numbered_references(self):
        refs = self._extract(
            "Introduction text\n"
            "References\n"
            "[1] Smith J. A first paper. Nature, 2019.\n"
            "[2] Doe A. A second paper. PRL, 2020.\n"
        )
        self.assertEqual(len(refs), 2)
        self.assertIn("Smith", refs[0].raw_reference)

    def test_dot_numbered_references(self):
        refs = self._extract(
            "References\n"
            "1. Smith J. A first paper. Nature, 2019.\n"
            "2. Doe A. A second paper. PRL, 2020.\n"
        )
        self.assertEqual(len(refs), 2)

    def test_every_reference_is_tagged_as_regex_extracted(self):
        """Provenance must be visible downstream — these are lower quality."""
        refs = self._extract("References\n[1] Smith J. A paper. Nature, 2019.\n")
        self.assertEqual(refs[0].extraction_method, "regex")
        self.assertEqual(refs[0].source_file, "some.pdf")

    def test_structured_fields_are_absent_not_invented(self):
        refs = self._extract("References\n[1] Smith J. A paper. Nature, 2019.\n")
        self.assertIsNone(refs[0].doi)
        self.assertIsNone(refs[0].doi_confidence)

    def test_no_recognisable_references_yields_nothing(self):
        self.assertEqual(self._extract("Just prose, no reference list."), [])

    def test_equations_and_floats_not_extracted_as_citations(self):
        text = (
            "0.6% in the total energy of the dissociated s-block dimers\n"
            "This particular structure is given by\n"
            "(1)\n"
            "where N is the occupancy at the site.\n"
            "(2)\n"
            "FIG. 1. Deviation of the total energy.\n"
            "References\n"
            "[1] Smith J. A first paper. Nature, 2019.\n"
            "[2] Doe A. A second paper. PRL, 2020.\n"
            "Appendix\n"
            "(3)\n"
            "Some additional derivations.\n"
        )
        refs = self._extract(text)
        self.assertEqual(len(refs), 2)
        self.assertIn("Smith", refs[0].raw_reference)
        self.assertIn("Doe", refs[1].raw_reference)


class TestPdftotextFallback(unittest.TestCase):
    """With poppler absent and GROBID down, references must still come out."""

    def setUp(self):
        try:
            import fitz
        except ImportError:
            self.skipTest("PyMuPDF not installed")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pdf = os.path.join(self.tmp.name, "paper.pdf")
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Introduction text", fontsize=11)
        lines = [
            "References",
            "[1] Smith J. A first paper on quantum wires. Nature, 2019.",
            "[2] Doe A. A second paper on disorder. PRL, 2020.",
        ]
        for i, line in enumerate(lines):
            page.insert_text((72, 100 + 16 * i), line, fontsize=11)
        doc.save(self.pdf)
        doc.close()

    def test_pymupdf_is_used_when_pdftotext_binary_is_missing(self):
        with patch.object(ex.subprocess, "run", side_effect=FileNotFoundError("pdftotext")):
            refs = ex._references_from_regex(self.pdf)
        self.assertEqual(len(refs), 2)
        self.assertIn("Smith", refs[0].raw_reference)

    def test_pymupdf_is_used_when_pdftotext_fails(self):
        failed = types_namespace(returncode=1, stdout="", stderr="boom")
        with patch.object(ex.subprocess, "run", return_value=failed):
            refs = ex._references_from_regex(self.pdf)
        self.assertEqual(len(refs), 2)

    def test_unreadable_pdf_gives_empty_text_not_an_exception(self):
        bad = os.path.join(self.tmp.name, "bad.pdf")
        with open(bad, "wb") as f:
            f.write(b"not a pdf")
        with patch.object(ex.subprocess, "run", side_effect=FileNotFoundError("pdftotext")):
            self.assertEqual(ex._pdftotext(bad), "")


def types_namespace(**kw):
    import types
    return types.SimpleNamespace(**kw)


class TestFallbackRouting(unittest.TestCase):
    def _ref(self, method):
        return Reference(
            raw_reference="r", source_file="p.pdf", extraction_method=method
        )

    def test_grobid_used_when_available_and_productive(self):
        with patch.object(ex, "_references_from_grobid",
                          return_value=[self._ref("grobid")]) as grobid, \
             patch.object(ex, "_references_from_regex") as regex:
            refs, method = ex.extract_references("p.pdf", grobid_ok=True)
        self.assertEqual(method, "grobid")
        self.assertEqual(len(refs), 1)
        grobid.assert_called_once()
        regex.assert_not_called()

    def test_regex_used_when_grobid_is_down(self):
        """The case that used to end the whole run."""
        with patch.object(ex, "_references_from_grobid") as grobid, \
             patch.object(ex, "_references_from_regex",
                          return_value=[self._ref("regex")]):
            refs, method = ex.extract_references("p.pdf", grobid_ok=False)
        self.assertEqual(method, "regex")
        self.assertEqual(len(refs), 1)
        grobid.assert_not_called()

    def test_regex_used_when_grobid_returns_nothing_for_this_pdf(self):
        """Per-PDF fallback, not just per-run."""
        with patch.object(ex, "_references_from_grobid", return_value=[]), \
             patch.object(ex, "_references_from_regex",
                          return_value=[self._ref("regex")]):
            refs, method = ex.extract_references("p.pdf", grobid_ok=True)
        self.assertEqual(method, "regex")

    def test_both_paths_empty_reports_none(self):
        with patch.object(ex, "_references_from_grobid", return_value=[]), \
             patch.object(ex, "_references_from_regex", return_value=[]):
            refs, method = ex.extract_references("p.pdf", grobid_ok=True)
        self.assertEqual((refs, method), ([], "none"))


class TestTeiParsing(unittest.TestCase):
    """Real parsing against a literal TEI fixture — not mocks.

    A prior task claimed TEI internals were untestable because bs4/lxml were
    absent from the venv. That was false: both are pinned in requirements.txt
    and install cleanly on 3.12 (requirements-test.txt now pulls them in too).
    This closes that hole and, in particular, pins down xml_id: bs4 stores a
    TEI ``xml:id`` attribute under the literal key ``"xml:id"``, not Clark
    notation, so ``bibl.get("{http://www.w3.org/XML/1998/namespace}id")``
    alone always returns None.
    """

    TEI = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc>
      <sourceDesc>
        <biblStruct>
          <analytic>
            <title level="a" type="main">Emergent gauge fields in disordered wires</title>
            <author>
              <persName><forename type="first">Ada</forename><surname>Lovelace</surname></persName>
            </author>
            <idno type="DOI">10.1000/citing-paper</idno>
          </analytic>
        </biblStruct>
      </sourceDesc>
    </fileDesc>
  </teiHeader>
  <text>
    <back>
      <div type="references">
        <listBibl>
          <biblStruct xml:id="b0">
            <analytic>
              <title level="a" type="main">Absence of diffusion in certain random lattices</title>
              <author>
                <persName><forename type="first">P</forename><forename type="middle">W</forename><surname>Anderson</surname></persName>
              </author>
              <idno type="DOI">10.1103/physrev.109.1492</idno>
            </analytic>
            <monogr>
              <title level="j">Physical Review</title>
              <imprint>
                <date type="published" when="1958">1958</date>
              </imprint>
            </monogr>
            <note type="raw_reference">P. W. Anderson, Absence of diffusion in certain random lattices, Phys. Rev. 109, 1492 (1958).</note>
          </biblStruct>
          <biblStruct xml:id="b1">
            <monogr>
              <title level="m">Internal engineering report on wire fabrication</title>
              <imprint>
                <date type="published" when="2001">2001</date>
              </imprint>
            </monogr>
            <note type="raw_reference">Acme Corp, Internal engineering report on wire fabrication, technical report, 2001.</note>
          </biblStruct>
        </listBibl>
      </div>
    </back>
  </text>
</TEI>"""

    def setUp(self):
        from bs4 import BeautifulSoup

        self.soup = BeautifulSoup(self.TEI, "xml")
        self.bibls = self.soup.find("listBibl").find_all("biblStruct")

    def test_xml_id_is_read_from_the_literal_bs4_attribute_key(self):
        """The regression test for Finding C2: must fail against
        ``bibl.get("{http://www.w3.org/XML/1998/namespace}id") or
        bibl.get("id")`` alone, which always returns None for bs4's XML
        parser."""
        ref = ex.parse_reference(self.bibls[0])
        self.assertEqual(ref["xml_id"], "b0")

    def test_second_reference_gets_its_own_xml_id(self):
        ref = ex.parse_reference(self.bibls[1])
        self.assertEqual(ref["xml_id"], "b1")

    def test_title_authors_doi_year_and_container_are_parsed(self):
        ref = ex.parse_reference(self.bibls[0])
        self.assertEqual(ref["title"], "Absence of diffusion in certain random lattices")
        self.assertEqual(ref["authors"], ["P W Anderson"])
        self.assertEqual(ref["doi"], "10.1103/physrev.109.1492")
        self.assertEqual(ref["year"], 1958)
        self.assertEqual(ref["container"], "Physical Review")
        self.assertEqual(ref["doi_confidence"], "high")

    def test_book_style_reference_falls_back_to_monogr_title(self):
        """No <analytic> on this one, so the title must come from <monogr>
        rather than being left None."""
        ref = ex.parse_reference(self.bibls[1])
        self.assertEqual(ref["title"], "Internal engineering report on wire fabrication")
        self.assertIsNone(ref["doi"])
        self.assertIsNone(ref["doi_confidence"])

    def test_article_metadata_from_the_tei_header(self):
        article = ex.parse_article_metadata(self.soup, source_file="citing.pdf")
        self.assertEqual(article["title"], "Emergent gauge fields in disordered wires")
        self.assertEqual(article["doi"], "10.1000/citing-paper")
        self.assertEqual(article["authors"], ["Ada Lovelace"])


class TestDoiConfidence(unittest.TestCase):
    def test_no_raw_reference_is_unknown(self):
        self.assertEqual(ex._doi_confidence("Some title", None), "unknown")

    def test_no_title_and_grey_literature_is_low(self):
        self.assertEqual(
            ex._doi_confidence(None, "Available online at http://example.com, accessed 2020."),
            "low",
        )

    def test_no_title_and_not_grey_is_unknown(self):
        self.assertEqual(
            ex._doi_confidence(None, "Smith J. A paper. Nature, 2019."), "unknown"
        )

    def test_high_overlap_non_grey_is_high(self):
        title = "Absence of diffusion in certain random lattices"
        raw = (
            "P. W. Anderson, Absence of diffusion in certain random lattices, "
            "Phys. Rev. 109, 1492 (1958)."
        )
        self.assertEqual(ex._doi_confidence(title, raw), "high")

    def test_high_overlap_but_grey_literature_is_downgraded_to_medium(self):
        title = "Internal engineering report on wire fabrication"
        raw = (
            "Acme Corp, Internal engineering report on wire fabrication, "
            "technical report, 2001."
        )
        self.assertEqual(ex._doi_confidence(title, raw), "medium")

    def test_low_overlap_is_low(self):
        self.assertEqual(
            ex._doi_confidence(
                "Completely unrelated title here", "Totally different raw string text"
            ),
            "low",
        )


class TestGrobidProbe(unittest.TestCase):
    def test_unreachable_server_is_false_not_an_exception(self):
        import requests

        with patch.object(ex.requests, "get",
                          side_effect=requests.RequestException("refused")):
            self.assertFalse(ex.grobid_alive())


class TestTeiParseMemoization(unittest.TestCase):
    """Directed change 2: _references_from_grobid and _article_from_grobid
    both read the same TEI file for any PDF that took the GROBID path, and
    the Finding 1 fix makes _article_from_grobid run in more cases, so the
    duplicate parse became more frequent, not less. The memoized helper must
    still hand each caller its own copy — a cache that returns the same
    mutable dict/list to everyone would let one caller's mutation corrupt
    what another caller already received."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        ex._parse_tei_file_cached.cache_clear()
        self.addCleanup(ex._parse_tei_file_cached.cache_clear)

        self.tei_path = os.path.join(self.tmp.name, "a.grobid.tei.xml")
        open(self.tei_path, "w").close()

        patcher = patch.object(ex, "_tei_path_for", return_value=self.tei_path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_second_caller_hits_the_cache_not_a_second_parse(self):
        article = {"source_file": "a.pdf", "title": "T", "doi": None, "authors": []}
        references = [{
            "raw_reference": "r", "source_file": "a.pdf", "title": None,
            "container": None, "authors": [], "year": None, "doi": None,
            "doi_confidence": None, "xml_id": None,
        }]
        with patch.object(ex, "parse_tei_file",
                           return_value=(article, references)) as parse_mock:
            refs = ex._references_from_grobid("a.pdf")
            got_article = ex._article_from_grobid("a.pdf")

        parse_mock.assert_called_once_with(self.tei_path)
        self.assertEqual(len(refs), 1)
        self.assertEqual(got_article, article)

    def test_mutating_a_returned_article_does_not_corrupt_the_cache(self):
        """_article_from_grobid hands back the article dict as-is (no
        reconstruction, unlike the Reference objects _references_from_grobid
        builds), so this is exactly where a shared-object cache would leak a
        mutation from one caller into the next."""
        article = {"source_file": "a.pdf", "title": "T", "doi": None, "authors": []}
        with patch.object(ex, "parse_tei_file", return_value=(article, [])):
            first = ex._article_from_grobid("a.pdf")
            first["title"] = "mutated"
            second = ex._article_from_grobid("a.pdf")

        self.assertEqual(second["title"], "T")


class RunExtractorTestCase(unittest.TestCase):
    """Isolates run_extractor() to a temp RAW_DIR/output path per test, so it
    never touches the real data/ directory."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw_dir = os.path.join(self.tmp.name, "raw")
        os.makedirs(self.raw_dir)
        self.citations_path = os.path.join(self.tmp.name, "extracted_citations.json")

        self._patch(ex, "RAW_DIR", self.raw_dir)
        self._patch(ex, "XML_OUTPUT_DIR", os.path.join(self.raw_dir, "grobid_output"))
        self._patch(ex, "EXTRACTED_CITATIONS_PATH", self.citations_path)

    def _patch(self, target, name, value):
        patcher = patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _touch_pdf(self, name):
        path = os.path.join(self.raw_dir, name)
        open(path, "wb").close()
        return path


class TestRunExtractorPayload(RunExtractorTestCase):
    def test_no_pdfs_returns_reference_count_zero(self):
        """The empty-run early return must use the same key shape as the
        full run — a caller should not have to special-case it."""
        self.assertEqual(
            ex.run_extractor(),
            {"reference_count": 0, "processed": 0, "failed": 0},
        )

    def test_return_value_uses_reference_count_not_references(self):
        """references (the list) lives in the JSON payload; the return dict
        must not reuse the same key for an int — one name, one type."""
        self._touch_pdf("a.pdf")
        with patch.object(ex, "grobid_alive", return_value=False), \
             patch.object(ex, "extract_references",
                          return_value=([Reference(raw_reference="r", source_file="a.pdf",
                                                    extraction_method="regex")], "regex")):
            result = ex.run_extractor()
        self.assertEqual(result["reference_count"], 1)
        self.assertNotIn("references", result)

    def test_payload_on_disk_keeps_articles_alongside_references(self):
        """Ruling G2: articles (citing papers' own metadata) must not be
        dropped just because nothing downstream reads it yet."""
        self._touch_pdf("a.pdf")
        article = {"source_file": "a.pdf", "title": "T", "doi": None, "authors": []}
        with patch.object(ex, "grobid_alive", return_value=True), \
             patch.object(ex, "run_grobid_batch"), \
             patch.object(ex, "extract_references",
                          return_value=([Reference(raw_reference="r", source_file="a.pdf",
                                                    extraction_method="grobid")], "grobid")), \
             patch.object(ex, "_article_from_grobid", return_value=article):
            ex.run_extractor()

        with open(self.citations_path) as fh:
            payload = json.load(fh)

        self.assertEqual(payload["articles"], [article])
        self.assertEqual(len(payload["references"]), 1)
        self.assertIn("summary", payload)
        self.assertEqual(payload["extraction"], {"grobid": 1, "regex": 0, "none": 0})

    def test_regex_only_pdf_contributes_no_article_record(self):
        """A PDF that fell back to regex has no TEI to read a header from —
        that is expected, not a bug to paper over with a placeholder.

        This covers only the *global* fallback (grobid_alive() is False for
        the whole run). See
        test_grobid_ok_but_pdf_used_regex_still_contributes_article below for
        the per-PDF fallback case, which this test cannot catch: here
        grobid_ok is False, so the buggy `if method == "grobid"` gate and the
        correct `if grobid_ok` gate agree (both skip) — the regression only
        shows up when grobid_ok is True but method isn't "grobid"."""
        self._touch_pdf("a.pdf")
        with patch.object(ex, "grobid_alive", return_value=False), \
             patch.object(ex, "extract_references",
                          return_value=([Reference(raw_reference="r", source_file="a.pdf",
                                                    extraction_method="regex")], "regex")):
            ex.run_extractor()

        with open(self.citations_path) as fh:
            payload = json.load(fh)
        self.assertEqual(payload["articles"], [])

    def test_grobid_ok_but_pdf_used_regex_still_contributes_article(self):
        """Finding 1 (Important): situation (b) — GROBID is up and processed
        this PDF fine (TEI header, title, authors, DOI all parseable), but
        found no reference list for it. extract_references then reports
        method="regex" for this PDF, but the citing paper's own metadata is
        still sitting on disk in the TEI and must not be silently discarded.

        Gating article collection on `method == "grobid"` (the bug) drops it
        here, because method describes only where the *references* came
        from, not whether GROBID ran. Gating on `grobid_ok` (the fix) keeps
        it, since _article_from_grobid does its own os.path.exists check and
        is safe to call regardless of method."""
        self._touch_pdf("a.pdf")
        article = {"source_file": "a.pdf", "title": "T", "doi": None, "authors": []}
        with patch.object(ex, "grobid_alive", return_value=True), \
             patch.object(ex, "run_grobid_batch"), \
             patch.object(ex, "extract_references",
                          return_value=([Reference(raw_reference="r", source_file="a.pdf",
                                                    extraction_method="regex")], "regex")), \
             patch.object(ex, "_article_from_grobid", return_value=article) as article_mock:
            ex.run_extractor()

        with open(self.citations_path) as fh:
            payload = json.load(fh)
        self.assertEqual(payload["articles"], [article])
        article_mock.assert_called_once_with(os.path.join(self.raw_dir, "a.pdf"))

    def test_batch_failure_downgrades_grobid_ok_for_the_whole_run(self):
        """Directed change 3: run_grobid_batch() raising (a client
        construction or .process() failure, distinct from grobid_alive()
        itself returning False) must downgrade grobid_ok to False for the
        rest of the run, so every PDF is handled via the regex/none path
        instead of the run crashing."""
        self._touch_pdf("a.pdf")
        self._touch_pdf("b.pdf")
        with patch.object(ex, "grobid_alive", return_value=True), \
             patch.object(ex, "run_grobid_batch", side_effect=RuntimeError("boom")), \
             patch.object(ex, "_references_from_grobid") as grobid_refs, \
             patch.object(ex, "_references_from_regex",
                          return_value=[Reference(raw_reference="r", source_file="x.pdf",
                                                   extraction_method="regex")]):
            result = ex.run_extractor()

        grobid_refs.assert_not_called()
        self.assertEqual(result, {"reference_count": 2, "processed": 2, "failed": 0})

    def test_grobid_batch_is_called_once_up_front_not_per_pdf(self):
        """Ruling G3: run_grobid_batch is the batch call that honours
        GROBID_BATCH_CONCURRENCY. Calling it once per PDF would silently lose
        that concurrency, so extract_references must never trigger it."""
        self._touch_pdf("a.pdf")
        self._touch_pdf("b.pdf")
        with patch.object(ex, "grobid_alive", return_value=True), \
             patch.object(ex, "run_grobid_batch") as batch, \
             patch.object(ex, "extract_references", return_value=([], "none")):
            ex.run_extractor()
        batch.assert_called_once_with(self.raw_dir, ex.XML_OUTPUT_DIR)


class TestOutcomeFiling(RunExtractorTestCase):
    """Finding I5: Spec §8 claims this filing is covered; it was not. Both of
    these mutations left all tests passing before this class existed:
    filing every PDF under processed/ regardless of outcome, and deleting
    both shutil.move calls entirely. That is the "a paper is never silently
    swallowed" guarantee, so it must be tested against the real routing, not
    just against _unique_destination() in isolation."""

    def test_pdf_with_references_is_filed_under_processed(self):
        pdf = self._touch_pdf("has_refs.pdf")
        with patch.object(ex, "grobid_alive", return_value=False), \
             patch.object(ex, "extract_references",
                          return_value=([Reference(raw_reference="r", source_file="has_refs.pdf",
                                                    extraction_method="regex")], "regex")):
            ex.run_extractor()

        processed_dir = os.path.join(self.raw_dir, "processed")
        failed_dir = os.path.join(self.raw_dir, "failed")
        self.assertFalse(os.path.exists(pdf), "source PDF must be moved out of raw/")
        self.assertTrue(os.path.exists(os.path.join(processed_dir, "has_refs.pdf")))
        self.assertFalse(os.path.exists(os.path.join(failed_dir, "has_refs.pdf")))

    def test_pdf_with_no_references_is_filed_under_failed(self):
        pdf = self._touch_pdf("no_refs.pdf")
        with patch.object(ex, "grobid_alive", return_value=False), \
             patch.object(ex, "extract_references", return_value=([], "none")):
            ex.run_extractor()

        processed_dir = os.path.join(self.raw_dir, "processed")
        failed_dir = os.path.join(self.raw_dir, "failed")
        self.assertFalse(os.path.exists(pdf), "source PDF must be moved out of raw/")
        self.assertTrue(os.path.exists(os.path.join(failed_dir, "no_refs.pdf")))
        self.assertFalse(os.path.exists(os.path.join(processed_dir, "no_refs.pdf")))

    def test_filing_a_pdf_repoints_its_index_entry(self):
        from research_assistant.shared.paper_index import PaperIndex, PaperEntry
        index_path = os.path.join(self.tmp.name, "paper_index.json")
        self._patch(ex, "PAPER_INDEX_PATH", index_path)

        pdf = self._touch_pdf("seed.pdf")
        idx = PaperIndex(index_path)
        idx.add(PaperEntry(document="seed.pdf", path=pdf, title="Seed Title"))
        idx.save()

        processed_dir = os.path.join(self.raw_dir, "processed")
        ex._file_away(pdf, processed_dir, "seed.pdf")

        new_pdf_path = os.path.join(processed_dir, "seed.pdf")
        self.assertTrue(os.path.exists(new_pdf_path))

        reloaded = PaperIndex.load(index_path)
        entry = reloaded.get("seed.pdf")
        self.assertIsNotNone(entry)
        self.assertEqual(entry.path, new_pdf_path)


if __name__ == "__main__":
    unittest.main()


class TestRunExtractorConcurrentRawDir(RunExtractorTestCase):
    """run_extractor() globs every PDF in RAW_DIR, not just this run's seed.

    Two pipelines can therefore be filing the same directory at once — app.py
    and watch.py, or two orchestrator runs. The loser of that race used to hit
    an uncaught FileNotFoundError from shutil.move and take the whole run down,
    losing the references already extracted from every other PDF in the batch.
    """

    def test_a_pdf_that_vanishes_mid_run_does_not_abort_the_batch(self):
        first = self._touch_pdf("a.pdf")
        self._touch_pdf("b.pdf")

        def extract_and_steal(pdf_path, grobid_ok):
            # Another process filed this PDF between the glob and the move.
            if pdf_path == first:
                os.remove(first)
            return (
                [Reference(raw_reference="r", source_file=os.path.basename(pdf_path),
                           extraction_method="regex")],
                "regex",
            )

        with patch.object(ex, "grobid_alive", return_value=False), \
             patch.object(ex, "extract_references", side_effect=extract_and_steal):
            result = ex.run_extractor()

        self.assertEqual(result["reference_count"], 2)
        self.assertTrue(
            os.path.exists(os.path.join(self.raw_dir, "processed", "b.pdf")),
            "the surviving PDF was never filed",
        )

    def test_a_failed_pdf_that_vanishes_mid_run_does_not_abort_the_batch(self):
        first = self._touch_pdf("a.pdf")
        self._touch_pdf("b.pdf")

        def extract_nothing(pdf_path, grobid_ok):
            if pdf_path == first:
                os.remove(first)
            return [], "none"

        with patch.object(ex, "grobid_alive", return_value=False), \
             patch.object(ex, "extract_references", side_effect=extract_nothing):
            result = ex.run_extractor()

        self.assertEqual(result["failed"], 2)
        self.assertTrue(
            os.path.exists(os.path.join(self.raw_dir, "failed", "b.pdf")),
            "the surviving PDF was never filed",
        )

    def test_extract_citations_from_pdf_non_destructive(self):
        pdf_path = self._touch_pdf("single_sample.pdf")
        fake_ref = Reference(raw_reference="Test Reference 2024", source_file="single_sample.pdf", extraction_method="grobid")
        with patch.object(ex, "grobid_alive", return_value=True), \
             patch.object(ex, "extract_references", return_value=([fake_ref], "grobid")):
            refs = ex.extract_citations_from_pdf(pdf_path)

        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0]["raw_reference"], "Test Reference 2024")
        self.assertTrue(os.path.exists(pdf_path), "Single-PDF extraction must not move or delete the input file")


class TestAgent1ExtractorOptimizations(unittest.TestCase):
    """Tests for TEI/regex citation contexts, author-year bibliography fallback,
    structured raw-reference field parsing, TOC-safe headings, and cached-TEI fast-path."""

    def test_tei_in_text_citation_contexts_extracted_and_round_tripped(self):
        tei = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <text>
    <body>
      <div>
        <p><s>We extend flow matching <ref type="bibr" target="#b0">[1]</ref> to non-equilibrium quantum transport in mesoscopic junctions.</s></p>
        <p>Earlier transport models <ref type="bibr" target="#b0 #b1">[1, 2]</ref> required equilibrium assumptions.</p>
      </div>
    </body>
    <back>
      <div type="references">
        <listBibl>
          <biblStruct xml:id="b0">
            <analytic>
              <title level="a" type="main">Flow Matching for Generative Modeling</title>
              <author><persName><forename>Yaron</forename><surname>Lipman</surname></persName></author>
            </analytic>
            <monogr><imprint><date when="2023">2023</date></imprint></monogr>
            <note type="raw_reference">Y. Lipman et al., Flow Matching for Generative Modeling, ICLR 2023.</note>
          </biblStruct>
          <biblStruct xml:id="b1">
            <analytic>
              <title level="a" type="main">Landauer Transport Theory</title>
              <author><persName><forename>Rolf</forename><surname>Landauer</surname></persName></author>
            </analytic>
            <monogr><imprint><date when="1957">1957</date></imprint></monogr>
            <note type="raw_reference">R. Landauer, Landauer Transport Theory, 1957.</note>
          </biblStruct>
        </listBibl>
      </div>
    </back>
  </text>
</TEI>"""
        with tempfile.TemporaryDirectory() as tmp:
            tei_path = os.path.join(tmp, "seed.grobid.tei.xml")
            with open(tei_path, "w", encoding="utf-8") as fh:
                fh.write(tei)
            ex._parse_tei_file_cached.cache_clear()
            with patch.object(ex, "_tei_path_for", return_value=tei_path):
                refs = ex._references_from_grobid("seed.pdf")

        self.assertEqual(len(refs), 2)
        self.assertEqual(len(refs[0].citation_contexts), 2)
        self.assertIn("non-equilibrium quantum transport", refs[0].citation_contexts[0])
        self.assertEqual(len(refs[1].citation_contexts), 1)
        # Verify Reference schema round-trip preserves citation_contexts as tuple
        reloaded = Reference.from_dict(refs[0].to_dict())
        self.assertEqual(reloaded.citation_contexts, refs[0].citation_contexts)

    def test_author_year_bibliography_and_hyphen_healing(self):
        text = (
            "1. Introduction\n"
            "Recent advances in quantum trans-\nport use generative flows.\n"
            "References\n"
            "Lipman, Y., Chen, R. T. Q., and Le, M. (2023). Flow matching for genera-\n"
            "tive modeling. In ICLR, 2023. arXiv:2210.02747.\n"
            "Vaswani, A., Shazeer, N., and Parmar, N. (2017). Attention is all you need.\n"
            "Advances in Neural Information Processing Systems, 2017.\n"
            "Appendix\n"
            "Proofs omitted here.\n"
        )
        with patch.object(ex, "_pdftotext", return_value=text):
            refs = ex._references_from_regex("neurips.pdf")

        self.assertEqual(len(refs), 2)
        self.assertEqual(refs[0].title, "Flow matching for generative modeling")
        self.assertEqual(refs[0].year, 2023)
        self.assertEqual(refs[0].arxiv_id, "2210.02747")
        self.assertIn("Lipman, Y", refs[0].authors)
        self.assertEqual(refs[1].title, "Attention is all you need")
        self.assertEqual(refs[1].year, 2017)

    def test_toc_references_heading_does_not_shadow_actual_bibliography(self):
        text = (
            "Table of Contents\n"
            "1. Introduction\n"
            "References\n"
            "1. Introduction\n"
            "Our method builds directly on quantum flow matching [1] and prior bounds [2].\n"
            "References\n"
            "[1] Yaron Lipman and Matt Le. Flow matching for generative modeling. ICLR, 2023.\n"
            "[2] R. Landauer, \"Spatial variation of currents and fields,\" IBM J. Res. Dev., 1957. PMID: 12345678.\n"
        )
        with patch.object(ex, "_pdftotext", return_value=text):
            refs = ex._references_from_regex("toc_paper.pdf")

        self.assertEqual(len(refs), 2)
        self.assertEqual(refs[0].title, "Flow matching for generative modeling")
        self.assertEqual(refs[0].year, 2023)
        self.assertEqual(refs[0].authors, ("Yaron Lipman", "Matt Le"))
        self.assertEqual(len(refs[0].citation_contexts), 1)
        self.assertIn("quantum flow matching [1]", refs[0].citation_contexts[0])
        self.assertEqual(refs[1].title, "Spatial variation of currents and fields")
        self.assertEqual(refs[1].year, 1957)
        self.assertEqual(refs[1].pmid, "12345678")
        self.assertIsNone(refs[1].doi)

    def test_springer_and_aps_structured_field_parsing(self):
        sp = ex._parse_raw_reference_fields(
            "Abbas, A., Sutter, D., Woerner, S.: The power of quantum neural networks. "
            "Nature Computational Science 1(6), 403-409 (2021) https://doi.org/10.1038/s43588-021-00084-1"
        )
        self.assertEqual(sp["title"], "The power of quantum neural networks")
        self.assertEqual(sp["year"], 2021)
        self.assertEqual(sp["authors"][:2], ("Abbas, A", "Sutter, D"))

        aps = ex._parse_raw_reference_fields(
            "S. Yip, Molecular Mechanisms in Materials: Insights from Atomistic Modeling and Simulation (MIT Press, 2023)."
        )
        self.assertEqual(
            aps["title"],
            "Molecular Mechanisms in Materials: Insights from Atomistic Modeling and Simulation",
        )
        self.assertEqual(aps["year"], 2023)
        self.assertEqual(aps["authors"], ("S. Yip",))

    def test_cached_tei_fast_path_skips_grobid_network_probe_and_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = os.path.join(tmp, "raw")
            xml_dir = os.path.join(raw_dir, "grobid_output")
            cites_path = os.path.join(tmp, "extracted_citations.json")
            os.makedirs(xml_dir)
            pdf_path = os.path.join(raw_dir, "cached_seed.pdf")
            open(pdf_path, "wb").close()
            tei_path = os.path.join(xml_dir, "cached_seed.grobid.tei.xml")
            open(tei_path, "w").close()

            fake_ref = Reference(raw_reference="Cached Ref 2025", source_file="cached_seed.pdf", extraction_method="grobid")
            with patch.object(ex, "RAW_DIR", raw_dir), \
                 patch.object(ex, "XML_OUTPUT_DIR", xml_dir), \
                 patch.object(ex, "EXTRACTED_CITATIONS_PATH", cites_path), \
                 patch.object(ex, "grobid_alive") as mock_alive, \
                 patch.object(ex, "run_grobid_batch") as mock_batch, \
                 patch.object(ex, "extract_references", return_value=([fake_ref], "grobid")), \
                 patch.object(ex, "_article_from_grobid", return_value=None):
                res = ex.run_extractor()

            mock_alive.assert_not_called()
            mock_batch.assert_not_called()
            self.assertEqual(res["reference_count"], 1)
            self.assertEqual(res["processed"], 1)


