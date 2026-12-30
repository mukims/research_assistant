"""
Agent 1 — reference extractor.

GROBID primary, regex fallback, per PDF. tech_ireland's GROBID + TEI parse
produces structured references — title, authors, year, DOI, and a confidence
score for each consolidated DOI against the printed reference — but it needs
a running Java service; when that service was down the old pipeline
dead-ended. citation_builder's pdftotext + reference-numbering regex needs
nothing but a system binary, at the cost of returning only a raw string per
reference with no structured fields.

Merged: try GROBID first, fall back to regex per PDF (not per run), so one
paper GROBID could not parse is still covered by the weaker path instead of
being silently dropped, and a completely dead GROBID server degrades the
whole run instead of stopping it.

Provides:
    grobid_alive()                    — probe the server once per run
    extract_references()              — grobid → regex → none, per PDF
    run_extractor()                   — batch entry point for the orchestrator
    parse_tei_file() / parse_reference() / parse_article_metadata()
                                       — TEI parsing, used by the grobid path
    summarise()                       — counts worth logging after a run
    _unique_destination()             — collision-safe filing into
                                         raw/processed/ and raw/failed/
"""

import contextlib
import copy
import errno
import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore

import requests

from research_assistant.config import (
    EXTRACTED_CITATIONS_PATH,
    GROBID_BATCH_CONCURRENCY,
    GROBID_SERVER,
    PAPER_INDEX_PATH,
    RAW_DIR,
)
from research_assistant.schemas import Reference
from research_assistant.shared.atomic import atomic_write_json
from research_assistant.shared.log import get_logger
from research_assistant.shared.paper_index import PaperIndex, edit
from research_assistant.shared import pipeline_status
from research_assistant.shared.source_key import (
    extract_arxiv_from_text,
    extract_doi_from_text,
    normalise_doi,
    pdf_key,
)

logger = get_logger("agent1")

_FLOCK_UNSUPPORTED_ERRNOS = frozenset(
    e for e in (
        getattr(errno, "ENOTSUP", None),
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "ENOSYS", None),
        getattr(errno, "EINVAL", None),
    )
    if e is not None
)

_LOCK_MUTEX = threading.Lock()
_PATH_LOCKS: dict[str, threading.RLock] = {}
_PATH_DEPTHS: dict[str, int] = {}
_PATH_HANDLES: dict[str, Any] = {}


def _get_path_lock(canonical_path: str) -> threading.RLock:
    with _LOCK_MUTEX:
        if canonical_path not in _PATH_LOCKS:
            _PATH_LOCKS[canonical_path] = threading.RLock()
        return _PATH_LOCKS[canonical_path]


def _reset_locks_at_fork() -> None:
    with _LOCK_MUTEX:
        _PATH_LOCKS.clear()
        _PATH_DEPTHS.clear()
        _PATH_HANDLES.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_locks_at_fork)


@contextlib.contextmanager
def _file_lock(lock_path: str):
    """Per-canonical-path re-entrant thread + flock lock."""
    canonical_lock = os.path.realpath(os.path.abspath(lock_path))
    t_lock = _get_path_lock(canonical_lock)

    with t_lock:
        with _LOCK_MUTEX:
            depth = _PATH_DEPTHS.get(canonical_lock, 0)
            if depth == 0:
                os.makedirs(os.path.dirname(canonical_lock) or ".", exist_ok=True)
                if fcntl is not None:
                    handle = None
                    try:
                        handle = open(canonical_lock, "a")
                        fcntl.flock(handle, fcntl.LOCK_EX)
                        _PATH_HANDLES[canonical_lock] = handle
                    except OSError as exc:
                        if handle is not None:
                            try:
                                handle.close()
                            except OSError:
                                pass
                        _PATH_HANDLES.pop(canonical_lock, None)
                        if exc.errno in _FLOCK_UNSUPPORTED_ERRNOS:
                            logger.debug(
                                "flock unsupported on %s (%s); using in-process lock only.",
                                canonical_lock,
                                exc,
                            )
                        else:
                            raise
                    except BaseException:
                        if handle is not None:
                            try:
                                handle.close()
                            except OSError:
                                pass
                        _PATH_HANDLES.pop(canonical_lock, None)
                        raise
            _PATH_DEPTHS[canonical_lock] = depth + 1

        try:
            yield
        finally:
            with _LOCK_MUTEX:
                cur_depth = _PATH_DEPTHS.get(canonical_lock, 1) - 1
                if cur_depth <= 0:
                    _PATH_DEPTHS.pop(canonical_lock, None)
                    handle = _PATH_HANDLES.pop(canonical_lock, None)
                    if handle is not None:
                        if fcntl is not None:
                            try:
                                fcntl.flock(handle, fcntl.LOCK_UN)
                            except OSError:
                                pass
                        try:
                            handle.close()
                        except OSError:
                            pass
                else:
                    _PATH_DEPTHS[canonical_lock] = cur_depth

# GROBID's TEI output. Kept alongside the PDFs so a run can be inspected
# and re-parsed without hitting the server again.
XML_OUTPUT_DIR = os.path.join(RAW_DIR, "grobid_output")

TEI_SUFFIXES = (
    ".references.tei.xml",
    ".fulltext.tei.xml",
    ".grobid.tei.xml",
    ".tei.xml",
)

# Reference types that rarely have a real DOI. A consolidated DOI on one of
# these is a likely false match rather than a find.
GREY_MARKERS = (
    "available online",
    "accessed on",
    "http://",
    "https://",
    "www.",
    "technical report",
    "white paper",
    "thesis",
    "dissertation",
    "standard",
    "patent",
    "datasheet",
)


# ─── GROBID batch + TEI parsing ──────────────────────────────────────────────
# Ported from tech_ireland/agent1_extractor.py, imports rewritten only.


def run_grobid_batch(pdf_dir: str, output_dir: str) -> None:
    """Send every PDF in pdf_dir to GROBID at GROBID_SERVER, once, as a batch.

    grobid_client is imported here, not at module scope, so this module still
    imports — and grobid_alive()/extract_references()/the regex fallback all
    still work — with the package absent. Same reasoning as bs4 being
    imported inside parse_tei_file below rather than at the top of the file:
    neither is installed in every environment this module needs to import in.
    """
    from grobid_client.grobid_client import GrobidClient

    logger.info("Sending PDFs in %s to GROBID at %s…", pdf_dir, GROBID_SERVER)
    # check_server=False: a serverless GROBID (Cloud Run/HF Space) may be
    # cold-starting; the platform holds the request while it boots, and any
    # real failure still surfaces per-file in the batch below.
    client = GrobidClient(grobid_server=GROBID_SERVER, check_server=False)

    # processFulltextDocument returns header, body and bibliography, and tags
    # in-text citation markers with the reference they point to.
    client.process(
        service="processFulltextDocument",
        input_path=pdf_dir,
        output=output_dir,
        n=GROBID_BATCH_CONCURRENCY,
        consolidate_citations=0,
        consolidate_header=True,
        include_raw_citations=True,
        force=False,
    )
    logger.info("GROBID batch complete.")


extract_tei = run_grobid_batch


def _clean(node):
    """Collapse GROBID's line wrapping into single-spaced text."""
    if node is None:
        return None
    text = " ".join(node.text.split())
    return text or None


def _stem(path):
    name = os.path.basename(path)
    for suffix in TEI_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return os.path.splitext(name)[0]


def _person_name(pers):
    parts = [_clean(f) for f in pers.find_all("forename")]
    parts.append(_clean(pers.find("surname")))
    name = " ".join(p for p in parts if p)
    return name or None


def _normalise(text):
    """Lowercase alphanumeric tokens, for loose title comparison."""
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _doi_confidence(title, raw_reference):
    """
    Rate how well a consolidated title matches the reference as printed.

    GROBID's consolidation can match grey literature to an unrelated DOI and
    overwrite the title with the matched record. Comparing the returned title
    against the raw string catches most of those.

    Returns one of: "high", "medium", "low", "unknown".
    """
    if not raw_reference:
        return "unknown"

    raw_lower = raw_reference.lower()
    is_grey = any(marker in raw_lower for marker in GREY_MARKERS)

    if not title:
        return "low" if is_grey else "unknown"

    title_tokens = _normalise(title)
    raw_tokens = _normalise(raw_reference)
    if not title_tokens:
        return "unknown"

    overlap = len(title_tokens & raw_tokens) / len(title_tokens)
    ratio = SequenceMatcher(None, title.lower(), raw_lower).ratio()

    if overlap >= 0.8:
        return "medium" if is_grey else "high"
    if overlap >= 0.5 or ratio >= 0.4:
        return "medium"
    return "low"


def parse_reference(bibl, source_file=None):
    """Parse a single <biblStruct> from a TEI reference list."""
    from research_assistant.audit.pdf_refs import is_endnote_text

    analytic = bibl.find("analytic")
    monogr = bibl.find("monogr")

    raw_node = bibl.find("note", type="raw_reference")
    raw_reference = _clean(raw_node)

    def _first_nonempty_title(nodes):
        for nd in nodes:
            if nd is not None:
                val = _clean(nd)
                if val:
                    return val
        return None

    # Article title lives in <analytic>; when GROBID emits an empty <analytic><title/>
    # on long-author-list papers, check untyped <note> before falling back to <monogr>
    # non-journal titles (never mistake <title level="j"> journal name for article title).
    title = None
    if analytic:
        title = _first_nonempty_title([analytic.find("title", type="main"), *analytic.find_all("title")])
    if not title and analytic:
        for nt in bibl.find_all("note"):
            if nt.get("type"):
                continue
            nt_txt = _clean(nt)
            if (
                nt_txt
                and len(nt_txt) >= 10
                and not nt_txt.lower().startswith(("http", "arxiv", "doi"))
                and not is_endnote_text(nt_txt)
            ):
                title = nt_txt
                break
    if not title and monogr:
        title = _first_nonempty_title([
            monogr.find("title", level="m"),
            *(t for t in monogr.find_all("title") if t.get("level") != "j"),
        ])

    container = None
    if monogr:
        journal = monogr.find("title", level="j")
        container = _clean(journal) if journal else None
        if container == title:
            container = None

    doi_node = bibl.find("idno", type="DOI")
    doi = normalise_doi(doi_node.text) if doi_node and doi_node.text else None
    if not doi and raw_reference:
        doi = extract_doi_from_text(raw_reference)

    arxiv_id = None
    pmid = None
    for idno in bibl.find_all("idno"):
        id_type = (idno.get("type") or "").strip().lower()
        id_val = _clean(idno)
        if not id_val:
            continue
        if id_type == "arxiv" and not arxiv_id:
            arxiv_id = extract_arxiv_from_text(f"arXiv:{id_val}") or id_val.lower().removeprefix("arxiv:").strip()
        elif id_type == "pmid" and not pmid:
            m_pm = re.search(r"\d+", id_val)
            if m_pm:
                pmid = m_pm.group(0)

    ptr_url = None
    for ptr in bibl.find_all("ptr"):
        tgt = (ptr.get("target") or "").strip()
        if tgt:
            ptr_url = tgt
            break

    if not arxiv_id:
        for text_cand in (doi, ptr_url, raw_reference, title):
            arxiv_id = extract_arxiv_from_text(text_cand)
            if arxiv_id:
                break

    authors = []
    scope = analytic or bibl
    for author in scope.find_all("author"):
        pers = author.find("persName")
        if pers:
            name = _person_name(pers)
            if name:
                authors.append(name)
    if (
        len(authors) == 1
        and raw_reference
        and all(len(tok.strip(".")) <= 1 for tok in authors[0].split())
    ):
        m_lead = re.match(
            r"^\s*(?:\[\d+\]\s*|\d+\.\s*)?((?:[A-Z]\.\s*)+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ\-']+)\s*,",
            raw_reference,
        )
        if m_lead:
            authors = [m_lead.group(1).strip()]

    year = None
    date = bibl.find("date", type="published") or bibl.find("date")
    if date:
        when = date.get("when") or _clean(date) or ""
        match = re.search(r"(1[89]\d{2}|20\d{2})", when)
        if match:
            year = int(match.group(1))

    return {
        "source_file": source_file,
        "xml_id": bibl.get("xml:id") or bibl.get("{http://www.w3.org/XML/1998/namespace}id") or bibl.get("id"),
        "title": title,
        "container": container,
        "authors": authors,
        "year": year,
        "doi": doi,
        "doi_confidence": _doi_confidence(title, raw_reference) if doi else None,
        "arxiv_id": arxiv_id,
        "pmid": pmid,
        "url": ptr_url,
        "raw_reference": raw_reference,
    }


def parse_article_metadata(soup, source_file=None):
    """Parse the citing paper's own title, authors and DOI from the TEI header."""
    header = soup.find("teiHeader")
    analytic = None
    if header:
        source_desc = header.find("sourceDesc")
        if source_desc:
            bibl = source_desc.find("biblStruct")
            if bibl:
                analytic = bibl.find("analytic")

    if analytic is None:
        return {"source_file": source_file, "title": None, "doi": None, "authors": []}

    doi_node = analytic.find("idno", type="DOI")
    authors = []
    for author in analytic.find_all("author"):
        pers = author.find("persName")
        if pers:
            name = _person_name(pers)
            if name:
                authors.append(name)

    return {
        "source_file": source_file,
        "title": _clean(analytic.find("title", type="main")) or _clean(analytic.find("title")),
        "doi": doi_node.text.strip().lower() if doi_node and doi_node.text else None,
        "authors": authors,
    }


def _trim_context_snippet(text: str, max_chars: int = 240) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or cleaned[:max_chars]).rstrip() + "…"


def _extract_tei_citation_contexts(
    soup,
    *,
    max_per_ref: int = 2,
    max_chars: int = 240,
) -> dict[str, list[str]]:
    """Extract concise in-text citation sentences per TEI xml:id (e.g. 'b12').

    Walks ``<text><body>`` for ``<ref type="bibr" target="#bN">`` elements and
    captures the enclosing sentence ``<s>`` (or a compact window inside ``<p>``)
    so downstream stages (Agent 2 relevance ranking) see *how* each reference is
    discussed in the seed paper.
    """
    body = soup.find("body")
    if body is None:
        return {}

    contexts: dict[str, list[str]] = {}
    for ref_el in body.find_all("ref", attrs={"type": "bibr"}):
        raw_target = (ref_el.get("target") or "").strip()
        if not raw_target:
            continue
        target_ids = [tok.lstrip("#").strip() for tok in raw_target.split() if tok.strip()]
        if not target_ids:
            continue

        # Prefer enclosing sentence <s>; fall back to enclosing <p> centered on the citation
        sent_el = ref_el.find_parent("s")
        if sent_el is not None:
            snippet = _trim_context_snippet(sent_el.get_text(" ", strip=True), max_chars=max_chars)
        else:
            p_el = ref_el.find_parent("p")
            if p_el is None:
                continue
            p_text = " ".join(p_el.get_text(" ", strip=True).split())
            if len(p_text) <= max_chars:
                snippet = p_text
            else:
                marker = " ".join(ref_el.get_text(" ", strip=True).split())
                pos = p_text.find(marker) if marker else -1
                if pos >= 0:
                    half = max_chars // 2
                    start = max(0, pos - half)
                    end = min(len(p_text), pos + len(marker) + half)
                    window = p_text[start:end].strip()
                    if start > 0:
                        window = "…" + window.lstrip(" ,;:-")
                    if end < len(p_text):
                        window = window.rstrip(" ,;:-") + "…"
                    snippet = window
                else:
                    snippet = _trim_context_snippet(p_text, max_chars=max_chars)

        if len(snippet) < 15:
            continue

        for tid in target_ids:
            bucket = contexts.setdefault(tid, [])
            if len(bucket) < max_per_ref and snippet not in bucket:
                bucket.append(snippet)

    return contexts


def parse_tei_file(tei_file_path):
    """Parse one TEI file into its article metadata and its reference list.

    bs4 is imported here, not at module scope — see run_grobid_batch's
    docstring; the same reasoning applies.
    """
    from bs4 import BeautifulSoup

    with open(tei_file_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "xml")

    source_file = f"{_stem(tei_file_path)}.pdf"
    article = parse_article_metadata(soup, source_file=source_file)
    contexts_by_id = _extract_tei_citation_contexts(soup)

    list_bibl = soup.find("listBibl")
    references = []
    if list_bibl is not None:
        for bibl in list_bibl.find_all("biblStruct"):
            parsed = parse_reference(bibl, source_file=source_file)
            xid = parsed.get("xml_id")
            if xid and xid in contexts_by_id:
                parsed["citation_contexts"] = list(contexts_by_id[xid])
            references.append(parsed)

    return article, references


@lru_cache(maxsize=None)
def _parse_tei_file_cached(tei_file_path: str):
    """parse_tei_file(), memoized per path.

    _references_from_grobid and _article_from_grobid both read the same TEI
    file for any PDF that took the GROBID path; gating Finding 1's fix on
    grobid_ok (rather than method) makes _article_from_grobid run for every
    GROBID'd PDF, not just the ones whose references also came from GROBID —
    so the duplicate parse this avoids is now more frequent, not less.

    lru_cache hands back the *same* (article, references) tuple to every
    caller, and both are built from mutable dicts/lists — so this function
    is never called directly; go through _parse_tei_file() below, which
    deep-copies before returning, so one caller mutating its copy can never
    affect another.
    """
    return parse_tei_file(tei_file_path)


def _parse_tei_file(tei_file_path: str):
    """Cached parse_tei_file(), safe for callers to mutate their own copy."""
    article, references = _parse_tei_file_cached(tei_file_path)
    return copy.deepcopy(article), copy.deepcopy(references)


def summarise(references):
    """Counts worth logging after a run. Takes dicts (Reference.to_dict())."""
    total = len(references)
    with_doi = [r for r in references if r["doi"]]
    suspect = [r for r in with_doi if r["doi_confidence"] in ("low", "unknown")]
    return {
        "references": total,
        "with_doi": len(with_doi),
        "doi_coverage": round(len(with_doi) / total, 3) if total else 0.0,
        "suspect_doi": len(suspect),
        "suspect_ids": [(r["source_file"], r["xml_id"]) for r in suspect],
    }


def _tei_path_for(pdf_path: str) -> str:
    """The cached TEI path for pdf_path, under XML_OUTPUT_DIR.

    Falls back to the first TEI_SUFFIXES candidate (which will not exist)
    when GROBID has not processed this PDF, so callers can check with a
    single os.path.exists rather than handling None separately.
    """
    stem = _stem(pdf_path)
    for suffix in TEI_SUFFIXES:
        candidate = os.path.join(XML_OUTPUT_DIR, stem + suffix)
        if os.path.exists(candidate):
            return candidate
    return os.path.join(XML_OUTPUT_DIR, stem + TEI_SUFFIXES[0])


def _references_from_grobid(pdf_path: str) -> list[Reference]:
    """Read and parse this PDF's cached TEI, if GROBID already produced one.

    run_extractor() calls run_grobid_batch() once, up front, for every PDF in
    the run — that is the only thing that talks to the server, with
    GROBID_BATCH_CONCURRENCY's worth of parallelism. This function never
    uploads anything itself; it only reads whatever run_grobid_batch already
    wrote to XML_OUTPUT_DIR. Calling GROBID once per PDF from here would lose
    that batch concurrency and be materially slower against a shared/public
    server.
    """
    tei_path = _tei_path_for(pdf_path)
    if not os.path.exists(tei_path):
        return []

    try:
        _article, raw_references = _parse_tei_file(tei_path)
    except Exception as exc:  # noqa: BLE001 — malformed TEI means fall back
        logger.warning("Could not parse TEI for %s: %s", pdf_path, exc)
        return []

    from research_assistant.audit.pdf_refs import is_endnote_text

    references = []
    for raw in raw_references:
        fallback_parts = []
        if raw.get("authors"):
            fallback_parts.append(", ".join(raw["authors"]))
        if raw.get("title"):
            fallback_parts.append(str(raw["title"]))
        if raw.get("container"):
            fallback_parts.append(str(raw["container"]))
        if raw.get("year"):
            fallback_parts.append(str(raw["year"]))
        if raw.get("doi"):
            fallback_parts.append(f"doi:{raw['doi']}")
        if raw.get("arxiv_id"):
            fallback_parts.append(f"arXiv:{raw['arxiv_id']}")
        if raw.get("url"):
            fallback_parts.append(str(raw["url"]))
        synthesized_raw = ". ".join(p for p in fallback_parts if p)

        raw_str = raw.get("raw_reference") or raw.get("title") or synthesized_raw
        if not raw_str:
            continue
        if (
            not (raw.get("authors") or raw.get("year") or raw.get("doi") or raw.get("arxiv_id") or raw.get("url"))
            and is_endnote_text(raw_str)
        ):
            continue
        references.append(
            Reference(
                raw_reference=raw_str,
                source_file=raw.get("source_file") or os.path.basename(pdf_path),
                title=raw.get("title"),
                container=raw.get("container"),
                authors=tuple(raw.get("authors") or ()),
                year=raw.get("year"),
                doi=raw.get("doi"),
                doi_confidence=raw.get("doi_confidence"),
                arxiv_id=raw.get("arxiv_id"),
                pmid=raw.get("pmid"),
                xml_id=raw.get("xml_id"),
                extraction_method="grobid",
                citation_contexts=tuple(raw.get("citation_contexts") or ()),
            )
        )
    return references


def _article_from_grobid(pdf_path: str) -> dict | None:
    """The citing paper's own metadata, when GROBID has a cached TEI for it.

    A PDF that fell back to the regex path never reaches here and so
    contributes no article record — expected, since pdftotext + regex
    recovers only the reference list, never the TEI header.
    """
    tei_path = _tei_path_for(pdf_path)
    if not os.path.exists(tei_path):
        return None
    try:
        article, _references = _parse_tei_file(tei_path)
    except Exception as exc:  # noqa: BLE001 — malformed TEI means skip it
        logger.warning("Could not parse article metadata for %s: %s", pdf_path, exc)
        return None
    return article


# ─── Regex fallback ──────────────────────────────────────────────────────────
# Weaker than GROBID — a raw string per reference, no structured fields —
# but it needs no server, which is the whole point: an unreachable GROBID used to
# end the pipeline.
#
# A naive line-by-line regex without section or sequence tracking fails
# spectacularly: equations like (1) and floats/axis labels like 0.0 or 7.99
# get classified as citations, turning entire bodies of prose into hundreds of
# fake references.
#
# Robust extraction:
# 1. Detect explicit "References" / "Bibliography" section headings if present.
# 2. Extract strictly ascending sequential citation runs ([1], [2]... or 1., 2....)
#    to ignore isolated inline mentions, equation numbers, and floats.
# 3. Stop before appendices / supplementary information blocks.

REF_HEADING_RE = re.compile(
    r"^(?:[0-9IVX]+\.?\s*)?(?:references|bibliography|literature cited|references and notes)\s*$",
    re.IGNORECASE,
)
SECTION_STOP_RE = re.compile(
    r"^(?:SI-[IVX0-9]+|Supplementary|Supporting Information|Extended Data|Acknowledgements|Author Contributions|Appendix|Appendices)\b",
    re.IGNORECASE,
)
CITATION_PATTERNS = [
    re.compile(r"^\[(\d{1,4})\](?:\s*(.*))?$"),       # [1] Author...
    re.compile(r"^(\d{1,4})\.(?:\s+(.*))?$"),         # 1. Author...
]


def _match_citation_line(line):
    """Return (id, rest_of_line) for a reference-list line, else None."""
    for pattern in CITATION_PATTERNS:
        match = pattern.match(line)
        if match:
            return int(match.group(1)), match.group(2)
    return None


def _pymupdf_text(pdf_path: str) -> str:
    """Raw text via PyMuPDF, a hard dependency, for hosts without poppler."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return ""
    try:
        with fitz.open(pdf_path) as doc:
            return "\n".join(page.get_text() for page in doc)
    except Exception as exc:  # noqa: BLE001 — a corrupt PDF just yields no text
        logger.warning("PyMuPDF could not read %s: %s", pdf_path, exc)
        return ""


def _pdftotext(pdf_path: str) -> str:
    """Extract raw text with poppler's pdftotext, else PyMuPDF. "" if both fail.

    The regex fallback exists for when GROBID is down; it must not also depend
    on a binary most machines (this project's Mac included) do not have.
    """
    try:
        result = subprocess.run(
            ["pdftotext", pdf_path, "-"],
            capture_output=True, text=True, timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("pdftotext unavailable for %s (%s); using PyMuPDF", pdf_path, exc)
        return _pymupdf_text(pdf_path)
    if result.returncode != 0:
        logger.warning("pdftotext failed on %s: %s; using PyMuPDF", pdf_path, result.stderr.strip())
        return _pymupdf_text(pdf_path)
    return result.stdout


_PMID_IN_TEXT_RE = re.compile(r"\bPMID\s*[:#]?\s*(\d{5,10})\b", re.IGNORECASE)
_PAREN_YEAR_RE = re.compile(r"\(\s*(1[89]\d{2}|20\d{2})[a-z]?\s*\)")
_BARE_YEAR_RE = re.compile(r"(?:[,\.\s]|^)(1[89]\d{2}|20\d{2})(?:[a-z])?(?=[,\.\s;\)]|$)")
_QUOTED_TITLE_RE = re.compile(r'["“]([^"”]{10,320})["”]')
_APA_SPLIT_RE = re.compile(r"^(.{3,260}?)\s*\(\s*(1[89]\d{2}|20\d{2})[a-z]?\s*\)\.?\s+(.+)$")
_AUTHOR_START_RE = re.compile(
    r"^(?:"
    r"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'\-]{1,28},\s*(?:[A-Z]\.|[A-Z][a-z]+)"  # Surname, F. / Surname, First
    r"|(?:[A-Z]\.\s*)+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'\-]{1,28}\s*[,\.]"      # F. M. Surname,
    r"|[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'\-]{1,24}\s+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'\-]{1,28}(?:\s+et\s+al\.|\s*,|\s+and\s+|\s*\(\d{4})"  # First Last, / First Last (2023)
    r")"
)
_ENTRY_END_RE = re.compile(r"(?:\.|[0-9]{4}\)?|arXiv:\S+|10\.\d{4,9}/\S+|https?://\S+)\s*$", re.IGNORECASE)
_BIB_CUE_RE = re.compile(
    r"(?:\b(?:1[89]\d{2}|20\d{2})\b|10\.\d{4,9}/|arxiv[:\s]*\d{4}\.\d{4,5}|\bet\s+al\.|\bpp?\.\s*\d+|https?://)",
    re.IGNORECASE,
)


def _join_wrapped_lines(parts: list[str]) -> str:
    """Join PDF-wrapped lines while healing soft line-break hyphens (e.g. 'trans-\\nport')."""
    out = ""
    for part in parts:
        chunk = (part or "").strip()
        if not chunk:
            continue
        if not out:
            out = chunk
            continue
        if out.endswith("-") and (
            (len(out) >= 2 and out[-2].isalpha() and chunk[0].islower())
            or re.search(r"(?:10\.\d{4,9}/|https?://)\S+-$", out, re.IGNORECASE)
        ):
            if re.search(r"(?:10\.\d{4,9}/|https?://)\S+-$", out, re.IGNORECASE):
                out = out + chunk
            else:
                out = out[:-1] + chunk
        else:
            out = f"{out} {chunk}"
    return " ".join(out.split()).strip()


_SPRINGER_COLON_RE = re.compile(
    r"^(.{3,420}?(?:[A-Z]\.|et\s+al\.))\s*:\s+([A-Z0-9][^\n]{8,})$"
)
_APS_COMMA_RE = re.compile(
    r"^((?:(?:[A-Z]\.\s*)+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'\-]+(?:\s*,\s*(?:and\s+)?|\s+and\s+)?){1,30}),\s+([A-Z0-9].{8,})$"
)


def _parse_author_list(author_block: str) -> tuple[str, ...]:
    """Parse a clean list of author names from a bibliographic author prefix."""
    text = re.sub(r"^\s*(?:\[\d+\]|\d+\.)\s*", "", (author_block or "")).strip(" ,.;:")
    if not text or len(text) > 420 or re.search(r"https?://|10\.\d{4,9}/", text, re.IGNORECASE):
        return ()
    text = re.sub(r"\bet\s+al\.?", "", text, flags=re.IGNORECASE).strip(" ,.;:&")
    if not text:
        return ()

    # Normalize '&' and 'and' separators
    norm = re.sub(r"\s*(?:,\s*)?(?:\band\b|&)\s+", " ; ", text)
    # Detect "Surname, I." format ONLY when the block itself begins with "Surname, I."
    if re.match(r"^[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'\-]{1,28},\s*(?:[A-Z]\.?)(?:\s*[A-Z]\.?)*", norm):
        # Split after initials followed by comma: "Lipman, Y., Chen, R. T. Q."
        raw_parts = re.split(r"(?<=\.)\s*,\s*|\s*;\s*", norm)
    else:
        raw_parts = re.split(r"\s*,\s*|\s*;\s*", norm)

    authors: list[str] = []
    for p in raw_parts:
        name = " ".join(p.split()).strip(" ,.;:")
        if not name or len(name) < 2 or len(name) > 60:
            continue
        if re.search(r"\d", name):
            continue
        if not re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]{2,}", name):
            continue
        authors.append(name)
        if len(authors) >= 10:
            break
    return tuple(authors)


def _clean_extracted_title(cand: str | None) -> str | None:
    t = " ".join((cand or "").split()).strip(" \"'“”.,;:-")
    # Strip trailing ", 2023" or "(2023)" that sometimes leaks onto the end of a title
    t = re.sub(r"[,\s]+\b(1[89]\d{2}|20\d{2})\b\s*$", "", t).strip(" \"'“”.,;:-")
    if len(t) < 6 or len(t) > 300:
        return None
    low = t.lower()
    if low.startswith(("http://", "https://", "doi:", "arxiv:", "in ", "proc.", "proceedings of")):
        return None
    if re.search(r"https?://|10\.\d{4,9}/", t, re.IGNORECASE):
        return None
    if not re.search(r"[A-Za-z]{3,}", t):
        return None
    return t


def _parse_raw_reference_fields(raw_ref: str) -> dict:
    """Extract printed structured fields (title, authors, year, pmid) from a raw reference string.

    Never invents DOIs or metadata that are not printed in *raw_ref*.
    """
    text = " ".join((raw_ref or "").split()).strip()
    if not text:
        return {"title": None, "authors": (), "year": None, "pmid": None}

    pmid = None
    m_pm = _PMID_IN_TEXT_RE.search(text)
    if m_pm:
        pmid = m_pm.group(1)

    # Mask arXiv IDs & DOIs before scanning for a 4-digit year (so 2508.12413 isn't misread)
    masked_for_year = re.sub(r"(?i)arxiv\s*[:\s]*\d{4}\.\d{4,5}(?:v\d+)?", " ", text)
    masked_for_year = re.sub(r"10\.\d{4,9}/\S+", " ", masked_for_year)
    year = None
    m_py = _PAREN_YEAR_RE.search(masked_for_year)
    if m_py:
        year = int(m_py.group(1))
    else:
        bare_matches = list(_BARE_YEAR_RE.finditer(masked_for_year))
        if bare_matches:
            year = int(bare_matches[-1].group(1))

    title = None
    authors: tuple[str, ...] = ()

    # Style 1: Quoted title ("..." or “...”)
    m_q = _QUOTED_TITLE_RE.search(text)
    if m_q:
        title = _clean_extracted_title(m_q.group(1))
        authors = _parse_author_list(text[:m_q.start()])

    # Style 2: Author (Year). Title. Venue. (APA / NeurIPS / ICLR / Harvard)
    if not title:
        m_apa = _APA_SPLIT_RE.match(text)
        if m_apa:
            authors = _parse_author_list(m_apa.group(1))
            rest = m_apa.group(3).strip()
            sent = re.split(r"(?<=[A-Za-z0-9\)])[\.\?!]\s+", rest, maxsplit=1)[0]
            title = _clean_extracted_title(sent)

    # Style 3: Springer / SN colon style ("Surname, I., Surname2, I2.: Title. Journal...")
    if not title:
        m_sp = _SPRINGER_COLON_RE.match(text)
        if m_sp:
            cand_auth = _parse_author_list(m_sp.group(1))
            # Guard: prefix must look like an author list (ends with initial or has comma-separated names)
            if cand_auth and (m_sp.group(1).rstrip().endswith(".") or "," in m_sp.group(1)):
                rest = m_sp.group(2).strip()
                sent = re.split(r"(?<=[A-Za-z0-9\)])[\.\?!]\s+", rest, maxsplit=1)[0]
                cand_t = _clean_extracted_title(sent)
                if cand_t and len(cand_t.split()) >= 2:
                    authors = cand_auth
                    title = cand_t

    # Style 4: APS / Nature comma-delimited initials-first ("A. B. Last, ..., and C. Last2, Title, Journal ...")
    if not title:
        m_aps = _APS_COMMA_RE.match(text)
        if m_aps:
            cand_auth = _parse_author_list(m_aps.group(1))
            if cand_auth:
                rest = m_aps.group(2).strip()
                # Title ends before ", Journal ..." or " (Publisher, Year)" or ". "
                cand_part = re.split(
                    r",\s+(?:[A-Z][a-zA-Z]*\.|Nature|Science|Phys\.|Chem\.|J\.|Proc\.|Adv\.|Rev\.|arXiv|in\s+)|\s+\([^)]*(?:1[89]\d{2}|20\d{2})|\.\s+",
                    rest,
                    maxsplit=1,
                )[0]
                cand_t = _clean_extracted_title(cand_part)
                if cand_t and len(cand_t.split()) >= 2:
                    authors = cand_auth
                    title = cand_t

    # Style 5: Period-delimited ("Authors. Title. Venue, Year.")
    if not title:
        protected = re.sub(r"\b([A-Z])\.", r"\1<DOT>", text)
        protected = re.sub(r"\bet\s+al\.", "et al<DOT>", protected, flags=re.IGNORECASE)
        segments = [s.replace("<DOT>", ".").strip() for s in re.split(r"\.\s+", protected) if s.strip()]
        if len(segments) >= 2:
            parsed_authors = _parse_author_list(segments[0])
            if parsed_authors:
                authors = parsed_authors
                for seg in segments[1:3]:
                    cand_t = _clean_extracted_title(seg)
                    if cand_t and len(cand_t.split()) >= 2:
                        title = cand_t
                        break

    return {
        "title": title,
        "authors": authors,
        "year": year,
        "pmid": pmid,
    }


def _extract_author_year_entries(search_lines: list[str]) -> list[str]:
    """Extract unnumbered Author-Year bibliography entries (APA / NeurIPS / ICLR / Harvard)."""
    entries: list[str] = []
    buf: list[str] = []

    def _flush() -> None:
        if not buf:
            return
        entry = _join_wrapped_lines(buf)
        buf.clear()
        if len(entry) >= 25 and _BIB_CUE_RE.search(entry):
            entries.append(entry)

    for line in search_lines:
        if not line:
            if buf and _ENTRY_END_RE.search(buf[-1]):
                _flush()
            continue
        if SECTION_STOP_RE.match(line):
            break
        # Skip standalone page numbers
        if re.match(r"^\d{1,3}$", line):
            continue
        if buf and _ENTRY_END_RE.search(buf[-1]) and _AUTHOR_START_RE.match(line):
            _flush()
        buf.append(line)

    _flush()
    return entries


def _extract_regex_citation_contexts(
    body_text: str,
    citation_numbers: set[int],
    *,
    max_per_ref: int = 2,
    max_chars: int = 240,
) -> dict[int, list[str]]:
    """Extract in-text citation sentences for numbered [n] citations from body text."""
    if not body_text or not citation_numbers:
        return {}
    clean_body = _join_wrapped_lines(body_text.splitlines())
    sentences = re.split(r"(?<=[\.\?!])\s+(?=[A-Z0-9\[])", clean_body)
    bracket_re = re.compile(r"\[(\d{1,4}(?:\s*[,–\-]\s*\d{1,4})*)\]")
    contexts: dict[int, list[str]] = {}

    for sent in sentences:
        if "[" not in sent or len(sent) < 20:
            continue
        found_nums: set[int] = set()
        for m in bracket_re.finditer(sent):
            group = m.group(1)
            for token in re.split(r"\s*,\s*", group):
                rng = re.match(r"^(\d{1,4})\s*[–\-]\s*(\d{1,4})$", token)
                if rng:
                    lo, hi = int(rng.group(1)), int(rng.group(2))
                    if 0 <= hi - lo <= 20:
                        found_nums.update(range(lo, hi + 1))
                elif token.isdigit():
                    found_nums.add(int(token))
        matched = found_nums & citation_numbers
        if not matched:
            continue
        snippet = _trim_context_snippet(sent, max_chars=max_chars)
        for num in matched:
            bucket = contexts.setdefault(num, [])
            if len(bucket) < max_per_ref and snippet not in bucket:
                bucket.append(snippet)
    return contexts


def _references_from_regex(pdf_path: str) -> list[Reference]:
    """Reference strings recovered by numbering patterns, author-year layouts, and field parsing."""
    text = _pdftotext(pdf_path)
    if not text.strip():
        return []

    source_file = os.path.basename(pdf_path)
    lines = [l.strip() for l in text.splitlines()]

    # 1. Search for the last References/Bibliography heading (avoids Table of Contents false hits)
    heading_idx = None
    for i, line in enumerate(lines):
        if REF_HEADING_RE.match(line):
            heading_idx = i

    search_lines = lines[heading_idx + 1:] if heading_idx is not None else lines
    best_cits: list[tuple[int | None, str]] = []

    for pat in CITATION_PATTERNS:
        matches = []
        for i, line in enumerate(search_lines):
            m = pat.match(line)
            if m:
                rest = m.group(2) or ""
                # If dot-pattern with empty rest (e.g. "1." on its own line),
                # ensure the subsequent line starts with an uppercase author/title letter
                if pat == CITATION_PATTERNS[1] and not rest:
                    if i + 1 < len(search_lines) and not re.match(r"^[A-Z]", search_lines[i + 1]):
                        continue
                matches.append((int(m.group(1)), i, rest, line))

        # Look for sequential ascending runs starting at 1 (or 2/3 in case 1 was missed)
        for start_idx, (num, line_i, rest, _) in enumerate(matches):
            if num in (1, 2, 3):
                seq = [(num, line_i, rest)]
                expected = num + 1
                prev_line_i = line_i
                for next_num, next_line_i, next_rest, _ in matches[start_idx + 1:]:
                    # References in a bibliography are close together (e.g. within 30 lines)
                    if next_line_i - prev_line_i > 30:
                        break
                    if next_num == expected:
                        seq.append((next_num, next_line_i, next_rest))
                        expected += 1
                        prev_line_i = next_line_i
                    elif next_num == expected + 1 and expected > 2:
                        seq.append((next_num, next_line_i, next_rest))
                        expected = next_num + 1
                        prev_line_i = next_line_i

                if len(seq) > len(best_cits):
                    cits: list[tuple[int | None, str]] = []
                    for idx in range(len(seq)):
                        n, start_l, r = seq[idx]
                        end_l = (
                            seq[idx + 1][1]
                            if idx + 1 < len(seq)
                            else min(len(search_lines), start_l + 15)
                        )
                        collected = [r] if r else []
                        for l_idx in range(start_l + 1, end_l):
                            l = search_lines[l_idx]
                            if not l:
                                continue
                            if SECTION_STOP_RE.match(l):
                                break
                            collected.append(l)
                        full_txt = _join_wrapped_lines(collected)
                        if len(full_txt) >= 10:
                            cits.append((n, full_txt))
                    if len(cits) > len(best_cits):
                        best_cits = cits

    # 2. Fall back to Author-Year bibliography parsing when numbered extraction finds < 2 entries
    if len(best_cits) < 2 and heading_idx is not None:
        ay_entries = _extract_author_year_entries(search_lines)
        if len(ay_entries) > len(best_cits):
            best_cits = [(None, e) for e in ay_entries]

    # 3. Extract in-text citation contexts for numbered citations from the body before References
    num_set = {n for n, _ in best_cits if n is not None}
    contexts_by_num: dict[int, list[str]] = {}
    if heading_idx is not None and num_set:
        body_text = "\n".join(lines[:heading_idx])
        contexts_by_num = _extract_regex_citation_contexts(body_text, num_set)

    seen = set()
    references: list[Reference] = []
    for num, raw_ref in best_cits:
        if raw_ref not in seen:
            seen.add(raw_ref)
            ext_doi = extract_doi_from_text(raw_ref)
            ext_arxiv = extract_arxiv_from_text(raw_ref)
            parsed = _parse_raw_reference_fields(raw_ref)
            references.append(
                Reference(
                    raw_reference=raw_ref,
                    source_file=source_file,
                    title=parsed["title"],
                    authors=parsed["authors"],
                    year=parsed["year"],
                    doi=ext_doi,
                    doi_confidence="high" if ext_doi else None,
                    arxiv_id=ext_arxiv,
                    pmid=parsed["pmid"],
                    extraction_method="regex",
                    citation_contexts=tuple(contexts_by_num.get(num, ())) if num is not None else (),
                )
            )

    return references


def _unique_destination(directory: str, filename: str) -> str:
    """Return a path in *directory* for *filename* that overwrites nothing.

    Two source papers can share a basename, and a plain shutil.move would
    replace the earlier file without a word. Ported from citation_builder's
    agent1_extractor.py, which files PDFs into processed/failed the same way
    this module does.
    """
    stem, ext = os.path.splitext(filename)
    candidate = os.path.join(directory, filename)
    n = 2
    while os.path.exists(candidate):
        candidate = os.path.join(directory, f"{stem}_{n}{ext}")
        n += 1
    return candidate


# ─── Strategy selection ──────────────────────────────────────────────────────


def _resolve_target_pdfs(target_pdfs: list[str]) -> list[str]:
    """Resolve requested PDF paths across RAW_DIR, processed/, failed/, and PaperIndex."""
    resolved_list: list[str] = []
    seen_abs: set[str] = set()
    paper_index: PaperIndex | None = None

    for raw_p in target_pdfs:
        if not raw_p:
            continue
        base = os.path.basename(raw_p)
        candidates = [
            raw_p,
            os.path.join(RAW_DIR, base),
            os.path.join(RAW_DIR, "processed", base),
            os.path.join(RAW_DIR, "failed", base),
        ]
        found = next((c for c in candidates if os.path.isfile(c)), None)
        if found is None:
            if paper_index is None:
                try:
                    paper_index = PaperIndex.load(PAPER_INDEX_PATH)
                except Exception:
                    paper_index = PaperIndex(PAPER_INDEX_PATH)
            entry = paper_index.get(pdf_key(raw_p))
            if entry and entry.path and os.path.isfile(entry.path):
                found = entry.path
        if found is not None:
            abs_p = os.path.abspath(found)
            if abs_p not in seen_abs:
                seen_abs.add(abs_p)
                resolved_list.append(found)
        else:
            logger.warning("Target PDF not found for extraction: %s", raw_p)
    return resolved_list


def _file_away(pdf_path: str, directory: str, name: str) -> None:
    """Move a finished PDF out of RAW_DIR, tolerating a concurrent filer.

    run_extractor() globs the whole of RAW_DIR, so two pipelines — app.py and
    watch.py, or two orchestrator runs — can be filing the same directory at
    once. Losing that race is not a reason to abandon the batch: the references
    are already extracted by this point, and an uncaught error here would
    discard every other PDF's results along with this one's.
    """
    if os.path.dirname(os.path.abspath(pdf_path)) == os.path.abspath(directory):
        return
    os.makedirs(directory, exist_ok=True)
    destination = _unique_destination(directory, name)
    try:
        shutil.move(pdf_path, destination)
    except (FileNotFoundError, shutil.Error) as exc:
        logger.warning(
            "%s could not be filed under %s (%s) — another run likely moved it "
            "first. Its references were still extracted.",
            name, os.path.basename(directory), exc,
        )
        return

    try:
        with edit(PAPER_INDEX_PATH) as idx:
            idx.repoint_path(pdf_path, destination)
    except Exception as exc:
        logger.warning(
            "Could not repoint paper index path for %s -> %s: %s",
            pdf_path, destination, exc,
        )


def grobid_alive() -> bool:
    """Probe the GROBID server once per run."""
    try:
        response = requests.get(f"{GROBID_SERVER}/api/isalive", timeout=10)
    except requests.RequestException as exc:
        logger.warning("GROBID at %s is unreachable (%s).", GROBID_SERVER, exc)
        return False
    return response.ok and "true" in response.text.lower()


def extract_references(pdf_path: str, grobid_ok: bool) -> tuple[list[Reference], str]:
    """Return (references, method) for one PDF.

    method is "grobid", "regex" or "none". GROBID is preferred whenever it is
    up and productive; the regex path covers both a dead server and a PDF that
    GROBID parsed without finding a reference list.
    """
    if grobid_ok:
        references = _references_from_grobid(pdf_path)
        if references:
            return references, "grobid"
        logger.info(
            "GROBID found no references in %s — falling back to pattern matching.",
            os.path.basename(pdf_path),
        )

    references = _references_from_regex(pdf_path)
    if references:
        return references, "regex"
    return [], "none"


def extract_citations_from_pdf(
    pdf_path: str, *, grobid_ok: bool | None = None
) -> list[dict]:
    """Extract references for a single PDF non-destructively.

    Does not move or modify the source PDF file on disk.
    Returns a list of reference dictionaries.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if grobid_ok is None:
        grobid_ok = grobid_alive()
    refs, _method = extract_references(pdf_path, grobid_ok)
    return [r.to_dict() for r in refs]


def run_extractor(target_pdfs: list[str] | None = None) -> dict:
    """Extract references from RAW_DIR PDFs (or only *target_pdfs* when provided).

    GROBID is tried first via a single batch call (run_grobid_batch), so the
    whole run gets GROBID_BATCH_CONCURRENCY's worth of parallelism against the
    server rather than one request per PDF. Each PDF then falls back to the
    regex path individually — a dead server, or one PDF GROBID could not
    parse, degrades only that PDF instead of ending the run.

    When *target_pdfs* is supplied, those PDFs are staged in an isolated
    temporary directory for run_grobid_batch() so sibling uploads in RAW_DIR
    are left untouched.

    Files each source PDF by outcome so a paper is never silently swallowed:
    raw/processed/ when references were read, raw/failed/ when neither
    strategy produced any.
    """
    os.makedirs(XML_OUTPUT_DIR, exist_ok=True)

    standalone = not pipeline_status.get_status().get("active")
    with pipeline_status.track_stage(
        "extract",
        "Extracting reference list",
        current_step=3,
        total_steps=5,
        detail="Extracting reference list from papers",
        mark_idle_on_exit=standalone,
        last_summary="Extracted references",
        item_unit="manuscripts",
    ):
        if target_pdfs is None:
            pdfs = sorted(glob.glob(os.path.join(RAW_DIR, "*.pdf")))
        else:
            pdfs = _resolve_target_pdfs(target_pdfs)
        if not pdfs:
            logger.info("No PDFs found in %s.", RAW_DIR)
            pipeline_status.update_progress(item_current=0, item_total=0, detail="No PDFs found in raw directory")
            return {"reference_count": 0, "processed": 0, "failed": 0}

        from research_assistant.shared.pdf_metadata import format_pdf_stats_brief, inspect_pdf_stats

        pdf_quick_stats = {p: inspect_pdf_stats(p) for p in pdfs}
        first_qs = pdf_quick_stats.get(pdfs[0], {})
        first_disp = pipeline_status.short_text(first_qs.get("title") or os.path.basename(pdfs[0]), 62)
        init_doc_card = {
            **first_qs,
            "role": "Extracting bibliography & citations",
            "extractor": "GROBID",
        }
        file_cnt_str = pipeline_status.pluralize(len(pdfs), "manuscript")
        all_tei_cached = all(os.path.exists(_tei_path_for(p)) for p in pdfs)
        if all_tei_cached:
            logger.info("All %d PDF(s) already have cached TEI XML — skipping GROBID network call.", len(pdfs))
            pipeline_status.add_event(f"⚡ Reusing cached bibliography structure for {file_cnt_str}: {first_disp}")
            grobid_ok = True
        else:
            pipeline_status.update_progress(
                item_current=0,
                item_total=len(pdfs),
                item_unit="manuscripts",
                current_item_name=first_disp,
                substage="Checking GROBID document parser",
                detail=f"Connecting to GROBID parser for {file_cnt_str}…",
                active_doc=init_doc_card,
            )
            grobid_ok = grobid_alive()
            if grobid_ok:
                first_brief = format_pdf_stats_brief(first_qs, include_chunks=False)
                brief_note = f" · {first_brief}" if (len(pdfs) == 1 and first_brief) else ""
                pipeline_status.add_event(
                    f"📖 Parsing layout & reference list with GROBID ({first_disp}{brief_note})…"
                )
                pipeline_status.update_progress(
                    substage="Parsing layout & bibliography (GROBID)",
                    detail=f"Extracting structured bibliography from {first_disp}…",
                    active_doc=init_doc_card,
                )
                try:
                    if target_pdfs is None:
                        run_grobid_batch(RAW_DIR, XML_OUTPUT_DIR)
                    else:
                        stage_dir = tempfile.mkdtemp(prefix="grobid_stage_")
                        try:
                            for p in pdfs:
                                staged = os.path.join(stage_dir, os.path.basename(p))
                                if os.path.exists(staged):
                                    staged = _unique_destination(stage_dir, os.path.basename(p))
                                try:
                                    os.link(p, staged)
                                except OSError:
                                    shutil.copy2(p, staged)
                            run_grobid_batch(stage_dir, XML_OUTPUT_DIR)
                        finally:
                            shutil.rmtree(stage_dir, ignore_errors=True)
                except Exception as exc:  # noqa: BLE001 — any client failure means fall back
                    logger.warning(
                        "GROBID batch failed (%s) — falling back to pattern-based "
                        "extraction for all %d PDF(s).", exc, len(pdfs),
                    )
                    grobid_ok = False
                    pipeline_status.add_event("⚠️ GROBID parser failed; falling back to built-in reference parser")
            else:
                logger.warning(
                    "GROBID at %s is not responding — falling back to pattern-based "
                    "extraction for all %d PDF(s). Using structured regex fallback.",
                    GROBID_SERVER, len(pdfs),
                )
                pipeline_status.add_event("ℹ️ GROBID service offline; using built-in reference parser")

        processed_dir = os.path.join(RAW_DIR, "processed")
        failed_dir = os.path.join(RAW_DIR, "failed")
        os.makedirs(processed_dir, exist_ok=True)
        already_filed_dirs = {os.path.abspath(processed_dir), os.path.abspath(failed_dir)}

        articles, all_references = [], []
        by_method = {"grobid": 0, "regex": 0, "none": 0}

        for i, pdf in enumerate(pdfs, 1):
            name = os.path.basename(pdf)
            p_qs = dict(pdf_quick_stats.get(pdf) or {})
            short_name = pipeline_status.short_text(p_qs.get("title") or name, 62)
            pipeline_status.update_progress(
                item_current=i,
                item_total=len(pdfs),
                item_unit="manuscripts",
                current_item_name=short_name,
                substage="Reading extracted reference entries",
                detail=f"Extracting references ({i}/{len(pdfs)}): {short_name}",
                active_doc={**p_qs, "role": f"Reading bibliography ({i} of {len(pdfs)})"},
            )
            references, method = extract_references(pdf, grobid_ok)
            by_method[method] += 1

            if grobid_ok:
                # method describes only where the *references* came from. GROBID
                # may have processed this PDF fine (TEI header, title, authors,
                # DOI all present) while finding no reference list, in which case
                # extract_references reports "regex" or "none" here — but the
                # citing paper's own metadata is still sitting on disk and must
                # not be dropped just because this PDF's method wasn't "grobid".
                # _article_from_grobid() itself checks os.path.exists(tei_path),
                # so this is a no-op — not a wasted lookup — when GROBID never
                # produced a TEI for this PDF at all.
                article = _article_from_grobid(pdf)
                if article:
                    articles.append(article)
                    if article.get("title"):
                        p_qs["title"] = article["title"]
                        pdf_quick_stats[pdf] = p_qs

            already_filed = os.path.dirname(os.path.abspath(pdf)) in already_filed_dirs
            if references:
                all_references.extend(references)
                logger.info("%s: %d reference(s) via %s.", name, len(references), method)
                if not already_filed:
                    _file_away(pdf, processed_dir, name)
            else:
                # Nothing came out: a scan with no text layer, an unrecognised
                # reference format, or no reference list at all. Filing it under
                # processed/ would claim a success it did not have.
                logger.warning("%s: no references extracted — filing under failed/.", name)
                if not already_filed:
                    _file_away(pdf, failed_dir, name)

        reference_dicts = [r.to_dict() for r in all_references]

        # Lock-protected merge with existing extracted citations to prevent concurrent
        # pipelines from clobbering earlier seed papers or duplicating doi=None articles.
        citations_lock_path = os.path.join(
            os.path.dirname(os.path.abspath(EXTRACTED_CITATIONS_PATH)) or ".",
            "extracted_citations.lock",
        )
        with _file_lock(citations_lock_path):
            merged_refs = list(reference_dicts)
            merged_articles = list(articles)
            if os.path.exists(EXTRACTED_CITATIONS_PATH):
                try:
                    with open(EXTRACTED_CITATIONS_PATH, "r", encoding="utf-8") as f:
                        old_payload = json.load(f)
                        seen_ref_keys = {
                            (r.get("source_file"), r.get("raw_reference"), r.get("doi"))
                            for r in reference_dicts
                        }
                        for old_ref in old_payload.get("references") or []:
                            k = (old_ref.get("source_file"), old_ref.get("raw_reference"), old_ref.get("doi"))
                            if k not in seen_ref_keys:
                                merged_refs.append(old_ref)
                                seen_ref_keys.add(k)
                        seen_art_dois = {a.get("doi") for a in merged_articles if a.get("doi")}
                        seen_art_keys = {
                            (a.get("source_file"), a.get("title"), a.get("doi"))
                            for a in merged_articles
                        }
                        for old_art in old_payload.get("articles") or []:
                            if not isinstance(old_art, dict):
                                continue
                            old_doi = old_art.get("doi")
                            old_key = (old_art.get("source_file"), old_art.get("title"), old_doi)
                            if (old_doi and old_doi in seen_art_dois) or old_key in seen_art_keys:
                                continue
                            merged_articles.append(old_art)
                            if old_doi:
                                seen_art_dois.add(old_doi)
                            seen_art_keys.add(old_key)
                except Exception as e:
                    logger.warning("Could not read existing extracted citations to merge: %s", e)

            payload = {
                "articles": merged_articles,
                "references": merged_refs,
                "summary": summarise(merged_refs),
                "extraction": by_method,
            }
            # Atomic: Agent 2 reads this back as its work list, and a truncated write
            # would strand the whole reference chain behind a JSONDecodeError.
            atomic_write_json(EXTRACTED_CITATIONS_PATH, payload, ensure_ascii=False)

        ref_cnt_str = pipeline_status.pluralize(len(all_references), "reference")
        final_qs = dict(pdf_quick_stats.get(pdfs[-1]) or {})
        final_qs["references"] = len(all_references)
        final_qs["role"] = "Bibliography extracted"
        if len(pdfs) == 1:
            if by_method["grobid"]:
                how_note = "parsed with GROBID"
            elif by_method["regex"]:
                how_note = "parsed with built-in reference parser"
            else:
                how_note = "no bibliography detected"
            only_disp = pipeline_status.short_text(final_qs.get("title") or os.path.basename(pdfs[0]), 54)
            pp_cnt = int(final_qs.get("pages") or 0)
            pp_part = f"{pp_cnt} pages · " if pp_cnt > 0 else ""
            pipeline_status.add_event(
                f'📖 Extracted {ref_cnt_str} from "{only_disp}" ({pp_part}{how_note})'
            )
        else:
            method_parts = []
            if by_method["grobid"]:
                method_parts.append(f"{pipeline_status.pluralize(by_method['grobid'], 'file')} via GROBID")
            if by_method["regex"]:
                method_parts.append(f"{pipeline_status.pluralize(by_method['regex'], 'file')} via built-in parser")
            how_suffix = f" ({', '.join(method_parts)})" if method_parts else ""
            pipeline_status.add_event(
                f"📖 Extracted {ref_cnt_str} across {pipeline_status.pluralize(len(pdfs), 'manuscript')}{how_suffix}"
            )
        pipeline_status.update_progress(
            item_current=len(pdfs),
            item_total=len(pdfs),
            item_unit="manuscripts",
            substage="",
            detail=f"Extracted {ref_cnt_str} across {pipeline_status.pluralize(len(pdfs), 'manuscript')}",
            active_doc=final_qs,
        )

        logger.info(
            "Wrote %d reference(s) from %d PDF(s) (%d via GROBID, %d via patterns, "
            "%d yielded nothing) to %s.",
            len(all_references), len(pdfs), by_method["grobid"], by_method["regex"],
            by_method["none"], EXTRACTED_CITATIONS_PATH,
        )
        return {
            "reference_count": len(all_references),
            "processed": by_method["grobid"] + by_method["regex"],
            "failed": by_method["none"],
        }



if __name__ == "__main__":
    pipeline_status.clear_cancel_request()
    run_extractor()
