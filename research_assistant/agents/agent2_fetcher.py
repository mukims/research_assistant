"""
Agent 2 — reference fetcher.

Takes the reference list Agent 1 extracted, resolves a DOI per reference
(trusting Agent 1 when its confidence was high/medium, otherwise asking
Crossref), then tries to download an open-access PDF through a four-source
ladder: Crossref (DOI resolution) -> Unpaywall -> Europe PMC -> arXiv.
Checkpoints downloaded.json / failed_downloads.json after every paper so a
crashed run resumes instead of starting over.

Successful downloads are written through schemas.DownloadedPaper — the typed
contract Agent 3 reads back. failed_downloads.json stays plain dicts: those
records carry a `reason` and no `path`, and have no downstream consumer
needing a contract.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import html
import json
import os
import re
import requests
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET

from research_assistant.config import (
    EXTRACTED_CITATIONS_PATH,
    DOWNLOADED_JSON_PATH,
    FAILED_DOWNLOADS_PATH,
    PULLED_PDFS_DIR,
    UNPAYWALL_EMAIL,
    OPENALEX_API_KEY,
    OPENALEX_CONTENT_URL,
    MAX_CITATION_LEN,
    ARXIV_RATE_LIMIT,
    UNPAYWALL_SLEEP,
    FETCH_WORKERS,
    FETCH_MAX_PAPERS,
    PAPER_INDEX_PATH,
)
from research_assistant.schemas import DownloadedPaper
from research_assistant.shared.log import get_logger
from research_assistant.shared.paper_index import PaperIndex, download_manifests_lock
from research_assistant.shared.dedupe_sweep import run_sweep
from research_assistant.shared.source_key import (
    extract_arxiv_from_text,
    extract_doi_from_text,
    is_authoritative,
    normalise_doi,
    source_key,
)
from research_assistant.shared.atomic import atomic_write_json
from research_assistant.shared.fetch import HEADERS, candidate_pdf_urls, download_pdf, filename_for, is_saved_pdf
from research_assistant.shared import pipeline_status
from research_assistant.shared import academic_apis


def fetch_bibliometrics_and_abstract(*args, **kwargs):
    return academic_apis.fetch_bibliometrics_and_abstract(*args, **kwargs)


def _fetch_biblio_for_ref(target: str, ref: dict | None = None) -> dict:
    """Call fetch_bibliometrics_and_abstract with author/year context when querying by title."""
    authors = (ref or {}).get("authors") or []
    first_author = authors[0] if authors else None
    year = (ref or {}).get("year")
    if first_author or year is not None:
        try:
            return fetch_bibliometrics_and_abstract(target, author=first_author, year=year)
        except TypeError:
            pass
    return fetch_bibliometrics_and_abstract(target)


def _discard_file(path: str) -> None:
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def _verify_downloaded_pdf(dest_path: str, ref: dict | None) -> tuple[bool, str | None]:
    """Verify that a downloaded or on-disk PDF matches the target reference *ref*.

    Removes *dest_path* and returns ``(False, reason)`` if the PDF's own header/text
    clearly identifies a different paper. Skips tiny synthetic stubs (< 200 bytes) or
    unreadable/scanned PDFs with no extractable metadata.
    """
    if not ref or not dest_path or not os.path.isfile(dest_path):
        return True, None
    try:
        if os.path.getsize(dest_path) < 200:
            return True, None
    except OSError:
        return True, None

    from research_assistant.shared.pdf_metadata import inspect_pdf_identity, verify_pdf_identity

    try:
        pdf_ident = inspect_pdf_identity(dest_path)
    except Exception as exc:
        logger.debug("PDF identity inspection failed for %s: %s", dest_path, exc)
        return True, None

    ok, reason = verify_pdf_identity(ref, pdf_ident)
    if not ok:
        logger.warning(
            "Rejecting mismatched PDF %s for '%s': %s",
            os.path.basename(dest_path),
            (ref.get("title") or ref.get("raw_reference") or "")[:60],
            reason,
        )
        _discard_file(dest_path)
        return False, f"PDF identity mismatch ({reason})"
    return True, None


def _call_try_unpaywall(doi: str, dest: str, ref: dict | None) -> tuple[bool, str | None]:
    try:
        return try_unpaywall(doi, dest, ref=ref)
    except TypeError:
        ok, reason = try_unpaywall(doi, dest)
        if ok:
            id_ok, id_reason = _verify_downloaded_pdf(dest, ref)
            if not id_ok:
                return False, f"Unpaywall PDF failed: {id_reason}"
        return ok, reason


def _corpus_hit_matches_ref(corpus_hit, ref: dict | None) -> bool:
    """Guard against matching a PaperIndex entry whose actual PDF title/author disagrees with *ref*."""
    if not corpus_hit or not ref:
        return True
    from research_assistant.shared.pdf_metadata import verify_pdf_identity

    entry_ident = {
        "title": getattr(corpus_hit, "title", None),
        "first_authors": list(getattr(corpus_hit, "first_authors", ()) or ()),
        "dois": list(getattr(corpus_hit, "dois", ()) or ()),
        "arxiv_ids": list(getattr(corpus_hit, "arxiv_ids", ()) or ()),
        "from_pdf_bytes": False,
    }
    ok, reason = verify_pdf_identity(ref, entry_ident)
    if not ok:
        logger.warning(
            "Ignoring corpus hit %s for '%s': %s",
            getattr(corpus_hit, "document", "?"),
            (ref.get("title") or ref.get("raw_reference") or "")[:60],
            reason,
        )
    return ok


logger = get_logger("agent2")

TRUSTED_CONFIDENCE = ("high", "medium")


# ─── Retry policy ────────────────────────────────────────────────────────────
# A failed key used to be excluded from the work list forever, which made a
# ten-second network blip permanently drop those references from the corpus.
# These markers separate "the answer might differ next run" from "this paper is
# settled" — a paywall, a 404 or an absence from an index is a real answer and
# stays cached; a dropped connection, a rate limit or a 5xx is not.
_TRANSIENT_MARKERS = (
    "download error:",
    "incomplete download",
    "unpaywall error:",
    "europe pmc error:",
    "arxiv error:",
    "empty response",
    "malformed json",
)
_TRANSIENT_HTTP = re.compile(r"http (?:429|5\d\d)")


def _is_retryable(reason: str | None) -> bool:
    """True when *reason* describes a fault that could clear on its own.

    `reason` is every rung of the download ladder joined together, so one
    transient leg is enough: the paper may well be reachable next time.
    """
    text = (reason or "").lower()
    if "plan upgrade required" in text:
        return False
    if any(marker in text for marker in _TRANSIENT_MARKERS):
        return True
    if UNPAYWALL_EMAIL and "unpaywall skipped" in text:
        return True
    if OPENALEX_API_KEY and ("openalex content skipped" in text or "requires openalex_api_key" in text):
        return True
    return bool(_TRANSIENT_HTTP.search(text))


_CHECKPOINT_CTX = threading.local()


def _merge_cited_links(rec: dict, cref_keys: list[str]) -> None:
    if not isinstance(rec, dict) or not cref_keys:
        return
    existing_refs = rec.get("cited_refs")
    if not isinstance(existing_refs, list):
        existing_refs = []
    else:
        existing_refs = list(existing_refs)
    for cr in cref_keys:
        if cr and cr not in existing_refs:
            existing_refs.append(cr)
    if existing_refs:
        rec["cited_refs"] = existing_refs


def _merge_downloaded_record(existing: dict | None, incoming: dict) -> dict:
    """Merge an incoming downloaded.json record with any existing on-disk record.

    Preserves an already-fetched full_text record over an abstract_only fallback
    and unions cross-seed cited_refs links.
    """
    incoming_is_full = incoming.get("evidence_tier") == "full_text" and bool(incoming.get("path"))
    existing_is_full = (
        isinstance(existing, dict)
        and existing.get("evidence_tier") == "full_text"
        and bool(existing.get("path"))
    )

    extra_links: list[str] = []
    if existing_is_full and not incoming_is_full:
        merged = dict(existing)
        for cr in (incoming.get("cited_refs") or []):
            if cr and cr not in extra_links:
                extra_links.append(cr)
        in_cb = incoming.get("cited_by")
        in_xml = incoming.get("xml_id")
        if in_cb and in_xml and (in_cb != merged.get("cited_by") or in_xml != merged.get("xml_id")):
            extra_links.append(f"{in_cb}:{in_xml}")
        _merge_cited_links(merged, extra_links)
        return merged

    merged = dict(incoming)
    if isinstance(existing, dict):
        for cr in (existing.get("cited_refs") or []):
            if cr and cr not in extra_links:
                extra_links.append(cr)
        ex_cb = existing.get("cited_by")
        ex_xml = existing.get("xml_id")
        if ex_cb and ex_xml and (ex_cb != merged.get("cited_by") or ex_xml != merged.get("xml_id")):
            extra_links.append(f"{ex_cb}:{ex_xml}")
        _merge_cited_links(merged, extra_links)
        if merged.get("evidence_tier") != "full_text" and existing.get("canonical_document") and not merged.get("canonical_document"):
            merged["canonical_document"] = existing["canonical_document"]
    return merged


def _checkpoint(downloaded, failed):
    """Write state to disk after every paper — crash-safe locked incremental merge.

    Keeps the exact 2-positional-arg signature for existing test monkeypatches.
    """
    with download_manifests_lock():
        disk_dl = _load_state(DOWNLOADED_JSON_PATH, {})
        if not isinstance(disk_dl, dict):
            disk_dl = {}
        disk_failed = _load_state(FAILED_DOWNLOADS_PATH, {})
        if not isinstance(disk_failed, dict):
            disk_failed = {}

        delta = getattr(_CHECKPOINT_CTX, "delta", None)
        if delta is not None:
            for k, cref_keys in (delta.get("cited_links") or {}).items():
                if isinstance(disk_dl.get(k), dict):
                    _merge_cited_links(disk_dl[k], cref_keys)
            for k, flags in (delta.get("abstract_exhausted") or {}).items():
                rec = disk_dl.get(k)
                if isinstance(rec, dict) and rec.get("evidence_tier") == "abstract_only" and not rec.get("path"):
                    rec.update(flags)
            for k, rec in (delta.get("downloaded") or {}).items():
                if isinstance(rec, dict):
                    disk_dl[k] = _merge_downloaded_record(disk_dl.get(k), rec)
                else:
                    disk_dl[k] = rec
                disk_failed.pop(k, None)
            for k in (delta.get("cleared_failed") or ()):
                disk_failed.pop(k, None)
            for k, rec in (delta.get("failed") or {}).items():
                existing_dl = disk_dl.get(k)
                if isinstance(existing_dl, dict) and existing_dl.get("evidence_tier") == "full_text" and existing_dl.get("path"):
                    continue
                disk_failed[k] = rec
        else:
            if isinstance(downloaded, dict):
                for k, rec in downloaded.items():
                    if isinstance(rec, dict):
                        disk_dl[k] = _merge_downloaded_record(disk_dl.get(k), rec)
                    else:
                        disk_dl[k] = rec
                    disk_failed.pop(k, None)
            else:
                disk_dl = downloaded
            if isinstance(failed, dict):
                for k, rec in failed.items():
                    existing_dl = disk_dl.get(k) if isinstance(disk_dl, dict) else None
                    if isinstance(existing_dl, dict) and existing_dl.get("evidence_tier") == "full_text" and existing_dl.get("path"):
                        continue
                    disk_failed[k] = rec
            else:
                disk_failed = failed

        atomic_write_json(DOWNLOADED_JSON_PATH, disk_dl, ensure_ascii=False)
        atomic_write_json(FAILED_DOWNLOADS_PATH, disk_failed, ensure_ascii=False)


def _load_state(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r") as f:
            return json.load(f)
    except json.JSONDecodeError:
        logger.warning("%s is unreadable; starting fresh.", path)
        return default


def _load_references():
    """Read agent1's output, tolerating the old flat-string format."""
    with open(EXTRACTED_CITATIONS_PATH, "r") as f:
        payload = json.load(f)

    if isinstance(payload, dict):
        return payload.get("references", [])

    # Legacy format: a list of raw citation strings.
    logger.warning("Legacy citation format detected; only raw strings available.")
    return [{"raw_reference": c, "title": None, "doi": None, "authors": []} for c in payload]


def resolve_doi(ref):
    """
    Return (doi, how). Trust agent1's DOI when it was confidently matched;
    otherwise ask Crossref using the parsed title, checking top candidates.
    """
    doi = normalise_doi(ref.get("doi")) or extract_doi_from_text(ref.get("raw_reference"))
    if doi and ref.get("doi_confidence") in TRUSTED_CONFIDENCE:
        return doi, "grobid"

    from research_assistant.shared.academic_apis import (
        _match_surnames,
        clean_reference_title,
        verify_candidate_match,
    )

    raw_title = ref.get("title")
    cleaned_title = clean_reference_title(raw_title) if raw_title else None
    query = cleaned_title or raw_title or ref.get("raw_reference")
    if not query:
        return None, None

    params = {"query.bibliographic": query, "rows": 5, "select": "DOI,title,author,issued"}
    if ref.get("authors"):
        params["query.author"] = ref["authors"][0]

    try:
        _SHARED_DOMAIN_LIMITER.wait("crossref", 0.1)
        res = requests.get(
            "https://api.crossref.org/works", params=params, headers=HEADERS, timeout=15
        )
        res.raise_for_status()
        items = res.json()["message"]["items"]
    except (requests.RequestException, KeyError, ValueError) as exc:
        logger.warning("Crossref lookup failed: %s", exc)
        return (doi, "grobid-unverified") if doi else (None, None)

    if not items:
        return (doi, "grobid-unverified") if doi else (None, None)

    target_title = raw_title
    target_author = ref.get("authors")[0] if ref.get("authors") else None
    target_year = ref.get("year")

    for cand in items:
        cand_titles = cand.get("title", [])
        cand_title = cand_titles[0] if isinstance(cand_titles, list) and cand_titles else str(cand_titles or "")
        cand_authors_raw = cand.get("author", [])
        cand_all_authors = []
        if cand_authors_raw and isinstance(cand_authors_raw, list):
            for a_obj in cand_authors_raw:
                if isinstance(a_obj, dict):
                    nm = a_obj.get("family") or a_obj.get("name")
                    if nm:
                        cand_all_authors.append(nm)
        cand_author = cand_all_authors[0] if cand_all_authors else None
        issued = cand.get("issued", {}).get("date-parts", [[None]])
        cand_year = issued[0][0] if issued and issued[0] else None

        if target_title:
            if verify_candidate_match(
                target_title,
                cand_title,
                target_author,
                cand_author,
                target_year,
                cand_year,
                candidate_authors=cand_all_authors,
            ):
                resolved = normalise_doi(cand.get("DOI"))
                if resolved:
                    return resolved, "crossref"
        else:
            # Titleless bibliographic string (e.g. APS brief citation): verify author & year if present
            if target_author and cand_author and not _match_surnames(target_author, cand_author):
                continue
            if target_year is not None and cand_year is not None:
                try:
                    if abs(int(target_year) - int(cand_year)) > 1:
                        continue
                except (ValueError, TypeError):
                    pass
            resolved = normalise_doi(cand.get("DOI"))
            if resolved:
                return resolved, "crossref"

    logger.info(
        "No Crossref candidate passed similarity check against target '%s'",
        (target_title or query)[:40],
    )
    return (doi, "grobid-unverified") if doi else (None, None)



def try_unpaywall(doi, dest_path, ref=None):
    """
    Look for an open-access PDF for this DOI.

    Unpaywall's best_oa_location is usually the publisher's own site, which
    is also the one most likely to block an automated request. Every known
    location is tried, repositories first.

    Unpaywall refuses requests without a contact email, so with UNPAYWALL_EMAIL
    unset this makes no request at all.
    """
    if not UNPAYWALL_EMAIL:
        return False, "Unpaywall skipped: set UNPAYWALL_EMAIL"
    try:
        res = requests.get(
            f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}",
            params={"email": UNPAYWALL_EMAIL},
            headers=HEADERS,
            timeout=15,
        )
    except requests.RequestException as exc:
        return False, f"Unpaywall error: {exc}"

    if res.status_code != 200:
        return False, f"Unpaywall lookup failed (HTTP {res.status_code})"

    try:
        data = res.json()
    except ValueError:
        return False, "Unpaywall returned malformed JSON"

    if not data.get("is_oa"):
        return False, "paywalled / not open access"

    # Collect every location with a PDF, best_oa_location included, then
    # de-duplicate on URL since it usually repeats one of the others.
    locations = list(data.get("oa_locations") or [])
    best = data.get("best_oa_location")
    if best:
        locations.append(best)

    candidates = []
    seen = set()
    for loc in locations:
        raw_url = (loc or {}).get("url_for_pdf") or (loc or {}).get("url")
        for url in candidate_pdf_urls(raw_url):
            if url and url not in seen:
                seen.add(url)
                candidates.append({"url": url, "host_type": (loc or {}).get("host_type") or "?"})

    if not candidates:
        return False, "open access, but no direct PDF URL"

    candidates.sort(key=lambda c: c["host_type"] != "repository")

    reasons = []
    for candidate in candidates:
        ok, reason = download_pdf(candidate["url"], dest_path)
        if ok:
            id_ok, id_reason = _verify_downloaded_pdf(dest_path, ref)
            if id_ok:
                return True, None
            reasons.append(f"{candidate['host_type']}: {id_reason}")
            continue
        reasons.append(f"{candidate['host_type']}: {reason}")

    return False, "Unpaywall PDF failed: " + "; ".join(reasons)


def try_openalex_content(doi_or_work_id, ref, dest_path):
    """Download an open-access PDF directly from OpenAlex's content server (content.openalex.org).

    Requires ``OPENALEX_API_KEY``. Accepts an OpenAlex work ID/URL (``W...``), DOI,
    or falls back to looking up the reference title via ``call_openalex_api``.
    """
    from research_assistant import config as _cfg
    from research_assistant.shared.academic_apis import (
        call_openalex_api,
        clean_reference_title,
        extract_openalex_work_id,
        openalex_content_pdf_url,
        verify_candidate_match,
    )

    api_key = OPENALEX_API_KEY or getattr(_cfg, "OPENALEX_API_KEY", None)
    if not api_key:
        return False, "OpenAlex content skipped: set OPENALEX_API_KEY"

    work_id = extract_openalex_work_id(doi_or_work_id)
    if not work_id and isinstance(ref, dict):
        work_id = extract_openalex_work_id(ref.get("openalex_id") or ref.get("url"))

    if not work_id:
        target_doi = normalise_doi(doi_or_work_id) or (normalise_doi(ref.get("doi")) if isinstance(ref, dict) else None)
        target_title = clean_reference_title(ref.get("title")) if isinstance(ref, dict) else None
        query = target_doi or target_title
        if not query:
            return False, "nothing to query OpenAlex content with"

        oa_data = call_openalex_api(query, api_key=api_key)
        if not oa_data:
            return False, "not found in OpenAlex"

        work = None
        if "results" in oa_data and isinstance(oa_data["results"], list):
            ref_authors = (ref or {}).get("authors") or []
            ref_first = ref_authors[0] if ref_authors else None
            ref_year = (ref or {}).get("year")
            for cand_w in oa_data["results"][:5]:
                if not isinstance(cand_w, dict):
                    continue
                if target_doi:
                    work = cand_w
                    break
                oa_auths = [
                    ((a or {}).get("author") or {}).get("display_name")
                    for a in (cand_w.get("authorships") or [])
                    if isinstance(a, dict) and ((a.get("author") or {}).get("display_name"))
                ]
                if target_title and verify_candidate_match(
                    target_title,
                    str(cand_w.get("title") or ""),
                    target_author=ref_first,
                    candidate_author=oa_auths[0] if oa_auths else None,
                    target_year=ref_year,
                    candidate_year=cand_w.get("publication_year"),
                    candidate_authors=oa_auths,
                    max_year_diff=2,
                ):
                    work = cand_w
                    break
        elif isinstance(oa_data, dict) and ("id" in oa_data or "title" in oa_data):
            work = oa_data

        if not isinstance(work, dict):
            return False, "not matched in OpenAlex"
        has_content = work.get("has_content")
        if isinstance(has_content, dict) and has_content.get("pdf") is False:
            return False, "not hosted on content.openalex.org"
        work_id = extract_openalex_work_id(work.get("id") or (work.get("ids") or {}).get("openalex"))

    content_url = openalex_content_pdf_url(work_id)
    if not content_url:
        return False, "no OpenAlex work ID resolved"

    _SHARED_DOMAIN_LIMITER.wait("openalex_content", 0.5)
    ok, reason = download_pdf(content_url, dest_path)
    if ok:
        id_ok, id_reason = _verify_downloaded_pdf(dest_path, ref)
        if not id_ok:
            return False, f"OpenAlex content PDF failed: {id_reason}"
        return True, None
    return False, f"OpenAlex content PDF failed: {reason}"


def try_europepmc(doi, ref, dest_path):
    """Europe PMC covers biomedical and open-access repository literature."""
    from research_assistant.shared.academic_apis import clean_reference_title, verify_candidate_match

    pmid = ref.get("pmid")
    clean_title = clean_reference_title(ref.get("title"))
    if doi:
        query = f'DOI:"{doi}"'
    elif pmid:
        query = f'EXT_ID:"{pmid}" AND SRC:MED'
    elif clean_title:
        query = f'TITLE:"{clean_title}"'
    else:
        return False, "not in Europe PMC"

    try:
        res = requests.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={"query": query, "format": "json", "pageSize": 3, "resultType": "core"},
            headers=HEADERS,
            timeout=20,
        )
        res.raise_for_status()
        results = res.json().get("resultList", {}).get("result", [])
    except (requests.RequestException, ValueError) as exc:
        return False, f"Europe PMC error: {exc}"

    if not results:
        return False, "not in Europe PMC"

    target_title = ref.get("title")
    target_author = ref.get("authors")[0] if ref.get("authors") else None
    target_year = ref.get("year")

    hit = None
    for cand in results:
        if doi or pmid:
            hit = cand
            break
        cand_title = cand.get("title") or ""
        cand_yr = cand.get("pubYear")
        cand_author = None
        auth_list = (cand.get("authorList") or {}).get("author") or []
        cand_all_authors = [
            a.get("lastName") or a.get("fullName")
            for a in auth_list
            if isinstance(a, dict) and (a.get("lastName") or a.get("fullName"))
        ]
        if cand_all_authors:
            cand_author = cand_all_authors[0]
        if target_title and verify_candidate_match(
            target_title,
            cand_title,
            target_author,
            cand_author,
            target_year,
            cand_yr,
            candidate_authors=cand_all_authors,
        ):
            hit = cand
            break

    if not hit:
        return False, "not in Europe PMC"

    urls_to_try = []
    pmcid = hit.get("pmcid")
    if pmcid and hit.get("isOpenAccess") == "Y":
        urls_to_try.append(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextPdf")

    ft_list = (hit.get("fullTextUrlList") or {}).get("fullTextUrl") or []
    for ft in ft_list:
        if not isinstance(ft, dict):
            continue
        style = (ft.get("documentStyle") or "").lower()
        avail = (ft.get("availabilityCode") or "").upper()
        u = ft.get("url")
        if u and style == "pdf" and avail in ("OA", "F"):
            for cand_u in candidate_pdf_urls(u):
                if cand_u not in urls_to_try:
                    urls_to_try.append(cand_u)

    if not urls_to_try:
        return False, "in Europe PMC but not open access"

    last_reason = "download failed"
    for url in urls_to_try:
        ok, reason = download_pdf(url, dest_path)
        if ok:
            id_ok, id_reason = _verify_downloaded_pdf(dest_path, ref)
            if id_ok:
                return True, None
            last_reason = id_reason or last_reason
            continue
        last_reason = reason or last_reason
    return False, f"Europe PMC PDF failed: {last_reason}"


# Inline formatting is part of the word — "WS<sub>2</sub>" is WS2 on arXiv, not
# "WS 2" — so those tags close up. Everything else stands between two words.
_INLINE_TAG_RE = re.compile(r"</?(?:sub|sup|i|b|em|strong|italic|bold|sc|span)\b[^>]*>", re.I)
_MARKUP_RE = re.compile(r"<[^>]+>")
_ARXIV_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "into", "using", "via", "under", "over", "their", "this", "that",
})


def arxiv_query_title(title) -> str:
    """A title arXiv's phrase index can match."""
    text = _INLINE_TAG_RE.sub("", str(title or ""))
    text = _MARKUP_RE.sub(" ", text)
    text = html.unescape(text).replace('"', " ")
    return " ".join(text.split())


def try_arxiv(ref, dest_path):
    """Fall back to arXiv, searching on explicit arxiv_id, exact title variants, or keyword+author."""
    from research_assistant.shared.academic_apis import (
        _extract_author_surname,
        title_variants,
        verify_candidate_match,
    )

    arxiv_id = (
        ref.get("arxiv_id")
        or extract_arxiv_from_text(ref.get("doi"))
        or extract_arxiv_from_text(ref.get("url"))
        or extract_arxiv_from_text(ref.get("raw_reference"))
    )
    title = arxiv_query_title(ref.get("title"))
    raw = ref.get("raw_reference")
    if not (arxiv_id or title or raw):
        return False, "nothing to search arXiv with"

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    target_title = ref.get("title")
    target_author = ref.get("authors")[0] if ref.get("authors") else None
    target_year = ref.get("year")

    def _query_entries(url: str):
        res = requests.get(url, headers=HEADERS, timeout=20)
        res.raise_for_status()
        root = ET.fromstring(res.content)
        return root.findall("atom:entry", ns)

    urls = []
    if arxiv_id:
        clean_aid = re.sub(r"^arxiv:", "", str(arxiv_id).strip(), flags=re.IGNORECASE)
        urls.append(
            "https://export.arxiv.org/api/query?id_list="
            f"{urllib.parse.quote(clean_aid)}&max_results=2"
        )
    elif title:
        variants = title_variants(title) or [title]
        for v in variants:
            q_str = f'ti:"{arxiv_query_title(v)}"'
            u = (
                "https://export.arxiv.org/api/query?search_query="
                f"{urllib.parse.quote(q_str)}&max_results=5"
            )
            if u not in urls:
                urls.append(u)
        content_words = [
            w for w in re.findall(r"[A-Za-z0-9]{3,}", variants[0])
            if w.lower() not in _ARXIV_STOPWORDS and not w.isdigit()
        ]
        surname = _extract_author_surname(target_author) if target_author else ""
        if len(content_words) >= 4 and surname:
            ti_clause = " AND ".join(f"ti:{w}" for w in content_words[:7])
            kw_query = f"({ti_clause}) AND au:{surname}"
            urls.append(
                "https://export.arxiv.org/api/query?search_query="
                f"{urllib.parse.quote(kw_query)}&max_results=5"
            )
    else:
        query = f'all:"{raw[:200]}"'
        urls.append(
            "https://export.arxiv.org/api/query?search_query="
            f"{urllib.parse.quote(query)}&max_results=3"
        )

    saw_any_entry = False
    matched_entry = None
    for idx_u, url in enumerate(urls):
        try:
            entries = _query_entries(url)
        except (requests.RequestException, ET.ParseError) as exc:
            if idx_u == 0:
                return False, f"arXiv error: {exc}"
            continue
        if not entries:
            continue
        saw_any_entry = True
        for entry in entries:
            cand_title = " ".join((entry.findtext("atom:title", "", ns)).split())
            cand_authors = [a.findtext("atom:name", "", ns) for a in entry.findall("atom:author", ns)]
            cand_author = cand_authors[0] if cand_authors else None
            pub = entry.findtext("atom:published", "", ns)
            cand_year = int(pub[:4]) if pub and pub[:4].isdigit() else None
            arxiv_doi = normalise_doi(entry.findtext("{http://arxiv.org/schemas/atom}doi", "", ns))
            ref_doi = normalise_doi(ref.get("doi"))

            if ref_doi and arxiv_doi and ref_doi == arxiv_doi:
                matched_entry = entry
                break
            if arxiv_id and not target_title:
                matched_entry = entry
                break
            if target_title:
                # arXiv preprints are routinely posted 1-3 years before journal publication
                eff_max_yr = 1
                if target_year is not None and cand_year is not None:
                    try:
                        if 0 <= int(target_year) - int(cand_year) <= 3:
                            eff_max_yr = 3
                    except (TypeError, ValueError):
                        pass
                if verify_candidate_match(
                    target_title,
                    cand_title,
                    target_author,
                    cand_author,
                    target_year,
                    cand_year,
                    candidate_authors=cand_authors,
                    max_year_diff=eff_max_yr,
                ):
                    matched_entry = entry
                    break
            elif arxiv_id:
                matched_entry = entry
                break
        if matched_entry is not None:
            break

    if not saw_any_entry:
        return False, "not found on arXiv"
    if matched_entry is None:
        if not target_title and not arxiv_id:
            return False, "arXiv match lacked title/ID verification"
        return False, "arXiv match was a different paper (similarity verification failed)"

    pdf_link = None
    for link in matched_entry.findall("atom:link", ns):
        if link.attrib.get("title") == "pdf":
            pdf_link = link.attrib.get("href", "").replace("http://", "https://")
            break
    if not pdf_link and arxiv_id:
        clean_aid = re.sub(r"^arxiv:", "", str(arxiv_id).strip(), flags=re.IGNORECASE)
        pdf_link = f"https://arxiv.org/pdf/{clean_aid}.pdf"

    if not pdf_link:
        return False, "no PDF link on arXiv"
    if not pdf_link.endswith(".pdf"):
        pdf_link += ".pdf"

    ok, reason = download_pdf(pdf_link, dest_path)
    if ok:
        id_ok, id_reason = _verify_downloaded_pdf(dest_path, ref)
        if not id_ok:
            return False, f"arXiv PDF failed: {id_reason}"
    return ok, None if ok else f"arXiv PDF failed: {reason}"


_DATACITE_ARXIV_DOI_RE = re.compile(
    r"(?i)^(?:https?://(?:dx\.)?doi\.org/)?10\.48550/arxiv\."
)


def _is_datacite_arxiv_doi(doi: str | None) -> bool:
    return bool(doi and _DATACITE_ARXIV_DOI_RE.search(str(doi).strip()))


class _DomainRateLimiter:
    """Thread-safe per-domain spacing limiter shared across concurrent fetch_papers() runs.

    First call to each domain incurs zero wait; subsequent calls wait only the
    remaining interval since the previous request to that same domain so parallel
    workers hitting different providers (Crossref, Unpaywall, Europe PMC, arXiv)
    never stall each other.
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._last_ts: dict[str, float] = {}

    def reset(self) -> None:
        with self._guard:
            self._last_ts.clear()

    def wait(self, domain: str, min_interval: float) -> None:
        if not min_interval or min_interval <= 0:
            return
        with self._guard:
            lock = self._locks.get(domain)
            if lock is None:
                lock = threading.Lock()
                self._locks[domain] = lock
        with lock:
            now = time.monotonic()
            last = self._last_ts.get(domain)
            if last is not None:
                remaining = min_interval - (now - last)
                if remaining > 0:
                    time.sleep(remaining)
            self._last_ts[domain] = time.monotonic()


_SHARED_DOMAIN_LIMITER = _DomainRateLimiter()


def score_reference_for_fetch(
    ref: dict,
    context_profile: dict | None = None,
    seed_cite_count: int = 1,
) -> float:
    """Domain-agnostic priority score for ordering/triaging cited references.

    Combines:
      1. Multi-seed co-citation frequency (strongest structural signal).
      2. Semantic alignment with Agent 0's ``context_profile`` (``required_facets``,
         ``key_concepts``, ``subtopics``, ``synonyms``) over title + raw citation
         + optional in-text citation contexts (zero hardcoded domain blacklists).
      3. Minor identifier-readiness tie-breaker (arXiv ID / DOI availability).
    """
    score = 0.0
    if seed_cite_count and seed_cite_count > 1:
        score += 2.5 * min(3, seed_cite_count - 1)

    if isinstance(context_profile, dict) and context_profile:
        from research_assistant.agents.agent0_discoverer import (
            _FUNCTION_WORDS,
            _extract_query_tokens,
            _flatten_synonyms,
            _phrase_match_fraction,
            _pillar_coverage_score,
            _sanitize_required_facets,
            _split_query_clauses,
            _token_stem,
        )

        title_text = str(ref.get("title") or "").strip()
        raw_text = str(ref.get("raw_reference") or "").strip()
        ctx_snips = ref.get("citation_contexts") or []
        if isinstance(ctx_snips, list):
            ctx_text = " ".join(str(s) for s in ctx_snips if s)
        else:
            ctx_text = str(ctx_snips or "")

        combined = " ".join(p for p in (title_text, raw_text, ctx_text) if p).strip()
        if combined:
            low = combined.lower()
            tokens = [
                t for t in re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", combined)
                if t.lower() not in _FUNCTION_WORDS
            ]
            stems = {_token_stem(t) for t in tokens}

            key_concepts = [str(x) for x in (context_profile.get("key_concepts") or []) if x]
            subtopics = [str(x) for x in (context_profile.get("subtopics") or []) if x]
            syn_list = _flatten_synonyms(context_profile.get("synonyms"))
            core_problem = str(context_profile.get("core_problem") or "")
            raw_query = str(context_profile.get("raw_query") or "")

            matches = 0.0
            seen_stems: list[set[str]] = []
            for weight, phrases in ((2.0, key_concepts), (1.4, subtopics), (1.0, syn_list)):
                for ph in phrases:
                    p_stems = {_token_stem(t) for t in _extract_query_tokens(ph)}
                    if p_stems and any(p_stems <= prev for prev in seen_stems):
                        continue
                    frac = _phrase_match_fraction(ph, low, tokens, stems)
                    if frac > 0:
                        matches += weight * frac
                        if p_stems:
                            seen_stems.append(p_stems)

            core_stems = {_token_stem(w) for w in _extract_query_tokens(f"{raw_query} {core_problem}")}
            matches += min(3.0, len(stems & core_stems) * 0.75)
            s_overlap = min(1.0, matches / 4.5)

            raw_pillars = context_profile.get("required_facets")
            if isinstance(raw_pillars, list) and raw_pillars:
                pillars = _sanitize_required_facets(raw_pillars, [])
            else:
                facet_src = raw_query if raw_query.strip() else (core_problem if len(core_problem.split()) <= 8 else "")
                pillars = [[" ".join(cl)] for cl in _split_query_clauses(facet_src) if cl]

            if len(pillars) >= 2:
                f_scores = [_pillar_coverage_score(p_terms, low, tokens, stems) for p_terms in pillars]
                if all(fs > 0.0 for fs in f_scores):
                    prod = 1.0
                    for fs in f_scores:
                        prod *= fs
                    s_overlap = min(1.0, s_overlap * 1.2) * (prod ** (1.0 / len(f_scores)))
                else:
                    hits = sum(1 for fs in f_scores if fs > 0.0)
                    s_overlap = s_overlap * (0.55 + 0.45 * (hits / len(pillars)))

            score += 8.0 * s_overlap

    # Mild tie-breaker favoring fast, resolvable OA identifiers
    if ref.get("arxiv_id") or extract_arxiv_from_text(ref.get("doi")) or extract_arxiv_from_text(ref.get("raw_reference")):
        score += 0.35
    elif ref.get("doi"):
        score += 0.20

    return round(score, 4)


def rank_references_for_fetch(
    remaining: list[tuple[str, dict]],
    context_profile: dict | None = None,
    seed_cite_counts: dict[str, int] | None = None,
    max_papers: int | None = None,
) -> tuple[list[tuple[str, dict]], int]:
    """Order *remaining* references by relevance + co-citation priority, optionally capping to *max_papers*.

    When neither *context_profile* nor multi-seed co-citations are present, preserves
    the original bibliography order unless *max_papers* truncates it.
    Returns ``(selected_remaining, deferred_count)``.
    """
    counts = seed_cite_counts or {}
    has_co_citations = any(c > 1 for c in counts.values())
    if (isinstance(context_profile, dict) and context_profile) or has_co_citations:
        ranked = sorted(
            remaining,
            key=lambda item: score_reference_for_fetch(
                item[1],
                context_profile=context_profile,
                seed_cite_count=counts.get(item[0], 1),
            ),
            reverse=True,
        )
    else:
        ranked = list(remaining)

    cap = int(max_papers) if max_papers is not None else FETCH_MAX_PAPERS
    if cap > 0 and len(ranked) > cap:
        return ranked[:cap], len(ranked) - cap
    return ranked, 0


def _fetch_single_reference(
    key: str,
    ref: dict,
    *,
    paper_index: PaperIndex,
    existing_rec: dict | None,
    is_upgradable_abstract: bool,
    limiter: _DomainRateLimiter | None = None,
) -> dict:
    """Resolve and download a single reference (safe to run inside a worker thread).

    Returns a self-contained outcome dict that the caller merges on the main thread
    into ``downloaded`` / ``failed`` manifests.
    """
    limiter = limiter or _SHARED_DOMAIN_LIMITER
    label = (ref.get("title") or ref.get("raw_reference") or key)[:70]
    dest = os.path.join(PULLED_PDFS_DIR, filename_for(key))
    record_path = dest
    reasons: list[str] = []
    saved = False
    saved_fulltext = False
    saved_inline_record: dict | None = None
    provider = None

    raw_doi = normalise_doi(ref.get("doi")) or extract_doi_from_text(ref.get("raw_reference"))
    doi = raw_doi
    how = "grobid" if (raw_doi and ref.get("doi_confidence") in TRUSTED_CONFIDENCE) else None
    arxiv_id = (
        ref.get("arxiv_id")
        or extract_arxiv_from_text(ref.get("doi"))
        or extract_arxiv_from_text(ref.get("raw_reference"))
    )

    prev_refs = (existing_rec or {}).get("cited_refs") if isinstance(existing_rec, dict) else None
    is_abstract_upgrade = bool(
        isinstance(existing_rec, dict)
        and existing_rec.get("evidence_tier") == "abstract_only"
        and not existing_rec.get("path")
    )

    try:
        # 1. Instant local-first short-circuit (0 network calls for corpus/disk hits)
        corpus_hit = paper_index.find_by_ids(doi=raw_doi, arxiv_id=arxiv_id) if (raw_doi or arxiv_id) else None
        if corpus_hit and not _corpus_hit_matches_ref(corpus_hit, ref):
            corpus_hit = None
        if not corpus_hit and ref.get("title") and ref.get("authors"):
            corpus_hit = paper_index.find_by_title_author(ref.get("title"), ref.get("authors") or ())
            if corpus_hit and not _corpus_hit_matches_ref(corpus_hit, ref):
                corpus_hit = None
        if corpus_hit and os.path.isfile(corpus_hit.path):
            saved = saved_fulltext = True
            provider = "corpus"
            record_path = corpus_hit.path
            logger.info("    already in corpus -> %s", corpus_hit.path)
        elif is_saved_pdf(dest) and not is_abstract_upgrade and _verify_downloaded_pdf(dest, ref)[0]:
            saved = saved_fulltext = True
            provider = "local_file"
            logger.info("    already on disk -> %s", os.path.basename(dest))
        else:
            # 2. arXiv fast-path: explicit arXiv preprints skip Crossref/Unpaywall/EuropePMC
            tried_arxiv = False
            has_publisher_doi = bool(raw_doi and not _is_datacite_arxiv_doi(raw_doi))
            if arxiv_id and not has_publisher_doi:
                limiter.wait("arxiv", ARXIV_RATE_LIMIT)
                ref_for_arxiv = dict(ref, arxiv_id=arxiv_id) if not ref.get("arxiv_id") else ref
                saved, reason = try_arxiv(ref_for_arxiv, dest)
                tried_arxiv = True
                if saved:
                    saved_fulltext = True
                    provider = "arxiv"
                else:
                    reasons.append(reason)

            # 3. Standard resolution + download ladder
            if not saved:
                doi, how = resolve_doi(ref)
                if not arxiv_id and doi:
                    arxiv_id = extract_arxiv_from_text(doi)

                # Re-check local corpus if Crossref newly uncovered a DOI or arXiv ID
                if (doi and doi != raw_doi) or (arxiv_id and arxiv_id != ref.get("arxiv_id")):
                    corpus_hit = paper_index.find_by_ids(doi=doi, arxiv_id=arxiv_id)
                    if corpus_hit and not _corpus_hit_matches_ref(corpus_hit, ref):
                        corpus_hit = None
                    if corpus_hit and os.path.isfile(corpus_hit.path):
                        saved = saved_fulltext = True
                        provider = "corpus"
                        record_path = corpus_hit.path
                        logger.info("    already in corpus -> %s", corpus_hit.path)

                if not saved and doi:
                    if UNPAYWALL_EMAIL:
                        limiter.wait("unpaywall", UNPAYWALL_SLEEP)
                    saved, reason = _call_try_unpaywall(doi, dest, ref)
                    if saved:
                        saved_fulltext = True
                        provider = "unpaywall"
                    else:
                        reasons.append(reason)
                elif not saved and not doi:
                    reasons.append("no DOI resolved")

                # Europe PMC does not index arXiv-only preprints (10.48550/arxiv.*)
                if not saved and ((doi and not _is_datacite_arxiv_doi(doi)) or ref.get("pmid")):
                    limiter.wait("europepmc", 0.1)
                    saved, reason = try_europepmc(doi, ref, dest)
                    if saved:
                        saved_fulltext = True
                        provider = "europepmc"
                    else:
                        reasons.append(reason)

                if not saved and not tried_arxiv:
                    limiter.wait("arxiv", ARXIV_RATE_LIMIT)
                    ref_for_arxiv = dict(ref, arxiv_id=arxiv_id) if arxiv_id and not ref.get("arxiv_id") else ref
                    saved, reason = try_arxiv(ref_for_arxiv, dest)
                    if saved:
                        saved_fulltext = True
                        provider = "arxiv"
                    else:
                        reasons.append(reason)

    except Exception as exc:
        logger.exception("Unhandled error on %s", key)
        reasons.append(str(exc))

    biblio: dict = {}
    if not saved:
        try:
            biblio = _fetch_biblio_for_ref(doi or ref.get("title") or key, ref)
            if isinstance(biblio, dict):
                bib_doi = normalise_doi(biblio.get("doi"))
                bib_arxiv = biblio.get("arxiv_id")

                # Check if newly discovered DOI/arXiv matches an existing local corpus PDF
                if (bib_doi and bib_doi != doi) or (bib_arxiv and bib_arxiv != arxiv_id):
                    c_hit = paper_index.find_by_ids(doi=bib_doi or doi, arxiv_id=bib_arxiv or arxiv_id)
                    if c_hit and not _corpus_hit_matches_ref(c_hit, ref):
                        c_hit = None
                    if c_hit and os.path.isfile(c_hit.path):
                        saved = saved_fulltext = True
                        provider = "corpus"
                        record_path = c_hit.path
                        doi = doi or bib_doi
                        arxiv_id = arxiv_id or bib_arxiv
                        logger.info("    matched corpus via OpenAlex/S2 IDs -> %s", c_hit.path)

                # If OpenAlex/S2 uncovered an arXiv ID we didn't have earlier, fetch the arXiv PDF directly
                if not saved and bib_arxiv and bib_arxiv != arxiv_id:
                    arxiv_id = bib_arxiv
                    limiter.wait("arxiv", ARXIV_RATE_LIMIT)
                    ref_for_bib_arxiv = dict(ref, arxiv_id=bib_arxiv)
                    ok_ax, r_ax = try_arxiv(ref_for_bib_arxiv, dest)
                    if ok_ax:
                        saved = saved_fulltext = True
                        provider = "arxiv"
                        logger.info("    saved full text via OpenAlex-resolved arXiv (%s) -> %s", bib_arxiv, label[:50])
                    else:
                        reasons.append(r_ax)

                oa_urls = list(biblio.get("oa_pdf_urls") or [])
                if biblio.get("oa_pdf_url") and biblio["oa_pdf_url"] not in oa_urls:
                    oa_urls.insert(0, biblio["oa_pdf_url"])
                if OPENALEX_API_KEY and biblio.get("openalex_id") and biblio.get("has_openalex_pdf") is not False:
                    from research_assistant.shared.academic_apis import openalex_content_pdf_url

                    c_pdf = openalex_content_pdf_url(biblio.get("openalex_id"))
                    if c_pdf and c_pdf not in oa_urls:
                        oa_urls.append(c_pdf)

                if not saved and oa_urls:
                    oa_reasons = []
                    for oa_url in oa_urls:
                        oa_low = oa_url.lower()
                        is_oa_content = "content.openalex.org/" in oa_low
                        if is_oa_content:
                            limiter.wait("openalex_content", 0.5)
                        elif "arxiv.org/" in oa_low:
                            limiter.wait("arxiv", ARXIV_RATE_LIMIT)
                        elif "ebi.ac.uk/europepmc" in oa_low:
                            limiter.wait("europepmc", 0.1)
                        logger.info("    attempting direct OA PDF from bibliometrics: %s", oa_url[:60])
                        ok, reason = download_pdf(oa_url, dest)
                        if ok:
                            id_ok, id_reason = _verify_downloaded_pdf(dest, ref)
                            if not id_ok:
                                oa_reasons.append(id_reason)
                                continue
                            url_provider = "openalex_content" if is_oa_content else "oa_pdf_url"
                            rec_dict = DownloadedPaper(
                                key=key,
                                path=dest,
                                evidence_tier="full_text",
                                abstract=(biblio.get("abstract") or "").strip(),
                                is_retracted=bool(biblio.get("is_retracted", False)),
                                citation_count=biblio.get("citation_count") if biblio.get("citation_count") is not None else 0,
                                provider=url_provider,
                                fetched_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                title=ref.get("title") or biblio.get("title") or "",
                                venue=(ref.get("venue") or ref.get("container") or ref.get("journal") or biblio.get("venue") or "").strip(),
                                raw_reference=ref.get("raw_reference") or "",
                                doi=doi or bib_doi or biblio.get("doi"),
                                arxiv_id=arxiv_id or bib_arxiv,
                                doi_source=how or ("openalex" if bib_doi else None),
                                authoritative=is_authoritative(key),
                                cited_by=ref.get("source_file"),
                                xml_id=ref.get("xml_id"),
                            ).to_dict()
                            if prev_refs:
                                rec_dict["cited_refs"] = prev_refs
                            saved_inline_record = rec_dict
                            saved = saved_fulltext = True
                            provider = url_provider
                            logger.info("    saved full text via %s -> %s", url_provider, label[:50])
                            break
                        oa_reasons.append(reason)
                    if not saved and oa_reasons:
                        reasons.append(f"oa_pdf_url failed: {oa_reasons[0]}")

                # If OpenAlex/S2 uncovered a DOI we didn't have earlier, try Unpaywall/EuropePMC
                if not saved and bib_doi and not doi:
                    doi = bib_doi
                    how = how or "openalex"
                    if UNPAYWALL_EMAIL:
                        limiter.wait("unpaywall", UNPAYWALL_SLEEP)
                    ok_u, r_u = _call_try_unpaywall(doi, dest, ref)
                    if ok_u:
                        saved = saved_fulltext = True
                        provider = "unpaywall"
                    elif not _is_datacite_arxiv_doi(doi):
                        limiter.wait("europepmc", 0.1)
                        ok_e, r_e = try_europepmc(doi, ref, dest)
                        if ok_e:
                            saved = saved_fulltext = True
                            provider = "europepmc"

                if not saved:
                    abstract_cand = (biblio.get("abstract") or "").strip()
                    if len(abstract_cand) >= 50:
                        rec_dict = DownloadedPaper(
                            key=key,
                            path=None,
                            evidence_tier="abstract_only",
                            abstract=abstract_cand,
                            is_retracted=bool(biblio.get("is_retracted", False)),
                            citation_count=biblio.get("citation_count") if biblio.get("citation_count") is not None else 0,
                            provider="openalex" if (doi or biblio.get("doi")) else "abstract_only",
                            fetched_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            title=ref.get("title") or biblio.get("title") or "",
                            venue=(ref.get("venue") or ref.get("container") or ref.get("journal") or biblio.get("venue") or "").strip(),
                            raw_reference=ref.get("raw_reference") or "",
                            doi=doi or bib_doi or biblio.get("doi"),
                            arxiv_id=arxiv_id or bib_arxiv,
                            doi_source=how,
                            authoritative=is_authoritative(key),
                            cited_by=ref.get("source_file"),
                            xml_id=ref.get("xml_id"),
                        ).to_dict()
                        if not any(_is_retryable(r) for r in reasons):
                            rec_dict["oa_exhausted"] = True
                            if OPENALEX_API_KEY:
                                rec_dict["openalex_content_checked"] = True
                        if prev_refs:
                            rec_dict["cited_refs"] = prev_refs
                        saved_inline_record = rec_dict
                        saved = True
                        logger.info("    saved abstract-only -> %s", label[:50])
        except Exception as exc:
            logger.debug("Abstract fallback check failed for %s: %s", key, exc)

    if saved and saved_fulltext and saved_inline_record is None:
        if not existing_rec or existing_rec.get("evidence_tier") != "full_text":
            if not biblio and not (ref.get("abstract") and ref.get("citation_count") is not None):
                try:
                    biblio = fetch_bibliometrics_and_abstract(doi or ref.get("title") or key)
                except Exception:
                    biblio = {}
            rec_dict = DownloadedPaper(
                key=key,
                path=record_path,
                provider=provider,
                fetched_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                title=ref.get("title") or (biblio.get("title") if isinstance(biblio, dict) else None),
                venue=(
                    ref.get("venue")
                    or ref.get("container")
                    or ref.get("journal")
                    or (biblio.get("venue") if isinstance(biblio, dict) else "")
                    or ""
                ).strip(),
                raw_reference=ref.get("raw_reference"),
                doi=doi or (normalise_doi(biblio.get("doi")) if isinstance(biblio, dict) else None),
                arxiv_id=arxiv_id or (biblio.get("arxiv_id") if isinstance(biblio, dict) else None),
                doi_source=how,
                authoritative=is_authoritative(key),
                cited_by=ref.get("source_file"),
                xml_id=ref.get("xml_id"),
                abstract=ref.get("abstract") or (biblio.get("abstract") if isinstance(biblio, dict) else "") or "",
                citation_count=ref.get("citation_count") if ref.get("citation_count") is not None else ((biblio.get("citation_count") if isinstance(biblio, dict) and biblio.get("citation_count") is not None else 0)),
                is_retracted=bool(ref.get("is_retracted", False) or (biblio.get("is_retracted", False) if isinstance(biblio, dict) else False)),
                evidence_tier="full_text",
            ).to_dict()
            if prev_refs:
                rec_dict["cited_refs"] = prev_refs
            saved_inline_record = rec_dict

    return {
        "key": key,
        "ref": ref,
        "label": label,
        "saved": saved,
        "saved_fulltext": saved_fulltext,
        "record": saved_inline_record,
        "record_path": record_path,
        "provider": provider,
        "doi": doi,
        "how": how,
        "reasons": reasons,
        "is_upgradable_abstract": is_upgradable_abstract,
    }


def fetch_papers(
    source_file: str | None = None,
    *,
    source_files: list[str] | set[str] | None = None,
    context_profile: dict | None = None,
    max_papers: int | None = None,
    workers: int | None = None,
):
    references = _load_references()
    scope_set: set[str] = set()
    if source_files:
        scope_set.update(str(sf) for sf in source_files if sf)
    if source_file:
        scope_set.add(str(source_file))
    if scope_set:
        scoped = [r for r in references if isinstance(r, dict) and r.get("source_file") in scope_set]
        if scoped or any(isinstance(r, dict) and r.get("source_file") for r in references):
            references = scoped
    os.makedirs(PULLED_PDFS_DIR, exist_ok=True)

    with download_manifests_lock():
        downloaded = _load_state(DOWNLOADED_JSON_PATH, {})
        if not isinstance(downloaded, dict):
            downloaded = {}
        failed = _load_state(FAILED_DOWNLOADS_PATH, {})
        if isinstance(failed, list) or not isinstance(failed, dict):  # legacy shape
            failed = {}

    delta: dict = {
        "downloaded": {},
        "failed": {},
        "cleared_failed": set(),
        "cited_links": {},
        "abstract_exhausted": {},
    }

    # One entry per distinct source, even when several papers cite it.
    # Also track multi-seed co-citation counts and cross-paper (source_file, xml_id) links.
    unique: dict[str, dict] = {}
    seed_sources_by_key: dict[str, set[str]] = {}
    extra_cited_refs_by_key: dict[str, list[str]] = {}
    cited_links_dirty = False
    for ref in references:
        raw = ref.get("raw_reference") or ""
        if raw and len(raw) > MAX_CITATION_LEN:
            continue
        key = source_key(ref)
        if not key:
            continue
        src_file = ref.get("source_file")
        xid = ref.get("xml_id")
        if src_file:
            seed_sources_by_key.setdefault(key, set()).add(str(src_file))
        if key not in unique:
            unique[key] = ref
        else:
            # Preserve cross-seed citation links when multiple seeds cite the same new paper
            if src_file and xid:
                first_ref = unique[key]
                if first_ref.get("source_file") != src_file or first_ref.get("xml_id") != xid:
                    cref_key = f"{src_file}:{xid}"
                    lst = extra_cited_refs_by_key.setdefault(key, [])
                    if cref_key not in lst:
                        lst.append(cref_key)

        existing = downloaded.get(key)
        if isinstance(existing, dict) and src_file and xid:
            if existing.get("cited_by") != src_file or existing.get("xml_id") != xid:
                cref_key = f"{src_file}:{xid}"
                cited_refs = existing.get("cited_refs")
                if not isinstance(cited_refs, list):
                    cited_refs = []
                if cref_key not in cited_refs:
                    cited_refs.append(cref_key)
                    existing["cited_refs"] = cited_refs
                    dl_links = delta["cited_links"].setdefault(key, [])
                    if cref_key not in dl_links:
                        dl_links.append(cref_key)
                    cited_links_dirty = True

    seed_cite_counts = {k: len(srcs) for k, srcs in seed_sources_by_key.items()}
    logger.info("%d references collapse to %d distinct sources.", len(references), len(unique))

    retryable = {
        k for k, record in failed.items()
        if _is_retryable((record or {}).get("reason") if isinstance(record, dict) else None)
    }
    upgradable_abstracts = {
        k for k, record in downloaded.items()
        if isinstance(record, dict)
        and record.get("evidence_tier") == "abstract_only"
        and not record.get("path")
        and (
            not record.get("oa_exhausted")
            or (bool(OPENALEX_API_KEY) and not record.get("openalex_content_checked"))
        )
    }
    remaining = [
        (k, r) for k, r in unique.items()
        if (k not in downloaded or k in upgradable_abstracts)
        and (k not in failed or k in retryable)
    ]
    if len(remaining) < len(unique):
        logger.info("Skipping %d already processed.", len(unique) - len(remaining))
    retrying = len(retryable & {k for k, _ in remaining})
    if retrying:
        logger.info("Retrying %d that previously failed for a transient reason.", retrying)

    # Order by relevance + co-citation priority, and apply optional max_papers budget cap
    remaining, deferred_count = rank_references_for_fetch(
        remaining,
        context_profile=context_profile,
        seed_cite_counts=seed_cite_counts,
        max_papers=max_papers,
    )
    if deferred_count:
        logger.info(
            "Triaged fetch queue to top %d references (%d lower-priority references deferred).",
            len(remaining),
            deferred_count,
        )

    prev_delta = getattr(_CHECKPOINT_CTX, "delta", None)
    _CHECKPOINT_CTX.delta = delta
    try:
        if cited_links_dirty and not remaining:
            _checkpoint(downloaded, failed)

        paper_index = PaperIndex.load(PAPER_INDEX_PATH)
        effective_workers = max(1, int(workers if workers is not None else FETCH_WORKERS))
        limiter = _SHARED_DOMAIN_LIMITER

        already_in_library_keys = {
            k for k in unique
            if k in downloaded and k not in upgradable_abstracts
        }
        already_in_library_count = len(already_in_library_keys)
        run_counts = {
            "new_fulltext": 0,
            "new_abstract": 0,
            "failed": 0,
        }
        verbose_item_events = len(remaining) <= 6

        _PROVIDER_LABELS = {
            "oa_pdf_url": "open-access link",
            "unpaywall": "Unpaywall",
            "arxiv": "arXiv",
            "europepmc": "Europe PMC",
            "openalex": "OpenAlex",
            "semanticscholar": "Semantic Scholar",
            "corpus": "shared library",
            "crossref": "Crossref",
        }

        def _human_reason(reasons_list: list[str]) -> str:
            joined = " | ".join(r for r in reasons_list if r).lower()
            if not joined:
                return "no open-access copy found"
            if "paywall" in joined or "no oa" in joined or "403" in joined:
                return "paywalled / no open-access PDF"
            if "429" in joined or "rate" in joined:
                return "repository rate-limited"
            if "timeout" in joined or "timed out" in joined:
                return "download timed out"
            if "not found" in joined or "no doi" in joined:
                return "not found in open-access catalogs"
            return pipeline_status.short_text(" | ".join(r for r in reasons_list if r), 42)

        def _scoped_progress_detail(completed_idx: int, current_label: str = "") -> str:
            scoped_avail = sum(1 for k in unique if k in downloaded)
            scoped_unavail = sum(1 for k in unique if k in failed and k not in downloaded)
            bits = []
            if run_counts["new_fulltext"]:
                bits.append(f"{pipeline_status.pluralize(run_counts['new_fulltext'], 'new PDF')}")
            if run_counts["new_abstract"]:
                bits.append(f"{pipeline_status.pluralize(run_counts['new_abstract'], 'abstract')}")
            if already_in_library_count:
                bits.append(f"{already_in_library_count} reused from library")
            breakdown = f" ({', '.join(bits)})" if bits else ""
            prefix = f"Checked {completed_idx}/{len(remaining)} · " if remaining else ""
            return f"{prefix}Available: {scoped_avail}/{len(unique)}{breakdown} · Unavailable: {scoped_unavail}"

        def _apply_outcome(completed_idx: int, outcome: dict) -> None:
            key = outcome["key"]
            ref = outcome["ref"]
            label = outcome["label"]
            short_lbl = pipeline_status.short_text(label, 58)
            saved = outcome["saved"]
            saved_fulltext = outcome["saved_fulltext"]
            rec_dict = outcome["record"]
            provider = outcome["provider"]
            reasons = outcome["reasons"]

            if saved:
                if rec_dict is not None:
                    extra_refs = extra_cited_refs_by_key.get(key)
                    if extra_refs:
                        cited_refs = list(rec_dict.get("cited_refs") or [])
                        for cr in extra_refs:
                            if cr not in cited_refs:
                                cited_refs.append(cr)
                        rec_dict["cited_refs"] = cited_refs
                    downloaded[key] = rec_dict
                    failed.pop(key, None)
                    delta["downloaded"][key] = rec_dict
                    delta["cleared_failed"].add(key)
                    delta["failed"].pop(key, None)
                    if saved_fulltext:
                        run_counts["new_fulltext"] += 1
                        if provider != "oa_pdf_url":
                            logger.info("    saved -> %s", os.path.basename(outcome["record_path"]))
                        if verbose_item_events:
                            prov_lbl = _PROVIDER_LABELS.get(str(provider or "").lower(), provider or "open-access")
                            pipeline_status.add_event(f"✅ Downloaded ({prov_lbl}): {short_lbl}")
                    else:
                        run_counts["new_abstract"] += 1
                        if verbose_item_events:
                            pipeline_status.add_event(f"📄 Saved abstract (full text paywalled): {short_lbl}")
                pipeline_status.update_progress(
                    item_current=completed_idx,
                    item_total=len(remaining),
                    item_unit="references",
                    current_item_name=short_lbl,
                    detail=_scoped_progress_detail(completed_idx, short_lbl),
                )
            elif outcome["is_upgradable_abstract"] and key in downloaded:
                if not any(_is_retryable(r) for r in reasons):
                    downloaded[key]["oa_exhausted"] = True
                    flags = {"oa_exhausted": True}
                    if OPENALEX_API_KEY:
                        downloaded[key]["openalex_content_checked"] = True
                        flags["openalex_content_checked"] = True
                    delta["abstract_exhausted"].setdefault(key, {}).update(flags)
                pipeline_status.update_progress(
                    item_current=completed_idx,
                    item_total=len(remaining),
                    item_unit="references",
                    current_item_name=short_lbl,
                    detail=_scoped_progress_detail(completed_idx, short_lbl),
                )
            else:
                reason_str = " | ".join(r for r in reasons if r) or "fetch failed"
                record = {
                    "key": key,
                    "doi": outcome["doi"],
                    "doi_source": outcome["how"],
                    "authoritative": is_authoritative(key),
                    "title": ref.get("title"),
                    "container": ref.get("container") or ref.get("venue") or ref.get("journal"),
                    "cited_by": ref.get("source_file"),
                    "xml_id": ref.get("xml_id"),
                    "raw_reference": ref.get("raw_reference"),
                    "reason": reason_str,
                }
                failed[key] = record
                delta["failed"][key] = record
                run_counts["failed"] += 1
                logger.info("    unavailable: %s", record["reason"])
                if verbose_item_events:
                    pipeline_status.add_event(f"⚠️ Unavailable ({_human_reason(reasons)}): {short_lbl}")
                pipeline_status.update_progress(
                    item_current=completed_idx,
                    item_total=len(remaining),
                    item_unit="references",
                    current_item_name=short_lbl,
                    detail=_scoped_progress_detail(completed_idx, short_lbl),
                )
            if not verbose_item_events and len(remaining) >= 30 and completed_idx % 25 == 0 and completed_idx < len(remaining):
                pipeline_status.add_event(
                    f"📥 Checked {completed_idx}/{len(remaining)} references "
                    f"({pipeline_status.pluralize(run_counts['new_fulltext'], 'new PDF')}, "
                    f"{pipeline_status.pluralize(run_counts['new_abstract'], 'abstract')}, "
                    f"{run_counts['failed']} paywalled)"
                )

        standalone = not pipeline_status.get_status().get("active")
        init_scoped_avail = sum(1 for k in unique if k in downloaded)
        init_scoped_unavail = sum(1 for k in unique if k in failed and k not in downloaded)
        with pipeline_status.track_stage(
            "fetch",
            "Fetching referenced papers",
            current_step=4,
            total_steps=5,
            item_total=len(remaining),
            detail=(
                f"Checking {pipeline_status.pluralize(len(remaining), 'reference')} "
                f"({already_in_library_count} already in library)"
                if already_in_library_count
                else f"0/{len(remaining)} references checked ({init_scoped_avail} available, {init_scoped_unavail} unavailable)"
            ),
            mark_idle_on_exit=standalone,
            last_summary=f"+{init_scoped_avail} papers fetched",
            item_unit="references",
            substage="Retrieving open-access full texts & abstracts",
        ):
            if already_in_library_count and remaining:
                pipeline_status.add_event(
                    f"♻️ {pipeline_status.pluralize(already_in_library_count, 'cited paper')} already in shared library; "
                    f"fetching {pipeline_status.pluralize(len(remaining), 'remaining reference')}…"
                )
            elif already_in_library_count and not remaining:
                pipeline_status.add_event(
                    f"♻️ All {pipeline_status.pluralize(already_in_library_count, 'available reference')} already in shared library"
                )
            if deferred_count:
                pipeline_status.add_event(
                    f"🎯 Prioritized top {pipeline_status.pluralize(len(remaining), 'reference')} "
                    f"({deferred_count} lower-priority deferred)"
                )

            try:
                if effective_workers <= 1 or len(remaining) <= 1:
                    for i, (key, ref) in enumerate(remaining, start=1):
                        if pipeline_status.is_cancel_requested():
                            logger.info("Fetch cancelled by user via UI at paper %d/%d", i, len(remaining))
                            scoped_dl_now = sum(1 for k in unique if k in downloaded)
                            pipeline_status.add_event(f"⏹️ Fetch stopped by user ({scoped_dl_now} available)")
                            break
                        raw_label = ref.get("title") or ref.get("raw_reference") or key
                        label = pipeline_status.short_text(raw_label, 65)
                        logger.info("[%d/%d] %s", i, len(remaining), label)
                        pipeline_status.update_progress(
                            item_current=i,
                            item_total=len(remaining),
                            item_unit="references",
                            current_item_name=label,
                            detail=f"Checking ({i}/{len(remaining)}): {pipeline_status.short_text(raw_label, 52)}",
                        )
                        outcome = _fetch_single_reference(
                            key,
                            ref,
                            paper_index=paper_index,
                            existing_rec=downloaded.get(key) if isinstance(downloaded.get(key), dict) else None,
                            is_upgradable_abstract=(key in upgradable_abstracts),
                            limiter=limiter,
                        )
                        _apply_outcome(i, outcome)
                        if i % 5 == 0 or i == len(remaining):
                            _checkpoint(downloaded, failed)
                else:
                    max_workers = min(effective_workers, len(remaining))
                    logger.info("Fetching %d references concurrently with %d workers.", len(remaining), max_workers)
                    completed = 0
                    active_job_id = getattr(pipeline_status._local, "current_job_id", None)

                    def _run_fetch_in_ctx(*args, **kwargs):
                        ctx = (
                            pipeline_status.job_status_context(active_job_id)
                            if active_job_id
                            else contextlib.nullcontext()
                        )
                        with ctx:
                            return _fetch_single_reference(*args, **kwargs)

                    # Submit in bounded waves so cancellation stops pending work promptly
                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        in_flight: dict = {}
                        next_idx = 0
                        wave_limit = max_workers * 2

                        while next_idx < len(remaining) and len(in_flight) < wave_limit:
                            if pipeline_status.is_cancel_requested():
                                break
                            key, ref = remaining[next_idx]
                            next_idx += 1
                            label = (ref.get("title") or ref.get("raw_reference") or key)[:70]
                            logger.info("[%d/%d] %s", next_idx, len(remaining), label)
                            fut = executor.submit(
                                _run_fetch_in_ctx,
                                key,
                                ref,
                                paper_index=paper_index,
                                existing_rec=dict(downloaded[key]) if isinstance(downloaded.get(key), dict) else None,
                                is_upgradable_abstract=(key in upgradable_abstracts),
                                limiter=limiter,
                            )
                            in_flight[fut] = key

                        while in_flight:
                            done_futs = []
                            for fut in as_completed(list(in_flight.keys())):
                                done_futs.append(fut)
                                break
                            for fut in done_futs:
                                in_flight.pop(fut, None)
                                completed += 1
                                outcome = fut.result()
                                _apply_outcome(completed, outcome)
                                if completed % 5 == 0 or completed == len(remaining):
                                    _checkpoint(downloaded, failed)

                                if pipeline_status.is_cancel_requested():
                                    for pending in list(in_flight.keys()):
                                        pending.cancel()
                                    in_flight.clear()
                                    logger.info("Fetch cancelled by user via UI at paper %d/%d", completed, len(remaining))
                                    scoped_dl_now = sum(1 for k in unique if k in downloaded)
                                    pipeline_status.add_event(f"⏹️ Fetch stopped by user ({scoped_dl_now} available)")
                                    break

                                while next_idx < len(remaining) and len(in_flight) < wave_limit:
                                    if pipeline_status.is_cancel_requested():
                                        break
                                    key, ref = remaining[next_idx]
                                    next_idx += 1
                                    label = (ref.get("title") or ref.get("raw_reference") or key)[:70]
                                    logger.info("[%d/%d] %s", next_idx, len(remaining), label)
                                    nfut = executor.submit(
                                        _run_fetch_in_ctx,
                                        key,
                                        ref,
                                        paper_index=paper_index,
                                        existing_rec=dict(downloaded[key]) if isinstance(downloaded.get(key), dict) else None,
                                        is_upgradable_abstract=(key in upgradable_abstracts),
                                        limiter=limiter,
                                    )
                                    in_flight[nfut] = key
            finally:
                _checkpoint(downloaded, failed)

            try:
                run_sweep()
            except Exception as exc:
                logger.warning("End-of-fetch dedupe sweep failed: %s", exc)

            if pipeline_status.is_cancel_requested():
                logger.info("Fetch aborted early due to user stop request.")
                return set(unique.keys())

            manual = [r for k, r in failed.items() if k in unique and isinstance(r, dict) and r.get("doi")]
            scoped_downloaded = sum(1 for k in unique if k in downloaded)
            scoped_unavailable = sum(1 for k in unique if k in failed and k not in downloaded)
            scoped_fulltext = sum(
                1
                for k in unique
                if isinstance(downloaded.get(k), dict)
                and downloaded[k].get("evidence_tier") != "abstract_only"
            )
            scoped_abstract = max(0, scoped_downloaded - scoped_fulltext)
            breakdown_parts = []
            if run_counts["new_fulltext"] and (already_in_library_count or scoped_abstract):
                breakdown_parts.append(f"{pipeline_status.pluralize(run_counts['new_fulltext'], 'new PDF')}")
            elif scoped_fulltext and scoped_abstract:
                breakdown_parts.append(f"{pipeline_status.pluralize(scoped_fulltext, 'full-text PDF')}")
            if scoped_abstract:
                breakdown_parts.append(f"{pipeline_status.pluralize(scoped_abstract, 'abstract')}")
            if already_in_library_count:
                breakdown_parts.append(f"{already_in_library_count} reused from library")
            breakdown_suffix = f" ({', '.join(breakdown_parts)})" if breakdown_parts else ""

            pipeline_status.add_event(
                f"🌐 Fetch complete: {scoped_downloaded} downloaded, {scoped_unavailable} unavailable{breakdown_suffix}"
            )
            pipeline_status.update_progress(
                item_current=len(remaining),
                item_total=len(remaining),
                item_unit="references",
                current_item_name="",
                substage="",
                detail=f"Fetch complete: {scoped_downloaded} available{breakdown_suffix}, {scoped_unavailable} unavailable",
            )
            pipeline_status.complete_workflow_step(
                "fetch",
                summary=f"{scoped_downloaded}/{len(unique)} available"
                + (f" ({scoped_unavailable} paywalled)" if scoped_unavailable else ""),
            )
            logger.info(
                "Done. %d/%d available for this run (%d global downloaded), %d unavailable (%d have a DOI and can be fetched by hand).",
                scoped_downloaded,
                len(unique),
                len(downloaded),
                scoped_unavailable,
                len(manual),
            )
            return set(unique.keys())
    finally:
        _CHECKPOINT_CTX.delta = prev_delta



def backfill_failed_downloads(
    failed_path: str = FAILED_DOWNLOADS_PATH,
    downloaded_path: str = DOWNLOADED_JSON_PATH,
    output_dir: str = PULLED_PDFS_DIR,
) -> dict[str, int]:
    """Unblock and backfill failed downloads in failed_downloads.json.
    Attempts to resolve via direct oa_pdf_url or fall back to abstract_only.
    """
    with download_manifests_lock():
        failed = _load_state(failed_path, {})
        downloaded = _load_state(downloaded_path, {})
    if not isinstance(failed, dict) or not failed:
        return {"attempted": 0, "resolved_oa": 0, "resolved_abstract": 0, "remaining_failed": 0}
    if not isinstance(downloaded, dict):
        downloaded = {}

    bf_delta: dict = {
        "downloaded": {},
        "failed": {},
        "cleared_failed": set(),
        "cited_links": {},
        "abstract_exhausted": {},
    }

    from research_assistant.shared.academic_apis import fetch_bibliometrics_and_abstract

    os.makedirs(output_dir, exist_ok=True)
    resolved_oa = 0
    resolved_abstract = 0
    to_check = [
        (k, rec) for k, rec in list(failed.items())
        if isinstance(rec, dict) and k not in downloaded and (rec.get("doi") or rec.get("title"))
    ]

    for k, rec in to_check:
        doi = rec.get("doi")
        title = rec.get("title")
        raw = rec.get("raw_reference") or ""
        key = rec.get("key") or k
        dest_path = os.path.join(output_dir, f"{key.replace(':', '_')}.pdf")

        try:
            biblio = fetch_bibliometrics_and_abstract(doi or title or key)
            oa_urls = list(biblio.get("oa_pdf_urls") or [])
            if biblio.get("oa_pdf_url") and biblio["oa_pdf_url"] not in oa_urls:
                oa_urls.insert(0, biblio["oa_pdf_url"])
            saved = False
            for oa_url in oa_urls:
                ok, _ = download_pdf(oa_url, dest_path)
                if ok:
                    id_ok, _ = _verify_downloaded_pdf(dest_path, rec)
                    if not id_ok:
                        continue
                    url_provider = "openalex_content" if "content.openalex.org/" in oa_url.lower() else "oa_pdf_url"
                    downloaded[key] = DownloadedPaper(
                        key=key,
                        path=dest_path,
                        evidence_tier="full_text",
                        abstract=(biblio.get("abstract") or "").strip(),
                        is_retracted=bool(biblio.get("is_retracted", False)),
                        citation_count=biblio.get("citation_count") or 0,
                        provider=url_provider,
                        fetched_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        title=title or biblio.get("title") or "",
                        venue=(rec.get("venue") or rec.get("container") or biblio.get("venue") or "").strip(),
                        raw_reference=raw,
                        doi=doi or biblio.get("doi"),
                        arxiv_id=rec.get("arxiv_id") or biblio.get("arxiv_id"),
                        doi_source="oa_backfill",
                        authoritative=is_authoritative(key),
                        cited_by=rec.get("cited_by"),
                        xml_id=rec.get("xml_id"),
                    ).to_dict()
                    failed.pop(k, None)
                    bf_delta["downloaded"][key] = downloaded[key]
                    bf_delta["cleared_failed"].add(k)
                    resolved_oa += 1
                    saved = True
                    break

            if not saved:
                abstract = (biblio.get("abstract") or "").strip()
                if len(abstract) >= 50:
                    downloaded[key] = DownloadedPaper(
                        key=key,
                        path=None,
                        evidence_tier="abstract_only",
                        abstract=abstract,
                        is_retracted=bool(biblio.get("is_retracted", False)),
                        citation_count=biblio.get("citation_count") or 0,
                        provider="openalex" if biblio.get("doi") else "abstract_only",
                        fetched_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        title=title or biblio.get("title") or "",
                        venue=(rec.get("venue") or rec.get("container") or biblio.get("venue") or "").strip(),
                        raw_reference=raw,
                        doi=doi or biblio.get("doi"),
                        arxiv_id=rec.get("arxiv_id"),
                        doi_source="abstract_backfill",
                        authoritative=is_authoritative(key),
                        cited_by=rec.get("cited_by"),
                        xml_id=rec.get("xml_id"),
                    ).to_dict()
                    failed.pop(k, None)
                    bf_delta["downloaded"][key] = downloaded[key]
                    bf_delta["cleared_failed"].add(k)
                    resolved_abstract += 1
        except Exception as exc:
            logger.debug("Failed backfill for %s: %s", k, exc)

    prev_delta = getattr(_CHECKPOINT_CTX, "delta", None)
    _CHECKPOINT_CTX.delta = bf_delta
    try:
        _checkpoint(downloaded, failed)
    finally:
        _CHECKPOINT_CTX.delta = prev_delta
    return {
        "attempted": len(to_check),
        "resolved_oa": resolved_oa,
        "resolved_abstract": resolved_abstract,
        "remaining_failed": len(failed),
    }


fetch_missing_citations = fetch_papers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agent 2 — Reference fetcher")
    parser.add_argument("--source-file", default=None, help="Restrict fetch to references cited by this seed filename.")
    parser.add_argument("--workers", type=int, default=None, help="Concurrent fetch workers (default: FETCH_WORKERS).")
    parser.add_argument("--max-papers", type=int, default=None, help="Max top-ranked references to fetch (0 = unlimited).")
    args = parser.parse_args()
    pipeline_status.clear_cancel_request()
    fetch_papers(source_file=args.source_file, workers=args.workers, max_papers=args.max_papers)
