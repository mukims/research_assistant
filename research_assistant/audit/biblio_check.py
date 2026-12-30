"""Bibliography metadata and fabrication audit via CrossRef and OpenAlex.

Compares each unique cited reference extracted from a manuscript against
CrossRef and OpenAlex catalog metadata (title, authors, year, venue, DOI) and
classifies it as:
  - ``Correct``
  - ``Minor inconsistency``
  - ``Major inconsistency``
  - ``Skipped`` (non-paper software/dataset/website references without a catalog record)

Includes guards against common catalog false positives observed in real physics
and computer science bibliographies (e.g., ChemInform abstracting-service
records shadowing primary articles, omitted subtitles, and hyphen/case variants).
"""

from __future__ import annotations

import concurrent.futures
import re
import urllib.parse
from typing import Any, Optional

import requests

from research_assistant.config import UNPAYWALL_EMAIL
from research_assistant.shared.academic_apis import (
    DEFAULT_HEADERS,
    DEFAULT_TIMEOUT,
    _extract_author_surname,
    _fold_diacritics,
    _match_surnames,
    _rate_limit,
    call_crossref_api,
    call_openalex_api,
    clean_reference_title,
    extract_openalex_work_id,
    verify_candidate_match,
)
from research_assistant.shared.log import get_logger
from research_assistant.shared.source_key import extract_arxiv_from_text, normalise_doi

logger = get_logger("audit.biblio_check")

_DATACITE_ARXIV_PREFIX_RE = re.compile(r"^10\.48550/arxiv\.", re.IGNORECASE)
_BOOK_DOI_PREFIX_RE = re.compile(
    r"^(?:10\.1017/cbo|10\.1007/(?:3-540-|978-)|10\.1093/(?:acprof|oso)|10\.1016/[bc]978)",
    re.IGNORECASE,
)
_NON_PAPER_URL_RE = re.compile(
    r"(?:github\.com|gitlab\.com|huggingface\.co|pypi\.org|npmjs\.com|zenodo\.org|figshare\.com|kaggle\.com)",
    re.IGNORECASE,
)
_STOPWORDS = frozenset({
    "a", "an", "and", "at", "by", "for", "from", "in", "into", "of", "on",
    "or", "the", "to", "with", "proc", "proceedings", "international", "intl",
    "conf", "conference", "journal", "j", "rev", "review", "reviews", "lett",
    "letter", "letters", "trans", "transactions", "ann", "annual", "symp",
    "symposium", "soc", "society", "ser", "series", "vol", "part",
})
_CONF_ACRONYM_MAP = {
    "iclr": "international conference on learning representations",
    "icml": "international conference on machine learning",
    "neurips": "advances in neural information processing systems",
    "nips": "advances in neural information processing systems",
    "cvpr": "conference on computer vision and pattern recognition",
    "iccv": "international conference on computer vision",
    "eccv": "european conference on computer vision",
    "acl": "association for computational linguistics",
    "emnlp": "empirical methods in natural language processing",
    "aaai": "aaai conference on artificial intelligence",
    "ijcai": "international joint conference on artificial intelligence",
    "kdd": "knowledge discovery and data mining",
    "pnas": "proceedings of the national academy of sciences",
}
_VENUE_ABBREV_EXPANSIONS = {
    "phys": "physical",
    "rev": "review",
    "lett": "letters",
    "rep": "reports",
    "nat": "nature",
    "commun": "communications",
    "mater": "materials",
    "adv": "advanced",
    "opt": "optical",
    "appl": "applied",
    "condens": "condensed",
    "comput": "computational",
    "electron": "electronics",
    "chem": "chemical",
    "theor": "theoretical",
    "mod": "modern",
    "stat": "statistical",
    "mech": "mechanics",
    "acad": "academy",
    "sci": "sciences",
    "natl": "national",
    "proc": "proceedings",
    "int": "international",
    "conf": "conference",
    "eng": "engineering",
    "biomed": "biomedical",
    "chem.": "chemical",
    "j": "journal",
    "z": "zeitschrift",
    "r": "royal",
    "soc": "society",
    "am": "american",
    "assoc": "association",
    "ann": "annals",
    "publ": "publications",
    "astron": "astronomical",
    "pac": "pacific",
    "mol": "molecular",
    "biol": "biological",
    "med": "medical",
    "genet": "genetics",
    "res": "research",
    "syst": "systems",
    "math": "mathematics",
}
_DISTINCT_CONFERENCE_TAGS = ("iclr", "icml", "neurips", "cvpr", "iccv", "eccv", "aaai", "acl", "emnlp")
_ABSTRACTING_SERVICES = frozenset({"cheminform", "chemical abstracts", "zbmath", "yearbook of "})


def _is_abstracting_service_record(authors: list[str], venue: str | None) -> bool:
    v_low = (venue or "").strip().lower()
    if any(svc in v_low for svc in _ABSTRACTING_SERVICES):
        return True
    if authors and all((a or "").strip().lower() in _ABSTRACTING_SERVICES for a in authors):
        return True
    return False


def _lookup_crossref_doi(doi: str, timeout: int = DEFAULT_TIMEOUT) -> Optional[dict]:
    clean = normalise_doi(doi)
    if not clean:
        return None
    _rate_limit("crossref", 0.1)
    url = f"https://api.crossref.org/works/{urllib.parse.quote(clean, safe='')}"
    params = {"mailto": UNPAYWALL_EMAIL} if UNPAYWALL_EMAIL else None
    try:
        resp = requests.get(url, params=params, headers=dict(DEFAULT_HEADERS), timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            msg = data.get("message") if isinstance(data, dict) else None
            return msg if isinstance(msg, dict) else None
    except Exception as exc:
        logger.debug("CrossRef DOI lookup failed for %s: %s", clean, exc)
    return None


def _extract_crossref_retraction(item: dict) -> tuple[bool, str | None]:
    """Detect formal retractions, withdrawals, or expressions of concern on a Crossref work record."""
    retracted = False
    notes: list[str] = []
    for upd in item.get("update-to") or []:
        if not isinstance(upd, dict):
            continue
        utype = str(upd.get("type") or "").strip().lower()
        if utype in {"retraction", "withdrawal", "removal", "expression_of_concern", "expression-of-concern"}:
            if "concern" not in utype:
                retracted = True
            label = str(upd.get("label") or utype.replace("_", " ").replace("-", " ").title()).strip()
            udoi = normalise_doi(upd.get("DOI"))
            notes.append(f"{label} (doi:{udoi})" if udoi else label)

    rel = item.get("relation")
    if isinstance(rel, dict):
        for rel_key in ("is-retracted-by", "is_retracted_by"):
            entries = rel.get(rel_key) or []
            if isinstance(entries, list) and entries:
                retracted = True
                for ent in entries:
                    if isinstance(ent, dict) and ent.get("id"):
                        rdoi = normalise_doi(ent.get("id")) or str(ent["id"]).strip()
                        notes.append(f"Retracted by {rdoi}")

    title_vals = item.get("title") or []
    t0 = title_vals[0] if isinstance(title_vals, list) and title_vals else (title_vals if isinstance(title_vals, str) else "")
    if not retracted and re.match(r"^\s*(?:retracted|retraction\s+note|withdrawn)\s*[:\-]", str(t0), re.IGNORECASE):
        retracted = True
        notes.append("Marked retracted/withdrawn in catalog title")

    dedup_notes = list(dict.fromkeys(n for n in notes if n))
    return retracted, ("; ".join(dedup_notes) if dedup_notes else None)


def _parse_crossref_item(item: dict) -> dict:
    titles = item.get("title") or []
    title = titles[0] if isinstance(titles, list) and titles else (titles if isinstance(titles, str) else "")
    subtitles = item.get("subtitle") or []
    if isinstance(subtitles, list) and subtitles and subtitles[0] and subtitles[0].lower() not in title.lower():
        title = f"{title}: {subtitles[0]}"
    authors = []
    for a in item.get("author") or []:
        if not isinstance(a, dict):
            continue
        if a.get("name"):
            authors.append(str(a["name"]).strip())
        else:
            full = " ".join(p for p in (a.get("given"), a.get("family")) if p).strip()
            if full:
                authors.append(full)
    year = None
    for key in ("published-print", "published-online", "issued", "created"):
        parts = (item.get(key) or {}).get("date-parts") or []
        if parts and isinstance(parts[0], list) and parts[0] and parts[0][0]:
            try:
                year = int(parts[0][0])
                break
            except (TypeError, ValueError):
                pass
    venues = item.get("container-title") or item.get("short-container-title") or []
    venue = venues[0] if isinstance(venues, list) and venues else (venues if isinstance(venues, str) else None)
    is_retracted, retraction_detail = _extract_crossref_retraction(item)
    return {
        "source": "crossref",
        "title": title.strip() or None,
        "authors": authors,
        "year": year,
        "venue": (venue or "").strip() or None,
        "doi": normalise_doi(item.get("DOI")),
        "openalex_id": None,
        "arxiv_id": extract_arxiv_from_text(item.get("DOI")),
        "type": (item.get("type") or "").lower() or None,
        "source_url": f"https://doi.org/{item['DOI']}" if item.get("DOI") else None,
        "is_retracted": is_retracted,
        "retraction_detail": retraction_detail,
    }


def _parse_openalex_work(work: dict) -> dict:
    title = (work.get("display_name") or work.get("title") or "").strip() or None
    authors = []
    for auth in work.get("authorships") or []:
        if not isinstance(auth, dict):
            continue
        name = ((auth.get("author") or {}).get("display_name") or "").strip()
        if name:
            authors.append(name)
    year = work.get("publication_year")
    try:
        year = int(year) if year is not None else None
    except (TypeError, ValueError):
        year = None
    prim = work.get("primary_location") or {}
    src = prim.get("source") or {} if isinstance(prim, dict) else {}
    venue = (src.get("display_name") or "").strip() or None
    ids = work.get("ids") or {}
    doi = normalise_doi(work.get("doi") or (ids.get("doi") if isinstance(ids, dict) else None))
    wid = extract_openalex_work_id(work.get("id"))
    arxiv_id = None
    if isinstance(ids, dict) and ids.get("arxiv"):
        arxiv_id = extract_arxiv_from_text(str(ids["arxiv"]))
    if not arxiv_id:
        for loc in work.get("locations") or []:
            if not isinstance(loc, dict):
                continue
            for u in (loc.get("landing_page_url"), loc.get("pdf_url")):
                if u and "arxiv.org" in str(u).lower():
                    arxiv_id = extract_arxiv_from_text(str(u))
                    if arxiv_id:
                        break
            if arxiv_id:
                break
    is_retracted = bool(work.get("is_retracted"))
    return {
        "source": "openalex",
        "title": title,
        "authors": authors,
        "year": year,
        "venue": venue,
        "doi": doi,
        "openalex_id": wid,
        "arxiv_id": arxiv_id,
        "type": (work.get("type") or "").lower() or None,
        "source_url": f"https://openalex.org/{wid}" if wid else (f"https://doi.org/{doi}" if doi else None),
        "is_retracted": is_retracted,
        "retraction_detail": "Flagged as retracted in OpenAlex" if is_retracted else None,
    }


def _content_word_set(text: str | None) -> set[str]:
    folded = _fold_diacritics((text or "").lower())
    folded = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", folded)
    return {t for t in re.findall(r"[a-z0-9]+", folded) if len(t) >= 2 and t not in _STOPWORDS}


def _compare_title(cited: str | None, found: str | None) -> tuple[str, str | None]:
    if not cited or not found:
        return "n/a", None
    c_clean = clean_reference_title(cited) or cited
    f_clean = clean_reference_title(found) or found
    c_norm = " ".join(re.findall(r"[a-z0-9]+", _fold_diacritics(c_clean.lower())))
    f_norm = " ".join(re.findall(r"[a-z0-9]+", _fold_diacritics(f_clean.lower())))
    if c_norm == f_norm or c_norm.replace(" ", "") == f_norm.replace(" ", ""):
        return "yes", None
    c_toks = _content_word_set(c_clean)
    f_toks = _content_word_set(f_clean)
    if not c_toks or not f_toks:
        return ("yes", None) if verify_candidate_match(c_clean, f_clean) else ("no", f"Title differs: cited {cited!r}, found {found!r}")
    overlap = len(c_toks & f_toks)
    max_len = max(len(c_toks), len(f_toks))
    min_len = min(len(c_toks), len(f_toks))
    # Exact main title matching when subtitle is omitted on one side
    if c_norm and f_norm and (c_norm in f_norm or f_norm in c_norm) and min_len >= 4:
        return ("yes", None) if (overlap / max_len) >= 0.85 else ("partial", f"Title differs (subtitle/wording): cited {cited!r}, found {found!r}")
    if (overlap / max_len) >= 0.90:
        return "yes", None
    if (overlap / min_len) >= 0.80 or verify_candidate_match(c_clean, f_clean):
        return "partial", f"Title differs slightly: cited {cited!r}, found {found!r}"
    return "no", f"Title differs: cited {cited!r}, found {found!r}"


def _compare_authors(cited_authors: list[str], found_authors: list[str]) -> tuple[str, str | None]:
    c_clean = [a.strip() for a in cited_authors if a and str(a).strip() and "et al" not in str(a).lower()]
    f_clean = [a.strip() for a in found_authors if a and str(a).strip()]
    if not c_clean or not f_clean:
        return "n/a", None
    # Consortium citations (e.g. "The GTEx Consortium") expand to individual members in catalogs
    if any(k in " ".join(c_clean).lower() for k in ("consortium", "collaboration", "group", "team", "project ")):
        return "yes", None
    has_et_al = any("et al" in str(a).lower() for a in cited_authors)

    matched_indices: list[int] = []
    unmatched_cited: list[str] = []
    for ca in c_clean:
        hit_idx = None
        for idx, fa in enumerate(f_clean):
            if _match_surnames(ca, fa):
                hit_idx = idx
                break
        if hit_idx is not None:
            matched_indices.append(hit_idx)
        else:
            unmatched_cited.append(ca)

    first_matches_first = _match_surnames(c_clean[0], f_clean[0])
    first_in_found = any(_match_surnames(c_clean[0], fa) for fa in f_clean)

    if not first_in_found or (len(matched_indices) / len(c_clean)) < 0.5:
        return "no", f"Authors differ: cited '{'; '.join(c_clean[:4])}', found '{'; '.join(f_clean[:4])}'"

    # All cited authors matched in order, and either full list matches or truncated with et al.
    if not unmatched_cited and first_matches_first:
        # Check for omitted co-authors when the citation gave an explicit multi-author list without et al.
        if not has_et_al and len(c_clean) >= 2 and len(f_clean) > len(c_clean) and len(f_clean) <= 10:
            return (
                "partial",
                f"Authors differ (omitted co-author): cited '{'; '.join(c_clean)}', found '{'; '.join(f_clean)}'",
            )
        return "yes", None

    if not first_matches_first and first_in_found:
        return (
            "partial",
            f"Authors differ (first author reordered): cited '{c_clean[0]}' first, found '{f_clean[0]}' first",
        )

    return (
        "partial",
        f"Authors differ slightly: cited '{'; '.join(c_clean[:4])}', found '{'; '.join(f_clean[:4])}'",
    )


def _compare_year(cited_year: Any, found_year: Any) -> tuple[str, str | None]:
    try:
        cy = int(str(cited_year).strip()[:4]) if cited_year is not None and str(cited_year).strip() else None
        fy = int(str(found_year).strip()[:4]) if found_year is not None and str(found_year).strip() else None
    except (TypeError, ValueError):
        return "n/a", None
    if cy is None or fy is None:
        return "n/a", None
    diff = abs(cy - fy)
    if diff == 0:
        return "yes", None
    if diff == 1:
        return "partial", f"Year differs by 1: cited {cy}, found {fy}"
    return "no", f"Year differs: cited {cy}, found {fy}"


def _expand_venue_tokens(venue: str) -> list[str]:
    v = _fold_diacritics((venue or "").lower())
    v = re.sub(r"\bu\.s\.a\.?\b", " ", v)
    for acr, full in _CONF_ACRONYM_MAP.items():
        if re.search(rf"\b{re.escape(acr)}\b", v):
            v = re.sub(rf"\b{re.escape(acr)}\b", full, v)
    raw_toks = re.findall(r"[a-z0-9]+", v)
    out = []
    for tok in raw_toks:
        if tok.isdigit() or re.match(r"^\d+(?:st|nd|rd|th)$", tok):
            continue
        expanded = _VENUE_ABBREV_EXPANSIONS.get(tok, tok)
        if expanded in ("of", "the", "in", "on", "for", "and", "proc", "proceedings", "a", "an", "de", "fur"):
            continue
        out.append(expanded)
    return out


def _conf_tag(venue: str) -> Optional[str]:
    v = _fold_diacritics((venue or "").lower())
    if "learning representations" in v or re.search(r"\biclr\b", v):
        return "iclr"
    if "machine learning" in v and "conference" in v or re.search(r"\bicml\b", v):
        return "icml"
    if "neural information processing" in v or re.search(r"\b(?:neurips|nips)\b", v):
        return "neurips"
    for tag in _DISTINCT_CONFERENCE_TAGS:
        if re.search(rf"\b{tag}\b", v):
            return tag
    return None


def _compare_venue(cited_venue: str | None, found_venue: str | None) -> tuple[str, str | None]:
    if not cited_venue or not found_venue:
        return "n/a", None
    c_low = _fold_diacritics(cited_venue.lower()).strip()
    f_low = _fold_diacritics(found_venue.lower()).strip()
    if c_low == f_low:
        return "yes", None

    # Preprint vs published version
    c_pre = any(k in c_low for k in ("arxiv", "biorxiv", "medrxiv", "preprint"))
    f_pre = any(k in f_low for k in ("arxiv", "biorxiv", "medrxiv", "preprint"))
    if c_pre != f_pre:
        return "partial", f"Venue differs (preprint vs published): cited '{cited_venue}', found '{found_venue}'"

    # Distinct flagship conferences (e.g. ICLR vs ICML)
    ct, ft = _conf_tag(cited_venue), _conf_tag(found_venue)
    if ct and ft and ct != ft:
        return "no", f"Venue differs: cited '{cited_venue}', found '{found_venue}'"

    c_toks = _expand_venue_tokens(cited_venue)
    f_toks = _expand_venue_tokens(found_venue)
    if not c_toks or not f_toks:
        return "n/a", None

    # Guard against transposed / distinct abbreviations such as
    # "J. Theor. Comput. Chem." vs "Journal of Chemical Theory and Computation"
    # or "J. Chem. Phys. Lett." vs "The Journal of Physical Chemistry Letters"
    c_set, f_set = set(c_toks), set(f_toks)
    # Match tokens with prefix/stem tolerance (e.g. "phys"->"physical" vs "physics", "chem"->"chemical" vs "chemistry")
    def _tok_match(a: str, b: str) -> bool:
        if a == b:
            return True
        if len(a) >= 4 and len(b) >= 4 and (a.startswith(b[:4]) or b.startswith(a[:4])):
            # Distinguish "theoretical" vs "theory" (match) from unrelated words
            common = 0
            for x, y in zip(a, b):
                if x == y:
                    common += 1
                else:
                    break
            return common >= 4
        return False

    c_matched = sum(1 for a in c_set if any(_tok_match(a, b) for b in f_set))
    f_matched = sum(1 for b in f_set if any(_tok_match(a, b) for a in c_set))
    recall_c = c_matched / len(c_set)
    recall_f = f_matched / len(f_set)

    # Catch exact-order chemistry/physics journal transpositions like
    # "J. Chem. Phys. Lett." (chemical, physical, letters) vs "J. Phys. Chem. Lett." (physical, chemistry, letters)
    if recall_c >= 0.85 and recall_f >= 0.85:
        core_c = [t[:4] for t in c_toks if t not in ("journal", "international", "letters", "review")]
        core_f = [t[:4] for t in f_toks if t not in ("journal", "international", "letters", "review")]
        if len(core_c) >= 2 and len(core_c) == len(core_f) and sorted(core_c) == sorted(core_f) and core_c != core_f:
            # e.g., ["chem", "phys"] vs ["phys", "chem"] or ["theo", "comp", "chem"] vs ["chem", "theo", "comp"]
            return "no", f"Venue differs (transposed/different journal): cited '{cited_venue}', found '{found_venue}'"
        return "yes", None

    # Allow standard subset matches like "Physical Review B" vs "Physical Review B: Condensed Matter"
    # or "Proc. R. Soc. B" vs "Proceedings of the Royal Society B Biological Sciences"
    if (recall_c >= 0.90 and len(c_set) >= 2) or (recall_f >= 0.90 and len(f_set) >= 2):
        return "yes", None
    if max(recall_c, recall_f) >= 0.70 and min(recall_c, recall_f) >= 0.50:
        return "partial", f"Venue differs slightly: cited '{cited_venue}', found '{found_venue}'"
    return "no", f"Venue differs: cited '{cited_venue}', found '{found_venue}'"


def _compare_doi(cited_doi: str | None, found_doi: str | None) -> tuple[str, str | None]:
    c = normalise_doi(cited_doi)
    f = normalise_doi(found_doi)
    if not c or not f:
        return "n/a", None
    if c == f:
        return "yes", None
    if _DATACITE_ARXIV_PREFIX_RE.match(c) != _DATACITE_ARXIV_PREFIX_RE.match(f):
        return "partial", f"DOI differs (preprint vs published): cited '{c}', found '{f}'"
    return "no", f"DOI differs: cited '{c}', found '{f}'"


def _is_likely_non_paper(ref: dict) -> bool:
    doi = normalise_doi(ref.get("doi")) or ""
    url = str(ref.get("url") or ref.get("raw_reference") or "")
    venue = str(ref.get("venue") or ref.get("journal") or ref.get("container") or "")
    ref_id = str(ref.get("xml_id") or "")
    if ref_id.startswith("endnote_"):
        return True
    if _NON_PAPER_URL_RE.search(url) and not venue:
        return True
    if _BOOK_DOI_PREFIX_RE.match(doi):
        return True
    if not doi and not venue and ("http://" in url or "https://" in url):
        return True
    if not doi and not venue and not ref.get("authors"):
        return True
    if not ref.get("title") and url.startswith("http"):
        return True
    return False


def _score_candidate(ref: dict, cand: dict) -> float:
    if not cand or not cand.get("title"):
        return -1.0
    score = 0.0
    if _is_abstracting_service_record(cand.get("authors") or [], cand.get("venue")):
        score -= 5.0
    t_match, _ = _compare_title(ref.get("title"), cand.get("title"))
    if t_match == "yes":
        score += 4.0
    elif t_match == "partial":
        score += 2.5
    a_match, _ = _compare_authors(ref.get("authors") or [], cand.get("authors") or [])
    if a_match == "yes":
        score += 3.0
    elif a_match == "partial":
        score += 1.5
    elif a_match == "no":
        score -= 2.0
    y_match, _ = _compare_year(ref.get("year"), cand.get("year"))
    if y_match == "yes":
        score += 1.0
    elif y_match == "partial":
        score += 0.5
    d_match, _ = _compare_doi(ref.get("doi"), cand.get("doi"))
    if d_match == "yes":
        score += 3.0
    return score


def _find_best_catalog_record(ref: dict) -> Optional[dict]:
    candidates: list[dict] = []
    doi = normalise_doi(ref.get("doi"))
    title = (ref.get("title") or "").strip()
    authors = [str(a).strip() for a in (ref.get("authors") or []) if a and str(a).strip()]
    first_surname = _extract_author_surname(authors[0]) if authors else ""

    # 1. Exact DOI lookup (OpenAlex first, then CrossRef)
    if doi:
        oa = call_openalex_api(doi)
        if isinstance(oa, dict) and oa.get("id"):
            candidates.append(_parse_openalex_work(oa))
        cr = _lookup_crossref_doi(doi)
        if isinstance(cr, dict):
            candidates.append(_parse_crossref_item(cr))

    # Check if DOI lookup already gave a clean, non-abstracting-service match
    # Merge retraction signals across OpenAlex + Crossref so a retraction on either catalog is never lost.
    if candidates:
        any_retracted = any(bool(c.get("is_retracted")) for c in candidates)
        ret_details = [str(c.get("retraction_detail")) for c in candidates if c.get("retraction_detail")]
        best_doi = max(candidates, key=lambda c: _score_candidate(ref, c))
        if any_retracted:
            best_doi["is_retracted"] = True
        if ret_details and not best_doi.get("retraction_detail"):
            best_doi["retraction_detail"] = "; ".join(dict.fromkeys(ret_details))
        if _score_candidate(ref, best_doi) >= 6.0 and not _is_abstracting_service_record(
            best_doi.get("authors") or [], best_doi.get("venue")
        ):
            return best_doi

    # 2. Title + first author lookup (OpenAlex + CrossRef)
    if title:
        clean_t = clean_reference_title(title) or title
        oa_res = call_openalex_api(clean_t)
        if isinstance(oa_res, dict):
            for w in (oa_res.get("results") or [])[:5]:
                if isinstance(w, dict):
                    candidates.append(_parse_openalex_work(w))
        cr_query = f"{clean_t} {first_surname}".strip()
        cr_res = call_crossref_api(cr_query, rows=5)
        if isinstance(cr_res, dict):
            for item in ((cr_res.get("message") or {}).get("items") or [])[:5]:
                if isinstance(item, dict):
                    candidates.append(_parse_crossref_item(item))

    if not candidates:
        return None
    best = max(candidates, key=lambda c: _score_candidate(ref, c))
    return best if _score_candidate(ref, best) > 0.0 else None


def verify_single_reference(ref: dict) -> dict:
    """Verify one bibliography entry against CrossRef and OpenAlex."""
    ref_label = ref.get("xml_id") or ref.get("num") or (ref.get("title") or "")[:40]
    cited_title = (ref.get("title") or "").strip() or None
    cited_authors = [str(a).strip() for a in (ref.get("authors") or []) if a and str(a).strip()]
    cited_year = ref.get("year")
    cited_venue = (ref.get("venue") or ref.get("journal") or ref.get("container") or "").strip() or None
    cited_doi = normalise_doi(ref.get("doi"))

    cand = _find_best_catalog_record(ref)
    if cand is None:
        if _is_likely_non_paper(ref):
            return {
                "ref_id": ref_label,
                "title": cited_title,
                "status": "Skipped",
                "matched_source": None,
                "matched_fields": None,
                "discrepancies": ["Non-paper reference without catalog record"],
                "doi": cited_doi,
                "openalex_id": None,
                "arxiv_id": extract_arxiv_from_text(ref.get("arxiv_id") or ref.get("raw_reference")),
                "source_url": None,
                "is_retracted": False,
                "retraction_detail": None,
            }
        return {
            "ref_id": ref_label,
            "title": cited_title,
            "status": "Major inconsistency",
            "matched_source": None,
            "matched_fields": None,
            "discrepancies": ["Reference not found in CrossRef or OpenAlex (verify manually)"],
            "doi": cited_doi,
            "openalex_id": None,
            "arxiv_id": extract_arxiv_from_text(ref.get("arxiv_id") or ref.get("raw_reference")),
            "source_url": None,
            "is_retracted": False,
            "retraction_detail": None,
        }

    t_m, t_d = _compare_title(cited_title, cand.get("title"))
    a_m, a_d = _compare_authors(cited_authors, cand.get("authors") or [])
    y_m, y_d = _compare_year(cited_year, cand.get("year"))
    v_m, v_d = _compare_venue(cited_venue, cand.get("venue"))
    d_m, d_d = _compare_doi(cited_doi, cand.get("doi"))

    fields = {
        "title": {"match": t_m, "extracted": cited_title, "found": cand.get("title")},
        "authors": {"match": a_m, "extracted": cited_authors, "found": cand.get("authors")},
        "year": {"match": y_m, "extracted": cited_year, "found": cand.get("year")},
        "venue": {"match": v_m, "extracted": cited_venue, "found": cand.get("venue")},
        "doi": {"match": d_m, "extracted": cited_doi, "found": cand.get("doi")},
    }
    is_retracted = bool(cand.get("is_retracted"))
    retraction_detail = cand.get("retraction_detail")
    discrepancies = [d for d in (t_d, a_d, y_d, v_d, d_d) if d]
    if is_retracted:
        discrepancies.insert(0, retraction_detail or "Formal retraction notice recorded in scholarly catalog")
    elif retraction_detail:
        discrepancies.insert(0, retraction_detail)

    if is_retracted:
        status = "Retracted"
    elif t_m == "no" or a_m == "no":
        status = "Major inconsistency"
    elif any(m in ("partial", "no") for m in (t_m, a_m, y_m, v_m, d_m)):
        status = "Minor inconsistency"
    else:
        status = "Correct"

    return {
        "ref_id": ref_label,
        "title": cited_title or cand.get("title"),
        "status": status,
        "matched_source": cand.get("source"),
        "matched_fields": fields,
        "discrepancies": discrepancies,
        "doi": cand.get("doi") or cited_doi,
        "openalex_id": cand.get("openalex_id"),
        "arxiv_id": cand.get("arxiv_id"),
        "source_url": cand.get("source_url"),
        "is_retracted": is_retracted,
        "retraction_detail": retraction_detail,
    }


def verify_bibliography_entries(
    claims_or_refs: list[dict],
    *,
    workers: int = 4,
) -> dict:
    """Verify all unique references present in a list of claim dicts or ref dicts.

    Returns ``{"entries": [...], "summary": {"total": ..., "Correct": ..., ...}}``.
    """
    unique_refs: list[dict] = []
    seen_keys: set[str] = set()
    for item in claims_or_refs or []:
        if not isinstance(item, dict):
            continue
        ref = item.get("ref") if isinstance(item.get("ref"), dict) else item
        if not isinstance(ref, dict):
            continue
        if not (ref.get("title") or ref.get("doi") or ref.get("authors")):
            continue
        dedupe_key = (
            str(ref.get("xml_id") or "").strip().lower()
            or normalise_doi(ref.get("doi"))
            or " ".join(re.findall(r"[a-z0-9]+", (ref.get("title") or "").lower()))[:80]
        )
        if not dedupe_key or dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        unique_refs.append(ref)

    if not unique_refs:
        return {
            "entries": [],
            "summary": {
                "total": 0,
                "Correct": 0,
                "Minor inconsistency": 0,
                "Major inconsistency": 0,
                "Retracted": 0,
                "Skipped": 0,
            },
        }

    entries: list[Optional[dict]] = [None] * len(unique_refs)
    max_w = max(1, min(int(workers or 1), len(unique_refs)))
    if max_w == 1:
        for i, ref in enumerate(unique_refs):
            entries[i] = verify_single_reference(ref)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
            futs = {ex.submit(verify_single_reference, ref): i for i, ref in enumerate(unique_refs)}
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                try:
                    entries[idx] = fut.result()
                except Exception as exc:
                    logger.debug("Bibliography check failed for ref %d: %s", idx, exc)
                    entries[idx] = {
                        "ref_id": unique_refs[idx].get("xml_id") or f"ref-{idx+1}",
                        "title": unique_refs[idx].get("title"),
                        "status": "Skipped",
                        "matched_source": None,
                        "matched_fields": None,
                        "discrepancies": [f"Lookup error: {exc}"],
                        "doi": normalise_doi(unique_refs[idx].get("doi")),
                        "openalex_id": None,
                        "arxiv_id": None,
                        "source_url": None,
                    }

    final_entries = [e for e in entries if e is not None]
    summary = {
        "total": len(final_entries),
        "Correct": sum(1 for e in final_entries if e["status"] == "Correct"),
        "Minor inconsistency": sum(1 for e in final_entries if e["status"] == "Minor inconsistency"),
        "Major inconsistency": sum(1 for e in final_entries if e["status"] == "Major inconsistency"),
        "Retracted": sum(1 for e in final_entries if e.get("is_retracted") or e["status"] == "Retracted"),
        "Skipped": sum(1 for e in final_entries if e["status"] == "Skipped"),
    }
    return {"entries": final_entries, "summary": summary}
