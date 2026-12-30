"""
Agent 0 — Seed paper discoverer.

Turns a free-text research idea into the first PDF the rest of the pipeline
needs. It searches a scholarly index (OpenAlex, then Semantic Scholar — see
SEARCH_PROVIDERS), whose results come back ranked by relevance, picks the top
result that actually has an open-access PDF, downloads it into RAW_DIR under a
source_key-derived name, and records the choice in seed_papers.json.

Nothing downstream knows Agent 0 exists: it just leaves a PDF in RAW_DIR, which
is exactly what Agent 1 already reads. The returned path also lets an
orchestrator hand the seed straight to shared.ingestion.ingest_pdfs() so the
seed paper itself is indexed, not only the papers it cites.

    python agent0_discoverer.py --query "topological protection in disordered wires"
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Optional
import uuid

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore

import requests

from research_assistant.shared.pdf_metadata import (
    _clean_doi,
    _clean_title,
    _decode_pdf_title,
    _inspect_pdf,
    _is_pdf_content,
    _ARXIV_RE_BYTES,
    _CJK_RE,
    _DOI_RE,
    _HEADER_JUNK_RE,
    _PDF_TITLE_RE,
    _TITLE_BANNER_WORDS,
    _TITLE_FILE_RE,
    _TITLE_ID_RE,
    _XMP_DOI_RE,
    _XMP_TITLE_FALLBACK_RE,
    _XMP_TITLE_RE,
    clean_doi,
    clean_title,
    decode_pdf_title,
    inspect_pdf_metadata,
    is_pdf_content,
)

from research_assistant.config import (
    RAW_DIR,
    SEED_PAPERS_PATH,
    SEARCH_PROVIDERS,
    SEARCH_LIMIT,
    SEED_TOP_K,
    OPENALEX_URL,
    OPENALEX_CONTENT_URL,
    OPENALEX_MAILTO,
    OPENALEX_API_KEY,
    S2_API_KEY,
    S2_SEARCH_URL,
    CHAT_OLLAMA_OPTIONS,
    DATA_DIR,
    PAPER_INDEX_PATH,
)
from research_assistant.prompts import (
    DISCOVERY_CONTEXT_SYSTEM,
    DISCOVERY_CONTEXT_USER,
    DISCOVERY_REFINE_QUERY_ITER2_SYSTEM,
    DISCOVERY_REFINE_QUERY_ITER2_USER,
    DISCOVERY_REFINE_QUERY_ITER3_SYSTEM,
    DISCOVERY_REFINE_QUERY_ITER3_USER,
    DISCOVERY_EVAL_CANDIDATES_SYSTEM,
    DISCOVERY_EVAL_CANDIDATES_USER,
)
from research_assistant.schemas import SeedPaper
from research_assistant.shared import pipeline_status
from research_assistant.shared.atomic import atomic_write_json
from research_assistant.shared.fetch import HEADERS, download_pdf, filename_for, _is_pdf, redact_api_key
from research_assistant.shared.paper_index import PaperIndex
import research_assistant.shared.llm as llm
from research_assistant.shared.log import get_logger
from research_assistant.shared.source_key import source_key, normalise_doi, _fold_title, _hash


def chat(*args, **kwargs):
    return llm.chat(*args, **kwargs)

logger = get_logger("agent0")
DISCOVERY_TRACES_PATH = os.path.join(DATA_DIR, "discovery_traces.json")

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


def _discovery_traces_lock_path() -> str:
    return os.path.join(
        os.path.dirname(os.path.abspath(DISCOVERY_TRACES_PATH)) or ".",
        "discovery_traces.lock",
    )


def _seed_papers_lock_path() -> str:
    return os.path.join(
        os.path.dirname(os.path.abspath(SEED_PAPERS_PATH)) or ".",
        "seed_papers.lock",
    )


def _atomic_copyfile(src: str, dest: str) -> None:
    dest_dir = os.path.dirname(os.path.abspath(dest)) or "."
    os.makedirs(dest_dir, exist_ok=True)
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=dest_dir,
            prefix=f".{os.path.basename(dest)}.",
            suffix=".part",
        )
        os.close(fd)
        shutil.copyfile(src, tmp_path)
        os.replace(tmp_path, dest)
    except BaseException:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


# ─── Provider searches ───────────────────────────────────────────────────────
# Each returns a list of normalised candidate dicts, most relevant first:
#   {title, doi, arxiv_id, pmid, authors: [str], year, pdf_url}
# pdf_url may be None; pick_best() skips those.


_DATACITE_ARXIV_DOI_RE = re.compile(
    r"(?i)10\.48550/arxiv\.([0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?|[a-z-]+/[0-9]{7})"
)


def _extract_arxiv_id_from_doi(doi: str | None) -> str | None:
    """Extract a canonical (version-stripped) arXiv ID from a DataCite arXiv DOI."""
    if not doi:
        return None
    m = _DATACITE_ARXIV_DOI_RE.search(str(doi))
    if not m:
        return None
    return re.sub(r"(?i)v\d+$", "", m.group(1)).lower()


def _clean_abstract_snippet(text: str | None, max_chars: int = 450) -> str | None:
    """Normalize whitespace and trim an abstract cleanly at a word boundary."""
    if not text or not isinstance(text, str):
        return None
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"(?i)^abstract\s*[:\-]\s*", "", cleaned).strip()
    if not cleaned:
        return None
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or cleaned[:max_chars]).rstrip() + "…"


def _reconstruct_openalex_abstract(inv_idx: dict[str, Any] | None, max_chars: int = 450) -> str | None:
    """Reconstruct plain-text abstract from OpenAlex's abstract_inverted_index."""
    if not isinstance(inv_idx, dict) or not inv_idx:
        return None
    pairs: list[tuple[int, str]] = []
    for word, positions in inv_idx.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and pos >= 0:
                pairs.append((pos, word))
    if not pairs:
        return None
    pairs.sort(key=lambda item: item[0])
    # Only need enough leading tokens to satisfy max_chars cleanly
    words: list[str] = []
    char_budget = max_chars + 80
    total_len = 0
    for _, w in pairs:
        words.append(w)
        total_len += len(w) + 1
        if total_len >= char_budget:
            break
    return _clean_abstract_snippet(" ".join(words), max_chars=max_chars)


def _parse_openalex_works(payload: dict[str, Any]) -> list[dict[str, Any]]:
    from research_assistant.shared.academic_apis import extract_openalex_work_id

    content_base = (OPENALEX_CONTENT_URL or "https://content.openalex.org").rstrip("/")
    out = []
    for w in (payload or {}).get("results") or []:
        loc = w.get("best_oa_location") or w.get("primary_location") or {}
        ids = w.get("ids") or {}
        raw_doi = w.get("doi")
        arxiv_id = _extract_arxiv_id_from_doi(raw_doi)
        abstract = _reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
        oa_work_id = extract_openalex_work_id(w.get("id") or ids.get("openalex"))
        has_content = w.get("has_content")
        content_pdf_url = None
        if OPENALEX_API_KEY and oa_work_id:
            if not (isinstance(has_content, dict) and has_content.get("pdf") is False):
                content_pdf_url = f"{content_base}/works/{oa_work_id}.pdf"

        primary_pdf = loc.get("pdf_url") or (w.get("open_access") or {}).get("oa_url")
        if not primary_pdf and content_pdf_url and isinstance(has_content, dict) and has_content.get("pdf") is True:
            primary_pdf = content_pdf_url

        all_pdf_urls: list[str] = []
        for u in (loc.get("pdf_url"), content_pdf_url, (w.get("open_access") or {}).get("oa_url")):
            if u and u not in all_pdf_urls:
                all_pdf_urls.append(u)

        rec: dict[str, Any] = {
            "title": w.get("display_name") or w.get("title"),
            "doi": raw_doi,
            "arxiv_id": arxiv_id,
            "pmid": (ids.get("pmid") or "").rsplit("/", 1)[-1] or None,
            "openalex_id": oa_work_id,
            "authors": [
                a["author"]["display_name"]
                for a in w.get("authorships") or []
                if a.get("author", {}).get("display_name")
            ],
            "year": w.get("publication_year"),
            "citation_count": w.get("cited_by_count"),
            "abstract": abstract,
            "pdf_url": primary_pdf,
        }
        if all_pdf_urls:
            rec["all_pdf_urls"] = all_pdf_urls
        out.append(rec)
    return out


OPENALEX_MAX_RETRY_WAIT_SECONDS = 5.0
OPENALEX_QUOTA_ABORT_THRESHOLD_SECONDS = 15.0


def _search_openalex(query, limit, retries=3):
    def _fetch(q_str: str) -> list[dict[str, Any]]:
        params = {"search": q_str, "per_page": limit}
        if OPENALEX_MAILTO:
            params["mailto"] = OPENALEX_MAILTO
        if OPENALEX_API_KEY:
            params["api_key"] = OPENALEX_API_KEY
        for attempt in range(retries):
            try:
                res = requests.get(
                    OPENALEX_URL,
                    params=params,
                    headers=HEADERS,
                    timeout=20,
                )
            except requests.RequestException as exc:
                raise RuntimeError(f"OpenAlex request failed: {redact_api_key(str(exc))}") from None
            if res.status_code == 429:
                body_txt = (getattr(res, "text", "") or "")[:300]
                body_low = body_txt.lower()
                if "plan upgrade required" in body_low:
                    raise RuntimeError("OpenAlex returned HTTP 429 (Plan upgrade required)")
                raw_hdr = (getattr(res, "headers", None) or {}).get("Retry-After")
                raw_wait: Optional[float] = None
                if raw_hdr is not None:
                    try:
                        raw_wait = float(raw_hdr)
                    except (ValueError, TypeError):
                        raw_wait = None
                if (
                    (raw_wait is not None and raw_wait > OPENALEX_QUOTA_ABORT_THRESHOLD_SECONDS)
                    or "daily" in body_low
                    or "insufficient" in body_low
                    or "quota" in body_low
                ):
                    wait_desc = f"{int(raw_wait)}s" if raw_wait is not None else "quota exhausted"
                    logger.warning(
                        "OpenAlex quota/rate limit reached (Retry-After=%s); skipping OpenAlex immediately without sleeping.",
                        wait_desc,
                    )
                    raise RuntimeError(
                        f"OpenAlex HTTP 429 daily quota/rate limit reached (Retry-After={wait_desc})"
                    )
                if attempt < retries - 1:
                    fallback_wait = float(2 ** (attempt + 1))
                    eff_raw = raw_wait if raw_wait is not None else fallback_wait
                    wait = min(OPENALEX_MAX_RETRY_WAIT_SECONDS, max(0.0, eff_raw))
                    logger.warning("OpenAlex rate limited; retrying in %.1fs…", wait)
                    time.sleep(wait)
                    continue
            try:
                res.raise_for_status()
            except requests.HTTPError as exc:
                raise RuntimeError(f"OpenAlex HTTP {res.status_code}: {redact_api_key(str(exc))}") from None
            return _parse_openalex_works(res.json())
        return []

    out = _fetch(query)
    if not out:
        words = (query or "").split()
        if len(words) >= 5:
            shorter = " ".join(words[:3])
            out = _fetch(shorter)
    return out


def _search_semanticscholar(query, limit, retries=None):
    headers = dict(HEADERS)
    if S2_API_KEY:
        headers["x-api-key"] = S2_API_KEY
    if retries is None:
        retries = 3 if S2_API_KEY else 2
    max_wait = 10.0 if S2_API_KEY else 2.0

    fields = "title,year,authors,externalIds,openAccessPdf,citationCount,abstract"
    for attempt in range(retries):
        res = requests.get(
            S2_SEARCH_URL,
            params={"query": query, "limit": limit, "fields": fields},
            headers=headers,
            timeout=20,
        )
        # The keyless pool 429s constantly; cap unauthenticated sleeps so discovery
        # doesn't stall for 15s+ per iteration while arXiv & OpenAlex finish in ~1s.
        if res.status_code == 429 and attempt < retries - 1:
            try:
                raw_wait = float(res.headers.get("Retry-After", 2 ** (attempt + 1)))
            except (ValueError, TypeError):
                raw_wait = float(2 ** (attempt + 1))
            wait = min(max(0.0, raw_wait), max_wait)
            logger.warning("Semantic Scholar rate limited; retrying in %.1fs…", wait)
            time.sleep(wait)
            continue
        res.raise_for_status()
        out = []
        for p in res.json().get("data") or []:
            ext = p.get("externalIds") or {}
            doi_val = ext.get("DOI")
            arx_val = ext.get("ArXiv") or _extract_arxiv_id_from_doi(doi_val)
            out.append({
                "title": p.get("title"),
                "doi": doi_val,
                "arxiv_id": arx_val,
                "pmid": str(ext["PubMed"]) if ext.get("PubMed") else None,
                "authors": [a["name"] for a in p.get("authors") or [] if a.get("name")],
                "year": p.get("year"),
                "citation_count": p.get("citationCount"),
                "abstract": _clean_abstract_snippet(p.get("abstract")),
                "pdf_url": (p.get("openAccessPdf") or {}).get("url"),
            })
        return out
    return []


def _parse_arxiv_entries(xml_bytes: bytes) -> list[dict[str, Any]]:
    import xml.etree.ElementTree as ET

    if not xml_bytes:
        return []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []

    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in root.findall("a:entry", ns):
        raw_id = (e.findtext("a:id", "", ns) or "").rsplit("/abs/", 1)[-1]
        arxiv_id = raw_id.split("v")[0] or None

        pdf = None
        for link in e.findall("a:link", ns):
            if link.get("title") == "pdf":
                pdf = link.get("href", "").replace("http://", "https://")
        if pdf and not pdf.endswith(".pdf"):
            pdf += ".pdf"

        out.append({
            "title": " ".join((e.findtext("a:title", "", ns) or "").split()),
            "doi": None,
            "arxiv_id": arxiv_id,
            "pmid": None,
            "authors": [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)],
            "year": (e.findtext("a:published", "", ns) or "")[:4] or None,
            "abstract": _clean_abstract_snippet(e.findtext("a:summary", "", ns)),
            "pdf_url": pdf,
        })
    return out


def _format_arxiv_search_query(query: str) -> tuple[str, str | None]:
    """Return (conjunctive_search_query, broad_fallback_search_query_or_None)."""
    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", query or "")
    terms = [t for t in raw_tokens if t.upper() not in {"AND", "OR", "ANDNOT"}]
    if len(terms) >= 2:
        conjunctive = " AND ".join(f"all:{t}" for t in terms)
        broad = f"all:{' '.join(terms)}" if len(terms) >= 3 else None
        return conjunctive, broad
    return f"all:{query}", None


def _search_arxiv(query, limit):
    def _fetch(sq: str) -> list[dict[str, Any]]:
        res = requests.get(
            "http://export.arxiv.org/api/query",
            params={"search_query": sq, "max_results": limit, "sortBy": "relevance"},
            headers=HEADERS,
            timeout=20,
        )
        res.raise_for_status()
        return _parse_arxiv_entries(res.content)

    primary_sq, broad_sq = _format_arxiv_search_query(query)
    out = _fetch(primary_sq)
    if len(out) < min(3, limit) and broad_sq:
        seen = {c.get("arxiv_id") or c.get("title") for c in out}
        for cand in _fetch(broad_sq):
            ident = cand.get("arxiv_id") or cand.get("title")
            if ident not in seen:
                seen.add(ident)
                out.append(cand)
                if len(out) >= limit:
                    break
    return out


_PROVIDERS = {
    "openalex": _search_openalex,
    "arxiv": _search_arxiv,
    "semanticscholar": _search_semanticscholar,
}


# ─── Discovery Traces Store ──────────────────────────────────────────────────


def _load_discovery_traces() -> dict[str, Any]:
    if not os.path.exists(DISCOVERY_TRACES_PATH):
        return {}
    try:
        with open(DISCOVERY_TRACES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_discovery_trace(query: str, trace: dict[str, Any]) -> None:
    with _file_lock(_discovery_traces_lock_path()):
        traces = _load_discovery_traces()
        if not isinstance(traces, dict):
            traces = {}
        traces[query] = trace
        try:
            atomic_write_json(DISCOVERY_TRACES_PATH, traces, ensure_ascii=False)
        except Exception as exc:
            logger.warning("Could not persist discovery trace to %s: %s", DISCOVERY_TRACES_PATH, exc)


def get_discovery_trace(query: str) -> dict[str, Any] | None:
    return _load_discovery_traces().get(query)


# ─── Context Formulation (Requirement R1) ───────────────────────────────────

DOMAINS_TAXONOMY: dict[str, list[str]] = {
    "Condensed Matter Physics": [
        "topological", "nanowire", "superconduct", "majorana", "graphene",
        "semiconductor", "ferromagnet", "lattice", "phonon", "spintronic",
        "correlated", "hall effect", "hubbard", "2d material", "spin glass",
        "quantum dot", "insulator", "bandgap", "andreev", "kitaev",
    ],
    "Quantum Information & Computing": [
        "qubit", "quantum computing", "quantum circuit", "entanglement",
        "decoherence", "quantum error", "teleportation", "quantum memory",
        "quantum algorithm", "quantum simulation", "bell inequality",
        "transmon", "rydberg", "trapped ion", "cat qubit", "zk-snark", "cryptograph",
    ],
    "High Energy Physics & Cosmology": [
        "dark matter", "neutrino", "cosmology", "gravitational wave",
        "black hole", "string theory", "higgs", "quantum gravity",
        "standard model", "collider", "general relativity", "cern",
        "inflation", "baryon",
    ],
    "Biophysics & Molecular Biology": [
        "protein", "dna", "rna", "folding", "lipid", "membrane",
        "molecular dynamic", "enzyme", "biomolecule", "ribosome",
        "macromolecule", "allostery", "cryo-em", "crispr", "perturb-seq",
    ],
    "Machine Learning & Artificial Intelligence": [
        "machine learning", "neural network", "deep learning", "transformer",
        "reinforcement learning", "diffusion model", "llm", "foundation model",
        "graph neural", "convolutional", "representation learning", "fourier neural",
    ],
    "Optics & Photonics": [
        "laser", "photon", "optics", "metamaterial", "plasmon", "waveguide",
        "interferometer", "quantum optics", "cavity", "diffraction",
        "nonlinear optics", "polariton",
    ],
    "Materials Science & Nanotechnology": [
        "perovskite", "thin film", "alloy", "synthesis", "nanoparticle",
        "nanotube", "polymer", "crystallography", "defect", "photovoltaic",
        "lithography", "heterostructure",
    ],
}
DEFAULT_DOMAIN = "General Physics & Physical Sciences"

# Closed-class English grammar words ONLY (articles, prepositions, pronouns,
# conjunctions, auxiliaries). Contains zero domain nouns, verbs, or adjectives,
# and is used solely when synthesizing fallback tokens without an active LLM.
_FUNCTION_WORDS = frozenset("""
a about above across after again against all along also am among an and any are
aren't around as at be because been before behind being below beneath beside
between beyond both but by can cannot could couldn't did didn't do does doesn't
doing don't down during each either except few for from further had hadn't has
hasn't have haven't having he he'd he'll he's her here here's hers herself him
himself his how how's i i'd i'll i'm i've if in inside into is isn't it it's
its itself let's many may me might more most must mustn't my myself near
neither no none nor not of off on once only onto or other ought our ours
ourselves out outside over own same several shall shan't she she'd she'll she's
should shouldn't since so some such than that that's the their theirs them
themselves then there there's these they they'd they'll they're they've this
those through throughout to too towards under until up upon us very via was
wasn't we we'd we'll we're we've were weren't what whatever what's when when's
where where's whether which while who whoever whom whose why why's will with
within without won't would wouldn't you you'd you'll your you're yours yourself
yourselves you've
""".split())
_HEURISTIC_STOPWORDS = _FUNCTION_WORDS

VALID_PAPER_TYPES = {
    "foundational_theory",
    "experimental_breakthrough",
    "comprehensive_review",
    "methodological_benchmark",
    "survey",
    "review",
    "breakthrough",
    "benchmark",
}


def _token_stem(word: str) -> str:
    low = word.lower()
    if low == "novelty":
        return "novel"
    if low.startswith("generat") and len(low) >= 8:
        return "generat"
    if len(low) >= 7 and low.endswith("icity"):
        return low[:-3]
    if len(low) >= 5 and low.endswith("ies"):
        return low[:-3] + "y"
    if len(low) >= 4 and low.endswith("s") and not low.endswith("ss"):
        return low[:-1]
    return low


def _matches_contiguous_initials(candidate: str, tokens: list[str]) -> bool:
    acr = candidate.lower().rstrip("s") if len(candidate) >= 3 else candidate.lower()
    if not (2 <= len(acr) <= 6 and acr.isalpha()):
        return False
    n = len(acr)
    if len(tokens) < n:
        return False
    for i in range(len(tokens) - n + 1):
        initials = "".join(t[0].lower() for t in tokens[i : i + n] if t)
        if initials == acr:
            return True
    return False


def _token_matches_any(tok: str, existing: list[str]) -> bool:
    stem = _token_stem(tok)
    for ex in existing:
        if _token_stem(ex) == stem:
            return True
    if _matches_contiguous_initials(tok, existing):
        return True
    return False


def _sanitize_llm_query(text: str, max_words: int = 6) -> str:
    """Lightly sanitize an LLM-authored search query without stripping any domain or
    content words chosen by the agent."""
    if not text or not str(text).strip():
        return ""
    s = str(text).strip()
    s = re.sub(r"(?<=\w)\s+\([A-Za-z0-9\-]{2,12}\)", " ", s)
    s = re.sub(r"([A-Za-z])'s\b", r"\1s", s)
    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", s)
    out: list[str] = []
    for tok in raw_tokens:
        if tok.lower() in {"and", "or", "the", "a", "an"}:
            continue
        if _token_matches_any(tok, out):
            continue
        out.append(tok)
        if len(out) >= max_words:
            break
    return " ".join(out)


def _extract_query_tokens(text: str) -> list[str]:
    """Extract non-function-word tokens for offline fallback synthesis, preserving all
    domain nouns, verbs, symbols, and >=2-char technical identifiers (e.g. pH, Fe, 3D)."""
    if not text or not str(text).strip():
        return []
    s = str(text).strip()
    s = re.sub(r"(?<=\w)\s+\([A-Za-z0-9\-]{2,12}\)", " ", s)
    s = re.sub(r"([A-Za-z])'s\b", r"\1s", s)
    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", s)

    out: list[str] = []
    for tok in raw_tokens:
        if tok.lower() in _FUNCTION_WORDS:
            continue
        if len(tok) < 2:
            continue
        if _token_matches_any(tok, out):
            continue
        out.append(tok)
    return out


def _clean_search_query(text: str, max_words: int = 5) -> str:
    """Clean a fallback search string removing only closed-class English function words."""
    tokens = _extract_query_tokens(text)
    return " ".join(tokens[:max_words])


def _extract_json_text(text: str) -> str:
    """Extract JSON string from raw model output, handling fences and surrounding prose."""
    if not text or not text.strip():
        return ""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    first_bracket = cleaned.find("[")
    last_bracket = cleaned.rfind("]")

    if first_bracket != -1 and (first_brace == -1 or first_bracket < first_brace):
        if last_bracket != -1 and last_bracket > first_bracket:
            return cleaned[first_bracket : last_bracket + 1].strip()
    elif first_brace != -1:
        if last_brace != -1 and last_brace > first_brace:
            return cleaned[first_brace : last_brace + 1].strip()

    return cleaned


_FACET_SPLIT_RE = re.compile(
    r"\b(?:applied\s+to|in|for|with|on|via|through|across|between|and|over|into|towards)\b",
    re.IGNORECASE,
)


def _split_query_clauses(text: str) -> list[list[str]]:
    """Emergency fallback splitter when no LLM is reachable: splits a concise query on
    closed-class relational prepositions/conjunctions without touching domain nouns."""
    raw = (text or "").strip()
    if not raw:
        return []
    parts = _FACET_SPLIT_RE.split(raw) if len(raw.split()) <= 12 else [raw]
    clauses: list[list[str]] = []
    seen_clause_stems: list[set[str]] = []
    for part in parts:
        toks = _extract_query_tokens(part)
        if not toks:
            continue
        stems = {_token_stem(t) for t in toks}
        if any(stems <= prev for prev in seen_clause_stems):
            continue
        clauses.append(toks)
        seen_clause_stems.append(stems)
    return clauses


def _sanitize_required_facets(raw_facets: Any, fallback_facets: list[list[str]]) -> list[list[str]]:
    """Normalize LLM-provided required_facets into a list of 1-3 non-empty string lists."""
    if not isinstance(raw_facets, list) or not raw_facets:
        return fallback_facets
    pillars: list[list[str]] = []
    if all(isinstance(x, str) for x in raw_facets):
        for s in raw_facets[:3]:
            val = s.strip()
            if val:
                pillars.append([val])
    else:
        for group in raw_facets[:4]:
            if isinstance(group, list):
                terms = [str(t).strip() for t in group if t and str(t).strip()]
                if terms:
                    pillars.append(terms[:5])
            elif isinstance(group, str) and group.strip():
                pillars.append([group.strip()])
    return pillars if pillars else fallback_facets


def _heuristic_context(query: str) -> dict[str, Any]:
    """Deterministically synthesize a fallback ContextProfile when no LLM is reachable."""
    raw = (query or "").strip()
    clean = re.sub(r"\s+", " ", re.sub(r"[^\w\s\-]", " ", raw)).strip()
    if not clean:
        clean = "Foundational Scientific Research"

    query_lower = clean.lower()

    # 1. Primary domain classification
    domain_scores = {
        domain: sum(1 for kw in kws if kw in query_lower)
        for domain, kws in DOMAINS_TAXONOMY.items()
    }
    best_domain = max(domain_scores.items(), key=lambda x: x[1])
    primary_domain = best_domain[0] if best_domain[1] > 0 else DEFAULT_DOMAIN

    # 2. Extract distinct query clauses, content tokens, and non-redundant bigrams
    clauses = _split_query_clauses(clean)
    clause_phrases = [" ".join(cl[:3]) for cl in clauses if cl]
    required_facets = [[p] for p in clause_phrases] if clause_phrases else [[clean]]

    words = re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", clean)
    content_words = [
        w for w in words
        if w.lower() not in _FUNCTION_WORDS and len(w) >= 2
    ]

    tokens = clean.split()
    bigrams = [
        f"{tokens[i]} {tokens[i+1]}"
        for i in range(len(tokens) - 1)
        if tokens[i].lower() not in _FUNCTION_WORDS
        and tokens[i+1].lower() not in _FUNCTION_WORDS
        and len(tokens[i]) >= 2 and len(tokens[i+1]) >= 2
    ]

    # 3. Key concepts (one balanced entry per clause first; avoid redundant single-word copies)
    key_concepts: list[str] = []
    covered_stems: set[str] = set()
    for phrase in clause_phrases + bigrams:
        p_stems = {_token_stem(w) for w in _extract_query_tokens(phrase)}
        if not p_stems or (covered_stems and p_stems <= covered_stems):
            continue
        key_concepts.append(phrase)
        covered_stems.update(p_stems)
    for w in content_words:
        st = _token_stem(w)
        if st not in covered_stems:
            key_concepts.append(w)
            covered_stems.add(st)
    if not key_concepts:
        key_concepts = [clean, "theoretical foundations", "experimental methodology"]
    key_concepts = key_concepts[:6]
    fallback_pads = [f"{clean} principles", "theoretical foundations", "experimental methodology"]
    pad_idx = 0
    while len(key_concepts) < 3:
        key_concepts.append(fallback_pads[pad_idx % len(fallback_pads)])
        pad_idx += 1

    # 4. Subtopics
    subtopics = [p.title() for p in clause_phrases]
    for b in bigrams:
        if b.title() not in subtopics:
            subtopics.append(b.title())
    if len(subtopics) < 2:
        for w in content_words:
            subtopics.append(f"{w.title()} Dynamics")
    subtopics = list(dict.fromkeys(subtopics))[:4]
    if len(subtopics) < 2:
        subtopics.extend([f"{clean.title()} Theory", f"{clean.title()} Applications"])
    subtopics = subtopics[:4]

    # 5. Synonyms
    synonyms = [
        f"{clean} review",
        f"{clean} benchmark",
        f"advances in {clean}",
    ]
    if len(content_words) >= 2:
        synonyms.append(f"{content_words[1]} in {content_words[0]}")
    synonyms = list(dict.fromkeys(synonyms))[:6]
    while len(synonyms) < 3:
        synonyms.append(f"{clean} analysis")

    # 6. Ideal paper type
    if any(w in query_lower for w in ("review", "survey", "overview", "progress")):
        ideal_paper_type = "comprehensive_review"
    elif any(w in query_lower for w in ("experiment", "measurement", "device", "observation", "synthesis", "fabrication", "breakthrough")):
        ideal_paper_type = "experimental_breakthrough"
    elif any(w in query_lower for w in ("benchmark", "protocol", "algorithm", "technique", "method", "dataset")):
        ideal_paper_type = "methodological_benchmark"
    else:
        ideal_paper_type = "foundational_theory"

    core_problem = clean
    seed_criteria = (
        f"Seminal theoretical derivation, pivotal experimental breakthrough, or canonical review paper "
        f"establishing foundational principles and benchmarks for {clean}."
    )

    return {
        "raw_query": raw,
        "core_problem": core_problem,
        "primary_domain": primary_domain,
        "subtopics": subtopics,
        "key_concepts": key_concepts,
        "synonyms": synonyms,
        "required_facets": required_facets,
        "initial_query": "",
        "seed_criteria": seed_criteria,
        "ideal_paper_type": ideal_paper_type,
    }


def _sanitize_and_merge_context(raw_dict: Any, fallback: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw_dict, dict):
        return fallback

    norm = {
        str(k).strip().lower().replace("-", "_").replace(" ", "_"): v
        for k, v in raw_dict.items()
    }

    def _as_str(val, default):
        if val is None:
            return default
        s = str(val).strip()
        return s if s else default

    def _as_str_list(val, min_items, default):
        items = []
        if isinstance(val, list):
            items = [str(x).strip() for x in val if str(x).strip()]
        elif isinstance(val, str) and val.strip():
            items = [s.strip() for s in val.split(",") if s.strip()]
        return items if len(items) >= min_items else default

    core_problem = _as_str(norm.get("core_problem"), fallback["core_problem"])

    pd = norm.get("primary_domain") or norm.get("domain") or norm.get("field")
    primary_domain = _as_str(pd, fallback["primary_domain"])

    st = norm.get("subtopics") or norm.get("sub_topics")
    subtopics = _as_str_list(st, 1, fallback["subtopics"])[:4]

    kc = norm.get("key_concepts") or norm.get("concepts") or norm.get("keywords")
    key_concepts = _as_str_list(kc, 1, fallback["key_concepts"])[:6]

    syn = norm.get("synonyms") or norm.get("alternative_terms")
    if isinstance(syn, dict) and syn:
        synonyms = syn
    elif isinstance(syn, list) and syn:
        synonyms = [str(x).strip() for x in syn if str(x).strip()]
    elif isinstance(syn, str) and syn.strip():
        synonyms = [s.strip() for s in syn.split(",") if s.strip()]
    else:
        synonyms = fallback["synonyms"]

    rf_raw = norm.get("required_facets") or norm.get("facets") or norm.get("pillars")
    required_facets = _sanitize_required_facets(rf_raw, fallback.get("required_facets", []))

    iq_raw = norm.get("initial_query") or norm.get("search_query")
    initial_query = (
        _sanitize_llm_query(iq_raw, max_words=6)
        if isinstance(iq_raw, str) and iq_raw.strip()
        else fallback.get("initial_query", "")
    )

    sc = norm.get("seed_criteria") or norm.get("criteria")
    seed_criteria = _as_str(sc, fallback["seed_criteria"])

    ipt = norm.get("ideal_paper_type") or norm.get("paper_type")
    ipt_str = str(ipt).strip().lower() if ipt else ""
    ideal_paper_type = ipt_str if ipt_str in VALID_PAPER_TYPES else fallback["ideal_paper_type"]

    return {
        "raw_query": fallback.get("raw_query", ""),
        "core_problem": core_problem,
        "primary_domain": primary_domain,
        "subtopics": subtopics,
        "key_concepts": key_concepts,
        "synonyms": synonyms,
        "required_facets": required_facets,
        "initial_query": initial_query,
        "seed_criteria": seed_criteria,
        "ideal_paper_type": ideal_paper_type,
    }


def formulate_context(query: str) -> dict[str, Any]:
    """Formulate a structured scientific context profile from a research query.

    Analyzes the query using research_assistant.shared.llm.chat with Ollama options
    (num_ctx: 4096). If the LLM is unavailable, times out, or produces unparseable
    output, seamlessly falls back to a deterministic keyword-based heuristic.
    """
    clean_query = (query or "").strip()
    fallback = _heuristic_context(clean_query)

    try:
        pipeline_status.update_progress(
            substage="Analyzing research topic",
            detail="Identifying scientific domain and search queries…",
            current_item_name=pipeline_status.short_text(clean_query, 60),
        )
    except Exception:
        pass

    try:
        opts = dict(CHAT_OLLAMA_OPTIONS) if CHAT_OLLAMA_OPTIONS else {}
        opts["num_ctx"] = 4096
        reply = chat(
            messages=[
                {"role": "system", "content": DISCOVERY_CONTEXT_SYSTEM},
                {"role": "user", "content": DISCOVERY_CONTEXT_USER.format(query=clean_query)},
            ],
            temperature=0.1,
            options=opts,
        )
        json_text = _extract_json_text(reply.content)
        parsed = json.loads(json_text)
        profile = _sanitize_and_merge_context(parsed, fallback)
        try:
            paper_type_lbl = str(profile.get("ideal_paper_type") or "research").replace("_", " ")
            pipeline_status.add_event(
                f"🧠 Topic profile: {profile['primary_domain']} (target: {paper_type_lbl})"
            )
        except Exception:
            pass
        return profile
    except Exception as exc:
        logger.warning(
            "Context formulation LLM call failed (%s); using deterministic heuristic fallback.",
            exc,
        )
        try:
            pipeline_status.add_event(
                f"🧠 Topic profile (keyword fallback): {fallback['primary_domain']}"
            )
        except Exception:
            pass
        return fallback


# ─── Candidate Pool & Deduplication (Requirement R2) ─────────────────────────

class CandidatePool:
    """Accumulates and deduplicates academic paper candidates across providers and iterations."""

    def __init__(self):
        self._candidates: dict[str, dict[str, Any]] = {}
        self._aliases: dict[str, str] = {}

    @staticmethod
    def _parse_year(val: Any) -> int | None:
        if val is None:
            return None
        try:
            y = int(str(val).strip()[:4])
            return y if 1800 <= y <= 2100 else None
        except (ValueError, TypeError):
            return None

    def _make_keys(self, cand: dict[str, Any]) -> tuple[str | None, list[str], list[str]]:
        """Return (primary_key, strong_keys, fuzzy_title_keys).

        *strong_keys* match unconditionally (DOI, arXiv ID, PMID, exact title+author+year).
        *fuzzy_title_keys* merge preprint <-> published journal versions across a 0-3 year lag.
        """
        strong: list[str] = []
        fuzzy: list[str] = []
        # 1. DOI
        doi = cand.get("doi")
        inferred_arx = _extract_arxiv_id_from_doi(doi)
        if doi:
            clean_doi = normalise_doi(doi) or str(doi).strip().lower()
            if clean_doi:
                strong.append(f"doi:{clean_doi}")

        # 2. arXiv ID (explicit or extracted from DataCite 10.48550/arxiv.* DOI)
        arx = cand.get("arxiv_id") or inferred_arx
        if arx:
            clean_arx = re.sub(r"(?i)^arxiv:\s*", "", str(arx).strip()).split("v")[0].lower()
            if clean_arx:
                strong.append(f"arxiv:{clean_arx}")

        # 3. PMID
        pmid = cand.get("pmid")
        if pmid:
            clean_pmid = str(pmid).strip()
            if clean_pmid:
                strong.append(f"pmid:{clean_pmid}")

        # 4. Title Hashes (exact title+author+year, plus year-agnostic preprint/journal aliases)
        title = cand.get("title")
        if title:
            authors = cand.get("authors") or []
            auth = authors[0].split()[-1] if authors else ""
            year = str(cand.get("year") or "")
            folded = _fold_title(title)
            if folded:
                strong.append(_hash("title", f"{folded}|{auth.lower()}|{year}"))
                folded_words = folded.split()
                if auth and len(folded) >= 12 and len(folded_words) >= 2:
                    fuzzy.append(_hash("title_auth", f"{folded}|{auth.lower()}"))
                if len(folded) >= 24 and len(folded_words) >= 4:
                    fuzzy.append(_hash("title_only", folded))

        if not strong:
            sk = source_key(cand)
            if sk:
                strong.append(sk)

        primary = strong[0] if strong else None
        return primary, strong, fuzzy

    def add(self, cand: dict[str, Any], provider: str = "unknown", iteration: int = 1) -> bool:
        primary, strong_keys, fuzzy_keys = self._make_keys(cand)
        if not primary:
            return False

        inferred_arx = _extract_arxiv_id_from_doi(cand.get("doi"))
        cand_arx = cand.get("arxiv_id") or inferred_arx

        matched_canonical = None
        for k in strong_keys:
            if k in self._aliases:
                matched_canonical = self._aliases[k]
                break

        if matched_canonical is None and fuzzy_keys:
            cand_year = self._parse_year(cand.get("year"))
            for k in fuzzy_keys:
                canon = self._aliases.get(k)
                if canon and canon in self._candidates:
                    existing = self._candidates[canon]
                    rec_year = self._parse_year(existing.get("year"))
                    # Preprint -> journal lag is typically 0-3 years; avoid merging unrelated decades
                    if cand_year is not None and rec_year is not None and abs(cand_year - rec_year) > 3:
                        continue
                    matched_canonical = canon
                    break

        all_keys = strong_keys + fuzzy_keys
        if matched_canonical and matched_canonical in self._candidates:
            rec = self._candidates[matched_canonical]
            in_doi = cand.get("doi")
            if in_doi:
                # Prefer a publisher DOI over a DataCite arXiv DOI (10.48550/arxiv.*)
                if not rec.get("doi") or (
                    _extract_arxiv_id_from_doi(rec.get("doi")) and not _extract_arxiv_id_from_doi(in_doi)
                ):
                    rec["doi"] = in_doi
            if cand_arx and not rec.get("arxiv_id"):
                rec["arxiv_id"] = cand_arx
            if cand.get("pmid") and not rec.get("pmid"):
                rec["pmid"] = cand["pmid"]
            if cand.get("pdf_url"):
                if not rec.get("pdf_url") or ("arxiv.org/pdf" in cand["pdf_url"] and "arxiv.org/pdf" not in rec.get("pdf_url", "")):
                    rec["pdf_url"] = cand["pdf_url"]
                rec.setdefault("all_pdf_urls", [])
                if cand["pdf_url"] not in rec["all_pdf_urls"]:
                    rec["all_pdf_urls"].append(cand["pdf_url"])
            for extra_u in (cand.get("all_pdf_urls") or []):
                if extra_u:
                    rec.setdefault("all_pdf_urls", [])
                    if extra_u not in rec["all_pdf_urls"]:
                        rec["all_pdf_urls"].append(extra_u)
            if cand.get("authors") and len(cand["authors"]) > len(rec.get("authors", [])):
                rec["authors"] = cand["authors"]
            if cand.get("year") and not rec.get("year"):
                rec["year"] = cand["year"]
            if cand.get("abstract") and len(str(cand["abstract"])) > len(str(rec.get("abstract") or "")):
                rec["abstract"] = cand["abstract"]
            if cand.get("citation_count") is not None:
                try:
                    c_cites = int(cand["citation_count"])
                    r_cites = int(rec["citation_count"]) if rec.get("citation_count") is not None else -1
                    if c_cites > r_cites:
                        rec["citation_count"] = c_cites
                except (ValueError, TypeError):
                    pass

            rec.setdefault("providers_seen", set()).add(provider)
            rec.setdefault("iterations_seen", set()).add(iteration)
            rec["hit_count"] = rec.get("hit_count", 1) + 1
            rec["occurrence_count"] = rec["hit_count"]

            for k in all_keys:
                self._aliases[k] = matched_canonical
            return False

        rec = dict(cand)
        if cand_arx and not rec.get("arxiv_id"):
            rec["arxiv_id"] = cand_arx
        rec["canonical_key"] = primary
        rec["providers_seen"] = {provider}
        rec["iterations_seen"] = {iteration}
        rec["hit_count"] = 1
        rec["occurrence_count"] = 1
        base_urls = list(cand.get("all_pdf_urls") or [])
        if cand.get("pdf_url") and cand["pdf_url"] not in base_urls:
            base_urls.insert(0, cand["pdf_url"])
        rec["all_pdf_urls"] = base_urls

        self._candidates[primary] = rec
        for k in all_keys:
            self._aliases[k] = primary
        return True

    def to_list(self) -> list[dict[str, Any]]:
        out = []
        for c in self._candidates.values():
            rec = dict(c)
            rec["providers_seen"] = sorted(list(rec.get("providers_seen", [])))
            rec["iterations_seen"] = sorted(list(rec.get("iterations_seen", [])))
            out.append(rec)
        return out


def deduplicate_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pool = CandidatePool()
    for c in candidates:
        pool.add(c, provider=c.get("search_provider", "unknown"), iteration=1)
    return pool.to_list()


# ─── Adaptive 3-Stage Iterative Search (Requirement R2) ─────────────────────

def _construct_initial_query(context_profile: dict[str, Any]) -> str:
    """Build Iteration 1's baseline query: trust the LLM's explicit initial_query first,
    then synthesize from required_facets / key_concepts when offline."""
    raw_q = str(context_profile.get("raw_query") or "").strip()
    core = str(context_profile.get("core_problem") or "").strip()
    concepts = [str(c) for c in (context_profile.get("key_concepts") or []) if c and str(c).strip()]
    subtopics = [str(s) for s in (context_profile.get("subtopics") or []) if s and str(s).strip()]
    req_facets = context_profile.get("required_facets") or []

    # Priority 1: Trust the LLM's explicit initial_query without stripping content words
    init_q = _sanitize_llm_query(str(context_profile.get("initial_query") or ""), max_words=6)
    if init_q and len(init_q.split()) >= 2:
        return init_q

    # Priority 2: Span LLM-extracted required_facets if multiple pillars exist
    if isinstance(req_facets, list) and len(req_facets) >= 2:
        facet_tokens: list[str] = []
        per_pillar = max(2, 5 // len(req_facets))
        for pillar in req_facets:
            first_term = pillar[0] if isinstance(pillar, list) and pillar else (pillar if isinstance(pillar, str) else "")
            for tok in _extract_query_tokens(str(first_term))[:per_pillar]:
                if not _token_matches_any(tok, facet_tokens):
                    facet_tokens.append(tok)
                    if len(facet_tokens) >= 5:
                        break
            if len(facet_tokens) >= 5:
                break
        if len(facet_tokens) >= 2:
            return " ".join(facet_tokens[:5])

    # Priority 3: Synthesize from key_concepts[0] + raw_query / core_problem tokens
    anchor_tokens = _extract_query_tokens(raw_q) if raw_q else _extract_query_tokens(core)
    c0_tokens = _extract_query_tokens(concepts[0]) if concepts else []
    extra_anchor = [t for t in anchor_tokens if not _token_matches_any(t, c0_tokens)]

    if c0_tokens and extra_anchor:
        if len(c0_tokens) + len(extra_anchor[:3]) <= 5:
            tokens = list(c0_tokens) + extra_anchor[:3]
        else:
            tokens = list(c0_tokens[:2]) + extra_anchor[:3]
    elif c0_tokens:
        tokens = list(c0_tokens[:5])
    else:
        tokens = list(anchor_tokens[:5])

    if len(tokens) < 4:
        for phrase in concepts[1:] + subtopics[:2]:
            for tok in _extract_query_tokens(phrase):
                if not _token_matches_any(tok, tokens):
                    tokens.append(tok)
                    if len(tokens) >= 5:
                        break
            if len(tokens) >= 4:
                break

    if tokens:
        return " ".join(tokens[:5])

    domain = _clean_search_query(str(context_profile.get("primary_domain") or ""), max_words=4)
    return domain or "scientific research"


def _flatten_synonyms(synonyms: Any) -> list[str]:
    if isinstance(synonyms, dict):
        return [str(item) for sub in synonyms.values() if isinstance(sub, (list, tuple, set)) for item in sub if item]
    if isinstance(synonyms, list):
        return [str(x) for x in synonyms if x]
    if isinstance(synonyms, str) and synonyms.strip():
        return [s.strip() for s in synonyms.split(",") if s.strip()]
    return []


def _multi_facet_anchor(context_profile: dict[str, Any], max_words: int = 4) -> str:
    """Return a concise keyword string spanning all distinct pillars (from required_facets
    when provided by the LLM, else emergency preposition-split clauses)."""
    req_facets = context_profile.get("required_facets") or []
    if isinstance(req_facets, list) and len(req_facets) >= 2:
        per_pillar = max(1, max_words // len(req_facets))
        picked: list[str] = []
        for pillar in req_facets:
            first_term = pillar[0] if isinstance(pillar, list) and pillar else (pillar if isinstance(pillar, str) else "")
            for tok in _extract_query_tokens(str(first_term))[:per_pillar]:
                if not _token_matches_any(tok, picked):
                    picked.append(tok)
                    if len(picked) >= max_words:
                        break
            if len(picked) >= max_words:
                break
        if picked:
            return " ".join(picked[:max_words])

    raw_q = str(context_profile.get("raw_query") or "").strip()
    core_p = str(context_profile.get("core_problem") or "").strip()
    clauses = _split_query_clauses(raw_q or core_p)
    if len(clauses) >= 2:
        per_clause = max(1, max_words // len(clauses))
        picked = []
        for cl in clauses:
            for tok in cl[:per_clause]:
                if not _token_matches_any(tok, picked):
                    picked.append(tok)
                    if len(picked) >= max_words:
                        break
            if len(picked) >= max_words:
                break
        if picked:
            return " ".join(picked[:max_words])
    return _clean_search_query(raw_q or core_p, max_words=max_words)


def _fallback_query_iter2(context_profile: dict[str, Any]) -> str:
    subtopics = [str(s) for s in (context_profile.get("subtopics") or []) if s and str(s).strip()]
    syn_list = _flatten_synonyms(context_profile.get("synonyms"))
    core_p = str(context_profile.get("core_problem") or context_profile.get("initial_query") or "").strip()
    domain = str(context_profile.get("primary_domain") or core_p or "scientific research").strip() or "scientific research"
    facet_anchor = _multi_facet_anchor(context_profile, max_words=3)
    if facet_anchor and syn_list:
        cand = f"{facet_anchor} {syn_list[0]}"
    elif facet_anchor and subtopics:
        cand = f"{facet_anchor} {' '.join(subtopics[:2])}"
    elif subtopics and syn_list:
        cand = f"{subtopics[0]} {syn_list[0]}"
    elif subtopics:
        cand = f"{subtopics[0]} mechanism"
    else:
        cand = f"{domain} review"
    cleaned = _clean_search_query(cand, max_words=5)
    if cleaned:
        return cleaned
    clean = re.sub(r"[^\w\s\-]", " ", cand)
    return " ".join(clean.split()[:5]) or "scientific literature review"


def _fallback_query_iter3(context_profile: dict[str, Any]) -> str:
    ideal = str(context_profile.get("ideal_paper_type") or "").lower()
    concepts = [str(c) for c in (context_profile.get("key_concepts") or []) if c and str(c).strip()]
    domain = str(context_profile.get("primary_domain") or "research").strip() or "research"
    facet_anchor = _multi_facet_anchor(context_profile, max_words=4)
    core = facet_anchor or (concepts[0] if concepts else domain)
    if "survey" in ideal or "review" in ideal:
        mod = "survey review"
    elif "benchmark" in ideal or "dataset" in ideal:
        mod = "benchmark"
    elif "experimental" in ideal or "breakthrough" in ideal:
        mod = "experimental"
    else:
        mod = "foundational theory"
    cand = f"{core} {mod}"
    cleaned = _clean_search_query(cand, max_words=5)
    if cleaned:
        return cleaned
    clean = re.sub(r"[^\w\s\-]", " ", cand)
    return " ".join(clean.split()[:5]) or "foundational research"


def _query_stem_set(query: str) -> set[str]:
    tokens = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", (query or "").lower())
    return {_token_stem(t) for t in tokens if t and t not in _FUNCTION_WORDS}


def _is_duplicate_query(candidate: str, prior_queries: list[str]) -> bool:
    cand_stems = _query_stem_set(candidate)
    if not cand_stems:
        return True
    for pq in prior_queries:
        p_stems = _query_stem_set(pq)
        if not p_stems:
            continue
        if cand_stems == p_stems:
            return True
        jaccard = len(cand_stems & p_stems) / len(cand_stems | p_stems)
        if jaccard >= 0.80:
            return True
    return False


def _diversify_query(context_profile: dict[str, Any], prior_queries: list[str], iter_idx: int) -> str:
    """Synthesize a non-duplicate query from unused concepts, subtopics, and synonyms
    while retaining multi-facet subject anchors."""
    concepts = [str(c) for c in (context_profile.get("key_concepts") or []) if c and str(c).strip()]
    subtopics = [str(s) for s in (context_profile.get("subtopics") or []) if s and str(s).strip()]
    syn_list = _flatten_synonyms(context_profile.get("synonyms"))
    anchor_str = _multi_facet_anchor(context_profile, max_words=3)

    candidates_to_try = []
    if iter_idx == 2:
        candidates_to_try.append(_fallback_query_iter2(context_profile))
        for item in syn_list + subtopics[1:] + concepts[1:]:
            candidates_to_try.append(_clean_search_query(f"{anchor_str} {item}", max_words=5))
    else:
        candidates_to_try.append(_fallback_query_iter3(context_profile))
        for item in concepts[1:] + syn_list[1:] + subtopics:
            candidates_to_try.append(_clean_search_query(f"{anchor_str} {item} review", max_words=5))
            candidates_to_try.append(_clean_search_query(f"{anchor_str} {item} benchmark", max_words=5))

    for cand in candidates_to_try:
        if cand and not _is_duplicate_query(cand, prior_queries):
            return cand

    base = anchor_str or _clean_search_query(str(context_profile.get("primary_domain") or "science"), max_words=3)
    suffix = "mechanisms dynamics" if iter_idx == 2 else "review benchmark"
    return _clean_search_query(f"{base} {suffix}", max_words=5) or f"{base} {suffix}"


_PREAMBLE_QUERY_LABEL_RE = re.compile(
    r"(?i)^(?:sure|certainly|of\s+course|okay|alright|hello|here|the|a|an|"
    r"refined|final|targeted|academic|new|search|suggested|next|updated|\s|[!.,\-])*"
    r"\bquery\s*:\s*(.*)$"
)
_CHATTER_LINE_RE = re.compile(
    r"(?i)^(?:sure|certainly|of\s+course|here\s+is|here's|below\s+is|i\s+suggest|i\s+recommend)\b.*[:!.]\s*$"
)


def _parse_refined_query(content: str, fallback_query: str) -> tuple[str, str, str]:
    if not content or not content.strip():
        return fallback_query, "", "LLM empty response; used fallback."

    raw_stripped = content.strip()
    cleaned = _extract_json_text(raw_stripped)
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            q = data.get("refined_query") or data.get("query")
            gap = data.get("gap_analysis") or data.get("pool_evaluation") or ""
            if q and str(q).strip():
                clean_q = _sanitize_llm_query(str(q), max_words=6)
                if clean_q:
                    return clean_q, str(gap), "LLM refined query."
    except Exception:
        pass

    # Guard against broken markdown code fences or truncated JSON leaking "json" or keys as queries
    if raw_stripped.startswith(("```", "{", "[")):
        fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", raw_stripped, re.DOTALL)
        if not fence_match:
            return fallback_query, "", "LLM malformed code fence; used fallback."
        inner = fence_match.group(1).strip()
        if not inner or inner.startswith(("{", "[")):
            return fallback_query, "", "LLM malformed JSON; used fallback."
        raw_stripped = inner

    for raw_line in raw_stripped.splitlines():
        ln = raw_line.strip()
        if not ln or ln.startswith("```"):
            continue
        ln = re.sub(r"^[\-\*\d\.\)\s]+", "", ln).strip()
        m_pre = _PREAMBLE_QUERY_LABEL_RE.match(ln)
        if m_pre:
            remainder = m_pre.group(1).strip()
            if not remainder:
                continue
            ln = remainder
        elif _CHATTER_LINE_RE.match(ln):
            continue

        ln_no_quotes = re.sub(r'["\']', "", ln)
        if "{" in ln_no_quotes or "}" in ln_no_quotes:
            continue

        clean_plain = _sanitize_llm_query(ln_no_quotes, max_words=6)
        if clean_plain and len(clean_plain) > 2 and clean_plain.lower() != "json":
            return clean_plain, "", "LLM direct string query."

    return fallback_query, "", "LLM parse failed; used fallback."


def _is_http_429_error(exc: Exception) -> bool:
    resp = getattr(exc, "response", None)
    if getattr(resp, "status_code", None) == 429:
        return True
    msg = str(exc).lower()
    if "http 429" in msg:
        return True
    return "429" in msg and any(
        tok in msg for tok in ("too many requests", "rate limit", "quota", "plan upgrade")
    )


def iterative_search(
    context_profile: dict[str, Any],
    providers: list[str] | None = None,
    limit: int = 5,
    on_iteration: Optional[Callable[[int, str, int], None]] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    active_providers = [p.strip() for p in (providers or SEARCH_PROVIDERS)]
    pool = CandidatePool()
    t_start = datetime.now(timezone.utc)
    trace_iterations = []
    executed_queries: list[str] = []
    # Scoped per iterative_search() call so keyless Semantic Scholar 429s don't
    # stall every subsequent iteration while keeping test runs fully isolated.
    rate_limit_counts: dict[str, int] = {}
    rate_limited_providers: set[str] = set()
    notified_rate_limited: set[str] = set()
    _PROVIDER_DISPLAY = {
        "openalex": "OpenAlex",
        "semanticscholar": "Semantic Scholar",
        "arxiv": "arXiv",
        "europepmc": "Europe PMC",
    }

    def _call_provider(
        pname: str,
        p_func: Callable,
        q: str,
        job_id: str | None = None,
    ) -> tuple[str, list[dict[str, Any]] | None, float, Exception | None]:
        ctx = pipeline_status.job_status_context(job_id) if job_id else contextlib.nullcontext()
        with ctx:
            t_prov_start = time.time()
            try:
                res = p_func(q, limit)
                return pname, list(res or []), round((time.time() - t_prov_start) * 1000, 1), None
            except Exception as exc:
                return pname, None, round((time.time() - t_prov_start) * 1000, 1), exc

    def _run_iteration(iter_idx: int, query: str, stage_name: str, query_source: str, rationale: str, gap_analysis: str | None = None):
        executed_queries.append(query)
        logger.info("Search Iteration %d/3 (%s): %s", iter_idx, stage_name, query)
        try:
            pipeline_status.update_progress(
                item_current=iter_idx,
                item_total=3,
                item_unit="search passes",
                substage=f"Literature search pass {iter_idx} of 3",
                detail=f"Searching academic catalogs (pass {iter_idx}/3): “{pipeline_status.short_text(query, 50)}”",
            )
        except Exception:
            pass

        provider_results = {}
        total_raw = 0
        pool_before = len(pool.to_list())

        runnable: list[tuple[str, Callable]] = []
        for pname in active_providers:
            if pname in rate_limited_providers:
                provider_results[pname] = {
                    "hits": 0,
                    "status": "skipped_rate_limited",
                    "latency_ms": 0.0,
                    "error_msg": "Skipped: rate-limited in earlier iteration",
                }
                continue
            p_func = _PROVIDERS.get(pname)
            if not p_func:
                logger.warning("Provider %r not found in _PROVIDERS; skipping.", pname)
                continue
            runnable.append((pname, p_func))

        outcomes: dict[str, tuple[list[dict[str, Any]] | None, float, Exception | None]] = {}
        active_job_id = getattr(pipeline_status._local, "current_job_id", None)
        if len(runnable) > 1:
            with ThreadPoolExecutor(max_workers=len(runnable)) as executor:
                futures = [
                    executor.submit(_call_provider, pname, p_func, query, active_job_id)
                    for pname, p_func in runnable
                ]
                for fut in futures:
                    pname, results, latency, exc = fut.result()
                    outcomes[pname] = (results, latency, exc)
        elif len(runnable) == 1:
            pname, p_func = runnable[0]
            _, results, latency, exc = _call_provider(pname, p_func, query, active_job_id)
            outcomes[pname] = (results, latency, exc)

        # Merge results deterministically in active_providers order on the main thread
        for pname, _ in runnable:
            results, latency, exc = outcomes[pname]
            if exc is None:
                results_list = results or []
                provider_results[pname] = {
                    "hits": len(results_list),
                    "status": "ok",
                    "latency_ms": latency,
                    "error_msg": None,
                }
                total_raw += len(results_list)
                for cand in results_list:
                    pool.add(cand, provider=pname, iteration=iter_idx)
            else:
                err_str = str(exc)
                if isinstance(exc, requests.RequestException):
                    logger.warning("Provider %s failed for query %r: %s", pname, query, err_str)
                else:
                    logger.warning("Provider %s raised unexpected error: %s", pname, exc)
                provider_results[pname] = {
                    "hits": 0,
                    "status": "error",
                    "latency_ms": latency,
                    "error_msg": err_str,
                }
                if _is_http_429_error(exc):
                    rate_limit_counts[pname] = rate_limit_counts.get(pname, 0) + 1
                    err_low = err_str.lower()
                    is_hard_quota = "quota" in err_low or "plan upgrade" in err_low
                    # Trip immediately on quota exhaustion or keyless OpenAlex / Semantic Scholar; after 2 hits otherwise
                    if (
                        is_hard_quota
                        or (pname == "semanticscholar" and not S2_API_KEY)
                        or (pname == "openalex" and not OPENALEX_API_KEY)
                        or rate_limit_counts[pname] >= 2
                    ):
                        rate_limited_providers.add(pname)
                        logger.info(
                            "Provider %s hit HTTP 429; skipping it for remaining search iterations in this run.",
                            pname,
                        )
                        if pname not in notified_rate_limited:
                            notified_rate_limited.add(pname)
                            prov_lbl = _PROVIDER_DISPLAY.get(pname, pname)
                            rem_lbls = [
                                _PROVIDER_DISPLAY.get(p, p)
                                for p in active_providers
                                if p not in rate_limited_providers
                            ]
                            via_part = f"; continuing via {', '.join(rem_lbls)}" if rem_lbls else ""
                            try:
                                pipeline_status.add_event(
                                    f"ℹ️ {prov_lbl} rate/quota limit reached{via_part}"
                                )
                            except Exception:
                                pass

        pool_after = len(pool.to_list())
        new_unique = pool_after - pool_before

        try:
            pipeline_status.add_event(
                f"🔍 Search pass {iter_idx}/3: “{pipeline_status.short_text(query, 46)}” "
                f"(+{pipeline_status.pluralize(new_unique, 'new candidate')})"
            )
        except Exception:
            pass

        iter_trace = {
            "iteration": iter_idx,
            "stage_name": stage_name,
            "query": query,
            "query_source": query_source,
            "llm_gap_analysis": gap_analysis,
            "llm_rationale": rationale,
            "providers_queried": active_providers,
            "provider_results": provider_results,
            "total_raw_hits": total_raw,
            "new_unique_candidates": new_unique,
            "pool_size_after": pool_after,
        }
        trace_iterations.append(iter_trace)
        if on_iteration:
            try:
                on_iteration(iter_idx, query, new_unique)
            except Exception:
                pass
        return iter_trace

    subtopics_list = [str(s) for s in (context_profile.get("subtopics") or []) if s]
    concepts_list = [str(c) for c in (context_profile.get("key_concepts") or []) if c]
    core_problem_str = str(context_profile.get("core_problem") or "")
    primary_domain_str = str(context_profile.get("primary_domain") or "")
    ideal_type_str = str(context_profile.get("ideal_paper_type") or "foundational_theory")
    seed_criteria_str = str(context_profile.get("seed_criteria") or "")

    # ── Iteration 1: Core Scope ──
    q1 = _construct_initial_query(context_profile)
    _run_iteration(
        iter_idx=1,
        query=q1,
        stage_name="core_conceptual_search",
        query_source="core_problem_and_concepts",
        rationale="Initial baseline query targeting core scientific concepts and subject anchors.",
    )

    # ── Iteration 2: Subtopics & Gap Expansion ──
    cand_summaries_1 = []
    for c in pool.to_list()[:8]:
        auth = ", ".join(c.get("authors", [])[:2]) or "Unknown"
        cand_summaries_1.append(f"- \"{c.get('title')}\" ({c.get('year') or 'n/d'}, {auth})")
    cand_text_1 = "\n".join(cand_summaries_1) if cand_summaries_1 else "No candidates found in iteration 1."

    synonyms_val = context_profile.get("synonyms") or []
    if isinstance(synonyms_val, dict):
        syn_str = ", ".join([f"{k}: {', '.join(str(x) for x in v)}" for k, v in synonyms_val.items() if isinstance(v, (list, tuple, set))])
    elif isinstance(synonyms_val, list):
        syn_str = ", ".join(str(x) for x in synonyms_val if x)
    else:
        syn_str = str(synonyms_val)

    user_prompt_2 = DISCOVERY_REFINE_QUERY_ITER2_USER.format(
        core_problem=core_problem_str,
        primary_domain=primary_domain_str,
        subtopics=", ".join(subtopics_list),
        key_concepts=", ".join(concepts_list),
        synonyms=syn_str,
        prior_query=q1,
        candidate_count=len(pool.to_list()),
        candidate_summaries=cand_text_1,
    )

    q2_fallback = _diversify_query(context_profile, executed_queries, iter_idx=2)
    q2 = q2_fallback
    gap_2 = None
    rationale_2 = "Fallback query targeting subtopics and synonyms."
    source_2 = "rule_based_fallback"

    try:
        opts = dict(CHAT_OLLAMA_OPTIONS) if CHAT_OLLAMA_OPTIONS else {}
        opts["num_ctx"] = 4096
        reply2 = chat(
            messages=[
                {"role": "system", "content": DISCOVERY_REFINE_QUERY_ITER2_SYSTEM},
                {"role": "user", "content": user_prompt_2},
            ],
            temperature=0.1,
            options=opts,
        )
        parsed_q2, gap_2, rationale_2 = _parse_refined_query(reply2.content, q2_fallback)
        if parsed_q2 and parsed_q2 != q2_fallback:
            if _is_duplicate_query(parsed_q2, executed_queries):
                q2 = q2_fallback
                source_2 = "duplicate_guard_fallback"
                rationale_2 = f"LLM repeated prior query ({parsed_q2!r}); diversified to unused subtopics/synonyms."
            else:
                q2 = parsed_q2
                source_2 = "llm_refinement"
    except Exception as exc:
        logger.warning("Iteration 2 LLM refinement failed (%s); using fallback query.", exc)

    _run_iteration(
        iter_idx=2,
        query=q2,
        stage_name="subtopic_and_gap_expansion",
        query_source=source_2,
        rationale=rationale_2,
        gap_analysis=gap_2,
    )

    # ── Iteration 3: Foundational Targeted Sweep ──
    cand_summaries_2 = []
    for c in pool.to_list()[:10]:
        auth = ", ".join(c.get("authors", [])[:2]) or "Unknown"
        cand_summaries_2.append(f"- \"{c.get('title')}\" ({c.get('year') or 'n/d'}, {auth})")
    cand_text_2 = "\n".join(cand_summaries_2) if cand_summaries_2 else "No candidates found in iterations 1 and 2."

    prior_queries_str = "; ".join(f'"{pq}"' for pq in executed_queries)
    user_prompt_3 = DISCOVERY_REFINE_QUERY_ITER3_USER.format(
        core_problem=core_problem_str,
        ideal_paper_type=ideal_type_str,
        seed_criteria=seed_criteria_str,
        prior_queries=prior_queries_str,
        candidate_count=len(pool.to_list()),
        candidate_summaries=cand_text_2,
    )

    q3_fallback = _diversify_query(context_profile, executed_queries, iter_idx=3)
    q3 = q3_fallback
    eval_3 = None
    rationale_3 = "Fallback query targeting foundational benchmark literature."
    source_3 = "rule_based_fallback"

    try:
        opts = dict(CHAT_OLLAMA_OPTIONS) if CHAT_OLLAMA_OPTIONS else {}
        opts["num_ctx"] = 4096
        reply3 = chat(
            messages=[
                {"role": "system", "content": DISCOVERY_REFINE_QUERY_ITER3_SYSTEM},
                {"role": "user", "content": user_prompt_3},
            ],
            temperature=0.1,
            options=opts,
        )
        parsed_q3, eval_3, rationale_3 = _parse_refined_query(reply3.content, q3_fallback)
        if parsed_q3 and parsed_q3 != q3_fallback:
            if _is_duplicate_query(parsed_q3, executed_queries):
                q3 = q3_fallback
                source_3 = "duplicate_guard_fallback"
                rationale_3 = f"LLM repeated prior query ({parsed_q3!r}); diversified to foundational keywords."
            else:
                q3 = parsed_q3
                source_3 = "llm_refinement"
    except Exception as exc:
        logger.warning("Iteration 3 LLM refinement failed (%s); using fallback query.", exc)

    _run_iteration(
        iter_idx=3,
        query=q3,
        stage_name="foundational_targeted_sweep",
        query_source=source_3,
        rationale=rationale_3,
        gap_analysis=eval_3,
    )

    t_end = datetime.now(timezone.utc)
    candidates = pool.to_list()

    prov_dist = {}
    for it in trace_iterations:
        for p, res in it.get("provider_results", {}).items():
            prov_dist[p] = prov_dist.get(p, 0) + res.get("hits", 0)

    errors = []
    for it in trace_iterations:
        for p, res in it.get("provider_results", {}).items():
            if res.get("error_msg"):
                errors.append(f"Iteration {it['iteration']} {p}: {res['error_msg']}")

    search_trace = {
        "search_id": f"trace_{t_start.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
        "timestamp_start": t_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "timestamp_end": t_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_duration_sec": round((t_end - t_start).total_seconds(), 2),
        "context_summary": {
            "core_problem": context_profile.get("core_problem"),
            "primary_domain": context_profile.get("primary_domain"),
            "subtopics": context_profile.get("subtopics", []),
            "ideal_paper_type": context_profile.get("ideal_paper_type"),
        },
        "all_candidates": candidates,
        "iterations": trace_iterations,
        "summary": {
            "total_iterations": 3,
            "total_raw_hits": sum(it["total_raw_hits"] for it in trace_iterations),
            "total_unique_candidates": len(candidates),
            "oa_pdf_available_count": sum(1 for c in candidates if c.get("pdf_url")),
            "provider_hit_distribution": prov_dist,
            "errors_encountered": errors,
        },
    }

    return candidates, search_trace


# ─── Candidate Evaluation & Downloader Ladder (Requirement R3) ───────────────

def filter_open_access(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sanitize and filter candidates with verifiable open-access PDF URLs."""
    valid = []
    seen_keys = set()

    for c in candidates:
        cand = dict(c)
        arxiv_id = cand.get("arxiv_id")
        pdf_url = cand.get("pdf_url")
        if arxiv_id and (not pdf_url or "/abs/" in pdf_url):
            cand["pdf_url"] = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            pdf_url = cand["pdf_url"]

        if not pdf_url or not isinstance(pdf_url, str):
            continue

        pdf_url = pdf_url.strip()
        if not pdf_url:
            continue
        if not (pdf_url.startswith("http://") or pdf_url.startswith("https://")):
            continue

        key = source_key(cand)
        if not key or key in seen_keys:
            continue

        seen_keys.add(key)
        valid.append(cand)

    return valid


def _phrase_match_fraction(
    phrase: str,
    title_low: str,
    title_tokens: list[str],
    title_stems: set[str],
) -> float:
    p_clean = str(phrase or "").strip().lower()
    if not p_clean:
        return 0.0
    if p_clean in title_low:
        return 1.0

    p_toks = [
        t for t in re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", str(phrase))
        if t.lower() not in _HEURISTIC_STOPWORDS
    ]
    if not p_toks:
        return 0.0

    # Bidirectional acronym matching (e.g. "Large Language Models" <-> "LLMs")
    if len(p_toks) >= 2:
        initials = "".join(t[0].lower() for t in p_toks if t)
        if 2 <= len(initials) <= 6 and any(
            (t.lower().rstrip("s") if len(t) >= 3 else t.lower()) == initials
            for t in title_tokens
            if len(t) >= 2
        ):
            return 1.0
    elif len(p_toks) == 1 and _matches_contiguous_initials(p_toks[0], title_tokens):
        return 1.0

    p_stems = {_token_stem(t) for t in p_toks}
    hit_cnt = len(p_stems & title_stems)
    if hit_cnt == len(p_stems):
        return 0.85
    if len(p_stems) >= 2 and hit_cnt >= len(p_stems) / 2:
        return 0.45 * (hit_cnt / len(p_stems))
    return 0.0


def _facet_coverage_fraction(
    facet_tokens: list[str],
    title_low: str,
    title_tokens: list[str],
    title_stems: set[str],
) -> float:
    """Return fractional coverage in [0.0, 1.0] of *facet_tokens* by the candidate title."""
    if not facet_tokens:
        return 0.0
    phrase = " ".join(facet_tokens).lower()
    if phrase and phrase in title_low:
        return 1.0
    if len(facet_tokens) >= 2:
        initials = "".join(t[0].lower() for t in facet_tokens if t)
        if 2 <= len(initials) <= 6 and any(
            (t.lower().rstrip("s") if len(t) >= 3 else t.lower()) == initials
            for t in title_tokens
            if len(t) >= 2
        ):
            return 1.0

    matched = 0
    for ft in facet_tokens:
        if _token_stem(ft) in title_stems or _matches_contiguous_initials(ft, title_tokens):
            matched += 1
    if matched == 0:
        return 0.0
    if matched == len(facet_tokens):
        return 1.0
    return 0.50 + 0.50 * (matched / len(facet_tokens))


def _pillar_coverage_score(
    pillar_terms: list[str],
    title_low: str,
    title_tokens: list[str],
    title_stems: set[str],
) -> float:
    """Score how well a candidate title covers one conceptual pillar (where a pillar is a
    list of equivalent phrases/synonyms supplied by the LLM, or a fallback clause)."""
    best = 0.0
    for term in pillar_terms:
        toks = _extract_query_tokens(term)
        frac = max(
            _phrase_match_fraction(term, title_low, title_tokens, title_stems),
            _facet_coverage_fraction(toks, title_low, title_tokens, title_stems),
        )
        if frac > best:
            best = frac
    return best


def _heuristic_score_candidate(cand: dict[str, Any], context_profile: dict[str, Any]) -> tuple[float, str]:
    raw_title = str(cand.get("title") or "")
    title = raw_title.lower()
    title_tokens = [
        t for t in re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", raw_title)
        if t.lower() not in _FUNCTION_WORDS
    ]
    title_stems = {_token_stem(t) for t in title_tokens}

    raw_abstract = str(cand.get("abstract") or "").strip()
    abs_low = raw_abstract.lower()
    abs_tokens: list[str] = []
    abs_stems: set[str] = set()
    if raw_abstract:
        abs_tokens = [
            t for t in re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", raw_abstract)
            if t.lower() not in _FUNCTION_WORDS
        ]
        abs_stems = {_token_stem(t) for t in abs_tokens}

    key_concepts = [str(x) for x in (context_profile.get("key_concepts") or []) if x]
    subtopics = [str(x) for x in (context_profile.get("subtopics") or []) if x]
    syn_list = _flatten_synonyms(context_profile.get("synonyms"))
    core_problem = str(context_profile.get("core_problem") or "")
    raw_query = str(context_profile.get("raw_query") or "")

    matches = 0.0
    seen_phrase_stems: list[set[str]] = []
    for weight, phrases in ((2.0, key_concepts), (1.5, subtopics), (1.0, syn_list)):
        for ph in phrases:
            p_stems = {_token_stem(t) for t in _extract_query_tokens(ph)}
            if p_stems and any(p_stems <= prev for prev in seen_phrase_stems):
                continue
            title_frac = _phrase_match_fraction(ph, title, title_tokens, title_stems)
            abs_frac = (
                0.70 * _phrase_match_fraction(ph, abs_low, abs_tokens, abs_stems)
                if raw_abstract
                else 0.0
            )
            frac = max(title_frac, abs_frac)
            if frac > 0:
                matches += weight * frac
                if p_stems:
                    seen_phrase_stems.append(p_stems)

    core_stems = {_token_stem(w) for w in _extract_query_tokens(f"{raw_query} {core_problem}")}
    title_overlap = len(title_stems & core_stems)
    abs_only_overlap = len((abs_stems - title_stems) & core_stems) if abs_stems else 0
    matches += min(3.5, title_overlap * 0.85 + abs_only_overlap * 0.35)

    s_overlap = min(1.0, matches / 5.0)

    # Multi-pillar intersection gate: prefer LLM-extracted required_facets when available,
    # falling back to preposition-split clauses only when required_facets is absent.
    raw_pillars = context_profile.get("required_facets")
    pillars: list[list[str]] = []
    if isinstance(raw_pillars, list) and raw_pillars:
        pillars = _sanitize_required_facets(raw_pillars, [])
    else:
        facet_source = raw_query if raw_query.strip() else (core_problem if len(core_problem.split()) <= 8 else "")
        pillars = [[" ".join(cl)] for cl in _split_query_clauses(facet_source) if cl]

    facet_ratio = 1.0
    all_facets_present = True
    if len(pillars) >= 2:
        f_scores = []
        for p_terms in pillars:
            t_cov = _pillar_coverage_score(p_terms, title, title_tokens, title_stems)
            a_cov = (
                0.75 * _pillar_coverage_score(p_terms, abs_low, abs_tokens, abs_stems)
                if raw_abstract
                else 0.0
            )
            f_scores.append(max(t_cov, a_cov))
        all_facets_present = all(fs > 0.0 for fs in f_scores)
        if all_facets_present:
            prod = 1.0
            for fs in f_scores:
                prod *= fs
            facet_ratio = prod ** (1.0 / len(f_scores))
            s_overlap = min(1.0, s_overlap * 1.15) * facet_ratio
        else:
            facets_hit = sum(1 for fs in f_scores if fs > 0.0)
            facet_ratio = 0.5 * (facets_hit / len(pillars))
            s_overlap = s_overlap * (facet_ratio ** 1.4)

    survey_kws = (
        "survey", "review", "benchmark", "overview", "progress in",
        "advances in", "tutorial", "roadmap", "foundation", "foundations",
        "perspective", "introduction to",
    )
    empirical_kws = (
        "large-scale", "human study", "empirical study", "systematic study",
        "comparative study", "experimental observation",
    )
    is_survey = any(kw in title for kw in survey_kws)
    is_empirical = any(kw in title for kw in empirical_kws)
    raw_archetype = 1.0 if is_survey else (0.75 if is_empirical else 0.0)
    if (bool(raw_pillars) and len(pillars) >= 2 and not all_facets_present) or s_overlap <= 0.0:
        # Single-facet surveys (e.g. a pure ML survey on an explicit multi-facet query) do not get a survey boost
        s_survey = 0.0
    else:
        s_survey = raw_archetype * (0.25 + 0.75 * s_overlap)

    try:
        year = int(cand.get("year") or 0)
    except Exception:
        year = 0
    if year >= 2023:
        s_recency = 1.0
    elif year >= 2018:
        s_recency = 0.8
    elif year >= 2012:
        s_recency = 0.6
    elif year > 0:
        s_recency = 0.4
    else:
        s_recency = 0.5

    try:
        cites = int(cand.get("citation_count") or 0)
    except (ValueError, TypeError):
        cites = 0
    if cites >= 100:
        s_cites = 1.0
    elif cites >= 25:
        s_cites = 0.75
    elif cites >= 5:
        s_cites = 0.45
    elif cites >= 1:
        s_cites = 0.2
    else:
        s_cites = 0.0

    s_prov = 0.0
    if cand.get("arxiv_id"):
        s_prov += 0.4
    if cand.get("hit_count", 1) > 1 or cand.get("occurrence_count", 1) > 1:
        s_prov += 0.4
    s_prov += 0.6 * s_cites
    s_prov = min(1.0, s_prov)

    total_score = round(10.0 * (0.55 * s_overlap + 0.18 * s_survey + 0.12 * s_recency + 0.15 * s_prov), 2)
    reasoning = (
        f"Heuristic ranking: {matches:.1f} weighted concept matches, "
        f"facet_coverage={facet_ratio:.2f}, survey_boost={'yes' if is_survey and s_survey > 0 else 'no'}, "
        f"citations={cites}, year={year or 'unknown'}"
    )
    return total_score, reasoning


def evaluate_candidates(
    candidates: list[dict[str, Any]],
    context_profile: dict[str, Any],
    max_candidates_to_score: int = 12,
) -> list[dict[str, Any]]:
    if not candidates:
        return []

    scored_prelim = []
    for c in candidates:
        rec = dict(c)
        h_score, h_reason = _heuristic_score_candidate(rec, context_profile)
        rec["score"] = h_score
        rec["reasoning"] = h_reason
        rec["eval_method"] = "heuristic_fallback"
        scored_prelim.append(rec)

    scored_prelim.sort(
        key=lambda c: (
            float(c.get("score", 0.0)),
            1 if c.get("doi") else 0,
            1 if c.get("arxiv_id") else 0,
            int(c.get("year") or 0),
            c.get("title") or "",
        ),
        reverse=True,
    )

    shortlist = scored_prelim[:max_candidates_to_score]

    try:
        cand_lines = []
        cid_map: dict[str, dict[str, Any]] = {}
        index_map: dict[int, dict[str, Any]] = {}
        for i, c in enumerate(shortlist):
            cid = f"C{i+1}"
            cid_map[cid] = c
            cid_map[str(i + 1)] = c
            index_map[i] = c
            auth = ", ".join(c.get("authors", [])[:3]) or "Unknown"
            cite_part = f" | Citations: {c.get('citation_count')}" if c.get("citation_count") is not None else ""
            abs_snip = _clean_abstract_snippet(c.get("abstract"), max_chars=260)
            abs_part = f"\n     Abstract: {abs_snip}" if abs_snip else ""
            cand_lines.append(f"[{cid}] Title: {c.get('title')} | Year: {c.get('year')}{cite_part} | Authors: {auth}{abs_part}")

        subtopics_str = ", ".join(str(s) for s in (context_profile.get("subtopics") or []) if s)
        concepts_str = ", ".join(str(c) for c in (context_profile.get("key_concepts") or []) if c)

        user_prompt = DISCOVERY_EVAL_CANDIDATES_USER.format(
            core_problem=str(context_profile.get("core_problem") or ""),
            primary_domain=str(context_profile.get("primary_domain") or ""),
            subtopics=subtopics_str,
            key_concepts=concepts_str,
            seed_criteria=str(context_profile.get("seed_criteria") or ""),
            candidate_summaries="\n".join(cand_lines),
        )

        res = chat(
            messages=[
                {"role": "system", "content": DISCOVERY_EVAL_CANDIDATES_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            options={"num_ctx": 4096},
        )

        raw_json = _extract_json_text(res.content)
        data = json.loads(raw_json)
        if isinstance(data, list):
            has_zero_id = any(
                isinstance(it, dict) and str(it.get("id", "")).strip() == "0"
                for it in data
            )
            for item in data:
                if not isinstance(item, dict):
                    continue
                cid = item.get("id")
                idx = item.get("index")
                target = None
                if cid is not None:
                    norm_cid = re.sub(r"^C0*(\d+)$", r"C\1", str(cid).strip().strip("[]").upper())
                    if has_zero_id and norm_cid.isdigit():
                        target = index_map.get(int(norm_cid))
                    else:
                        target = cid_map.get(norm_cid)
                if target is None and idx is not None:
                    try:
                        target = index_map.get(int(idx))
                    except (ValueError, TypeError):
                        target = None

                if target is not None:
                    raw_score = item.get("score") if item.get("score") is not None else item.get("total_score")
                    if raw_score is not None:
                        try:
                            target["score"] = float(raw_score)
                        except (ValueError, TypeError):
                            pass
                    if item.get("reasoning"):
                        target["reasoning"] = str(item["reasoning"])
                    target["eval_method"] = "llm"

            # Prevent unscored heuristic items from outranking the LLM's explicit top picks
            llm_scored = [c for c in shortlist if c.get("eval_method") == "llm"]
            if 0 < len(llm_scored) < len(shortlist):
                max_llm = max(float(c.get("score", 0.0)) for c in llm_scored)
                for c in shortlist:
                    if c.get("eval_method") != "llm":
                        c["score"] = round(min(float(c.get("score", 0.0)) * 0.85, max(0.0, max_llm - 0.25)), 2)
                        c["reasoning"] = f"{c.get('reasoning', '')} (unscored by LLM; discounted heuristic)"

            shortlist.sort(
                key=lambda c: (
                    float(c.get("score", 0.0)),
                    1 if c.get("doi") else 0,
                    1 if c.get("arxiv_id") else 0,
                    int(c.get("year") or 0),
                    c.get("title") or "",
                ),
                reverse=True,
            )
            return shortlist
    except Exception as exc:
        logger.warning("LLM candidate evaluation failed (%s); using heuristic fallback.", exc)

    return shortlist


def download_seeds_cascade(
    ranked_candidates: list[dict[str, Any]],
    top_k: int = 1,
    force: bool = False,
) -> list[tuple[dict[str, Any], str, str]]:
    """Download up to *top_k* distinct, valid open-access seed PDFs in ranked order.

    For each candidate, tries its primary ``pdf_url``, any alternate URLs accumulated
    in ``all_pdf_urls``, and a direct ``arxiv.org/pdf/<id>.pdf`` fallback before
    cascading to the next candidate.
    """
    target_k = max(1, int(top_k or 1))
    os.makedirs(RAW_DIR, exist_ok=True)
    paper_index = PaperIndex.load(PAPER_INDEX_PATH)

    downloaded: list[tuple[dict[str, Any], str, str]] = []
    seen_keys: set[str] = set()
    seen_dests: set[str] = set()
    seen_titles: set[str] = set()

    for rank_idx, cand in enumerate(ranked_candidates, 1):
        if len(downloaded) >= target_k:
            break

        key = source_key(cand)
        if not key or key in seen_keys:
            continue

        folded_title = _fold_title(cand.get("title") or "")
        if folded_title and len(folded_title) >= 12 and folded_title in seen_titles:
            continue

        dest = os.path.join(RAW_DIR, filename_for(key))
        abs_dest = os.path.abspath(dest)
        if abs_dest in seen_dests:
            continue

        def _record_success(status: str) -> None:
            cand["download_status"] = status
            seen_keys.add(key)
            seen_dests.add(abs_dest)
            if folded_title:
                seen_titles.add(folded_title)
            downloaded.append((cand, key, dest))

        if not force:
            hit = paper_index.find_by_ids(doi=cand.get("doi"), arxiv_id=cand.get("arxiv_id"))
            if hit and os.path.isfile(hit.path):
                logger.info("Candidate #%d [%s] already in corpus: %s", rank_idx, key, hit.path)
                if not os.path.exists(dest) and os.path.abspath(hit.path) != abs_dest:
                    _atomic_copyfile(hit.path, dest)
                _record_success("in_corpus")
                continue

        if os.path.exists(dest) and not force:
            try:
                with open(dest, "rb") as f:
                    if _is_pdf(f.read(5)):
                        logger.info("Candidate #%d [%s] already cached on disk.", rank_idx, key)
                        _record_success("cached")
                        continue
            except OSError:
                pass

        # Assemble unique candidate URLs to try (primary -> alternates -> direct arXiv)
        urls_to_try: list[str] = []
        for u in [cand.get("pdf_url"), *(cand.get("all_pdf_urls") or [])]:
            if isinstance(u, str) and u.strip() and u.strip() not in urls_to_try:
                urls_to_try.append(u.strip())
        if cand.get("arxiv_id"):
            arxiv_fallback = f"https://arxiv.org/pdf/{cand['arxiv_id']}.pdf"
            if arxiv_fallback not in urls_to_try:
                urls_to_try.append(arxiv_fallback)

        if not urls_to_try:
            continue

        ok = False
        reason = "no_pdf_url"
        for idx_u, url in enumerate(urls_to_try):
            if idx_u == 0:
                logger.info("Attempting download of candidate #%d [%s]: %s", rank_idx, key, url)
            else:
                logger.info("Retrying candidate [%s] via alternate link: %s", key, url)
            ok, reason = download_pdf(url, dest)
            if ok:
                cand["pdf_url"] = url
                break

        if ok:
            logger.info("Successfully downloaded seed candidate #%d: [%s]", rank_idx, key)
            _record_success("downloaded")
            continue

        cand["download_status"] = f"failed: {reason}"
        logger.warning("Candidate #%d [%s] download failed (%s). Cascading...", rank_idx, key, reason)
        try:
            cand_lbl = pipeline_status.short_text(cand.get("title") or key, 45)
            pipeline_status.add_event(
                f"⚠️ Candidate #{rank_idx} ({cand_lbl}) download failed ({pipeline_status.short_text(reason, 40)}); trying next candidate…"
            )
        except Exception:
            pass

    if not downloaded:
        logger.error("Exhausted all %d candidates without a successful PDF download.", len(ranked_candidates))
    return downloaded


def download_seed_cascade(
    ranked_candidates: list[dict[str, Any]],
    force: bool = False,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    results = download_seeds_cascade(ranked_candidates, top_k=1, force=force)
    if results:
        return results[0]
    return None, None, None


def find_and_fetch_seed(query, force=False, limit=SEARCH_LIMIT, on_progress=None):
    """Adaptive literature discovery ladder: formulate context, iterative search,
    evaluate candidates, and download in cascade until a PDF validates.

    Returns (candidate, key, dest_path) or (None, None, None).
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return None, None, None

    os.makedirs(RAW_DIR, exist_ok=True)
    context_profile = formulate_context(clean_query)
    candidates, search_trace = iterative_search(context_profile, providers=SEARCH_PROVIDERS, limit=limit)
    oa_candidates = filter_open_access(candidates)
    if not oa_candidates:
        logger.warning("No candidate papers in pool possess an open-access PDF link.")
        try:
            pipeline_status.add_event("⚠️ No open-access PDF links found among search candidates.")
        except Exception:
            pass
        return None, None, None

    try:
        pipeline_status.update_progress(
            substage="Ranking open-access candidates",
            detail=f"Scoring {pipeline_status.pluralize(len(oa_candidates), 'open-access candidate')} for relevance…",
        )
    except Exception:
        pass
    ranked = evaluate_candidates(oa_candidates, context_profile)
    cand, key, dest = download_seed_cascade(ranked, force=force)
    return cand, key, dest


# ─── Manifest ────────────────────────────────────────────────────────────────


def _load_seeds():
    if not os.path.exists(SEED_PAPERS_PATH):
        return {}
    try:
        with open(SEED_PAPERS_PATH, "r") as f:
            return json.load(f)
    except json.JSONDecodeError:
        logger.warning("%s is unreadable; starting fresh.", SEED_PAPERS_PATH)
        return {}


def _save_seeds(seeds):
    """Atomic locked read-merge-write so concurrent pipelines never clobber sibling seeds."""
    with _file_lock(_seed_papers_lock_path()):
        existing = _load_seeds()
        if isinstance(existing, dict) and isinstance(seeds, dict):
            merged = dict(existing)
            merged.update(seeds)
        else:
            merged = seeds
        atomic_write_json(SEED_PAPERS_PATH, merged, ensure_ascii=False)


def get_seed(query):
    """Return Agent 0's manifest record for *query* (key, title, path, …) or None."""
    return _load_seeds().get(query)


def get_seed_by_path(path):
    """Return (record, query) for a seed record with matching path, or (None, None).
    Iterates in reverse so that the most recent record for a path is returned."""
    if not path:
        return None, None
    norm = os.path.abspath(path)
    for q, rec in reversed(list(_load_seeds().items())):
        p = rec.get("path")
        if p and os.path.abspath(p) == norm:
            return rec, q
    return None, None


# ─── Direct-URL fallback ─────────────────────────────────────────────────────

_ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?|[a-z-]+/[0-9]{7})")


def _from_arxiv_url(url):
    """(pdf_url, arxiv_id) for an arxiv.org link, else (url, None)."""
    m = _ARXIV_RE.search(url or "")
    if not m:
        return url, None
    arxiv_id = m.group(1)
    return f"https://arxiv.org/pdf/{arxiv_id}", arxiv_id


def _download_and_record(query, key, pdf_url, seeds, force, arxiv_id=None, source="manual-url"):
    """Download *pdf_url* into RAW_DIR, write the seed manifest, return the path."""
    os.makedirs(RAW_DIR, exist_ok=True)
    dest = os.path.join(RAW_DIR, filename_for(key))

    paper_index = PaperIndex.load(PAPER_INDEX_PATH)
    doi = key[4:] if key.startswith("doi:") else None
    hit = (
        paper_index.find_by_ids(doi=doi, arxiv_id=arxiv_id)
        if (not force and (doi or arxiv_id))
        else None
    )

    if hit and os.path.isfile(hit.path):
        logger.info("PDF already in corpus: %s", hit.path)
        if not os.path.exists(dest) and os.path.abspath(hit.path) != os.path.abspath(dest):
            _atomic_copyfile(hit.path, dest)
        record_path = dest
    elif os.path.exists(dest) and not force:
        logger.info("PDF already on disk: %s", os.path.basename(dest))
        record_path = dest
    else:
        ok, reason = download_pdf(pdf_url, dest)
        if not ok:
            logger.error("Could not download %s: %s", pdf_url, reason)
            return None
        logger.info("Saved -> %s", os.path.basename(dest))
        record_path = dest

    entry = SeedPaper(
        key=key,
        url=pdf_url,
        path=record_path,
        fetched_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        arxiv_id=arxiv_id,
        source=source,
    ).to_dict()
    if isinstance(seeds, dict):
        seeds[query] = entry
    _save_seeds({query: entry})
    return record_path


def discover_from_url(query, url, force=False):
    """Seed from a PDF link the user supplied — the fallback when the search
    turns up nothing open-access. arXiv abstract links are rewritten to the PDF.

    Returns the local PDF path, or None if the download failed.
    """
    seeds = _load_seeds()
    prior = seeds.get(query)
    if prior and not force and os.path.exists(prior.get("path", "")):
        logger.info("Already seeded for this query: %s", prior["path"])
        return prior["path"]

    pdf_url, arxiv_id = _from_arxiv_url(url.strip())
    key = f"arxiv:{arxiv_id}" if arxiv_id else (source_key({"url": pdf_url}) or "url:manual")
    logger.info("Seeding from supplied link [%s]: %s", key, pdf_url)
    return _download_and_record(
        query, key, pdf_url, seeds, force, arxiv_id=arxiv_id, source="manual-url"
    )


# ─── Direct-file fallback ────────────────────────────────────────────────────
# Note: _DOI_RE, _ARXIV_RE_BYTES, _PDF_TITLE_RE, _XMP_TITLE_RE, _XMP_TITLE_FALLBACK_RE,
# _XMP_DOI_RE, _HEADER_JUNK_RE, _TITLE_ID_RE, _TITLE_FILE_RE, _CJK_RE,
# _TITLE_BANNER_WORDS, _decode_pdf_title, _clean_title, _clean_doi, _is_pdf_content,
# and _inspect_pdf are imported from research_assistant.shared.pdf_metadata and
# re-exported at module level above for backward compatibility.


def discover_from_file(
    query: str = "",
    file_input: str | bytes | os.PathLike = "",
    filename: str | None = None,
    force: bool = False,
) -> str | None:
    """Seed directly from an uploaded or local PDF file.

    Validates that the file is a PDF, extracts or infers metadata (title, DOI, arXiv ID),
    computes a deterministic key, copies/writes it to RAW_DIR, and records the seed paper.
    If *query* is empty, the paper's title or cleaned filename is used as the query.

    Returns the local path in RAW_DIR, or None if the file is invalid or cannot be read.
    """
    os.makedirs(RAW_DIR, exist_ok=True)

    if isinstance(file_input, (str, os.PathLike)):
        file_path = str(file_input)
        if not os.path.exists(file_path):
            base_candidate = os.path.basename(file_path)
            for sub in ("", "processed", "failed"):
                alt = os.path.join(RAW_DIR, sub, base_candidate) if sub else os.path.join(RAW_DIR, base_candidate)
                if os.path.isfile(alt):
                    file_path = alt
                    break
        if not os.path.exists(file_path):
            logger.error("Seed file does not exist: %s", file_path)
            return None
        filename = filename or os.path.basename(file_path)
        try:
            with open(file_path, "rb") as f:
                content = f.read()
        except OSError as exc:
            logger.error("Could not read seed file %s: %s", file_path, exc)
            return None
    elif hasattr(file_input, "read"):
        filename = filename or getattr(file_input, "name", "uploaded_paper.pdf")
        content = file_input.read()
        file_path = None
    elif isinstance(file_input, (bytes, bytearray)):
        content = bytes(file_input)
        filename = filename or "uploaded_paper.pdf"
        file_path = None
    else:
        logger.error("Unsupported file input type: %s", type(file_input))
        return None

    if not filename.lower().endswith(".pdf"):
        filename += ".pdf"

    if not _is_pdf_content(content[:1024]):
        logger.error("File is not a valid PDF (header does not contain %%PDF-): %s", filename)
        return None

    stem = os.path.splitext(os.path.basename(filename))[0]
    clean_stem = re.sub(r"[_\-]+", " ", stem).strip()
    title, doi, arxiv_id = _inspect_pdf(file_path or "", raw_bytes=content)

    if arxiv_id:
        key = f"arxiv:{arxiv_id}"
    elif doi:
        key = f"doi:{normalise_doi(doi) or doi.lower()}"
    else:
        digest = hashlib.sha1(content).hexdigest()[:16]
        key = f"file:{digest}"

    dest = os.path.join(RAW_DIR, filename_for(key))

    if os.path.exists(dest) and not force:
        logger.info("PDF already on disk in RAW_DIR: %s", os.path.basename(dest))
    else:
        dest_dir = os.path.dirname(os.path.abspath(dest)) or "."
        os.makedirs(dest_dir, exist_ok=True)
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(
                dir=dest_dir,
                prefix=f".{os.path.basename(dest)}.",
                suffix=".part",
            )
            with os.fdopen(fd, "wb") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, dest)
        except OSError as exc:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            logger.error("Failed writing seed PDF to %s: %s", dest, exc)
            return None
        logger.info("Saved seed PDF -> %s", os.path.basename(dest))

    supplied_query = (query or "").strip()
    effective_query = supplied_query or title or clean_stem or "Uploaded seed paper"

    entry = SeedPaper(
        key=key,
        path=dest,
        fetched_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        source="upload",
        title=title or clean_stem,
        doi=doi,
        arxiv_id=arxiv_id,
    ).to_dict()

    with _file_lock(_seed_papers_lock_path()):
        seeds = _load_seeds()
        if not supplied_query:
            clash = seeds.get(effective_query) if isinstance(seeds, dict) else None
            if isinstance(clash, dict) and clash.get("key") != key:
                effective_query = f"{effective_query} [{key}]"
        _save_seeds({effective_query: entry})

    return dest


# ─── Entry point ─────────────────────────────────────────────────────────────


def _discover_core(
    query: str,
    force: bool = False,
    on_progress: Optional[Callable[[str, float, str], None]] = None,
    top_k: int | None = None,
) -> list[str]:
    clean_query = (query or "").strip()
    if not clean_query:
        return []

    target_k = max(1, int(top_k if top_k is not None else SEED_TOP_K))

    seeds = _load_seeds()
    prior = seeds.get(clean_query)
    if prior and not force and os.path.exists(prior.get("path", "")):
        cached_paths = [prior["path"]]
        for extra in prior.get("additional_seeds") or []:
            ep = (extra or {}).get("path") if isinstance(extra, dict) else None
            if ep and os.path.exists(ep) and ep not in cached_paths:
                cached_paths.append(ep)
        if len(cached_paths) >= target_k:
            logger.info("Already seeded for this query: %s", prior["path"])
            return cached_paths[:target_k]

    logger.info("Searching for: %s", clean_query)
    try:
        pipeline_status.update_progress(
            substage="Starting literature discovery",
            detail="Searching arXiv, OpenAlex, and Semantic Scholar…",
            current_item_name=pipeline_status.short_text(clean_query, 60),
        )
    except Exception:
        pass
    if on_progress:
        try:
            on_progress("init", 0.05, "Initiating discovery...")
        except Exception:
            pass

    os.makedirs(RAW_DIR, exist_ok=True)
    context_profile = formulate_context(clean_query)
    if on_progress:
        try:
            on_progress("context", 0.25, f"Context formulated: {context_profile.get('primary_domain')}")
        except Exception:
            pass

    candidates, search_trace = iterative_search(context_profile, providers=SEARCH_PROVIDERS, limit=SEARCH_LIMIT)
    if on_progress:
        try:
            on_progress("search", 0.60, f"Search completed: {len(candidates)} candidates")
        except Exception:
            pass

    oa_candidates = filter_open_access(candidates)
    if not oa_candidates:
        logger.error("No downloadable open-access PDF for query: %s", clean_query)
        try:
            pipeline_status.add_event("⚠️ No open-access PDF links found among search candidates.")
        except Exception:
            pass
        return []

    try:
        pipeline_status.update_progress(
            substage="Ranking open-access candidates",
            detail=f"Scoring {pipeline_status.pluralize(len(oa_candidates), 'open-access candidate')} for relevance…",
        )
    except Exception:
        pass
    ranked = evaluate_candidates(oa_candidates, context_profile)
    if on_progress:
        try:
            on_progress("evaluation", 0.80, f"Scored {len(ranked)} candidates")
        except Exception:
            pass

    if target_k == 1:
        cand, key, dest = download_seed_cascade(ranked, force=force)
        downloaded_seeds = [(cand, key, dest)] if dest else []
    else:
        downloaded_seeds = download_seeds_cascade(ranked, top_k=target_k, force=force)

    if not downloaded_seeds:
        logger.error("No downloadable open-access PDF for query: %s", clean_query)
        return []

    now_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cand, key, dest = downloaded_seeds[0]
    seed_entry = SeedPaper(
        key=key,
        path=dest,
        fetched_at=now_ts,
        source="search",
        title=cand.get("title"),
        url=cand.get("pdf_url"),
        doi=cand.get("doi"),
        arxiv_id=cand.get("arxiv_id"),
    ).to_dict()
    if len(downloaded_seeds) > 1:
        seed_entry["additional_seeds"] = [
            SeedPaper(
                key=s_key,
                path=s_dest,
                fetched_at=now_ts,
                source="search",
                title=s_cand.get("title"),
                url=s_cand.get("pdf_url"),
                doi=s_cand.get("doi"),
                arxiv_id=s_cand.get("arxiv_id"),
            ).to_dict()
            for s_cand, s_key, s_dest in downloaded_seeds[1:]
        ]
    seeds[clean_query] = seed_entry
    _save_seeds({clean_query: seed_entry})

    selected_seed_records = [
        {
            "key": s_key,
            "title": s_cand.get("title"),
            "path": s_dest,
            "score": s_cand.get("score"),
            "reasoning": s_cand.get("reasoning"),
        }
        for s_cand, s_key, s_dest in downloaded_seeds
    ]

    # Persist decoupled discovery trace
    trace_record = {
        "query": clean_query,
        "timestamp": now_ts,
        "context_profile": context_profile,
        "search_trace": search_trace,
        "ranked_candidates": [
            {
                "rank": idx + 1,
                "title": c.get("title"),
                "doi": c.get("doi"),
                "arxiv_id": c.get("arxiv_id"),
                "score": c.get("score"),
                "reasoning": c.get("reasoning"),
                "eval_method": c.get("eval_method"),
            }
            for idx, c in enumerate(ranked)
        ],
        "selected_seed": selected_seed_records[0],
        "selected_seeds": selected_seed_records,
    }
    _save_discovery_trace(clean_query, trace_record)

    try:
        score_val = cand.get("score", 0.0)
        extra_note = f" (+{len(downloaded_seeds) - 1} more)" if len(downloaded_seeds) > 1 else ""
        sel_title = pipeline_status.short_text(cand.get("title") or key, 52)
        pipeline_status.add_event(
            f"🏆 Selected seed paper: “{sel_title}” (relevance score: {score_val}){extra_note}"
        )
    except Exception:
        pass

    if on_progress:
        try:
            on_progress("done", 1.0, f"Selected seed: {cand.get('title', key)}")
        except Exception:
            pass

    return [s_dest for _, _, s_dest in downloaded_seeds]


def discover(query, force=False, on_progress=None, top_k=None):
    """Find the top relevant open-access paper(s) for *query* and pull them to RAW_DIR.

    Returns the primary (#1) local PDF path, or None when nothing usable was found.
    When *top_k* > 1 (or ``CITATION_SEED_TOP_K`` > 1), additional top-ranked seeds are
    also downloaded into RAW_DIR and recorded under ``additional_seeds`` / ``selected_seeds``.
    """
    paths = _discover_core(query, force=force, on_progress=on_progress, top_k=top_k)
    return paths[0] if paths else None


def discover_seeds(query, top_k=3, force=False, on_progress=None) -> list[str]:
    """Multi-seed discovery: download up to *top_k* top-ranked open-access PDFs to RAW_DIR."""
    return _discover_core(query, force=force, on_progress=on_progress, top_k=max(1, int(top_k or 1)))


def main():
    parser = argparse.ArgumentParser(description="Agent 0 — Seed paper discoverer")
    parser.add_argument("--query", default="", help="Research idea to seed from.")
    parser.add_argument(
        "--url",
        help="Seed directly from this PDF / arXiv link instead of searching.",
    )
    parser.add_argument(
        "--file",
        help="Seed directly from a local PDF file instead of searching.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-search and re-download even if this query was already seeded.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of top-ranked open-access seed papers to download (default: SEED_TOP_K).",
    )
    args = parser.parse_args()

    if args.file:
        path = discover_from_file(args.query, args.file, force=args.force)
        paths = [path] if path else []
    elif args.url:
        path = discover_from_url(args.query, args.url, force=args.force)
        paths = [path] if path else []
    else:
        if not args.query:
            parser.error("Must provide --query, --file, or --url")
        paths = _discover_core(args.query, force=args.force, top_k=args.top_k)
    if not paths:
        raise SystemExit(1)
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
