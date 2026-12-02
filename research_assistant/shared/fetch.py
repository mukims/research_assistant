"""
Shared PDF download helper.

The stream-to-disk-with-validation logic that Agent 0 (seed discovery) and
Agent 2 (reference fetching) both need. Kept in one place so the "the server
returned an HTML error page with HTTP 200" guard behaves identically for both
callers — a PDF that silently isn't a PDF is the single most common failure in
this pipeline.
"""

import os
import re
import tempfile
import urllib.parse

import requests

from research_assistant import config
from research_assistant.config import USER_AGENT
from research_assistant.shared.log import get_logger

logger = get_logger("fetch")

# Crossref, arXiv, Unpaywall and Semantic Scholar all ask for identifying
# contact details. Being polite gets you the faster rate-limit pool rather
# than the shared one.
HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
}

_PMC_URL_RE = re.compile(r"\b(PMC\d{4,})\b", re.IGNORECASE)
_OPENREVIEW_FORUM_RE = re.compile(r"https?://openreview\.net/forum\?id=([A-Za-z0-9_\-]+)", re.IGNORECASE)
_ACLANTHOLOGY_RE = re.compile(r"^https?://aclanthology\.org/([A-Za-z0-9.\-_]+)/?$", re.IGNORECASE)
_BIORXIV_MEDRXIV_RE = re.compile(
    r"^(https?://(?:www\.)?(?:bio|med)rxiv\.org/content/10\.1101/[0-9.\-v]+)(?:v\d+)?(?:\.abstract|\.full)?/?$",
    re.IGNORECASE,
)
_OPENALEX_WORK_URL_RE = re.compile(
    r"^https?://(?:api\.)?openalex\.org/(?:works/)?(W\d+)/?$",
    re.IGNORECASE,
)
_API_KEY_PARAM_RE = re.compile(r"([?&]api_key=)[^&\s\"']+", re.IGNORECASE)


def redact_api_key(text: str | None) -> str:
    """Strip any ``api_key=...`` query value from *text* before logging or persisting."""
    if not text:
        return ""
    return _API_KEY_PARAM_RE.sub(r"\1REDACTED", str(text))


def _active_openalex_api_key() -> str | None:
    key = getattr(config, "OPENALEX_API_KEY", None)
    if key:
        return key
    import sys

    for mod_name in (
        "research_assistant.agents.agent2_fetcher",
        "research_assistant.agents.agent0_discoverer",
        "research_assistant.shared.academic_apis",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            k = getattr(mod, "OPENALEX_API_KEY", None)
            if k:
                return k
    return None


def _is_openalex_content_url(url: str) -> bool:
    base = getattr(config, "OPENALEX_CONTENT_URL", "https://content.openalex.org").rstrip("/").lower()
    return url.lower().startswith(base + "/")


def _attach_openalex_api_key(url: str, api_key: str | None) -> str:
    if not api_key or "api_key=" in url.lower():
        return url
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}{urllib.parse.urlencode({'api_key': api_key})}"


def candidate_pdf_urls(url: str | None) -> list[str]:
    """Expand a landing-page or repository URL into ordered direct-PDF candidate URLs."""
    if not url or not str(url).strip():
        return []
    u = str(url).strip()
    out: list[str] = []

    def _add(cand: str):
        if cand and cand not in out:
            out.append(cand)

    from research_assistant.shared.source_key import extract_arxiv_from_text

    arxiv_id = extract_arxiv_from_text(u)
    if arxiv_id and ("arxiv.org" in u.lower() or "10.48550/arxiv." in u.lower()):
        _add(f"https://arxiv.org/pdf/{arxiv_id}.pdf")

    m_or = _OPENREVIEW_FORUM_RE.search(u)
    if m_or:
        _add(f"https://openreview.net/pdf?id={m_or.group(1)}")

    m_acl = _ACLANTHOLOGY_RE.match(u)
    if m_acl and not u.lower().endswith(".pdf"):
        _add(f"https://aclanthology.org/{m_acl.group(1)}.pdf")

    m_bio = _BIORXIV_MEDRXIV_RE.match(u)
    if m_bio:
        base_bio = m_bio.group(1).rstrip("/")
        _add(f"{base_bio}.full.pdf")

    m_pmc = _PMC_URL_RE.search(u)
    if m_pmc and ("ncbi.nlm.nih.gov/pmc" in u.lower() or "pmc.ncbi.nlm.nih.gov" in u.lower() or "europepmc.org" in u.lower()):
        pmcid = m_pmc.group(1).upper()
        _add(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextPdf")

    m_oa_work = _OPENALEX_WORK_URL_RE.match(u)
    if m_oa_work and _active_openalex_api_key():
        content_base = getattr(config, "OPENALEX_CONTENT_URL", "https://content.openalex.org").rstrip("/")
        _add(f"{content_base}/works/{m_oa_work.group(1).upper()}.pdf")

    _add(u)
    return out


def filename_for(key: str) -> str:
    """Stable, filesystem-safe filename derived from a source key."""
    return re.sub(r"[^a-zA-Z0-9._-]", "_", key)[:120] + ".pdf"


def _is_pdf(first_bytes: bytes) -> bool:
    """Servers frequently return an HTML error page with status 200."""
    return first_bytes[:5] == b"%PDF-"


def is_saved_pdf(path: str) -> bool:
    """True when *path* is a file that starts like a PDF.

    How the fetcher recognises a paper an earlier run already saved: the file sits
    at the path the paper's key names, so only its first bytes are checked. An HTML
    error page saved under a .pdf name, or an empty file, is not a paper. Anything
    unreadable counts as not saved, so the fetcher downloads it again.
    """
    try:
        with open(path, "rb") as fh:
            return _is_pdf(fh.read(5))
    except OSError:
        return False


def _expected_length(headers) -> int | None:
    """Content-Length, when it can be trusted as the decoded body's size.

    A transfer-encoded or content-encoded response reports the size of the
    encoded stream while iter_content yields decoded bytes, so the two are not
    comparable and the check is skipped rather than guessed at.
    """
    if headers.get("Content-Encoding") or headers.get("Transfer-Encoding"):
        return None
    try:
        return int(headers.get("Content-Length"))
    except (TypeError, ValueError):
        return None


def _discard(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def download_pdf(url: str, dest_path: str) -> tuple[bool, str | None]:
    """Stream a PDF to *dest_path*, refusing anything that isn't actually a PDF.

    Returns ``(ok, reason)``. On success ``reason`` is ``None``; on failure
    ``dest_path`` is left untouched (the download goes to a ``.part`` file that
    is only renamed into place once the whole body is written, and is removed
    when it is not).

    Two things can arrive that are not a usable PDF. A server can send an HTML
    error page with HTTP 200 — caught by the magic-byte check. Or the body can
    start correctly and stop early: iter_content ends without raising when a
    connection drops mid-stream, so a short read used to be renamed into place
    and reported as a success, surfacing much later as a paper that extracts
    badly. Comparing the bytes written against Content-Length catches that.

    Network errors are caught and returned as a failure reason rather than
    raised, so a caller trying several sources in turn moves on to the next one
    instead of aborting the whole fetch.
    """
    dest_dir = os.path.dirname(dest_path) or "."
    os.makedirs(dest_dir, exist_ok=True)

    request_url = url
    req_timeout = 30
    if _is_openalex_content_url(url):
        oa_key = _active_openalex_api_key()
        if not oa_key and "api_key=" not in url.lower():
            return False, "OpenAlex content server requires OPENALEX_API_KEY"
        request_url = _attach_openalex_api_key(url, oa_key)
        req_timeout = 60

    tmp_path = None
    try:
        with requests.get(request_url, headers=HEADERS, stream=True, timeout=req_timeout) as res:
            if res.status_code != 200:
                if res.status_code == 429 and _is_openalex_content_url(url):
                    try:
                        body_txt = (res.text or "")[:300]
                    except Exception:
                        body_txt = ""
                    if "plan upgrade required" in body_txt.lower():
                        return False, "HTTP 429 (OpenAlex plan upgrade required)"
                return False, f"HTTP {res.status_code}"

            chunks = res.iter_content(chunk_size=8192)
            # Buffer up to 5 bytes across initial packets before checking the PDF magic header
            head_chunks: list[bytes] = []
            head_len = 0
            while head_len < 5:
                try:
                    piece = next(chunks)
                except StopIteration:
                    break
                if piece:
                    head_chunks.append(piece)
                    head_len += len(piece)

            if head_len == 0:
                return False, "empty response"

            first = b"".join(head_chunks)
            if not _is_pdf(first):
                ctype = res.headers.get("Content-Type", "unknown")
                return False, f"not a PDF (content-type {ctype})"

            fd, tmp_path = tempfile.mkstemp(
                dir=dest_dir,
                prefix=f".{os.path.basename(dest_path)}.",
                suffix=".part",
            )
            written = 0
            with os.fdopen(fd, "wb") as fh:
                fh.write(first)
                written += len(first)
                for chunk in chunks:
                    if chunk:
                        fh.write(chunk)
                        written += len(chunk)

            expected = _expected_length(res.headers)
            if expected is not None and written < expected:
                _discard(tmp_path)
                return False, (
                    f"incomplete download ({written} of {expected} bytes)"
                )
    except requests.RequestException as exc:
        if tmp_path:
            _discard(tmp_path)
        return False, f"download error: {redact_api_key(str(exc))}"
    except BaseException:
        if tmp_path:
            _discard(tmp_path)
        raise

    os.replace(tmp_path, dest_path)
    return True, None
