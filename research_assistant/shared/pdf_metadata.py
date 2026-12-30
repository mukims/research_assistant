"""PDF metadata inspection and extraction utilities.

Extracts titles, DOIs, arXiv IDs, and validates PDF file contents
without requiring any agent-specific or retrieval dependencies.
"""

from __future__ import annotations

import functools
import os
import re

from research_assistant.shared.source_key import normalise_doi

# ─── Direct-file inspection regexes ──────────────────────────────────────────

_DOI_RE = re.compile(
    rb"(?i)(?:doi[:\s/]|https?://doi\.org/|doi\.org\\/)(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)"
)
_ARXIV_RE_BYTES = re.compile(rb"(?i)arxiv[:\s/]+([0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?)")
_PDF_TITLE_RE = re.compile(rb"/Title\s*(?:\((.*?)\)|<([0-9a-fA-F]+)>)", re.DOTALL)
_XMP_TITLE_RE = re.compile(
    rb"<dc:title>[\s\S]*?<rdf:li[^>]*>([\s\S]*?)</rdf:li>", re.IGNORECASE
)
_XMP_TITLE_FALLBACK_RE = re.compile(rb"<dc:title>([\s\S]*?)</dc:title>", re.IGNORECASE)
_XMP_DOI_RE = re.compile(
    rb"<(?:prism:doi|dc:identifier)>\s*(?:doi:)?\s*(10\.\d{4,9}/[^<\s]+)\s*</",
    re.IGNORECASE,
)

_HEADER_JUNK_RE = re.compile(
    r"(?i)^(?:arxiv[:\s/]|https?://|doi[:\s/]|10\.\d{4,9}/|"
    r"journal of|physical review|nature\b|science\b|proceedings of|"
    r"ieee\b|springer|elsevier|volume\b|vol\.\b|issue\b|no\.\b|pp\.\b|pages\b|"
    r"published|accepted|received|issn\b|typeset|draft version)",
)

# What a title field holds when it is not a title (_clean_title). Narrower than
# _HEADER_JUNK_RE on purpose: "Nature of the ..." and "Science and ..." are titles.
_TITLE_ID_RE = re.compile(r"(?i)^(?:arxiv[:\s/]|https?://|doi[:\s/]|10\.\d{4,9}/)")
_TITLE_FILE_RE = re.compile(
    r"(?i)^microsoft (?:word|powerpoint|excel)\b|\.(?:docx?|tex|rtf|indd|odt)$"
)
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")  # no spaces between words
_TITLE_BANNER_WORDS = frozenset({
    "paper", "article", "letter", "letters", "research", "original", "open", "access",
    "preprint", "press", "under", "review", "accepted", "manuscript", "version", "draft",
    "submitted", "published", "proof",
})


def _decode_pdf_title(raw_str: bytes | str) -> str | None:
    """Decode PDF title string from literal bytes/str or hex string."""
    if isinstance(raw_str, str):
        raw_str = raw_str.encode("utf-8", "ignore")
    if not raw_str:
        return None
    if raw_str.startswith(b"\xfe\xff"):
        try:
            return raw_str.decode("utf-16-be").strip()
        except Exception:
            pass
    elif raw_str.startswith(b"\xff\xfe"):
        try:
            return raw_str.decode("utf-16-le").strip()
        except Exception:
            pass
    decoded = (
        raw_str.replace(b"\\(", b"(")
        .replace(b"\\)", b")")
        .replace(b"\\\\", b"\\")
        .replace(b"\\r", b" ")
        .replace(b"\\n", b" ")
        .replace(b"\\t", b" ")
    )
    try:
        text = decoded.decode("utf-8", "ignore").strip()
    except Exception:
        text = decoded.decode("latin-1", "ignore").strip()
    return re.sub(r"\s+", " ", text) if text else None


def _clean_title(title: str | None) -> str | None:
    if not title:
        return None
    t = title.strip()
    t = (
        t.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
    )
    t = re.sub(r"\s+", " ", t).strip()
    words = re.findall(r"[^\W\d_]{3,}", t)
    if (
        len(t) > 3
        and t.lower() not in ("untitled", "default", "none", "nan", "untitled document")
        and not _TITLE_ID_RE.match(t)
        and not _TITLE_FILE_RE.search(t)
        and (len(words) >= 2 or len(_CJK_RE.findall(t)) >= 4)
        and not (words and all(w.lower() in _TITLE_BANNER_WORDS for w in words))
    ):
        return t
    return None


def _clean_doi(raw_doi: str | None) -> str | None:
    if not raw_doi:
        return None
    d = raw_doi.strip().rstrip(".,;)>]").strip()
    m = re.search(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", d)
    if m:
        d = m.group(0).rstrip(".,;)>]")
        return normalise_doi(d) or d.lower()
    return None


def _is_pdf_content(first_chunk: bytes) -> bool:
    """PDF header (%PDF-) anywhere in first 1024 bytes per ISO 32000-1 §7.5.2."""
    return b"%PDF-" in first_chunk[:1024]


def _inspect_pdf(
    file_path: str, raw_bytes: bytes | None = None
) -> tuple[str | None, str | None, str | None]:
    """Extract (title, doi, arxiv_id) from PDF metadata or text if available."""
    title, doi, arxiv_id = None, None, None

    # 1. Try PyMuPDF if installed
    doc = None
    try:
        import fitz

        if file_path and os.path.exists(file_path):
            doc = fitz.open(file_path)
        elif raw_bytes:
            doc = fitz.open(stream=raw_bytes, filetype="pdf")

        if doc:
            meta = doc.metadata or {}
            t = _clean_title(meta.get("title"))
            if t:
                title = t

            for page_num in range(min(2, len(doc))):
                text = doc[page_num].get_text("text")
                if not arxiv_id:
                    m_arx = re.search(
                        r"(?i)arxiv[:\s/]+([0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?)", text
                    )
                    if m_arx:
                        arxiv_id = m_arx.group(1)
                if not doi:
                    m_doi = re.search(
                        r"(?i)(?:doi[:\s/]|https?://doi\.org/)(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)",
                        text,
                    )
                    if m_doi:
                        doi = _clean_doi(m_doi.group(1))
                if not title and page_num == 0:
                    page = doc[page_num]
                    by_size = {}
                    for block in page.get_text("dict", sort=True)["blocks"]:
                        for pdf_line in block.get("lines", []):
                            spans = [
                                s for s in pdf_line["spans"] if s["text"].strip()
                            ]
                            if spans and pdf_line["bbox"][1] < page.rect.height / 2:
                                size = round(max(s["size"] for s in spans))
                                by_size.setdefault(size, []).append(
                                    "".join(s["text"] for s in pdf_line["spans"]).strip()
                                )
                    for size in sorted(by_size, reverse=True)[:3]:
                        joined = " ".join(by_size[size])
                        cand_title = (
                            None
                            if _HEADER_JUNK_RE.search(joined)
                            else _clean_title(joined)
                        )
                        if cand_title and len(cand_title) <= 300:
                            title = cand_title
                            break
                if not title and page_num == 0:
                    lines = [
                        line.strip()
                        for line in text.splitlines()
                        if len(line.strip()) > 3
                    ]
                    for candidate_line in lines[:10]:
                        if _HEADER_JUNK_RE.search(candidate_line):
                            continue
                        cand_title = _clean_title(candidate_line)
                        if cand_title and len(cand_title) > 5:
                            title = cand_title
                            break
    except Exception:
        pass
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass

    # 2. Fallback regex on raw bytes
    if raw_bytes is None and file_path and os.path.exists(file_path):
        try:
            size = os.path.getsize(file_path)
            with open(file_path, "rb") as f:
                if size <= 1024 * 1024:
                    raw_bytes = f.read()
                else:
                    head = f.read(512 * 1024)
                    f.seek(max(0, size - 512 * 1024))
                    tail = f.read(512 * 1024)
                    raw_bytes = head + b"\n" + tail
        except OSError:
            raw_bytes = b""
    elif raw_bytes is None:
        raw_bytes = b""

    # Look for arXiv ID
    if not arxiv_id and raw_bytes:
        m_arx = _ARXIV_RE_BYTES.search(raw_bytes[:128 * 1024])
        if m_arx:
            try:
                arxiv_id = m_arx.group(1).decode("utf-8", "ignore")
            except Exception:
                pass

    # Look for DOI
    if not doi and raw_bytes:
        m_xmp_doi = _XMP_DOI_RE.search(raw_bytes)
        if m_xmp_doi:
            try:
                doi = _clean_doi(m_xmp_doi.group(1).decode("utf-8", "ignore"))
            except Exception:
                pass
        if not doi:
            m_doi = _DOI_RE.search(raw_bytes[:128 * 1024])
            if m_doi:
                try:
                    doi = _clean_doi(m_doi.group(1).decode("utf-8", "ignore"))
                except Exception:
                    pass

    # Look for Title
    if not title and raw_bytes:
        m_xmp = _XMP_TITLE_RE.search(raw_bytes) or _XMP_TITLE_FALLBACK_RE.search(
            raw_bytes
        )
        if m_xmp:
            try:
                cand = _clean_title(m_xmp.group(1).decode("utf-8", "ignore"))
                if cand:
                    title = cand
            except Exception:
                pass

        if not title:
            m_title = _PDF_TITLE_RE.search(raw_bytes)
            if m_title:
                raw_t = m_title.group(1)
                hex_t = m_title.group(2)
                if hex_t:
                    try:
                        raw_bytes_t = bytes.fromhex(hex_t.decode("ascii"))
                        cand = _decode_pdf_title(raw_bytes_t)
                        title = _clean_title(cand)
                    except Exception:
                        pass
                elif raw_t:
                    cand = _decode_pdf_title(raw_t)
                    title = _clean_title(cand)

    return title, doi, arxiv_id


inspect_pdf_metadata = _inspect_pdf
is_pdf_content = _is_pdf_content
clean_title = _clean_title
clean_doi = _clean_doi
decode_pdf_title = _decode_pdf_title


# ─── Citation-to-PDF Identity Verification ───────────────────────────────────

_JUNK_AUTHOR_RE = re.compile(
    r"(?i)^(?:unknown|anonymous|admin|administrator|user|owner|author|default|"
    r"microsoft|word|latex|tex|pdflatex|adobe|acrobat|arxiv|elsevier|springer|"
    r"wiley|ieee|aps|nature|science|pnas|cambridge|oxford|optica|iop|aip)$"
)
_DATACITE_ARXIV_PREFIX_RE = re.compile(r"^10\.48550/arxiv\.", re.IGNORECASE)
_IDENTITY_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "into", "that", "this", "these", "those",
    "over", "under", "near", "upon", "about", "between", "through", "within", "without",
    "using", "based", "study", "studies", "analysis", "theory", "model", "models",
    "method", "methods", "approach", "effect", "effects", "properties", "property",
    "system", "systems", "state", "states", "review", "introduction", "paper",
})
_LAYER_MODS = frozenset({"monolayer", "bilayer", "trilayer", "multilayer", "fewlayer"})


def _clean_arxiv_id(arxiv_id: str | None) -> str | None:
    if not arxiv_id:
        return None
    s = str(arxiv_id).strip().lower()
    s = re.sub(r"\[[^\]]*\]$", "", s).strip()
    if s.startswith("arxiv:"):
        s = s[len("arxiv:"):].strip()
    s = re.sub(r"v\d+$", "", s)
    return s or None


def _arxiv_year(arxiv_id: str | None) -> int | None:
    aid = _clean_arxiv_id(arxiv_id)
    if not aid:
        return None
    m_new = re.match(r"^(\d{2})(\d{2})\.\d{4,5}$", aid)
    if m_new:
        yy = int(m_new.group(1))
        return (2000 + yy) if yy < 90 else (1900 + yy)
    m_old = re.match(r"^[a-z\-]+(?:\.[a-z\-]+)?/(\d{2})\d{5}$", aid)
    if m_old:
        yy = int(m_old.group(1))
        return (1900 + yy) if yy >= 90 else (2000 + yy)
    return None


def _parse_pdf_authors(raw_author: str | None) -> list[str]:
    if not raw_author or not str(raw_author).strip():
        return []
    text = re.sub(r"\s+", " ", str(raw_author)).strip()
    if "@" in text or "http" in text.lower() or len(text) > 300:
        return []
    parts = [p.strip() for p in re.split(r"\s*(?:;|,(?=\s*[A-Z])|\band\b|&)\s*", text) if p.strip()]
    out: list[str] = []
    for p in parts[:8]:
        cleaned = re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿ\-\.\s']", " ", p).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not cleaned or len(cleaned) < 2:
            continue
        if _JUNK_AUTHOR_RE.match(cleaned.split()[0]) or _JUNK_AUTHOR_RE.match(cleaned):
            continue
        if any(c.isalpha() for c in cleaned):
            out.append(cleaned)
    return out


def inspect_pdf_identity(file_path: str, raw_bytes: bytes | None = None) -> dict:
    """Extract lightweight PDF identity metadata (title, authors, DOI, arXiv ID, page-1 text).

    Used to verify that a downloaded or indexed PDF actually corresponds to the cited paper.
    """
    title, doi, arxiv_id = _inspect_pdf(file_path, raw_bytes=raw_bytes)
    authors: list[str] = []
    first_page_text = ""

    doc = None
    try:
        import fitz

        if file_path and os.path.exists(file_path):
            doc = fitz.open(file_path)
        elif raw_bytes:
            doc = fitz.open(stream=raw_bytes, filetype="pdf")

        if doc:
            meta = doc.metadata or {}
            authors = _parse_pdf_authors(meta.get("author"))
            if len(doc) > 0:
                p0_text = doc[0].get_text("text") or ""
                first_page_text = re.sub(r"\s+", " ", p0_text).strip()[:2500]
                if not arxiv_id:
                    m_old = re.search(
                        r"(?i)arxiv[:\s/]+([a-z\-]+(?:\.[a-z\-]+)?/\d{7}(?:v\d+)?)",
                        first_page_text,
                    )
                    if m_old:
                        arxiv_id = m_old.group(1)
    except Exception:
        pass
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass

    norm_doi = _clean_doi(doi) if doi else None
    norm_arxiv = _clean_arxiv_id(arxiv_id)
    if title:
        title = re.sub(r"(?<=[a-z])-\s+(?=[a-z])", "", title)
        # Strip arXiv vertical margin stamp or trailing "Abstract" heading accidentally joined with the title
        title = re.sub(r"\s+arXiv:\s*\S+.*$", "", title, flags=re.IGNORECASE).strip()
        title = re.sub(r"\s+abstract\s*$", "", title, flags=re.IGNORECASE).strip()
        title = title or None
    return {
        "title": title,
        "authors": authors,
        "first_authors": authors[:3],
        "doi": norm_doi,
        "dois": [norm_doi] if norm_doi else [],
        "arxiv_id": norm_arxiv,
        "arxiv_ids": [norm_arxiv] if norm_arxiv else [],
        "year": _arxiv_year(norm_arxiv),
        "first_page_text": first_page_text,
        "from_pdf_bytes": True,
    }


@functools.lru_cache(maxsize=512)
def _inspect_pdf_identity_stat_cached(file_path: str, mtime_ns: int, size: int) -> dict:
    del mtime_ns, size
    return inspect_pdf_identity(file_path)


def inspect_pdf_identity_cached(file_path: str) -> dict:
    """Stat-keyed cache around ``inspect_pdf_identity`` for fast repeated audit checks."""
    if not file_path or not os.path.isfile(file_path):
        return {
            "title": None,
            "authors": [],
            "first_authors": [],
            "doi": None,
            "dois": [],
            "arxiv_id": None,
            "arxiv_ids": [],
            "year": None,
            "first_page_text": "",
            "from_pdf_bytes": True,
        }
    try:
        st = os.stat(file_path)
        return dict(_inspect_pdf_identity_stat_cached(os.path.abspath(file_path), st.st_mtime_ns, st.st_size))
    except OSError:
        return inspect_pdf_identity(file_path)


_MACHINE_STEM_RE = re.compile(
    r"(?i)^(?:doi_10\.|arxiv_\d{4}\.|title_[0-9a-f]{10,}|file_[0-9a-f]{10,}|quick_check_[0-9a-f]{8,})"
)
_EXT_FORMAT_LABELS = {
    ".pdf": "PDF",
    ".tex": "LaTeX",
    ".docx": "DOCX",
    ".doc": "DOC",
    ".md": "Markdown",
    ".txt": "Text",
}


def format_file_size(size_bytes: int | float | None) -> str:
    """Format byte size into a compact human-readable label (e.g. '2.1 MB', '420 KB')."""
    if size_bytes is None:
        return ""
    try:
        b = max(0, int(size_bytes))
    except (TypeError, ValueError):
        return ""
    if b <= 0:
        return ""
    if b >= 1024 * 1024:
        return f"{b / (1024 * 1024):.1f} MB"
    if b >= 1024:
        return f"{max(1, round(b / 1024))} KB"
    return f"{b} B"


def _is_machine_or_filename_hint(hint: str, filename: str = "") -> bool:
    s = (hint or "").strip()
    if not s:
        return True
    low = s.lower()
    if filename and low == filename.strip().lower():
        return True
    stem = os.path.splitext(os.path.basename(s))[0]
    if filename and stem.lower() == os.path.splitext(os.path.basename(filename))[0].lower():
        if "_" in stem or _MACHINE_STEM_RE.match(stem):
            return True
    if _MACHINE_STEM_RE.match(s) or _MACHINE_STEM_RE.match(stem):
        return True
    if low.endswith((".pdf", ".tex", ".docx", ".md", ".txt")) and " " not in s:
        return True
    return False


@functools.lru_cache(maxsize=512)
def _inspect_pdf_page_image_counts_cached(abs_path: str, mtime_ns: int, size: int) -> tuple[int, int]:
    """Return (num_pages, unique_embedded_image_xrefs) for a PDF on disk."""
    del mtime_ns, size
    doc = None
    try:
        import fitz

        doc = fitz.open(abs_path)
        num_pages = len(doc)
        seen_xrefs: set[int] = set()
        for page in doc:
            try:
                for img in page.get_images(full=False):
                    if img and img[0]:
                        seen_xrefs.add(int(img[0]))
            except Exception:
                continue
        return num_pages, len(seen_xrefs)
    except Exception:
        return 0, 0
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


def inspect_pdf_stats(file_path: str | None, title_hint: str = "") -> dict:
    """Fast (<2ms cached) document inspection returning title, pages, embedded images, size, and IDs."""
    filename = os.path.basename(file_path) if file_path else ""
    ext = os.path.splitext(filename)[1].lower()
    fmt_label = _EXT_FORMAT_LABELS.get(ext, ext.lstrip(".").upper() or "PDF")
    pages = 0
    embedded_images = 0
    size_bytes = 0
    ident: dict = {}

    if file_path and os.path.isfile(file_path):
        try:
            st = os.stat(file_path)
            size_bytes = int(st.st_size)
            if ext in ("", ".pdf"):
                pages, embedded_images = _inspect_pdf_page_image_counts_cached(
                    os.path.abspath(file_path), st.st_mtime_ns, st.st_size
                )
                ident = inspect_pdf_identity_cached(file_path)
        except OSError:
            pass

    clean_hint = " ".join(str(title_hint or "").split()).strip()
    pdf_title = (ident.get("title") or "").strip()
    if clean_hint and not _is_machine_or_filename_hint(clean_hint, filename):
        resolved_title = clean_hint
    elif pdf_title:
        resolved_title = pdf_title
    elif clean_hint:
        resolved_title = clean_hint
    elif filename:
        stem = os.path.splitext(filename)[0]
        resolved_title = stem if _MACHINE_STEM_RE.match(stem) else stem.replace("_", " ").strip()
    else:
        resolved_title = "Document"

    return {
        "title": resolved_title,
        "filename": filename,
        "format": fmt_label,
        "pages": pages,
        "images": embedded_images,
        "embedded_images": embedded_images,
        "size_bytes": size_bytes,
        "size_label": format_file_size(size_bytes),
        "doi": ident.get("doi"),
        "arxiv_id": ident.get("arxiv_id"),
    }


def format_pdf_stats_brief(stats: dict | None, *, include_chunks: bool = True) -> str:
    """Format a document stats dict into a concise human-readable summary string."""
    if not isinstance(stats, dict):
        return ""
    bits: list[str] = []
    pages = int(stats.get("pages") or 0)
    if pages > 0:
        bits.append(f"{pages} page{'s' if pages != 1 else ''}")
    figures = stats.get("figures")
    images = stats.get("images_embedded")
    raw_imgs = stats.get("images") if stats.get("images") is not None else stats.get("embedded_images")
    if figures is not None:
        fig_n = int(figures or 0)
        bits.append(f"{fig_n} figure{'s' if fig_n != 1 else ''}")
    elif images is not None and int(images or 0) > 0:
        img_n = int(images)
        bits.append(f"{img_n} image{'s' if img_n != 1 else ''}")
    elif raw_imgs is not None and int(raw_imgs or 0) > 0:
        r_n = int(raw_imgs)
        bits.append(f"{r_n} image{'s' if r_n != 1 else ''}")
    tables = stats.get("tables")
    if tables is not None and int(tables or 0) > 0:
        tbl_n = int(tables)
        bits.append(f"{tbl_n} table{'s' if tbl_n != 1 else ''}")
    if include_chunks and stats.get("chunks") is not None and int(stats.get("chunks") or 0) > 0:
        chk_n = int(stats["chunks"])
        bits.append(f"{chk_n} chunk{'s' if chk_n != 1 else ''}")
    elif stats.get("size_label"):
        bits.append(str(stats["size_label"]))
    return ", ".join(bits)


def _content_tokens(text: str) -> set[str]:
    from research_assistant.shared.academic_apis import _fold_diacritics

    folded = _fold_diacritics((text or "").lower())
    # Collapse hyphen-broken words while keeping alphanumeric tokens
    folded = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", folded)
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", folded)
        if len(tok) >= 4 and tok not in _IDENTITY_STOPWORDS and not tok.isdigit()
    }


def _header_slice(first_page_text: str) -> str:
    if not first_page_text:
        return ""
    m_abs = re.search(r"\b(?:abstract|introduction|references)\b", first_page_text, re.IGNORECASE)
    if m_abs and m_abs.start() >= 120:
        return first_page_text[: min(m_abs.start(), 1500)]
    return first_page_text[:1500]


def verify_pdf_identity(ref: dict | None, pdf_identity: dict | None) -> tuple[bool, str]:
    """Verify that *pdf_identity* (from PDF bytes, GROBID/Docling header, or paper_index)
    corresponds to the cited reference *ref*.

    Returns ``(ok, reason)``. Conservative when PDF metadata is absent (e.g. scanned PDFs
    or minimal test stubs), strict when extracted title/authors/IDs clearly point to a
    different paper, while tolerating legitimate renamed arXiv preprints by the same author.
    """
    if not ref or not pdf_identity:
        return True, "no_metadata"

    from research_assistant.shared.academic_apis import (
        ROMAN_NUMERALS,
        _CONSORTIUM_SURNAMES,
        _extract_author_surname,
        _fold_diacritics,
        _match_surnames,
        clean_reference_title,
        verify_candidate_match,
    )
    from research_assistant.shared.paper_index import is_placeholder_doi
    from research_assistant.shared.source_key import extract_arxiv_from_text

    from_pdf_bytes = bool(pdf_identity.get("from_pdf_bytes", False))
    pdf_title = (pdf_identity.get("title") or "").strip() or None
    pdf_authors = [
        str(a).strip()
        for a in (pdf_identity.get("first_authors") or pdf_identity.get("authors") or [])
        if a and str(a).strip()
    ]
    raw_pdf_dois = list(pdf_identity.get("dois") or [])
    if pdf_identity.get("doi"):
        raw_pdf_dois.append(pdf_identity["doi"])
    pdf_dois = {
        d
        for raw_d in raw_pdf_dois
        if (d := normalise_doi(raw_d)) and not is_placeholder_doi(d)
    }
    raw_pdf_arxivs = list(pdf_identity.get("arxiv_ids") or [])
    if pdf_identity.get("arxiv_id"):
        raw_pdf_arxivs.append(pdf_identity["arxiv_id"])
    pdf_arxivs = {a for raw_a in raw_pdf_arxivs if (a := _clean_arxiv_id(raw_a))}
    first_page_text = (pdf_identity.get("first_page_text") or "").strip()

    has_pdf_signal = bool(
        pdf_title
        or pdf_authors
        or first_page_text
        or (from_pdf_bytes and (pdf_dois or pdf_arxivs))
    )
    if not has_pdf_signal:
        return True, "no_pdf_metadata"

    ref_title = (ref.get("title") or "").strip() or None
    ref_authors = [str(a).strip() for a in (ref.get("authors") or []) if a and str(a).strip()]
    ref_first = ref_authors[0] if ref_authors else None
    ref_year = ref.get("year")
    ref_doi_raw = normalise_doi(ref.get("doi"))
    ref_doi = ref_doi_raw if (ref_doi_raw and not is_placeholder_doi(ref_doi_raw)) else None
    ref_arxiv = _clean_arxiv_id(
        ref.get("arxiv_id")
        or extract_arxiv_from_text(ref.get("doi"))
        or extract_arxiv_from_text(ref.get("url"))
        or extract_arxiv_from_text(ref.get("raw_reference"))
    )

    if not (ref_title or ref_authors or ref_doi or ref_arxiv):
        return True, "no_ref_metadata"

    # Determine PDF year from explicit year or arXiv ID (if any)
    pdf_year = pdf_identity.get("year")
    if pdf_year is None:
        for aid in sorted(pdf_arxivs):
            y = _arxiv_year(aid)
            if y is not None:
                pdf_year = y
                break

    # 1. Direct PDF-embedded identifier agreement (only when IDs came from the PDF itself)
    pub_pdf_dois = {d for d in pdf_dois if not _DATACITE_ARXIV_PREFIX_RE.match(d)}
    ref_pub_doi = ref_doi if (ref_doi and not _DATACITE_ARXIV_PREFIX_RE.match(ref_doi)) else None
    if from_pdf_bytes:
        if ref_pub_doi and ref_pub_doi in pub_pdf_dois:
            return True, "doi_match"
        if ref_arxiv and ref_arxiv in pdf_arxivs:
            return True, "arxiv_match"

    # 2. Author agreement analysis
    author_status = "unknown"  # "match" | "mismatch" | "unknown"
    first_author_matched = False
    is_consortium = False
    if ref_first:
        s_rf = _extract_author_surname(ref_first)
        if s_rf in _CONSORTIUM_SURNAMES:
            is_consortium = True
    for pa in pdf_authors:
        if _extract_author_surname(pa) in _CONSORTIUM_SURNAMES:
            is_consortium = True

    header_folded = _fold_diacritics(_header_slice(first_page_text)).lower() if first_page_text else ""

    if ref_authors:
        if pdf_authors:
            for idx_ra, ra in enumerate(ref_authors):
                for pa in pdf_authors:
                    if _match_surnames(ra, pa):
                        author_status = "match"
                        if idx_ra == 0:
                            first_author_matched = True
                        break
                if first_author_matched:
                    break
            if author_status != "match" and header_folded and ref_first:
                s_rf = _extract_author_surname(ref_first)
                if len(s_rf) >= 3 and re.search(rf"\b{re.escape(s_rf)}\b", header_folded):
                    author_status = "match"
                    first_author_matched = True
            if author_status != "match":
                author_status = "mismatch"
        elif header_folded:
            for idx_ra, ra in enumerate(ref_authors[:3]):
                s_ra = _extract_author_surname(ra)
                if len(s_ra) >= 3 and re.search(rf"\b{re.escape(s_ra)}\b", header_folded):
                    author_status = "match"
                    if idx_ra == 0:
                        first_author_matched = True
                    break

    # 3. Title comparison
    if ref_title and pdf_title:
        title_ok = verify_candidate_match(ref_title, pdf_title, max_year_diff=4)
        if title_ok:
            if author_status == "mismatch" and not is_consortium:
                return False, f"author_mismatch:{ref_first} vs {pdf_authors[0]}"
            return True, "title_match"

        # 3a. Recover when PDF metadata/font heuristic picked a short/noisy title,
        # but the real title + author are clearly present in the page-1 header.
        pdf_title_words = re.findall(r"[A-Za-z0-9]{2,}", pdf_title)
        if (
            header_folded
            and len(pdf_title_words) <= 4
            and (author_status == "match" or (not ref_authors and author_status != "mismatch"))
        ):
            ref_toks = _content_tokens(clean_reference_title(ref_title) or ref_title)
            if len(ref_toks) >= 3:
                hdr_norm = re.sub(r"(?<=[a-z])-\s*(?=[a-z])", "", header_folded)
                hits = sum(1 for t in ref_toks if re.search(rf"\b{re.escape(t)}\b", hdr_norm))
                if hits / len(ref_toks) >= 0.80:
                    return True, "first_page_title_match"

        # 3b. Legitimate renamed preprint (e.g. arXiv/bioRxiv preprint title revised before journal publication)
        if first_author_matched:
            c1 = clean_reference_title(ref_title) or ref_title
            c2 = clean_reference_title(pdf_title) or pdf_title
            t1_toks = _content_tokens(c1)
            t2_toks = _content_tokens(c2)
            shared = t1_toks & t2_toks
            min_len = min(len(t1_toks), len(t2_toks))

            def _ordered_content(txt: str) -> list[str]:
                folded = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", _fold_diacritics((txt or "").lower()))
                return [
                    tok for tok in re.findall(r"[a-z0-9]+", folded)
                    if len(tok) >= 4 and tok not in _IDENTITY_STOPWORDS and not tok.isdigit()
                ]

            seq1 = _ordered_content(c1)
            seq2 = _ordered_content(c2)
            trigrams1 = {tuple(seq1[i:i + 3]) for i in range(max(0, len(seq1) - 2))}
            trigrams2 = {tuple(seq2[i:i + 3]) for i in range(max(0, len(seq2) - 2))}
            has_shared_trigram = bool(trigrams1 & trigrams2)

            if (
                (min_len >= 4 and len(shared) >= 4 and (len(shared) / min_len) >= 0.45)
                or (len(shared) >= 3 and has_shared_trigram)
            ):
                # Guard against Part I vs Part II, numbered sequels, or layer modifiers
                raw1 = set(re.findall(r"[a-z0-9]+", _fold_diacritics(ref_title.lower())))
                raw2 = set(re.findall(r"[a-z0-9]+", _fold_diacritics(pdf_title.lower())))
                diff1, diff2 = raw1 - raw2, raw2 - raw1
                digits_conflict = bool({t for t in diff1 if t.isdigit()} and {t for t in diff2 if t.isdigit()})
                roman_conflict = bool((diff1 & ROMAN_NUMERALS) and (diff2 & ROMAN_NUMERALS))
                layer_conflict = bool((diff1 & _LAYER_MODS) and (diff2 & _LAYER_MODS))
                year_ok = True
                if ref_year is not None and pdf_year is not None:
                    try:
                        year_ok = abs(int(ref_year) - int(pdf_year)) <= 3
                    except (TypeError, ValueError):
                        year_ok = True
                if not (digits_conflict or roman_conflict or layer_conflict) and year_ok:
                    return True, "renamed_preprint_match"

        return False, f"title_mismatch:{pdf_title[:60]!r} vs {ref_title[:60]!r}"

    # 4. PDF had no extractable title, check embedded ID conflicts and page-1 text sanity
    if from_pdf_bytes:
        if ref_pub_doi and pub_pdf_dois and ref_pub_doi not in pub_pdf_dois:
            return False, f"pdf_doi_mismatch:{sorted(pub_pdf_dois)[0]} != {ref_pub_doi}"
        if ref_arxiv and pdf_arxivs and ref_arxiv not in pdf_arxivs:
            return False, f"pdf_arxiv_mismatch:{sorted(pdf_arxivs)[0]} != {ref_arxiv}"

    if author_status == "mismatch" and not is_consortium:
        return False, f"author_mismatch:{ref_first} vs {pdf_authors[0]}"

    if ref_title and len(first_page_text) >= 200 and author_status != "match":
        ref_toks = _content_tokens(clean_reference_title(ref_title) or ref_title)
        if len(ref_toks) >= 4:
            p1_norm = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", _fold_diacritics(first_page_text.lower()))
            hits = sum(1 for t in ref_toks if re.search(rf"\b{re.escape(t)}\b", p1_norm))
            if (hits / len(ref_toks)) < 0.25:
                return False, f"first_page_mismatch:only {hits}/{len(ref_toks)} title terms on page 1"

    return True, "ok"
