"""Pure-Python parser and exporter for BibTeX (.bib), LaTeX \\bibitem, and plain-text reference lists.

Produces canonical ``ref_info`` dictionaries compatible with ``audit.resolver``,
``audit.biblio_check``, ``agents.agent2_fetcher`` (via ``schemas.Reference``),
``agents.agent8_verifier``, and ``shared.seed_audit``.
"""

from __future__ import annotations

import os
import re
import unicodedata
from typing import Any

from research_assistant.shared.source_key import (
    extract_arxiv_from_text,
    extract_doi_from_text,
    normalise_doi,
)

_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")
_PMID_RE = re.compile(r"\bPMID\s*[:#]?\s*(\d{5,9})\b", re.IGNORECASE)
_BIBTEX_HEAD_RE = re.compile(r"@([A-Za-z]+)\s*[\{\(]", re.MULTILINE)
_BIBITEM_RE = re.compile(
    r"\\bibitem(?:\s*\[([^\]]*)\])?\s*\{([^}]+)\}(.*?)(?=\\bibitem\b|\\end\{thebibliography\}|\Z)",
    re.DOTALL,
)
_NUMBERED_REF_START_RE = re.compile(
    r"^\s*(?:\[(\d{1,4})\]|(\d{1,4})\.(?=\s+[A-ZÀ-ÖØ-Þ\"'“]))\s*(.+)$"
)
_LATEX_ACCENT_MAP = {
    '"': "\u0308",
    "'": "\u0301",
    "`": "\u0300",
    "^": "\u0302",
    "~": "\u0303",
    "=": "\u0304",
    ".": "\u0307",
    "u": "\u0306",
    "v": "\u030c",
    "H": "\u030b",
    "c": "\u0327",
}
_LATEX_ACCENT_RE = re.compile(r"\\([\"'`^~=uvHc\.])\{?([A-Za-z])\}?")
_LATEX_SPECIAL_STRINGS = (
    (r"\ss", "ß"),
    (r"\ae", "æ"),
    (r"\AE", "Æ"),
    (r"\oe", "œ"),
    (r"\OE", "Œ"),
    (r"\aa", "å"),
    (r"\AA", "Å"),
    (r"\o", "ø"),
    (r"\O", "Ø"),
    (r"\l", "ł"),
    (r"\L", "Ł"),
    (r"\&", "&"),
    (r"\_", "_"),
    (r"\%", "%"),
    ("---", "—"),
    ("--", "–"),
    ("~", " "),
)


def clean_latex_string(value: str | None) -> str:
    """Unwrap BibTeX capitalization braces and convert LaTeX accents to UTF-8."""
    if not value:
        return ""
    s = str(value)

    def _sub_accent(m: re.Match[str]) -> str:
        comb = _LATEX_ACCENT_MAP.get(m.group(1), "")
        return unicodedata.normalize("NFC", m.group(2) + comb)

    s = _LATEX_ACCENT_RE.sub(_sub_accent, s)
    for src, dst in _LATEX_SPECIAL_STRINGS:
        s = s.replace(src, dst)
    s = re.sub(r"\\(?:emph|textit|textbf|textrm|textsc|texttt|url|href)\{([^{}]*)\}", r"\1", s)
    s = s.replace("{", "").replace("}", "")
    return " ".join(s.split()).strip()


def _normalize_author_name(raw_name: str) -> str:
    cleaned = clean_latex_string(raw_name).strip(" ,;")
    if not cleaned or cleaned.lower() in {"others", "et al", "et al."}:
        return ""
    if "," in cleaned:
        parts = [p.strip() for p in cleaned.split(",", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            return f"{parts[1]} {parts[0]}".strip()
    return cleaned


def _split_bibtex_authors(author_field: str) -> list[str]:
    if not author_field:
        return []
    parts = re.split(r"\s+\band\b\s+", author_field, flags=re.IGNORECASE)
    out = []
    for p in parts:
        norm = _normalize_author_name(p)
        if norm:
            out.append(norm)
    return out


def _read_balanced(text: str, pos: int, open_ch: str, close_ch: str) -> tuple[str, int]:
    """Read content inside balanced *open_ch*/*close_ch* starting at *pos* (pointing at *open_ch*)."""
    depth = 0
    i = pos
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and (i + 1) < n:
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[pos + 1 : i], i + 1
        i += 1
    return text[pos + 1 :], n


def _parse_bibtex_fields(body: str, macros: dict[str, str]) -> dict[str, str]:
    fields: dict[str, str] = {}
    i = 0
    n = len(body)
    while i < n:
        while i < n and body[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        m_name = re.match(r"([A-Za-z0-9_\-:]+)\s*=\s*", body[i:])
        if not m_name:
            # Advance to next comma to recover cleanly from malformed fields
            nxt = body.find(",", i)
            if nxt == -1:
                break
            i = nxt + 1
            continue
        fname = m_name.group(1).lower()
        i += m_name.end()
        pieces: list[str] = []
        while i < n:
            while i < n and body[i] in " \t\r\n":
                i += 1
            if i >= n:
                break
            if body[i] == "{":
                val, i = _read_balanced(body, i, "{", "}")
                pieces.append(val)
            elif body[i] == '"':
                j = i + 1
                buf: list[str] = []
                brace_d = 0
                while j < n:
                    c = body[j]
                    if c == "\\" and (j + 1) < n:
                        buf.append(body[j : j + 2])
                        j += 2
                        continue
                    if c == "{":
                        brace_d += 1
                    elif c == "}" and brace_d > 0:
                        brace_d -= 1
                    elif c == '"' and brace_d == 0:
                        j += 1
                        break
                    buf.append(c)
                    j += 1
                pieces.append("".join(buf))
                i = j
            else:
                m_tok = re.match(r"([A-Za-z0-9_\-\.]+)", body[i:])
                if not m_tok:
                    break
                tok = m_tok.group(1)
                pieces.append(macros.get(tok.lower(), tok))
                i += m_tok.end()

            while i < n and body[i] in " \t\r\n":
                i += 1
            if i < n and body[i] == "#":
                i += 1
                continue
            break

        fields[fname] = "".join(pieces).strip()
        if i < n and body[i] == ",":
            i += 1
    return fields


def parse_bibtex(text: str) -> list[dict[str, Any]]:
    """Parse BibTeX content into canonical ``ref_info`` dicts."""
    if not text:
        return []
    # Strip full-line % comments
    cleaned_src = re.sub(r"^[ \t]*%[^\n]*\n?", "", text, flags=re.MULTILINE)
    macros: dict[str, str] = {
        "jan": "January", "feb": "February", "mar": "March", "apr": "April",
        "may": "May", "jun": "June", "jul": "July", "aug": "August",
        "sep": "September", "oct": "October", "nov": "November", "dec": "December",
    }
    entries: list[dict[str, Any]] = []
    pos = 0
    n = len(cleaned_src)
    while pos < n:
        m = _BIBTEX_HEAD_RE.search(cleaned_src, pos)
        if not m:
            break
        etype = m.group(1).lower()
        open_idx = m.end() - 1
        open_ch = cleaned_src[open_idx]
        close_ch = "}" if open_ch == "{" else ")"
        inner, next_pos = _read_balanced(cleaned_src, open_idx, open_ch, close_ch)
        pos = next_pos

        if etype in {"comment", "preamble"}:
            continue
        if etype == "string":
            str_fields = _parse_bibtex_fields(inner, macros)
            for k, v in str_fields.items():
                macros[k.lower()] = clean_latex_string(v)
            continue

        comma_idx = inner.find(",")
        if comma_idx == -1:
            continue
        cite_key = inner[:comma_idx].strip()
        if not cite_key:
            continue
        fields = _parse_bibtex_fields(inner[comma_idx + 1 :], macros)

        title = clean_latex_string(fields.get("title") or fields.get("booktitle"))
        authors = _split_bibtex_authors(fields.get("author") or fields.get("editor") or "")
        year_m = _YEAR_RE.search(fields.get("year") or fields.get("date") or "")
        year = int(year_m.group(1)) if year_m else None
        venue = clean_latex_string(
            fields.get("journal")
            or fields.get("journaltitle")
            or fields.get("booktitle")
            or fields.get("publisher")
            or fields.get("school")
        )
        raw_doi = fields.get("doi") or extract_doi_from_text(fields.get("url") or fields.get("note") or "")
        doi = normalise_doi(raw_doi)
        eprint = fields.get("eprint") or ""
        arxiv_id = extract_arxiv_from_text(
            f"arXiv:{eprint}" if (eprint and "arxiv" in (fields.get("archiveprefix") or "arxiv").lower()) else ""
        ) or extract_arxiv_from_text(fields.get("url") or fields.get("journal") or fields.get("note") or "")
        pmid_m = _PMID_RE.search(fields.get("pmid") or fields.get("note") or "")
        pmid = fields.get("pmid", "").strip() or (pmid_m.group(1) if pmid_m else None)

        idx = len(entries) + 1
        auth_disp = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        raw_parts = [p for p in (auth_disp, f"({year})" if year else "", title, venue, f"doi:{doi}" if doi else "") if p]
        raw_ref = ". ".join(raw_parts) or cite_key

        entries.append({
            "xml_id": cite_key,
            "cite_key": cite_key,
            "index": idx,
            "printed_index": idx,
            "title": title or None,
            "authors": authors,
            "year": year,
            "doi": doi,
            "arxiv_id": arxiv_id,
            "pmid": pmid or None,
            "venue": venue or None,
            "is_monograph": etype in {"book", "inbook", "phdthesis", "mastersthesis"},
            "is_endnote": False,
            "raw_reference": raw_ref,
        })
    return entries


def parse_plain_single_reference(raw_line: str, idx: int, cite_key: str | None = None, printed_num: int | None = None) -> dict[str, Any]:
    """Parse a single free-text reference line/block into structured ``ref_info``."""
    raw = " ".join(clean_latex_string(raw_line).split()).strip()
    doi = normalise_doi(extract_doi_from_text(raw))
    arxiv_id = extract_arxiv_from_text(raw)
    pmid_m = _PMID_RE.search(raw)
    pmid = pmid_m.group(1) if pmid_m else None
    year_m = _YEAR_RE.search(raw)
    year = int(year_m.group(1)) if year_m else None

    # Strip trailing URLs/DOIs before extracting title & authors
    stripped = re.sub(r"https?://\S+|\bdoi\s*:\s*\S+|\barXiv\s*:\s*\S+", "", raw, flags=re.IGNORECASE).strip(" .,;")

    title: str | None = None
    authors: list[str] = []
    venue: str | None = None

    # 1. Quoted title ("Title..." or “Title...”)
    q_m = re.search(r"[\"“]([^\"”]{8,260})[\"”]", stripped)
    if q_m:
        title = q_m.group(1).strip(" .,;")
        before_t = stripped[: q_m.start()].strip(" .,;()")
        after_t = stripped[q_m.end() :].strip(" .,;")
    elif year_m:
        # APA/Harvard style: Authors (2021). Title. Venue...
        y_end = year_m.end()
        if y_end < len(stripped) and stripped[y_end] in ")a-z":
            y_end += 1
        before_t = stripped[: year_m.start()].strip(" .,;(")
        rest = stripped[y_end:].lstrip(" ).,:;-–—")
        segs = [s.strip() for s in re.split(r"\.\s+", rest) if len(s.strip()) >= 4]
        if segs:
            title = segs[0].strip(" .,;")
            after_t = ". ".join(segs[1:])
        else:
            title = rest.strip(" .,;") or None
            after_t = ""
    else:
        segs = [s.strip() for s in re.split(r"\.\s+", stripped) if len(s.strip()) >= 4]
        if len(segs) >= 2:
            before_t = segs[0]
            title = segs[1].strip(" .,;")
            after_t = ". ".join(segs[2:])
        else:
            before_t = ""
            title = stripped or None
            after_t = ""

    if before_t:
        before_clean = re.sub(r"\(\s*(?:1[89]\d{2}|20\d{2})[a-z]?\s*\)", "", before_t).strip(" .,;")
        raw_auths = re.split(r"\s*(?:;\s*|\band\b|&)\s*", before_clean, flags=re.IGNORECASE)
        if len(raw_auths) == 1 and before_clean.count(",") >= 2:
            # Comma-separated initials or author list: "J. Smith, A. Lee, B. Kim"
            comma_parts = [p.strip() for p in before_clean.split(",") if p.strip()]
            if all(len(p.split()) >= 2 for p in comma_parts[:3]):
                raw_auths = comma_parts
        for ra in raw_auths:
            na = _normalize_author_name(ra)
            if na and not _YEAR_RE.fullmatch(na) and len(na) >= 2:
                authors.append(na)

    if after_t:
        v_cand = re.split(r",\s*(?:vol\.?|pp\.?|\d)", after_t, maxsplit=1, flags=re.IGNORECASE)[0]
        v_cand = v_cand.split(".")[0].strip(" .,;")
        if len(v_cand) >= 3 and not v_cand.isdigit():
            venue = v_cand

    key_id = cite_key or f"b{idx - 1}"
    return {
        "xml_id": key_id,
        "cite_key": cite_key,
        "index": idx,
        "printed_index": printed_num if printed_num is not None else idx,
        "title": title or raw[:140] or None,
        "authors": authors[:12],
        "year": year,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "pmid": pmid,
        "venue": venue,
        "is_monograph": False,
        "is_endnote": False,
        "raw_reference": raw,
    }


def parse_thebibliography(text: str) -> list[dict[str, Any]]:
    """Parse LaTeX ``\\bibitem{key}`` blocks into canonical ``ref_info`` dicts."""
    if not text or "\\bibitem" not in text:
        return []
    out: list[dict[str, Any]] = []
    for m in _BIBITEM_RE.finditer(text):
        opt_label = (m.group(1) or "").strip()
        key = m.group(2).strip()
        body = m.group(3).strip()
        idx = len(out) + 1
        p_num = int(opt_label) if opt_label.isdigit() else idx
        entry = parse_plain_single_reference(body, idx=idx, cite_key=key, printed_num=p_num)
        out.append(entry)
    return out


def parse_plain_references(text: str) -> list[dict[str, Any]]:
    """Parse numbered (``[1] ...``, ``1. ...``) or author-year plain-text reference lists."""
    if not text or not text.strip():
        return []
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").splitlines()]
    items: list[tuple[int | None, str]] = []

    has_numbered = any(_NUMBERED_REF_START_RE.match(ln) for ln in lines if ln.strip())
    if has_numbered:
        cur_num: int | None = None
        cur_buf: list[str] = []
        for ln in lines:
            s = ln.strip()
            if not s:
                continue
            if re.match(r"^(?:#+\s*)?(?:references|bibliography|works\s+cited)\s*$", s, re.IGNORECASE):
                continue
            m_num = _NUMBERED_REF_START_RE.match(s)
            if m_num:
                if cur_buf:
                    items.append((cur_num, " ".join(cur_buf)))
                cur_num = int(m_num.group(1) or m_num.group(2))
                cur_buf = [m_num.group(3).strip()]
            elif cur_buf:
                cur_buf.append(s)
        if cur_buf:
            items.append((cur_num, " ".join(cur_buf)))
    else:
        # Split on blank lines if multi-line blocks exist; otherwise one non-empty line per reference
        cleaned_lines = [
            ln.strip()
            for ln in lines
            if not re.match(r"^(?:#+\s*)?(?:references|bibliography|works\s+cited)\s*$", ln.strip(), re.IGNORECASE)
        ]
        rejoined = "\n".join(cleaned_lines).strip()
        blocks = [b.strip() for b in re.split(r"\n\s*\n", rejoined) if b.strip()]
        if len(blocks) == 1 and "\n" in blocks[0]:
            sub_lines = [sl.strip(" -•*") for sl in blocks[0].splitlines() if len(sl.strip()) >= 12]
            if len(sub_lines) >= 2:
                blocks = sub_lines
        for b in blocks:
            flat = " ".join(b.split())
            if len(flat) >= 10:
                items.append((None, flat))

    out: list[dict[str, Any]] = []
    for idx, (p_num, raw_str) in enumerate(items, 1):
        out.append(parse_plain_single_reference(raw_str, idx=idx, printed_num=p_num))
    return out


def parse_any_references(text: str) -> list[dict[str, Any]]:
    """Auto-detect BibTeX, LaTeX ``\\bibitem``, or plain-text references and return canonical entries."""
    if not text or not text.strip():
        return []
    if _BIBTEX_HEAD_RE.search(text):
        bib = parse_bibtex(text)
        if bib:
            return bib
    if "\\bibitem" in text:
        bbi = parse_thebibliography(text)
        if bbi:
            return bbi
    return parse_plain_references(text)


def entries_to_bibtex(
    mapping_or_entries: dict[str, str] | list[dict[str, Any]],
    downloaded_manifest: dict[str, Any] | None = None,
) -> str:
    """Format a ``{citation_source: cite_key}`` mapping or ``ref_info`` list as a clean ``.bib`` file."""
    blocks: list[str] = []
    dl = downloaded_manifest or {}

    if isinstance(mapping_or_entries, dict):
        # mapping_or_entries is {citation_source: cite_key} from Agent 5
        by_title_low: dict[str, dict] = {}
        for rec in dl.values():
            if isinstance(rec, dict) and rec.get("title"):
                by_title_low[str(rec["title"]).strip().lower()] = rec

        for source_str, key in sorted(mapping_or_entries.items(), key=lambda kv: kv[1]):
            rec = by_title_low.get(str(source_str).strip().lower()) or {}
            parsed = parse_plain_single_reference(str(source_str), idx=1, cite_key=key)
            title = rec.get("title") or parsed.get("title") or str(source_str)
            authors = rec.get("authors") or parsed.get("authors") or []
            year = rec.get("year") or parsed.get("year")
            venue = rec.get("venue") or parsed.get("venue")
            doi = normalise_doi(rec.get("doi") or parsed.get("doi"))
            arxiv_id = rec.get("arxiv_id") or parsed.get("arxiv_id")

            lines = [f"@article{{{key},", f"  title = {{{title}}},"]
            if authors:
                lines.append(f"  author = {{{' and '.join(str(a) for a in authors)}}},")
            if year:
                lines.append(f"  year = {{{year}}},")
            if venue:
                lines.append(f"  journal = {{{venue}}},")
            if doi:
                lines.append(f"  doi = {{{doi}}},")
            elif arxiv_id:
                lines.append(f"  eprint = {{{arxiv_id}}},")
                lines.append("  archivePrefix = {arXiv},")
            lines.append("}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks) + ("\n" if blocks else "")

    for ent in mapping_or_entries:
        if not isinstance(ent, dict):
            continue
        key = str(ent.get("cite_key") or ent.get("xml_id") or f"ref_{ent.get('index', 1)}")
        title = ent.get("title") or ent.get("raw_reference") or key
        authors = ent.get("authors") or []
        year = ent.get("year")
        venue = ent.get("venue")
        doi = normalise_doi(ent.get("doi"))
        arxiv_id = ent.get("arxiv_id")
        etype = "book" if ent.get("is_monograph") else "article"
        lines = [f"@{etype}{{{key},", f"  title = {{{title}}},"]
        if authors:
            lines.append(f"  author = {{{' and '.join(str(a) for a in authors)}}},")
        if year:
            lines.append(f"  year = {{{year}}},")
        if venue:
            venue_field = "publisher" if etype == "book" else "journal"
            lines.append(f"  {venue_field} = {{{venue}}},")
        if doi:
            lines.append(f"  doi = {{{doi}}},")
        elif arxiv_id:
            lines.append(f"  eprint = {{{arxiv_id}}},")
            lines.append("  archivePrefix = {arXiv},")
        lines.append("}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def resolve_bib_entries_to_corpus(
    bib_entries: list[dict[str, Any]],
    *,
    downloaded_manifest: dict[str, Any] | None = None,
    collection=None,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Match parsed ``.bib`` entries against ``downloaded.json`` and LanceDB ``citation_source`` values.

    Returns:
        - ``source_to_key_additions``: ``{citation_source: cite_key}`` for entries present in the corpus.
        - ``unindexed_by_key``: ``{cite_key: ref_info}`` for valid bibliography entries not yet in the corpus
          (allowing Agent 8 to report ``not_downloaded`` instead of ``orphaned``).
    """
    dl = downloaded_manifest or {}
    dl_by_doi: dict[str, dict] = {}
    dl_by_arxiv: dict[str, dict] = {}
    dl_by_title: dict[str, dict] = {}

    for rec in dl.values():
        if not isinstance(rec, dict):
            continue
        d = normalise_doi(rec.get("doi"))
        if d:
            dl_by_doi[d] = rec
        ax = extract_arxiv_from_text(str(rec.get("arxiv_id") or rec.get("key") or ""))
        if ax:
            dl_by_arxiv[ax.lower()] = rec
        t = " ".join(re.findall(r"[a-z0-9]+", str(rec.get("title") or "").lower()))
        if len(t) >= 8:
            dl_by_title[t] = rec

    corpus_sources_by_doc: dict[str, str] = {}
    corpus_sources_by_title: dict[str, str] = {}
    if collection is not None and hasattr(collection, "get"):
        try:
            kwargs: dict[str, Any] = {"include": ["metadatas"]}
            if getattr(collection, "is_lancedb", False) and hasattr(collection, "count"):
                kwargs["limit"] = min(250000, max(1000, collection.count()))
            got = collection.get(**kwargs)
            for m in (got or {}).get("metadatas") or []:
                if not isinstance(m, dict):
                    continue
                c_src = str(m.get("citation_source") or m.get("citation") or "").strip()
                doc_k = str(m.get("document") or "").strip()
                if c_src and doc_k and doc_k not in corpus_sources_by_doc:
                    corpus_sources_by_doc[doc_k] = c_src
                if c_src:
                    t_norm = " ".join(re.findall(r"[a-z0-9]+", c_src.lower()))
                    if len(t_norm) >= 8 and t_norm not in corpus_sources_by_title:
                        corpus_sources_by_title[t_norm] = c_src
        except Exception:
            pass

    additions: dict[str, str] = {}
    unindexed: dict[str, dict[str, Any]] = {}
    for ent in bib_entries:
        key = str(ent.get("cite_key") or ent.get("xml_id") or "").strip()
        if not key:
            continue
        doi = normalise_doi(ent.get("doi"))
        ax = extract_arxiv_from_text(str(ent.get("arxiv_id") or ""))
        t_norm = " ".join(re.findall(r"[a-z0-9]+", str(ent.get("title") or "").lower()))

        matched_dl = (
            (dl_by_doi.get(doi) if doi else None)
            or (dl_by_arxiv.get(ax.lower()) if ax else None)
            or (dl_by_title.get(t_norm) if len(t_norm) >= 8 else None)
        )

        resolved_source = None
        if matched_dl:
            cand_docs = [
                matched_dl.get("canonical_document"),
                os.path.basename(matched_dl["path"]) if matched_dl.get("path") else None,
                matched_dl.get("key"),
            ]
            for cd in cand_docs:
                if cd and cd in corpus_sources_by_doc:
                    resolved_source = corpus_sources_by_doc[cd]
                    break
            if not resolved_source and (matched_dl.get("path") or matched_dl.get("abstract")):
                resolved_source = matched_dl.get("title") or matched_dl.get("raw_reference") or matched_dl.get("key")

        if not resolved_source and len(t_norm) >= 8:
            if t_norm in corpus_sources_by_title:
                resolved_source = corpus_sources_by_title[t_norm]
            else:
                for c_tnorm, c_src in corpus_sources_by_title.items():
                    if t_norm in c_tnorm or c_tnorm in t_norm:
                        resolved_source = c_src
                        break

        if resolved_source:
            additions[str(resolved_source)] = key
        else:
            unindexed[key] = ent

    return additions, unindexed
