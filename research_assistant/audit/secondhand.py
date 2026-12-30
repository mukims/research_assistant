"""
secondhand.py — Secondhand ("telephone-game") citation forensics and primary-source tracer.

When Manuscript A cites Paper B for a factual claim, and the supporting passage in
Paper B itself attributes the statement to an outbound reference (e.g. ``[14]`` or
``Zhang et al. (2019)``), Marvin flags the support as secondhand and resolves those
outbound citation markers against **Paper B's own bibliography** so the researcher
knows which **Primary Source Paper C** actually originates the finding.
"""

from __future__ import annotations

import json
import os
import re
import threading
from typing import Any

from research_assistant import config as _config
from research_assistant.audit.resolver import _resolve_ref
from research_assistant.shared.bib_parser import parse_any_references
from research_assistant.shared.log import get_logger
from research_assistant.shared.source_key import (
    extract_arxiv_from_text,
    normalise_doi,
)

logger = get_logger("audit_secondhand")

_NON_AUTHOR_WORDS = (
    r"(?:Fig|Figure|Tab|Table|Eq|Equation|Sec|Section|Appendix|Supplementary|Chapter|"
    r"Model|Dataset|Version|Release|Year|January|February|March|April|May|June|July|"
    r"August|September|October|November|December|Spring|Summer|Autumn|Fall|Winter|"
    r"COVID|ISO|IEEE|ASTM|NIST|In|Since|From|Until|During|Before|After|Around|Circa|By|"
    r"This|That|These|Those|Here|There|Where|When|While|Although|However|Moreover)"
)

_BRACKET_NUMERIC_RE = re.compile(
    r"\[([1-9]\d{0,2}(?:[a-z]|\s*[,;–—\-]\s*\d{1,3}[a-z]?)*)\]"
)
_REF_WORD_NUMERIC_RE = re.compile(
    r"\bRefs?\.\s*\[?([1-9]\d{0,2}(?:\s*[,;–—\-]\s*\d{1,3})*)\]?"
)
_GROBID_SPACED_SUP_RE = re.compile(
    r"(?<=[a-z])\s+([1-9]\d{0,2})\s+[.,;]"
)
_NARRATIVE_AUTHOR_YEAR_RE = re.compile(
    rf"\b(?!{_NON_AUTHOR_WORDS}\b)([A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ\-']{{1,}}"
    r"(?:\s+(?:et\s+al\.|(?:and|&)\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ\-']{1,}))?)"
    r"\s*\(((?:1[89]\d{2}|20\d{2})[a-z]?)\)"
)
_PAREN_AUTHOR_YEAR_GROUP_RE = re.compile(
    rf"\(\s*(?:(?:see|cf\.|e\.g\.,?|for\s+example,?)\s+)?"
    rf"((?!{_NON_AUTHOR_WORDS}\b)[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ\-']{{1,}}"
    r"(?:\s+(?:et\s+al\.|(?:and|&)\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ\-']{1,}))?"
    r",?\s*(?:1[89]\d{2}|20\d{2})[a-z]?"
    r"(?:\s*;\s*[A-ZÀ-ÖØ-Þ][^)]{3,70})?)\s*\)"
)
_BARE_ET_AL_RE = re.compile(
    rf"\b(?!{_NON_AUTHOR_WORDS}\b)([A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ\-']{{1,}}\s+et\s+al\.)"
    r"(?!\s*(?:\(\s*(?:1[89]\d{2}|20\d{2})|\[\s*[1-9]))"
)

_BIB_CACHE_LOCK = threading.Lock()
_BIB_CACHE: dict[str, list[dict[str, Any]]] = {}
_BIB_CACHE_MAX = 128


def _expand_numeric_spec(spec: str, max_range_span: int = 5) -> list[str]:
    """Expand ``'12, 14-16'`` into ``['[12]', '[14]', '[15]', '[16]']``."""
    out: list[str] = []
    for part in re.split(r"[,;]", spec or ""):
        tok = part.strip()
        if not tok:
            continue
        m_rng = re.match(r"^(\d{1,3})[a-z]?\s*[–—\-]\s*(\d{1,3})[a-z]?$", tok)
        if m_rng:
            lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
            if 1 <= lo <= hi and (hi - lo) <= max_range_span:
                for num in range(lo, hi + 1):
                    out.append(f"[{num}]")
            elif lo >= 1:
                out.append(f"[{lo}]")
                if hi >= 1 and hi != lo:
                    out.append(f"[{hi}]")
            continue
        m_single = re.match(r"^([1-9]\d{0,2})[a-z]?$", tok)
        if m_single:
            out.append(f"[{int(m_single.group(1))}]")
    return out


def extract_outbound_citation_markers(span_text: str | None, max_markers: int = 6) -> list[str]:
    """Extract ordered, deduplicated outbound citation markers from a supporting span."""
    if not span_text or not str(span_text).strip():
        return []
    text = str(span_text).strip()
    markers: list[str] = []
    seen: set[str] = set()

    def _add(m_str: str) -> None:
        key = " ".join(m_str.split()).strip()
        if not key:
            return
        low = key.lower()
        if low not in seen and len(markers) < max_markers:
            seen.add(low)
            markers.append(key)

    for m in _BRACKET_NUMERIC_RE.finditer(text):
        for expanded in _expand_numeric_spec(m.group(1)):
            _add(expanded)

    for m in _REF_WORD_NUMERIC_RE.finditer(text):
        for expanded in _expand_numeric_spec(m.group(1)):
            _add(expanded)

    for m in _NARRATIVE_AUTHOR_YEAR_RE.finditer(text):
        _add(f"{m.group(1).strip()} ({m.group(2).strip()})")

    for m in _PAREN_AUTHOR_YEAR_GROUP_RE.finditer(text):
        group_body = m.group(1)
        for clause in group_body.split(";"):
            cleaned = re.sub(r"^(?:see|cf\.|e\.g\.,?)\s+", "", clause.strip(), flags=re.IGNORECASE)
            if re.search(r"\b(?:1[89]\d{2}|20\d{2})[a-z]?\b", cleaned):
                _add(cleaned)

    for m in _BARE_ET_AL_RE.finditer(text):
        _add(m.group(1).strip())

    if not markers:
        for m in _GROBID_SPACED_SUP_RE.finditer(text):
            _add(f"[{int(m.group(1))}]")

    return markers


def _normalise_bib_entry(raw_entry: dict[str, Any], idx_1based: int) -> dict[str, Any]:
    """Coerce an Agent 1 / TEI / bib_parser reference dict into canonical resolver shape."""
    xid = str(raw_entry.get("xml_id") or raw_entry.get("cite_key") or f"b{idx_1based - 1}")
    raw_ref = str(raw_entry.get("raw_reference") or "").strip()
    printed_num = raw_entry.get("printed_index")
    if printed_num is None:
        m_xid = re.match(r"^b(\d+)$", xid.strip(), re.IGNORECASE)
        if raw_ref:
            m_raw = re.match(r"^\s*\[?(\d{1,4})\]?[\.\:\s]", raw_ref)
            if m_raw:
                printed_num = int(m_raw.group(1))
        if printed_num is None and isinstance(raw_entry.get("index"), int):
            printed_num = int(raw_entry["index"])
        elif printed_num is None and m_xid:
            # GROBID xml_id is 0-based (b0 -> [1])
            printed_num = int(m_xid.group(1)) + 1

    eff_idx = printed_num if isinstance(printed_num, int) and printed_num > 0 else idx_1based
    doi = normalise_doi(raw_entry.get("doi"))
    arxiv_id = raw_entry.get("arxiv_id") or extract_arxiv_from_text(
        raw_ref or str(raw_entry.get("title") or "")
    )
    return {
        "xml_id": xid,
        "index": eff_idx,
        "position_index": idx_1based,
        "printed_index": printed_num,
        "title": raw_entry.get("title") or raw_ref or None,
        "authors": list(raw_entry.get("authors") or []),
        "year": raw_entry.get("year"),
        "doi": doi,
        "arxiv_id": arxiv_id,
        "venue": raw_entry.get("venue") or raw_entry.get("container"),
        "raw_reference": raw_ref or raw_entry.get("title") or "",
    }


def _locate_cited_file_path(
    cited_doc_name: str | None,
    ref_info: dict[str, Any] | None,
    downloaded_manifest: dict[str, Any] | None,
) -> str | None:
    """Locate the physical file path for Cited Paper B on disk, if available."""
    candidates: list[str] = []
    doc_clean = os.path.basename(str(cited_doc_name or "").strip())
    ref_doi = normalise_doi((ref_info or {}).get("doi"))
    ref_arxiv = extract_arxiv_from_text(str((ref_info or {}).get("arxiv_id") or ""))

    manifest = downloaded_manifest
    if manifest is None and os.path.isfile(_config.DOWNLOADED_JSON_PATH):
        try:
            with open(_config.DOWNLOADED_JSON_PATH, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
                if isinstance(loaded, dict):
                    manifest = loaded
        except Exception:
            manifest = {}

    if isinstance(manifest, dict):
        for rec in manifest.values():
            if not isinstance(rec, dict):
                continue
            p = rec.get("path")
            if not p:
                continue
            rec_doc = os.path.basename(str(rec.get("canonical_document") or ""))
            rec_base = os.path.basename(str(p))
            rec_doi = normalise_doi(rec.get("doi"))
            rec_ax = extract_arxiv_from_text(str(rec.get("arxiv_id") or rec.get("key") or ""))
            if (
                (doc_clean and doc_clean in (rec_doc, rec_base))
                or (ref_doi and ref_doi == rec_doi)
                or (ref_arxiv and ref_ax and ref_arxiv.lower() == rec_ax.lower())
            ):
                candidates.append(str(p))

    if doc_clean:
        candidates.extend([
            os.path.join(_config.PULLED_PDFS_DIR, doc_clean),
            os.path.join(_config.RAW_DIR, "processed", doc_clean),
            os.path.join(_config.RAW_DIR, doc_clean),
        ])

    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def _extract_pdf_tail_references(pdf_path: str) -> list[dict[str, Any]]:
    """Extract numbered or author-year bibliography entries from the tail pages of a PDF."""
    try:
        from research_assistant.audit.pdf_bib import extract_pdf_bibliography_groups

        groups, pages_text = extract_pdf_bibliography_groups(pdf_path)
        if groups:
            merged: list[dict[str, Any]] = []
            for grp in groups:
                for p_num, raw_txt in sorted((grp.get("entries") or {}).items()):
                    parsed = parse_any_references(f"[{p_num}] {raw_txt}")
                    if parsed:
                        ent = dict(parsed[0])
                        ent["printed_index"] = int(p_num)
                        ent["index"] = int(p_num)
                        merged.append(_normalise_bib_entry(ent, len(merged) + 1))
            if merged:
                return merged
        if pages_text:
            tail_text = "\n".join(pages_text[-4:])
            m_head = re.search(
                r"(?:^|\n)\s*(?:references|bibliography|literature\s+cited|works\s+cited)\s*(?:\n|$)",
                tail_text,
                re.IGNORECASE,
            )
            ref_block = tail_text[m_head.end():] if m_head else tail_text
            parsed_tail = parse_any_references(ref_block)
            if parsed_tail:
                return [_normalise_bib_entry(e, i + 1) for i, e in enumerate(parsed_tail)]
    except Exception as exc:
        logger.debug("PDF tail bibliography fallback failed for %s: %s", pdf_path, exc)
    return []


def load_cited_paper_bibliography(
    cited_doc_name: str | None,
    *,
    ref_info: dict[str, Any] | None = None,
    downloaded_manifest: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Load Cited Paper B's own bibliography from GROBID TEI, extracted_citations.json, or PDF tail."""
    doc_base = os.path.basename(str(cited_doc_name or "").strip())
    ref_doi = normalise_doi((ref_info or {}).get("doi"))
    cache_key = f"{doc_base}|{ref_doi or ''}|{_config.RAW_DIR}"
    if cache_key != f"||{_config.RAW_DIR}":
        with _BIB_CACHE_LOCK:
            cached = _BIB_CACHE.get(cache_key)
            if cached is not None:
                return list(cached)

    phys_path = _locate_cited_file_path(doc_base, ref_info, downloaded_manifest)
    candidate_stems: list[str] = []
    for name in (doc_base, os.path.basename(phys_path) if phys_path else ""):
        if name:
            st = os.path.splitext(name)[0]
            if st and st not in candidate_stems:
                candidate_stems.append(st)

    entries: list[dict[str, Any]] = []

    # Tier 1: Cached GROBID TEI XML in raw/grobid_output
    try:
        from research_assistant.agents.agent1_extractor import _parse_tei_file
        from research_assistant.shared.seed_audit import find_tei_for_seed

        for stem in candidate_stems:
            tei_path = find_tei_for_seed(f"{stem}.pdf")
            if tei_path and os.path.isfile(tei_path):
                _, tei_refs = _parse_tei_file(tei_path)
                if tei_refs:
                    entries = [_normalise_bib_entry(r, i + 1) for i, r in enumerate(tei_refs)]
                    break
    except Exception as exc:
        logger.debug("TEI bibliography lookup failed for %s: %s", doc_base, exc)

    # Tier 2: Agent 1's extracted_citations.json (grouped by source_file)
    if not entries and os.path.isfile(_config.EXTRACTED_CITATIONS_PATH) and candidate_stems:
        try:
            with open(_config.EXTRACTED_CITATIONS_PATH, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            raw_refs = payload.get("references") if isinstance(payload, dict) else None
            if isinstance(raw_refs, list):
                target_files = {f"{st}.pdf".lower() for st in candidate_stems}
                if doc_base:
                    target_files.add(doc_base.lower())
                matched_refs = [
                    r for r in raw_refs
                    if isinstance(r, dict)
                    and os.path.basename(str(r.get("source_file") or "")).lower() in target_files
                ]
                if matched_refs:
                    entries = [_normalise_bib_entry(r, i + 1) for i, r in enumerate(matched_refs)]
        except Exception as exc:
            logger.debug("extracted_citations.json lookup failed for %s: %s", doc_base, exc)

    # Tier 3: Direct PDF / manuscript tail extraction
    if not entries and phys_path and os.path.isfile(phys_path):
        ext = os.path.splitext(phys_path)[1].lower()
        if ext == ".pdf":
            entries = _extract_pdf_tail_references(phys_path)
        elif ext in {".tex", ".md", ".txt"}:
            try:
                with open(phys_path, "r", encoding="utf-8", errors="replace") as fh:
                    raw_txt = fh.read()
                parsed_txt = parse_any_references(raw_txt)
                if parsed_txt:
                    entries = [_normalise_bib_entry(e, i + 1) for i, e in enumerate(parsed_txt)]
            except Exception:
                pass

    if cache_key != f"||{_config.RAW_DIR}":
        with _BIB_CACHE_LOCK:
            if len(_BIB_CACHE) >= _BIB_CACHE_MAX:
                _BIB_CACHE.clear()
            _BIB_CACHE[cache_key] = list(entries)

    return entries


def trace_secondhand_primary_sources(
    span_text: str | None,
    cited_doc_name: str | None = None,
    *,
    ref_info: dict[str, Any] | None = None,
    downloaded_manifest: dict[str, Any] | None = None,
    bibliography: list[dict[str, Any]] | None = None,
    max_sources: int = 4,
) -> list[dict[str, Any]]:
    """Resolve outbound citation markers in *span_text* against Cited Paper B's bibliography.

    Returns a list of traced source records::

        {
            "marker": "[14]",
            "resolved": True,
            "title": "Primary Paper C Title",
            "authors": ["Wei Zhang", "Lin Chen"],
            "year": 2019,
            "doi": "10.1038/...",
            "arxiv_id": None,
            "venue": "Nature Energy",
        }
    """
    markers = extract_outbound_citation_markers(span_text, max_markers=max_markers_for(max_sources))
    if not markers:
        return []

    bib_entries = (
        [_normalise_bib_entry(e, i + 1) for i, e in enumerate(bibliography)]
        if bibliography is not None
        else load_cited_paper_bibliography(
            cited_doc_name,
            ref_info=ref_info,
            downloaded_manifest=downloaded_manifest,
        )
    )

    bib_by_id: dict[str, dict[str, Any]] = {}
    bib_by_index: dict[int, dict[str, Any]] = {}
    for idx, ent in enumerate(bib_entries, 1):
        xid = str(ent.get("xml_id") or f"b{idx - 1}")
        bib_by_id[xid] = ent
        p_idx = ent.get("printed_index")
        if isinstance(p_idx, int) and p_idx > 0:
            bib_by_index[p_idx] = ent
        bib_by_index.setdefault(idx, ent)

    traced: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for marker in markers:
        if len(traced) >= max_sources:
            break
        resolved_entry = None
        if bib_by_id:
            resolved_entry, _, _ = _resolve_ref("", marker, bib_by_id, bib_by_index, {})
        if resolved_entry:
            dedup_k = str(
                resolved_entry.get("doi")
                or resolved_entry.get("arxiv_id")
                or resolved_entry.get("xml_id")
                or resolved_entry.get("title")
                or marker
            ).lower()
            if dedup_k in seen_keys:
                continue
            seen_keys.add(dedup_k)
            traced.append({
                "marker": marker,
                "resolved": True,
                "title": resolved_entry.get("title"),
                "authors": list(resolved_entry.get("authors") or []),
                "year": resolved_entry.get("year"),
                "doi": normalise_doi(resolved_entry.get("doi")),
                "arxiv_id": resolved_entry.get("arxiv_id"),
                "venue": resolved_entry.get("venue"),
                "raw_reference": resolved_entry.get("raw_reference"),
            })
        else:
            mk_low = marker.lower()
            if mk_low in seen_keys:
                continue
            seen_keys.add(mk_low)
            traced.append({
                "marker": marker,
                "resolved": False,
            })

    return traced


def max_markers_for(max_sources: int) -> int:
    return max(4, int(max_sources) * 2)


def format_secondhand_trace(sources: list[dict[str, Any]] | None, *, markdown_links: bool = False) -> str:
    """Format traced primary sources as a concise human-readable note."""
    if not sources or not isinstance(sources, list):
        return ""
    resolved = [s for s in sources if isinstance(s, dict) and s.get("resolved")]
    if resolved:
        parts: list[str] = []
        for src in resolved[:3]:
            marker = str(src.get("marker") or "").strip()
            authors = src.get("authors") if isinstance(src.get("authors"), list) else []
            if authors:
                first_surname = str(authors[0]).split()[-1]
                auth_s = f"{first_surname} et al." if len(authors) > 1 else str(authors[0])
            else:
                auth_s = ""
            yr_s = f" ({src['year']})" if src.get("year") else ""
            title_s = str(src.get("title") or src.get("raw_reference") or "Primary source").strip()
            if len(title_s) > 95:
                title_s = title_s[:92].rstrip() + "…"
            doi = src.get("doi")
            arxiv_id = src.get("arxiv_id")
            if doi:
                id_s = f" ([doi:{doi}](https://doi.org/{doi}))" if markdown_links else f" (doi:{doi})"
            elif arxiv_id:
                id_s = f" (arXiv:{arxiv_id})"
            else:
                id_s = ""
            lead = " ".join(p for p in (marker, f"{auth_s}{yr_s}".strip()) if p)
            if lead:
                parts.append(f'{lead} — "{title_s}"{id_s}')
            else:
                parts.append(f'"{title_s}"{id_s}')
        prefix = "Traced primary source" + ("s" if len(resolved) > 1 else "") + " cited by passage: "
        return prefix + "; ".join(parts)

    markers = [str(s.get("marker") or "").strip() for s in sources if isinstance(s, dict) and s.get("marker")]
    if markers:
        joined = ", ".join(markers[:4])
        return f"Passage attributes finding to outbound reference(s): {joined}"
    return ""
