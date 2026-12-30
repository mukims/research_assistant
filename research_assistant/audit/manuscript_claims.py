"""Format-agnostic manuscript claim and bibliography extraction for non-PDF inputs.

Enables the Citation Auditor (Tab 1 / ``seed_audit.audit_seed_citations``) and
Reference Fetcher (Agent 2 via ``schemas.Reference``) to audit:
  - LaTeX manuscripts (``.tex`` + optional ``.bib`` or inline ``thebibliography``)
  - Word manuscripts (``.docx`` via pure-Python OOXML ``word/document.xml``)
  - Markdown / Plain-text drafts (``.md``, ``.txt``)
  - Quick-Check pasted ``(manuscript_text, references_text)`` pairs
using the exact same claim dictionary schema and sub-clause ``[THIS CITATION]``
locus isolation as GROBID TEI XML audits.
"""

from __future__ import annotations

import os
import re
import zipfile
from typing import Any

from research_assistant import config
from research_assistant.audit.resolver import _resolve_ref
from research_assistant.schemas import Reference
from research_assistant.shared.atomic import atomic_write_json
from research_assistant.shared.bib_parser import (
    parse_any_references,
    parse_thebibliography,
)
from research_assistant.shared.claim_text import (
    CITE_TOKEN_RE,
    cite_token,
    claim_quality,
    classify_citation_role,
    describe_citation_locus,
    expand_numeric_cite_markers,
    is_numeric_cite,
    reattach_leading_markers,
    render_claim,
    render_sentence,
    sentence_context,
    split_author_year_cites,
    split_into_sentences,
    tidy_punctuation,
)
from research_assistant.shared.extract import (
    _BIB_HEAD,
    SectionHierarchyTracker,
    normalise_section_kind,
)
from research_assistant.shared.log import get_logger
from research_assistant.shared.source_key import normalise_doi
from research_assistant.shared.universal_extractor import detect_document_format

logger = get_logger("audit.manuscript_claims")

_LATEX_CITE_CMD_RE = re.compile(r"\\cite[pt]?\*?(?:\[[^\]]*\])*\{([^}]+)\}")
_INLINE_BRACKET_CITE_RE = re.compile(
    r"\[(\d{1,4}(?:\s*[-–—,;]\s*\d{1,4})*)\]"
)
_INLINE_PAREN_AY_RE = re.compile(
    r"\(([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ\-']+(?:\s+(?:et\s+al\.?|and\s+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ\-']+|&\s+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ\-']+))?,?\s*(?:1[89]\d{2}|20\d{2})[a-z]?(?:\s*[;,]\s*[A-ZÀ-ÖØ-Þ][^()]{3,60}(?:1[89]\d{2}|20\d{2})[a-z]?)*)\)"
)
_INLINE_NARRATIVE_AY_RE = re.compile(
    r"\b([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ\-']+(?:\s+et\s+al\.?|\s+and\s+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ\-']+)?)\s+\(((?:1[89]\d{2}|20\d{2})[a-z]?)\)"
)
_BIB_SPLIT_HEADING_RE = re.compile(
    r"(?m)^\s*(?:#{1,4}\s*)?(?:references|bibliography|works\s+cited|literature\s+cited)\s*$",
    re.IGNORECASE,
)


def _sidecar_bib_for(path: str) -> str | None:
    stem, _ = os.path.splitext(path)
    candidates = [
        f"{stem}.bib",
        f"{path}.bib",
        os.path.join(os.path.dirname(path), "references.bib"),
        os.path.join(os.path.dirname(path), "refs.bib"),
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def _extract_docx_paragraphs_and_bib(path: str) -> tuple[str, list[tuple[str, str, str]], str]:
    """Return ``(title, [(section_kind, section_heading, paragraph_text), ...], raw_bib_block)`` from a ``.docx``."""
    from lxml import etree

    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    title = os.path.splitext(os.path.basename(path))[0]
    cur_heading = ""
    cur_kind = "introduction"
    tracker = SectionHierarchyTracker()
    body_paras: list[tuple[str, str, str]] = []
    bib_lines: list[str] = []
    in_bib = False

    with zipfile.ZipFile(path) as zf:
        root = etree.fromstring(zf.read("word/document.xml"))
        body = root.find(f"{w_ns}body")
        if body is not None:
            for child in body:
                if child.tag != f"{w_ns}p":
                    continue
                txt = " ".join("".join(t.text or "" for t in child.iter(f"{w_ns}t")).split()).strip()
                if not txt:
                    continue
                p_style_el = child.find(f".//{w_ns}pStyle")
                style_val = (p_style_el.get(f"{w_ns}val") or "").lower() if p_style_el is not None else ""
                if "title" in style_val and not body_paras:
                    title = txt
                    continue
                is_heading = "heading" in style_val or bool(_BIB_HEAD.match(txt))
                if is_heading and _BIB_HEAD.match(txt):
                    in_bib = True
                    continue
                if in_bib:
                    bib_lines.append(txt)
                    continue
                if "heading" in style_val:
                    cur_heading = txt
                    m_hl = re.search(r"heading\s*([1-6])", style_val)
                    lvl = int(m_hl.group(1)) if m_hl else 1
                    resolved_k, _ = tracker.resolve(txt, explicit_level=lvl)
                    cur_kind = resolved_k
                    continue
                body_paras.append((cur_kind, cur_heading, txt))

    return title, body_paras, "\n".join(bib_lines)


def _extract_tex_paragraphs_and_bib(
    tex_source: str,
    bib_text: str | None = None,
) -> tuple[str, list[tuple[str, str, str]], list[dict[str, Any]]]:
    """Extract body paragraphs (keeping ``\\cite*`` commands intact) and parsed references from ``.tex``."""
    src = (tex_source or "").replace("\x00", "")
    # Strip % comments while keeping \%
    src = re.sub(r"^[ \t]*%[^\n]*\n?", "", src, flags=re.MULTILINE)
    src = re.sub(r"(\\\\)|\\%|%[^\n]*", lambda m: m.group(1) or ("%" if m.group(0) == "\\%" else ""), src)

    title_m = re.search(r"\\title(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}", src, re.DOTALL)
    title = " ".join(title_m.group(1).split()).strip() if title_m else "LaTeX Manuscript"

    bib_entries: list[dict[str, Any]] = []
    if bib_text and bib_text.strip():
        bib_entries.extend(parse_any_references(bib_text))

    thebib_m = re.search(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", src, re.DOTALL)
    if thebib_m:
        inline_entries = parse_thebibliography(thebib_m.group(0))
        seen_keys = {e.get("cite_key") or e.get("xml_id") for e in bib_entries}
        for ie in inline_entries:
            if (ie.get("cite_key") or ie.get("xml_id")) not in seen_keys:
                ie["index"] = len(bib_entries) + 1
                bib_entries.append(ie)
        src = src[: thebib_m.start()] + src[thebib_m.end() :]

    body_m = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", src, re.DOTALL)
    body = body_m.group(1) if body_m else src

    # Drop non-prose floats/display math so equations/tables are not misread as prose claims
    body = re.sub(
        r"\\begin\{(equation|align|gather|multline|eqnarray|figure|table|tabular|tikzpicture)(\*?)\}.*?\\end\{\1\2\}",
        " ",
        body,
        flags=re.DOTALL,
    )
    body = re.sub(r"\\\[.*?\\\]|\$\$.*?\$\$", " ", body, flags=re.DOTALL)
    body = re.sub(
        r"\\(?:label|bibliography|bibliographystyle|input|include|vspace\*?|hspace\*?)\{((?:[^{}]|\{[^{}]*\})*)\}",
        " ",
        body,
    )

    sec_re = re.compile(
        r"\\(section|subsection|subsubsection|paragraph)\*?(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}"
    )
    level_map = {"section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4}
    tracker = SectionHierarchyTracker()

    matches = list(sec_re.finditer(body))
    paragraphs: list[tuple[str, str, str]] = []

    def _clean_prose_keep_cite(block: str) -> list[str]:
        protected: list[str] = []

        def _stash(m: re.Match[str]) -> str:
            tok = f"__KEPTCITE_{len(protected)}__"
            protected.append(m.group(0))
            return tok

        b = _LATEX_CITE_CMD_RE.sub(_stash, block)
        b = re.sub(r"\\(?:emph|textbf|textit|texttt|textrm|underline)\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", b)
        b = re.sub(r"\\(?:eq|auto|c|C)?ref\{([^{}]*)\}", r"(\1)", b)
        b = re.sub(r"\\[A-Za-z]+\*?(?![A-Za-z*\{])", " ", b)
        b = b.replace("~", " ").replace("{", "").replace("}", "")
        raw_ps = [ " ".join(p.split()).strip() for p in re.split(r"\n\s*\n", b) if p.strip() ]
        restored: list[str] = []
        for rp in raw_ps:
            for idx_p, val in enumerate(protected):
                rp = rp.replace(f"__KEPTCITE_{idx_p}__", val)
            if rp:
                restored.append(rp)
        return restored

    if not matches:
        for rp in _clean_prose_keep_cite(body):
            paragraphs.append(("introduction", "", rp))
    else:
        lead = body[: matches[0].start()].strip()
        for rp in _clean_prose_keep_cite(lead):
            paragraphs.append(("introduction", "", rp))
        for i, m in enumerate(matches):
            cmd = m.group(1).lower()
            heading = " ".join(m.group(2).replace("{", "").replace("}", "").split()).strip()
            if _BIB_HEAD.match(heading):
                break
            seg = body[m.end() : (matches[i + 1].start() if (i + 1) < len(matches) else len(body))]
            sec_kind, _ = tracker.resolve(heading, explicit_level=level_map.get(cmd, 1))
            for rp in _clean_prose_keep_cite(seg):
                paragraphs.append((sec_kind, heading, rp))

    return title, paragraphs, bib_entries


def _extract_markdown_or_text_paragraphs_and_bib(
    source_text: str,
    references_text: str | None = None,
) -> tuple[str, list[tuple[str, str, str]], list[dict[str, Any]]]:
    """Split Markdown / plain text into ``(title, paragraphs, bib_entries)``."""
    text = (source_text or "").replace("\x00", "").replace("\r\n", "\n")
    inferred_bib = ""
    if not (references_text and references_text.strip()):
        m_bib = _BIB_SPLIT_HEADING_RE.search(text)
        if m_bib:
            inferred_bib = text[m_bib.end() :].strip()
            text = text[: m_bib.start()].strip()

    bib_raw = (references_text if (references_text and references_text.strip()) else inferred_bib) or ""
    bib_entries = parse_any_references(bib_raw)

    heading_re = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
    matches = list(heading_re.finditer(text))
    tracker = SectionHierarchyTracker()
    paragraphs: list[tuple[str, str, str]] = []
    title = "Draft Manuscript"

    if matches:
        start_i = 0
        if len(matches[0].group(1)) == 1 and matches[0].start() < 80:
            title = matches[0].group(2).strip()
            lead = text[matches[0].end() : (matches[1].start() if len(matches) > 1 else len(text))].strip()
            for p in re.split(r"\n\s*\n", lead):
                ps = " ".join(p.split()).strip()
                if ps:
                    paragraphs.append(("introduction", "", ps))
            start_i = 1
        base_lvl = min((len(matches[k].group(1)) for k in range(start_i, len(matches))), default=1)
        for i in range(start_i, len(matches)):
            m = matches[i]
            lvl = max(1, len(m.group(1)) - base_lvl + 1)
            heading = m.group(2).strip()
            if _BIB_HEAD.match(heading):
                break
            seg = text[m.end() : (matches[i + 1].start() if (i + 1) < len(matches) else len(text))].strip()
            sec_kind, _ = tracker.resolve(heading, explicit_level=lvl)
            for p in re.split(r"\n\s*\n", seg):
                ps = " ".join(p.split()).strip()
                if ps:
                    paragraphs.append((sec_kind, heading, ps))
    else:
        for p in re.split(r"\n\s*\n", text):
            ps = " ".join(p.split()).strip()
            if ps:
                sec_k = normalise_section_kind(ps) if (len(ps) < 60 and not ps.endswith(".")) else "other"
                if len(ps) < 60 and not ps.endswith(".") and sec_k != "other":
                    continue
                paragraphs.append(("other", "", ps))

    return title, paragraphs, bib_entries


def _build_claims_from_paragraphs(
    seed_title: str,
    paragraphs: list[tuple[str, str, str]],
    bib_entries: list[dict[str, Any]],
    *,
    is_tex: bool = False,
) -> list[dict[str, Any]]:
    """Tokenize inline citations across paragraphs and emit ``seed_audit``-compatible claim records."""
    bib_by_id: dict[str, dict] = {}
    bib_by_index: dict[int, dict] = {}
    for idx, entry in enumerate(bib_entries, 1):
        xid = str(entry.get("cite_key") or entry.get("xml_id") or f"b{idx - 1}")
        entry.setdefault("xml_id", xid)
        entry.setdefault("index", idx)
        bib_by_id[xid] = entry
        if entry.get("cite_key"):
            bib_by_id[str(entry["cite_key"])] = entry
        if isinstance(entry.get("printed_index"), int):
            bib_by_index[entry["printed_index"]] = entry
        bib_by_index.setdefault(idx, entry)

    claims: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for p_idx, (section_kind, heading, raw_para) in enumerate(paragraphs):
        p_id = f"p_{p_idx}"
        cites: dict[int, dict[str, Any]] = {}
        tok_counter = 0

        if is_tex or "\\cite" in raw_para:
            def _sub_tex_cite(m: re.Match[str]) -> str:
                nonlocal tok_counter
                full_cmd = m.group(0)
                is_paren = not full_cmd.lstrip().startswith("\\citet")
                keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
                toks = []
                for k in keys:
                    n = tok_counter
                    tok_counter += 1
                    ref_info = bib_by_id.get(k)
                    if ref_info is not None:
                        resolution, note = "target", ""
                    else:
                        ref_info = {
                            "xml_id": k,
                            "cite_key": k,
                            "index": None,
                            "title": f"Unmatched citation key '{k}'",
                            "authors": [],
                            "year": None,
                            "doi": None,
                            "venue": None,
                            "is_monograph": False,
                            "raw_reference": k,
                        }
                        resolution, note = "unresolved", f"Key '{k}' not found in provided .bib / bibliography"
                    cites[n] = {
                        "target": k if resolution == "target" else "",
                        "txt": k,
                        "parenthetical": is_paren,
                        "ref": ref_info,
                        "resolution": resolution,
                        "note": note,
                    }
                    toks.append(cite_token(n))
                return " " + " ".join(toks) + " "

            tokenized_para = _LATEX_CITE_CMD_RE.sub(_sub_tex_cite, raw_para)
        else:
            # 1. Bracketed numeric citations: [1], [3-5], [2, 7]
            def _sub_num_cite(m: re.Match[str]) -> str:
                nonlocal tok_counter
                raw_marker = m.group(0)
                expanded = expand_numeric_cite_markers(raw_marker)
                toks = []
                for sub_txt in expanded:
                    n = tok_counter
                    tok_counter += 1
                    ref_info, resolution, note = _resolve_ref("", sub_txt, bib_by_id, bib_by_index, {})
                    cites[n] = {
                        "target": ref_info.get("xml_id", "") if (ref_info and resolution != "unresolved") else "",
                        "txt": sub_txt,
                        "parenthetical": True,
                        "ref": ref_info,
                        "resolution": resolution,
                        "note": note,
                    }
                    toks.append(cite_token(n))
                return " " + " ".join(toks) + " "

            tokenized_para = _INLINE_BRACKET_CITE_RE.sub(_sub_num_cite, raw_para)

            # 2. Parenthetical author-year citations: (Smith et al., 2021; Lee & Kim, 2020)
            def _sub_paren_ay(m: re.Match[str]) -> str:
                nonlocal tok_counter
                sub_cites = split_author_year_cites(m.group(0))
                toks = []
                for sub_txt in sub_cites:
                    n = tok_counter
                    tok_counter += 1
                    ref_info, resolution, note = _resolve_ref("", sub_txt, bib_by_id, bib_by_index, {})
                    cites[n] = {
                        "target": ref_info.get("xml_id", "") if (ref_info and resolution != "unresolved") else "",
                        "txt": sub_txt,
                        "parenthetical": True,
                        "ref": ref_info,
                        "resolution": resolution,
                        "note": note,
                    }
                    toks.append(cite_token(n))
                return " " + " ".join(toks) + " "

            tokenized_para = _INLINE_PAREN_AY_RE.sub(_sub_paren_ay, tokenized_para)

            # 3. Narrative author-year citations: Smith et al. (2021) showed...
            def _sub_narr_ay(m: re.Match[str]) -> str:
                nonlocal tok_counter
                narr_txt = f"{m.group(1)} ({m.group(2)})"
                n = tok_counter
                tok_counter += 1
                ref_info, resolution, note = _resolve_ref("", narr_txt, bib_by_id, bib_by_index, {})
                cites[n] = {
                    "target": ref_info.get("xml_id", "") if (ref_info and resolution != "unresolved") else "",
                    "txt": narr_txt,
                    "parenthetical": False,
                    "ref": ref_info,
                    "resolution": resolution,
                    "note": note,
                }
                return f" {cite_token(n)} "

            tokenized_para = _INLINE_NARRATIVE_AY_RE.sub(_sub_narr_ay, tokenized_para)

        if not cites:
            continue

        sentences = reattach_leading_markers(split_into_sentences(tokenized_para), cites)
        display = [render_sentence(s, cites) for s in sentences]

        p_refs_dict: dict[str, dict] = {}
        para_claims: list[dict[str, Any]] = []

        for s_idx, sent in enumerate(sentences):
            found_ns = [int(x) for x in CITE_TOKEN_RE.findall(sent)]
            if not found_ns:
                continue
            claim_str = render_claim(sent, cites)
            base_ctx = sentence_context(display, s_idx)
            quality = claim_quality(claim_str)

            sent_refs_dict: dict[str, dict] = {}
            for fn in found_ns:
                c_ent = cites.get(fn) or {}
                r_ent = c_ent.get("ref")
                if r_ent and c_ent.get("resolution") != "unresolved":
                    r_role = classify_citation_role(sent, cite_token(fn), r_ent)
                    if r_role == "evidential":
                        rk = str(r_ent.get("xml_id") or normalise_doi(r_ent.get("doi")) or r_ent.get("title") or fn)
                        sent_refs_dict[rk] = r_ent
                        p_refs_dict[rk] = r_ent

            for fn in found_ns:
                c_ent = cites.get(fn) or {}
                r_ent = c_ent.get("ref") or {}
                res_how = c_ent.get("resolution") or "unresolved"
                role = classify_citation_role(sent, cite_token(fn), r_ent)
                dedupe_k = (claim_str, str(r_ent.get("xml_id") or c_ent.get("txt") or fn))
                if dedupe_k in seen_pairs:
                    continue
                seen_pairs.add(dedupe_k)

                locus = describe_citation_locus(sent, fn, cites)
                ctx_str = (
                    f"{base_ctx}\n{locus['attribution_note']}"
                    if locus.get("attribution_note")
                    else base_ctx
                )
                para_claims.append({
                    "claim": claim_str,
                    "sentence": display[s_idx],
                    "focal_sentence": locus.get("focal_sentence"),
                    "target_clause": locus.get("target_clause"),
                    "attribution_mode": locus.get("mode", "single"),
                    "context": ctx_str,
                    "cite_text": c_ent.get("txt", ""),
                    "cite_count": len(found_ns),
                    "paragraph_id": p_id,
                    "paragraph_index": p_idx,
                    "sentence_index": s_idx,
                    "section": section_kind,
                    "section_heading": heading or None,
                    "artifacts": [],
                    "seed_title": seed_title,
                    "seed_self_names": [],
                    "role": role,
                    "claim_quality": quality,
                    "resolved": bool(res_how != "unresolved"),
                    "resolution": res_how,
                    "resolution_note": c_ent.get("note", ""),
                    "ref": r_ent,
                    "sentence_refs": list(sent_refs_dict.values()),
                })

        p_refs_list = list(p_refs_dict.values())
        for pc in para_claims:
            pc["paragraph_refs"] = p_refs_list
            claims.append(pc)

    return claims


def extract_claims_from_manuscript(
    manuscript_path: str,
    *,
    bib_path: str | None = None,
    references_text: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract ``(claims, bib_entries, uncited_candidates)`` from ``.tex``, ``.docx``, ``.md``, or ``.txt``."""
    fmt = detect_document_format(manuscript_path) or "txt"
    eff_bib_path = bib_path or _sidecar_bib_for(manuscript_path)
    bib_content = references_text
    if not bib_content and eff_bib_path and os.path.isfile(eff_bib_path):
        with open(eff_bib_path, "r", encoding="utf-8-sig", errors="replace") as bfh:
            bib_content = bfh.read()

    if fmt == "docx":
        title, paras, raw_bib = _extract_docx_paragraphs_and_bib(manuscript_path)
        bib_entries = parse_any_references(bib_content or raw_bib)
        is_tex = False
    elif fmt == "tex":
        with open(manuscript_path, "r", encoding="utf-8-sig", errors="replace") as fh:
            tex_src = fh.read()
        title, paras, bib_entries = _extract_tex_paragraphs_and_bib(tex_src, bib_text=bib_content)
        is_tex = True
    else:
        with open(manuscript_path, "r", encoding="utf-8-sig", errors="replace") as fh:
            raw_txt = fh.read()
        title, paras, bib_entries = _extract_markdown_or_text_paragraphs_and_bib(
            raw_txt, references_text=bib_content
        )
        is_tex = "\\cite" in raw_txt

    claims = _build_claims_from_paragraphs(title, paras, bib_entries, is_tex=is_tex)

    # Uncited candidate sentences for optional uncited-claim detection on non-PDF manuscripts
    uncited_candidates: list[dict[str, Any]] = []
    seen_u: set[str] = set()
    for p_idx, (sec_k, heading, raw_p) in enumerate(paras):
        if sec_k in {"acknowledgements", "references", "appendix"}:
            continue
        for sent in split_into_sentences(raw_p):
            if "\\cite" in sent or _INLINE_BRACKET_CITE_RE.search(sent) or _INLINE_PAREN_AY_RE.search(sent) or _INLINE_NARRATIVE_AY_RE.search(sent):
                continue
            cleaned = tidy_punctuation(sent)
            words = cleaned.split()
            if 8 <= len(words) <= 70 and "fragment" not in claim_quality(cleaned) and cleaned not in seen_u:
                seen_u.add(cleaned)
                uncited_candidates.append({
                    "sentence": cleaned,
                    "section": sec_k,
                    "section_heading": heading,
                    "paragraph_id": f"p_{p_idx}",
                })

    return claims, bib_entries, uncited_candidates


def register_manuscript_references_for_fetcher(
    manuscript_path: str,
    bib_entries: list[dict[str, Any]],
    claims: list[dict[str, Any]] | None = None,
) -> int:
    """Write ``schemas.Reference`` records into ``EXTRACTED_CITATIONS_PATH`` so Agent 2 fetches OA PDFs."""
    if not bib_entries:
        return 0
    source_file = os.path.basename(manuscript_path)
    contexts_by_id: dict[str, list[str]] = {}
    for c in claims or []:
        r = c.get("ref") or {}
        xid = str(r.get("xml_id") or "")
        sent = str(c.get("sentence") or c.get("claim") or "").strip()
        if xid and sent:
            lst = contexts_by_id.setdefault(xid, [])
            if sent not in lst and len(lst) < 5:
                lst.append(sent)

    new_records: list[dict[str, Any]] = []
    for ent in bib_entries:
        raw_ref = str(ent.get("raw_reference") or ent.get("title") or ent.get("xml_id") or "").strip()
        if not raw_ref:
            continue
        xid = str(ent.get("xml_id") or "") or None
        doi = normalise_doi(ent.get("doi"))
        rec = Reference(
            raw_reference=raw_ref,
            source_file=source_file,
            title=str(ent["title"]).strip() if ent.get("title") else None,
            container=str(ent["venue"]).strip() if ent.get("venue") else None,
            authors=tuple(str(a).strip() for a in (ent.get("authors") or []) if a and str(a).strip()),
            year=int(ent["year"]) if isinstance(ent.get("year"), int) else None,
            doi=doi,
            doi_confidence="high" if doi else "unknown",
            arxiv_id=str(ent["arxiv_id"]).strip() if ent.get("arxiv_id") else None,
            pmid=str(ent["pmid"]).strip() if ent.get("pmid") else None,
            xml_id=xid,
            extraction_method="grobid",
            citation_contexts=tuple(contexts_by_id.get(xid or "", ())),
        )
        new_records.append(rec.to_dict())

    from research_assistant.agents.agent1_extractor import _file_lock, summarise

    citations_lock_path = os.path.join(
        os.path.dirname(os.path.abspath(config.EXTRACTED_CITATIONS_PATH)) or ".",
        "extracted_citations.lock",
    )
    os.makedirs(os.path.dirname(config.EXTRACTED_CITATIONS_PATH) or ".", exist_ok=True)
    with _file_lock(citations_lock_path):
        existing_refs: list[dict[str, Any]] = []
        existing_articles: list[dict[str, Any]] = []
        existing_extraction: dict[str, int] = {"grobid": 0, "regex": 0, "none": 0}
        if os.path.isfile(config.EXTRACTED_CITATIONS_PATH):
            try:
                import json

                with open(config.EXTRACTED_CITATIONS_PATH, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    existing_refs = [
                        r for r in (loaded.get("references") or [])
                        if isinstance(r, dict) and r.get("source_file") != source_file
                    ]
                    existing_articles = [
                        a for a in (loaded.get("articles") or [])
                        if isinstance(a, dict) and a.get("source_file") != source_file
                    ]
                    old_ext = loaded.get("extraction")
                    if isinstance(old_ext, dict):
                        for k in existing_extraction:
                            existing_extraction[k] = int(old_ext.get(k) or 0)
                elif isinstance(loaded, list):
                    existing_refs = [
                        r for r in loaded if isinstance(r, dict) and r.get("source_file") != source_file
                    ]
            except Exception as exc:
                logger.warning("Could not read existing extracted_citations.json: %s", exc)

        merged_refs = existing_refs + new_records
        payload = {
            "articles": existing_articles,
            "references": merged_refs,
            "summary": summarise(merged_refs),
            "extraction": existing_extraction,
        }
        atomic_write_json(config.EXTRACTED_CITATIONS_PATH, payload, ensure_ascii=False)
    return len(new_records)
