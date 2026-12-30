# research_assistant/shared/chunking.py
"""Sentence windows packed within a section — the v2 chunker.

Pure functions: no I/O, no model calls, no config reads. chunk_document()
(Task 7) turns a Document into Chunks; this half is the sentence splitter
and the packer.

Rules (spec §4.3): close a window at `target` chars; never exceed `hard_max`
(a lone sentence over the max stands alone rather than being cut); prefer to
close at a paragraph boundary once ≥ 70% of target; the last sentence of one
window opens the next; never cross a section (the caller packs one section
at a time).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
import unicodedata

from research_assistant.shared.extract import Document, Section, Paragraph
from research_assistant.shared.log import get_logger
from research_assistant.shared.universal_schema import DiscourseRole, infer_discourse_role

logger = get_logger("chunking")

_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[“\"])")
# A piece ending in one of these did not end a sentence. Applied after pysbd
# too: it splits "Phys. Rev." and "Ref. [3]" on physics prose.
_ABBR = re.compile(
    r"(\bet al|\bFig|\bFigs|\bRef|\bRefs|\bEq|\bEqs|\bSec|\bSecs|\bTab|\bvs|\bcf|\be\.g|\bi\.e"
    r"|\bPhys|\bRev|\bLett|\bNat|\bAdv|\bMater|\bAppl|\bJ|\bSci|\bChem|\bOpt|\bVol|\bpp"
    r"|\b[A-Z])\.$"
)


def _merge_abbreviations(pieces: list[str]) -> list[str]:
    out: list[str] = []
    for p in pieces:
        p = p.strip()
        if not p:
            continue
        if out and _ABBR.search(out[-1]):
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out


def _regex_sentences(text: str) -> list[str]:
    return _merge_abbreviations(_SPLIT.split(text))


_segmenter = None


def sentences(text: str) -> list[str]:
    """pysbd when available, the regex splitter otherwise; the abbreviation
    merge runs on both."""
    global _segmenter
    text = " ".join((text or "").split())
    if not text:
        return []
    if _segmenter is None:
        try:
            import pysbd
            _segmenter = pysbd.Segmenter(language="en", clean=False)
        except Exception as exc:                        # noqa: BLE001
            logger.debug("pysbd unavailable (%s) — regex sentence splitter in use.", exc)
            _segmenter = False
    if _segmenter:
        try:
            return _merge_abbreviations(_segmenter.segment(text))
        except Exception as exc:                        # noqa: BLE001
            logger.debug("pysbd failed on a paragraph (%s) — regex fallback.", exc)
    return _regex_sentences(text)


_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*(?::?-{2,}:?\s*\|?)?\s*$")


def is_markdown_table(text: str) -> bool:
    """True when *text* contains a Markdown pipe table with a header separator row."""
    if not text or "|" not in text:
        return False
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    return any(_MD_TABLE_SEP_RE.match(ln) for ln in lines[:6])


def split_markdown_table_preserving_header(
    table_text: str,
    hard_max: int,
    caption_prefix: str = "",
) -> list[str]:
    """Split a Markdown table exceeding *hard_max* into row-batches that each repeat
    the caption prefix + Markdown column header + separator (+ optional units row)."""
    full = f"{caption_prefix}\n\n{table_text}".strip() if caption_prefix else (table_text or "").strip()
    if not full:
        return []
    if len(full) <= hard_max:
        return [full]

    raw_lines = [ln for ln in (table_text or "").splitlines() if ln.strip()]
    sep_idx = next((i for i, ln in enumerate(raw_lines[:6]) if _MD_TABLE_SEP_RE.match(ln)), -1)
    if sep_idx < 1:
        # Not a structured Markdown table with header + separator; return whole if no rows
        return [full]

    header_end = sep_idx + 1
    # Keep an immediate parenthesized-units subheader row if present, e.g. '| (K) | (uV/K) |'
    if header_end < len(raw_lines):
        next_cells = [c.strip() for c in raw_lines[header_end].strip().strip("|").split("|") if c.strip()]
        if next_cells and all(c.startswith("(") and c.endswith(")") for c in next_cells):
            header_end += 1

    preamble_lines = ([caption_prefix.strip()] if caption_prefix.strip() else []) + raw_lines[:header_end]
    preamble = "\n".join(preamble_lines)
    data_rows = raw_lines[header_end:]
    if not data_rows:
        return [full]

    chunks: list[str] = []
    cur_rows: list[str] = []
    cur_chars = len(preamble)

    for row in data_rows:
        add_len = 1 + len(row)
        if cur_rows and (cur_chars + add_len) > hard_max:
            chunks.append(preamble + "\n" + "\n".join(cur_rows))
            cur_rows = [row]
            cur_chars = len(preamble) + add_len
        else:
            cur_rows.append(row)
            cur_chars += add_len

    if cur_rows:
        chunks.append(preamble + "\n" + "\n".join(cur_rows))
    return chunks


def pack_windows(paragraphs, target: int, hard_max: int) -> list[tuple[str, int, int]]:
    """Pack sentences into windows. Returns (text, page_first, page_last)."""
    out: list[tuple[str, int, int]] = []
    cur: list[str] = []          # sentences in the open window
    cur_pages: list[int] = []
    fresh = 0                    # sentences added since the last close, excluding the carried overlap

    def cur_len():
        return sum(len(x) for x in cur) + max(0, len(cur) - 1)

    def close(overlap=True):
        nonlocal cur, cur_pages, fresh
        if not cur:
            return
        out.append((" ".join(cur), min(cur_pages), max(cur_pages)))
        # one-sentence overlap: the last sentence opens the next window
        cur, cur_pages = ([cur[-1]], [cur_pages[-1]]) if overlap else ([], [])
        fresh = 0

    for para in paragraphs:
        if is_markdown_table(para.text):
            if fresh:
                close(overlap=False)
            else:
                cur, cur_pages, fresh = [], [], 0
            for tbl_chunk in split_markdown_table_preserving_header(para.text, hard_max=hard_max):
                out.append((tbl_chunk, para.page, para.page))
            continue
        # Atomic paragraphs (e.g. [lead-in + $$ formula $$ + where-clause]) stay indivisible
        # so equations are never separated from their symbol definitions, and are not duplicated
        # as a full-block carry overlap into the next window.
        is_atomic = bool(getattr(para, "atomic", False))
        para_units = [" ".join((para.text or "").split())] if is_atomic else sentences(para.text)
        for s in para_units:
            if not s:
                continue
            if len(s) > hard_max:
                # A giant sentence stands alone; whatever is pending closes
                # first (without overlap), a bare carried overlap is dropped.
                if fresh:
                    close(overlap=False)
                else:
                    cur, cur_pages, fresh = [], [], 0
                out.append((s, para.page, para.page))
                continue
            if cur and cur_len() + 1 + len(s) > hard_max:
                close()
                if cur and len(cur[0]) + 1 + len(s) > hard_max:   # the overlap itself is too long to carry
                    cur, cur_pages = [], []
            cur.append(s)
            cur_pages.append(para.page)
            fresh += 1
            if cur_len() >= target:
                close(overlap=not is_atomic)
        # paragraph boundary: a good place to stop once the window is big enough
        if fresh and cur_len() >= 0.7 * target:
            close(overlap=not is_atomic)

    # Flush only new content: after close() the open window is just the
    # carried overlap, and emitting that alone would duplicate the last window's tail.
    if fresh:
        close(overlap=False)
    return out


# ─── Filters ─────────────────────────────────────────────────────────────────

DROP_KINDS = frozenset({"acknowledgements"})


_MATH_QUANT_RE = re.compile(
    r"(\$\$|\\([a-zA-Z]{2,})|[=≈±×≤≥∑∏∫]"
    r"|\b\d+(?:\.\d+)?\s*(?:eV|meV|GeV|keV|K|mK|μK|nm|μm|mm|cm|m|s|ms|ns|fs|ps|Hz|kHz|MHz|GHz|THz|T|mT|Oe|Ohm|%"
    r"|mg/kg|mg/L|mmol/L|μmol/L|μM|nM|mM|mL|μL|g/L|F/g|Wh/kg|W/kg|cm2/Vs|bps|kDa|bp|kb|Mb)\b"
    r"|\b(?:Tc|T_c|Hc|H_c|IC50|EC50|LD50|HR|OR|RR|p\s*[<≤=]\s*0\.\d+|95%\s*CI)\b"
    r"|(?:§+\s*\d+|\b(?:Art|Article|Sec|Section|Clause)\.\s*\d+|\b\d+\s+U\.S\.C\.\s*§?\s*\d+)"
    r"|(?:[\$€£¥]\s*\d+(?:\.\d+)?\s*(?:[MBT]|million|billion|trillion)?\b))"
)

_TOC_DOT_LEADER_RE = re.compile(r"\.{5,}\s*\d+\s*$")
_GARBAGE_PUNCT_SET = frozenset("!@#$%^&*~`<>?|\\")


def _cjk_char_count(s: str) -> int:
    count = 0
    for ch in s:
        cp = ord(ch)
        if (0x4E00 <= cp <= 0x9FFF) or (0x3040 <= cp <= 0x30FF) or (0xAC00 <= cp <= 0xD7AF):
            count += 1
    return count


def is_corrupt_noise(s: str) -> bool:
    """Detect genuine PDF/OCR corruption (replacement floods, ToC dot leaders, symbol gibberish)."""
    if not s or not s.strip():
        return True
    stripped = s.strip()
    if len(stripped) <= 2:
        return True
    if (s.count("\ufffd") / len(s)) > 0.03:
        return True
    if _TOC_DOT_LEADER_RE.search(stripped) and stripped.count(".") >= 8:
        return True
    if "$$" not in stripped:
        noisy_punct = sum(1 for c in stripped if c in _GARBAGE_PUNCT_SET)
        if len(stripped) >= 20 and (noisy_punct / len(stripped)) > 0.16:
            return True
    return False


def is_math_or_quantitative(s: str) -> bool:
    """Detect mathematical formulas, quantitative stats, clinical/financial metrics, or statutory clauses across any field."""
    if not s or is_corrupt_noise(s):
        return False
    return bool(_MATH_QUANT_RE.search(s))


def should_keep_chunk(text: str, min_chars: int = 200, min_alpha: float = 0.6) -> bool:
    """Domain-neutral chunk quality filter.

    Rejects genuine PDF/OCR font-map garbage while preserving mathematical formulas,
    clinical/biomedical endpoints, statutory/legal clauses, financial figures, and
    dense CJK/non-Latin scripts across disciplines.
    """
    if not text or not text.strip():
        return False
    if is_markdown_table(text):
        return True
    if is_corrupt_noise(text):
        return False

    stripped = text.strip()
    # CJK characters carry ~3x information density per character compared to Latin scripts
    effective_len = len(stripped) + (2 * _cjk_char_count(stripped))
    ratio = alpha_ratio(text)

    if is_math_or_quantitative(text):
        if (ratio >= 0.30 or "$$" in stripped) and effective_len >= 12:
            return True

    return effective_len >= min_chars and ratio >= min_alpha


def alpha_ratio(s: str) -> float:
    if not s:
        return 0.0
    return sum(c.isalpha() or c.isspace() or unicodedata.category(c).startswith("L") for c in s) / len(s)


def filter_document(doc: Document, min_alpha: float = 0.6, min_section_chars: int = 200) -> Document:
    """Drop non-evidential acknowledgements and corrupt noise, then merge tiny sections into neighbours."""
    kept: list[Section] = []
    for sec in doc.sections:
        if sec.kind in DROP_KINDS:
            continue
        paras = [
            p for p in sec.paragraphs
            if is_markdown_table(p.text)
            or (
                not is_corrupt_noise(p.text)
                and (
                    alpha_ratio(p.text) >= min_alpha
                    or (is_math_or_quantitative(p.text) and (alpha_ratio(p.text) >= 0.30 or "$$" in p.text))
                )
            )
        ]
        if not paras:
            continue
        kept.append(
            Section(
                sec.heading,
                sec.kind,
                paras,
                discourse_role=getattr(sec, "discourse_role", ""),
                level=getattr(sec, "level", 1),
            )
        )

    merged: list[Section] = []
    pending: list[Paragraph] = []
    for sec in kept:
        sec_len = sum(len(p.text) + 2 * _cjk_char_count(p.text) for p in sec.paragraphs)
        has_structured = any(is_markdown_table(p.text) or is_math_or_quantitative(p.text) for p in sec.paragraphs)
        if sec_len < min_section_chars and not has_structured:
            pending.extend(sec.paragraphs)
            continue
        merged.append(
            Section(
                sec.heading,
                sec.kind,
                pending + sec.paragraphs,
                discourse_role=sec.discourse_role,
                level=sec.level,
            )
        )
        pending = []
    if pending:
        if merged:
            merged[-1].paragraphs.extend(pending)
        else:
            merged.append(Section("", "other", pending))

    abstract = [
        p for p in doc.abstract
        if not is_corrupt_noise(p.text)
        and (alpha_ratio(p.text) >= min_alpha or (is_math_or_quantitative(p.text) and alpha_ratio(p.text) >= 0.30))
    ]
    return Document(
        doc.key,
        doc.title,
        abstract,
        merged,
        doc.figures,
        doc.extraction,
        doc.n_bib,
        formulas=list(getattr(doc, "formulas", [])),
        footnotes=list(getattr(doc, "footnotes", [])),
        front_matter=dict(getattr(doc, "front_matter", {})),
        source_format=getattr(doc, "source_format", "pdf"),
    )


# ─── Document → chunks ───────────────────────────────────────────────────────

@dataclass
class Chunk:
    text: str
    type: str                  # "text" | "caption" | "formula" | "footnote"
    section: str
    section_raw: str
    page_first: int
    page_last: int
    seq: int
    figure_id: str = ""
    figure_kind: str = ""
    figure_label: str = ""
    discourse_role: str = ""
    vlm_readout: str = ""
    has_formula: bool = False
    linked_seqs: str = ""
    footnote_marker: str = ""


_EQ_TAG_SUFFIX_RE = re.compile(
    r"(?:^|\s)\(\s*([A-Za-z]?\d+(?:\.\d+)?[a-z]?)\s*\)\s*(?:\$\$)?\s*$"
)
_EXPLICIT_EQ_ID_RE = re.compile(r"^(?:eq|equation|eqn)[_\-]?([A-Za-z]?\d+(?:\.\d+)?[a-z]?)$", re.IGNORECASE)
_FORMULA_SYM_RE = re.compile(r"\\[A-Za-z]{2,}|[A-Za-zΑ-Ωα-ω][A-Za-z0-9_]*")


def _extract_equation_label(chunk: Chunk) -> str | None:
    txt = (chunk.text or "").strip()
    m_tag = _EQ_TAG_SUFFIX_RE.search(txt)
    if m_tag:
        return m_tag.group(1)
    for raw_id in (chunk.figure_id, chunk.section_raw):
        m_id = _EXPLICIT_EQ_ID_RE.match(str(raw_id or "").strip())
        if m_id:
            return m_id.group(1)
    return None


def _cross_link_chunks(chunks: list[Chunk]) -> None:
    """Populate bidirectional ``linked_seqs`` between prose chunks and referenced figures/tables/equations/footnotes."""
    if len(chunks) < 2:
        return

    chunk_by_seq: dict[int, Chunk] = {c.seq: c for c in chunks}
    artifact_patterns: list[tuple[int, re.Pattern[str]]] = []
    formula_patterns: list[tuple[int, re.Pattern[str]]] = []
    unlabelled_formulas: list[Chunk] = []
    footnotes_by_marker: dict[str, list[int]] = {}
    footnotes_by_page: dict[int, list[int]] = {}

    for c in chunks:
        if c.type == "caption":
            lbl_source = c.figure_label or c.section_raw or (c.text or "")[:60]
            m = re.match(
                r"^(Figure|Fig\.?|Table|Tab\.?)\s*([Ss]?[0-9]+|[IVXivx]+)([A-Za-z])?(?![A-Za-z0-9])",
                lbl_source.strip(),
                re.IGNORECASE,
            )
            if m:
                base_num = re.escape(m.group(2))
                if c.figure_kind == "table" or m.group(1).lower().startswith("tab"):
                    pat = re.compile(
                        rf"\bTab(?:le|les)?\.?\s*(?:[Ss]?[0-9]+\s*(?:,|and|&|[–—\-])\s*)?{base_num}(?:[a-hA-H]|\([a-hA-H]\))?(?![0-9A-Za-z])",
                        re.IGNORECASE,
                    )
                else:
                    pat = re.compile(
                        rf"\bFig(?:ure|ures|s)?\.?\s*(?:[Ss]?[0-9]+\s*(?:,|and|&|[–—\-])\s*)?{base_num}(?:[a-hA-H]|\([a-hA-H]\))?(?![0-9A-Za-z])",
                        re.IGNORECASE,
                    )
                artifact_patterns.append((c.seq, pat))
        elif c.type == "formula":
            eq_lbl = _extract_equation_label(c)
            if eq_lbl:
                esc_eq = re.escape(eq_lbl)
                eq_pat = re.compile(
                    rf"(?:\bEq(?:uation|uations|s)?\.?\s*\(?\s*{esc_eq}\s*\)?(?![0-9A-Za-z])|\(\s*{esc_eq}\s*\))",
                    re.IGNORECASE,
                )
                formula_patterns.append((c.seq, eq_pat))
            else:
                unlabelled_formulas.append(c)
        elif c.type == "footnote":
            if c.footnote_marker:
                footnotes_by_marker.setdefault(c.footnote_marker, []).append(c.seq)
            footnotes_by_page.setdefault(c.page_first, []).append(c.seq)

    links: dict[int, list[int]] = {c.seq: [] for c in chunks}

    def _connect(a: int, b: int) -> None:
        if a == b or a not in links or b not in links:
            return
        if b not in links[a]:
            links[a].append(b)
        if a not in links[b]:
            links[b].append(a)

    text_chunks = [c for c in chunks if c.type == "text"]

    for c in text_chunks:
        txt = c.text or ""
        for art_seq, pat in artifact_patterns:
            if pat.search(txt):
                _connect(c.seq, art_seq)
        for eq_seq, eq_pat in formula_patterns:
            if eq_pat.search(txt):
                _connect(c.seq, eq_seq)
        for m_fn in re.finditer(r"\[fn(\d+)\]|\[\^([^\]]+)\]", txt):
            mk = (m_fn.group(1) or m_fn.group(2) or "").strip()
            for fn_seq in footnotes_by_marker.get(mk, []):
                _connect(c.seq, fn_seq)
        # Same-page numeric/symbol footnote anchor fallback
        for p in range(c.page_first, c.page_last + 1):
            for fn_seq in footnotes_by_page.get(p, []):
                fn_c = chunk_by_seq.get(fn_seq)
                if fn_c is None:
                    continue
                mk = re.escape(fn_c.footnote_marker)
                if mk and re.search(rf"(?<=[a-zA-Z.,;)])\s*{mk}(?=\s|$)", txt):
                    _connect(c.seq, fn_seq)

    # Same-page prose companion fallback for standalone formulas not matched by Eq. (N)
    all_formulas = [c for c in chunks if c.type == "formula"]
    for fc in all_formulas:
        if links.get(fc.seq):
            continue
        same_page_texts = [
            tc for tc in text_chunks
            if tc.page_first <= fc.page_first <= tc.page_last
        ]
        if not same_page_texts:
            continue
        f_syms = {s for s in _FORMULA_SYM_RE.findall(fc.text or "") if len(s) >= 1}
        scored_tc = sorted(
            same_page_texts,
            key=lambda tc: sum(1 for sym in f_syms if sym in (tc.text or "")),
            reverse=True,
        )
        for tc in scored_tc[:2]:
            _connect(tc.seq, fc.seq)

    for c in chunks:
        if links.get(c.seq):
            c.linked_seqs = ",".join(str(x) for x in links[c.seq][:6])


def chunk_document(doc: Document, target: int, hard_max: int,
                   min_chars: int = 200, min_alpha: float = 0.6) -> list[Chunk]:
    doc = filter_document(doc, min_alpha=min_alpha)
    chunks: list[Chunk] = []
    emitted_text_acc: list[str] = []

    def emit_text(paragraphs, kind, heading, role: str):
        for text, p0, p1 in pack_windows(paragraphs, target, hard_max):
            if not should_keep_chunk(text, min_chars=min_chars, min_alpha=min_alpha):
                continue
            has_eq = "$$" in text
            chunks.append(
                Chunk(
                    text,
                    "text",
                    kind,
                    heading,
                    p0,
                    p1,
                    len(chunks),
                    discourse_role=role,
                    has_formula=has_eq,
                )
            )
            emitted_text_acc.append(text)

    if doc.abstract:
        emit_text(doc.abstract, "abstract", "", DiscourseRole.EXECUTIVE_OVERVIEW.value)
    for idx, sec in enumerate(doc.sections):
        role = getattr(sec, "discourse_role", "") or infer_discourse_role(sec.heading, sec.kind, section_index=idx)
        emit_text(sec.paragraphs, sec.kind, sec.heading, role)

    for fig in doc.figures:
        caption_body = (fig.caption or "").strip()
        tbl_md = (getattr(fig, "table_markdown", "") or "").strip()
        vlm_ro = (getattr(fig, "vlm_readout", "") or "").strip()
        if fig.kind == "table" and tbl_md:
            # Avoid duplicating table_markdown when extract_tei already appended it to fig.caption
            prose_caption = caption_body.replace(tbl_md, "").strip()
            prefix = f"{fig.label}: {prose_caption}".rstrip(": ").strip() if prose_caption else fig.label
            tbl_chunks = split_markdown_table_preserving_header(
                tbl_md, hard_max=hard_max, caption_prefix=prefix
            )
            for tc in tbl_chunks:
                if tc.strip():
                    chunks.append(
                        Chunk(
                            tc,
                            "caption",
                            "caption",
                            fig.label,
                            fig.page,
                            fig.page,
                            len(chunks),
                            figure_id=fig.id,
                            figure_kind=fig.kind,
                            figure_label=fig.label,
                            discourse_role=DiscourseRole.ARTIFACT.value,
                        )
                    )
            continue
        text = f"{fig.label}: {caption_body}" if caption_body else fig.label
        if not text.strip():
            continue
        chunks.append(
            Chunk(
                text,
                "caption",
                "caption",
                fig.label,
                fig.page,
                fig.page,
                len(chunks),
                figure_id=fig.id,
                figure_kind=fig.kind,
                figure_label=fig.label,
                discourse_role=DiscourseRole.ARTIFACT.value,
                vlm_readout=vlm_ro,
            )
        )

    joined_prose = "\n".join(emitted_text_acc)
    for form in getattr(doc, "formulas", []):
        f_txt = (form.text or "").strip()
        if f_txt and f_txt not in joined_prose:
            chunks.append(
                Chunk(
                    f_txt,
                    "formula",
                    "formula",
                    form.id,
                    form.page,
                    form.page,
                    len(chunks),
                    figure_id=form.id,
                    discourse_role=DiscourseRole.SUBSTANTIVE_BODY.value,
                    has_formula=True,
                )
            )

    for fn in getattr(doc, "footnotes", []):
        fn_body = (fn.text or "").strip()
        if not fn_body or is_corrupt_noise(fn_body):
            continue
        prefix = f"Footnote [{fn.marker}]: " if fn.marker else "Footnote: "
        chunks.append(
            Chunk(
                prefix + fn_body,
                "footnote",
                "footnote",
                fn.id,
                fn.page,
                fn.page,
                len(chunks),
                discourse_role=DiscourseRole.FOOTNOTE.value,
                footnote_marker=fn.marker,
            )
        )

    _cross_link_chunks(chunks)
    return chunks
