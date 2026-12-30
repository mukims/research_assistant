"""Corpus-grade parsers for LaTeX (.tex), Markdown (.md), and Plain Text (.txt).

Unlike ``draft_input.tex_to_text`` (which strips equations, tables, and footnotes
from user drafts before citation insertion), these parsers preserve mathematical
equations in-flow as ``$$ ... $$``, retain footnotes as structured ``FootnoteItem``
records with inline anchors, and convert LaTeX ``tabular`` / Markdown tables into
first-class ``Figure(kind="table")`` entries.
"""

from __future__ import annotations

import os
import re

from research_assistant.shared.extract import (
    _BIB_HEAD,
    Document,
    Figure,
    Paragraph,
    Section,
    SectionHierarchyTracker,
    normalise_section_kind,
)
from research_assistant.shared.universal_schema import (
    FootnoteItem,
    infer_discourse_role,
    is_numbered_section_heading,
    should_stitch_formula_with_next,
    should_stitch_formula_with_prev,
    split_inline_abstract_prefix,
)

_TEX_COMMENT_LINE = re.compile(r"^[ \t]*%[^\n]*\n?", re.MULTILINE)
_TEX_INLINE_COMMENT = re.compile(r"(\\\\)|\\%|%[^\n]*")
_TEX_DOC_BODY = re.compile(r"\\begin\{document\}(.*?)\\end\{document\}", re.DOTALL)
_TEX_TITLE = re.compile(r"\\title(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}", re.DOTALL)
_TEX_ABSTRACT_ENV = re.compile(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", re.DOTALL)
_TEX_ABSTRACT_CMD = re.compile(r"\\abstract\{((?:[^{}]|\{[^{}]*\})*)\}", re.DOTALL)
_TEX_BIB_ENV = re.compile(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", re.DOTALL)
_TEX_BIB_CMD = re.compile(r"\\(?:bibliography|printbibliography)(?:\[[^\]]*\])?(?:\{[^}]*\})?")
_TEX_MATH_ENV = re.compile(
    r"\\begin\{(equation|align|gather|multline|eqnarray)(\*?)\}(.*?)\\end\{\1\2\}",
    re.DOTALL,
)
_TEX_BRACKET_MATH = re.compile(r"\\\[(.*?)\\\]", re.DOTALL)
_TEX_TABLE_ENV = re.compile(r"\\begin\{table\*?\}(?:\[[^\]]*\])?(.*?)\\end\{table\*?\}", re.DOTALL)
_TEX_FIG_ENV = re.compile(r"\\begin\{figure\*?\}(?:\[[^\]]*\])?(.*?)\\end\{figure\*?\}", re.DOTALL)
_TEX_TABULAR_ENV = re.compile(r"\\begin\{tabular\*?\}(?:\{[^}]*\})?\{[^}]*\}(.*?)\\end\{tabular\*?\}", re.DOTALL)
_TEX_CAPTION = re.compile(r"\\caption(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}", re.DOTALL)
_TEX_LABEL = re.compile(r"\\label\{([^{}]*)\}")
_TEX_SECTION = re.compile(
    r"\\(section|subsection|subsubsection|paragraph)\*?(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}"
)
_TEX_EMPH = re.compile(
    r"\\(?:emph|textbf|textit|texttt|textrm|textsf|textsc|underline)\{((?:[^{}]|\{[^{}]*\})*)\}"
)
_TEX_DROP_CMD = re.compile(
    r"\\(?:maketitle|tableofcontents|newpage|clearpage|pagebreak|noindent|"
    r"centering|raggedright|small|footnotesize|scriptsize|large|Large|LARGE)\b\*?"
)
_TEX_DROP_BRACED = re.compile(
    r"\\(?:bibliographystyle|pagestyle|thispagestyle|pagenumbering|vspace\*?|hspace\*?|"
    r"usepackage|documentclass|author|affiliation|affil|email|date|thanks)\{((?:[^{}]|\{[^{}]*\})*)\}"
)
_TEX_REF = re.compile(r"\\(?:eq|auto|c|C)?ref\{([^{}]*)\}")


def _clean_tex_prose(text: str) -> str:
    s = _TEX_DROP_CMD.sub(" ", text)
    s = _TEX_DROP_BRACED.sub(" ", s)
    s = _TEX_REF.sub(r"(\1)", s)
    for _ in range(2):
        s = _TEX_EMPH.sub(r"\1", s)
    s = s.replace("~", " ")
    return " ".join(s.split()).strip()


def _tabular_to_markdown(tabular_body: str) -> str:
    body = re.sub(r"\\(?:hline|toprule|midrule|bottomrule|cline\{[^}]*\})", "", tabular_body)
    raw_rows = [r.strip() for r in body.split("\\\\") if r.strip()]
    rows: list[list[str]] = []
    for rr in raw_rows:
        cells = [_clean_tex_prose(c).replace("|", "\\|") for c in rr.split("&")]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    ncols = max(len(r) for r in rows)
    norm = [r + [""] * (ncols - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(norm[0]) + " |",
        "| " + " | ".join(["---"] * ncols) + " |",
    ]
    for r in norm[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _extract_tex_footnotes(text: str) -> tuple[str, list[FootnoteItem]]:
    """Extract nested ``\\footnote{...}`` calls while inserting ``[fnN]`` markers in prose."""
    footnotes: list[FootnoteItem] = []
    out: list[str] = []
    i = 0
    n = len(text)
    token = "\\footnote{"
    while i < n:
        pos = text.find(token, i)
        if pos == -1:
            out.append(text[i:])
            break
        out.append(text[i:pos])
        brace_start = pos + len(token) - 1
        depth = 0
        j = brace_start
        while j < n:
            ch = text[j]
            if ch == "{" and (j == 0 or text[j - 1] != "\\"):
                depth += 1
            elif ch == "}" and (j == 0 or text[j - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth == 0 and j < n:
            fn_raw = text[brace_start + 1 : j]
            fn_clean = _clean_tex_prose(fn_raw)
            idx = len(footnotes) + 1
            marker = f"fn{idx}"
            if fn_clean:
                footnotes.append(FootnoteItem(id=f"fn_{idx}", marker=str(idx), text=fn_clean, page=0))
                out.append(f" [{marker}]")
            i = j + 1
        else:
            out.append(text[pos : pos + len(token)])
            i = pos + len(token)
    return "".join(out), footnotes


def _build_paragraphs_preserving_atomic_math(raw_block: str, page: int = 0) -> list[Paragraph]:
    """Split a section's text on blank lines while keeping equations bound to their definitions."""
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", raw_block) if p.strip()]
    paras: list[Paragraph] = []
    idx = 0
    while idx < len(raw_paras):
        cur = _clean_tex_prose(raw_paras[idx])
        if not cur:
            idx += 1
            continue
        is_formula_block = cur.startswith("$$") and cur.endswith("$$")
        if is_formula_block and paras and should_stitch_formula_with_prev(paras[-1].text):
            merged = f"{paras[-1].text} {cur}"
            if idx + 1 < len(raw_paras):
                nxt = _clean_tex_prose(raw_paras[idx + 1])
                if nxt and should_stitch_formula_with_next(nxt):
                    merged = f"{merged} {nxt}"
                    idx += 1
            paras[-1] = Paragraph(merged, page=page, atomic=True)
            idx += 1
            continue
        has_inline_display = "$$" in cur
        paras.append(Paragraph(cur, page=page, atomic=has_inline_display))
        idx += 1
    return paras


def parse_tex_document(source: str, key: str, fallback_title: str = "") -> Document:
    """Parse a LaTeX source document into a canonical ``Document``."""
    cleaned = (source or "").replace("\x00", "")
    cleaned = _TEX_COMMENT_LINE.sub("", cleaned)
    cleaned = _TEX_INLINE_COMMENT.sub(
        lambda m: m.group(1) or ("%" if m.group(0) == "\\%" else ""),
        cleaned,
    )

    title_m = _TEX_TITLE.search(cleaned)
    title = _clean_tex_prose(title_m.group(1)) if title_m else (fallback_title or key)

    body_m = _TEX_DOC_BODY.search(cleaned)
    body = body_m.group(1) if body_m else cleaned

    n_bib = len(re.findall(r"\\bibitem\b", body))
    body = _TEX_BIB_ENV.sub("", body)
    body = _TEX_BIB_CMD.sub("", body)

    abstract_paras: list[Paragraph] = []
    abs_m = _TEX_ABSTRACT_ENV.search(body) or _TEX_ABSTRACT_CMD.search(body)
    if abs_m:
        abs_txt = _clean_tex_prose(abs_m.group(1))
        if abs_txt:
            abstract_paras.append(Paragraph(abs_txt, page=0))
        body = body[: abs_m.start()] + "\n\n" + body[abs_m.end() :]

    figures: list[Figure] = []

    def _consume_table(match: re.Match[str]) -> str:
        inner = match.group(1)
        cap_m = _TEX_CAPTION.search(inner)
        caption = _clean_tex_prose(cap_m.group(1)) if cap_m else ""
        tab_m = _TEX_TABULAR_ENV.search(inner)
        tbl_md = _tabular_to_markdown(tab_m.group(1)) if tab_m else ""
        idx = sum(1 for f in figures if f.kind == "table") + 1
        lbl_m = _TEX_LABEL.search(inner)
        fid = lbl_m.group(1) if lbl_m else f"tab_{idx}"
        figures.append(
            Figure(
                id=fid,
                kind="table",
                label=f"Table {idx}",
                caption=caption,
                page=0,
                bbox=None,
                table_markdown=tbl_md,
            )
        )
        return "\n\n"

    def _consume_figure(match: re.Match[str]) -> str:
        inner = match.group(1)
        cap_m = _TEX_CAPTION.search(inner)
        caption = _clean_tex_prose(cap_m.group(1)) if cap_m else ""
        idx = sum(1 for f in figures if f.kind == "figure") + 1
        lbl_m = _TEX_LABEL.search(inner)
        fid = lbl_m.group(1) if lbl_m else f"fig_{idx}"
        if caption:
            figures.append(
                Figure(
                    id=fid,
                    kind="figure",
                    label=f"Figure {idx}",
                    caption=caption,
                    page=0,
                    bbox=None,
                )
            )
        return "\n\n"

    body = _TEX_TABLE_ENV.sub(_consume_table, body)
    body = _TEX_FIG_ENV.sub(_consume_figure, body)

    # Convert display math environments into in-flow $$ ... $$ paragraphs
    def _math_repl(match: re.Match[str]) -> str:
        raw_math = match.group(3)
        lbl_m = _TEX_LABEL.search(raw_math)
        lbl_tag = f" ({lbl_m.group(1)})" if lbl_m else ""
        stripped = _TEX_LABEL.sub("", raw_math).strip()
        flat_math = " ".join(stripped.split())
        return f"\n\n$$ {flat_math} $${lbl_tag}\n\n" if flat_math else ""

    body = _TEX_MATH_ENV.sub(_math_repl, body)
    body = _TEX_BRACKET_MATH.sub(
        lambda m: f"\n\n$$ {' '.join(m.group(1).split())} $$\n\n" if m.group(1).strip() else "",
        body,
    )

    body, footnotes = _extract_tex_footnotes(body)

    # Split along \section / \subsection headings
    sections: list[Section] = []
    matches = list(_TEX_SECTION.finditer(body))
    if not matches:
        paras = _build_paragraphs_preserving_atomic_math(body, page=0)
        if paras:
            sections.append(Section("", "other", paras, level=1))
    else:
        lead_text = body[: matches[0].start()].strip()
        if lead_text:
            lead_paras = _build_paragraphs_preserving_atomic_math(lead_text, page=0)
            if lead_paras:
                sections.append(Section("", "other", lead_paras, level=1))
        level_map = {"section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4}
        sec_tracker = SectionHierarchyTracker()
        for i, m in enumerate(matches):
            cmd_name = m.group(1).lower()
            heading = _clean_tex_prose(m.group(2))
            if _BIB_HEAD.match(heading):
                break
            start = m.end()
            end = matches[i + 1].start() if (i + 1) < len(matches) else len(body)
            sec_body = body[start:end]
            paras = _build_paragraphs_preserving_atomic_math(sec_body, page=0)
            if not paras:
                continue
            raw_lvl = level_map.get(cmd_name, 1)
            kind, eff_lvl = sec_tracker.resolve(heading, explicit_level=raw_lvl)
            if kind == "abstract" and not abstract_paras:
                abstract_paras = paras
                continue
            role = infer_discourse_role(heading, kind, section_index=len(sections), total_sections=len(matches))
            sections.append(
                Section(
                    heading=heading,
                    kind=kind,
                    paragraphs=paras,
                    discourse_role=role,
                    level=eff_lvl,
                )
            )

    return Document(
        key=key,
        title=title,
        abstract=abstract_paras,
        sections=sections,
        figures=figures,
        extraction="tex",
        n_bib=n_bib,
        footnotes=footnotes,
        source_format="tex",
    )


_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_MD_FOOTNOTE_DEF_RE = re.compile(r"^\[\^([^\]]+)\]:\s*(.+?)(?=\n\[\^|\n\s*\n|\Z)", re.MULTILINE | re.DOTALL)


def parse_markdown_or_text_document(
    source: str,
    key: str,
    source_format: str = "md",
    fallback_title: str = "",
) -> Document:
    """Parse a Markdown (.md) or Plain Text (.txt) document into a canonical ``Document``."""
    text = (source or "").replace("\x00", "").replace("\r\n", "\n")

    footnotes: list[FootnoteItem] = []

    def _collect_md_fn(match: re.Match[str]) -> str:
        marker = match.group(1).strip()
        fn_body = " ".join(match.group(2).split()).strip()
        if fn_body:
            footnotes.append(
                FootnoteItem(
                    id=f"fn_{len(footnotes) + 1}",
                    marker=marker,
                    text=fn_body,
                    page=0,
                )
            )
        return ""

    text = _MD_FOOTNOTE_DEF_RE.sub(_collect_md_fn, text)

    title = fallback_title or os.path.splitext(key)[0]
    abstract_paras: list[Paragraph] = []
    sections: list[Section] = []

    if source_format == "md" and _MD_HEADING_RE.search(text):
        matches = list(_MD_HEADING_RE.finditer(text))
        # First H1 serves as document title if present at the top
        start_idx = 0
        if matches and len(matches[0].group(1)) == 1 and matches[0].start() < 80:
            title = matches[0].group(2).strip()
            lead_end = matches[1].start() if len(matches) > 1 else len(text)
            lead_body = text[matches[0].end() : lead_end].strip()
            start_idx = 1
            if lead_body:
                lead_blocks = [b.strip() for b in re.split(r"\n\s*\n", lead_body) if b.strip()]
                rem_blocks: list[str] = []
                for b in lead_blocks:
                    inline_abs = split_inline_abstract_prefix(b.strip("*_ "))
                    if inline_abs and not abstract_paras:
                        abstract_paras.append(Paragraph(" ".join(inline_abs.split()), page=0))
                    else:
                        rem_blocks.append(b)
                if rem_blocks:
                    sections.append(
                        Section(
                            heading="",
                            kind="other",
                            paragraphs=[Paragraph(" ".join(x.split()), page=0) for x in rem_blocks],
                            level=1,
                        )
                    )

        base_lvl = min((len(matches[k].group(1)) for k in range(start_idx, len(matches))), default=1)
        md_tracker = SectionHierarchyTracker()
        for i in range(start_idx, len(matches)):
            m = matches[i]
            lvl = max(1, len(m.group(1)) - base_lvl + 1)
            heading = m.group(2).strip()
            if _BIB_HEAD.match(heading):
                break
            b_start = m.end()
            b_end = matches[i + 1].start() if (i + 1) < len(matches) else len(text)
            sec_raw = text[b_start:b_end].strip()
            if not sec_raw:
                continue
            raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", sec_raw) if b.strip()]
            paras: list[Paragraph] = []
            for rb in raw_blocks:
                if "|" in rb and "---" in rb:
                    paras.append(Paragraph(rb, page=0, atomic=True))
                else:
                    paras.append(Paragraph(" ".join(rb.split()), page=0, atomic=("$$" in rb)))
            kind, eff_lvl = md_tracker.resolve(heading, explicit_level=lvl)
            if kind == "abstract" and not abstract_paras:
                abstract_paras = paras
                continue
            role = infer_discourse_role(heading, kind, section_index=len(sections), total_sections=len(matches))
            sections.append(Section(heading=heading, kind=kind, paragraphs=paras, discourse_role=role, level=eff_lvl))
    else:
        # Plain text (.txt) or unheaded Markdown: detect visual section headers and inline abstracts
        raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
        cur_heading = ""
        cur_paras: list[Paragraph] = []

        def _flush_sec() -> None:
            nonlocal abstract_paras
            if not cur_paras:
                return
            kind = normalise_section_kind(cur_heading)
            if kind == "abstract" and not abstract_paras:
                abstract_paras = list(cur_paras)
            else:
                role = infer_discourse_role(cur_heading, kind, section_index=len(sections))
                sections.append(Section(cur_heading, kind, list(cur_paras), discourse_role=role, level=1))
            cur_paras.clear()

        for b_idx, block in enumerate(raw_blocks):
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            first_line = lines[0] if lines else ""
            if b_idx == 0 and len(lines) == 1 and len(first_line) < 160 and not first_line.endswith("."):
                title = first_line
                continue
            if len(lines) == 1 and _BIB_HEAD.match(first_line):
                _flush_sec()
                break
            if (
                len(lines) == 1
                and len(first_line) <= 100
                and not first_line.endswith(".")
                and (
                    is_numbered_section_heading(first_line)
                    or normalise_section_kind(first_line) != "other"
                    or (first_line.isupper() and len(first_line) >= 4)
                )
            ):
                _flush_sec()
                cur_heading = first_line
                continue

            joined = " ".join(lines)
            inline_abs = split_inline_abstract_prefix(joined)
            if inline_abs and not abstract_paras and b_idx <= 4:
                abstract_paras.append(Paragraph(inline_abs, page=0))
                continue
            cur_paras.append(Paragraph(joined, page=0, atomic=("$$" in joined)))

        _flush_sec()

    return Document(
        key=key,
        title=title,
        abstract=abstract_paras,
        sections=sections,
        figures=[],
        extraction=source_format,
        n_bib=0,
        footnotes=footnotes,
        source_format=source_format,
    )
