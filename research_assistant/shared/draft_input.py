"""Reading an uploaded draft into text.

The "Cite a draft" tab used to decode the upload inline, outside its try
block, so a Word-exported or Latin-1 file crashed the page with a
UnicodeDecodeError. Every way an upload can be unusable is a DraftInputError
here, with a message the reader can act on.

Streamlit-free: the tab shows the message, this module only decides it.
"""

import io
import os
from pathlib import Path
import re
import zipfile


def sidecar_path(path: str | os.PathLike[str], suffix: str) -> str:
    """Build a sidecar file path alongside *path* without clobbering non-.txt extensions.

    Replaces the stem's extension cleanly regardless of whether *path* ends in
    ``.txt``, ``.md``, ``.tex``, another extension, or no extension at all, and
    never mutates ``.txt`` substrings in parent directory names.
    """
    p = Path(path)
    stem = p.stem if p.suffix else p.name
    candidate = p.with_name(f"{stem}{suffix}")
    if candidate == p:
        candidate = p.with_name(f"{p.name}{suffix}")
    return str(candidate)

NOT_UTF8 = (
    "This file isn't UTF-8 text. Save it as UTF-8 (in Word: Save As → Plain Text → UTF-8) "
    "and upload again."
)
EMPTY = "The draft is empty."


class DraftInputError(ValueError):
    """The draft cannot be used; str() is the message to show the reader."""


def extract_docx_text(data: bytes) -> str:
    """Extract clean UTF-8 prose paragraphs from an OOXML ``.docx`` byte payload."""
    if not data or not data.startswith(b"PK\x03\x04"):
        raise DraftInputError("Invalid .docx file (not a valid Word OOXML archive).")
    try:
        from lxml import etree

        w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        paras: list[str] = []
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            if "word/document.xml" not in zf.namelist():
                raise DraftInputError("Invalid .docx file (missing word/document.xml).")
            root = etree.fromstring(zf.read("word/document.xml"))
        body = root.find(f"{w_ns}body")
        if body is not None:
            for child in body:
                if child.tag != f"{w_ns}p":
                    continue
                txt = " ".join("".join(t.text or "" for t in child.iter(f"{w_ns}t")).split()).strip()
                if txt:
                    paras.append(txt)
    except DraftInputError:
        raise
    except Exception as exc:
        raise DraftInputError(f"Could not read .docx draft: {exc}") from None

    joined = "\n\n".join(paras).strip()
    if not joined:
        raise DraftInputError(EMPTY)
    return joined


def read_draft(name: str, data: bytes) -> str:
    """Decode an uploaded (or pasted) draft.

    *name* is the upload's file name. ``.txt`` and ``.md`` pass through unchanged;
    ``.tex`` is reduced to its body prose by ``tex_to_text``; ``.docx`` is extracted
    via OOXML ``word/document.xml``.
    """
    lower_name = (name or "").lower()
    if lower_name.endswith(".docx") or (data and data.startswith(b"PK\x03\x04")):
        return extract_docx_text(data)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DraftInputError(NOT_UTF8) from None
    if lower_name.endswith(".tex"):
        text = tex_to_text(text)
    if not text.strip():
        raise DraftInputError(EMPTY)
    return text


# --- LaTeX ------------------------------------------------------------------

_DOCUMENT_BODY = re.compile(r"\\begin\{document\}(.*)\\end\{document\}", re.DOTALL)
# A whole-line comment goes with its newline, so it cannot split a paragraph.
_COMMENT_LINE = re.compile(r"^[ \t]*%[^\n]*\n?", re.MULTILINE)
# `\\\\` is consumed first so that `\\\\%` (a line break, then a comment) is not read as `\\%`.
_PERCENT_OR_COMMENT = re.compile(r"(\\\\)|\\%|%[^\n]*")
_DROPPED_ENVIRONMENT = re.compile(
    r"\\begin\{(equation|align|gather|multline|eqnarray|figure|table|tabular|tikzpicture)(\*?)\}.*?\\end\{\1\2\}",
    re.DOTALL,
)
_DISPLAY_BRACKET_MATH = re.compile(r"\\\[.*?\\\]", re.DOTALL)
_DISPLAY_DOLLAR_MATH = re.compile(r"(?<!\\)\$\$.*?(?<!\\)\$\$", re.DOTALL)
# Inline math ($...$ and \(...\)) and kept citation commands (\cite, \citep, \citet
# with optional [...] arguments) are masked before command stripping so math macros
# (\hbar, \neq, \pm, ...) and cite bracket ties ([p.~3]) survive intact.
_INLINE_PAREN_MATH = re.compile(r"\\\(.*?\\\)", re.DOTALL)
_INLINE_DOLLAR_MATH = re.compile(r"(?<!\\)\$(?!\$)(?:\\.|[^$\\])+?(?<!\\)\$", re.DOTALL)
_KEPT_CITE = re.compile(r"\\cite[pt]?(?:\[[^\]]*\])?\{[^}]*\}")
# Non-prose braced metadata, layout, bibliography and footnote commands are dropped whole.
_DROPPED_BRACED = re.compile(
    r"\\(?:label|bibliography|bibliographystyle|footnote|input|include|"
    r"pagestyle|thispagestyle|pagenumbering|vspace\*?|hspace\*?)\{((?:[^{}]|\{[^{}]*\})*)\}"
)
_EQREF = re.compile(r"\\eqref\{([^{}]*)\}")
_CROSSREF = re.compile(r"\\(?:auto|c|C)?ref\{([^{}]*)\}")
# The title may hold one level of braces (\section{On \emph{x}}); rule 6 unwraps them afterwards.
_SECTION = re.compile(r"\\(?:sub){0,2}section\*?\{((?:[^{}]|\{[^{}]*\})*)\}")
# One level of nested braces is allowed (\emph{the {BERT} model}); the inner braces are kept.
_EMPHASIS = re.compile(
    r"\\(?:emph|textbf|textit|texttt|textrm|textsf|textsc|underline)\{((?:[^{}]|\{[^{}]*\})*)\}"
)
_TIE = re.compile(r"(?<!\\)~")
# Any \command with no brace after it. `\cite`, `\citep` and `\citet` are excluded by name, so
# they survive with or without an optional argument (\citep[p. 3]{k}); the (?![A-Za-z*{]) tail
# stops the regex backtracking into half a command name (`\noinden` + `t`) or a starred one.
_BRACELESS_COMMAND = re.compile(r"\\(?!cite[pt]?(?![A-Za-z]))[A-Za-z]+\*?(?![A-Za-z*{])")


def tex_to_text(source: str) -> str:
    """Reduce a LaTeX draft to the prose the citer should see.

    Existing \\cite, \\citep and \\citet commands (and inline math ``$...$`` /
    ``\\(...\\)``) are kept verbatim, so the citer's output is plain text with
    \\cite keys; it is not a compilable .tex file. The rules are applied in this
    order:

    1. keep only the text between \\begin{document} and \\end{document} (when both exist);
    2. drop % comments, keeping \\% as a literal %. Comments are removed before the
       body is cut out, so a commented \\begin{document} or \\end{document} is ignored;
    3. drop equation, align, gather, multline, eqnarray, figure, table, tabular and
       tikzpicture environments (starred forms too), plus display math ``\\[...\\]``
       and ``$$...$$``;
    4. preserve inline math (``$...$`` and ``\\(...\\)``) and ``\\cite`` / ``\\citep`` /
       ``\\citet`` commands intact while cleaning surrounding LaTeX markup;
    5. drop non-prose braced metadata/footnote commands (``\\label``, ``\\bibliography``,
       ``\\bibliographystyle``, ``\\footnote``, ``\\input``, ``\\include``, spacing/page
       style commands) and unwrap ``\\ref`` / ``\\eqref`` cross-references;
    6. turn \\section, \\subsection and \\subsubsection into their title followed by a
       blank line (and set off from the paragraph before it);
    7. unwrap inline text-formatting commands (\\emph, \\textbf, \\textit, \\texttt,
       \\textrm, \\textsf, \\textsc, \\underline), convert ``~`` ties to spaces, and
       drop any remaining braceless \\command;
    8. collapse runs of spaces.
    """
    # Comments go first (rule 2 before rule 1): a commented-out "% \\begin{document}" in the
    # preamble, or "% \\end{document}" after the real one, must not be taken as the body's edge.
    text = source.replace("\x00", "")
    text = _COMMENT_LINE.sub("", text)
    text = _PERCENT_OR_COMMENT.sub(lambda m: m.group(1) or ("%" if m.group(0) == "\\%" else ""), text)
    body = _DOCUMENT_BODY.search(text)
    if body:
        text = body.group(1)
    text = _DROPPED_ENVIRONMENT.sub("", text)
    text = _DISPLAY_BRACKET_MATH.sub("", text)
    text = _DISPLAY_DOLLAR_MATH.sub("", text)

    protected: list[str] = []

    def _stash(span: str, flatten_newlines: bool = False) -> str:
        token = f"\x00P{len(protected)}\x00"
        if flatten_newlines:
            span = re.sub(r"\s*\n\s*", " ", span)
        protected.append(span)
        return token

    text = _INLINE_PAREN_MATH.sub(lambda m: _stash(m.group(0), flatten_newlines=True), text)
    text = _INLINE_DOLLAR_MATH.sub(lambda m: _stash(m.group(0), flatten_newlines=True), text)
    text = _KEPT_CITE.sub(lambda m: _stash(m.group(0)), text)

    previous = None
    while previous != text:
        previous = text
        text = _DROPPED_BRACED.sub("", text)

    text = _EQREF.sub(r"(\1)", text)
    text = _CROSSREF.sub(r"\1", text)

    # Blank line on both sides, so the title is a paragraph of its own; extra blanks collapse in rule 8.
    text = _SECTION.sub(lambda m: "\n\n" + m.group(1) + "\n\n", text)
    previous = None
    while previous != text:  # nested emphasis: \textit{\emph{x}}
        previous = text
        text = _EMPHASIS.sub(r"\1", text)
    text = _TIE.sub(" ", text)
    text = _BRACELESS_COMMAND.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    for idx, span in enumerate(protected):
        text = text.replace(f"\x00P{idx}\x00", span)
    return text


_TRAILING_NEW_CITES_RE = re.compile(r"((?:\s*\\cite[pt]?(?:\[[^\]]*\])?\{[^}]*\})+)\s*([.!?])?\s*$")


def _extract_appended_cite_suffix(original_sent: str, cited_sent: str) -> str | None:
    """Return the newly appended ``\\cite{...}`` block (e.g. ``' \\\\cite{cite_1}'``) or None."""
    if not original_sent or not cited_sent or original_sent.strip() == cited_sent.strip():
        return None
    orig_cites = set(re.findall(r"\\cite[pt]?(?:\[[^\]]*\])?\{[^}]*\}", original_sent))
    m = _TRAILING_NEW_CITES_RE.search(cited_sent.strip())
    if not m:
        all_new = [c for c in re.findall(r"\\cite[pt]?(?:\[[^\]]*\])?\{[^}]*\}", cited_sent) if c not in orig_cites]
        return (" " + "".join(all_new)) if all_new else None
    new_tags = [c.strip() for c in re.findall(r"\\cite[pt]?(?:\[[^\]]*\])?\{[^}]*\}", m.group(1)) if c.strip() not in orig_cites]
    if not new_tags:
        return None
    return " " + " ".join(new_tags)


def _tex_sentence_search_pattern(plain_sentence: str) -> re.Pattern[str] | None:
    """Build a whitespace- and inline-LaTeX-tolerant regex matching *plain_sentence* in raw ``.tex``."""
    words = [w.strip(".,;:!?()[]{}") for w in plain_sentence.split()]
    words = [w for w in words if len(w) >= 2 and not w.startswith("\\cite")]
    if len(words) < 3:
        return None
    # Anchor on opening 2 words and closing 2 words of the sentence up to its terminal punctuation
    anchors = words[:2] + words[-2:] if len(words) >= 4 else words
    sep = r"(?:[^\n%]|\n(?!\s*\n)){0,240}?"
    pat_parts = [re.escape(w) for w in anchors[:2]]
    if len(anchors) > 2:
        tail_parts = [re.escape(w) for w in anchors[2:]]
        core = r"(?:[\s~{}]|\\[A-Za-z]+\{?)+?".join(pat_parts) + sep + r"(?:[\s~{}]|\\[A-Za-z]+\{?)+?".join(tail_parts)
    else:
        core = r"(?:[\s~{}]|\\[A-Za-z]+\{?)+?".join(pat_parts)
    full = core + r"\}*\s*([.!?])"
    try:
        return re.compile(full)
    except re.error:
        return None


def reconstruct_cited_tex(original_tex: str, sentence_pairs: list[tuple[str, str]]) -> str:
    """Splice newly inserted ``\\cite{...}`` commands into *original_tex* without stripping math, tables, or preamble."""
    if not original_tex or not sentence_pairs:
        return original_tex

    masked_blocks: list[str] = []

    def _mask(m: re.Match[str]) -> str:
        tok = f"\x00TEXMASK{len(masked_blocks)}\x00"
        masked_blocks.append(m.group(0))
        return tok

    # Separate preamble / postamble if \begin{document}...\end{document} exists so preamble macros are untouched
    doc_m = _DOCUMENT_BODY.search(original_tex)
    if doc_m:
        prefix = original_tex[: doc_m.start(1)]
        work = original_tex[doc_m.start(1) : doc_m.end(1)]
        suffix = original_tex[doc_m.end(1) :]
    else:
        prefix, work, suffix = "", original_tex, ""

    # Mask comments, floats/math environments, display math, footnotes, and section headers
    work = re.sub(r"(?<!\\)%[^\n]*", _mask, work)
    work = _DROPPED_ENVIRONMENT.sub(_mask, work)
    work = _DISPLAY_BRACKET_MATH.sub(_mask, work)
    work = _DISPLAY_DOLLAR_MATH.sub(_mask, work)
    work = _DROPPED_BRACED.sub(_mask, work)
    work = _SECTION.sub(_mask, work)

    cursor = 0
    for orig_s, cited_s in sentence_pairs:
        cite_sfx = _extract_appended_cite_suffix(orig_s, cited_s)
        if not cite_sfx:
            continue
        # Fast exact substring match first
        exact_s = orig_s.strip()
        idx = work.find(exact_s, cursor)
        if idx != -1:
            end_idx = idx + len(exact_s)
            if exact_s[-1] in ".!?":
                replaced = exact_s[:-1] + cite_sfx + exact_s[-1]
            else:
                replaced = exact_s + cite_sfx
            work = work[:idx] + replaced + work[end_idx:]
            cursor = idx + len(replaced)
            continue

        # Markup-tolerant regex match across \emph{}, \textbf{}, ~, and line wraps
        pat = _tex_sentence_search_pattern(exact_s)
        if pat is not None:
            m = pat.search(work, cursor) or pat.search(work)
            if m is not None:
                punct = m.group(1)
                span_txt = m.group(0)
                replaced = span_txt[:-len(punct)] + cite_sfx + punct
                work = work[: m.start()] + replaced + work[m.end() :]
                cursor = m.start() + len(replaced)

    for idx_m in range(len(masked_blocks) - 1, -1, -1):
        work = work.replace(f"\x00TEXMASK{idx_m}\x00", masked_blocks[idx_m])
    return prefix + work + suffix


def reconstruct_cited_docx(original_docx_bytes: bytes, sentence_pairs: list[tuple[str, str]]) -> bytes:
    """Splice newly inserted ``\\cite{...}`` commands into *original_docx_bytes* preserving OOXML layout."""
    if not original_docx_bytes or not sentence_pairs:
        return original_docx_bytes
    from lxml import etree

    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    xml_space = "{http://www.w3.org/XML/1998/namespace}space"

    edits: list[tuple[str, str]] = []
    for orig_s, cited_s in sentence_pairs:
        sfx = _extract_appended_cite_suffix(orig_s, cited_s)
        if sfx:
            edits.append((orig_s.strip(), sfx))
    if not edits:
        return original_docx_bytes

    with zipfile.ZipFile(io.BytesIO(original_docx_bytes), "r") as zin:
        entries = {name: zin.read(name) for name in zin.namelist()}

    if "word/document.xml" not in entries:
        return original_docx_bytes

    root = etree.fromstring(entries["word/document.xml"])
    p_nodes = list(root.iter(f"{w_ns}p"))

    for orig_s, cite_sfx in edits:
        core_no_punct = orig_s[:-1].strip() if (orig_s and orig_s[-1] in ".!?") else orig_s
        if not core_no_punct:
            continue
        for p_el in p_nodes:
            t_nodes = list(p_el.iter(f"{w_ns}t"))
            if not t_nodes:
                continue
            full_p = "".join(t.text or "" for t in t_nodes)
            norm_p = " ".join(full_p.split())
            if core_no_punct not in norm_p and orig_s not in norm_p:
                continue
            # Locate character offset in raw full_p
            pos = full_p.find(orig_s)
            if pos != -1:
                insert_at = pos + len(orig_s) - (1 if orig_s[-1] in ".!?" else 0)
            else:
                pos_c = full_p.find(core_no_punct)
                if pos_c == -1:
                    continue
                insert_at = pos_c + len(core_no_punct)
            running = 0
            for t_el in t_nodes:
                t_txt = t_el.text or ""
                nxt = running + len(t_txt)
                if running <= insert_at <= nxt:
                    rel = insert_at - running
                    t_el.text = t_txt[:rel] + cite_sfx + t_txt[rel:]
                    t_el.set(xml_space, "preserve")
                    break
                running = nxt
            break

    entries["word/document.xml"] = etree.tostring(root, xml_declaration=True, encoding="UTF-8")
    out_buf = io.BytesIO()
    with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, payload in entries.items():
            zout.writestr(name, payload)
    return out_buf.getvalue()
