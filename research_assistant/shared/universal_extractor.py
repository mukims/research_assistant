"""Universal format-agnostic document extractor.

Routes PDFs (digital, scanned, hybrid), raw scan images (.png, .jpg, .tiff),
Word documents (.docx), web articles (.html), LaTeX manuscripts (.tex),
Markdown (.md), and plain text (.txt) into the canonical ``Document`` schema.
"""

from __future__ import annotations

import os
import re
import tempfile
import zipfile

from research_assistant import config
from research_assistant.shared.extract import (
    _BIB_HEAD,
    Document,
    Figure,
    Formula,
    Paragraph,
    Section,
    SectionHierarchyTracker,
    extract as legacy_extract_pdf,
    is_running_header,
    normalise_section_kind,
)
from research_assistant.shared.log import get_logger
from research_assistant.shared.tex_corpus import (
    parse_markdown_or_text_document,
    parse_tex_document,
)
from research_assistant.shared.universal_schema import (
    FootnoteItem,
    infer_discourse_role,
    is_valid_decoded_formula,
    normalize_pdf_math_glyphs,
    should_stitch_formula_with_next,
    should_stitch_formula_with_prev,
    split_inline_abstract_prefix,
)

logger = get_logger("universal_extractor")

SUPPORTED_CORPUS_EXTENSIONS: tuple[str, ...] = (
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
    ".tif",
    ".docx",
    ".html",
    ".htm",
    ".md",
    ".txt",
    ".tex",
)

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".tiff", ".tif"})
_DOCLING_GENERIC_CONVERTER = None


def detect_document_format(path_or_name: str, head_bytes: bytes | None = None) -> str | None:
    """Identify canonical format ('pdf', 'image', 'docx', 'html', 'tex', 'md', 'txt') or None."""
    ext = os.path.splitext((path_or_name or "").strip().lower())[1]
    raw = head_bytes
    if raw is None and path_or_name and os.path.isfile(path_or_name):
        try:
            with open(path_or_name, "rb") as fh:
                raw = fh.read(2048)
        except OSError:
            raw = b""
    raw = raw or b""

    # 1. Magic-byte detection
    if raw.startswith(b"%PDF-") or b"%PDF-" in raw[:1024]:
        return "pdf"
    if raw.startswith(b"\x89PNG\r\n\x1a\n") or raw.startswith(b"\xff\xd8\xff") or raw.startswith((b"II*\x00", b"MM\x00*")):
        return "image"
    if raw.startswith(b"PK\x03\x04"):
        if ext == ".docx":
            return "docx"
        # Inspect OOXML zip signature when extension was stripped
        if path_or_name and os.path.isfile(path_or_name):
            try:
                with zipfile.ZipFile(path_or_name) as zf:
                    if "word/document.xml" in zf.namelist():
                        return "docx"
            except Exception:
                pass
        return None

    # 2. Reject binary payloads claiming a text extension
    if b"\x00" in raw[:512] and ext in (".html", ".htm", ".tex", ".md", ".txt"):
        return None

    # 3. Extension + content sniffing for text formats
    if ext in _IMAGE_EXTS:
        return "image"
    if ext == ".pdf":
        return "pdf" if not raw else None
    if ext == ".docx":
        return "docx" if not raw else None
    if ext in (".html", ".htm"):
        return "html"
    if ext == ".tex":
        return "tex"
    if ext == ".md":
        return "md"
    if ext == ".txt":
        return "txt"

    if raw:
        try:
            sample = raw.decode("utf-8-sig", errors="strict").lstrip()
        except UnicodeDecodeError:
            return None
        low = sample[:400].lower()
        if low.startswith("<!doctype html") or low.startswith("<html"):
            return "html"
        if "\\documentclass" in sample[:400] or "\\begin{document}" in sample[:600]:
            return "tex"
        if sample.strip():
            return "txt"

    return None


def _get_generic_docling_converter():
    global _DOCLING_GENERIC_CONVERTER
    if _DOCLING_GENERIC_CONVERTER is not None:
        return _DOCLING_GENERIC_CONVERTER
    from docling.document_converter import DocumentConverter

    _DOCLING_GENERIC_CONVERTER = DocumentConverter()
    return _DOCLING_GENERIC_CONVERTER


def _docling_doc_to_canonical(doc, key: str, source_format: str) -> Document:
    """Convert a non-PDF DoclingDocument (DOCX / HTML) into a canonical ``Document``."""
    sections: list[Section] = []
    abstract: list[Paragraph] = []
    footnotes: list[FootnoteItem] = []
    formulas: list[Formula] = []
    figures: list[Figure] = []

    title = getattr(doc, "name", "") or os.path.splitext(key)[0]
    title_set = False
    cur_heading = ""
    cur_lvl: int | None = None
    sec_tracker = SectionHierarchyTracker()
    cur_paras: list[Paragraph] = []
    in_bib = False
    n_bib = 0
    open_formula = False

    def _close() -> None:
        nonlocal abstract, open_formula
        open_formula = False
        if not cur_paras:
            return
        kind, eff_lvl = sec_tracker.resolve(cur_heading, explicit_level=cur_lvl)
        if kind == "abstract" and not abstract:
            abstract = list(cur_paras)
        else:
            role = infer_discourse_role(cur_heading, kind, section_index=len(sections))
            sections.append(Section(cur_heading, kind, list(cur_paras), discourse_role=role, level=eff_lvl))
        cur_paras.clear()

    for item, _lvl in doc.iterate_items():
        lbl = str(getattr(item, "label", "")).lower()
        if "reference" in lbl:
            n_bib += 1
            continue
        if any(s in lbl for s in ("page_header", "page_footer", "caption")):
            continue
        txt = (getattr(item, "text", "") or getattr(item, "orig", "") or "").strip()
        if "footnote" in lbl:
            if txt:
                footnotes.append(
                    FootnoteItem(id=f"fn_{len(footnotes) + 1}", marker=str(len(footnotes) + 1), text=txt, page=0)
                )
            continue
        if "formula" in lbl:
            f_clean = txt if is_valid_decoded_formula(txt) else normalize_pdf_math_glyphs(txt)
            if f_clean and not in_bib:
                formulas.append(Formula(id=f"formula_{len(formulas)}", text=f_clean, page=0))
                eq_str = f"$$ {f_clean} $$"
                if cur_paras and should_stitch_formula_with_prev(cur_paras[-1].text):
                    cur_paras[-1] = Paragraph(f"{cur_paras[-1].text} {eq_str}", 0, atomic=True)
                else:
                    cur_paras.append(Paragraph(eq_str, 0, atomic=True))
                open_formula = True
            continue
        if "title" in lbl and not title_set and txt:
            title = txt
            title_set = True
            continue
        if "section_header" in lbl:
            if not txt or is_running_header(txt):
                continue
            if _BIB_HEAD.match(txt):
                _close()
                in_bib = True
                continue
            if not title_set and not cur_paras and not sections and normalise_section_kind(txt) == "other":
                title = txt
                title_set = True
                continue
            in_bib = False
            _close()
            cur_heading = txt
            raw_hlvl = getattr(item, "level", None)
            cur_lvl = int(raw_hlvl) if isinstance(raw_hlvl, int) and raw_hlvl >= 1 else None
            continue
        if not txt or in_bib:
            if in_bib and txt:
                n_bib += 1
            continue
        inline_abs = split_inline_abstract_prefix(txt)
        if inline_abs and not abstract and len(sections) == 0:
            abstract.append(Paragraph(inline_abs, 0))
            continue
        if open_formula and cur_paras and should_stitch_formula_with_next(txt):
            cur_paras[-1] = Paragraph(f"{cur_paras[-1].text} {txt}", 0, atomic=True)
            open_formula = False
            continue
        open_formula = False
        cur_paras.append(Paragraph(txt, 0))

    _close()

    for j, tbl in enumerate(getattr(doc, "tables", [])):
        tid = getattr(tbl, "self_ref", None) or f"tab_{j}"
        cap = ""
        if hasattr(tbl, "caption_text"):
            try:
                cap = tbl.caption_text(doc) or ""
            except Exception:
                cap = ""
        try:
            tbl_md = tbl.export_to_markdown(doc) or ""
        except Exception:
            tbl_md = ""
        if tbl_md or cap:
            figures.append(
                Figure(
                    id=tid,
                    kind="table",
                    label=f"Table {j + 1}",
                    caption=cap,
                    page=0,
                    bbox=None,
                    table_markdown=tbl_md,
                )
            )

    return Document(
        key=key,
        title=title,
        abstract=abstract,
        sections=sections,
        figures=figures,
        extraction=f"docling_{source_format}",
        n_bib=n_bib,
        formulas=formulas,
        footnotes=footnotes,
        source_format=source_format,
    )


def _extract_docx_fallback(path: str, key: str) -> Document:
    """Lightweight stdlib+lxml fallback for .docx when Docling is unavailable."""
    from lxml import etree

    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    sections: list[Section] = []
    abstract: list[Paragraph] = []
    footnotes: list[FootnoteItem] = []
    figures: list[Figure] = []
    title = os.path.splitext(key)[0]
    cur_heading = ""
    cur_lvl: int | None = None
    sec_tracker = SectionHierarchyTracker()
    cur_paras: list[Paragraph] = []

    def _flush() -> None:
        nonlocal abstract
        if not cur_paras:
            return
        kind, eff_lvl = sec_tracker.resolve(cur_heading, explicit_level=cur_lvl)
        if kind == "abstract" and not abstract:
            abstract = list(cur_paras)
        else:
            role = infer_discourse_role(cur_heading, kind, section_index=len(sections))
            sections.append(Section(cur_heading, kind, list(cur_paras), discourse_role=role, level=eff_lvl))
        cur_paras.clear()

    with zipfile.ZipFile(path) as zf:
        xml_bytes = zf.read("word/document.xml")
        root = etree.fromstring(xml_bytes)
        body = root.find(f"{w_ns}body")
        if body is not None:
            for child in body:
                if child.tag == f"{w_ns}p":
                    txt = "".join(t.text or "" for t in child.iter(f"{w_ns}t")).strip()
                    if not txt:
                        continue
                    p_style_el = child.find(f".//{w_ns}pStyle")
                    style_val = (p_style_el.get(f"{w_ns}val") or "").lower() if p_style_el is not None else ""
                    if "title" in style_val and not sections and not cur_paras:
                        title = txt
                        continue
                    if "heading" in style_val:
                        if _BIB_HEAD.match(txt):
                            _flush()
                            break
                        _flush()
                        cur_heading = txt
                        m_hl = re.search(r"heading\s*([1-6])", style_val)
                        cur_lvl = int(m_hl.group(1)) if m_hl else 1
                        continue
                    inline_abs = split_inline_abstract_prefix(txt)
                    if inline_abs and not abstract and not sections:
                        abstract.append(Paragraph(inline_abs, 0))
                        continue
                    cur_paras.append(Paragraph(txt, 0))
                elif child.tag == f"{w_ns}tbl":
                    rows: list[list[str]] = []
                    for tr in child.findall(f"{w_ns}tr"):
                        cells = [
                            " ".join("".join(t.text or "" for t in tc.iter(f"{w_ns}t")).split()).replace("|", "\\|")
                            for tc in tr.findall(f"{w_ns}tc")
                        ]
                        if any(cells):
                            rows.append(cells)
                    if rows:
                        ncols = max(len(r) for r in rows)
                        norm = [r + [""] * (ncols - len(r)) for r in rows]
                        md = "\n".join(
                            ["| " + " | ".join(norm[0]) + " |", "| " + " | ".join(["---"] * ncols) + " |"]
                            + ["| " + " | ".join(r) + " |" for r in norm[1:]]
                        )
                        idx = len(figures) + 1
                        figures.append(Figure(f"tab_{idx}", "table", f"Table {idx}", "", 0, None, table_markdown=md))
        _flush()

        if "word/footnotes.xml" in zf.namelist():
            fn_root = etree.fromstring(zf.read("word/footnotes.xml"))
            for fn_el in fn_root.findall(f"{w_ns}footnote"):
                fn_type = fn_el.get(f"{w_ns}type") or ""
                if "separator" in fn_type.lower():
                    continue
                fn_id = fn_el.get(f"{w_ns}id") or str(len(footnotes) + 1)
                fn_txt = " ".join("".join(t.text or "" for t in fn_el.iter(f"{w_ns}t")).split()).strip()
                if fn_txt:
                    footnotes.append(FootnoteItem(id=f"fn_{fn_id}", marker=str(fn_id), text=fn_txt, page=0))

    return Document(
        key=key,
        title=title,
        abstract=abstract,
        sections=sections,
        figures=figures,
        extraction="docx_xml",
        footnotes=footnotes,
        source_format="docx",
    )


def _extract_html_fallback(raw_html: str, key: str) -> Document:
    """BeautifulSoup HTML extractor preserving headings, tables, and paragraphs."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw_html or "", "html.parser")
    for noise_tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        noise_tag.decompose()

    title_tag = soup.find("title") or soup.find("h1")
    title = " ".join((title_tag.get_text(" ") if title_tag else os.path.splitext(key)[0]).split()).strip()

    sections: list[Section] = []
    abstract: list[Paragraph] = []
    figures: list[Figure] = []
    cur_heading = ""
    cur_lvl: int | None = None
    html_tracker = SectionHierarchyTracker()
    cur_paras: list[Paragraph] = []

    def _flush() -> None:
        nonlocal abstract
        if not cur_paras:
            return
        kind, eff_lvl = html_tracker.resolve(cur_heading, explicit_level=cur_lvl)
        if kind == "abstract" and not abstract:
            abstract = list(cur_paras)
        else:
            role = infer_discourse_role(cur_heading, kind, section_index=len(sections))
            sections.append(Section(cur_heading, kind, list(cur_paras), discourse_role=role, level=eff_lvl))
        cur_paras.clear()

    root = soup.body or soup
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "blockquote", "table"]):
        tag = el.name.lower()
        if tag in ("h1", "h2", "h3", "h4"):
            htxt = " ".join(el.get_text(" ").split()).strip()
            if not htxt:
                continue
            if _BIB_HEAD.match(htxt):
                _flush()
                break
            _flush()
            cur_heading = htxt
            cur_lvl = int(tag[1])
        elif tag == "table":
            rows: list[list[str]] = []
            for tr in el.find_all("tr"):
                cells = [
                    " ".join(td.get_text(" ").split()).replace("|", "\\|")
                    for td in tr.find_all(["th", "td"])
                ]
                if any(cells):
                    rows.append(cells)
            if rows:
                ncols = max(len(r) for r in rows)
                norm = [r + [""] * (ncols - len(r)) for r in rows]
                md = "\n".join(
                    ["| " + " | ".join(norm[0]) + " |", "| " + " | ".join(["---"] * ncols) + " |"]
                    + ["| " + " | ".join(r) + " |" for r in norm[1:]]
                )
                idx = len(figures) + 1
                figures.append(Figure(f"tab_{idx}", "table", f"Table {idx}", "", 0, None, table_markdown=md))
        else:
            if el.find_parent("table") is not None:
                continue
            ptxt = " ".join(el.get_text(" ").split()).strip()
            if not ptxt:
                continue
            inline_abs = split_inline_abstract_prefix(ptxt)
            if inline_abs and not abstract and not sections:
                abstract.append(Paragraph(inline_abs, 0))
                continue
            cur_paras.append(Paragraph(ptxt, 0))

    _flush()
    return Document(
        key=key,
        title=title,
        abstract=abstract,
        sections=sections,
        figures=figures,
        extraction="html",
        source_format="html",
    )


def _structure_ocr_paragraphs(raw_paras: list[str], key: str, source_format: str = "image") -> Document:
    """Structure flat OCR paragraphs into title, inline abstract, and headed sections."""
    from research_assistant.shared.universal_schema import is_numbered_section_heading

    title = os.path.splitext(key)[0]
    abstract: list[Paragraph] = []
    sections: list[Section] = []
    cur_heading = ""
    cur_paras: list[Paragraph] = []

    def _flush() -> None:
        nonlocal abstract
        if not cur_paras:
            return
        kind = normalise_section_kind(cur_heading)
        if kind == "abstract" and not abstract:
            abstract = list(cur_paras)
        else:
            role = infer_discourse_role(cur_heading, kind, section_index=len(sections))
            sections.append(Section(cur_heading, kind, list(cur_paras), discourse_role=role))
        cur_paras.clear()

    for idx, p in enumerate(raw_paras):
        txt = (p or "").strip()
        if not txt:
            continue
        if idx == 0 and len(txt) < 140 and not txt.endswith(".") and not split_inline_abstract_prefix(txt):
            title = txt
            continue
        inline_abs = split_inline_abstract_prefix(txt)
        if inline_abs and not abstract and not sections:
            abstract.append(Paragraph(inline_abs, 0))
            continue
        if len(txt) < 90 and not txt.endswith(".") and (is_numbered_section_heading(txt) or normalise_section_kind(txt) != "other"):
            _flush()
            cur_heading = txt
            continue
        cur_paras.append(Paragraph(txt, 0))

    _flush()
    return Document(
        key=key,
        title=title,
        abstract=abstract,
        sections=sections,
        figures=[],
        extraction="ocr",
        source_format=source_format,
    )


def _extract_scan_image(
    image_path: str,
    key: str,
    images_dir: str | None = None,
    ocr_engine: str | None = None,
) -> Document:
    """Convert a standalone scanned image (.png/.jpg/.tiff) via layout-preserving PDF wrapper or page OCR."""
    import fitz

    tmp_pdf = None
    try:
        img_doc = fitz.open(image_path)
        pdf_bytes = img_doc.convert_to_pdf()
        img_doc.close()
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
            tmp_pdf = tf.name
            tf.write(pdf_bytes)

        from research_assistant.shared.docling_extract import extract_docling

        doc = extract_docling(
            tmp_pdf,
            key=key,
            images_dir=images_dir,
            force_ocr=True,
            enable_ocr=True,
            ocr_engine=ocr_engine,
            use_cache=False,
        )
        if doc.sections or doc.abstract or doc.figures:
            doc.source_format = "image"
            return doc
        raise RuntimeError("Docling OCR produced empty document for standalone scan image")
    except Exception as exc:
        logger.warning("Layout scan extraction fell back to page OCR for %s (%s)", key, exc)
        from research_assistant.shared.ocr import ocr_page_image

        return _structure_ocr_paragraphs(ocr_page_image(image_path, engine=ocr_engine), key=key, source_format="image")
    finally:
        if tmp_pdf and os.path.exists(tmp_pdf):
            try:
                os.remove(tmp_pdf)
            except OSError:
                pass


def extract_any_document(
    path: str,
    key: str | None = None,
    images_dir: str | None = None,
    enable_ocr: bool | None = None,
    ocr_engine: str | None = None,
    extractor: str | None = None,
) -> Document:
    """Universal entry point: convert any supported document file into a canonical ``Document``."""
    key = key or os.path.basename(path).strip().replace(" ", "_").lower()
    fmt = detect_document_format(path) or "pdf"

    if fmt == "pdf":
        doc = None
        if extractor in ("docling", None) and os.path.isfile(path):
            try:
                from research_assistant.shared.docling_extract import extract_docling

                doc = extract_docling(
                    path,
                    key=key,
                    images_dir=images_dir,
                    enable_ocr=enable_ocr,
                    ocr_engine=ocr_engine,
                )
                if not doc.sections and not doc.figures and not doc.abstract and not doc.footnotes:
                    logger.warning("Docling yielded empty document for %s — falling back to legacy extract", key)
                    doc = None
            except Exception as exc:
                logger.warning("Docling extraction failed for %s (%s) — falling back to legacy extract", key, exc)
                doc = None
        if doc is None:
            doc = legacy_extract_pdf(path, key=key, enable_ocr=enable_ocr, ocr_engine=ocr_engine)
        return doc

    if fmt == "image":
        return _extract_scan_image(path, key=key, images_dir=images_dir, ocr_engine=ocr_engine)

    if fmt == "docx":
        try:
            conv = _get_generic_docling_converter()
            res = conv.convert(path)
            doc = _docling_doc_to_canonical(res.document, key=key, source_format="docx")
            if doc.sections or doc.abstract or doc.figures:
                return doc
        except Exception as exc:
            logger.debug("Docling DOCX conversion unavailable for %s (%s); using OOXML fallback.", key, exc)
        return _extract_docx_fallback(path, key=key)

    with open(path, "rb") as fh:
        raw_bytes = fh.read()
    text_content = raw_bytes.decode("utf-8-sig", errors="replace")

    if fmt == "html":
        try:
            conv = _get_generic_docling_converter()
            res = conv.convert(path)
            doc = _docling_doc_to_canonical(res.document, key=key, source_format="html")
            if doc.sections or doc.abstract or doc.figures:
                return doc
        except Exception as exc:
            logger.debug("Docling HTML conversion unavailable for %s (%s); using BeautifulSoup fallback.", key, exc)
        return _extract_html_fallback(text_content, key=key)

    fallback_title = re.sub(r"[_-]+", " ", os.path.splitext(os.path.basename(path))[0]).strip()
    if fmt == "tex":
        return parse_tex_document(text_content, key=key, fallback_title=fallback_title)

    return parse_markdown_or_text_document(
        text_content,
        key=key,
        source_format="md" if fmt == "md" else "txt",
        fallback_title=fallback_title,
    )
