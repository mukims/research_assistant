# research_assistant/shared/extract.py
"""PDF → Document: the structure the v2 chunker consumes.

Two producers, one shape. parse_tei() reads GROBID's processFulltextDocument
output — sections with headings, paragraphs with page numbers, figures with
captions and bitmap boxes, and the bibliography kept apart. extract_pymupdf()
(Task 5) is the fallback and produces the same shape with one section of
kind "other" and no figures.

Pages are 0-based throughout, matching what v1 stored from PyMuPDF; GROBID's
coords are 1-based and converted here.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from lxml import etree

from research_assistant import config
from research_assistant.config import GROBID_SERVER, GROBID_TEI_DIR, GROBID_FULLTEXT_TIMEOUT
from research_assistant.shared.atomic import atomic_write
from research_assistant.shared.log import get_logger
from research_assistant.shared.tokenize import normalize
from research_assistant.shared.universal_schema import FootnoteItem, infer_discourse_role

logger = get_logger("extract")

TEI = "{http://www.tei-c.org/ns/1.0}"
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"

SECTION_KINDS = (
    "abstract", "introduction", "background", "methods", "results",
    "discussion", "conclusion", "acknowledgements", "other",
)


@dataclass
class Paragraph:
    text: str
    page: int
    atomic: bool = False


@dataclass
class Figure:
    id: str
    kind: str                       # "figure" | "table"
    label: str                      # "Figure 1", "Table 2"
    caption: str
    page: int
    bbox: tuple | None              # (x0, y0, x1, y1) in PDF points, or None
    refs: list = field(default_factory=list)   # body sentences that cite it
    image_path: str = ""
    table_markdown: str = ""

    def __post_init__(self) -> None:
        if not hasattr(self, "vlm_readout"):
            self.vlm_readout = ""
        if not hasattr(self, "vlm_meta"):
            self.vlm_meta = {}
        if not hasattr(self, "in_figure_ocr"):
            self.in_figure_ocr = ""


def _format_tei_table(table_el) -> str:
    """Format TEI <table> rows and cells as a clean Markdown table."""
    if table_el is None:
        return ""
    rows = []
    if hasattr(table_el, "find_all"):
        # BeautifulSoup / Tag
        for row in table_el.find_all("row"):
            cells = [cell.get_text(strip=True).replace("|", "\\|") for cell in row.find_all("cell")]
            if cells:
                rows.append(cells)
    elif hasattr(table_el, "findall"):
        # lxml or xml.etree Element
        row_elements = table_el.findall(f"{TEI}row") or table_el.findall("row")
        for row in row_elements:
            cell_elements = row.findall(f"{TEI}cell") or row.findall("cell")
            cells = [_text(cell).replace("|", "\\|") for cell in cell_elements]
            if cells:
                rows.append(cells)

    if not rows:
        return ""
    num_cols = max(len(r) for r in rows)
    norm_rows = [r + [""] * (num_cols - len(r)) for r in rows]
    header = norm_rows[0]
    md_lines = ["| " + " | ".join(header) + " |"]
    md_lines.append("| " + " | ".join(["---"] * num_cols) + " |")
    for r in norm_rows[1:]:
        md_lines.append("| " + " | ".join(r) + " |")
    return "\n".join(md_lines)


@dataclass
class Section:
    heading: str
    kind: str
    paragraphs: list
    discourse_role: str = ""
    level: int = 1

    def __post_init__(self) -> None:
        if not self.discourse_role:
            self.discourse_role = infer_discourse_role(self.heading, self.kind)


@dataclass
class Formula:
    id: str
    text: str
    page: int
    coords: str | None = None
    bbox: tuple | None = None


@dataclass
class Document:
    key: str
    title: str
    abstract: list
    sections: list
    figures: list
    extraction: str                 # "docling" | "grobid" | "pymupdf" | "ocr" | "tex" | "text"
    n_bib: int = 0
    formulas: list = field(default_factory=list)
    footnotes: list[FootnoteItem] = field(default_factory=list)
    front_matter: dict = field(default_factory=dict)
    source_format: str = "pdf"
    num_pages: int = 0


# ─── Section kinds ───────────────────────────────────────────────────────────

_KIND_PATTERNS = [
    ("acknowledgements", re.compile(r"acknowledg|funding|author contribution|competing interest|conflict of interest|data availability", re.I)),
    ("abstract",         re.compile(r"^\s*(?:[0-9IVXivx]+\.?\s+)?(?:abstract|executive\s+summary|synopsis|syllabus|headnotes?)\s*:?\s*$", re.I)),
    ("introduction",     re.compile(r"\bintroduction\b", re.I)),
    ("background",       re.compile(r"\b(background|related\s*works?|prior\s*works?|preliminar|literature\s*review)", re.I)),
    ("conclusion",       re.compile(r"\b(conclusions?|summary(?:\s+and\s+outlook)?|outlook|concluding\s+remarks)", re.I)),
    ("results",          re.compile(r"\b(results?|experiments?|evaluations?|benchmarks?|empirical\s+(?:results|analysis|study)|findings)\b", re.I)),
    ("discussion",       re.compile(r"\bdiscussions?\b", re.I)),
    ("methods",          re.compile(r"\b(methods?|methodology|experimental|materials|setup|procedures?|models?|theory|formalism|derivation|formulation|algorithms?|architectures?|implementation)\b", re.I)),
]


_HEADING_NUM_PREFIX_RE = re.compile(
    r"^\s*(?:sec(?:tion)?\.?\s*)?"
    r"(?:(\d+(?:\.\d+)*)\.?(?=\s|$)|([IVXLCDM]{1,6})\.(?=\s)|([A-Z])\.(?=\d|\s))",
    re.IGNORECASE,
)
_APPENDIX_RESET_RE = re.compile(
    r"^\s*(?:appendix|appendices|supplement(?:ary|al)?|supporting\s+information|extended\s+data)\b",
    re.IGNORECASE,
)


def _parse_heading_hierarchy(heading: str, explicit_level: int | None = None) -> tuple[int, str]:
    """Infer ``(level, root_number_prefix)`` from numbered prefixes ('2.1 ...', 'II. ...') and explicit AST level."""
    lvl = explicit_level if (isinstance(explicit_level, int) and explicit_level >= 1) else 1
    text = (heading or "").strip()
    if not text:
        return lvl, ""
    m = _HEADING_NUM_PREFIX_RE.match(text)
    if not m:
        return lvl, ""
    if m.group(1):
        parts = [p for p in m.group(1).split(".") if p]
        num_lvl = max(1, len(parts))
        eff_lvl = max(lvl, num_lvl) if explicit_level else num_lvl
        return eff_lvl, parts[0]
    if m.group(2):
        return 1, m.group(2).upper()
    if m.group(3):
        return 1, m.group(3).upper()
    return lvl, ""


_INHERITABLE_PARENT_KINDS = frozenset({
    "introduction",
    "background",
    "methods",
    "results",
    "discussion",
    "conclusion",
})
_TERMINAL_NON_BODY_KINDS = frozenset({
    "references",
    "bibliography",
    "acknowledgements",
    "acknowledgments",
})


class SectionHierarchyTracker:
    """Propagates parent section kinds ('methods', 'results', 'discussion', …) to topical child subsections.

    Academic subsections ('2.2 Tight-Binding Model', '3.3 Subgroup Survival Analysis', or unnumbered
    Nature/NEJM subheadings under 'Results' / 'Methods') rarely repeat the parent heading's structural
    keyword. Without hierarchy tracking, nearly half of body chunks collapse to ``section = 'other'``,
    defeating discourse-aware reranking and section-wide escalation.
    """

    def __init__(self) -> None:
        # Stack of (level, root_prefix, kind)
        self._stack: list[tuple[int, str, str]] = []

    def reset(self) -> None:
        self._stack.clear()

    def resolve(self, heading: str, explicit_level: int | None = None) -> tuple[str, int]:
        text = (heading or "").strip()
        lvl, root_pfx = _parse_heading_hierarchy(text, explicit_level=explicit_level)
        if not text:
            return "other", lvl
        if _APPENDIX_RESET_RE.match(text):
            self._stack.clear()
            return "other", 1

        direct_kind = normalise_section_kind(text)
        if direct_kind == "abstract":
            return "abstract", 1
        if direct_kind in _TERMINAL_NON_BODY_KINDS:
            self._stack.clear()
            return direct_kind, 1

        if direct_kind != "other":
            while self._stack and self._stack[-1][0] >= lvl:
                self._stack.pop()
            self._stack.append((lvl, root_pfx, direct_kind))
            return direct_kind, lvl

        # 1. Explicit nested level or numbered subsection ('2.1 ...' under '2. Methods', or Heading2 under Heading1)
        if lvl > 1 and self._stack:
            for anc_lvl, anc_pfx, anc_kind in reversed(self._stack):
                if anc_lvl < lvl and (not root_pfx or not anc_pfx or root_pfx == anc_pfx):
                    if anc_kind in _INHERITABLE_PARENT_KINDS:
                        return anc_kind, lvl
                    break
            return "other", lvl

        # 2. Unnumbered topical subheading under an unnumbered body section (common in Nature/Cell/NEJM/PRL PDFs
        # where Docling emits level=1 on every unnumbered heading).
        if not root_pfx and self._stack and not is_running_header(text):
            anc_lvl, anc_pfx, anc_kind = self._stack[-1]
            if (
                not anc_pfx
                and anc_kind in _INHERITABLE_PARENT_KINDS
                and (explicit_level is None or explicit_level >= anc_lvl)
            ):
                return anc_kind, max(lvl, anc_lvl + 1)

        # New top-level numbered or unrelated heading resets previous structural scope
        self._stack.clear()
        return "other", lvl


def normalise_section_kind(heading: str) -> str:
    """Map a raw heading to one of SECTION_KINDS. Order matters: 'Results and
    discussion' is results; 'Summary and outlook' is conclusion; standalone
    'Abstract' or 'Executive Summary' is abstract."""
    text = (heading or "").strip()
    if not text:
        return "other"
    for kind, pat in _KIND_PATTERNS:
        if pat.search(text):
            return kind
    return "other"


_RUNNING = [
    re.compile(r"^\(\d+ of \d+\)$"),
    re.compile(r"\bet al\.?$", re.I),
    re.compile(r"^\d+$"),
    re.compile(r"\b(19|20)\d{2}\b.*\b\d{3,}\b"),      # "Adv. Mater. 2023, 35, 2211157"
    re.compile(r"^\s*doi\s*:", re.I),                 # "DOI: 10.1002/adma.202211157" — Wiley's first-page header
    re.compile(r"^\s*arxiv\s*:\s*\d{4}\.\d+", re.I),  # "arXiv:2303.04311v3 [physics.chem-ph]"
    re.compile(r"(?:https?://|//)\S*(?:openreview\.net|arxiv\.org|doi\.org)", re.I),
    re.compile(r"^\s*preprint\.?\s+under\s+review", re.I),
]


def is_running_header(heading: str) -> bool:
    """GROBID sometimes emits a page header/footer as a <head> without an n=.
    Those must not start a section — their paragraphs belong to the previous one."""
    h = (heading or "").strip()
    return bool(h) and any(p.search(h) for p in _RUNNING)


# ─── TEI helpers ─────────────────────────────────────────────────────────────

def _raw_text(el) -> str:
    """Text of *el* with a space at every sentence boundary and nowhere else.

    GROBID's text nodes carry their own spacing around <ref>, <hi> and the
    like, so inserting one at every element boundary turns "(Figure 1b)"
    into "( Figure 1b )" — hence "".join. But it emits "</s><s>" with no
    whitespace at all, and joining those with "" glued 89% of the v2 index's
    chunks ("two-fold.First"): BM25 saw one token, the judge read
    corruption, and a quoted span that repaired the glue failed the
    verbatim check.
    """
    bits = [el.text or ""]
    for child in el:
        if child.tag == f"{TEI}s":
            bits.append(" ")
        bits.append(_raw_text(child))
        bits.append(child.tail or "")
    return "".join(bits)


def _text(el) -> str:
    return " ".join(_raw_text(el).split()) if el is not None else ""


def _first_page(coords: str | None) -> int:
    """'3,48.0,653.0,496.0,8.0;3,...' → 2 (0-based). Unknown → 0."""
    if not coords:
        return 0
    try:
        return max(0, int(coords.split(";")[0].split(",")[0]) - 1)
    except (ValueError, IndexError):
        return 0


def _union_box(coords: str | None):
    """Union of every (x,y,w,h) group in a coords string → (x0,y0,x1,y1)."""
    boxes = []
    for group in (coords or "").split(";"):
        parts = group.split(",")
        if len(parts) != 5:
            continue
        try:
            _, x, y, w, h = (float(v) for v in parts)
        except ValueError:
            continue
        boxes.append((x, y, x + w, y + h))
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _sentence_containing(ref) -> str:
    """The <s> holding a <ref>, else its <p>, as single-spaced text (≤ 400 chars)."""
    node = ref.getparent()
    while node is not None and node.tag not in (f"{TEI}s", f"{TEI}p"):
        node = node.getparent()
    return _text(node)[:400] if node is not None else ""


# ─── Parser ──────────────────────────────────────────────────────────────────

def parse_tei(xml: bytes, key: str) -> Document:
    root = etree.fromstring(xml)

    title_el = root.find(f".//{TEI}titleStmt/{TEI}title")
    title = _text(title_el)

    abstract = [
        Paragraph(_text(p), _first_page(p.get("coords")))
        for p in root.findall(f".//{TEI}abstract//{TEI}p")
        if _text(p)
    ]

    body = root.find(f".//{TEI}body")
    sections: list[Section] = []
    sec_tracker = SectionHierarchyTracker()
    if body is not None:
        for div in body.findall(f"{TEI}div"):
            head = div.find(f"{TEI}head")
            heading = _text(head)
            head_n = (head.get("n") or "").strip() if head is not None else ""
            full_head = f"{head_n} {heading}".strip() if (head_n and not heading.startswith(head_n)) else heading
            paras = [
                Paragraph(_text(p), _first_page(p.get("coords")))
                for p in div.findall(f"{TEI}p")
                if _text(p)
            ]
            unnumbered = head is None or head.get("n") is None
            if unnumbered and is_running_header(heading) and sections:
                sections[-1].paragraphs.extend(paras)
                continue
            if not paras and not heading:
                continue
            sec_kind, sec_lvl = sec_tracker.resolve(full_head)
            sections.append(Section(heading, sec_kind, paras, level=sec_lvl))

    formulas: list[Formula] = []
    if body is not None:
        for i, form in enumerate(body.findall(f".//{TEI}formula")):
            fid = form.get(XML_ID) or f"formula_{i}"
            ftext = _text(form)
            coords = form.get("coords")
            formulas.append(Formula(fid, ftext, _first_page(coords), coords, _union_box(coords)))

    figures: list[Figure] = []
    by_id: dict[str, Figure] = {}
    if body is not None:
        for i, fig in enumerate(body.findall(f".//{TEI}figure")):
            fid = fig.get(XML_ID) or f"fig_{i}"
            kind = "table" if fig.get("type") == "table" else "figure"
            head = _text(fig.find(f"{TEI}head")).rstrip(" .")
            label_num = _text(fig.find(f"{TEI}label"))
            label = head or (f"{'Table' if kind == 'table' else 'Figure'} {label_num}".strip())
            caption = _text(fig.find(f"{TEI}figDesc"))
            table_el = fig.find(f"{TEI}table")
            table_md = _format_tei_table(table_el) if table_el is not None else ""
            if table_md:
                caption = f"{caption}\n\n{table_md}".strip() if caption else table_md
            graphic = fig.find(f"{TEI}graphic")
            coords = graphic.get("coords") if graphic is not None and graphic.get("coords") else fig.get("coords")
            f = Figure(fid, kind, label, caption, _first_page(coords), _union_box(coords), table_markdown=table_md)
            figures.append(f)
            by_id[fid] = f

        for ref in body.iter(f"{TEI}ref"):
            if ref.get("type") != "figure":
                continue
            target = (ref.get("target") or "").lstrip("#")
            f = by_id.get(target)
            if f is None:
                continue
            sentence = _sentence_containing(ref)
            if sentence and sentence not in f.refs:
                f.refs.append(sentence)

    n_bib = len(root.findall(f".//{TEI}listBibl/{TEI}biblStruct"))
    max_page_0 = -1
    for p in abstract:
        max_page_0 = max(max_page_0, p.page)
    for sec in sections:
        for p in sec.paragraphs:
            max_page_0 = max(max_page_0, p.page)
    for fig in figures:
        max_page_0 = max(max_page_0, fig.page)
    for form in formulas:
        max_page_0 = max(max_page_0, form.page)

    return Document(key=key, title=title, abstract=abstract, sections=sections,
                    figures=figures, extraction="grobid", n_bib=n_bib, formulas=formulas,
                    num_pages=(max_page_0 + 1) if max_page_0 >= 0 else 0)


# ─── GROBID call + cache ─────────────────────────────────────────────────────

# Agent 1 caches TEI under these suffixes for seed papers; reuse any of them
# for the same PDF stem before asking GROBID again.
_TEI_SUFFIXES = (".grobid.tei.xml", ".fulltext.tei.xml", ".tei.xml")


def _stem(pdf_path: str) -> str:
    return os.path.splitext(os.path.basename(pdf_path))[0]


def _has_usable_boxes(path: str) -> bool:
    """False for a TEI that has figures but no box on any of them.

    Agent 1 asks GROBID without teiCoordinates=figure (and without sentence
    segmentation), so its TEI describes figures it gives no position for: a crop
    cannot be made and the figure is silently dropped. A TEI with no figures at
    all has nothing to lose."""
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
    except OSError:
        return False
    figures = re.findall(r"<figure\b[^>]*>", text)
    return not figures or any("coords=" in tag for tag in figures)


def find_cached_tei(cache_dir: str, pdf_path: str):
    """The first cached TEI for this PDF's file stem that can be used, else None."""
    stem = _stem(pdf_path)
    for suffix in _TEI_SUFFIXES:
        candidate = os.path.join(cache_dir, stem + suffix)
        if os.path.exists(candidate) and _has_usable_boxes(candidate):
            return candidate
    return None


def tei_cache_path(pdf_path: str) -> str:
    """The TEI to read, or where a fresh one should be written.

    An existing file that cannot be used is left exactly as it is (the seed audit
    reads Agent 1's) and the fresh TEI goes beside it under the next free suffix."""
    found = find_cached_tei(GROBID_TEI_DIR, pdf_path)
    if found:
        return found
    stem = _stem(pdf_path)
    for suffix in _TEI_SUFFIXES:
        candidate = os.path.join(GROBID_TEI_DIR, stem + suffix)
        if not os.path.exists(candidate):
            return candidate
    return os.path.join(GROBID_TEI_DIR, stem + _TEI_SUFFIXES[0])


def grobid_fulltext(pdf_path: str, server: str = GROBID_SERVER,
                    timeout: int = GROBID_FULLTEXT_TIMEOUT) -> bytes:
    """POST the PDF to processFulltextDocument. Raises on any failure —
    extract() decides what to do about it."""
    import requests

    with open(pdf_path, "rb") as fh:
        # Repeated teiCoordinates fields: paragraph coords give the page,
        # figure coords give the bitmap box. segmentSentences wraps sentences
        # in <s>, which is what lets a figure reference carry its sentence.
        data = [
            ("consolidateHeader", "1"),
            ("includeRawCitations", "1"),
            ("segmentSentences", "1"),
            ("teiCoordinates", "p"),
            ("teiCoordinates", "head"),
            ("teiCoordinates", "figure"),
            ("teiCoordinates", "table"),
            ("teiCoordinates", "formula"),
        ]
        resp = requests.post(f"{server.rstrip('/')}/api/processFulltextDocument",
                             files={"input": fh}, data=data, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"GROBID returned HTTP {resp.status_code} for {os.path.basename(pdf_path)}")
    if not resp.content.strip():
        raise RuntimeError(f"GROBID returned an empty body for {os.path.basename(pdf_path)}")
    return resp.content


# ─── PyMuPDF fallback ────────────────────────────────────────────────────────

# A bibliography heading: optional section number, optional prefix, the name, optional colon.
_BIB_HEAD = re.compile(
    r"^\s*(?:[0-9IVXivx]+\.?\s+)?(?:supplementary\s+|additional\s+|cited\s+)?"
    r"(?:references?(?:\s+(?:and|&)\s+notes)?|notes\s+(?:and|&)\s+references|bibliography"
    r"|literature(?:\s+cited)?|литература|works\s+cited|table\s+of\s+authorities)\s*:?\s*$",
    re.I,
)


def extract_pymupdf(pdf_path: str, key: str) -> Document:
    """Page text blocks → one section of kind "other". Ligatures are NFKC-
    normalised, blocks repeated on ≥30% of pages are dropped as running
    headers/footers, and everything from the last References heading on is
    cut. No figures: nothing in a text block says where a figure is."""
    import fitz

    pdf = fitz.open(pdf_path)
    try:
        pages: list[list[str]] = []
        for page in pdf:
            blocks = []
            for b in page.get_text("blocks"):
                if b[6] != 0:                       # image block
                    continue
                text = normalize(b[4].replace("\n", " "))
                if len(text) > 4:
                    blocks.append(text)
            pages.append(blocks)
    finally:
        pdf.close()

    npages = len(pages)
    seen_on = {}
    for blocks in pages:
        for b in set(blocks):
            seen_on[b] = seen_on.get(b, 0) + 1
    repeated = {b for b, n in seen_on.items() if npages >= 4 and n >= max(2, 0.3 * npages)}

    flat: list[Paragraph] = []
    for i, blocks in enumerate(pages):
        for b in blocks:
            if b not in repeated:
                flat.append(Paragraph(b, i))

    cut = max((i for i, p in enumerate(flat) if _BIB_HEAD.match(p.text)), default=None)
    body = flat[:cut] if cut is not None else flat

    return Document(key=key, title=key, abstract=[],
                    sections=[Section("", "other", body)], figures=[],
                    extraction="pymupdf", formulas=[], num_pages=npages)


# ─── Entry point ─────────────────────────────────────────────────────

def extract(
    pdf_path: str,
    key: str | None = None,
    enable_ocr: bool | None = None,
    ocr_engine: str | None = None,
) -> Document:
    """Cached TEI → GROBID → PyMuPDF → OCR.

    If a PDF is detected as scanned/image-only without digital text, or if both
    GROBID and PyMuPDF extract zero text, falls back to OCR extraction (EasyOCR or VLM)
    when OCR is enabled. Never raises for a readable PDF; the Document.extraction
    field records which path produced it ('grobid' | 'pymupdf' | 'ocr').
    """
    key = key or os.path.basename(pdf_path).strip().replace(" ", "_").lower()
    enable_ocr = config.OCR_ENABLED if enable_ocr is None else enable_ocr
    ocr_engine = ocr_engine or config.OCR_ENGINE

    # Check if this PDF is a scanned/image-only document lacking a digital text layer
    if enable_ocr:
        try:
            from research_assistant.shared.ocr import is_scanned_pdf, extract_ocr

            if is_scanned_pdf(pdf_path):
                logger.info(
                    "PDF %s detected as scanned/image-only without digital text — routing to OCR (%s)",
                    os.path.basename(pdf_path),
                    ocr_engine,
                )
                return extract_ocr(pdf_path, key=key, engine=ocr_engine)
        except Exception as exc:
            logger.warning("Scanned PDF detection/OCR failed for %s (%s) — continuing pipeline.",
                           os.path.basename(pdf_path), exc)

    cache = tei_cache_path(pdf_path)

    xml = None
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            xml = f.read()
    else:
        try:
            xml = grobid_fulltext(pdf_path)
            with atomic_write(cache, binary=True) as f:
                f.write(xml)
        except Exception as exc:                # noqa: BLE001 — any failure is a fallback
            logger.warning("GROBID full-text failed for %s (%s) — falling back to PyMuPDF.",
                           os.path.basename(pdf_path), exc)

    if xml is not None:
        try:
            doc = parse_tei(xml, key)
        except etree.XMLSyntaxError as exc:
            logger.warning("Cached TEI for %s is not well-formed (%s) — falling back to PyMuPDF.",
                           os.path.basename(pdf_path), exc)
            doc = None
        if doc is not None and (doc.abstract or any(s.paragraphs for s in doc.sections)):
            return doc
        logger.warning("GROBID produced no body text for %s — falling back to PyMuPDF.",
                       os.path.basename(pdf_path))

    doc = extract_pymupdf(pdf_path, key)
    has_text = bool(doc.abstract) or any(s.paragraphs for s in doc.sections)

    if not has_text and enable_ocr:
        logger.info(
            "PyMuPDF extracted no text for %s — routing to OCR fallback (%s)",
            os.path.basename(pdf_path),
            ocr_engine,
        )
        try:
            from research_assistant.shared.ocr import extract_ocr

            ocr_doc = extract_ocr(pdf_path, key=key, engine=ocr_engine)
            if ocr_doc.abstract or any(s.paragraphs for s in ocr_doc.sections):
                return ocr_doc
        except Exception as exc:
            logger.warning("OCR fallback failed for %s (%s)", os.path.basename(pdf_path), exc)

    return doc
