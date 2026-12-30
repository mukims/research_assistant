# research_assistant/shared/ocr.py
"""OCR extraction layer for scanned research papers and handwritten/typed notes.

Provides:
- is_scanned_pdf: Fast heuristic check using PyMuPDF to identify PDFs without a digital text layer.
- get_ocr_reader: Cached EasyOCR reader running locally on MPS GPU or CPU.
- ocr_page_image: OCR execution on an image using EasyOCR or Vision LLM.
- ocr_with_vlm: Multimodal VLM transcription for handwritten notes and formulas.
- extract_ocr: Converts a scanned PDF into a standard Document(..., extraction="ocr")
  that feeds seamlessly into sentence-window chunking, vector indexing, and BM25.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
import tempfile
from typing import Sequence

import numpy as np

from research_assistant import config
from research_assistant.shared.extract import (
    Document,
    Paragraph,
    Section,
    SectionHierarchyTracker,
    _BIB_HEAD,
    normalise_section_kind,
)
from research_assistant.shared.log import get_logger
from research_assistant.shared.tokenize import normalize
from research_assistant.shared.universal_schema import is_front_matter_metadata_text

logger = get_logger("ocr")

_OCR_READER = None
_OCR_READER_LANGS: tuple[str, ...] = ()


@dataclass(frozen=True)
class PageTriage:
    """Per-page modality and digital text-layer health classification."""

    page_index: int
    status: str          # "digital_clean" | "scanned_image" | "corrupt_legacy_ocr"
    char_count: int
    reason: str = ""


def triage_page_text(text: str, has_visuals: bool = True, min_chars: int = 35) -> tuple[str, str]:
    """Classify a single page's extracted digital text layer."""
    raw = text or ""
    stripped = raw.strip()
    n_chars = len(stripped)
    if n_chars < min_chars:
        if has_visuals or n_chars == 0:
            return "scanned_image", f"low_char_count({n_chars})"
        return "digital_clean", "sparse_digital_text"

    repl_ratio = raw.count("\ufffd") / max(1, len(raw))
    if repl_ratio > 0.02:
        return "corrupt_legacy_ocr", f"replacement_chars({repl_ratio:.1%})"

    ctrl_count = sum(1 for c in raw if ord(c) < 32 and c not in "\n\r\t\f")
    if (ctrl_count / max(1, len(raw))) > 0.02:
        return "corrupt_legacy_ocr", "control_char_corruption"

    tokens = stripped.split()
    if len(tokens) >= 24:
        single_letter_ratio = sum(1 for t in tokens if len(t) == 1 and t.isalpha()) / len(tokens)
        if single_letter_ratio > 0.48:
            return "corrupt_legacy_ocr", f"spaced_letters({single_letter_ratio:.1%})"

        alpha_chars = sum(1 for c in stripped if c.isalpha())
        digit_chars = sum(1 for c in stripped if c.isdigit())
        if ((alpha_chars + digit_chars) / max(1, n_chars)) < 0.30:
            return "corrupt_legacy_ocr", "low_alnum_density"

    return "digital_clean", "ok"


def triage_pdf_pages(pdf_path: str, min_chars_per_page: int | None = None) -> list[PageTriage]:
    """Inspect every page of *pdf_path* independently for hybrid scans and corrupt OCR layers."""
    if not os.path.isfile(pdf_path):
        return []
    min_c = min_chars_per_page if min_chars_per_page is not None else max(25, int(getattr(config, "OCR_MIN_CHARS_PER_PAGE", 50)))
    out: list[PageTriage] = []
    try:
        import fitz

        doc = fitz.open(pdf_path)
        try:
            for idx, page in enumerate(doc):
                txt = page.get_text() or ""
                has_vis = bool(page.get_images())
                if not has_vis:
                    try:
                        has_vis = len(page.get_drawings()) > 15
                    except Exception:
                        has_vis = False
                status, reason = triage_page_text(txt, has_visuals=has_vis, min_chars=min_c)
                out.append(PageTriage(page_index=idx, status=status, char_count=len(txt.strip()), reason=reason))
        finally:
            doc.close()
    except Exception as exc:
        logger.debug("triage_pdf_pages failed for %s: %s", pdf_path, exc)
    return out


def preprocess_scan_bitmap(img_np: np.ndarray) -> np.ndarray:
    """Apply gentle percentile contrast normalization on low-contrast scanned pages."""
    if not isinstance(img_np, np.ndarray) or img_np.size == 0:
        return img_np
    p_low = float(np.percentile(img_np, 2))
    p_high = float(np.percentile(img_np, 98))
    span = p_high - p_low
    if span < 20.0 or span >= 235.0:
        return img_np
    stretched = np.clip((img_np.astype(np.float32) - p_low) * (255.0 / span), 0.0, 255.0)
    return stretched.astype(np.uint8)


def is_scanned_pdf(pdf_path: str, min_chars_per_page: int | None = None) -> bool:
    """Check if a PDF is a scanned document lacking a digital text layer.

    Returns True if the average extracted digital text across pages is below
    the minimum character threshold (default from config.OCR_MIN_CHARS_PER_PAGE).
    """
    if not os.path.isfile(pdf_path):
        return False

    threshold = min_chars_per_page if min_chars_per_page is not None else config.OCR_MIN_CHARS_PER_PAGE

    try:
        import fitz

        doc = fitz.open(pdf_path)
        try:
            num_pages = len(doc)
            if num_pages == 0:
                return False

            total_chars = 0
            has_images = False
            for page in doc:
                text = page.get_text().strip()
                total_chars += len(text)
                if not has_images and len(page.get_images()) > 0:
                    has_images = True

            avg_chars = total_chars / max(1, num_pages)
            if avg_chars < threshold:
                return True

            return False
        finally:
            doc.close()
    except Exception as exc:
        logger.debug("is_scanned_pdf check failed for %s: %s", pdf_path, exc)
        return False


def get_ocr_reader(lang: Sequence[str] | None = None, gpu: bool | None = None):
    """Lazily instantiate and cache the EasyOCR reader.

    Uses model weights located in config.OCR_MODEL_DIR (data/models/ocr)
    with download disabled to operate safely in sandboxed/offline environments.
    """
    global _OCR_READER, _OCR_READER_LANGS
    configured_langs = tuple(lang) if lang is not None else tuple(getattr(config, "OCR_LANGS", ("en",)))
    if not configured_langs:
        configured_langs = ("en",)
    if _OCR_READER is not None and _OCR_READER_LANGS == configured_langs:
        return _OCR_READER

    import easyocr
    import torch

    lang_list = list(configured_langs)
    if gpu is None:
        gpu = torch.cuda.is_available() or (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )

    model_dir = config.OCR_MODEL_DIR
    os.makedirs(model_dir, exist_ok=True)

    try:
        _OCR_READER = easyocr.Reader(
            lang_list,
            gpu=gpu,
            model_storage_directory=model_dir,
            download_enabled=False,
        )
    except Exception as exc:
        if gpu:
            logger.warning(
                "Failed to initialize EasyOCR with GPU acceleration (%s); falling back to CPU.",
                exc,
            )
            _OCR_READER = easyocr.Reader(
                lang_list,
                gpu=False,
                model_storage_directory=model_dir,
                download_enabled=False,
            )
        else:
            raise

    _OCR_READER_LANGS = configured_langs
    return _OCR_READER


def reset_ocr_reader() -> None:
    """Clear cached EasyOCR reader instance (useful for tests or memory cleanup)."""
    global _OCR_READER, _OCR_READER_LANGS
    _OCR_READER = None
    _OCR_READER_LANGS = ()


def ocr_with_vlm(image: str | bytes | np.ndarray, prompt: str | None = None) -> str:
    """Transcribe an image using a multimodal Vision LLM (e.g. Gemini or local Ollama vision).

    Suitable for handwritten lab notes, whiteboards, or non-standard mathematical formulas.
    """
    from PIL import Image
    from research_assistant.shared.llm import chat

    prompt = (
        prompt
        or "Transcribe all text from this scanned document page accurately. "
        "Preserve mathematical formulas, headings, bullet points, and paragraph structure. "
        "Output only the transcribed content without commentary."
    )

    tmp_path = None
    try:
        if isinstance(image, str) and os.path.isfile(image):
            img_path = image
        else:
            if isinstance(image, bytes):
                import io
                pil_img = Image.open(io.BytesIO(image))
            elif isinstance(image, np.ndarray):
                pil_img = Image.fromarray(image)
            else:
                raise ValueError(f"Unsupported image type: {type(image)}")

            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                tmp_path = f.name
                pil_img.save(f, format="PNG")
            img_path = tmp_path

        res = chat(
            messages=[{"role": "user", "content": prompt}],
            images=[img_path],
            temperature=0.0,
        )
        return res.content or ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def ocr_page_image(
    image: str | bytes | np.ndarray,
    engine: str | None = None,
) -> list[str]:
    """Run OCR on a page image and return structured paragraphs.

    Args:
        image: File path, image bytes, or numpy RGB array.
        engine: "easyocr" (default) or "vlm".

    Returns:
        list of cleaned paragraph strings.
    """
    engine = (engine or config.OCR_ENGINE or "easyocr").lower()

    if engine == "vlm":
        text = ocr_with_vlm(image)
        raw_paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        return [normalize(p.replace("\n", " ")) for p in raw_paras if len(p) > 4]

    # EasyOCR mode
    from PIL import Image

    if isinstance(image, str):
        img_np = np.array(Image.open(image).convert("RGB"))
    elif isinstance(image, bytes):
        import io
        img_np = np.array(Image.open(io.BytesIO(image)).convert("RGB"))
    elif isinstance(image, np.ndarray):
        img_np = image
    else:
        raise ValueError(f"Unsupported image type: {type(image)}")

    img_np = preprocess_scan_bitmap(img_np)
    page_w = float(img_np.shape[1]) if img_np.ndim >= 2 else 0.0

    reader = get_ocr_reader()
    # EasyOCR with paragraph=True returns grouped bounding boxes and combined text
    results = reader.readtext(img_np, paragraph=True)
    if not results:
        # Fallback to non-paragraph detail mode if paragraph mode found nothing
        results_detail = reader.readtext(img_np, paragraph=False)
        results = [([item[0]], item[1]) for item in results_detail]

    def _box_bounds(item) -> tuple[float, float, float, float]:
        """Extract (x0, y0, x1, y1) from EasyOCR's polygon/nested-box representation."""
        try:
            pts = item[0]
            flat_pts: list[tuple[float, float]] = []
            if isinstance(pts, list):
                for p in pts:
                    if isinstance(p, (list, tuple)) and len(p) >= 2 and isinstance(p[0], (int, float)):
                        flat_pts.append((float(p[0]), float(p[1])))
                    elif isinstance(p, list):
                        for sp in p:
                            if isinstance(sp, (list, tuple)) and len(sp) >= 2 and isinstance(sp[0], (int, float)):
                                flat_pts.append((float(sp[0]), float(sp[1])))
            if flat_pts:
                xs = [pt[0] for pt in flat_pts]
                ys = [pt[1] for pt in flat_pts]
                return (min(xs), min(ys), max(xs), max(ys))
        except Exception:
            pass
        return (0.0, 0.0, 0.0, 0.0)

    ordered_items = _order_two_column_ocr_items(results, _box_bounds, page_w)

    paragraphs: list[str] = []
    for _bbox, text in ordered_items:
        if not text:
            continue
        # De-hyphenate words broken across lines: e.g. "semi-\nconductor" -> "semiconductor"
        cleaned = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)
        cleaned = normalize(cleaned.replace("\n", " "))
        if len(cleaned) > 4:
            paragraphs.append(cleaned)

    return paragraphs


def _find_two_column_gutter(
    bounds_list: list[tuple[float, float, float, float]],
    page_w: float,
) -> float | None:
    """Detect an adaptive vertical whitespace gutter across ``[0.32 * page_w, 0.68 * page_w]``.

    Handles off-center / binding-shifted journal photocopies while ignoring full-width
    spanning titles, banners, or captions (``width >= 0.60 * page_w``).
    """
    if page_w < 200.0 or len(bounds_list) < 4:
        return None

    narrow = [
        b for b in bounds_list
        if (b[2] - b[0]) > 4.0 and (b[2] - b[0]) < (0.60 * page_w)
    ]
    if len(narrow) < 2:
        return None

    tol = 0.025 * page_w
    best_gutter: float | None = None
    best_key: tuple[int, int, float, float] | None = None

    for step in range(16, 35):
        frac = step * 0.02  # 0.32 .. 0.68
        gx = page_w * frac
        left_x1s: list[float] = []
        right_x0s: list[float] = []
        n_cross = 0
        for x0, _y0, x1, _y1 in narrow:
            if x1 <= gx + tol:
                left_x1s.append(x1)
            elif x0 >= gx - tol:
                right_x0s.append(x0)
            else:
                n_cross += 1
        if not left_x1s or not right_x0s:
            continue
        if n_cross > max(1, len(narrow) // 5):
            continue
        gap = min(right_x0s) - max(left_x1s)
        balance = min(len(left_x1s), len(right_x0s))
        center_bonus = -abs(frac - 0.50)
        cand_key = (-n_cross, balance, round(gap, 2), round(center_bonus, 4))
        if best_key is None or cand_key > best_key:
            best_key = cand_key
            best_gutter = gx

    return best_gutter


def _order_two_column_ocr_items(results: list, box_fn, page_w: float) -> list:
    """Sort OCR boxes in reading order using adaptive gutter detection and spanning-band splits."""
    if not results:
        return []
    bounds = [box_fn(it) for it in results]
    gutter_x = _find_two_column_gutter(bounds, page_w)
    if gutter_x is None:
        return [it for _, it in sorted(zip(bounds, results), key=lambda pair: (pair[0][1], pair[0][0]))]

    tol = 0.025 * page_w
    col_items: list[tuple[str, float, float, float, object]] = []
    spanning: list[tuple[float, float, object]] = []

    for b, item in zip(bounds, results):
        x0, y0, x1, y1 = b
        ymid = 0.5 * (y0 + y1) if y1 >= y0 else y0
        if (x1 - x0) >= 0.60 * page_w:
            spanning.append((y0, x0, item))
        elif x1 <= gutter_x + tol:
            col_items.append(("L", ymid, y0, x0, item))
        elif x0 >= gutter_x - tol:
            col_items.append(("R", ymid, y0, x0, item))
        else:
            spanning.append((y0, x0, item))

    has_left = any(c[0] == "L" for c in col_items)
    has_right = any(c[0] == "R" for c in col_items)
    if not (has_left and has_right) or len(spanning) > max(2, len(results) // 2):
        return [it for _, it in sorted(zip(bounds, results), key=lambda pair: (pair[0][1], pair[0][0]))]

    spanning.sort(key=lambda s: (s[0], s[1]))
    ordered: list = []
    remaining_cols = list(col_items)

    for s_y0, _s_x0, s_item in spanning:
        band_left = sorted([c for c in remaining_cols if c[0] == "L" and c[1] < s_y0], key=lambda c: (c[2], c[3]))
        band_right = sorted([c for c in remaining_cols if c[0] == "R" and c[1] < s_y0], key=lambda c: (c[2], c[3]))
        ordered.extend(c[4] for c in band_left)
        ordered.extend(c[4] for c in band_right)
        ordered.append(s_item)
        remaining_cols = [c for c in remaining_cols if c[1] >= s_y0]

    tail_left = sorted([c for c in remaining_cols if c[0] == "L"], key=lambda c: (c[2], c[3]))
    tail_right = sorted([c for c in remaining_cols if c[0] == "R"], key=lambda c: (c[2], c[3]))
    ordered.extend(c[4] for c in tail_left)
    ordered.extend(c[4] for c in tail_right)
    return ordered


_OCR_ABSTRACT_HEAD_RE = re.compile(r"^(?:abstract|summary)\s*$", re.IGNORECASE)
_OCR_ABSTRACT_INLINE_RE = re.compile(r"^(?:abstract|summary)\s*[:.—\-]\s*(.{20,})$", re.IGNORECASE)
_OCR_NUMBERED_HEAD_RE = re.compile(
    r"^(?:(?:section|sec\.?)\s+)?"
    r"(?:[IVXLCDM]{1,5}[\.\)]|\d+(?:\.\d+){0,2}[\.\)]?)\s+"
    r"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ0-9\s,\-&/()]{1,70}$"
)


def _is_ocr_section_heading(text: str) -> bool:
    """Return True if a single OCR block is a standalone academic section heading."""
    s = (text or "").strip()
    if len(s) < 3 or len(s) > 85:
        return False
    if s[-1] in ".?!;,":
        return False
    words = s.split()
    if len(words) > 10:
        return False
    if _OCR_ABSTRACT_HEAD_RE.match(s):
        return True
    if re.search(r"\bet\s+al\.|\b(?:19|20)\d{2}\b", s, re.IGNORECASE):
        return False
    if _OCR_NUMBERED_HEAD_RE.match(s):
        return True
    if len(words) <= 6 and s[0].isupper() and normalise_section_kind(s) != "other":
        return True
    return False


def _structure_ocr_paragraphs(body: list[Paragraph]) -> tuple[str, list[Paragraph], list[Section]]:
    """Infer title, abstract, and classified ``Section`` hierarchy from ordered OCR paragraphs.

    Falls back to ``("", [], [Section("", "other", body)])`` when no headings are detected.
    """
    has_any_heading = any(
        _is_ocr_section_heading(p.text) or bool(_OCR_ABSTRACT_INLINE_RE.match(p.text))
        for p in body
    )
    if not has_any_heading:
        return "", [], [Section("", "other", body)]

    title = ""
    abstract: list[Paragraph] = []
    sections: list[Section] = []
    tracker = SectionHierarchyTracker()

    in_abstract = False
    cur_heading: str | None = None
    cur_kind = "other"
    cur_level = 1
    cur_paras: list[Paragraph] = []
    pre_heading_paras: list[Paragraph] = []

    def _flush_current() -> None:
        nonlocal cur_heading, cur_paras
        if cur_heading is not None and (cur_paras or cur_heading):
            sections.append(Section(cur_heading, cur_kind, list(cur_paras), level=cur_level))
        cur_paras = []

    for p in body:
        txt = (p.text or "").strip()
        if not txt:
            continue

        m_abs_inline = _OCR_ABSTRACT_INLINE_RE.match(txt)
        if m_abs_inline and cur_heading is None:
            abstract.append(Paragraph(m_abs_inline.group(1).strip(), p.page))
            in_abstract = False
            continue

        if _OCR_ABSTRACT_HEAD_RE.match(txt) and cur_heading is None:
            in_abstract = True
            continue

        if _is_ocr_section_heading(txt):
            in_abstract = False
            if cur_heading is None and pre_heading_paras:
                # Extract probable title from the first pre-heading block on page 0
                first_pre = pre_heading_paras[0]
                if (
                    first_pre.page == 0
                    and 8 <= len(first_pre.text) <= 180
                    and not first_pre.text.endswith(".")
                    and not is_front_matter_metadata_text(first_pre.text)
                ):
                    title = first_pre.text
                    rem_pre = [
                        pp for pp in pre_heading_paras[1:]
                        if not is_front_matter_metadata_text(pp.text)
                    ]
                else:
                    rem_pre = [
                        pp for pp in pre_heading_paras
                        if not (pp.page == 0 and is_front_matter_metadata_text(pp.text))
                    ]
                if rem_pre:
                    lead_kind = "introduction" if abstract else "other"
                    sections.append(Section("", lead_kind, rem_pre))
                pre_heading_paras = []
            else:
                _flush_current()

            cur_heading = txt
            cur_kind, cur_level = tracker.resolve(txt)
            cur_paras = []
            continue

        if in_abstract:
            abstract.append(p)
        elif cur_heading is None:
            pre_heading_paras.append(p)
        else:
            cur_paras.append(p)

    if cur_heading is not None:
        _flush_current()
    elif pre_heading_paras:
        first_pre = pre_heading_paras[0]
        if (
            not title
            and first_pre.page == 0
            and 8 <= len(first_pre.text) <= 180
            and not first_pre.text.endswith(".")
            and not is_front_matter_metadata_text(first_pre.text)
        ):
            title = first_pre.text
            rem_pre = [pp for pp in pre_heading_paras[1:] if not is_front_matter_metadata_text(pp.text)]
        else:
            rem_pre = pre_heading_paras
        if rem_pre:
            sections.append(Section("", "introduction" if abstract else "other", rem_pre))

    if not sections and body and not abstract:
        return "", [], [Section("", "other", body)]

    return title, abstract, sections


def extract_ocr(
    pdf_path: str,
    key: str | None = None,
    engine: str | None = None,
    dpi: int | None = None,
) -> Document:
    """Render PDF pages to images and extract text into a Document(..., extraction='ocr').

    Produces paragraphs with page tracking and cuts references/bibliography
    consistently with PyMuPDF extraction.
    """
    import fitz

    key = key or os.path.basename(pdf_path).strip().replace(" ", "_").lower()
    engine = engine or config.OCR_ENGINE or "easyocr"
    dpi = dpi or config.OCR_DPI or 150

    doc = fitz.open(pdf_path)
    pages: list[list[str]] = []
    try:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width, pix.n))
            if pix.n >= 4:
                img_np = img_np[:, :, :3]
            page_paras = ocr_page_image(img_np, engine=engine)
            pages.append(page_paras)
    finally:
        doc.close()

    # Drop repeating running headers/footers repeated on >=30% of pages
    npages = len(pages)
    seen_on: dict[str, int] = {}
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
    n_bib = max(0, len(flat) - cut - 1) if cut is not None else 0
    title, abstract, sections = _structure_ocr_paragraphs(body)

    return Document(
        key=key,
        title=title,
        abstract=abstract,
        sections=sections,
        figures=[],
        extraction="ocr",
        n_bib=n_bib,
    )
