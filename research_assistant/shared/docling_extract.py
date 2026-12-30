# research_assistant/shared/docling_extract.py
"""Docling-based document extraction for scientific papers.

Converts full-text PDFs into canonical Document representations:
- Clean paragraph hierarchy and section kind categorization
- Accurate multi-panel and vector-plot figure detection + high-res image crops
- Table structure recognition with clean Markdown output (never cropped as images)
- Mathematical formula extraction
- Dynamic preflight OCR routing (native Apple Vision on macOS, EasyOCR on Linux)
- Reading-order traversal with automatic bibliography exclusion
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import re
import sys
import threading
from typing import Optional, Tuple

from research_assistant import config
from research_assistant.shared.atomic import atomic_write
from research_assistant.shared.extract import (
    Document,
    Figure,
    Formula,
    Paragraph,
    Section,
    SectionHierarchyTracker,
    _BIB_HEAD,
    is_running_header,
    normalise_section_kind,
)
from research_assistant.shared.bibliography import reference_runs
from research_assistant.shared.log import get_logger
from research_assistant.shared.universal_schema import (
    DiscourseRole,
    FootnoteItem,
    infer_discourse_role,
    is_front_matter_metadata_text,
    is_numbered_section_heading,
    is_valid_decoded_formula,
    normalize_pdf_math_glyphs,
    should_stitch_formula_with_next,
    should_stitch_formula_with_prev,
    split_inline_abstract_prefix,
)

try:
    from docling_core.types.doc import DocItemLabel
except ImportError:
    DocItemLabel = None

logger = get_logger("docling_extract")

_DIGITAL_CONVERTER = None
_DIGITAL_NO_FORMULA_CONVERTER = None
_OCR_CONVERTER = None
_OCR_NO_FORMULA_CONVERTER = None
_FORCE_OCR_CONVERTER = None
_FORCE_OCR_NO_FORMULA_CONVERTER = None
_CONVERTER_LOCK = threading.RLock()
_ACTIVE_CONVERSIONS = 0

DOCLING_CACHE_SCHEMA_VERSION = 2


def _reset_converters_at_fork() -> None:
    """Reset converter lock and cached instances in forked child processes."""
    global _DIGITAL_CONVERTER, _DIGITAL_NO_FORMULA_CONVERTER
    global _OCR_CONVERTER, _OCR_NO_FORMULA_CONVERTER, _FORCE_OCR_CONVERTER, _FORCE_OCR_NO_FORMULA_CONVERTER
    global _CONVERTER_LOCK, _ACTIVE_CONVERSIONS
    _CONVERTER_LOCK = threading.RLock()
    _ACTIVE_CONVERSIONS = 0
    _DIGITAL_CONVERTER = None
    _DIGITAL_NO_FORMULA_CONVERTER = None
    _OCR_CONVERTER = None
    _OCR_NO_FORMULA_CONVERTER = None
    _FORCE_OCR_CONVERTER = None
    _FORCE_OCR_NO_FORMULA_CONVERTER = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_converters_at_fork)


@contextlib.contextmanager
def _conversion_session():
    """Track active in-process Docling conversions so sibling release_converters() does not clear live models."""
    global _ACTIVE_CONVERSIONS
    with _CONVERTER_LOCK:
        _ACTIVE_CONVERSIONS += 1
    try:
        yield
    finally:
        with _CONVERTER_LOCK:
            _ACTIVE_CONVERSIONS = max(0, _ACTIVE_CONVERSIONS - 1)


def needs_ocr(pdf_path: str, min_chars_per_page: Optional[int] = None) -> bool:
    """Fast PyMuPDF preflight check to determine if a PDF requires full-page OCR.

    Checks:
    1. Average characters per page below threshold (default from config.OCR_MIN_CHARS_PER_PAGE).
    2. Hybrid scans where >= 20% of pages contain images and < 20 digital characters.
    3. Encoding errors where > 5% of digital text consists of replacement characters (\\ufffd).
    """
    if not os.path.isfile(pdf_path):
        return False

    threshold = (
        min_chars_per_page
        if min_chars_per_page is not None
        else config.OCR_MIN_CHARS_PER_PAGE
    )

    try:
        import fitz

        doc = fitz.open(pdf_path)
        try:
            num_pages = len(doc)
            if num_pages == 0:
                return False

            total_chars = 0
            empty_or_image_pages = 0
            replacement_chars = 0

            for page in doc:
                text = page.get_text() or ""
                stripped = text.strip()
                char_count = len(stripped)
                total_chars += char_count

                if char_count < 20 and len(page.get_images()) > 0:
                    empty_or_image_pages += 1

                replacement_chars += text.count("\ufffd")

            avg_chars = total_chars / max(1, num_pages)
            if avg_chars < threshold:
                return True

            if (empty_or_image_pages / num_pages) >= 0.2:
                return True

            if total_chars > 0 and (replacement_chars / total_chars) > 0.05:
                return True

            return False
        finally:
            doc.close()
    except Exception as exc:
        logger.debug("needs_ocr check failed for %s: %s", pdf_path, exc)
        return False


def _trim_native_memory() -> None:
    """Run Python GC and return unused glibc heap pages to the OS on Linux."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def release_converters() -> None:
    """Release cached Docling converters and reclaim native/PyTorch memory."""
    global _DIGITAL_CONVERTER, _DIGITAL_NO_FORMULA_CONVERTER
    global _OCR_CONVERTER, _OCR_NO_FORMULA_CONVERTER, _FORCE_OCR_CONVERTER, _FORCE_OCR_NO_FORMULA_CONVERTER
    with _CONVERTER_LOCK:
        if _ACTIVE_CONVERSIONS > 0:
            return
        had_converter = any(
            c is not None
            for c in (
                _DIGITAL_CONVERTER,
                _DIGITAL_NO_FORMULA_CONVERTER,
                _OCR_CONVERTER,
                _OCR_NO_FORMULA_CONVERTER,
                _FORCE_OCR_CONVERTER,
                _FORCE_OCR_NO_FORMULA_CONVERTER,
            )
        )
        _DIGITAL_CONVERTER = None
        _DIGITAL_NO_FORMULA_CONVERTER = None
        _OCR_CONVERTER = None
        _OCR_NO_FORMULA_CONVERTER = None
        _FORCE_OCR_CONVERTER = None
        _FORCE_OCR_NO_FORMULA_CONVERTER = None
    if had_converter:
        _trim_native_memory()


def _pdf_backend_class():
    """Return the PDF backend class configured for Docling conversion.

    Defaults to PyPdfiumDocumentBackend: docling-parse's C++ shape decoder can
    allocate >6 GB on a single vector-heavy figure page (e.g. 10k+ matplotlib
    drawing paths), OOM-killing long-lived server processes like Streamlit.
    """
    backend_name = getattr(config, "DOCLING_PDF_BACKEND", "pypdfium2").strip().lower()
    if backend_name in ("docling_parse", "docling-parse", "threaded_docling_parse"):
        from docling.backend.docling_parse_backend import ThreadedDoclingParseDocumentBackend

        return ThreadedDoclingParseDocumentBackend
    from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend

    return PyPdfiumDocumentBackend


def _pipeline_memory_kwargs() -> dict:
    """Common memory-bounding options for StandardPdfPipeline."""
    from docling.datamodel.accelerator_options import AcceleratorOptions

    batch_size = max(1, int(getattr(config, "DOCLING_BATCH_SIZE", 1)))
    queue_max_size = max(2, int(getattr(config, "DOCLING_QUEUE_MAX_SIZE", 4)))
    num_threads = max(1, int(getattr(config, "DOCLING_NUM_THREADS", 2)))
    return {
        # extract_docling() renders clean padded figure crops on demand via PyMuPDF
        # at config.DOCLING_IMAGE_SCALE, so Docling does not need 2x full-page bitmaps
        # or base64 picture blobs in memory / cache JSON.
        "generate_picture_images": False,
        "generate_page_images": False,
        "images_scale": 1.0,
        "layout_batch_size": batch_size,
        "table_batch_size": batch_size,
        "ocr_batch_size": batch_size,
        "queue_max_size": queue_max_size,
        "accelerator_options": AcceleratorOptions(num_threads=num_threads),
    }


_CODE_FORMULA_STOP_PATCHED = False


def _has_gpu_or_mps_accelerator() -> bool:
    """Return True when CUDA or Apple Silicon MPS acceleration is available to PyTorch."""
    try:
        import torch

        if torch.cuda.is_available():
            return True
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return True
    except Exception:
        pass
    return False


def resolve_formula_engine() -> str:
    """Resolve active formula enrichment mode: ``'vlm'``, ``'docling'``, or ``'glyph'``."""
    if not getattr(config, "DOCLING_DO_FORMULA_ENRICHMENT", True):
        return "glyph"
    raw = (
        os.environ.get("CITATION_DOCLING_FORMULA_ENGINE")
        or getattr(config, "DOCLING_FORMULA_ENGINE", "auto")
        or "auto"
    ).strip().lower()
    if raw in ("glyph", "none", "off", "false", "0", "orig"):
        return "glyph"
    if raw in ("vlm", "cloud", "vertex", "gemma", "llm"):
        return "vlm"
    if raw in ("docling", "codeformula", "local"):
        return "docling"
    llm_backend = str(getattr(config, "LLM_BACKEND", "ollama") or "ollama").strip().lower()
    if llm_backend in ("vertex", "openai"):
        return "vlm"
    return "docling"


def _patch_docling_code_formula_fast_stop() -> None:
    """Work around Docling 2.133 CodeFormulaVlmModel omitting stop_strings and using max_new_tokens=2048."""
    global _CODE_FORMULA_STOP_PATCHED
    if _CODE_FORMULA_STOP_PATCHED:
        return
    try:
        from docling.models.stages.code_formula import code_formula_vlm_model as cfm_mod

        orig_input_cls = getattr(cfm_mod, "VlmEngineInput", None)
        if orig_input_cls is not None and not getattr(orig_input_cls, "_marvin_fast_stop", False):
            max_toks = max(128, int(os.environ.get("CITATION_DOCLING_FORMULA_MAX_TOKENS", "512")))
            stop_list = ["<end_of_utterance>", "</formula>", "</doctag>", "</code>"]

            def _fast_vlm_engine_input(*args, **kwargs):
                kwargs["max_new_tokens"] = min(int(kwargs.get("max_new_tokens", max_toks)), max_toks)
                if not kwargs.get("stop_strings"):
                    kwargs["stop_strings"] = list(stop_list)
                return orig_input_cls(*args, **kwargs)

            _fast_vlm_engine_input._marvin_fast_stop = True  # type: ignore[attr-defined]
            cfm_mod.VlmEngineInput = _fast_vlm_engine_input  # type: ignore[assignment]

        vlm_cls = getattr(cfm_mod, "CodeFormulaVlmModel", None)
        if vlm_cls is not None:
            has_accel = _has_gpu_or_mps_accelerator()
            default_bs = "24" if has_accel else "2"
            min_bs = 5 if has_accel else 1
            vlm_cls.elements_batch_size = max(
                min_bs, int(os.environ.get("CITATION_DOCLING_FORMULA_BATCH_SIZE", default_bs))
            )
        _CODE_FORMULA_STOP_PATCHED = True
    except Exception as exc:
        logger.debug("Docling CodeFormula fast-stop patch skipped: %s", exc)


def _configure_enrichment_options(opts, enable_formula: bool = True) -> None:
    """Enable heading hierarchy and local CodeFormulaV2 formula-only decoding when supported."""
    if hasattr(opts, "heading_hierarchy_options") and opts.heading_hierarchy_options is not None:
        try:
            opts.heading_hierarchy_options.enabled = True
        except Exception:
            pass
    if enable_formula and getattr(config, "DOCLING_DO_FORMULA_ENRICHMENT", True):
        _patch_docling_code_formula_fast_stop()
        try:
            opts.do_formula_enrichment = True
            if hasattr(opts, "code_formula_options") and opts.code_formula_options is not None:
                opts.code_formula_options.extract_formulas = True
                opts.code_formula_options.extract_code = False
                mspec = getattr(opts.code_formula_options, "model_spec", None)
                if mspec is not None:
                    mspec.max_new_tokens = max(
                        128, int(os.environ.get("CITATION_DOCLING_FORMULA_MAX_TOKENS", "512"))
                    )
                    # Avoid software-emulated bfloat16 on AVX2-only CPUs (e.g. AMD EPYC Zen 2).
                    if not _has_gpu_or_mps_accelerator() and not os.environ.get("CITATION_DOCLING_FORMULA_DTYPE"):
                        for ov in (getattr(mspec, "engine_overrides", None) or {}).values():
                            if getattr(ov, "torch_dtype", None) == "bfloat16":
                                ov.torch_dtype = "float32"
                            ex_cfg = getattr(ov, "extra_config", None)
                            if isinstance(ex_cfg, dict) and ex_cfg.get("torch_dtype") == "bfloat16":
                                ex_cfg["torch_dtype"] = "float32"
        except Exception:
            pass


def get_digital_converter(enable_formula: bool = True):
    """Lazily instantiate the high-performance digital converter (no OCR)."""
    global _DIGITAL_CONVERTER, _DIGITAL_NO_FORMULA_CONVERTER
    with _CONVERTER_LOCK:
        target_cache = _DIGITAL_CONVERTER if enable_formula else _DIGITAL_NO_FORMULA_CONVERTER
        if target_cache is not None:
            return target_cache

        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        opts = PdfPipelineOptions(
            do_ocr=False,
            do_table_structure=config.DOCLING_DO_TABLE_STRUCTURE,
            **_pipeline_memory_kwargs(),
        )
        _configure_enrichment_options(opts, enable_formula=enable_formula)
        conv = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=opts,
                    backend=_pdf_backend_class(),
                )
            }
        )
        if enable_formula:
            _DIGITAL_CONVERTER = conv
        else:
            _DIGITAL_NO_FORMULA_CONVERTER = conv
        return conv


def get_ocr_converter(force_full_page_ocr: bool = False, enable_formula: bool = True):
    """Lazily instantiate the OCR-enabled converter."""
    global _OCR_CONVERTER, _OCR_NO_FORMULA_CONVERTER, _FORCE_OCR_CONVERTER, _FORCE_OCR_NO_FORMULA_CONVERTER
    with _CONVERTER_LOCK:
        if force_full_page_ocr:
            cached = _FORCE_OCR_CONVERTER if enable_formula else _FORCE_OCR_NO_FORMULA_CONVERTER
        else:
            cached = _OCR_CONVERTER if enable_formula else _OCR_NO_FORMULA_CONVERTER
        if cached is not None:
            return cached

        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            EasyOcrOptions,
            OcrMacOptions,
            PdfPipelineOptions,
        )
        from docling.document_converter import DocumentConverter, PdfFormatOption

        ocr_langs = list(getattr(config, "OCR_LANGS", ("en",)) or ("en",))
        if sys.platform == "darwin":
            mac_langs = ["en-US"] if ocr_langs == ["en"] else ocr_langs
            ocr_opts = OcrMacOptions(
                lang=mac_langs, recognition="accurate", force_full_page_ocr=force_full_page_ocr
            )
        else:
            ocr_opts = EasyOcrOptions(lang=ocr_langs, force_full_page_ocr=force_full_page_ocr)

        opts = PdfPipelineOptions(
            do_ocr=True,
            ocr_options=ocr_opts,
            do_table_structure=config.DOCLING_DO_TABLE_STRUCTURE,
            **_pipeline_memory_kwargs(),
        )
        _configure_enrichment_options(opts, enable_formula=enable_formula)
        conv = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=opts,
                    backend=_pdf_backend_class(),
                )
            }
        )
        if force_full_page_ocr:
            if enable_formula:
                _FORCE_OCR_CONVERTER = conv
            else:
                _FORCE_OCR_NO_FORMULA_CONVERTER = conv
        else:
            if enable_formula:
                _OCR_CONVERTER = conv
            else:
                _OCR_NO_FORMULA_CONVERTER = conv
        return conv


def _docling_cache_path(pdf_path: str) -> str:
    stem = os.path.splitext(os.path.basename(pdf_path))[0]
    return os.path.join(config.DOCLING_CACHE_DIR, f"{stem}.v{DOCLING_CACHE_SCHEMA_VERSION}.docling.json")


def _extract_hybrid_ocr_pages(
    pdf_path: str,
    page_indices: list[int],
    force_full_page: bool = False,
) -> tuple[dict[int, list[Paragraph]], list[FootnoteItem]]:
    """Run layout-preserving Docling OCR selectively on *page_indices* of a hybrid PDF."""
    import tempfile
    import fitz

    by_page: dict[int, list[Paragraph]] = {}
    extra_footnotes: list[FootnoteItem] = []
    if not page_indices or not os.path.isfile(pdf_path):
        return by_page, extra_footnotes

    tmp_pdf = None
    try:
        src = fitz.open(pdf_path)
        sub = fitz.open()
        valid_map: dict[int, int] = {}
        try:
            for sub_idx, orig_p in enumerate(page_indices):
                if 0 <= orig_p < len(src):
                    sub.insert_pdf(src, from_page=orig_p, to_page=orig_p)
                    valid_map[sub_idx] = orig_p
            if not valid_map:
                return by_page, extra_footnotes
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
                tmp_pdf = tf.name
            sub.save(tmp_pdf)
        finally:
            sub.close()
            src.close()

        ocr_conv = get_ocr_converter(
            force_full_page_ocr=force_full_page,
            enable_formula=(resolve_formula_engine() == "docling"),
        )
        sub_doc = ocr_conv.convert(tmp_pdf).document
        for item, _lvl in sub_doc.iterate_items():
            lbl = str(getattr(item, "label", "")).lower()
            sub_p0 = 0
            if getattr(item, "prov", None) and len(item.prov) > 0:
                sub_p0 = max(0, item.prov[0].page_no - 1)
            orig_page = valid_map.get(sub_p0, page_indices[0])
            if any(skip in lbl for skip in ("page_header", "page_footer", "caption", "reference")):
                continue
            txt = (getattr(item, "text", "") or "").strip()
            if not txt:
                txt = normalize_pdf_math_glyphs(getattr(item, "orig", "") or "")
            if not txt:
                continue
            if "footnote" in lbl:
                m_fn = re.match(r"^([0-9∗*†‡§]+)[.\s)\]]+(.+)$", txt)
                marker = m_fn.group(1) if m_fn else str(len(extra_footnotes) + 1)
                body_fn = m_fn.group(2).strip() if m_fn else txt
                extra_footnotes.append(
                    FootnoteItem(
                        id=f"fn_ocr_{orig_page}_{len(extra_footnotes) + 1}",
                        marker=marker,
                        text=body_fn,
                        page=orig_page,
                    )
                )
            elif "formula" in lbl:
                by_page.setdefault(orig_page, []).append(Paragraph(f"$$ {txt} $$", orig_page, atomic=True))
            else:
                by_page.setdefault(orig_page, []).append(Paragraph(txt, orig_page))
    except Exception as exc:
        logger.debug("Selective hybrid page OCR failed for %s pages %s: %s", pdf_path, page_indices, exc)
    finally:
        if tmp_pdf and os.path.exists(tmp_pdf):
            try:
                os.remove(tmp_pdf)
            except OSError:
                pass
    return by_page, extra_footnotes


def _fallback_tei_abstract(pdf_path: str) -> list[Paragraph]:
    """Tier-4 fallback: recover verified <abstract> from cached GROBID TEI if present on disk."""
    try:
        from research_assistant.shared.extract import find_cached_tei, parse_tei

        tei_dir = getattr(config, "GROBID_TEI_DIR", "")
        if not tei_dir or not os.path.isdir(tei_dir):
            return []
        stem = os.path.splitext(os.path.basename(pdf_path))[0]
        for suffix in (".grobid.tei.xml", ".fulltext.tei.xml", ".tei.xml"):
            cand = os.path.join(tei_dir, stem + suffix)
            if os.path.isfile(cand):
                with open(cand, "rb") as fh:
                    tei_doc = parse_tei(fh.read(), key=stem)
                if tei_doc.abstract:
                    return list(tei_doc.abstract)
        found = find_cached_tei(tei_dir, pdf_path)
        if found and os.path.isfile(found):
            with open(found, "rb") as fh:
                tei_doc = parse_tei(fh.read(), key=stem)
            if tei_doc.abstract:
                return list(tei_doc.abstract)
    except Exception:
        pass
    return []


def _populate_figure_refs(sections: list[Section], figures: list[Figure]) -> None:
    """Attach up to 3 referring body sentences (e.g. 'Fig. 2 shows...') to each Figure/Table."""
    if not sections or not figures:
        return
    patterns: list[tuple[Figure, re.Pattern[str]]] = []
    for fig in figures:
        m = re.match(r"^(Figure|Fig\.?|Table|Tab\.?)\s*([0-9IVXivx]+[A-Za-z]?)", fig.label or "", re.IGNORECASE)
        if not m:
            continue
        num = re.escape(m.group(2))
        if fig.kind == "table":
            pat = re.compile(rf"\bTab(?:le|les)?\.?\s*{num}\b", re.IGNORECASE)
        else:
            pat = re.compile(rf"\bFig(?:ure|ures|s)?\.?\s*{num}\b", re.IGNORECASE)
        patterns.append((fig, pat))
    if not patterns:
        return

    sent_split = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
    for sec in sections:
        for para in sec.paragraphs:
            for sent in sent_split.split(para.text or ""):
                s_clean = " ".join(sent.split()).strip()
                if len(s_clean) < 20:
                    continue
                for fig, pat in patterns:
                    if len(fig.refs) < 3 and pat.search(s_clean) and s_clean not in fig.refs:
                        fig.refs.append(s_clean)


def _drop_reference_runs(paras: list[Paragraph]) -> tuple[list[Paragraph], int]:
    """Drop runs of reference entries (see shared.bibliography) from one section's paragraphs.

    Returns the kept paragraphs and how many were dropped. Runs are found per section,
    so they never cross a heading.
    """
    runs = reference_runs([p.text for p in paras])
    if not runs:
        return list(paras), 0
    drop = {i for start, end in runs for i in range(start, end)}
    return [p for i, p in enumerate(paras) if i not in drop], len(drop)


def _doc_has_unenriched_formulas(doc) -> bool:
    """Return True if *doc* contains formula items whose decoded text is completely empty."""
    if not hasattr(doc, "iterate_items"):
        return False
    has_formula = False
    for item, _lvl in doc.iterate_items():
        lbl = str(getattr(item, "label", "")).lower()
        if "formula" in lbl:
            has_formula = True
            raw_f = (getattr(item, "text", "") or "").strip()
            if is_valid_decoded_formula(raw_f):
                return False
    return has_formula


def is_stale_formula_cache(pdf_path: str) -> bool:
    """Return True when *pdf_path* has a cached Docling JSON lacking formula enrichment while holding blank formulas."""
    cache_file = _docling_cache_path(pdf_path)
    if not os.path.isfile(cache_file):
        return False
    try:
        from docling_core.types.doc.document import DoclingDocument

        with open(cache_file, "r", encoding="utf-8") as fh:
            doc_data = json.load(fh)
        if not isinstance(doc_data, dict) or doc_data.get("_marvin_formula_enriched"):
            return False
        clean_data = {k: v for k, v in doc_data.items() if not k.startswith("_marvin_")}
        doc = DoclingDocument.model_validate(clean_data)
        return _doc_has_unenriched_formulas(doc)
    except Exception:
        return False


def extract_docling(
    pdf_path: str,
    key: Optional[str] = None,
    images_dir: Optional[str] = None,
    force_ocr: Optional[bool] = None,
    enable_ocr: Optional[bool] = None,
    ocr_engine: Optional[str] = None,
    use_cache: bool = True,
) -> Document:
    """Extract full-text, structured tables, and clean figure crops using Docling.

    Returns a canonical research_assistant Document instance.
    """
    env_disable_ocr = os.environ.get("DOCLING_DISABLE_OCR", "0").lower() in ("1", "true", "yes")
    if env_disable_ocr or enable_ocr is False:
        ocr_allowed = False
    elif enable_ocr is True or force_ocr is True:
        ocr_allowed = True
    else:
        ocr_allowed = bool(getattr(config, "OCR_ENABLED", True))

    effective_ocr_engine = (
        ocr_engine or getattr(config, "OCR_ENGINE", "easyocr") or "easyocr"
    ).strip().lower()

    key = key or os.path.basename(pdf_path).strip().replace(" ", "_").lower()
    images_dir = images_dir or config.IMAGES_DIR
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(config.DOCLING_CACHE_DIR, exist_ok=True)

    do_ocr = (
        False
        if not ocr_allowed
        else (bool(force_ocr) if force_ocr is not None else needs_ocr(pdf_path))
    )

    if do_ocr and effective_ocr_engine == "vlm":
        from research_assistant.shared.ocr import extract_ocr

        logger.info("Routing %s to Vision LLM OCR…", os.path.basename(pdf_path))
        return extract_ocr(pdf_path, key=key, engine="vlm")

    cache_file = _docling_cache_path(pdf_path)
    doc = None
    extraction_mode = "docling"
    formula_engine = resolve_formula_engine()
    use_local_docling_formula = formula_engine == "docling"
    use_vlm_formula = formula_engine == "vlm"

    if use_cache and os.path.isfile(cache_file):
        try:
            from docling_core.types.doc.document import DoclingDocument

            with open(cache_file, "r", encoding="utf-8") as fh:
                doc_data = json.load(fh)
            was_formula_enriched = bool(isinstance(doc_data, dict) and doc_data.pop("_marvin_formula_enriched", False))
            if isinstance(doc_data, dict):
                for extra_k in [k for k in doc_data if k.startswith("_marvin_")]:
                    doc_data.pop(extra_k, None)
            doc = DoclingDocument.model_validate(doc_data)
            formula_wanted = bool(formula_engine != "glyph" and not do_ocr)
            if formula_wanted and not was_formula_enriched and _doc_has_unenriched_formulas(doc):
                if use_vlm_formula and os.path.isfile(pdf_path):
                    from research_assistant.shared.formula_vlm import enrich_docling_formulas_vlm

                    logger.info(
                        "Upgrading unenriched formula cache in-place via batched VLM for %s",
                        key,
                    )
                    _n_enr, all_ok = enrich_docling_formulas_vlm(doc, pdf_path)
                    if all_ok:
                        try:
                            upgraded_doc = doc.model_dump(mode="json")
                            if isinstance(upgraded_doc, dict):
                                upgraded_doc["_marvin_formula_enriched"] = True
                            with atomic_write(cache_file) as fh:
                                json.dump(upgraded_doc, fh)
                        except Exception as exc:
                            logger.warning("Failed to update upgraded Docling formula cache for %s: %s", key, exc)
                    extraction_mode = "docling_cached"
                else:
                    logger.info(
                        "Invalidating stale unenriched formula cache for %s — re-converting with formula enrichment",
                        key,
                    )
                    doc = None
            else:
                extraction_mode = "docling_cached"
                logger.debug("Loaded cached Docling document for %s", key)
        except Exception as exc:
            logger.warning("Failed to load cached Docling document %s: %s", cache_file, exc)
            doc = None

    if doc is None:
        with _conversion_session():
            converter = (
                get_ocr_converter(enable_formula=use_local_docling_formula)
                if do_ocr
                else get_digital_converter(enable_formula=use_local_docling_formula)
            )
            extraction_mode = "docling_ocr" if do_ocr else "docling"

            logger.info("Converting %s via %s…", os.path.basename(pdf_path), extraction_mode)
            try:
                conv_res = converter.convert(pdf_path)
                doc = conv_res.document
            except Exception as exc:
                # Before falling back to full OCR on a digital PDF, check if only formula enrichment
                # model weights were unavailable offline and retry the digital converter without VLM formula weights.
                if not do_ocr:
                    try:
                        fallback_dig = get_digital_converter(enable_formula=False)
                        if fallback_dig is not converter:
                            conv_res = fallback_dig.convert(pdf_path)
                            doc = conv_res.document
                    except Exception:
                        doc = None
                if doc is None:
                    if not do_ocr and ocr_allowed:
                        if effective_ocr_engine == "vlm":
                            from research_assistant.shared.ocr import extract_ocr

                            logger.warning(
                                "Digital Docling conversion failed for %s (%s) — retrying with Vision LLM OCR.",
                                key,
                                exc,
                            )
                            return extract_ocr(pdf_path, key=key, engine="vlm")
                        logger.warning("Digital Docling conversion failed for %s (%s) — retrying with OCR.", key, exc)
                        conv_res = get_ocr_converter(enable_formula=use_local_docling_formula).convert(pdf_path)
                        doc = conv_res.document
                        extraction_mode = "docling_ocr"
                    elif do_ocr:
                        logger.warning("OCR Docling conversion failed for %s (%s) — falling back to digital converter.", key, exc)
                        conv_res = get_digital_converter(enable_formula=False).convert(pdf_path)
                        doc = conv_res.document
                        extraction_mode = "docling"
                    else:
                        raise

            # Fallback check: if digital conversion returned zero texts, retry with OCR if permitted
            if not do_ocr and ocr_allowed and len(getattr(doc, "texts", []) or []) == 0:
                if effective_ocr_engine == "vlm":
                    from research_assistant.shared.ocr import extract_ocr

                    logger.info("Digital Docling produced 0 texts for %s — retrying with Vision LLM OCR…", key)
                    try:
                        vlm_doc = extract_ocr(pdf_path, key=key, engine="vlm")
                        if vlm_doc.abstract or any(s.paragraphs for s in vlm_doc.sections):
                            return vlm_doc
                    except Exception as exc:
                        logger.warning("Vision LLM OCR fallback conversion failed for %s: %s", key, exc)
                else:
                    logger.info("Digital Docling produced 0 texts for %s — retrying with OCR…", key)
                    try:
                        conv_res = get_ocr_converter(enable_formula=use_local_docling_formula).convert(pdf_path)
                        doc = conv_res.document
                        extraction_mode = "docling_ocr"
                    except Exception as exc:
                        logger.warning("OCR fallback conversion failed for %s: %s", key, exc)

            vlm_formula_completed = True
            if use_vlm_formula and os.path.isfile(pdf_path) and _doc_has_unenriched_formulas(doc):
                from research_assistant.shared.formula_vlm import enrich_docling_formulas_vlm

                _n_enr, vlm_formula_completed = enrich_docling_formulas_vlm(doc, pdf_path)

            # Cache converted Docling document JSON for fast subsequent runs
            try:
                dumped_doc = doc.model_dump(mode="json")
                if isinstance(dumped_doc, dict):
                    is_enriched = (
                        (use_local_docling_formula and extraction_mode == "docling")
                        or (use_vlm_formula and vlm_formula_completed)
                    )
                    dumped_doc["_marvin_formula_enriched"] = bool(is_enriched)
                with atomic_write(cache_file) as fh:
                    json.dump(dumped_doc, fh)
            except Exception as exc:
                logger.warning("Failed to write Docling cache for %s: %s", key, exc)

            conv_res = None
            _trim_native_memory()

    # ─── 1. Map Body Sections, Front-Matter, Abstracts, Formulas & Footnotes ──
    sections: list[Section] = []
    current_heading = ""
    current_heading_level: int | None = None
    sec_tracker = SectionHierarchyTracker()
    current_paras: list[Paragraph] = []
    in_bibliography = False
    in_front_matter = True
    saw_front_matter_signal = False
    last_para_has_open_formula = False
    n_bib = 0  # labelled reference items + items under a bibliography heading + run drops

    title = doc.name or key
    title_captured = False
    abstract: list[Paragraph] = []
    saw_explicit_abstract_heading = False
    footnotes: list[FootnoteItem] = []
    formulas: list[Formula] = []
    front_matter: dict = {"metadata_lines": [], "headers": []}

    # Selective per-page OCR rescue for hybrid PDFs (digital main text + scanned/corrupt pages)
    hybrid_ocr_pages: dict[int, list[Paragraph]] = {}
    if not do_ocr and ocr_allowed and os.path.isfile(pdf_path):
        try:
            from research_assistant.shared.ocr import triage_pdf_pages

            triages = triage_pdf_pages(pdf_path)
            bad_pages = [t.page_index for t in triages if t.status in ("scanned_image", "corrupt_legacy_ocr")]
            has_corrupt = any(t.status == "corrupt_legacy_ocr" for t in triages)
            if 0 < len(bad_pages) < len(triages):
                hybrid_ocr_pages, extra_fns = _extract_hybrid_ocr_pages(
                    pdf_path, bad_pages, force_full_page=has_corrupt
                )
                footnotes.extend(extra_fns)
        except Exception as exc:
            logger.debug("Hybrid per-page OCR check skipped for %s: %s", key, exc)

    spliced_hybrid_pages: set[int] = set()

    def close_section() -> None:
        """Move current_paras into the abstract or a section, minus reference runs."""
        nonlocal abstract, saw_explicit_abstract_heading, n_bib, last_para_has_open_formula
        last_para_has_open_formula = False
        kept, dropped = _drop_reference_runs(current_paras)
        n_bib += dropped
        current_paras.clear()
        if not kept:
            return
        sec_kind, sec_lvl = sec_tracker.resolve(current_heading, explicit_level=current_heading_level)
        if sec_kind == "abstract" and not abstract:
            abstract = kept
            saw_explicit_abstract_heading = True
        else:
            role = infer_discourse_role(current_heading, sec_kind, section_index=len(sections))
            sections.append(Section(current_heading, sec_kind, kept, discourse_role=role, level=sec_lvl))

    for item, _level in doc.iterate_items():
        label = str(getattr(item, "label", "")).lower()

        # Extract page (0-based)
        page_0 = 0
        item_bbox = None
        if getattr(item, "prov", None) and len(item.prov) > 0:
            page_0 = max(0, item.prov[0].page_no - 1)
            item_bbox = getattr(item.prov[0], "bbox", None)

        if page_0 >= 1 and in_front_matter:
            in_front_matter = False

        # If this page was rescued by selective hybrid OCR, splice its paragraphs once
        if page_0 in hybrid_ocr_pages and page_0 not in spliced_hybrid_pages:
            spliced_hybrid_pages.add(page_0)
            if not in_bibliography:
                current_paras.extend(hybrid_ocr_pages[page_0])
            continue
        if page_0 in spliced_hybrid_pages:
            continue

        # Skip reference items
        is_reference = False
        if DocItemLabel is not None and getattr(item, "label", None) == DocItemLabel.REFERENCE:
            is_reference = True
        elif "reference" in label:
            is_reference = True

        if is_reference:
            n_bib += 1
            continue

        # Skip running page headers, footers, and figure captions from main prose
        if any(skip in label for skip in ("page_header", "page_footer", "caption")):
            continue

        # Preserve substantive footnotes instead of discarding them
        if "footnote" in label:
            fn_raw = (getattr(item, "text", "") or getattr(item, "orig", "") or "").strip()
            if fn_raw:
                m_fn = re.match(r"^([0-9∗*†‡§]+)[.\s)\]]+(.+)$", fn_raw)
                marker = m_fn.group(1) if m_fn else str(len(footnotes) + 1)
                fn_body = m_fn.group(2).strip() if m_fn else fn_raw
                footnotes.append(
                    FootnoteItem(
                        id=f"fn_{len(footnotes) + 1}",
                        marker=marker,
                        text=fn_body,
                        page=page_0,
                    )
                )
            continue

        # In-flow display equation decoding (CodeFormulaV2 LaTeX -> deterministic PDF math fallback)
        if "formula" in label:
            if in_bibliography:
                continue
            raw_f = (getattr(item, "text", "") or "").strip()
            if is_valid_decoded_formula(raw_f):
                f_clean = " ".join(raw_f.split())
            else:
                f_clean = normalize_pdf_math_glyphs(getattr(item, "orig", "") or "")
            if not f_clean:
                continue
            formulas.append(Formula(id=f"formula_{len(formulas)}", text=f_clean, page=page_0))
            formatted_eq = f"$$ {f_clean} $$"
            in_front_matter = False
            if current_paras and should_stitch_formula_with_prev(current_paras[-1].text):
                prev_p = current_paras[-1]
                current_paras[-1] = Paragraph(f"{prev_p.text} {formatted_eq}", prev_p.page, atomic=True)
                last_para_has_open_formula = True
            else:
                current_paras.append(Paragraph(formatted_eq, page_0, atomic=True))
                last_para_has_open_formula = True
            continue

        if "section_header" in label or "title" in label:
            heading_text = (getattr(item, "text", "") or "").strip()
            if not heading_text:
                continue

            # Ignore running page headers accidentally tagged as section_header
            if is_running_header(heading_text):
                continue

            # Check if this heading indicates the bibliography / references section
            if _BIB_HEAD.match(heading_text):
                in_front_matter = False
                if not in_bibliography:
                    close_section()
                in_bibliography = True
                current_heading = heading_text
                continue

            h_kind = normalise_section_kind(heading_text)
            is_known_body_or_abs = (
                h_kind != "other"
                or is_numbered_section_heading(heading_text)
                or bool(re.match(r"^\s*(?:appendix|supplement|extended\s+data)\b", heading_text, re.I))
            )

            if "title" in label and page_0 == 0 and not title_captured and not is_known_body_or_abs:
                title = heading_text
                title_captured = True
                saw_front_matter_signal = True
                front_matter["title"] = heading_text
                continue

            if in_front_matter and page_0 == 0 and not is_known_body_or_abs:
                if not title_captured and len(heading_text) >= 12:
                    title = heading_text
                    title_captured = True
                    saw_front_matter_signal = True
                    front_matter["title"] = heading_text
                    continue
                # Bold author names or affiliation banners in 2-column Page-1 grids
                if is_front_matter_metadata_text(heading_text) or (len(heading_text.split()) <= 5 and "." not in heading_text):
                    front_matter["headers"].append(heading_text)
                    saw_front_matter_signal = True
                    continue

            in_front_matter = False
            if in_bibliography:
                in_bibliography = False
            else:
                close_section()

            current_heading = heading_text
            raw_hlvl = getattr(item, "level", None)
            current_heading_level = int(raw_hlvl) if isinstance(raw_hlvl, int) and raw_hlvl >= 1 else None
            continue

        # Standard text paragraph or list item
        text = (getattr(item, "text", "") or "").strip()
        if not text:
            continue
        if in_bibliography:
            n_bib += 1
            continue

        # Tier-2 Abstract: Inline 'Abstract — ...' or 'Executive Summary: ...' on Page 0/1
        if page_0 <= 1 and not abstract:
            inline_abs = split_inline_abstract_prefix(text)
            if inline_abs:
                abstract.append(Paragraph(inline_abs, page_0))
                saw_front_matter_signal = True
                continue

        # Front-matter quarantine & Tier-3 geometric/pre-body unheaded abstract (REVTeX / Nature / PRL)
        if in_front_matter and page_0 == 0:
            if is_front_matter_metadata_text(text):
                front_matter["metadata_lines"].append(text)
                saw_front_matter_signal = True
                continue
            alpha_frac = sum(c.isalpha() or c.isspace() for c in text) / max(1, len(text))
            is_wide_box = True
            if item_bbox is not None:
                bw = abs(float(getattr(item_bbox, "r", 0.0)) - float(getattr(item_bbox, "l", 0.0)))
                # On standard ~595-612pt PDF pages, a single column of a 2-col layout is <= 260pt;
                # a centered REVTeX/Nature abstract is >= 320pt wide.
                if 40.0 < bw < 275.0:
                    is_wide_box = False
            if (
                saw_front_matter_signal
                and not abstract
                and is_wide_box
                and 180 <= len(text) <= 2800
                and alpha_frac >= 0.58
            ):
                abstract.append(Paragraph(text, page_0))
                continue
            in_front_matter = False

        # Stitch trailing 'where ...' symbol definition onto a preceding in-flow equation
        if last_para_has_open_formula and current_paras and should_stitch_formula_with_next(text):
            prev_p = current_paras[-1]
            current_paras[-1] = Paragraph(f"{prev_p.text} {text}", prev_p.page, atomic=True)
            last_para_has_open_formula = False
            continue

        last_para_has_open_formula = False
        current_paras.append(Paragraph(text, page_0))

    for rem_page in sorted(set(hybrid_ocr_pages) - spliced_hybrid_pages):
        current_paras.extend(hybrid_ocr_pages[rem_page])

    if not in_bibliography:
        close_section()

    # Guardrail for headingless letters (e.g., PRL / APL / executive briefs) vs 1-page memos:
    # - When an explicit 'Abstract' heading is followed by an unheaded multi-paragraph letter body,
    #   keep the leading abstract paragraph(s) and split the remainder into substantive body prose.
    # - When Tier-3 unheaded width heuristic captured a sole 1-page memo block with zero body sections,
    #   restore it as substantive body prose.
    has_substantive_sections = any(
        s.kind not in ("acknowledgements", "references")
        and s.discourse_role not in (DiscourseRole.FRONT_METADATA.value, DiscourseRole.REFERENCE_LIST.value)
        for s in sections
    )
    if abstract and not has_substantive_sections:
        total_abs_chars = sum(len(p.text) for p in abstract)
        if saw_explicit_abstract_heading:
            if len(abstract) >= 2 and total_abs_chars > 1600:
                split_idx = 1
                acc_chars = len(abstract[0].text)
                while (
                    split_idx < len(abstract) - 1
                    and acc_chars < 180
                    and abstract[split_idx].page == 0
                    and "$$" not in abstract[split_idx].text
                    and acc_chars + len(abstract[split_idx].text) <= 1500
                ):
                    acc_chars += len(abstract[split_idx].text)
                    split_idx += 1
                body_paras = abstract[split_idx:]
                abstract = abstract[:split_idx]
                if body_paras:
                    sections.insert(
                        0,
                        Section(
                            "",
                            "other",
                            body_paras,
                            discourse_role=DiscourseRole.SUBSTANTIVE_BODY.value,
                        ),
                    )
        elif not sections:
            sections.append(Section("", "other", list(abstract)))
            abstract = []

    # Tier-4 Abstract fallback: check cached GROBID TEI when academic sections exist without abstract
    if not abstract and sections and os.path.isfile(pdf_path):
        has_academic_framing = any(s.kind in ("introduction", "methods", "results", "conclusion") for s in sections)
        if has_academic_framing:
            tei_abs = _fallback_tei_abstract(pdf_path)
            if tei_abs:
                abstract = tei_abs

    # ─── 2. Map Figures and Save Clean Visual Crops ───────────────────────────
    figures: list[Figure] = []
    min_px = config.DOCLING_MIN_FIG_PX
    padding = getattr(config, "DOCLING_FIGURE_PADDING", 14.0)
    scale = getattr(config, "DOCLING_IMAGE_SCALE", 2.0)

    pdf_doc = None
    doc_num_pages = len(getattr(doc, "pages", None) or {})
    if os.path.isfile(pdf_path):
        try:
            import fitz
            pdf_doc = fitz.open(pdf_path)
            doc_num_pages = len(pdf_doc)
        except Exception as exc:
            logger.debug("Could not open %s with PyMuPDF: %s", pdf_path, exc)
            pdf_doc = None

    # Index texts by self_ref for fast caption lookup
    texts_by_ref = {}
    for t_item in getattr(doc, "texts", []):
        s_ref = getattr(t_item, "self_ref", None)
        if s_ref:
            texts_by_ref[s_ref] = t_item

    # Collect raw picture items
    raw_pics = []
    for i, pic in enumerate(getattr(doc, "pictures", [])):
        fid = getattr(pic, "self_ref", None) or f"fig_{i}"
        caption = pic.caption_text(doc) or ""
        page_0 = 0
        b_raw = None
        if getattr(pic, "prov", None) and len(pic.prov) > 0:
            prov = pic.prov[0]
            page_0 = max(0, prov.page_no - 1)
            b_obj = getattr(prov, "bbox", None)
            if b_obj:
                b_raw = {
                    "l": float(b_obj.l),
                    "t": float(b_obj.t),
                    "r": float(b_obj.r),
                    "b": float(b_obj.b),
                    "coord_origin": getattr(b_obj, "coord_origin", "BOTTOMLEFT"),
                }

        # Look up caption bbox
        cap_b = None
        for cap_ref in getattr(pic, "captions", []):
            cref = getattr(cap_ref, "cref", None)
            t_obj = texts_by_ref.get(cref)
            if t_obj and getattr(t_obj, "prov", None) and len(t_obj.prov) > 0:
                cb = getattr(t_obj.prov[0], "bbox", None)
                if cb:
                    cap_b = {
                        "l": float(cb.l),
                        "t": float(cb.t),
                        "r": float(cb.r),
                        "b": float(cb.b),
                        "coord_origin": getattr(cb, "coord_origin", "BOTTOMLEFT"),
                    }
                    break

        raw_pics.append({
            "idx": i,
            "fid": fid,
            "caption": caption,
            "page_0": page_0,
            "b": b_raw,
            "cap_b": cap_b,
            "pic_obj": pic,
        })

    # Group adjacent sub-panel pictures on the same page
    by_page: dict[int, list[dict]] = {}
    for rp in raw_pics:
        by_page.setdefault(rp["page_0"], []).append(rp)

    merged_pics = []
    for p0, page_items in by_page.items():
        used = set()
        for idx1, it1 in enumerate(page_items):
            if idx1 in used:
                continue
            cur = dict(it1)
            used.add(idx1)
            if cur["b"]:
                for idx2, it2 in enumerate(page_items):
                    if idx2 in used or not it2["b"]:
                        continue
                    b1, b2 = cur["b"], it2["b"]
                    w1, h1 = abs(b1["r"] - b1["l"]), abs(b1["t"] - b1["b"])
                    w2, h2 = abs(b2["r"] - b2["l"]), abs(b2["t"] - b2["b"])

                    # Vertical arrangement (one above the other)
                    h_overlap = min(b1["r"], b2["r"]) - max(b1["l"], b2["l"])
                    v_dist = max(0.0, max(b2["b"] - b1["t"], b1["b"] - b2["t"]))
                    stacked = (h_overlap >= 0.5 * min(w1, w2)) and (v_dist <= 14.0)

                    # Horizontal arrangement (side-by-side)
                    v_overlap = min(b1["t"], b2["t"]) - max(b1["b"], b2["b"])
                    h_dist = max(0.0, max(b2["l"] - b1["r"], b1["l"] - b2["r"]))
                    side_by_side = (v_overlap >= 0.5 * min(h1, h2)) and (h_dist <= 14.0)

                    if stacked or side_by_side:
                        cur["b"] = {
                            "l": min(b1["l"], b2["l"]),
                            "r": max(b1["r"], b2["r"]),
                            "b": min(b1["b"], b2["b"]),
                            "t": max(b1["t"], b2["t"]),
                            "coord_origin": b1.get("coord_origin", "BOTTOMLEFT"),
                        }
                        if not cur["caption"].strip() and it2["caption"].strip():
                            cur["caption"] = it2["caption"]
                        if not cur["cap_b"] and it2["cap_b"]:
                            cur["cap_b"] = it2["cap_b"]
                        used.add(idx2)
            merged_pics.append(cur)

    # Render and filter figures
    try:
        for out_idx, mp in enumerate(merged_pics):
            fid = mp["fid"]
            caption = mp["caption"]
            page_0 = mp["page_0"]
            b = mp["b"]
            cap_b = mp["cap_b"]
            pic_obj = mp["pic_obj"]

            bbox = (b["l"], b["t"], b["r"], b["b"]) if b else None
            image_filename = ""
            im = None

            if pdf_doc is not None and 0 <= page_0 < len(pdf_doc) and b:
                try:
                    page_obj = pdf_doc[page_0]
                    page_w, page_h = page_obj.rect.width, page_obj.rect.height
                    coord_origin = b.get("coord_origin", "BOTTOMLEFT")
                    is_bottom_left = "BOTTOMLEFT" in str(coord_origin).upper()
                    if is_bottom_left:
                        x0 = b["l"]
                        y0 = page_h - b["t"]
                        x1 = b["r"]
                        y1 = page_h - b["b"]
                    else:
                        x0 = b["l"]
                        y0 = b["t"]
                        x1 = b["r"]
                        y1 = b["b"]

                    x0, x1 = min(x0, x1), max(x0, x1)
                    y0, y1 = min(y0, y1), max(y0, y1)

                    # Filter false positives:
                    # Check text inside unpadded box
                    test_rect = fitz.Rect(x0, y0, x1, y1)
                    text_in_rect = page_obj.get_text("text", clip=test_rect).strip()
                    bw = abs(x1 - x0)
                    bh = abs(y1 - y0)

                    # 1. Captionless text block (e.g. author profile box, header banner)
                    if not caption.strip() and len(text_in_rect) > 60:
                        logger.debug("Skipping uncaptioned text-block crop (%d chars) on page %d for %s", len(text_in_rect), page_0 + 1, key)
                        continue

                    # 2. Captionless full-page artifact (e.g. references page)
                    if not caption.strip() and (bw >= 0.75 * page_w or bh >= 0.75 * page_h) and (bw * bh >= 0.40 * page_w * page_h):
                        logger.debug("Skipping full-page false-positive crop on page %d for %s", page_0 + 1, key)
                        continue

                    px0 = max(0.0, x0 - padding)
                    py0 = max(0.0, y0 - padding)
                    px1 = min(page_w, x1 + padding)
                    py1 = min(page_h, y1 + padding)

                    # Avoid caption boundary intrusion
                    if cap_b:
                        cap_origin = cap_b.get("coord_origin", "BOTTOMLEFT")
                        if "BOTTOMLEFT" in str(cap_origin).upper():
                            cx0, cy0 = cap_b["l"], page_h - cap_b["t"]
                            cx1, cy1 = cap_b["r"], page_h - cap_b["b"]
                        else:
                            cx0, cy0 = cap_b["l"], cap_b["t"]
                            cx1, cy1 = cap_b["r"], cap_b["b"]
                        cx0, cx1 = min(cx0, cx1), max(cx0, cx1)
                        cy0, cy1 = min(cy0, cy1), max(cy0, cy1)

                        # If caption is directly below the figure
                        if cy0 >= y1 - 4.0 and cy0 <= y1 + 35.0:
                            py1 = min(py1, max(y1, cy0 - 2.0))
                        # If caption is directly above the figure
                        elif cy1 <= y0 + 4.0 and cy1 >= y0 - 35.0:
                            py0 = max(py0, min(y0, cy1 + 2.0))

                    crop_rect = fitz.Rect(px0, py0, px1, py1)
                    pix = page_obj.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=crop_rect, alpha=False)
                    from PIL import Image
                    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    bbox = (px0, py0, px1, py1)
                except Exception as exc:
                    logger.debug("PyMuPDF padded crop failed for %s pic %d: %s", key, out_idx, exc)
                    im = None

            if im is None:
                try:
                    im = pic_obj.get_image(doc)
                except Exception as exc:
                    logger.debug("Figure crop extraction failed for %s pic %d: %s", key, out_idx, exc)
                    im = None

            if im is not None:
                w, h = im.size
                aspect = w / max(1, h)
                if w >= min_px and h >= min_px and 0.08 < aspect < 12.0:
                    image_filename = f"{key}_p{page_0}_f{out_idx}.png"
                    out_path = os.path.join(images_dir, image_filename)
                    im.save(out_path, format="PNG")
                else:
                    bbox = None
            else:
                bbox = None

            m = re.match(r"^(Figure|Fig\.?|FIG\.?)\s*(\d+[a-zA-Z]*)", caption, re.IGNORECASE)
            label = m.group(0).strip() if m else f"Figure {out_idx + 1}"

            figures.append(
                Figure(
                    id=fid,
                    kind="figure",
                    label=label,
                    caption=caption,
                    page=page_0,
                    bbox=bbox,
                    image_path=image_filename,
                )
            )
    finally:
        if pdf_doc is not None:
            try:
                pdf_doc.close()
            except Exception:
                pass

    # ─── 3. Map Tables (Markdown Only, Never Image Crops) ─────────────────────
    for j, tbl in enumerate(getattr(doc, "tables", [])):
        tid = getattr(tbl, "self_ref", None) or f"tab_{j}"
        caption = tbl.caption_text(doc) or ""
        
        page_0 = 0
        if getattr(tbl, "prov", None) and len(tbl.prov) > 0:
            page_0 = max(0, tbl.prov[0].page_no - 1)

        m = re.match(r"^(Table|Tab\.?|TAB\.?)\s*(\d+[a-zA-Z]*)", caption, re.IGNORECASE)
        label = m.group(0).strip() if m else f"Table {j + 1}"

        try:
            table_md = tbl.export_to_markdown(doc) or ""
        except Exception:
            table_md = ""

        # Tables are text/markdown representations: image_path is ALWAYS empty
        figures.append(
            Figure(
                id=tid,
                kind="table",
                label=label,
                caption=caption,
                page=page_0,
                bbox=None,
                table_markdown=table_md,
                image_path="",
            )
        )

    # ─── 4. Link Referring Body Sentences to Figures & Tables ─────────────────
    _populate_figure_refs(sections, figures)

    # Backfill formulas list if iterate_items did not visit standalone doc.texts formulas
    if not formulas:
        for k, item in enumerate(getattr(doc, "texts", [])):
            if not hasattr(item, "label"):
                continue
            lbl = str(getattr(item, "label", "")).lower()
            if "formula" in lbl:
                raw_ft = (getattr(item, "text", "") or "").strip()
                f_text = raw_ft if is_valid_decoded_formula(raw_ft) else normalize_pdf_math_glyphs(getattr(item, "orig", "") or "")
                if f_text:
                    p0 = 0
                    if getattr(item, "prov", None) and len(item.prov) > 0:
                        p0 = max(0, item.prov[0].page_no - 1)
                    formulas.append(
                        Formula(
                            id=f"formula_{k}",
                            text=f_text,
                            page=p0,
                        )
                    )

    return Document(
        key=key,
        title=title,
        abstract=abstract,
        sections=sections,
        figures=figures,
        extraction=extraction_mode,
        n_bib=n_bib,
        formulas=formulas,
        footnotes=footnotes,
        front_matter=front_matter,
        source_format="pdf",
        num_pages=doc_num_pages,
    )
