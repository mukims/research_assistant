# research_assistant/shared/ingest_v2.py
"""PDF → corpus entries, v2.

extract() → chunk_document() → entries in the dict shape upsert_corpus()
consumes, so the lock, dedupe, id allocation, manifest and BM25 rebuild are
shared with v1 rather than copied. Three entry types are new and carry
`embed_text` (what is embedded) apart from `content` (what is stored, quoted,
cited and verified), and flat `meta`.

Every figure and table with a crop also gets an image entry: the crop embedded
by embeddinggemma-2 (config.EMBED_IMAGES), stored under the caption's text.
"""

from __future__ import annotations

import os

from research_assistant import config
from research_assistant.config import (
    CHUNK_TARGET_CHARS, CHUNK_MAX_CHARS, CHUNK_MIN_CHARS, CHUNK_MIN_ALPHA,
    EMBED_IMAGES, FIGURE_CROP_DPI, IMAGES_DIR, SUMMARY_MAX_CHARS,
)
from research_assistant.shared.chunking import chunk_document
from research_assistant.shared.extract import extract, Document
from research_assistant.shared.figures import (
    FIGURE_IMAGE_PREFIX, crop_name, crop_figure,
)
from research_assistant.shared.log import get_logger
from research_assistant.shared.universal_extractor import (
    detect_document_format,
    extract_any_document,
)

logger = get_logger("ingest_v2")

EXTRACTION_MODES_V2 = ("docling", "grobid", "pymupdf", "ocr")


def _pdf_key(pdf_path: str) -> str:
    # Same identity as ingestion.pdf_key(); repeated here to avoid importing
    # ingestion (which imports this module).
    return os.path.basename(pdf_path).strip().replace(" ", "_").lower()


def _header(title: str, section_label: str) -> str:
    return f"Title: {title}. Section: {section_label}. "


def _summary_source(doc: Document) -> str:
    """Assemble Stage-1 summary input across both academic IMRaD and non-IMRaD documents."""
    from research_assistant.shared.universal_schema import is_front_matter_metadata_text

    front_set = {x.strip() for x in (getattr(doc, "front_matter", None) or []) if x and x.strip()}

    def _clean_para(txt: str) -> bool:
        s = (txt or "").strip()
        return bool(s) and s not in front_set and not is_front_matter_metadata_text(s)

    if doc.abstract:
        parts = [p.text for p in doc.abstract if _clean_para(p.text)]
        for kind in ("introduction", "conclusion"):
            for sec in doc.sections:
                if sec.kind == kind:
                    parts.extend(p.text for p in sec.paragraphs if _clean_para(p.text))
        if parts:
            return "\n\n".join(parts)[:SUMMARY_MAX_CHARS]

    if len(doc.sections) <= 1:
        all_paras = [p.text for s in doc.sections for p in s.paragraphs if _clean_para(p.text)]
        return "\n\n".join(all_paras)[:SUMMARY_MAX_CHARS]

    headings = [s.heading.strip() for s in doc.sections if (s.heading or "").strip()]
    synopsis_blocks: list[str] = []
    if doc.title and doc.title != doc.key:
        synopsis_blocks.append(f"Title: {doc.title}")
    if headings:
        outline = "; ".join(headings[:20])
        synopsis_blocks.append(f"Sections: {outline}")

    for s_idx, sec in enumerate(doc.sections):
        clean_ps = [p.text for p in sec.paragraphs if _clean_para(p.text)]
        if not clean_ps:
            continue
        h_prefix = f"[{sec.heading.strip()}] " if (sec.heading or "").strip() else ""
        synopsis_blocks.append(h_prefix + clean_ps[0])
        if s_idx == 0 and len(clean_ps) > 1:
            synopsis_blocks.append(clean_ps[1])
        if s_idx == len(doc.sections) - 1 and len(clean_ps) > 1:
            synopsis_blocks.append(clean_ps[-1])

    return "\n\n".join(synopsis_blocks)[:SUMMARY_MAX_CHARS]


def _hydrate_figure_vlm_readouts(doc: Document, images_dir: str, run_live_vlm: bool = False) -> None:
    """Attach cached (or live agentic) VLM visual readouts onto ``doc.figures`` before chunking."""
    if not doc.figures:
        return
    import concurrent.futures
    from research_assistant.shared.figure_agent import (
        extract_figure_readout,
        load_cached_figure_analysis,
    )

    uncached_targets: list[tuple[object, str]] = []
    for fig in doc.figures:
        if fig.kind == "table" or getattr(fig, "vlm_readout", ""):
            continue
        img_name = getattr(fig, "image_path", "") or ""
        if not img_name:
            continue
        full_img = img_name if os.path.isabs(img_name) else os.path.join(images_dir, img_name)
        if not os.path.isfile(full_img):
            continue
        analysis = load_cached_figure_analysis(full_img)
        if analysis is not None:
            fig.vlm_readout = analysis.format_readout()
            fig.vlm_meta = analysis.to_dict()
        elif run_live_vlm:
            uncached_targets.append((fig, full_img))

    if not uncached_targets:
        return

    def _run_one(item: tuple[object, str]):
        f_obj, f_path = item
        try:
            an = extract_figure_readout(
                f_path,
                caption=getattr(f_obj, "caption", "") or "",
                citing_sentences=list(getattr(f_obj, "refs", []) or []),
            )
            return f_obj, an
        except Exception as exc:
            logger.warning("Live VLM figure extraction skipped for %s %s: %s", doc.key, getattr(f_obj, "label", ""), exc)
            return f_obj, None

    max_fig_workers = max(1, int(getattr(config, "FIGURE_VLM_CONCURRENCY", 3)))
    workers = min(max_fig_workers, len(uncached_targets))
    if workers <= 1:
        results = [_run_one(t) for t in uncached_targets]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_one, uncached_targets))

    for f_obj, an in results:
        if an is not None:
            f_obj.vlm_readout = an.format_readout()
            f_obj.vlm_meta = an.to_dict()


def process_pdf_v2(
    pdf_path: str,
    citation_string: str,
    images_dir: str | None = None,
    enable_ocr: bool | None = None,
    ocr_engine: str | None = None,
    extractor: str | None = None,
    run_figure_vlm: bool | None = None,
) -> list[dict]:
    images_dir = images_dir or IMAGES_DIR
    key = _pdf_key(pdf_path)

    doc = None
    if extractor in ("docling", "universal", None) and os.path.isfile(pdf_path):
        fmt = detect_document_format(pdf_path) or "pdf"
        if fmt != "pdf":
            try:
                doc = extract_any_document(
                    pdf_path,
                    key=key,
                    images_dir=images_dir,
                    enable_ocr=enable_ocr,
                    ocr_engine=ocr_engine,
                    extractor=extractor,
                )
            except Exception as exc:
                logger.warning("Universal extraction failed for %s (%s)", os.path.basename(pdf_path), exc)
                doc = None
        else:
            try:
                from research_assistant.shared.docling_extract import extract_docling
                doc = extract_docling(
                    pdf_path,
                    key=key,
                    images_dir=images_dir,
                    enable_ocr=enable_ocr,
                    ocr_engine=ocr_engine,
                )
                if not doc.sections and not doc.figures and not doc.abstract and not getattr(doc, "footnotes", []):
                    logger.warning("Docling yielded empty document for %s — falling back to legacy extract", os.path.basename(pdf_path))
                    doc = None
            except Exception as exc:
                logger.warning("Docling extraction failed for %s (%s) — falling back to legacy extract", os.path.basename(pdf_path), exc)
                doc = None

    if doc is None:
        doc = extract(pdf_path, key=key, enable_ocr=enable_ocr, ocr_engine=ocr_engine)

    if run_figure_vlm is None:
        run_live_fig_vlm = bool(
            getattr(config, "FIGURE_VLM_ENABLED", False)
            and getattr(config, "INGEST_FIGURE_VLM", False)
        )
    else:
        run_live_fig_vlm = bool(run_figure_vlm)
    _hydrate_figure_vlm_readouts(doc, images_dir=images_dir, run_live_vlm=run_live_fig_vlm)

    title = (doc.title if doc.title and doc.title != key else None) or citation_string or key
    chunks = chunk_document(doc, CHUNK_TARGET_CHARS, CHUNK_MAX_CHARS,
                            min_chars=CHUNK_MIN_CHARS, min_alpha=CHUNK_MIN_ALPHA)
    figures = {f.id: f for f in doc.figures}
    emit_v5_meta = int(getattr(config, "INDEX_VERSION", 3)) >= 5

    entries: list[dict] = []
    imaged = failed_images = 0
    embedder = None
    fig_index = 0
    for c in chunks:
        base = {
            "document": key, "citation": citation_string, "page": c.page_first,
            "extraction": doc.extraction,
        }
        meta = {
            "section": c.section, "section_raw": c.section_raw,
            "page_first": c.page_first, "page_last": c.page_last, "seq": c.seq,
            "extraction": doc.extraction,
        }
        if emit_v5_meta and getattr(c, "discourse_role", ""):
            meta["discourse_role"] = c.discourse_role
        if getattr(c, "has_formula", False):
            meta["has_formula"] = True
        if getattr(c, "linked_seqs", ""):
            meta["linked_seqs"] = c.linked_seqs

        if c.type == "text":
            entries.append({**base, "type": "text_chunk", "content": c.text,
                            "embed_text": _header(title, c.section_raw or c.section) + c.text,
                            "meta": meta})
            continue

        if c.type == "formula":
            entries.append({**base, "type": "formula", "content": c.text,
                            "embed_text": _header(title, "Formula") + c.text,
                            "meta": meta})
            continue

        if c.type == "footnote":
            fn_meta = {**meta}
            if getattr(c, "footnote_marker", ""):
                fn_meta["footnote_marker"] = c.footnote_marker
            entries.append({**base, "type": "footnote", "content": c.text,
                            "embed_text": _header(title, "Footnote") + c.text,
                            "meta": fn_meta})
            continue

        # caption chunk — always; crop — cheap, always attempted
        fig = figures.get(c.figure_id)
        image_path = ""
        if fig is not None:
            if getattr(fig, "image_path", ""):
                image_path = fig.image_path
            elif getattr(doc, "extraction", "").startswith("docling"):
                image_path = ""
            elif fig.kind != "table" and fig.bbox is not None:
                name = crop_name(key, fig, fig_index)
                fig_index += 1
                try:
                    if crop_figure(pdf_path, fig, os.path.join(images_dir, name), FIGURE_CROP_DPI):
                        image_path = name
                except Exception as exc:                # noqa: BLE001
                    logger.warning("Crop failed for %s %s: %s", key, fig.label, exc)

        vlm_ro = getattr(c, "vlm_readout", "") or (getattr(fig, "vlm_readout", "") if fig is not None else "")
        if not vlm_ro and image_path and fig is not None and fig.kind != "table":
            full_crop = image_path if os.path.isabs(image_path) else os.path.join(images_dir, image_path)
            if os.path.isfile(full_crop):
                from research_assistant.shared.figure_agent import extract_figure_readout, load_cached_figure_analysis

                cached_an = load_cached_figure_analysis(full_crop)
                if cached_an is None and run_live_fig_vlm:
                    try:
                        cached_an = extract_figure_readout(
                            full_crop,
                            caption=fig.caption or "",
                            citing_sentences=list(getattr(fig, "refs", []) or []),
                        )
                    except Exception:
                        cached_an = None
                if cached_an is not None:
                    vlm_ro = cached_an.format_readout()

        cap_meta = {**meta, "figure_id": c.figure_id, "figure_kind": c.figure_kind,
                    "figure_label": c.figure_label, "image_path": image_path}
        if vlm_ro:
            cap_meta["vlm_readout"] = vlm_ro

        fig_refs_str = " ".join(getattr(fig, "refs", []) or []) if fig is not None else ""
        embed_parts = [_header(title, c.figure_label) + c.text]
        if fig_refs_str:
            embed_parts.append(f"Citing text: {fig_refs_str}")
        if vlm_ro:
            embed_parts.append(f"Visual readout: {vlm_ro}")
        cap_embed_text = " ".join(embed_parts)

        cap_entry = {**base, "type": "caption", "content": c.text,
                     "embed_text": cap_embed_text, "meta": cap_meta}
        entries.append(cap_entry)

        if EMBED_IMAGES and fig is not None and image_path and fig.kind != "table":
            try:
                if embedder is None:
                    from research_assistant.shared.llm import get_embeddings
                    embedder = get_embeddings()
                vector = embedder.embed_image(os.path.join(images_dir, image_path))
            except Exception as exc:                # noqa: BLE001
                logger.error("Image embedding failed for %s %s: %s", key, fig.label, exc)
                failed_images += 1
                continue
            content = FIGURE_IMAGE_PREFIX.format(label=fig.label) + (fig.caption or c.text)
            entries.append({**base, "type": "figure_image", "content": content,
                            "embedding": vector,
                            "meta": {**cap_meta, "extraction": "image"}})
            imaged += 1

    n_searchable_chunks = len(entries)
    n_figures = sum(1 for f in doc.figures if getattr(f, "kind", "") != "table")
    n_tables = sum(1 for f in doc.figures if getattr(f, "kind", "") == "table")
    doc_pages = int(getattr(doc, "num_pages", 0) or 0)
    size_bytes = 0
    size_label = ""
    doi_val = None
    arxiv_val = None
    if os.path.isfile(pdf_path):
        try:
            from research_assistant.shared.pdf_metadata import format_file_size, inspect_pdf_stats

            size_bytes = int(os.path.getsize(pdf_path))
            size_label = format_file_size(size_bytes)
            if doc_pages <= 0 or (detect_document_format(pdf_path) or "pdf") == "pdf":
                quick_st = inspect_pdf_stats(pdf_path, title_hint=title)
                if doc_pages <= 0:
                    doc_pages = int(quick_st.get("pages") or 0)
                doi_val = quick_st.get("doi")
                arxiv_val = quick_st.get("arxiv_id")
        except Exception:
            pass

    extractor_labels = {
        "docling": "Docling",
        "docling_cached": "Docling (cached)",
        "docling_ocr": "Docling + OCR",
        "grobid": "GROBID",
        "pymupdf": "PyMuPDF",
        "ocr": "OCR",
    }
    doc_stats = {
        "document": key,
        "title": title,
        "filename": os.path.basename(pdf_path),
        "pages": doc_pages,
        "figures": n_figures,
        "images": imaged or n_figures,
        "images_embedded": imaged,
        "tables": n_tables,
        "formulas": len(getattr(doc, "formulas", None) or []),
        "chunks": n_searchable_chunks,
        "references": int(getattr(doc, "n_bib", 0) or 0),
        "size_bytes": size_bytes,
        "size_label": size_label,
        "extractor": extractor_labels.get(str(doc.extraction or ""), str(doc.extraction or "Parser")),
        "doi": doi_val,
        "arxiv_id": arxiv_val,
    }

    entries.append({"document": key, "citation": citation_string, "page": 0,
                    "type": "summary_source", "content": _summary_source(doc),
                    "extraction": doc.extraction, "doc_stats": doc_stats})

    logger.info("✓ %s: %s, %d text chunk(s), %d caption(s), %d image(s) embedded, %d bib entries kept out",
                key, doc.extraction, sum(e["type"] == "text_chunk" for e in entries),
                sum(e["type"] == "caption" for e in entries), imaged, doc.n_bib)
    if failed_images:
        # A figure without its image vector is still found by its caption, but
        # the run should say that some images are missing.
        logger.warning("%s: %d figure image(s) could not be embedded", key, failed_images)
    return entries
