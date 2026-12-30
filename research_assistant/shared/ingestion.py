"""
Shared ingestion pipeline — the single implementation used by Agent 3, Agent 6
and the orchestrator.

Provides:
    - ingest_pdfs()     — Batch ingest: process → upsert → mark → index.
                          Callers should use this rather than composing the
                          steps below themselves, so the check/mark bookkeeping
                          stays consistent across entry points.
    - process_pdf()     — GROBID full text → chunks, captions and figure crops
    - upsert_corpus()   — Embed (text and figure images) + ChromaDB upsert
    - rebuild_bm25()    — Full BM25 index rebuild from the collection
    - pdf_key()         — Normalised document identity used by both stores
"""

import contextlib
import errno
import json
import multiprocessing
import os
import threading
import time
import warnings
import concurrent.futures

try:
    import fcntl
except ImportError:      # non-POSIX: fall back to the in-process lock alone
    fcntl = None

# Errnos returned by network/FUSE filesystems (notably Cloud Run GCS FUSE)
# when advisory POSIX file locking (flock) is unsupported.
_FLOCK_UNSUPPORTED_ERRNOS = frozenset(
    e for e in (
        getattr(errno, "ENOTSUP", None),
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "ENOSYS", None),
        getattr(errno, "EINVAL", None),
    )
    if e is not None
)

warnings.filterwarnings("ignore", message=".*torch.meshgrid.*")

# PyMuPDF, ChromaDB and the embedding stack are imported inside the functions
# that use them, not here.
#
# This is deliberate and load-bearing, not a style preference: CI installs only
# requirements-test.txt, and test_ingestion.py imports this module. Moving these
# to module scope makes the whole suite uncollectable there.
#
# The bookkeeping in ingest_pdfs() and the text helpers are ordinary Python;
# keeping them importable on their own is what makes them testable anywhere.

from research_assistant.config import (
    DATA_DIR,
    COLLECTION_NAME,
    SUMMARY_COLLECTION_NAME,
    INDEX_VERSION,
    CHUNK_MIN_LENGTH,
    EMBED_BATCH_SIZE,
    EMBED_MAX_CHARS,
    SUMMARY_MODEL,
    LLM_MODEL,
    SUMMARY_MAX_CHARS,
    PULLED_PDFS_DIR,
    RAW_DIR,
    PAPER_INDEX_PATH,
    DOWNLOADED_JSON_PATH,
)
from research_assistant import config
from research_assistant.prompts import DOCUMENT_SUMMARY
from research_assistant.shared.log import get_logger
from research_assistant.shared.db import check_embedder, embedder_record, get_max_chunk_index, open_store
from research_assistant.shared import manifest
from research_assistant.shared import pipeline_status
from research_assistant.shared.paper_header import read_header, PaperHeader
from research_assistant.shared.dedupe_sweep import run_sweep
from research_assistant.shared.paper_index import (
    PaperEntry,
    PaperIndex,
    download_manifests_lock,
    edit,
    normalise_arxiv,
    repoint_manifest,
    surname_key,
)
from research_assistant.shared.source_key import fold_title, normalise_doi
from research_assistant.shared.grobid_manager import is_grobid_alive
from research_assistant.shared import docling_extract

logger = get_logger("ingestion")

# Serialises ingestion across threads and processes — see _ingest_lock().
INGEST_LOCK_PATH = os.path.join(DATA_DIR, "ingest.lock")

# Re-entrant so a caller already inside ingest_pdfs() does not deadlock itself.
_ingest_thread_lock = threading.RLock()
_ingest_lock_depth: int = 0
_ingest_lock_handle = None


def _reset_ingest_lock_at_fork() -> None:
    """Reset ingest lock state in forked child processes so they acquire independent locks."""
    global _ingest_thread_lock, _ingest_lock_depth, _ingest_lock_handle
    _ingest_thread_lock = threading.RLock()
    _ingest_lock_depth = 0
    _ingest_lock_handle = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_ingest_lock_at_fork)


@contextlib.contextmanager
def _ingest_lock():
    """Hold exclusive access to the corpus for the duration of one ingest.

    upsert_corpus() allocates chunk ids by reading the collection's current
    maximum and counting up from it, and rebuild_bm25() rewrites a single
    pickle. Both are read-modify-write against shared state, so two ingests
    running at once mint colliding ids and race on the index file.

    They really do run at once by default: watch.py drives the raw/ pipeline on
    one thread while its pulled_pdfs/ watcher drains on another, and Agent 2
    downloads *into* pulled_pdfs/ — so fetching references arms the second
    thread every time. app.py and watch.py can also be running side by side.

    The threading lock covers threads in this process; flock covers separate
    processes sharing a DATA_DIR. On a platform without fcntl the in-process
    lock still applies.
    """
    global _ingest_lock_depth, _ingest_lock_handle
    with _ingest_thread_lock:
        if _ingest_lock_depth == 0 and fcntl is not None:
            lock_path = INGEST_LOCK_PATH
            os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
            handle = open(lock_path, "w")
            try:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if exc.errno in _FLOCK_UNSUPPORTED_ERRNOS:
                        # GCS FUSE / network mounts do not support POSIX flock; fall
                        # back cleanly to the in-process _ingest_thread_lock.
                        logger.debug(
                            "flock unsupported on %s (%s); using in-process ingest lock only.",
                            lock_path,
                            exc,
                        )
                        try:
                            handle.close()
                        except OSError:
                            pass
                        handle = None
                    else:
                        # Parsing a batch takes minutes, so say why we are stopped
                        # rather than letting the caller sit on a silent block.
                        logger.info(
                            "Another ingest holds %s — waiting for it to finish.",
                            lock_path,
                        )
                        fcntl.flock(handle, fcntl.LOCK_EX)
                _ingest_lock_handle = handle
            except BaseException:
                try:
                    handle.close()
                except OSError:
                    pass
                raise
        _ingest_lock_depth += 1
        try:
            yield
        finally:
            _ingest_lock_depth -= 1
            if _ingest_lock_depth <= 0:
                _ingest_lock_depth = 0
                handle = _ingest_lock_handle
                _ingest_lock_handle = None
                if handle is not None:
                    if fcntl is not None:
                        try:
                            fcntl.flock(handle, fcntl.LOCK_UN)
                        except OSError:
                            pass
                    try:
                        handle.close()
                    except OSError:
                        pass


# ─── Core PDF processing ─────────────────────────────────────────────────────

# Entries arrive already chunked from ingest_v2; these pass straight to the store.
# "figure_image" carries a precomputed image embedding (see ingest_v2).
PRECHUNKED_TYPES = ("text_chunk", "caption", "figure_image", "formula", "footnote")


def process_pdf(
    pdf_path: str,
    citation_string: str,
    images_dir=None,
    enable_ocr: bool | None = None,
    ocr_engine: str | None = None,
):
    """Extract a single PDF into corpus entries (shared.ingest_v2): GROBID full
    text with the PyMuPDF and OCR fallback, sentence-window chunks, captions, figure
    crops and their image embeddings.

    Every entry is tagged with the extraction mode that produced it so
    ingest_pdfs() can report how the batch was actually extracted.
    """
    from research_assistant.shared.ingest_v2 import process_pdf_v2

    return process_pdf_v2(
        pdf_path,
        citation_string,
        images_dir=images_dir,
        enable_ocr=enable_ocr,
        ocr_engine=ocr_engine,
    )


# ─── Document summaries (stage-1 index) ─────────────────────────────────────


# What the most recent upsert_summaries() call attempted and lost. upsert_corpus()
# returns a bare chunk count, so this is how ingest_pdfs() learns that summaries
# failed without changing that return type. Reset at the start of every call.
last_summary_run: dict = {"attempted": 0, "made": 0, "failed": 0, "error": "", "failed_docs": []}


def _build_doc_card_from_stats(
    stats: dict | None,
    *,
    role: str = "",
    fallback_title: str = "",
    fallback_filename: str = "",
    batch_note: str = "",
) -> dict:
    base = dict(stats) if isinstance(stats, dict) else {}
    title = str(base.get("title") or fallback_title or fallback_filename or "Document").strip()
    filename = str(base.get("filename") or fallback_filename or "").strip()
    card = {
        "role": role or str(base.get("role") or "Active PDF"),
        "title": title,
        "filename": filename,
        "pages": int(base.get("pages") or 0),
        "figures": base.get("figures"),
        "images": base.get("images") if base.get("images") is not None else base.get("embedded_images"),
        "images_embedded": base.get("images_embedded"),
        "tables": base.get("tables"),
        "formulas": base.get("formulas"),
        "chunks": base.get("chunks"),
        "references": base.get("references"),
        "size_label": str(base.get("size_label") or ""),
        "extractor": str(base.get("extractor") or base.get("format") or ""),
        "doi": base.get("doi"),
        "arxiv_id": base.get("arxiv_id"),
        "batch_note": batch_note or str(base.get("batch_note") or ""),
    }
    return card


def _extract_doc_stats_from_entries(
    entries: list[dict],
    pdf_path: str,
    label: str,
    quick_stats: dict | None = None,
) -> dict:
    from research_assistant.shared.pdf_metadata import inspect_pdf_stats

    for e in reversed(entries or []):
        if isinstance(e, dict) and e.get("type") == "summary_source" and isinstance(e.get("doc_stats"), dict):
            ds = dict(e["doc_stats"])
            if not ds.get("title") and label:
                ds["title"] = label
            return ds

    qs = dict(quick_stats) if isinstance(quick_stats, dict) else inspect_pdf_stats(pdf_path, title_hint=label)
    searchable = [
        e for e in (entries or [])
        if isinstance(e, dict) and e.get("type") != "summary_source"
    ]
    fig_imgs = sum(1 for e in searchable if e.get("type") == "figure_image")
    captions = [e for e in searchable if e.get("type") == "caption"]
    n_tbl = sum(
        1 for e in captions if str((e.get("meta") or {}).get("figure_kind") or "") == "table"
    )
    n_fig = max(fig_imgs, len(captions) - n_tbl)
    n_form = sum(1 for e in searchable if e.get("type") == "formula")
    raw_ext = next((str(e.get("extraction") or "") for e in (entries or []) if isinstance(e, dict) and e.get("extraction")), "")
    ext_map = {
        "docling": "Docling",
        "docling_cached": "Docling (cached)",
        "docling_ocr": "Docling + OCR",
        "grobid": "GROBID",
        "pymupdf": "PyMuPDF",
        "ocr": "OCR",
    }
    return {
        "document": pdf_key(pdf_path),
        "title": qs.get("title") or label or os.path.basename(pdf_path),
        "filename": os.path.basename(pdf_path),
        "pages": int(qs.get("pages") or 0),
        "figures": n_fig if searchable else None,
        "images": fig_imgs or qs.get("images"),
        "images_embedded": fig_imgs,
        "tables": n_tbl if searchable else None,
        "formulas": n_form if n_form else None,
        "chunks": len(searchable),
        "references": None,
        "size_bytes": int(qs.get("size_bytes") or 0),
        "size_label": str(qs.get("size_label") or ""),
        "extractor": ext_map.get(raw_ext, raw_ext or str(qs.get("format") or "PDF")),
        "doi": qs.get("doi"),
        "arxiv_id": qs.get("arxiv_id"),
    }


def _announce_parse_candidates(candidates: dict[str, str], wave_tag: str = "") -> dict[str, dict]:
    """Inspect candidate PDFs before parsing, log their names & PDF details, and prime status 0/N."""
    from research_assistant.shared.pdf_metadata import format_pdf_stats_brief, inspect_pdf_stats

    quick_by_path: dict[str, dict] = {}
    if not candidates:
        return quick_by_path
    for p, lbl in candidates.items():
        quick_by_path[p] = inspect_pdf_stats(p, title_hint=lbl)

    items = list(candidates.items())
    total_n = len(items)
    preview_bits: list[str] = []
    for p, lbl in items[:3]:
        qs = quick_by_path[p]
        t_short = pipeline_status.short_text(qs.get("title") or lbl or os.path.basename(p), 52)
        brief = format_pdf_stats_brief(qs, include_chunks=False)
        preview_bits.append(f'"{t_short}" ({brief})' if brief else f'"{t_short}"')
    if total_n > 3:
        tot_pp = sum(int(v.get("pages") or 0) for v in quick_by_path.values())
        pp_note = f", {tot_pp} pages total" if tot_pp > 0 else ""
        pipeline_status.add_event(
            f"📄 Queued {pipeline_status.pluralize(total_n, 'PDF')} for parsing{pp_note}: "
            f"{' · '.join(preview_bits)} · +{total_n - 3} more"
        )
    else:
        pipeline_status.add_event(
            f"📄 Parsing {pipeline_status.pluralize(total_n, 'PDF')}: {' · '.join(preview_bits)}"
        )

    first_p, first_lbl = items[0]
    first_qs = quick_by_path[first_p]
    first_title = pipeline_status.short_text(first_qs.get("title") or first_lbl or os.path.basename(first_p), 68)
    other_titles = [
        pipeline_status.short_text(quick_by_path[p].get("title") or l or os.path.basename(p), 44)
        for p, l in items[1:4]
    ]
    more_sfx = f" (+{total_n - 4} more)" if total_n > 4 else ""
    batch_note = (
        f"Also queued in batch: {' · '.join(other_titles)}{more_sfx}"
        if other_titles
        else ""
    )
    doc_card = _build_doc_card_from_stats(
        first_qs,
        role=f"{wave_tag}Parsing PDF (1 of {total_n})" if total_n > 1 else f"{wave_tag}Parsing PDF",
        fallback_title=first_title,
        fallback_filename=os.path.basename(first_p),
        batch_note=batch_note,
    )
    pipeline_status.update_progress(
        item_current=0,
        item_total=total_n,
        item_unit="papers",
        current_item_name=first_title,
        substage=f"{wave_tag}Extracting text, equations, tables & figures",
        detail=f"Parsing PDF (1/{total_n}): {pipeline_status.short_text(first_title, 48)}…",
        active_doc=doc_card,
    )
    return quick_by_path


def upsert_summaries(per_doc_text: dict, per_doc_citation: dict, per_doc_stats: dict | None = None) -> int:
    """One LLM summary per new document, into SUMMARY_COLLECTION_NAME.

    This is the coarse "is this paper even relevant" index that retrieval
    consults before touching the detail chunks. Cost is one model call per
    document, once.
    """
    from research_assistant.shared.llm import chat, get_embeddings

    embeddings = get_embeddings()
    client = open_store()
    col = client.get_or_create_collection(
        name=SUMMARY_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", **embedder_record(embeddings)},
    )
    check_embedder(col)

    have = set()
    got = col.get(include=["metadatas"])
    for m in got.get("metadatas") or []:
        if m and m.get("document"):
            have.add(m["document"])

    made = 0
    failed = 0
    failed_docs = set()
    last_error = ""
    last_summary_run.update(attempted=0, made=0, failed=0, error="", failed_docs=[])
    to_summarize = [doc for doc, text in per_doc_text.items() if doc not in have and text.strip()]
    total_to_sum = len(to_summarize)
    model_name = SUMMARY_MODEL or LLM_MODEL
    if total_to_sum:
        pipeline_status.add_event(
            f"📝 Summarizing {pipeline_status.pluralize(total_to_sum, 'paper')} with {model_name}…"
        )

    def _summarize_doc(doc):
        if pipeline_status.is_cancel_requested():
            return doc, None, "cancelled"
        text = per_doc_text[doc]
        msg = [{"role": "user", "content": DOCUMENT_SUMMARY.format(text=text[:SUMMARY_MAX_CHARS])}]
        try:
            summary = chat(
                msg,
                model=SUMMARY_MODEL,
            ).content.strip()
            if not summary:
                raise ValueError("the model returned an empty summary")
            return doc, summary, None
        except Exception as e:
            # Fall back to the local Ollama model if the primary summary model fails
            # (never in vertex mode or when CITATION_DISABLE_OLLAMA_FALLBACK=1).
            fb_disabled = (
                getattr(config, "LLM_BACKEND", "") == "vertex"
                or os.environ.get("CITATION_DISABLE_OLLAMA_FALLBACK") == "1"
            )
            fb_model = getattr(config, "SUMMARY_FALLBACK_MODEL", config.DEFAULT_OLLAMA_MODEL)
            fb_backend = getattr(config, "SUMMARY_FALLBACK_BACKEND", "ollama")
            is_same = (SUMMARY_MODEL or LLM_MODEL) == fb_model and (config.LLM_BACKEND == fb_backend)
            if not fb_disabled and not is_same and not pipeline_status.is_cancel_requested():
                logger.warning(
                    "Primary summary model (%s) failed on %s: %s. Falling back to %s (%s)...",
                    model_name, doc, e, fb_backend, fb_model,
                )
                try:
                    fb_summary = chat(
                        msg,
                        model=fb_model,
                        backend=fb_backend,
                    ).content.strip()
                    if fb_summary:
                        logger.info("Summary generated with fallback %s for %s", fb_model, doc)
                        return doc, fb_summary, None
                    logger.warning("Fallback model %s returned an empty summary for %s", fb_model, doc)
                except Exception as fb_err:
                    logger.error("Summary fallback model (%s) also failed on %s: %s", fb_model, doc, fb_err)
                    return doc, None, f"primary ({model_name}): {e} | fallback ({fb_model}): {fb_err}"
            return doc, None, str(e)

    # Local Ollama serializes inference on one GPU/CPU — avoid 4-way contention
    workers = 1 if getattr(config, "LLM_BACKEND", "ollama") == "ollama" else (min(4, total_to_sum) if total_to_sum else 1)
    summaries = []
    if workers <= 1:
        for idx, doc in enumerate(to_summarize, 1):
            if pipeline_status.is_cancel_requested():
                logger.info("Summary generation stopped early by user request at %d/%d", idx, total_to_sum)
                for unfinished_doc in to_summarize[idx - 1:]:
                    failed_docs.add(unfinished_doc)
                break
            doc_title = pipeline_status.short_text(per_doc_citation.get(doc) or doc, 60)
            sum_card = _build_doc_card_from_stats(
                (per_doc_stats or {}).get(doc),
                role=f"Generating stage-1 summary ({idx} of {total_to_sum})",
                fallback_title=per_doc_citation.get(doc) or doc,
                fallback_filename=doc,
                batch_note=f"Model: {model_name}",
            )
            pipeline_status.update_progress(
                item_current=idx,
                item_total=total_to_sum,
                item_unit="summaries",
                current_item_name=doc_title,
                substage=f"Summarizing new papers ({model_name})",
                detail=f"Summarizing paper ({idx}/{total_to_sum}): {pipeline_status.short_text(doc_title, 48)}",
                active_doc=sum_card,
            )
            doc_id, summary_text, err = _summarize_doc(doc)
            if err:
                failed += 1
                failed_docs.add(doc)
                last_error = err
            else:
                summaries.append((doc_id, summary_text))
    else:
        active_job_id = getattr(pipeline_status._local, "current_job_id", None)

        def _summarize_doc_with_ctx(doc):
            if active_job_id:
                with pipeline_status.job_status_context(active_job_id):
                    return _summarize_doc(doc)
            return _summarize_doc(doc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            fut_to_doc = {executor.submit(_summarize_doc_with_ctx, doc): doc for doc in to_summarize}
            done_count = 0
            for fut in concurrent.futures.as_completed(fut_to_doc):
                done_count += 1
                doc_id, summary_text, err = fut.result()
                doc_title = pipeline_status.short_text(per_doc_citation.get(doc_id) or doc_id, 60)
                sum_card = _build_doc_card_from_stats(
                    (per_doc_stats or {}).get(doc_id),
                    role=f"Generated stage-1 summary ({done_count} of {total_to_sum})",
                    fallback_title=per_doc_citation.get(doc_id) or doc_id,
                    fallback_filename=doc_id,
                    batch_note=f"Model: {model_name}",
                )
                pipeline_status.update_progress(
                    item_current=done_count,
                    item_total=total_to_sum,
                    item_unit="summaries",
                    current_item_name=doc_title,
                    substage=f"Summarizing new papers ({model_name})",
                    detail=f"Summarized paper ({done_count}/{total_to_sum}): {pipeline_status.short_text(doc_title, 48)}",
                    active_doc=sum_card,
                )
                if err:
                    failed += 1
                    failed_docs.add(doc_id)
                    last_error = err
                else:
                    summaries.append((doc_id, summary_text))
                if pipeline_status.is_cancel_requested():
                    for pending_fut, pending_doc in fut_to_doc.items():
                        if not pending_fut.done() and pending_fut.cancel():
                            failed_docs.add(pending_doc)
                    break

    if summaries:
        try:
            docs_list = [d for d, _ in summaries]
            sums_list = [s for _, s in summaries]
            embs = _embed_documents_safe(embeddings, sums_list, sub_batch_size=16)
            col.add(
                ids=[f"sum::{d}" for d in docs_list],
                documents=sums_list,
                embeddings=embs,
                metadatas=[{"document": d, "citation_source": per_doc_citation.get(d, "")} for d in docs_list],
            )
            made += len(summaries)
        except Exception as e:
            logger.error("Failed to add summaries to store: %s", e)
            for d, _ in summaries:
                failed += 1
                failed_docs.add(d)
            last_error = str(e)

    last_summary_run.update(attempted=total_to_sum, made=made, failed=failed, error=last_error, failed_docs=list(failed_docs))
    if made:
        pipeline_status.add_event(
            f"✅ Generated {pipeline_status.pluralize(made, 'paper summary', 'paper summaries')} with {model_name}"
        )
        logger.info("✓ Wrote %d document summary/-ies.", made)
    if failed:
        # Without a summary a paper is invisible to stage-1 retrieval, so a run
        # that lost them is not a clean success, and must not look like one.
        short_err = pipeline_status.short_text(last_error, 80)
        msg = f"{failed} of {total_to_sum} summaries failed with {model_name}: {short_err}"
        logger.warning(msg)
        pipeline_status.add_event(f"⚠️ {msg}")
    return made


# ─── ChromaDB upsert ─────────────────────────────────────────────────────────


def _embed_documents_safe(
    embeddings,
    texts: list[str],
    sub_batch_size: int = 32,
    max_workers: int | None = None,
) -> list[list[float]]:
    """Embed texts safely in sub-batches (concurrently when EMBED_CONCURRENCY > 1), with single-item fallback."""
    if not texts:
        return []
    step = max(1, int(sub_batch_size))
    sub_chunks = [texts[j : j + step] for j in range(0, len(texts), step)]
    default_dim = 1024 if int(getattr(config, "INDEX_VERSION", 3)) >= 5 else 768

    def _embed_sub_chunk(sub_chunk: list[str]) -> tuple[list[list[float]], list[int]]:
        try:
            embs = embeddings.embed_documents(sub_chunk)
            return list(embs), []
        except Exception as e:
            logger.warning(
                "Sub-batch embedding of %d texts failed (%s); trying one by one...",
                len(sub_chunk),
                e,
            )
            sub_res: list[list[float]] = []
            zero_idxs: list[int] = []
            for idx_local, text in enumerate(sub_chunk):
                safe_text = (text or "")[:EMBED_MAX_CHARS]
                try:
                    embs = embeddings.embed_documents([safe_text])
                    sub_res.extend(embs)
                except Exception as inner_e:
                    logger.error(
                        "Failed to embed single text chunk: %s. Using query fallback or zero vector.",
                        inner_e,
                    )
                    try:
                        emb = embeddings.embed_query(safe_text[:1000])
                        sub_res.append(emb)
                    except Exception:
                        dim = len(sub_res[0]) if sub_res else default_dim
                        zero_idxs.append(len(sub_res))
                        sub_res.append([0.0] * dim)
            return sub_res, zero_idxs

    raw_workers = (
        int(max_workers)
        if max_workers is not None
        else int(getattr(config, "EMBED_CONCURRENCY", 1) or 1)
    )
    eff_workers = max(1, min(raw_workers, len(sub_chunks)))
    if eff_workers <= 1:
        batch_outputs = [_embed_sub_chunk(sc) for sc in sub_chunks]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
            batch_outputs = list(pool.map(_embed_sub_chunk, sub_chunks))

    results: list[list[float]] = []
    global_zero_positions: list[int] = []
    observed_dim: int | None = None
    for sub_vecs, zero_positions in batch_outputs:
        base_offset = len(results)
        zero_set = set(zero_positions)
        for local_pos, vec in enumerate(sub_vecs):
            if local_pos in zero_set:
                global_zero_positions.append(base_offset + local_pos)
            elif observed_dim is None and vec:
                observed_dim = len(vec)
        results.extend(sub_vecs)

    if observed_dim is not None and global_zero_positions:
        for g_pos in global_zero_positions:
            if len(results[g_pos]) != observed_dim:
                results[g_pos] = [0.0] * observed_dim
    return results


def upsert_corpus(corpus: list[dict]):
    """Embed the corpus entries and upsert them into the vector store (LanceDB or ChromaDB).

    Entries arrive already chunked (ingest_v2). A text entry is embedded here
    from its ``embed_text``; a ``figure_image`` entry already carries its image
    embedding in ``embedding`` and is stored as it is.

    Returns the number of new chunks inserted.
    """
    if not corpus:
        logger.info("Empty corpus — nothing to ingest.")
        return 0


    from research_assistant.shared.llm import get_embeddings

    t0 = time.perf_counter()
    embeddings = get_embeddings()
    store_client = open_store()
    collection = store_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", **embedder_record(embeddings)},
    )
    check_embedder(collection)

    # One summary_source entry per document feeds the stage-1 summary index.
    total_corpus = []
    per_doc_text, per_doc_citation, per_doc_stats = {}, {}, {}
    for entry in corpus:
        if entry["type"] in PRECHUNKED_TYPES:
            total_corpus.append(entry)
            if entry.get("document") and entry.get("citation"):
                per_doc_citation.setdefault(entry["document"], entry["citation"])
        elif entry["type"] == "summary_source":
            per_doc_text[entry["document"]] = entry.get("content") or ""
            per_doc_citation.setdefault(entry["document"], entry["citation"])
            if isinstance(entry.get("doc_stats"), dict):
                per_doc_stats[entry["document"]] = dict(entry["doc_stats"])

    chunk_time = time.perf_counter() - t0
    logger.info("Prepared %d entries in %.1fs", len(total_corpus), chunk_time)

    # ── Deduplicate against existing DB content ──────────────────────────
    # Keyed on (document, text), not text alone. Two papers legitimately share
    # sentences — boilerplate, standard equations, common method descriptions —
    # and a global key silently dropped the second paper's copy, leaving that
    # passage attributed to whichever paper was ingested first. Within one
    # document a repeat is still a duplicate and is still skipped.
    from research_assistant.shared.lance_store import compute_chunk_id

    is_lance = getattr(collection, "is_lancedb", False)
    existing_chunks = set()
    incoming_docs = {entry["document"] for entry in total_corpus if entry.get("document")}
    if incoming_docs:
        doc_list = sorted(incoming_docs)
        # Targeted per-document deduplication checks instead of O(N) full-table RAM scan
        batch_size = 50
        for i in range(0, len(doc_list), batch_size):
            sub_docs = doc_list[i : i + batch_size]
            try:
                where_clause = {"document": {"$in": sub_docs}} if len(sub_docs) > 1 else {"document": sub_docs[0]}
                batch = collection.get(
                    where=where_clause,
                    include=["documents", "metadatas"],
                )
                if batch and batch.get("documents"):
                    for stored, meta in zip(batch["documents"], batch.get("metadatas") or []):
                        doc_name = (meta or {}).get("document")
                        if doc_name in incoming_docs:
                            existing_chunks.add((doc_name, stored))
            except Exception as exc:
                logger.warning("Targeted deduplication check error: %s", exc)

    current_index = get_max_chunk_index(collection) if not is_lance else 0
    documents, embed_texts, metadatas, ids, seen = [], [], [], [], set()
    precomputed = []                    # per entry: a ready vector (figure images) or None

    for entry in total_corpus:
        content = entry["content"]
        # Compare on the same form that reaches the store: add() truncates to
        # EMBED_MAX_CHARS, so comparing full text against stored text would
        # never match for a long chunk and would re-insert it on every run.
        stored_form = content[:EMBED_MAX_CHARS]
        identity = (entry["document"], stored_form)
        if identity in seen or identity in existing_chunks or len(content.strip()) < CHUNK_MIN_LENGTH:
            continue
        seen.add(identity)
        meta = {
            "document": entry["document"],
            "page": entry["page"],
            "type": entry["type"],
            "citation_source": entry["citation"],
        }
        if "metadata" in entry:
            for k, v in entry["metadata"].items():
                meta[f"extra_{k}"] = str(v)
        # v2: flat metadata under its own names (section, seq, figure_id, …).
        # Chroma accepts str / int / float / bool values only.
        for k, v in (entry.get("meta") or {}).items():
            meta[k] = v if isinstance(v, (str, int, float, bool)) else str(v)
        documents.append(stored_form)
        # A contextual header + text is embedded; a figure image arrives embedded.
        embed_texts.append((entry.get("embed_text") or content)[:EMBED_MAX_CHARS])
        precomputed.append(entry.get("embedding"))
        metadatas.append(meta)
        if is_lance:
            seq = int(meta.get("seq", 0))
            ids.append(compute_chunk_id(entry["document"], stored_form, seq, content))
        else:
            ids.append(f"chunk_{current_index}")
            current_index += 1

    inserted_count = 0
    unembedded_docs: set[str] = set()
    if documents:
        db_name = "LanceDB" if is_lance else "ChromaDB"
        chunk_cnt_str = pipeline_status.pluralize(len(documents), "chunk")
        logger.info("Embedding and ingesting %d chunks into %s…", len(documents), db_name)

        ordered_embed_docs: list[str] = []
        chunks_by_doc: dict[str, int] = {}
        for m in metadatas:
            dk = str((m or {}).get("document") or "")
            if not dk:
                continue
            if dk not in chunks_by_doc:
                ordered_embed_docs.append(dk)
                chunks_by_doc[dk] = 0
            chunks_by_doc[dk] += 1

        def _make_embed_doc_card(slice_metas: list[dict]) -> tuple[str, dict | None]:
            if not ordered_embed_docs:
                return "", None
            slice_docs: list[str] = []
            for sm in slice_metas:
                sdk = str((sm or {}).get("document") or "")
                if sdk and sdk not in slice_docs:
                    slice_docs.append(sdk)
            primary_dk = slice_docs[0] if slice_docs else ordered_embed_docs[0]
            p_stats = dict(per_doc_stats.get(primary_dk) or {})
            p_title = str(p_stats.get("title") or per_doc_citation.get(primary_dk) or primary_dk)
            if "chunks" not in p_stats or not p_stats.get("chunks"):
                p_stats["chunks"] = chunks_by_doc.get(primary_dk, 0)

            n_wave_docs = len(ordered_embed_docs)
            if n_wave_docs <= 1:
                role = "Embedding passages into semantic index"
                b_note = ""
                item_lbl = pipeline_status.short_text(p_title, 68)
            else:
                pos = ordered_embed_docs.index(primary_dk) + 1 if primary_dk in ordered_embed_docs else 1
                role = f"Embedding passages · Paper {pos} of {n_wave_docs} in batch"
                tot_pp = sum(int((per_doc_stats.get(d) or {}).get("pages") or 0) for d in ordered_embed_docs)
                tot_fig = sum(int((per_doc_stats.get(d) or {}).get("figures") or 0) for d in ordered_embed_docs)
                tot_tbl = sum(int((per_doc_stats.get(d) or {}).get("tables") or 0) for d in ordered_embed_docs)
                wave_bits = [pipeline_status.pluralize(n_wave_docs, "document")]
                if tot_pp > 0:
                    wave_bits.append(pipeline_status.pluralize(tot_pp, "page"))
                if tot_fig > 0:
                    wave_bits.append(pipeline_status.pluralize(tot_fig, "figure"))
                if tot_tbl > 0:
                    wave_bits.append(pipeline_status.pluralize(tot_tbl, "table"))
                wave_bits.append(chunk_cnt_str)
                others = [
                    pipeline_status.short_text(
                        (per_doc_stats.get(d) or {}).get("title") or per_doc_citation.get(d) or d, 42
                    )
                    for d in ordered_embed_docs
                    if d != primary_dk
                ]
                also_part = f" · Also in batch: {', '.join(others[:2])}" if others else ""
                if len(others) > 2:
                    also_part += f" (+{len(others) - 2} more)"
                b_note = f"Batch total: {' · '.join(wave_bits)}{also_part}"
                extra_in_slice = f" (+{len(slice_docs) - 1} more)" if len(slice_docs) > 1 else ""
                item_lbl = f"{pipeline_status.short_text(p_title, 58)}{extra_in_slice}"

            card = _build_doc_card_from_stats(
                p_stats,
                role=role,
                fallback_title=p_title,
                fallback_filename=str(p_stats.get("filename") or primary_dk),
                batch_note=b_note,
            )
            return item_lbl, card

        embed_workers = max(1, int(getattr(config, "EMBED_CONCURRENCY", 1) or 1))
        sub_batch_sz = 16 if embed_workers > 1 else 32
        outer_batch_sz = max(EMBED_BATCH_SIZE, sub_batch_sz * embed_workers * 2)
        init_item_lbl, init_embed_card = _make_embed_doc_card(metadatas[:outer_batch_sz])
        pipeline_status.update_progress(
            item_current=0,
            item_total=len(documents),
            item_unit="chunks",
            current_item_name=init_item_lbl,
            substage="Building semantic search vectors",
            detail=f"Embedding text & figure passages (0/{len(documents):,})…",
            active_doc=init_embed_card,
        )
        if 1 <= len(ordered_embed_docs) <= 3:
            doc_names_str = ", ".join(
                f'"{pipeline_status.short_text((per_doc_stats.get(d) or {}).get("title") or per_doc_citation.get(d) or d, 46)}"'
                for d in ordered_embed_docs
            )
            pipeline_status.add_event(f"🧠 Embedding {chunk_cnt_str} for hybrid search ({doc_names_str})…")
        elif len(ordered_embed_docs) > 3:
            pipeline_status.add_event(
                f"🧠 Embedding {chunk_cnt_str} across {pipeline_status.pluralize(len(ordered_embed_docs), 'paper')} for hybrid search…"
            )
        else:
            pipeline_status.add_event(f"🧠 Embedding {chunk_cnt_str} for hybrid search…")
        embed_t0 = time.perf_counter()
        for i in range(0, len(documents), outer_batch_sz):
            if pipeline_status.is_cancel_requested():
                logger.info("Embedding stopped early by user request at chunk %d/%d", i, len(documents))
                for rem_meta in metadatas[i:]:
                    doc_id = (rem_meta or {}).get("document")
                    if doc_id:
                        unembedded_docs.add(doc_id)
                break
            batch_embed_texts = embed_texts[i : i + outer_batch_sz]
            batch_ready = precomputed[i : i + outer_batch_sz]
            todo = [t for t, v in zip(batch_embed_texts, batch_ready) if v is None]
            fresh = iter(
                _embed_documents_safe(
                    embeddings,
                    todo,
                    sub_batch_size=sub_batch_sz,
                    max_workers=embed_workers,
                )
            )
            batch_embs = [v if v is not None else next(fresh) for v in batch_ready]
            batch_docs = documents[i : i + outer_batch_sz]
            batch_metas = metadatas[i : i + outer_batch_sz]
            collection.add(
                embeddings=batch_embs,
                documents=batch_docs,
                metadatas=batch_metas,
                ids=ids[i : i + outer_batch_sz],
            )
            inserted_count += len(batch_docs)
            batch_end = min(i + outer_batch_sz, len(documents))
            cur_item_lbl, cur_embed_card = _make_embed_doc_card(batch_metas)
            pipeline_status.update_progress(
                item_current=batch_end,
                item_total=len(documents),
                item_unit="chunks",
                current_item_name=cur_item_lbl,
                substage="Building semantic search vectors",
                detail=f"Embedding text & figure passages ({batch_end:,}/{len(documents):,})…",
                active_doc=cur_embed_card,
            )
        elapsed = time.perf_counter() - t0
        embed_elapsed = time.perf_counter() - embed_t0
        pipeline_status.add_event(f"✅ Embedded and indexed {pipeline_status.pluralize(inserted_count, 'chunk')}")
        logger.info(
            "✓ Ingested %d chunks into %s in %.1fs (embed: %.1fs, total: %.1fs)",
            inserted_count, db_name, elapsed, embed_elapsed, elapsed,
        )
        if hasattr(collection, "compact_if_fragmented"):
            try:
                collection.compact_if_fragmented()
            except Exception as exc:
                logger.warning("Post-ingest collection optimization skipped: %s", exc)
    else:
        logger.info("No new chunks to insert (all duplicates or empty).")

    # Stage-1 summary index — one model call per new document.
    try:
        upsert_summaries(per_doc_text, per_doc_citation, per_doc_stats=per_doc_stats)
    except Exception as e:
        logger.error("Summary index update failed: %s", e)
        pipeline_status.add_event(f"⚠️ Summary index update failed: {e}")
        failed_doc_ids = set(last_summary_run.get("failed_docs", []))
        if per_doc_text:
            failed_doc_ids.update(per_doc_text.keys())
        last_summary_run.update(
            failed=max(last_summary_run.get("failed", 0), len(failed_doc_ids), 1),
            error=str(e),
            failed_docs=list(failed_doc_ids),
        )

    if unembedded_docs:
        failed_doc_ids = set(last_summary_run.get("failed_docs", []))
        failed_doc_ids.update(unembedded_docs)
        last_summary_run.update(
            failed=max(last_summary_run.get("failed", 0), len(failed_doc_ids)),
            failed_docs=list(failed_doc_ids),
        )

    return inserted_count


# ─── Already-ingested check ──────────────────────────────────────────────────


def get_ingested_documents() -> set[str]:
    """Documents already parsed, per the manifest.

    The collection scan this used to do on every call is now
    shared.manifest.rebuild_from_collection(), a repair path — reading every
    metadata record in the corpus before ingesting one file was the single
    most expensive thing about a warm run.
    """
    return set(manifest.load())


def pdf_key(pdf_path: str) -> str:
    """Return the normalised document key for *pdf_path*.

    This is the identity a PDF has everywhere in the system: the ``document``
    field written into ChromaDB metadata, and the key written to the ingestion
    manifest. It was previously re-derived inline in four separate places, so a
    change in one would silently stop matching the others.
    """
    return os.path.basename(pdf_path).strip().replace(" ", "_").lower()


# ─── BM25 rebuild ─────────────────────────────────────────────────────────────


def rebuild_bm25(full: bool = False):
    """Refresh the LanceDB full-text search (Tantivy FTS) index.

    By default (after an ingest) only make sure the index exists: rows added
    since it was built are searched unindexed until optimize() folds them in.
    A full rebuild over every chunk after each batch left an old index copy on
    disk per batch for the 7-day version window. ``full=True`` rebuilds from
    scratch — for repairs that rewrite many chunks.
    """
    if pipeline_status.is_cancel_requested():
        logger.info("rebuild_bm25 skipped because cancellation was requested")
        return

    t0 = time.perf_counter()
    logger.info("Refreshing LanceDB Tantivy FTS index…")
    pipeline_status.update_progress(
        current_item_name="",
        substage="Updating full-text keyword index",
        detail="Refreshing full-text keyword search index…",
    )
    store_client = open_store()
    collection = store_client.get_collection(name=COLLECTION_NAME)

    if full and hasattr(collection, "create_fts_index"):
        collection.create_fts_index("text", replace=True)
        pipeline_status.add_event("📚 Rebuilt full-text search index")
    elif hasattr(collection, "ensure_fts_index"):
        if collection.ensure_fts_index("text"):
            pipeline_status.add_event("📚 Built full-text search index")
        else:
            pipeline_status.add_event("📚 Updated full-text search index")
    else:
        pipeline_status.add_event("📚 Updated full-text search index")

    from research_assistant.shared.db import clear_search_cache
    clear_search_cache()
    elapsed = time.perf_counter() - t0
    logger.info("✓ Tantivy FTS index refreshed in %.1fs.", elapsed)



# ─── Unified batch ingestion ──────────────────────────────────────────────────


def _make_process_pool(max_workers: int):
    """Create a ProcessPoolExecutor using 'spawn' to avoid Linux fork deadlocks,
    falling back when tests patch ProcessPoolExecutor with ThreadPoolExecutor.
    """
    executor_cls = concurrent.futures.ProcessPoolExecutor
    try:
        return executor_cls(
            max_workers=max_workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
    except TypeError:
        return executor_cls(max_workers=max_workers)


def ingest_pdfs(
    pdfs,
    workers: int = 1,
    skip_ingested: bool = True,
    rebuild_index: bool = True,
    log_prefix: str = "",
    require_grobid: bool = False,
    enable_ocr: bool | None = None,
    ocr_engine: str | None = None,
) -> dict:
    """Ingest a batch of PDFs: process → upsert → mark → rebuild the BM25 index.

    This is the single ingestion path shared by Agent 3 (batch from
    downloaded.json), Agent 6 (one manually placed file) and the orchestrator
    (startup sync and the pulled_pdfs/ watcher).

    Executes in three decoupled stages so multiple pipelines can parse PDFs in
    parallel without holding _ingest_lock():
      1. Stage 1 (inside _ingest_lock): path resolution, skip_ingested filter,
         and pre-parse header duplicate check.
      2. Stage 2 (outside _ingest_lock): Docling / GROBID / OCR PDF parsing.
      3. Stage 3 (inside _ingest_lock): re-filter concurrently committed PDFs,
         title+author duplicate drop, corpus upsert, manifest/index/BM25 commit.

    Args:
        pdfs:          Mapping of ``{pdf_path: citation_label}``, or an iterable
                       of paths (the filename stem is then used as the label).
        workers:       Worker processes for the parsing stage. 1 runs in-process.
        skip_ingested: Skip PDFs already recorded as ingested.
        rebuild_index: Rebuild the BM25 index once at the end. Pass False when
                       ingesting several batches and rebuild once yourself.
        log_prefix:    Prefix for log lines, e.g. ``"[Sync] "``.
        enable_ocr:    Enable OCR for scanned/image-only PDFs (defaults to config.OCR_ENABLED).
        ocr_engine:    OCR engine to use ("easyocr" or "vlm").

    Returns:
        dict: ``{"processed", "skipped", "inserted", "failed"}`` — ``failed``
        is the list of paths that could not be read.
    """
    from research_assistant.shared.metrics import track_tool

    with track_tool("ingestion", "ingest_pdfs") as _metric_meta:
        if not isinstance(pdfs, dict):
            pdfs = {p: os.path.splitext(os.path.basename(p))[0] for p in pdfs}

        res = {"processed": 0, "skipped": 0, "inserted": 0, "failed": [], "duplicates": []}
        logger.info("%sIndex v%d.", log_prefix, INDEX_VERSION)

        candidates: dict[str, str] = {}
        pre_headers: dict[str, PaperHeader | None] = {}
        pre_duplicates: list[dict] = []
        standalone = False
        early_exit = False

        try:
            # ── Stage 1: Pre-check inside _ingest_lock() ──────────────────────
            with _ingest_lock():
                for path, label in pdfs.items():
                    resolved_path = path
                    if not os.path.exists(resolved_path):
                        for fallback_dir in (
                            PULLED_PDFS_DIR,
                            RAW_DIR,
                            os.path.join(RAW_DIR, "processed"),
                        ):
                            cand = os.path.join(fallback_dir, os.path.basename(path))
                            if os.path.exists(cand):
                                resolved_path = cand
                                break
                    if os.path.exists(resolved_path):
                        candidates[resolved_path] = label
                    else:
                        logger.warning("%sFile not found, skipping: %s", log_prefix, path)
                        res["failed"].append(path)

                if skip_ingested and candidates:
                    already = get_ingested_documents()
                    remaining = {p: l for p, l in candidates.items() if pdf_key(p) not in already}
                    res["skipped"] = len(candidates) - len(remaining)
                    if res["skipped"]:
                        logger.info(
                            "%sSkipping %d already-ingested PDF(s); %d to process.",
                            log_prefix, res["skipped"], len(remaining),
                        )
                        if remaining:
                            pipeline_status.add_event(
                                f"♻️ Skipping {pipeline_status.pluralize(res['skipped'], 'paper')} already indexed in library; "
                                f"parsing {pipeline_status.pluralize(len(remaining), 'new paper')}…"
                            )
                    candidates = remaining

                if not candidates:
                    logger.info("%sNothing to ingest.", log_prefix)
                    if res["skipped"]:
                        skip_str = pipeline_status.pluralize(res["skipped"], "paper")
                        pipeline_status.add_event(
                            f"ℹ️ All {skip_str} already indexed in shared library"
                        )
                        pipeline_status.update_progress(
                            item_current=0,
                            item_total=0,
                            item_unit="papers",
                            substage="",
                            detail=f"All {skip_str} already indexed in shared library",
                        )
                    early_exit = True
                else:
                    standalone = not pipeline_status.get_status().get("active")
                    if standalone:
                        pipeline_status.set_status(
                            active=True,
                            stage="ingest_refs",
                            stage_label="Ingesting and summarizing papers",
                            current_step=5,
                            total_steps=5,
                            item_total=len(candidates),
                            item_current=0,
                            item_unit="papers",
                            detail=f"Starting ingestion of {pipeline_status.pluralize(len(candidates), 'paper')}",
                        )

                    if not is_grobid_alive():
                        logger.warning(
                            "%sGROBID is not reachable; skipping the pre-parse duplicate check.",
                            log_prefix,
                        )
                    else:
                        pre_res = _drop_duplicates_before_parse(candidates, log_prefix=log_prefix)
                        if pre_res is None:
                            pipeline_status.add_event("⏹️ Ingestion stopped by user")
                            logger.info("%sIngestion stopped early by user request.", log_prefix)
                            if standalone:
                                pipeline_status.set_status(
                                    active=False,
                                    stage="idle",
                                    stage_label="Idle",
                                    detail="Ingestion cancelled",
                                )
                            early_exit = True
                        else:
                            kept_cands, pre_duplicates, pre_headers = pre_res
                            n_dropped = len(pre_duplicates)
                            n_total = len(candidates)
                            cand_keys = {pdf_key(p) for p in candidates}
                            n_batch = sum(1 for d in pre_duplicates if d["kept"] in cand_keys)
                            n_store = n_dropped - n_batch
                            n_unreadable = sum(
                                1 for p in kept_cands
                                if not pre_headers.get(p)
                                or not pre_headers[p].title
                                or not pre_headers[p].first_authors
                            )
                            logger.info(
                                "%sPre-parse duplicate check: %d of %d PDF(s) dropped (%d match the store, %d within this batch); %d without a readable header will be parsed.",
                                log_prefix,
                                n_dropped,
                                n_total,
                                n_store,
                                n_batch,
                                n_unreadable,
                            )
                            candidates = kept_cands
                            if not candidates:
                                res["duplicates"] = pre_duplicates
                                if standalone:
                                    pipeline_status.set_status(
                                        active=False,
                                        stage="idle",
                                        stage_label="Idle",
                                        detail="Ingestion complete (all duplicates)",
                                        last_completed_at=pipeline_status._now_iso(),
                                        last_summary="+0 papers ingested",
                                    )
                                early_exit = True

            if not early_exit:
                from research_assistant.shared.ingest_v2 import EXTRACTION_MODES_V2 as modes

                mode_aliases = {"docling_cached": "docling", "docling_ocr": "ocr"}
                total_by_mode = {mode: set() for mode in modes}
                total_fell_back: set[str] = set()
                total_scanned_or_empty: list[str] = []
                total_duplicates: list[dict] = list(pre_duplicates)
                total_figure_images = 0
                total_processed = 0
                total_kept_count = 0
                had_any_wave_candidates = False
                had_summary_run = False
                total_summaries = {
                    "attempted": 0,
                    "made": 0,
                    "failed": 0,
                    "error": "",
                    "failed_docs": [],
                }

                candidate_items = list(candidates.items())
                total_candidates = len(candidate_items)
                wave_size = max(1, int(getattr(config, "INGEST_CHECKPOINT_BATCH", 8)))
                commit_state_lock = threading.Lock()
                active_job_id = getattr(pipeline_status._local, "current_job_id", None)
                parsed_doc_stats_all: list[dict] = []
                quick_stats_by_path = _announce_parse_candidates(candidates)

                def _commit_parsed_wave(
                    wave_candidates: dict[str, str],
                    corpus: list[dict],
                    scanned_or_empty: list[str],
                    parsed_in_wave: set[str],
                    span_start: int,
                    span_end: int,
                ) -> None:
                    # If cancel/timeout hit before commit begins, do not commit an unembedded
                    # partial wave — previously completed waves are already checkpointed in manifest.
                    if pipeline_status.is_cancel_requested():
                        logger.info(
                            "%sSkipping Stage 3 commit for interrupted wave (%d-%d); prior waves preserved.",
                            log_prefix,
                            span_start,
                            span_end,
                        )
                        return

                    # ── Stage 3: Atomic Commit INSIDE _ingest_lock() ──────────────
                    with _ingest_lock():
                        if skip_ingested and wave_candidates:
                            with commit_state_lock:
                                failed_paths_stage2 = set(res["failed"])
                            already = get_ingested_documents()
                            newly_already = {
                                p for p in wave_candidates
                                if p not in failed_paths_stage2 and pdf_key(p) in already
                            }
                            if newly_already:
                                skipped_doc_keys = {pdf_key(p) for p in newly_already}
                                with commit_state_lock:
                                    res["skipped"] += len(newly_already)
                                wave_candidates = {
                                    p: l for p, l in wave_candidates.items() if p not in newly_already
                                }
                                corpus = [
                                    e for e in corpus if e.get("document") not in skipped_doc_keys
                                ]
                                logger.info(
                                    "%sSkipping %d PDF(s) committed concurrently during parsing; %d remaining in wave.",
                                    log_prefix, len(newly_already), len(wave_candidates),
                                )

                        if wave_candidates:
                            nonlocal had_any_wave_candidates, total_figure_images, total_processed
                            nonlocal total_kept_count, had_summary_run

                            if require_grobid:
                                fell_back = {
                                    e["document"]
                                    for e in corpus
                                    if e.get("extraction") == "pymupdf" and e.get("document")
                                }
                                corpus = [e for e in corpus if e.get("document") not in fell_back]
                                with commit_state_lock:
                                    total_fell_back.update(fell_back)
                                    res["failed"].extend(
                                        p for p in wave_candidates if pdf_key(p) in fell_back and p not in res["failed"]
                                    )
                                if fell_back:
                                    logger.warning(
                                        "%s%d document(s) could not be read by GROBID and were not stored: %s",
                                        log_prefix, len(fell_back), ", ".join(sorted(fell_back)[:5]),
                                    )

                            wave_by_mode = {mode: set() for mode in modes}
                            for entry in corpus:
                                raw_mode = entry.get("extraction")
                                docs = wave_by_mode.get(mode_aliases.get(raw_mode, raw_mode))
                                if docs is not None and entry.get("document"):
                                    docs.add(entry["document"])
                            wave_fig_imgs = sum(
                                1 for e in corpus if e.get("type") == "figure_image"
                            )

                            with commit_state_lock:
                                failed_set = set(res["failed"])
                            valid_candidates = {
                                p: l for p, l in wave_candidates.items()
                                if p not in failed_set and p in parsed_in_wave
                            }
                            wave_processed = len(valid_candidates)

                            if wave_by_mode.get("ocr"):
                                logger.info(
                                    "%s%d of %d document(s) extracted via OCR (%s).",
                                    log_prefix,
                                    len(wave_by_mode["ocr"]),
                                    wave_processed,
                                    ocr_engine or "easyocr",
                                )

                            if wave_by_mode["pymupdf"]:
                                logger.warning(
                                    "%s%d of %d document(s) fell back to PyMuPDF extraction — no sections, "
                                    "captions or figures for them, and the bibliography may be in the text. "
                                    "Check GROBID at the configured GROBID_SERVER.",
                                    log_prefix, len(wave_by_mode["pymupdf"]), wave_processed,
                                )

                            kept_candidates, corpus, duplicates, kept_headers = _drop_title_duplicates(
                                valid_candidates, corpus, log_prefix=log_prefix, headers=pre_headers
                            )

                            with commit_state_lock:
                                had_any_wave_candidates = True
                                total_scanned_or_empty.extend(scanned_or_empty)
                                for mode, docs in wave_by_mode.items():
                                    total_by_mode[mode].update(docs)
                                total_figure_images += wave_fig_imgs
                                total_processed += wave_processed
                                total_duplicates.extend(duplicates)
                                total_kept_count += len(kept_candidates)

                            if corpus:
                                last_summary_run.update(
                                    attempted=0, made=0, failed=0, error="", failed_docs=[]
                                )
                                wave_inserted = upsert_corpus(corpus)
                                with commit_state_lock:
                                    res["inserted"] += wave_inserted
                                    had_summary_run = True
                                    total_summaries["attempted"] += int(last_summary_run.get("attempted", 0) or 0)
                                    total_summaries["made"] += int(last_summary_run.get("made", 0) or 0)
                                    total_summaries["failed"] += int(last_summary_run.get("failed", 0) or 0)
                                    if last_summary_run.get("error"):
                                        total_summaries["error"] = str(last_summary_run.get("error"))
                                    for fd in last_summary_run.get("failed_docs", []):
                                        if fd not in total_summaries["failed_docs"]:
                                            total_summaries["failed_docs"].append(fd)
                                logger.info("%sInserted %d new chunk(s).", log_prefix, wave_inserted)
                            else:
                                last_summary_run.update(
                                    attempted=0, made=0, failed=0, error="", failed_docs=[]
                                )
                                logger.info("%sNo content extracted from the processed PDF(s).", log_prefix)

                            with commit_state_lock:
                                failed_paths = set(res["failed"])
                            failed_summary_docs = set(last_summary_run.get("failed_docs", []))
                            if last_summary_run.get("failed", 0) > 0 and not failed_summary_docs:
                                failed_summary_docs = {
                                    entry.get("document") for entry in corpus if entry.get("document")
                                }
                            if failed_summary_docs:
                                logger.warning(
                                    "Excluding %d paper(s) from manifest because summary generation failed or was cancelled.",
                                    len(failed_summary_docs),
                                )
                            if pipeline_status.is_cancel_requested():
                                docs_in_corpus = {
                                    entry.get("document") for entry in corpus if entry.get("document")
                                }
                                marked = [
                                    path for path in kept_candidates
                                    if path not in failed_paths
                                    and pdf_key(path) in docs_in_corpus
                                    and pdf_key(path) not in failed_summary_docs
                                ]
                            else:
                                marked = [
                                    path for path in kept_candidates
                                    if path not in failed_paths
                                    and pdf_key(path) not in failed_summary_docs
                                ]
                            if marked:
                                manifest.add_many(pdf_key(path) for path in marked)
                                _add_ingested_to_paper_index(marked, kept_headers)

                def _commit_parsed_wave_with_ctx(
                    wave_candidates: dict[str, str],
                    corpus: list[dict],
                    scanned_or_empty: list[str],
                    parsed_in_wave: set[str],
                    span_start: int,
                    span_end: int,
                ) -> None:
                    if active_job_id:
                        with pipeline_status.job_status_context(active_job_id):
                            _commit_parsed_wave(
                                wave_candidates, corpus, scanned_or_empty, parsed_in_wave, span_start, span_end
                            )
                    else:
                        _commit_parsed_wave(
                            wave_candidates, corpus, scanned_or_empty, parsed_in_wave, span_start, span_end
                        )

                if workers <= 1:
                    for wave_start in range(0, total_candidates, wave_size):
                        if pipeline_status.is_cancel_requested():
                            logger.info(
                                "%sIngestion stopped before wave at %d/%d.",
                                log_prefix, wave_start, total_candidates,
                            )
                            break

                        wave_candidates = dict(candidate_items[wave_start : wave_start + wave_size])
                        corpus: list[dict] = []
                        scanned_or_empty: list[str] = []
                        parsed_in_wave: set[str] = set()

                        # ── Stage 2: Sequential Parse OUTSIDE _ingest_lock() ──────────
                        try:
                            logger.info(
                                "%sProcessing %d PDF(s) sequentially (wave %d-%d of %d)…",
                                log_prefix,
                                len(wave_candidates),
                                wave_start + 1,
                                wave_start + len(wave_candidates),
                                total_candidates,
                            )
                            for rel_idx, (path, label) in enumerate(wave_candidates.items(), 1):
                                global_idx = wave_start + rel_idx
                                if pipeline_status.is_cancel_requested():
                                    logger.info(
                                        "%sIngestion stopped early by user request at PDF %d/%d",
                                        log_prefix, global_idx, total_candidates,
                                    )
                                    pipeline_status.add_event(
                                        f"⏹️ Ingestion stopped by user ({global_idx - 1}/{total_candidates} processed)"
                                    )
                                    break
                                name = os.path.basename(path)
                                quick_st = quick_stats_by_path.get(path) or {}
                                disp_title = pipeline_status.short_text(quick_st.get("title") or label or name, 64)
                                total_waves = max(1, (total_candidates + wave_size - 1) // wave_size)
                                cur_wave = (wave_start // wave_size) + 1
                                wave_tag = f"Wave {cur_wave}/{total_waves} · " if total_waves > 1 else ""
                                pre_card = _build_doc_card_from_stats(
                                    quick_st,
                                    role=f"{wave_tag}Parsing PDF ({global_idx} of {total_candidates})",
                                    fallback_title=disp_title,
                                    fallback_filename=name,
                                )
                                pipeline_status.update_progress(
                                    item_current=global_idx - 1,
                                    item_total=total_candidates,
                                    item_unit="papers",
                                    current_item_name=disp_title,
                                    substage=f"{wave_tag}Extracting text, equations, tables & figures",
                                    detail=f"Parsing paper ({global_idx}/{total_candidates}): {pipeline_status.short_text(disp_title, 48)}",
                                    active_doc=pre_card,
                                )
                                logger.info("%s[%d/%d] %s", log_prefix, global_idx, total_candidates, name)
                                try:
                                    entries = process_pdf(
                                        path,
                                        label,
                                        enable_ocr=enable_ocr,
                                        ocr_engine=ocr_engine,
                                    )
                                    parsed_in_wave.add(path)
                                    if not entries:
                                        scanned_or_empty.append(name)
                                    corpus.extend(entries)
                                    d_stats = _extract_doc_stats_from_entries(entries, path, label, quick_stats=quick_st)
                                    parsed_doc_stats_all.append(d_stats)
                                    from research_assistant.shared.pdf_metadata import format_pdf_stats_brief

                                    done_title = pipeline_status.short_text(d_stats.get("title") or disp_title, 64)
                                    done_brief = format_pdf_stats_brief(d_stats, include_chunks=True)
                                    pipeline_status.add_event(
                                        f'📑 Parsed "{pipeline_status.short_text(done_title, 54)}"'
                                        + (f" — {done_brief}" if done_brief else "")
                                    )
                                    pipeline_status.update_progress(
                                        item_current=global_idx,
                                        item_total=total_candidates,
                                        item_unit="papers",
                                        current_item_name=done_title,
                                        substage=f"{wave_tag}Extracting text, equations, tables & figures",
                                        detail=f"Parsed paper ({global_idx}/{total_candidates}): {pipeline_status.short_text(done_title, 48)}",
                                        active_doc=_build_doc_card_from_stats(
                                            d_stats,
                                            role=f"{wave_tag}Parsed PDF ({global_idx} of {total_candidates})",
                                            fallback_title=done_title,
                                            fallback_filename=name,
                                        ),
                                    )
                                except Exception as e:
                                    if pipeline_status.is_cancellation(e):
                                        raise
                                    logger.error("%sFailed to parse %s: %s", log_prefix, path, e)
                                    res["failed"].append(path)
                        finally:
                            docling_extract.release_converters()

                        _commit_parsed_wave(
                            wave_candidates,
                            corpus,
                            scanned_or_empty,
                            parsed_in_wave,
                            wave_start + 1,
                            wave_start + len(wave_candidates),
                        )
                        if pipeline_status.is_cancel_requested():
                            break
                elif total_candidates > 0:
                    # ── Stage 2 + 3 (workers > 1): Continuous Parse Pool + Pipelined Commit ──
                    # Submitting all candidate PDFs to a single pool eliminates wave-barrier
                    # straggler stalls and repeated process spawns, while a 1-thread background
                    # committer overlaps embedding and summarization of each completed batch
                    # with ongoing Docling parsing of the remaining PDFs.
                    pool_workers = min(workers, total_candidates)
                    logger.info(
                        "%sProcessing %d PDF(s) with %d workers (checkpoint batch %d)…",
                        log_prefix,
                        total_candidates,
                        pool_workers,
                        wave_size,
                    )
                    batch_candidates: dict[str, str] = {}
                    batch_corpus: list[dict] = []
                    batch_scanned: list[str] = []
                    batch_parsed: set[str] = set()
                    batch_span_start = 1
                    inflight_commit: concurrent.futures.Future | None = None

                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as commit_pool:
                        try:
                            with _make_process_pool(pool_workers) as executor:
                                futures = {
                                    executor.submit(
                                        process_pdf,
                                        path,
                                        label,
                                        None,
                                        enable_ocr,
                                        ocr_engine,
                                    ): (path, label)
                                    for path, label in candidate_items
                                }
                                completed_count = 0
                                for future in concurrent.futures.as_completed(futures):
                                    if pipeline_status.is_cancel_requested():
                                        logger.info(
                                            "%sIngestion stopped early by user request (cancelling pending jobs)",
                                            log_prefix,
                                        )
                                        for f in futures:
                                            f.cancel()
                                        pipeline_status.add_event(
                                            f"⏹️ Ingestion stopped by user ({completed_count}/{total_candidates} processed)"
                                        )
                                        break
                                    path, label = futures[future]
                                    name = os.path.basename(path)
                                    quick_st = quick_stats_by_path.get(path) or {}
                                    disp_title = pipeline_status.short_text(quick_st.get("title") or label or name, 64)
                                    completed_count += 1
                                    total_waves = max(1, (total_candidates + wave_size - 1) // wave_size)
                                    cur_wave = ((completed_count - 1) // wave_size) + 1
                                    wave_tag = f"Wave {cur_wave}/{total_waves} · " if total_waves > 1 else ""
                                    batch_candidates[path] = label
                                    try:
                                        entries = future.result()
                                        batch_parsed.add(path)
                                        if not entries:
                                            batch_scanned.append(name)
                                        batch_corpus.extend(entries)
                                        d_stats = _extract_doc_stats_from_entries(entries, path, label, quick_stats=quick_st)
                                        parsed_doc_stats_all.append(d_stats)
                                        from research_assistant.shared.pdf_metadata import format_pdf_stats_brief

                                        done_title = pipeline_status.short_text(d_stats.get("title") or disp_title, 64)
                                        done_brief = format_pdf_stats_brief(d_stats, include_chunks=True)
                                        rem_paths = [
                                            fp for f, (fp, _) in futures.items()
                                            if not f.done()
                                        ]
                                        next_note = ""
                                        if rem_paths:
                                            nxt_qs = quick_stats_by_path.get(rem_paths[0]) or {}
                                            nxt_t = pipeline_status.short_text(
                                                nxt_qs.get("title") or candidates.get(rem_paths[0]) or os.path.basename(rem_paths[0]),
                                                48,
                                            )
                                            more_rem = f" (+{len(rem_paths) - 1} more)" if len(rem_paths) > 1 else ""
                                            next_note = f"Still parsing: {nxt_t}{more_rem}"
                                        pipeline_status.add_event(
                                            f'📑 Parsed "{pipeline_status.short_text(done_title, 54)}"'
                                            + (f" — {done_brief}" if done_brief else "")
                                        )
                                        pipeline_status.update_progress(
                                            item_current=completed_count,
                                            item_total=total_candidates,
                                            item_unit="papers",
                                            current_item_name=done_title,
                                            substage=f"{wave_tag}Extracting text, equations, tables & figures",
                                            detail=f"Parsed paper ({completed_count}/{total_candidates}): {pipeline_status.short_text(done_title, 48)}",
                                            active_doc=_build_doc_card_from_stats(
                                                d_stats,
                                                role=f"{wave_tag}Parsed PDF ({completed_count} of {total_candidates})",
                                                fallback_title=done_title,
                                                fallback_filename=name,
                                                batch_note=next_note,
                                            ),
                                        )
                                    except Exception as e:
                                        logger.error("%sWorker failed on %s: %s", log_prefix, path, e)
                                        with commit_state_lock:
                                            res["failed"].append(path)
                                        pipeline_status.update_progress(
                                            item_current=completed_count,
                                            item_total=total_candidates,
                                            item_unit="papers",
                                            current_item_name=disp_title,
                                            substage=f"{wave_tag}Extracting text, equations, tables & figures",
                                            detail=f"Failed parsing ({completed_count}/{total_candidates}): {pipeline_status.short_text(disp_title, 48)}",
                                        )

                                    if len(batch_candidates) >= wave_size:
                                        if inflight_commit is not None:
                                            inflight_commit.result()
                                            inflight_commit = None
                                        if pipeline_status.is_cancel_requested():
                                            logger.info(
                                                "%sSkipping Stage 3 commit for interrupted wave (%d-%d); prior waves preserved.",
                                                log_prefix,
                                                batch_span_start,
                                                completed_count,
                                            )
                                            batch_candidates.clear()
                                            batch_corpus.clear()
                                            batch_scanned.clear()
                                            batch_parsed.clear()
                                            break
                                        inflight_commit = commit_pool.submit(
                                            _commit_parsed_wave_with_ctx,
                                            dict(batch_candidates),
                                            list(batch_corpus),
                                            list(batch_scanned),
                                            set(batch_parsed),
                                            batch_span_start,
                                            completed_count,
                                        )
                                        batch_candidates.clear()
                                        batch_corpus.clear()
                                        batch_scanned.clear()
                                        batch_parsed.clear()
                                        batch_span_start = completed_count + 1
                        finally:
                            docling_extract.release_converters()
                            if inflight_commit is not None:
                                inflight_commit.result()
                                inflight_commit = None

                        if batch_candidates:
                            final_end = batch_span_start + len(batch_candidates) - 1
                            _commit_parsed_wave_with_ctx(
                                dict(batch_candidates),
                                list(batch_corpus),
                                list(batch_scanned),
                                set(batch_parsed),
                                batch_span_start,
                                final_end,
                            )

                res["duplicates"] = total_duplicates
                if not had_any_wave_candidates and not pipeline_status.is_cancel_requested():
                    res["processed"] = 0
                    if standalone:
                        pipeline_status.set_status(
                            active=False,
                            stage="idle",
                            stage_label="Idle",
                            detail="All PDFs already ingested",
                            last_completed_at=pipeline_status._now_iso(),
                            last_summary="+0 papers ingested",
                        )
                else:
                    res["processed"] = total_processed
                    res["scanned_or_empty"] = total_scanned_or_empty
                    if require_grobid:
                        res["fell_back"] = sorted(total_fell_back)
                    res["extraction"] = {mode: len(docs) for mode, docs in total_by_mode.items()}
                    res["figure_images"] = total_figure_images
                    if had_summary_run:
                        res["summaries"] = dict(total_summaries)

                    if pipeline_status.is_cancel_requested():
                        logger.info("%sIngestion stopped early by user request.", log_prefix)
                        if standalone:
                            pipeline_status.set_status(
                                active=False,
                                stage="idle",
                                stage_label="Idle",
                                detail="Ingestion cancelled",
                            )
                    else:
                        with _ingest_lock():
                            if rebuild_index and res["inserted"]:
                                rebuild_bm25()

                            try:
                                store_client = open_store()
                                col = store_client.get_collection(COLLECTION_NAME)
                                if hasattr(col, "compact_if_fragmented"):
                                    col.compact_if_fragmented()
                            except Exception as exc:
                                logger.debug("Post-batch optimization notice: %s", exc)

                        ing_papers_str = pipeline_status.pluralize(res["processed"], "paper")
                        ing_chunks_str = pipeline_status.pluralize(res["inserted"], "chunk")
                        tot_pages_ing = sum(int(ds.get("pages") or 0) for ds in parsed_doc_stats_all)
                        tot_figs_ing = sum(int(ds.get("figures") or 0) for ds in parsed_doc_stats_all)
                        extra_meta_bits: list[str] = []
                        if tot_pages_ing > 0:
                            extra_meta_bits.append(pipeline_status.pluralize(tot_pages_ing, "page"))
                        if tot_figs_ing > 0:
                            extra_meta_bits.append(pipeline_status.pluralize(tot_figs_ing, "figure"))
                        extra_meta_bits.append(ing_chunks_str)
                        if res["processed"] == 1 and parsed_doc_stats_all:
                            only_title = pipeline_status.short_text(parsed_doc_stats_all[0].get("title") or "", 52)
                            title_sfx = f' — "{only_title}"' if only_title else ""
                            pipeline_status.add_event(
                                f"✅ Ingested {ing_papers_str} ({', '.join(extra_meta_bits)}{title_sfx})"
                            )
                        else:
                            pipeline_status.add_event(
                                f"✅ Ingested {ing_papers_str} ({', '.join(extra_meta_bits)})"
                            )
                        pipeline_status.update_progress(
                            item_current=total_kept_count,
                            item_total=total_kept_count,
                            item_unit="papers",
                            current_item_name="",
                            substage="",
                            detail=f"Ingestion complete: {ing_papers_str} indexed ({ing_chunks_str})",
                        )
                        if standalone:
                            pipeline_status.set_status(
                                active=False,
                                stage="idle",
                                stage_label="Idle",
                                detail="Ingestion complete",
                                last_completed_at=pipeline_status._now_iso(),
                                last_summary=f"+{res['processed']} papers ingested",
                            )
        except BaseException as exc:
            if standalone:
                if pipeline_status.is_cancellation(exc):
                    pipeline_status.add_event("⚠️ Ingestion cancelled (session reloaded or stopped)")
                    pipeline_status.set_status(
                        active=False,
                        stage="idle",
                        stage_label="Idle",
                        detail="Ingestion cancelled",
                    )
                else:
                    detail_str = pipeline_status.format_exception_detail(exc)
                    logger.exception("Ingestion failed: %s", exc)
                    pipeline_status.add_event(f"❌ Ingestion failed: {detail_str}")
                    pipeline_status.set_status(
                        active=False,
                        stage="idle",
                        stage_label="Idle",
                        detail=f"Ingestion failed: {detail_str}",
                    )
            raise

        try:
            run_sweep()
        except Exception as exc:
            logger.warning("%sEnd-of-ingest dedupe sweep failed: %s", log_prefix, exc)
        if isinstance(res, dict):
            _metric_meta["papers"] = int(res.get("processed", 0) or 0)
            _metric_meta["chunks"] = int(res.get("inserted", 0) or 0)
            _metric_meta["skipped"] = int(res.get("skipped", 0) or 0)
            _metric_meta["failed"] = len(res.get("failed") or [])
        return res


def _read_header_for_dedupe(path: str) -> PaperHeader | None:
    header = read_header(path)
    if header is not None:
        return header
    cache_path = docling_extract._docling_cache_path(path)
    if not os.path.exists(cache_path):
        return read_header(path, convert_if_missing=True)
    return None


def _keeper_rank(document: str) -> tuple[int, str]:
    if document.startswith("doi_"):
        return (0, document)
    if document.startswith("arxiv_"):
        return (1, document)
    return (2, document)


def _plan_drops(
    candidates: dict[str, str],
    headers: dict[str, PaperHeader | None],
    index: PaperIndex,
    ingested: set[str],
) -> dict[str, PaperEntry | str]:
    """Plan duplicate drops against store and within batch.

    Returns mapping of dropped path -> PaperEntry (store match) or keeper path (batch match).
    """
    drops: dict[str, PaperEntry | str] = {}
    accepted_batch: list[tuple[str, PaperHeader]] = []
    candidate_paths = {os.path.abspath(p) for p in candidates}

    sorted_paths = sorted(candidates.keys(), key=lambda p: _keeper_rank(pdf_key(p)))

    for path in sorted_paths:
        doc_key = pdf_key(path)
        header = headers.get(path)
        if not header or not header.title or not header.first_authors:
            continue

        f_title = fold_title(header.title)
        if not f_title:
            continue

        s_keys = {k for a in header.first_authors if (k := surname_key(a)) is not None}
        if not s_keys:
            continue

        # 1. Store match
        store_match = None
        for entry in index.find_all_by_title_author(header.title, header.first_authors, exclude=doc_key):
            entry_abspath = os.path.abspath(entry.path)
            if (
                entry.document in ingested
                and os.path.isfile(entry.path)
                and entry_abspath != os.path.abspath(path)
                and entry_abspath not in candidate_paths
            ):
                store_match = entry
                break

        if store_match is not None:
            drops[path] = store_match
            continue

        # 2. Batch match among already-accepted candidates
        batch_match_path = None
        for acc_path, acc_header in accepted_batch:
            if fold_title(acc_header.title) == f_title:
                acc_keys = {k for a in acc_header.first_authors if (k := surname_key(a)) is not None}
                if s_keys & acc_keys:
                    batch_match_path = acc_path
                    break

        if batch_match_path is not None:
            drops[path] = batch_match_path
        else:
            accepted_batch.append((path, header))

    return drops


def _execute_drops(
    drops: dict[str, PaperEntry | str],
    index: PaperIndex,
    log_prefix: str = "",
) -> list[dict]:
    """Execute duplicate drops: delete if in pulled_pdfs, alias, repoint, log, and event."""
    duplicates: list[dict] = []
    real_pulled = os.path.realpath(PULLED_PDFS_DIR)

    for path, target in drops.items():
        doc_key = pdf_key(path)
        if isinstance(target, PaperEntry):
            keeper_doc = target.document
            keeper_path = target.path
        else:
            keeper_path = target
            keeper_doc = pdf_key(target)

        real_path = os.path.realpath(path)
        is_in_pulled = (
            os.path.commonpath([real_path, real_pulled]) == real_pulled
            and real_path != real_pulled
        )
        # Record where the duplicate went before deleting it: if this raises, the PDF stays.
        index.add_alias(doc_key, keeper_doc)
        repoint_manifest(DOWNLOADED_JSON_PATH, path, keeper_path)

        deleted = False
        if is_in_pulled:
            try:
                os.unlink(path)
                deleted = True
            except OSError as exc:
                logger.warning("%sFailed to delete duplicate PDF %s: %s", log_prefix, path, exc)

        dup_rec = {
            "path": path,
            "document": doc_key,
            "kept": keeper_doc,
            "deleted": deleted,
        }
        duplicates.append(dup_rec)
        logger.info(
            "%sDuplicate dropped: %s (matches %s, deleted=%s)",
            log_prefix, doc_key, keeper_doc, deleted,
        )

    if duplicates:
        try:
            pipeline_status.add_event(
                f"♻️ Skipped {pipeline_status.pluralize(len(duplicates), 'duplicate paper')} already represented in library"
            )
        except Exception:
            pass

    return duplicates


def _drop_duplicates_before_parse(
    candidates: dict[str, str],
    log_prefix: str = "",
) -> tuple[dict[str, str], list[dict], dict[str, PaperHeader | None]] | None:
    """Pre-parse duplicate check. Read headers and drop duplicates before parsing.

    Returns (kept_candidates, duplicate_records, headers), or None if cancelled.
    """
    headers: dict[str, PaperHeader | None] = {}
    n = len(candidates)

    for i, (path, label) in enumerate(candidates.items(), 1):
        if pipeline_status.is_cancel_requested():
            return None
        name = os.path.basename(path)
        disp_title = pipeline_status.short_text(label or name, 60)
        pipeline_status.update_progress(
            item_current=i,
            item_total=n,
            item_unit="papers",
            current_item_name=disp_title,
            substage="Checking for duplicate papers before parsing",
            detail=f"Checking header ({i}/{n}): {pipeline_status.short_text(disp_title, 48)}",
        )
        headers[path] = _read_header_for_dedupe(path)

    with edit(PAPER_INDEX_PATH) as index:
        ingested = set(manifest.load())
        drops = _plan_drops(candidates, headers, index, ingested)
        duplicate_records = _execute_drops(drops, index, log_prefix=log_prefix)

    kept_candidates = {p: l for p, l in candidates.items() if p not in drops}
    return kept_candidates, duplicate_records, headers


def _drop_title_duplicates(
    candidates: dict[str, str],
    corpus: list[dict],
    log_prefix: str = "",
    headers: dict[str, PaperHeader | None] | None = None,
) -> tuple[dict[str, str], list[dict], list[dict], dict[str, PaperHeader]]:
    """Drop title+author duplicates before store upsert.

    Returns (kept candidates, kept corpus entries, duplicates, headers of kept paths).
    """
    merged_headers: dict[str, PaperHeader | None] = {}
    for path in candidates:
        if headers is not None and headers.get(path) is not None:
            merged_headers[path] = headers[path]
        else:
            merged_headers[path] = read_header(path)

    with edit(PAPER_INDEX_PATH) as index:
        ingested = set(manifest.load())
        drops = _plan_drops(candidates, merged_headers, index, ingested)
        duplicates = _execute_drops(drops, index, log_prefix=log_prefix)

    dropped_documents = {pdf_key(p) for p in drops}
    kept_candidates = {p: l for p, l in candidates.items() if p not in drops}
    kept_corpus = [
        entry for entry in corpus
        if entry.get("document") not in dropped_documents
    ]
    kept_headers = {
        p: merged_headers[p]
        for p in kept_candidates
        if merged_headers.get(p) is not None
    }

    return kept_candidates, kept_corpus, duplicates, kept_headers


def _add_ingested_to_paper_index(
    marked_paths: list[str],
    kept_headers: dict[str, PaperHeader],
) -> None:
    """Add successfully marked paths to paper index."""
    downloaded_records = {}
    with download_manifests_lock():
        if os.path.isfile(DOWNLOADED_JSON_PATH):
            try:
                with open(DOWNLOADED_JSON_PATH, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                    if isinstance(data, dict):
                        downloaded_records = data
            except Exception as exc:
                logger.debug("Failed reading downloaded.json: %s", exc)

    by_basename = {}
    for rec in downloaded_records.values():
        if isinstance(rec, dict) and rec.get("path"):
            by_basename[os.path.basename(rec["path"])] = rec

    with edit(PAPER_INDEX_PATH) as index:
        for path in marked_paths:
            doc_key = pdf_key(path)
            header = kept_headers.get(path)
            rec = by_basename.get(os.path.basename(path), {})

            dois = set()
            arxiv_ids = set()

            if header:
                if header.doi:
                    dois.add(header.doi)
                if header.arxiv_id:
                    arxiv_ids.add(header.arxiv_id)

            merge_manifest_ids = True
            if header and rec and (rec.get("title") or rec.get("doi")):
                from research_assistant.shared.pdf_metadata import verify_pdf_identity

                header_ident = {
                    "title": header.title,
                    "first_authors": list(header.first_authors or ()),
                    "doi": header.doi,
                    "arxiv_id": header.arxiv_id,
                    "from_pdf_bytes": True,
                }
                ok_id, reason_id = verify_pdf_identity(rec, header_ident)
                if not ok_id:
                    merge_manifest_ids = False
                    logger.warning(
                        "Skipping manifest DOI/arXiv merge for %s: header disagrees with manifest (%s)",
                        doc_key,
                        reason_id,
                    )

            if merge_manifest_ids:
                if rec.get("doi"):
                    norm_d = normalise_doi(rec["doi"])
                    if norm_d:
                        dois.add(norm_d)
                if rec.get("arxiv_id"):
                    norm_a = normalise_arxiv(rec["arxiv_id"])
                    if norm_a:
                        arxiv_ids.add(norm_a)

            entry = PaperEntry(
                document=doc_key,
                path=path,
                title=header.title if header else None,
                first_authors=header.first_authors if header else (),
                dois=tuple(sorted(dois)),
                arxiv_ids=tuple(sorted(arxiv_ids)),
            )
            index.add(entry)


def _ingest_pdfs_locked(
    pdfs,
    workers,
    skip_ingested,
    rebuild_index,
    log_prefix,
    require_grobid=False,
    enable_ocr=None,
    ocr_engine=None,
) -> dict:
    """ingest_pdfs()'s body. Call it through ingest_pdfs(), which holds the lock."""
    if not isinstance(pdfs, dict):
        pdfs = {p: os.path.splitext(os.path.basename(p))[0] for p in pdfs}

    result = {"processed": 0, "skipped": 0, "inserted": 0, "failed": [], "duplicates": []}
    logger.info("%sIndex v%d.", log_prefix, INDEX_VERSION)

    candidates = {}
    for path, label in pdfs.items():
        resolved_path = path
        if not os.path.exists(resolved_path):
            cand = os.path.join(PULLED_PDFS_DIR, os.path.basename(path))
            if os.path.exists(cand):
                resolved_path = cand
            else:
                raw_cand = os.path.join(RAW_DIR, os.path.basename(path))
                if os.path.exists(raw_cand):
                    resolved_path = raw_cand
        if os.path.exists(resolved_path):
            candidates[resolved_path] = label
        else:
            logger.warning("%sFile not found, skipping: %s", log_prefix, path)
            result["failed"].append(path)

    if skip_ingested and candidates:
        already = get_ingested_documents()
        remaining = {p: l for p, l in candidates.items() if pdf_key(p) not in already}
        result["skipped"] = len(candidates) - len(remaining)
        if result["skipped"]:
            logger.info(
                "%sSkipping %d already-ingested PDF(s); %d to process.",
                log_prefix, result["skipped"], len(remaining),
            )
        candidates = remaining

    if not candidates:
        logger.info("%sNothing to ingest.", log_prefix)
        if result["skipped"]:
            skip_str = pipeline_status.pluralize(result["skipped"], "paper")
            pipeline_status.add_event(f"ℹ️ All {skip_str} already indexed in shared library")
            pipeline_status.update_progress(
                item_current=0,
                item_total=0,
                item_unit="papers",
                substage="",
                detail=f"All {skip_str} already indexed in shared library",
            )
        return result

    standalone = not pipeline_status.get_status().get("active")
    if standalone:
        pipeline_status.set_status(
            active=True,
            stage="ingest_refs",
            stage_label="Ingesting and summarizing papers",
            current_step=5,
            total_steps=5,
            item_total=len(candidates),
            item_current=0,
            item_unit="papers",
            detail=f"Starting ingestion of {pipeline_status.pluralize(len(candidates), 'paper')}",
        )

    try:
        pre_headers: dict[str, PaperHeader | None] = {}
        pre_duplicates: list[dict] = []
        if not is_grobid_alive():
            logger.warning("%sGROBID is not reachable; skipping the pre-parse duplicate check.", log_prefix)
        else:
            pre_res = _drop_duplicates_before_parse(candidates, log_prefix=log_prefix)
            if pre_res is None:
                pipeline_status.add_event("⏹️ Ingestion stopped by user")
                logger.info("%sIngestion stopped early by user request.", log_prefix)
                return result
            kept_cands, pre_duplicates, pre_headers = pre_res
            n_dropped = len(pre_duplicates)
            n_total = len(candidates)
            cand_keys = {pdf_key(p) for p in candidates}
            n_batch = sum(1 for d in pre_duplicates if d["kept"] in cand_keys)
            n_store = n_dropped - n_batch
            n_unreadable = sum(
                1 for p in kept_cands
                if not pre_headers.get(p) or not pre_headers[p].title or not pre_headers[p].first_authors
            )
            logger.info(
                "%sPre-parse duplicate check: %d of %d PDF(s) dropped (%d match the store, %d within this batch); %d without a readable header will be parsed.",
                log_prefix,
                n_dropped,
                n_total,
                n_store,
                n_batch,
                n_unreadable,
            )
            candidates = kept_cands

        corpus = []
        scanned_or_empty = []
        locked_doc_stats: list[dict] = []
        locked_quick_stats = _announce_parse_candidates(candidates) if candidates else {}
        try:
            if workers <= 1:
                logger.info("%sProcessing %d PDF(s) sequentially…", log_prefix, len(candidates))
                for i, (path, label) in enumerate(candidates.items(), 1):
                    if pipeline_status.is_cancel_requested():
                        logger.info("%sIngestion stopped early by user request at PDF %d/%d", log_prefix, i, len(candidates))
                        pipeline_status.add_event(f"⏹️ Ingestion stopped by user ({i-1}/{len(candidates)} processed)")
                        break
                    name = os.path.basename(path)
                    q_st = locked_quick_stats.get(path) or {}
                    disp_title = pipeline_status.short_text(q_st.get("title") or label or name, 64)
                    pipeline_status.update_progress(
                        item_current=i - 1,
                        item_total=len(candidates),
                        item_unit="papers",
                        current_item_name=disp_title,
                        substage="Extracting text, equations, tables & figures",
                        detail=f"Parsing paper ({i}/{len(candidates)}): {pipeline_status.short_text(disp_title, 48)}",
                        active_doc=_build_doc_card_from_stats(
                            q_st,
                            role=f"Parsing PDF ({i} of {len(candidates)})",
                            fallback_title=disp_title,
                            fallback_filename=name,
                        ),
                    )
                    logger.info("%s[%d/%d] %s", log_prefix, i, len(candidates), name)
                    try:
                        entries = process_pdf(
                            path,
                            label,
                            enable_ocr=enable_ocr,
                            ocr_engine=ocr_engine,
                        )
                        if not entries:
                            scanned_or_empty.append(name)
                        corpus.extend(entries)
                        d_stats = _extract_doc_stats_from_entries(entries, path, label, quick_stats=q_st)
                        locked_doc_stats.append(d_stats)
                        from research_assistant.shared.pdf_metadata import format_pdf_stats_brief

                        done_title = pipeline_status.short_text(d_stats.get("title") or disp_title, 64)
                        done_brief = format_pdf_stats_brief(d_stats, include_chunks=True)
                        pipeline_status.add_event(
                            f'📑 Parsed "{pipeline_status.short_text(done_title, 54)}"'
                            + (f" — {done_brief}" if done_brief else "")
                        )
                        pipeline_status.update_progress(
                            item_current=i,
                            item_total=len(candidates),
                            item_unit="papers",
                            current_item_name=done_title,
                            substage="Extracting text, equations, tables & figures",
                            detail=f"Parsed paper ({i}/{len(candidates)}): {pipeline_status.short_text(done_title, 48)}",
                            active_doc=_build_doc_card_from_stats(
                                d_stats,
                                role=f"Parsed PDF ({i} of {len(candidates)})",
                                fallback_title=done_title,
                                fallback_filename=name,
                            ),
                        )
                    except Exception as e:
                        if pipeline_status.is_cancellation(e):
                            raise
                        logger.error("%sFailed to parse %s: %s", log_prefix, path, e)
                        result["failed"].append(path)
                        pipeline_status.update_progress(
                            item_current=i,
                            item_total=len(candidates),
                            item_unit="papers",
                            current_item_name=disp_title,
                            substage="Extracting text, equations, tables & figures",
                            detail=f"Failed parsing ({i}/{len(candidates)}): {pipeline_status.short_text(disp_title, 48)}",
                        )
            else:
                logger.info(
                    "%sProcessing %d PDF(s) with %d workers…", log_prefix, len(candidates), workers
                )
                with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
                    futures = {
                        executor.submit(
                            process_pdf,
                            path,
                            label,
                            None,
                            enable_ocr,
                            ocr_engine,
                        ): (path, label)
                        for path, label in candidates.items()
                    }
                    completed_count = 0
                    for future in concurrent.futures.as_completed(futures):
                        if pipeline_status.is_cancel_requested():
                            logger.info("%sIngestion stopped early by user request (cancelling pending jobs)", log_prefix)
                            for f in futures:
                                f.cancel()
                            pipeline_status.add_event(f"⏹️ Ingestion stopped by user ({completed_count}/{len(candidates)} processed)")
                            break
                        path, label = futures[future]
                        name = os.path.basename(path)
                        q_st = locked_quick_stats.get(path) or {}
                        disp_title = pipeline_status.short_text(q_st.get("title") or label or name, 64)
                        completed_count += 1
                        try:
                            entries = future.result()
                            if not entries:
                                scanned_or_empty.append(name)
                            corpus.extend(entries)
                            d_stats = _extract_doc_stats_from_entries(entries, path, label, quick_stats=q_st)
                            locked_doc_stats.append(d_stats)
                            from research_assistant.shared.pdf_metadata import format_pdf_stats_brief

                            done_title = pipeline_status.short_text(d_stats.get("title") or disp_title, 64)
                            done_brief = format_pdf_stats_brief(d_stats, include_chunks=True)
                            pipeline_status.add_event(
                                f'📑 Parsed "{pipeline_status.short_text(done_title, 54)}"'
                                + (f" — {done_brief}" if done_brief else "")
                            )
                            pipeline_status.update_progress(
                                item_current=completed_count,
                                item_total=len(candidates),
                                item_unit="papers",
                                current_item_name=done_title,
                                substage="Extracting text, equations, tables & figures",
                                detail=f"Parsed paper ({completed_count}/{len(candidates)}): {pipeline_status.short_text(done_title, 48)}",
                                active_doc=_build_doc_card_from_stats(
                                    d_stats,
                                    role=f"Parsed PDF ({completed_count} of {len(candidates)})",
                                    fallback_title=done_title,
                                    fallback_filename=name,
                                ),
                            )
                        except Exception as e:
                            logger.error("%sWorker failed on %s: %s", log_prefix, path, e)
                            result["failed"].append(path)
                            pipeline_status.update_progress(
                                item_current=completed_count,
                                item_total=len(candidates),
                                item_unit="papers",
                                current_item_name=disp_title,
                                substage="Extracting text, equations, tables & figures",
                                detail=f"Failed parsing ({completed_count}/{len(candidates)}): {pipeline_status.short_text(disp_title, 48)}",
                            )
        finally:
            docling_extract.release_converters()

        result["processed"] = len(candidates)
        result["scanned_or_empty"] = scanned_or_empty

        if require_grobid:
            # A migration must not keep a paper GROBID could not read: its PyMuPDF text would sit in
            # the index beside the GROBID chunks a later run adds. Drop it, report it as failed so it
            # is not marked, and let the next run retry it.
            fell_back = {e["document"] for e in corpus if e.get("extraction") == "pymupdf" and e.get("document")}
            corpus = [e for e in corpus if e.get("document") not in fell_back]
            result["fell_back"] = sorted(fell_back)
            result["failed"].extend(p for p in candidates if pdf_key(p) in fell_back and p not in result["failed"])
            result["processed"] = len(candidates) - len(fell_back)
            if fell_back:
                logger.warning("%s%d document(s) could not be read by GROBID and were not stored: %s",
                               log_prefix, len(fell_back), ", ".join(sorted(fell_back)[:5]))

        # How the batch was actually extracted, counted per document rather than
        # per entry. Agent 1 records its GROBID-vs-regex fallback the same way, for
        # the same reason: a run that silently degraded should say so in its result,
        # not only in a warning somewhere up the log.
        from research_assistant.shared.ingest_v2 import EXTRACTION_MODES_V2 as modes

        mode_aliases = {"docling_cached": "docling", "docling_ocr": "ocr"}
        by_mode = {mode: set() for mode in modes}
        for entry in corpus:
            raw_mode = entry.get("extraction")
            docs = by_mode.get(mode_aliases.get(raw_mode, raw_mode))
            if docs is not None and entry.get("document"):
                docs.add(entry["document"])
        result["extraction"] = {mode: len(docs) for mode, docs in by_mode.items()}
        result["figure_images"] = sum(1 for e in corpus if e.get("type") == "figure_image")

        if by_mode.get("ocr"):
            logger.info(
                "%s%d of %d document(s) extracted via OCR (%s).",
                log_prefix, len(by_mode["ocr"]), result["processed"], ocr_engine or "easyocr",
            )

        if by_mode["pymupdf"]:
            logger.warning(
                "%s%d of %d document(s) fell back to PyMuPDF extraction — no sections, "
                "captions or figures for them, and the bibliography may be in the text. "
                "Check GROBID at the configured GROBID_SERVER.",
                log_prefix, len(by_mode["pymupdf"]), result["processed"],
            )

        failed_set = set(result["failed"])
        valid_candidates = {p: l for p, l in candidates.items() if p not in failed_set}
        result["processed"] = len(valid_candidates)
        kept_candidates, corpus, duplicates, kept_headers = _drop_title_duplicates(
            valid_candidates, corpus, log_prefix=log_prefix, headers=pre_headers
        )
        candidates = kept_candidates
        result["duplicates"] = pre_duplicates + duplicates

        if corpus:
            last_summary_run.update(attempted=0, made=0, failed=0, error="", failed_docs=[])
            result["inserted"] = upsert_corpus(corpus)
            result["summaries"] = dict(last_summary_run)
            logger.info("%sInserted %d new chunk(s).", log_prefix, result["inserted"])
        else:
            logger.info("%sNo content extracted from the processed PDF(s).", log_prefix)

        # Mark every PDF that was attempted and did not fail, including ones that
        # yielded nothing. A corrupt, empty, or duplicate paper produces no new
        # chunks, and without a mark it would be re-parsed on every single run for
        # the rest of time — that part is deliberate. But a path a worker crashed
        # on is also in candidates, and marking it too would hide the crash: only
        # --force (which reprocesses everything) would ever recover it.
        failed_paths = set(result["failed"])
        failed_summary_docs = set(last_summary_run.get("failed_docs", []))
        if last_summary_run.get("failed", 0) > 0 and not failed_summary_docs:
            failed_summary_docs = {entry.get("document") for entry in corpus if entry.get("document")}
        if failed_summary_docs:
            logger.warning("Excluding %d paper(s) from manifest because summary generation failed or was cancelled.", len(failed_summary_docs))
        if pipeline_status.is_cancel_requested():
            docs_in_corpus = {entry.get("document") for entry in corpus if entry.get("document")}
            marked = [
                path for path in candidates
                if path not in failed_paths
                and pdf_key(path) in docs_in_corpus
                and pdf_key(path) not in failed_summary_docs
            ]
        else:
            marked = [
                path for path in candidates
                if path not in failed_paths
                and pdf_key(path) not in failed_summary_docs
            ]
        if marked:
            manifest.add_many(pdf_key(path) for path in marked)
            _add_ingested_to_paper_index(marked, kept_headers)

        if pipeline_status.is_cancel_requested():
            logger.info("%sIngestion stopped early by user request.", log_prefix)
            return result

        if rebuild_index and result["inserted"]:
            rebuild_bm25()

        try:
            store_client = open_store()
            col = store_client.get_collection(COLLECTION_NAME)
            if hasattr(col, "compact_if_fragmented"):
                col.compact_if_fragmented()
        except Exception as exc:
            logger.debug("Post-batch optimization notice: %s", exc)

        ing_papers_str = pipeline_status.pluralize(result["processed"], "paper")
        ing_chunks_str = pipeline_status.pluralize(result["inserted"], "chunk")
        pipeline_status.add_event(
            f"✅ Ingested {ing_papers_str} ({ing_chunks_str})"
        )
        pipeline_status.update_progress(
            item_current=len(candidates),
            item_total=len(candidates),
            item_unit="papers",
            current_item_name="",
            substage="",
            detail=f"Ingestion complete: {ing_papers_str} indexed ({ing_chunks_str})",
        )
        if standalone:
            pipeline_status.set_status(
                active=False,
                stage="idle",
                stage_label="Idle",
                detail="Ingestion complete",
                last_completed_at=pipeline_status._now_iso(),
                last_summary=f"+{result['processed']} papers ingested",
            )
        return result
    except BaseException as exc:
        if standalone:
            if pipeline_status.is_cancellation(exc):
                pipeline_status.add_event("⚠️ Ingestion cancelled (session reloaded or stopped)")
                pipeline_status.set_status(
                    active=False,
                    stage="idle",
                    stage_label="Idle",
                    detail="Ingestion cancelled",
                )
            else:
                detail_str = pipeline_status.format_exception_detail(exc)
                logger.exception("Ingestion failed: %s", exc)
                pipeline_status.add_event(f"❌ Ingestion failed: {detail_str}")
                pipeline_status.set_status(
                    active=False,
                    stage="idle",
                    stage_label="Idle",
                    detail=f"Ingestion failed: {detail_str}",
                )
        raise


# Backward compatibility alias
extract_pdf = process_pdf

