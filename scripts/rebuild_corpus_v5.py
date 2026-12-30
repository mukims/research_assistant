#!/usr/bin/env python3
"""Rebuild the corpus into LanceDB Index v5 using the Universal Extractor & bge-m3.

Designed for accelerated execution on a temporary Google Cloud Compute GPU VM
(e.g., g2-standard-8 with NVIDIA L4 + local Ollama bge-m3 + CodeFormulaV2) as
well as resumable local runs:
  1. Forces CITATION_INDEX_VERSION=5 (unless an explicit >=5 version is set) so
     Index v3 remains untouched as a rollback baseline.
  2. Discovers multi-format corpus documents (.pdf, .docx, .html, .md, .txt, .tex,
     and standalone scans in raw/pulled directories), honoring corpus_dedupe.json
     for deduplicated PDFs.
  3. Runs Universal Extraction (Docling CodeFormulaV2 + selective per-page OCR +
     4-tier abstract recovery + front-matter quarantine + footnote retention).
  4. Hydrates cached Agentic Multi-Panel VLM Figure Readouts from
     data/figure_vlm_cache/ (or runs live VLM extraction when --run-figure-vlm).
  5. Packs structure-aware chunks with bidirectional cross-links (linked_seqs)
     and regenerates Stage-1 document summaries from clean abstracts /
     hierarchical section-lead synopses (fixing v3 front-matter poisoning).
  6. Embeds chunks and summaries with bge-m3 (1024-d, 8192-token context) into
     physics_papers_v5.lance and physics_summaries_v5.lance, compacts MVCC
     fragments, and builds Tantivy full-text search indexes.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import gc
import glob
import hashlib
import json
import os
import signal
import sys
import time

# Force Index v5 before importing research_assistant.config so tables resolve to *_v5
if int(os.environ.get("CITATION_INDEX_VERSION", "0") or "0") < 5:
    os.environ["CITATION_INDEX_VERSION"] = "5"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from research_assistant import config
from research_assistant.config import (
    COLLECTION_NAME,
    DATA_DIR,
    FIGURE_VLM_CACHE_DIR,
    IMAGES_DIR,
    INDEX_VERSION,
    LANCEDB_PATH,
    SUMMARY_COLLECTION_NAME,
)
from research_assistant.shared import manifest
from research_assistant.shared.batch_uploader import SUPPORTED_CORPUS_EXTENSIONS
from research_assistant.shared.db import (
    check_embedder,
    embedder_record,
    open_store,
)
from research_assistant.shared.ingest_v2 import process_pdf_v2
from research_assistant.shared.ingestion import (
    pdf_key,
    rebuild_bm25,
    upsert_corpus,
)
from research_assistant.shared.llm import get_embeddings
from research_assistant.shared.log import get_logger
from research_assistant.shared.ocr import triage_pdf_pages

logger = get_logger("rebuild_v5")

_IGNORED_DIR_PARTS = (
    "quarantine",
    "_archive",
    "docling_cache",
    "figure_vlm_cache",
    "images",
    "lancedb",
    "grobid_output",
    "eval",
    "transfer",
    "models",
    "jobs",
    "drafts",
    "logs",
    "tmp_uploads",
    "audits",
    "seed_audits",
)
_SCAN_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".tiff", ".tif"})


def load_v3_store_fallback(lancedb_path: str) -> tuple[dict[str, str], list[dict]]:
    """Recover {document: citation_source} labels and abstract_only records directly from physics_papers_v3."""
    labels: dict[str, str] = {}
    abstract_records: list[dict] = []
    try:
        import lancedb

        if not os.path.isdir(lancedb_path):
            return labels, abstract_records
        db = lancedb.connect(lancedb_path)
        names = set(db.table_names())
        if "physics_summaries_v3" in names:
            ts = db.open_table("physics_summaries_v3")
            arr_s = ts.search().select(["document", "citation_source"]).limit(max(50000, ts.count_rows() + 100)).to_arrow()
            for d, c in zip(arr_s["document"].to_pylist(), arr_s["citation_source"].to_pylist()):
                if d and c and d not in labels:
                    labels[str(d)] = str(c)
        if "physics_papers_v3" in names:
            tp = db.open_table("physics_papers_v3")
            total_p = tp.count_rows()
            arr_p = tp.search().select(["document", "citation_source", "stored_form", "text"]).limit(max(500000, total_p + 100)).to_arrow()
            seen_abs: set[str] = set()
            for d, c, sf, txt in zip(
                arr_p["document"].to_pylist(),
                arr_p["citation_source"].to_pylist(),
                arr_p["stored_form"].to_pylist(),
                arr_p["text"].to_pylist(),
            ):
                if d and c and d not in labels:
                    labels[str(d)] = str(c)
                if sf == "abstract_only" and d and d not in seen_abs and (txt or "").strip():
                    seen_abs.add(str(d))
                    abstract_records.append({
                        "document": str(d),
                        "citation_source": str(c or d),
                        "text": str(txt),
                    })
        logger.info(
            "Recovered %d citation labels and %d abstract_only records from live v3 LanceDB tables.",
            len(labels),
            len(abstract_records),
        )
    except Exception as exc:
        logger.warning("Could not inspect v3 LanceDB fallback metadata: %s", exc)
    return labels, abstract_records


def load_snapshot(snapshot_path: str) -> dict:
    if not os.path.isfile(snapshot_path):
        logger.warning("Migration snapshot not found at %s", snapshot_path)
        return {"labels": {}, "existing_summaries": {}, "abstract_only_records": []}
    try:
        with open(snapshot_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        logger.info(
            "Loaded migration snapshot: %d labels, %d v3 summaries, %d abstract-only records",
            len(data.get("labels", {})),
            len(data.get("existing_summaries", {})),
            len(data.get("abstract_only_records", [])),
        )
        return data
    except Exception as exc:
        logger.error("Failed to read migration snapshot from %s: %s", snapshot_path, exc)
        return {"labels": {}, "existing_summaries": {}, "abstract_only_records": []}


def compute_abstract_id(document: str) -> str:
    return "chk_abs_" + hashlib.sha1(document.encode("utf-8")).hexdigest()[:16]


def delete_document_rows(
    store_client,
    doc_keys: list[str],
    preserve_summaries_for: set[str] | None = None,
) -> None:
    if not doc_keys or store_client is None:
        return
    try:
        col = store_client.get_collection(COLLECTION_NAME)
        if hasattr(col, "delete"):
            if len(doc_keys) == 1:
                col.delete(where={"document": doc_keys[0]})
            else:
                col.delete(where={"document": {"$in": doc_keys}})
        elif hasattr(col, "table") and hasattr(col.table, "delete"):
            escaped = [k.replace("'", "''") for k in doc_keys]
            quoted = ", ".join(f"'{k}'" for k in escaped)
            col.table.delete(f"document IN ({quoted})")
    except Exception as exc:
        logger.debug("Notice deleting rows in %s: %s", COLLECTION_NAME, exc)

    preserve = preserve_summaries_for or set()
    sum_keys = [k for k in doc_keys if k not in preserve]
    if sum_keys:
        try:
            col = store_client.get_collection(SUMMARY_COLLECTION_NAME)
            if hasattr(col, "delete"):
                if len(sum_keys) == 1:
                    col.delete(where={"document": sum_keys[0]})
                else:
                    col.delete(where={"document": {"$in": sum_keys}})
            elif hasattr(col, "table") and hasattr(col.table, "delete"):
                escaped = [k.replace("'", "''") for k in sum_keys]
                quoted = ", ".join(f"'{k}'" for k in escaped)
                col.table.delete(f"document IN ({quoted})")
        except Exception as exc:
            logger.debug("Notice deleting rows in %s: %s", SUMMARY_COLLECTION_NAME, exc)


def preseed_summaries(
    store_client,
    embeddings,
    existing_summaries: dict,
    kept_keys: set[str] | None = None,
    batch_size: int = 32,
) -> int:
    if not existing_summaries:
        return 0
    sum_col = store_client.get_or_create_collection(
        name=SUMMARY_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", **embedder_record(embeddings)},
    )
    check_embedder(sum_col)

    existing_docs: set[str] = set()
    try:
        got = sum_col.get(include=["metadatas"])
        for m in got.get("metadatas") or []:
            if m and m.get("document"):
                existing_docs.add(m["document"])
    except Exception as exc:
        logger.debug("Error checking existing summaries: %s", exc)

    to_add = [
        (doc, data["summary"], data.get("citation_source") or doc)
        for doc, data in existing_summaries.items()
        if (kept_keys is None or doc in kept_keys)
        and doc not in existing_docs
        and data.get("summary", "").strip()
    ]
    if not to_add:
        return 0

    inserted = 0
    for i in range(0, len(to_add), batch_size):
        chunk = to_add[i : i + batch_size]
        docs = [item[0] for item in chunk]
        texts = [item[1] for item in chunk]
        cits = [item[2] for item in chunk]
        ids = [f"sum::{d}" for d in docs]
        metadatas = [{"document": d, "citation_source": c} for d, c in zip(docs, cits)]
        try:
            vectors = embeddings.embed_documents(texts)
            sum_col.add(embeddings=vectors, documents=texts, metadatas=metadatas, ids=ids)
            inserted += len(chunk)
        except Exception as exc:
            logger.error("Failed to embed/insert summary batch [%d:%d]: %s", i, i + len(chunk), exc)
    return inserted


def ingest_abstract_only(
    store_client,
    embeddings,
    abstract_records: list[dict],
    batch_size: int = 32,
) -> int:
    if not abstract_records:
        return 0
    papers_col = store_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", **embedder_record(embeddings)},
    )
    check_embedder(papers_col)

    existing_abstract_docs: set[str] = set()
    try:
        got = papers_col.get(where={"stored_form": "abstract_only"}, include=["metadatas"])
        for m in got.get("metadatas") or []:
            if m and m.get("document"):
                existing_abstract_docs.add(m["document"])
    except Exception as exc:
        logger.debug("Error checking existing abstract_only records: %s", exc)

    to_add = [
        r
        for r in abstract_records
        if r.get("document") not in existing_abstract_docs and (r.get("text") or "").strip()
    ]
    if not to_add:
        return 0

    inserted = 0
    for i in range(0, len(to_add), batch_size):
        chunk = to_add[i : i + batch_size]
        docs = [r.get("document", "") for r in chunk]
        texts = [r.get("text", "") for r in chunk]
        cits = [r.get("citation_source") or r.get("document", "") for r in chunk]
        ids = [compute_abstract_id(d) for d in docs]
        metadatas = [
            {
                "document": d,
                "citation_source": c,
                "type": "abstract_only",
                "stored_form": "abstract_only",
                "tier": "abstract_only",
                "evidence_tier": "abstract_only",
                "discourse_role": "executive_overview",
                "page": 0,
                "page_first": 0,
                "page_last": 0,
                "section": "abstract",
                "seq": 0,
            }
            for d, c in zip(docs, cits)
        ]
        try:
            delete_document_rows(store_client, docs)
            vectors = embeddings.embed_documents(texts)
            papers_col.add(embeddings=vectors, documents=texts, metadatas=metadatas, ids=ids)
            sum_col = store_client.get_or_create_collection(
                name=SUMMARY_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine", **embedder_record(embeddings)},
            )
            sum_metas = [{"document": d, "citation_source": c} for d, c in zip(docs, cits)]
            sum_ids = [f"sum::{d}" for d in docs]
            sum_col.add(embeddings=vectors, documents=texts, metadatas=sum_metas, ids=sum_ids)
            manifest.add_many(docs)
            inserted += len(chunk)
        except Exception as exc:
            logger.error("Failed to embed/insert abstract_only batch [%d:%d]: %s", i, i + len(chunk), exc)
    return inserted


def discover_documents(data_dir: str | None = None) -> dict[str, str]:
    """Discover multi-format corpus documents under *data_dir* (excluding caches/figure crops)."""
    root_dir = data_dir or DATA_DIR
    candidates: dict[str, str] = {}
    for root, _, fnames in os.walk(root_dir):
        rel_parts = os.path.relpath(root, root_dir).split(os.sep)
        if any(part in _IGNORED_DIR_PARTS for part in rel_parts):
            continue
        for fname in sorted(fnames):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in SUPPORTED_CORPUS_EXTENSIONS:
                continue
            # Only treat standalone image files as document scans inside raw/pulled_pdfs/uploads
            if ext in _SCAN_IMAGE_EXTS and not any(
                p in rel_parts for p in ("raw", "pulled_pdfs", "uploads", "scans")
            ):
                continue
            full_path = os.path.join(root, fname)
            key = pdf_key(full_path)
            if key not in candidates:
                candidates[key] = full_path
    return candidates


def summarize_figure_vlm_cache(images_dir: str, cache_dir: str) -> dict[str, int]:
    n_images = len(glob.glob(os.path.join(images_dir, "*.png"))) if os.path.isdir(images_dir) else 0
    n_cached = len(glob.glob(os.path.join(cache_dir, "*.json"))) if os.path.isdir(cache_dir) else 0
    return {"figure_crops_on_disk": n_images, "cached_vlm_readouts": n_cached}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Rebuild corpus into LanceDB Index v5 (Universal Extractor + VLM Figure Readouts + bge-m3)."
    )
    ap.add_argument("--limit", type=int, default=None, help="Maximum number of documents to process.")
    ap.add_argument("--offset", type=int, default=0, help="Offset into sorted document list.")
    ap.add_argument("--batch-size", type=int, default=12, help="Documents per LanceDB upsert commit.")
    ap.add_argument("--force", action="store_true", help="Reprocess documents even if already in ingested_v5.json.")
    ap.add_argument("--dry-run", action="store_true", help="Run preflight discovery, page triage, and cache stats without writing.")
    ap.add_argument("--doc", type=str, default=None, help="Process a single specific document path or key.")
    ap.add_argument("--keys", type=str, default=None, help="Comma-separated document keys to process.")
    ap.add_argument(
        "--reuse-v3-summaries",
        action="store_true",
        help="Re-embed v3 summaries from migration_snapshot.json instead of regenerating from repaired abstracts/synopses.",
    )
    ap.add_argument("--skip-abstracts", action="store_true", help="Skip ingesting abstract_only snapshot records.")
    ap.add_argument("--no-ocr", action="store_true", help="Disable EasyOCR fallback on scanned/corrupt pages.")
    ap.add_argument(
        "--run-figure-vlm",
        action="store_true",
        help="Invoke live Agentic VLM figure extraction on uncached figure crops during ingestion.",
    )
    ap.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="0-based worker shard index when running parallel pre-extraction (--num-shards > 1).",
    )
    ap.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of parallel worker shards splitting the document list.",
    )
    ap.add_argument(
        "--extract-only",
        action="store_true",
        help="Populate Docling v2 (.v2.docling.json) and Figure VLM caches without writing to LanceDB.",
    )
    ap.add_argument(
        "--doc-timeout",
        type=int,
        default=180,
        help="Per-document timeout in seconds before falling back to fast legacy PyMuPDF/GROBID extraction (0 disables).",
    )
    ap.add_argument(
        "--only-uncached",
        action="store_true",
        help="In --extract-only mode, skip PDFs that already have a .v2.docling.json or .v2.legacy_fallback file on disk.",
    )
    ap.add_argument(
        "--respawn-on-timeout",
        action="store_true",
        help="Record a .v2.legacy_fallback marker and exit with code 75 on timeout so a supervisor respawns a clean C++ process.",
    )
    args = ap.parse_args(argv)

    if args.no_ocr:
        os.environ["DOCLING_DISABLE_OCR"] = "1"
        config.OCR_ENABLED = False

    config.FIGURE_VLM_ENABLED = bool(args.run_figure_vlm)
    config.INGEST_FIGURE_VLM = bool(args.run_figure_vlm)

    if not args.dry_run:
        os.makedirs(IMAGES_DIR, exist_ok=True)
        os.makedirs(FIGURE_VLM_CACHE_DIR, exist_ok=True)
        os.makedirs(LANCEDB_PATH, exist_ok=True)

    logger.info(
        "Index v%d target tables: %s / %s (embedder=%s, backend=%s)",
        INDEX_VERSION,
        COLLECTION_NAME,
        SUMMARY_COLLECTION_NAME,
        config.EMBED_MODEL,
        config.EMBED_BACKEND,
    )

    fig_stats = summarize_figure_vlm_cache(IMAGES_DIR, FIGURE_VLM_CACHE_DIR)
    logger.info(
        "Figure VLM cache status: %d cached readout(s) in %s (%d PNG crop(s) in %s)",
        fig_stats["cached_vlm_readouts"],
        FIGURE_VLM_CACHE_DIR,
        fig_stats["figure_crops_on_disk"],
        IMAGES_DIR,
    )

    snapshot = load_snapshot(os.path.join(DATA_DIR, "migration_snapshot.json"))
    labels = dict(snapshot.get("labels", {}))
    existing_summaries = snapshot.get("existing_summaries", {})
    abstract_records = list(snapshot.get("abstract_only_records", []))

    if not labels or not abstract_records:
        v3_labels, v3_abs = load_v3_store_fallback(LANCEDB_PATH)
        for doc_k, cit_v in v3_labels.items():
            labels.setdefault(doc_k, cit_v)
        if not abstract_records:
            abstract_records = v3_abs

    dedupe_path = os.path.join(DATA_DIR, "corpus_dedupe.json")
    kept_pdf_keys: set[str] | None = None
    excluded_pdf_keys: set[str] = set()
    if os.path.isfile(dedupe_path):
        try:
            with open(dedupe_path, "r", encoding="utf-8") as fh:
                dedupe_data = json.load(fh)
            kept_pdf_keys = set(dedupe_data.get("kept", {}).values())
            excluded_pdf_keys |= set(dedupe_data.get("aliases", {}).keys())
            for q in dedupe_data.get("quarantined", []) or []:
                if isinstance(q, dict) and q.get("key"):
                    excluded_pdf_keys.add(str(q["key"]))
            excluded_pdf_keys -= (kept_pdf_keys or set())
        except Exception as exc:
            logger.warning("Could not read %s (%s); proceeding without PDF dedupe filter.", dedupe_path, exc)

    all_discovered = discover_documents(DATA_DIR)
    candidates: dict[str, str] = {}
    for k, p in all_discovered.items():
        if p.lower().endswith(".pdf") and k in excluded_pdf_keys:
            continue
        candidates[k] = p

    # Do not duplicate as abstract_only any paper that now has a full-text document on disk
    if abstract_records:
        fulltext_keys = set(candidates.keys())
        abstract_records = [r for r in abstract_records if r.get("document") not in fulltext_keys]

    logger.info(
        "Discovered %d eligible corpus document(s) (from %d total files on disk).",
        len(candidates),
        len(all_discovered),
    )

    if args.doc:
        target_key = pdf_key(args.doc)
        matched = candidates.get(target_key) or (args.doc if os.path.isfile(args.doc) else None)
        if not matched:
            logger.error("Target document %s not found on disk.", args.doc)
            return 1
        candidates = {target_key: matched}
    elif args.keys:
        wanted = {x.strip() for x in args.keys.split(",") if x.strip()}
        candidates = {k: p for k, p in candidates.items() if k in wanted}
    elif not args.force:
        already = manifest.load()
        candidates = {k: p for k, p in candidates.items() if k not in already}
        logger.info("%d document(s) remain after filtering %d already in manifest.", len(candidates), len(already))

    if args.only_uncached and os.path.isdir(config.DOCLING_CACHE_DIR):
        done_stems: set[str] = set()
        for fname in os.listdir(config.DOCLING_CACHE_DIR):
            if fname.endswith(".v2.docling.json"):
                done_stems.add(fname[: -len(".v2.docling.json")])
            elif fname.endswith(".v2.legacy_fallback"):
                done_stems.add(fname[: -len(".v2.legacy_fallback")])
        before_n = len(candidates)
        candidates = {
            k: p
            for k, p in candidates.items()
            if not (p.lower().endswith(".pdf") and os.path.splitext(os.path.basename(p))[0] in done_stems)
        }
        logger.info(
            "--only-uncached kept %d uncached document(s) out of %d (%d already cached).",
            len(candidates),
            before_n,
            before_n - len(candidates),
        )

    items = sorted(candidates.items())
    if args.offset:
        items = items[args.offset :]
    if args.limit is not None:
        items = items[: args.limit]
    if args.num_shards > 1:
        if not (0 <= args.shard_index < args.num_shards):
            logger.error("--shard-index (%d) must be in [0, %d)", args.shard_index, args.num_shards)
            return 2
        items = items[args.shard_index :: args.num_shards]
        logger.info(
            "Shard %d/%d selected %d document(s).",
            args.shard_index,
            args.num_shards,
            len(items),
        )

    if args.dry_run:
        by_ext: dict[str, int] = {}
        triage_sample = {"digital_clean": 0, "scanned_image": 0, "corrupt_legacy_ocr": 0}
        sampled_pdfs = 0
        for _, p in items:
            ext = os.path.splitext(p)[1].lower()
            by_ext[ext] = by_ext.get(ext, 0) + 1
            if ext == ".pdf" and sampled_pdfs < 25:
                sampled_pdfs += 1
                for pt in triage_pdf_pages(p):
                    triage_sample[pt.status] = triage_sample.get(pt.status, 0) + 1
        report = {
            "index_version": INDEX_VERSION,
            "papers_table": COLLECTION_NAME,
            "summaries_table": SUMMARY_COLLECTION_NAME,
            "embed_model": config.EMBED_MODEL,
            "regenerate_summaries": not args.reuse_v3_summaries,
            "target_documents": len(items),
            "by_extension": by_ext,
            "pdf_page_triage_sample_first_25_docs": triage_sample,
            "figure_vlm_cache": fig_stats,
        }
        print(json.dumps(report, indent=2))
        return 0

    if not items and (args.extract_only or args.skip_abstracts or not abstract_records):
        logger.info("No documents to process. Exiting.")
        return 0

    embeddings = None if args.extract_only else get_embeddings()
    store_client = None if args.extract_only else open_store()

    preserve_sums: set[str] = set()
    if not args.extract_only and args.reuse_v3_summaries and existing_summaries:
        preseed_summaries(store_client, embeddings, existing_summaries, kept_keys=kept_pdf_keys)
        preserve_sums = set(existing_summaries.keys())

    if not args.extract_only and not args.skip_abstracts and abstract_records:
        ingest_abstract_only(store_client, embeddings, abstract_records)

    counts = {"text_chunk": 0, "caption": 0, "formula": 0, "footnote": 0}
    succeeded_keys: list[str] = []
    t_start = time.perf_counter()

    def _clear_gpu_cache() -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    use_alarm = bool(args.doc_timeout and args.doc_timeout > 0 and hasattr(signal, "SIGALRM"))

    def _alarm_handler(_signum, _frame):
        raise TimeoutError(f"Document extraction exceeded {args.doc_timeout}s timeout")

    for batch_idx in range(0, len(items), args.batch_size):
        batch_slice = items[batch_idx : batch_idx + args.batch_size]
        batch_corpus: list[dict] = []
        batch_keys: list[str] = []

        for offset_i, (key, path) in enumerate(batch_slice, 1):
            abs_idx = batch_idx + offset_i
            citation = labels.get(key) or key
            t_doc0 = time.perf_counter()
            prev_handler = None
            stem = os.path.splitext(os.path.basename(path))[0]
            fallback_marker = os.path.join(config.DOCLING_CACHE_DIR, f"{stem}.v2.legacy_fallback")
            use_legacy_marker = path.lower().endswith(".pdf") and os.path.isfile(fallback_marker)
            try:
                if use_legacy_marker:
                    logger.info("%s has .v2.legacy_fallback marker — using legacy PyMuPDF/GROBID extract", key)
                    entries = process_pdf_v2(
                        path,
                        citation_string=citation,
                        images_dir=IMAGES_DIR,
                        enable_ocr=False,
                        extractor="legacy",
                    )
                else:
                    if use_alarm:
                        prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
                        signal.alarm(int(args.doc_timeout))
                    try:
                        entries = process_pdf_v2(
                            path,
                            citation_string=citation,
                            images_dir=IMAGES_DIR,
                            enable_ocr=not args.no_ocr,
                            extractor="universal",
                        )
                    except TimeoutError as tex:
                        if use_alarm:
                            signal.alarm(0)
                        os.makedirs(config.DOCLING_CACHE_DIR, exist_ok=True)
                        try:
                            with open(fallback_marker, "w", encoding="utf-8") as mfh:
                                mfh.write(f"{key}\t{tex}\n")
                        except Exception:
                            pass
                        if args.respawn_on_timeout and args.extract_only:
                            logger.warning(
                                "%s timed out (%s) — recorded %s and exiting with code 75 for clean C++ worker respawn",
                                key,
                                tex,
                                fallback_marker,
                            )
                            sys.stdout.flush()
                            sys.stderr.flush()
                            os._exit(75)
                        logger.warning("%s timed out (%s) — falling back to legacy PyMuPDF/GROBID extract", key, tex)
                        _clear_gpu_cache()
                        entries = process_pdf_v2(
                            path,
                            citation_string=citation,
                            images_dir=IMAGES_DIR,
                            enable_ocr=False,
                            extractor="legacy",
                        )
                    finally:
                        if use_alarm:
                            signal.alarm(0)
                            if prev_handler is not None:
                                signal.signal(signal.SIGALRM, prev_handler)

                elapsed = time.perf_counter() - t_doc0
                for ctype in counts:
                    counts[ctype] += sum(1 for e in entries if e["type"] == ctype)
                batch_corpus.extend(entries)
                batch_keys.append(key)
                logger.info(
                    "[%d/%d] %s: %d text, %d caps, %d forms, %d notes (%.2fs)",
                    abs_idx,
                    len(items),
                    key,
                    sum(1 for e in entries if e["type"] == "text_chunk"),
                    sum(1 for e in entries if e["type"] == "caption"),
                    sum(1 for e in entries if e["type"] == "formula"),
                    sum(1 for e in entries if e["type"] == "footnote"),
                    elapsed,
                )
            except Exception as exc:
                logger.error("Failed to process document %s: %s", key, exc, exc_info=True)

        _clear_gpu_cache()

        if batch_corpus and not args.extract_only:
            delete_document_rows(store_client, batch_keys, preserve_summaries_for=preserve_sums)
            upsert_corpus(batch_corpus)
            manifest.add_many(batch_keys)
            succeeded_keys.extend(batch_keys)

            batch_num = (batch_idx // args.batch_size) + 1
            if batch_num % 10 == 0:
                try:
                    col = store_client.get_collection(COLLECTION_NAME)
                    if hasattr(col, "table") and hasattr(col.table, "optimize"):
                        col.table.optimize(cleanup_older_than=timedelta(seconds=0))
                except Exception as exc:
                    logger.debug("Periodic optimize notice: %s", exc)
        elif batch_corpus and args.extract_only:
            succeeded_keys.extend(batch_keys)

    if succeeded_keys and not args.extract_only:
        for tname in (COLLECTION_NAME, SUMMARY_COLLECTION_NAME):
            try:
                col = store_client.get_collection(tname)
                if hasattr(col, "table") and hasattr(col.table, "optimize"):
                    col.table.optimize(cleanup_older_than=timedelta(seconds=0))
            except Exception as exc:
                logger.warning("Final optimize notice for %s: %s", tname, exc)
        try:
            rebuild_bm25(full=True)
        except Exception as exc:
            logger.warning("Tantivy FTS rebuild notice: %s", exc)

    logger.info(
        "Index v%d rebuild finished in %.1fs: %d/%d docs (%d text, %d captions, %d formulas, %d footnotes).",
        INDEX_VERSION,
        time.perf_counter() - t_start,
        len(succeeded_keys),
        len(items),
        counts["text_chunk"],
        counts["caption"],
        counts["formula"],
        counts["footnote"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
