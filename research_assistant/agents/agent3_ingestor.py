"""
Agent 3 — ingestor.

Feeds what Agent 2 downloaded into the shared ingestion path
(research_assistant.shared.ingestion.ingest_pdfs).
"""

import os
import json
import argparse
import multiprocessing

from research_assistant.config import DOWNLOADED_JSON_PATH, PULLED_PDFS_DIR
from research_assistant.schemas import DownloadedPaper, SchemaError
from research_assistant.shared.log import get_logger
from research_assistant.shared.ingestion import ingest_pdfs
from research_assistant.shared.paper_index import download_manifests_lock
from research_assistant.shared import pipeline_status

logger = get_logger("agent3")


def _pdfs_from_manifest(downloaded: dict) -> dict[str, str]:
    """Turn Agent 2's manifest into the {pdf_path: citation_label} ingest wants.

    The citation label becomes citation_source on every chunk, and from there the
    key in a cited draft's mapping — so prefer the parsed title over the raw
    reference string, and never fall back to the opaque source key.
    """
    pdfs = {}
    for key, record in downloaded.items():
        try:
            paper = DownloadedPaper.from_dict(record)
        except SchemaError as exc:
            logger.warning("Skipping malformed manifest entry %s: %s", key, exc)
            continue
        path = paper.path
        if not path:
            continue
        label = paper.title or paper.raw_reference or paper.key
        if not os.path.exists(path):
            candidate = os.path.join(PULLED_PDFS_DIR, os.path.basename(path))
            if os.path.exists(candidate):
                path = candidate
        pdfs[path] = label
    return pdfs


def resolve_labels_for_pdfs(
    pdf_paths: list[str],
    manifest_path: str = DOWNLOADED_JSON_PATH,
) -> dict[str, str]:
    """Turn a list of PDF paths into a {pdf_path: citation_label} mapping.

    Prefers the parsed title or reference from the download manifest,
    matching on exact path or basename. Falls back to filename stem.
    """
    downloaded = {}
    with download_manifests_lock():
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                    if isinstance(loaded, dict):
                        downloaded = loaded
            except Exception as exc:
                logger.warning("Could not read manifest %s: %s", manifest_path, exc)

    by_path = _pdfs_from_manifest(downloaded) if downloaded else {}
    by_base = {os.path.basename(p): label for p, label in by_path.items()}
    return {
        path: (
            by_path.get(path)
            or by_base.get(os.path.basename(path))
            or os.path.splitext(os.path.basename(path))[0]
        )
        for path in pdf_paths
    }


def run_ingestor(
    workers: int = 1,
    force: bool = False,
    target_keys: set[str] | list[str] | None = None,
):
    """Ingest PDFs (and abstract-only records) that Agent 2 downloaded.

    Args:
        workers:     Parallel worker processes for the parsing stage.
        force:       Re-process PDFs even if they are already recorded as ingested.
        target_keys: Optional collection of source keys to scope ingestion to
                     only this pipeline's cited references.
    """
    standalone = not pipeline_status.get_status().get("active")
    with pipeline_status.track_stage(
        "ingest_refs",
        "Ingesting and summarizing papers",
        current_step=5,
        total_steps=5,
        detail="Checking downloaded references for indexing…",
        mark_idle_on_exit=standalone,
        item_unit="papers",
    ):
        with download_manifests_lock():
            if not os.path.exists(DOWNLOADED_JSON_PATH):
                logger.info(
                    "No download manifest at %s — run Agent 2 (python agent2_fetcher.py) "
                    "first to fetch papers.", DOWNLOADED_JSON_PATH,
                )
                pipeline_status.update_progress(detail="No download manifest found")
                return

            try:
                with open(DOWNLOADED_JSON_PATH, "r", encoding="utf-8") as f:
                    downloaded = json.load(f)
            except (OSError, json.JSONDecodeError) as exc:
                logger.error("Could not read download manifest %s: %s", DOWNLOADED_JSON_PATH, exc)
                pipeline_status.update_progress(detail="Download manifest unreadable")
                return

        if not isinstance(downloaded, dict) or not downloaded:
            logger.info("Download manifest is empty — nothing to ingest.")
            pipeline_status.update_progress(detail="Download manifest is empty")
            return

        if target_keys is not None:
            target_set = {str(k) for k in target_keys if k}
            downloaded = {
                k: v for k, v in downloaded.items()
                if k in target_set or (isinstance(v, dict) and v.get("key") in target_set)
            }
            if not downloaded:
                logger.info(
                    "No downloaded records match target_keys (%d requested) — nothing to ingest.",
                    len(target_set),
                )
                pipeline_status.update_progress(detail="No matching downloaded papers to ingest")
                return {"processed": 0, "skipped": 0, "inserted": 0, "failed": []}

        if force:
            logger.info("--force: re-processing all PDFs regardless of ingestion status.")

        pdfs = _pdfs_from_manifest(downloaded)

        # Ingest abstract-only tier fallbacks only when any abstract-only records exist
        abstract_candidates = [
            (key, record)
            for key, record in downloaded.items()
            if isinstance(record, dict)
            and record.get("evidence_tier") == "abstract_only"
            and record.get("abstract")
        ]

        abstract_corpus = []
        abstract_keys = []
        if abstract_candidates:
            from research_assistant.shared import manifest
            from research_assistant.shared.ingestion import _ingest_lock, upsert_corpus, last_summary_run
            from research_assistant.shared.store_dedupe import title_key

            with _ingest_lock():
                titles_map = {}
                try:
                    from research_assistant.config import PAPER_INDEX_PATH
                    from research_assistant.shared.db import open_store, COLLECTION_NAME
                    from research_assistant.shared.paper_index import PaperIndex
                    from research_assistant.shared.store_dedupe import ingested_titles
                    col = open_store().get_collection(name=COLLECTION_NAME)
                    idx = PaperIndex.load(PAPER_INDEX_PATH)
                    ingested_set = set(manifest.load().keys())
                    titles_map = ingested_titles(col, idx, ingested_set)
                except Exception as exc:
                    logger.warning("Could not build ingested titles map for abstract deduplication: %s", exc)
                    titles_map = {}

                aliases_to_add = []
                canonical_updates: dict[str, str] = {}
                for key, record in abstract_candidates:
                    doc_key = record.get("key") or key
                    tk = title_key(record.get("title"))
                    if tk and tk in titles_map and titles_map[tk] != doc_key:
                        keeper_doc = titles_map[tk]
                        logger.info("Skipping abstract-only %s: same paper as %s", doc_key, keeper_doc)
                        if record.get("canonical_document") != keeper_doc:
                            record["canonical_document"] = keeper_doc
                            canonical_updates[key] = keeper_doc
                        aliases_to_add.append((doc_key, keeper_doc))
                        continue
                    if not force and manifest.contains(doc_key):
                        continue
                    if tk:
                        titles_map[tk] = doc_key
                    label = record.get("title") or record.get("raw_reference") or key
                    abstract_corpus.append({
                        "document": doc_key,
                        "citation": label,
                        "page": 1,
                        "type": "text_chunk",
                        "content": record["abstract"],
                        "embed_text": f"Title: {label}\nAbstract: {record['abstract']}",
                        "meta": {
                            "stored_form": "abstract_only",
                            "tier": "abstract_only",
                            "section": "abstract",
                            "seq": 0,
                            "is_retracted": bool(record.get("is_retracted", False)),
                            "citation_count": record.get("citation_count"),
                        },
                    })
                    # summary_source ensures abstract papers are indexed in physics_summaries_v3 for Stage-1 retrieval
                    abstract_corpus.append({
                        "document": doc_key,
                        "citation": label,
                        "page": 1,
                        "type": "summary_source",
                        "content": f"Title: {label}\nAbstract: {record['abstract']}",
                        "meta": {
                            "stored_form": "abstract_only",
                            "tier": "abstract_only",
                        },
                    })
                    abstract_keys.append(doc_key)

                if aliases_to_add:
                    try:
                        from research_assistant.config import PAPER_INDEX_PATH
                        from research_assistant.shared.paper_index import edit as edit_paper_index
                        with edit_paper_index(PAPER_INDEX_PATH) as idx_edit:
                            for al, kp in aliases_to_add:
                                idx_edit.add_alias(al, kp)
                    except Exception as exc:
                        logger.debug("Could not persist abstract->fulltext aliases: %s", exc)

                if canonical_updates:
                    try:
                        from research_assistant.shared.atomic import atomic_write_json
                        with download_manifests_lock():
                            latest_dl = {}
                            if os.path.exists(DOWNLOADED_JSON_PATH):
                                with open(DOWNLOADED_JSON_PATH, "r", encoding="utf-8") as fh:
                                    loaded_dl = json.load(fh)
                                    if isinstance(loaded_dl, dict):
                                        latest_dl = loaded_dl
                            changed = False
                            for m_key, keeper_doc in canonical_updates.items():
                                rec = latest_dl.get(m_key)
                                if (
                                    isinstance(rec, dict)
                                    and rec.get("evidence_tier") != "full_text"
                                    and rec.get("canonical_document") != keeper_doc
                                ):
                                    rec["canonical_document"] = keeper_doc
                                    changed = True
                            if changed:
                                atomic_write_json(DOWNLOADED_JSON_PATH, latest_dl, ensure_ascii=False)
                    except Exception as exc:
                        logger.debug("Could not persist canonical_document on downloaded.json: %s", exc)

                if abstract_corpus and not pipeline_status.is_cancel_requested():
                    abs_cnt_str = pipeline_status.pluralize(len(abstract_keys), "abstract-only reference")
                    logger.info("Ingesting %d abstract-only paper(s)...", len(abstract_keys))
                    pipeline_status.update_progress(
                        item_current=0,
                        item_total=len(abstract_keys),
                        item_unit="abstracts",
                        current_item_name="",
                        substage="Indexing abstract-only references",
                        detail=f"Indexing {abs_cnt_str} (full-text PDFs were paywalled)…",
                    )
                    pipeline_status.add_event(
                        f"📄 Indexing {abs_cnt_str} (full-text PDFs were paywalled)…"
                    )
                    last_summary_run.update(attempted=0, made=0, failed=0, error="", failed_docs=[])
                    upsert_corpus(abstract_corpus)
                    failed_summary_docs = set(last_summary_run.get("failed_docs", []))
                    marked_abstracts = [k for k in abstract_keys if k not in failed_summary_docs]
                    if marked_abstracts:
                        manifest.add_many(marked_abstracts)

        if pipeline_status.is_cancel_requested():
            logger.info("Ingestion cancelled by user via UI.")
            return {"processed": len(abstract_keys), "skipped": 0, "inserted": len(abstract_corpus), "failed": []}

        if not pdfs:
            if abstract_corpus:
                logger.info("Ingested %d abstract-only paper(s) (no PDF files to ingest).", len(abstract_keys))
                pipeline_status.complete_workflow_step(
                    "ingest_refs",
                    summary=f"{pipeline_status.pluralize(len(abstract_keys), 'abstract')} indexed",
                )
                return {"processed": len(abstract_keys), "skipped": 0, "inserted": len(abstract_corpus), "failed": []}
            logger.info("No usable PDF paths in the download manifest — nothing to ingest.")
            pipeline_status.update_progress(detail="No new reference PDFs to index")
            pipeline_status.complete_workflow_step("ingest_refs", summary="No new PDFs to index")
            return

        result = ingest_pdfs(pdfs, workers=workers, skip_ingested=not force)
        proc_n = int((result or {}).get("processed", 0) or 0)
        skip_n = int((result or {}).get("skipped", 0) or 0)
        summary_bits = []
        if proc_n:
            summary_bits.append(f"{pipeline_status.pluralize(proc_n, 'new paper')} indexed")
        if abstract_keys:
            summary_bits.append(f"{pipeline_status.pluralize(len(abstract_keys), 'abstract')}")
        if skip_n:
            summary_bits.append(f"{skip_n} already in library")
        pipeline_status.complete_workflow_step(
            "ingest_refs",
            summary=", ".join(summary_bits) if summary_bits else "References ready",
        )

        logger.info(
            "Done. Processed %d, skipped %d, inserted %d chunk(s), %d unreadable.",
            result["processed"], result["skipped"], result["inserted"], len(result["failed"]),
        )
        summ = result.get("summaries") or {}
        if summ.get("failed"):
            logger.warning(
                "%d of %d paper summaries failed (%s); those papers will not be found by topic search.",
                summ["failed"], summ.get("attempted", summ["failed"]), summ.get("error"),
            )
        return result



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agent 3 — Ingestor with parallelization")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers. Use 1 to disable parallelization, 2+ for multiprocessing.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-processing of all PDFs, even if already ingested.",
    )
    args = parser.parse_args()

    multiprocessing.set_start_method("spawn", force=True)
    pipeline_status.clear_cancel_request()
    run_ingestor(workers=args.workers, force=args.force)
