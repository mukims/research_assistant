#!/usr/bin/env python3
"""Embedding-preserving LanceDB v5 corpus backfill, deduplication & legacy v3 cleanup.

Upgrades an existing ``physics_papers_v5`` LanceDB store in place WITHOUT re-running
slow CPU embeddings:
  1. Propagates hierarchical parent section kinds (``methods``, ``results``, ``discussion``,
     ``introduction``, ``background``, ``conclusion``) across ``section == 'other'`` chunks
     using ``SectionHierarchyTracker`` over each document's ordered headings, updating both
     the top-level ``section`` column and ``metadata_json`` (``section`` + ``discourse_role``).
  2. Hydrates any missing ``vlm_readout`` fields on ``caption`` rows from ``figure_vlm_cache/``.
  3. Optionally consolidates duplicate paper groups via ``shared.store_dedupe`` (``--dedupe``),
     rebuilding ``ingested_v5.json`` and refreshing ``dedupe_report.json``.
  4. Optionally drops obsolete legacy ``physics_papers_v3`` / ``physics_summaries_v3`` tables
     (``--drop-legacy-v3``) and compacts LanceDB MVCC fragments + refreshes Tantivy FTS indexes.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from research_assistant import config
from research_assistant.shared import db, dedupe_sweep, ingestion, manifest
from research_assistant.shared.chunking import Chunk, _cross_link_chunks
from research_assistant.shared.extract import SectionHierarchyTracker
from research_assistant.shared.lance_store import (
    LanceTableAdapter,
    get_lance_connection,
    list_table_names,
)
from research_assistant.shared.log import get_logger
from research_assistant.shared.paper_index import PaperIndex
from research_assistant.shared.search import resolve_chunk_vlm_readout
from research_assistant.shared.store_dedupe import apply_cleanup, plan_cleanup, scan_store
from research_assistant.shared.universal_schema import infer_discourse_role

logger = get_logger("backfill_v5_hygiene")


def _compact_lance_table(table) -> None:
    """Compact fragments and prune zero-day old MVCC versions on *table*."""
    try:
        if hasattr(table, "optimize"):
            table.optimize(cleanup_older_than=timedelta(seconds=0))
            return
        if hasattr(table, "compact_files"):
            table.compact_files()
        if hasattr(table, "cleanup_old_versions"):
            try:
                table.cleanup_old_versions(older_than=timedelta(seconds=0), delete_unverified=True)
            except TypeError:
                table.cleanup_old_versions(older_than=timedelta(seconds=0))
    except Exception as exc:
        logger.warning("Compaction warning on %s: %s", getattr(table, "name", "table"), exc)


def backfill_v5_sections_and_vlm(
    lancedb_path: str | None = None,
    table_name: str | None = None,
    *,
    apply: bool = False,
) -> dict[str, Any]:
    """Scan *table_name* and upgrade ``section == 'other'`` + missing ``vlm_readout`` preserving vectors."""
    import pyarrow as pa

    t0 = time.perf_counter()
    target_path = lancedb_path or config.LANCEDB_PATH
    target_table = table_name or config.COLLECTION_NAME
    conn = get_lance_connection(target_path)
    names = list_table_names(conn)
    if target_table not in names:
        raise KeyError(f"Table {target_table!r} not found in {target_path} (tables: {names})")

    tbl = conn.open_table(target_table)
    orig_schema = tbl.schema
    arrow_tbl = tbl.to_arrow()
    n_rows = arrow_tbl.num_rows

    docs_col = arrow_tbl["document"].to_pylist()
    sfs_col = arrow_tbl["stored_form"].to_pylist()
    secs_col = arrow_tbl["section"].to_pylist()
    seqs_col = arrow_tbl["seq"].to_pylist()
    pfirst_col = arrow_tbl["page_first"].to_pylist()
    plast_col = arrow_tbl["page_last"].to_pylist()
    texts_col = arrow_tbl["text"].to_pylist()
    metas_raw = arrow_tbl["metadata_json"].to_pylist()

    parsed_metas: list[dict[str, Any]] = []
    for raw_m in metas_raw:
        if raw_m:
            try:
                obj = json.loads(raw_m)
                parsed_metas.append(obj if isinstance(obj, dict) else {})
            except Exception:
                parsed_metas.append({})
        else:
            parsed_metas.append({})

    before_sections = Counter(secs_col)
    doc_text_rows: dict[str, list[tuple[int, int]]] = defaultdict(list)
    doc_all_rows: dict[str, list[int]] = defaultdict(list)
    vlm_hydrated = 0
    meta_dirty_indices: set[int] = set()

    for idx in range(n_rows):
        sf = sfs_col[idx] or "text_chunk"
        doc_key = str(docs_col[idx] or "")
        doc_all_rows[doc_key].append(idx)
        if sf == "text_chunk":
            seq_v = seqs_col[idx] if isinstance(seqs_col[idx], int) else idx
            doc_text_rows[doc_key].append((seq_v, idx))
        elif sf == "caption":
            m = parsed_metas[idx]
            if not m.get("vlm_readout") and (m.get("image_path") or m.get("image_sha256")):
                ro = resolve_chunk_vlm_readout(m)
                if ro:
                    m["vlm_readout"] = ro
                    meta_dirty_indices.add(idx)
                    vlm_hydrated += 1

    section_upgraded = 0
    upgraded_by_target: Counter[str] = Counter()

    for _doc, seq_idx_pairs in doc_text_rows.items():
        seq_idx_pairs.sort(key=lambda pair: (pair[0], pair[1]))
        tracker = SectionHierarchyTracker()
        last_heading: str | None = None
        last_resolved_kind = "other"

        for _seq_v, r_idx in seq_idx_pairs:
            m = parsed_metas[r_idx]
            cur_sec = str(secs_col[r_idx] or "other")
            raw_heading = str(m.get("section_raw") or "").strip()

            if raw_heading:
                if raw_heading != last_heading:
                    last_resolved_kind, _ = tracker.resolve(raw_heading)
                    last_heading = raw_heading
                cand_kind = last_resolved_kind
            else:
                # Continuation chunk under the same active heading
                cand_kind = last_resolved_kind if last_heading else cur_sec

            if cur_sec == "other" and cand_kind != "other":
                secs_col[r_idx] = cand_kind
                m["section"] = cand_kind
                m["discourse_role"] = infer_discourse_role(raw_heading, cand_kind)
                meta_dirty_indices.add(r_idx)
                section_upgraded += 1
                upgraded_by_target[cand_kind] += 1

    after_sections = Counter(secs_col)

    # Backfill bidirectional linked_seqs across prose <-> figures/tables/equations/footnotes
    sf_to_chunk_type = {
        "text_chunk": "text",
        "text": "text",
        "caption": "caption",
        "table": "caption",
        "formula": "formula",
        "footnote": "footnote",
    }
    linked_seqs_updated = 0
    for _doc, row_indices in doc_all_rows.items():
        if len(row_indices) < 2:
            continue
        synth_chunks: list[Chunk] = []
        idx_by_seq: dict[int, int] = {}
        for r_idx in row_indices:
            seq_v = seqs_col[r_idx] if isinstance(seqs_col[r_idx], int) else r_idx
            if seq_v in idx_by_seq:
                continue
            idx_by_seq[seq_v] = r_idx
            m = parsed_metas[r_idx]
            sf_raw = str(sfs_col[r_idx] or "text_chunk").strip().lower()
            ctype = sf_to_chunk_type.get(sf_raw, "text")
            pf = int(pfirst_col[r_idx]) if pfirst_col[r_idx] is not None else 0
            pl = int(plast_col[r_idx]) if plast_col[r_idx] is not None else pf
            synth_chunks.append(
                Chunk(
                    text=str(texts_col[r_idx] or ""),
                    type=ctype,
                    section=str(secs_col[r_idx] or "other"),
                    section_raw=str(m.get("section_raw") or ""),
                    page_first=pf,
                    page_last=pl,
                    seq=seq_v,
                    figure_id=str(m.get("figure_id") or ""),
                    figure_kind=str(m.get("figure_kind") or ("table" if sf_raw == "table" else "")),
                    figure_label=str(m.get("figure_label") or ""),
                    footnote_marker=str(m.get("footnote_marker") or ""),
                )
            )
        if len(synth_chunks) < 2:
            continue
        _cross_link_chunks(synth_chunks)
        for sc in synth_chunks:
            if not sc.linked_seqs:
                continue
            r_idx = idx_by_seq[sc.seq]
            m = parsed_metas[r_idx]
            existing_raw = str(m.get("linked_seqs") or "").strip()
            existing_toks = [t.strip() for t in existing_raw.split(",") if t.strip().isdigit()]
            new_toks = [t.strip() for t in sc.linked_seqs.split(",") if t.strip().isdigit()]
            merged_toks: list[str] = []
            for tok in existing_toks + new_toks:
                if tok not in merged_toks and tok != str(sc.seq):
                    merged_toks.append(tok)
                if len(merged_toks) >= 6:
                    break
            merged_csv = ",".join(merged_toks)
            if merged_csv and merged_csv != existing_raw:
                m["linked_seqs"] = merged_csv
                meta_dirty_indices.add(r_idx)
                linked_seqs_updated += 1

    has_changes = bool(section_upgraded > 0 or vlm_hydrated > 0 or linked_seqs_updated > 0)
    if apply and has_changes:
        new_metas_raw = list(metas_raw)
        for r_idx in meta_dirty_indices:
            new_metas_raw[r_idx] = json.dumps(parsed_metas[r_idx], ensure_ascii=False)

        sec_idx = orig_schema.get_field_index("section")
        meta_idx = orig_schema.get_field_index("metadata_json")
        updated_tbl = arrow_tbl.set_column(
            sec_idx,
            orig_schema.field(sec_idx),
            pa.array(secs_col, type=orig_schema.field(sec_idx).type),
        ).set_column(
            meta_idx,
            orig_schema.field(meta_idx),
            pa.array(new_metas_raw, type=orig_schema.field(meta_idx).type),
        )
        # Preserve original table schema metadata (embedder & embedder_build)
        updated_tbl = updated_tbl.cast(orig_schema)

        overwritten = conn.create_table(target_table, data=updated_tbl, schema=orig_schema, mode="overwrite")
        adapter = LanceTableAdapter(overwritten, is_summary=False)
        adapter.create_fts_index("text", replace=True)
        _compact_lance_table(overwritten)
        db.clear_search_cache()

    return {
        "table": target_table,
        "rows": n_rows,
        "applied": bool(apply and has_changes),
        "section_upgraded": section_upgraded,
        "upgraded_by_target": dict(upgraded_by_target),
        "vlm_hydrated": vlm_hydrated,
        "linked_seqs_updated": linked_seqs_updated,
        "other_before": int(before_sections.get("other", 0)),
        "other_after": int(after_sections.get("other", 0)),
        "sections_after": dict(after_sections),
        "duration_seconds": round(time.perf_counter() - t0, 2),
    }


def consolidate_store_duplicates(apply: bool = False) -> dict[str, Any]:
    """Plan (and when *apply* is True, execute) duplicate paper cleanup across v5 tables and PaperIndex."""
    store = db.open_store()
    col = store.get_collection(name=config.COLLECTION_NAME)
    idx = PaperIndex.load(config.PAPER_INDEX_PATH)

    downloaded: dict[str, Any] = {}
    if os.path.isfile(config.DOWNLOADED_JSON_PATH):
        try:
            with open(config.DOWNLOADED_JSON_PATH, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                downloaded = loaded
        except Exception as exc:
            logger.warning("Could not read downloaded.json: %s", exc)

    docs = scan_store(col, idx, downloaded)
    groups = plan_cleanup(docs)
    remove_docs = sum(len(g.remove) for g in groups)

    if not apply or not groups:
        return {
            "groups_found": len(groups),
            "remove_docs": remove_docs,
            "applied": False,
            "removed": [],
            "errors": [],
        }

    summaries_col = store.get_collection(name=config.SUMMARY_COLLECTION_NAME)
    quarantine_dir = os.path.join(config.DATA_DIR, "quarantine", "store_dedupe")
    res = apply_cleanup(groups, col, summaries_col, config.PAPER_INDEX_PATH, quarantine_dir)
    _compact_lance_table(col.table)
    _compact_lance_table(summaries_col.table)
    db.clear_search_cache()
    manifest_count = manifest.rebuild_from_collection()
    sweep_report = dedupe_sweep.run_sweep()
    return {
        "groups_found": len(groups),
        "remove_docs": remove_docs,
        "applied": True,
        "removed": res.get("removed", []),
        "errors": res.get("errors", []),
        "manifest_count": manifest_count,
        "remaining_duplicate_groups": len(sweep_report.get("groups", [])),
    }


def drop_legacy_v3_tables(lancedb_path: str | None = None, *, apply: bool = False) -> dict[str, Any]:
    """Drop obsolete ``physics_papers_v3`` and ``physics_summaries_v3`` tables when Index v5 is active."""
    if int(getattr(config, "INDEX_VERSION", 5)) < 5:
        raise RuntimeError("Refusing to drop v3 tables when CITATION_INDEX_VERSION < 5.")
    target_path = lancedb_path or config.LANCEDB_PATH
    conn = get_lance_connection(target_path)
    existing = set(list_table_names(conn))
    targets = [t for t in ("physics_papers_v3", "physics_summaries_v3") if t in existing]
    dropped: list[str] = []
    if apply:
        for t in targets:
            conn.drop_table(t)
            dropped.append(t)
    return {
        "found_legacy_tables": targets,
        "dropped": dropped,
        "applied": bool(apply and dropped),
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Embedding-preserving LanceDB v5 corpus backfill & hygiene.")
    p.add_argument("--apply", action="store_true", help="Write updates to LanceDB and manifests (default is dry-run).")
    p.add_argument("--dedupe", action="store_true", help="Also consolidate duplicate store groups.")
    p.add_argument("--drop-legacy-v3", action="store_true", help="Drop legacy physics_*_v3 LanceDB tables.")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.apply:
        with ingestion._ingest_lock():
            sec_res = backfill_v5_sections_and_vlm(apply=True)
            print("Section & VLM backfill:", json.dumps(sec_res, indent=2))
            if args.dedupe:
                dd_res = consolidate_store_duplicates(apply=True)
                print("Duplicate consolidation:", json.dumps(dd_res, indent=2))
            if args.drop_legacy_v3:
                v3_res = drop_legacy_v3_tables(apply=True)
                print("Legacy v3 table cleanup:", json.dumps(v3_res, indent=2))
    else:
        sec_res = backfill_v5_sections_and_vlm(apply=False)
        print("[DRY-RUN] Section & VLM backfill:", json.dumps(sec_res, indent=2))
        if args.dedupe:
            dd_res = consolidate_store_duplicates(apply=False)
            print("[DRY-RUN] Duplicate consolidation:", json.dumps(dd_res, indent=2))
        if args.drop_legacy_v3:
            v3_res = drop_legacy_v3_tables(apply=False)
            print("[DRY-RUN] Legacy v3 table cleanup:", json.dumps(v3_res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
