#!/usr/bin/env python3
"""Bulk Agentic Figure Extractor CLI (Live Parallel Workers or Gemini Batch API JSONL).

Supports two execution modes for bootstrapping the ~20,419 corpus figure crops into
``data/figure_vlm_cache/`` before or during the Index v5 rebuild:
  1. Live parallel workers (``--mode live --backend gemini --workers 8``)
  2. Gemini Batch API 50%-discount JSONL workflow:
     - ``--export-batch-jsonl data/figure_batch_requests.jsonl``
     - ``--import-batch-jsonl data/figure_batch_responses.jsonl [--zoom-followups]``
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import glob
import json
import os
import sys
import time
from typing import Any

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from research_assistant import config
from research_assistant.shared.db import open_store
from research_assistant.shared.figure_agent import (
    build_pass1_prompt,
    compute_image_sha256,
    extract_figure_readout,
    load_cached_figure_analysis,
    parse_figure_agent_json,
    save_cached_figure_analysis,
)
from research_assistant.shared.universal_schema import FigurePanelReadout, FigureVisualAnalysis


def collect_figure_manifest_from_store() -> dict[str, dict[str, Any]]:
    """Map image filename -> {image_path, caption, document, label} from existing LanceDB + data/images."""
    manifest: dict[str, dict[str, Any]] = {}
    images_dir = config.IMAGES_DIR
    try:
        client = open_store()
        table = client.get_collection(config.LANCE_TABLE_NAME)
        rows = table.table.search().where("stored_form = 'caption'").select(["document", "text", "metadata_json"]).limit(60000).to_list()
        for r in rows:
            meta = json.loads(r["metadata_json"]) if r.get("metadata_json") else {}
            img_name = meta.get("image_path") or ""
            if not img_name:
                continue
            full_path = img_name if os.path.isabs(img_name) else os.path.join(images_dir, img_name)
            if os.path.isfile(full_path):
                manifest[os.path.basename(full_path)] = {
                    "image_path": full_path,
                    "caption": r.get("text") or "",
                    "document": r.get("document") or "",
                    "label": meta.get("figure_label") or "",
                }
    except Exception:
        pass

    for path in sorted(glob.glob(os.path.join(images_dir, "*.png"))):
        bname = os.path.basename(path)
        if bname not in manifest:
            manifest[bname] = {
                "image_path": path,
                "caption": "",
                "document": "",
                "label": "",
            }
    return manifest


def export_batch_jsonl(manifest: dict[str, dict[str, Any]], out_path: str, limit: int | None = None) -> int:
    """Write uncached figure Pass-1 requests in Gemini Batch API GenerateContentRequest JSONL format."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    written = 0
    seen_shas: set[str] = set()
    items = list(manifest.values())
    if limit:
        items = items[:limit]

    with open(out_path, "w", encoding="utf-8") as out_fh:
        for entry in items:
            img_path = entry["image_path"]
            sha = compute_image_sha256(img_path)
            if sha in seen_shas or load_cached_figure_analysis(image_sha256=sha) is not None:
                continue
            seen_shas.add(sha)
            with open(img_path, "rb") as img_fh:
                b64 = base64.b64encode(img_fh.read()).decode("ascii")
            prompt = build_pass1_prompt(entry.get("caption", ""), [])
            req_line = {
                "key": f"{sha}::{os.path.basename(img_path)}",
                "request": {
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {"text": prompt},
                                {"inline_data": {"mime_type": "image/png", "data": b64}},
                            ],
                        }
                    ],
                    "generationConfig": {"temperature": 0.0},
                },
            }
            out_fh.write(json.dumps(req_line) + "\n")
            written += 1
    return written


def import_batch_jsonl(in_path: str, manifest: dict[str, dict[str, Any]], zoom_followups: bool = False, backend: str = "gemini") -> dict[str, int]:
    """Import completed Gemini Batch API output JSONL into ``data/figure_vlm_cache/``."""
    imported = 0
    needs_zoom: list[tuple[str, str]] = []

    with open(in_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = str(rec.get("key") or "")
            sha = key.split("::", 1)[0]
            bname = key.split("::", 1)[1] if "::" in key else ""
            resp = rec.get("response") or {}
            cands = resp.get("candidates") or []
            if not sha or not cands:
                continue
            parts = ((cands[0].get("content") or {}).get("parts")) or []
            raw_text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
            if not raw_text.strip():
                continue
            d1 = parse_figure_agent_json(raw_text)
            if not bool(d1.get("is_sufficient", True)) and zoom_followups and bname in manifest:
                needs_zoom.append((sha, bname))
                continue
            panels = [
                FigurePanelReadout(
                    panel_id=str(p.get("panel_id") or ""),
                    bbox_norm=None,
                    description=str(p.get("description") or ""),
                )
                for p in (d1.get("panels") or [])
                if isinstance(p, dict) and str(p.get("description") or "").strip()
            ]
            analysis = FigureVisualAnalysis(
                summary=str(d1.get("summary") or ""),
                figure_type=str(d1.get("figure_type") or "unknown"),
                axes_and_units=[str(x) for x in (d1.get("axes_and_units") or []) if x],
                key_findings=[str(x) for x in (d1.get("key_findings") or []) if x],
                panels=panels,
                zoomed=False,
                model="gemini:batch",
            )
            save_cached_figure_analysis(sha, analysis)
            imported += 1

    zoomed_count = 0
    if zoom_followups and needs_zoom:
        for _sha, bname in needs_zoom:
            entry = manifest[bname]
            res = extract_figure_readout(
                entry["image_path"],
                caption=entry.get("caption", ""),
                backend=backend,
                use_cache=False,
                allow_zoom=True,
            )
            if res is not None:
                zoomed_count += 1

    return {"imported": imported, "zoomed_followups": zoomed_count}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bulk Agentic VLM Figure Extractor for corpus migration.")
    ap.add_argument("--mode", choices=["live", "batch"], default="live")
    ap.add_argument("--backend", default="gemini", choices=["gemini", "ollama", "vertex"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--export-batch-jsonl", default=None, metavar="OUT_JSONL")
    ap.add_argument("--import-batch-jsonl", default=None, metavar="IN_JSONL")
    ap.add_argument("--zoom-followups", action="store_true")
    args = ap.parse_args(argv)

    manifest = collect_figure_manifest_from_store()
    print(f"Discovered {len(manifest)} figure crop(s) across corpus.")

    if args.export_batch_jsonl:
        n = export_batch_jsonl(manifest, args.export_batch_jsonl, limit=args.limit)
        print(f"Exported {n} uncached Pass-1 batch request(s) to {args.export_batch_jsonl}")
        return 0

    if args.import_batch_jsonl:
        stats = import_batch_jsonl(
            args.import_batch_jsonl,
            manifest,
            zoom_followups=args.zoom_followups,
            backend=args.backend,
        )
        print(f"Imported {stats['imported']} batch readout(s); zoomed follow-ups: {stats['zoomed_followups']}")
        return 0

    items = list(manifest.values())
    if args.limit:
        items = items[: args.limit]

    t0 = time.perf_counter()
    done = 0
    zoomed = 0
    errors = 0

    def _work(entry: dict[str, Any]) -> tuple[bool, bool]:
        res = extract_figure_readout(
            entry["image_path"],
            caption=entry.get("caption", ""),
            backend=args.backend,
            model=args.model,
            use_cache=True,
            allow_zoom=True,
        )
        return (res is not None, bool(res and res.zoomed))

    workers = 1 if args.backend == "ollama" else max(1, args.workers)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_work, it) for it in items]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                ok, z = fut.result()
                if ok:
                    done += 1
                    zoomed += int(z)
                else:
                    errors += 1
            except Exception as exc:
                errors += 1
                if errors <= 5:
                    print(f"  [warn] figure extraction error: {exc}")
            if idx % 100 == 0 or idx == len(items):
                elapsed = time.perf_counter() - t0
                print(f"  [{idx}/{len(items)}] ok={done} zoomed={zoomed} errors={errors} ({elapsed:.1f}s)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
