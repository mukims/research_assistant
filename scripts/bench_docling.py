#!/usr/bin/env python3
"""Benchmark Docling digital PDF conversion throughput across thread counts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]


def _rss_gb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(usage / (1024**3), 3)
    return round(usage / (1024 * 1024), 3)


def _inspect_pdf(path: str | Path) -> tuple[int, int]:
    import fitz

    doc = fitz.open(str(path))
    try:
        pages = len(doc)
        chars = sum(len(doc[i].get_text("text") or "") for i in range(pages))
        return pages, chars
    finally:
        doc.close()


def pick_pdfs(
    paths: Sequence[str | Path],
    n: int,
    page_range: tuple[int, int] = (6, 40),
    min_chars: int = 3000,
) -> list[Any]:
    """Deterministically pick up to *n* digital PDFs within *page_range* and >= *min_chars*."""
    min_p, max_p = page_range
    ordered = sorted(
        paths,
        key=lambda p: hashlib.sha1(str(p).encode("utf-8")).hexdigest(),
    )
    chosen: list[Any] = []
    for p in ordered:
        if len(chosen) >= n:
            break
        try:
            pages, chars = _inspect_pdf(p)
        except Exception:
            continue
        if min_p <= pages <= max_p and chars >= min_chars:
            chosen.append(p)
    return chosen


def summarize(rows: Sequence[dict[str, Any]], threads: int, batch: int) -> dict[str, Any]:
    """Aggregate per-PDF benchmark rows into a summary dictionary."""
    ok_rows = [r for r in rows if r.get("ok", True)]
    errors = sum(0 if r.get("ok", True) else 1 for r in rows)
    papers = len(ok_rows)
    pages = sum(int(r.get("pages", 0)) for r in ok_rows)
    extract_s = round(sum(float(r.get("seconds", 0.0)) for r in ok_rows), 3)
    s_per_paper = round(extract_s / papers, 3) if papers > 0 else 0.0
    pages_per_s = round(pages / extract_s, 3) if extract_s > 0 else 0.0
    peak_rss_gb = round(max((float(r.get("rss_gb", 0.0)) for r in rows), default=0.0), 3)
    return {
        "threads": int(threads),
        "batch": int(batch),
        "papers": papers,
        "pages": pages,
        "extract_s": extract_s,
        "s_per_paper": s_per_paper,
        "pages_per_s": pages_per_s,
        "peak_rss_gb": peak_rss_gb,
        "errors": errors,
    }


def child_env(threads: int, batch: int, out: str | Path) -> dict[str, str]:
    """Build isolated child environment so benchmark runs never touch real data/."""
    out_path = Path(out).resolve()
    data_dir = out_path / f"data_t{threads}_b{batch}"
    env = dict(os.environ)
    py_path = env.get("PYTHONPATH", "")
    root_str = str(REPO_ROOT)
    env["PYTHONPATH"] = f"{root_str}{os.pathsep}{py_path}" if py_path else root_str
    env["CITATION_DOCLING_NUM_THREADS"] = str(int(threads))
    env["CITATION_DOCLING_BATCH_SIZE"] = str(int(batch))
    env["DOCLING_DISABLE_OCR"] = "1"
    env["CITATION_ENABLE_OCR"] = "0"
    env["CITATION_DATA_DIR"] = str(data_dir)
    env["CITATION_DISABLE_DOTENV"] = "1"
    env["CITATION_LOG_FILE"] = "0"
    return env


def _run_child(manifest_path: Path, threads: int, batch: int) -> int:
    from research_assistant.shared.docling_extract import extract_docling

    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for entry in items:
        pdf_path = entry["path"]
        pages = int(entry["pages"])
        t0 = time.perf_counter()
        try:
            extract_docling(pdf_path, enable_ocr=False, use_cache=False)
            elapsed = time.perf_counter() - t0
            rows.append(
                {
                    "path": pdf_path,
                    "pages": pages,
                    "seconds": elapsed,
                    "rss_gb": _rss_gb(),
                    "ok": True,
                }
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            rows.append(
                {
                    "path": pdf_path,
                    "pages": 0,
                    "seconds": elapsed,
                    "rss_gb": _rss_gb(),
                    "ok": False,
                    "error": str(exc)[:200],
                }
            )
    summary = summarize(rows, threads=threads, batch=batch)
    print(f"SUMMARY {json.dumps(summary)}", flush=True)
    return 0


def _discover_candidate_pdfs(pdf_dir: str | None) -> list[Path]:
    if pdf_dir:
        base = Path(pdf_dir)
        return sorted(base.rglob("*.pdf")) if base.is_dir() else []
    data_root = Path(os.environ.get("CITATION_DATA_DIR") or (REPO_ROOT / "data"))
    found: list[Path] = []
    for sub in ("pulled_pdfs", "raw"):
        d = data_root / sub
        if d.is_dir():
            found.extend(sorted(d.rglob("*.pdf")))
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", default="2,4,6", help="Comma-separated thread counts (default: 2,4,6)")
    parser.add_argument("--batch", type=int, default=1, help="Docling batch size (default: 1)")
    parser.add_argument("--pdfs", type=int, default=5, help="Number of PDFs to benchmark (default: 5)")
    parser.add_argument("--pdf-dir", default=None, help="Directory of PDFs (default: data/pulled_pdfs + data/raw)")
    parser.add_argument("--out", default=None, help="Scratch output directory (default: temporary directory)")
    parser.add_argument("--_child-manifest", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_child-threads", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args._child_manifest:
        return _run_child(Path(args._child_manifest), int(args._child_threads or 2), args.batch)

    thread_list = [int(x.strip()) for x in args.threads.split(",") if x.strip()]
    candidates = _discover_candidate_pdfs(args.pdf_dir)
    selected = pick_pdfs(candidates, n=args.pdfs)
    if not selected:
        print("ERROR: No eligible digital PDFs found to benchmark.", file=sys.stderr)
        return 1

    manifest_items = [{"path": str(Path(p).resolve()), "pages": _inspect_pdf(p)[0]} for p in selected]

    auto_tmp = args.out is None
    out_dir = Path(tempfile.mkdtemp(prefix="bench_docling_")) if auto_tmp else Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest_items), encoding="utf-8")
        for t in thread_list:
            env = child_env(threads=t, batch=args.batch, out=out_dir)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--_child-manifest",
                    str(manifest_path),
                    "--_child-threads",
                    str(t),
                    "--batch",
                    str(args.batch),
                ],
                env=env,
                check=False,
            )
            if proc.returncode != 0:
                return proc.returncode
        return 0
    finally:
        if auto_tmp:
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
