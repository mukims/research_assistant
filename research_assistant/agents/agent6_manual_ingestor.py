"""
Agent 6 — Manual PDF Ingestor (agent6_manual_ingestor.py)

Monitors the `pulled_pdfs/` directory (or scans an arbitrary folder/file) for
manually supplied documents. When new files are detected, it processes them
through the shared Universal Extractor / Docling multimodal ingestion pipeline
(layout-aware chunking, figure cropping, optional EasyOCR / Vision LLM OCR, and
LanceDB + embedded Tantivy FTS indexing) without requiring an entry in
`downloaded.json`.

This is the companion to Agent 3 for cases where Agent 2 could not automatically
find and download a paper (e.g., paywalled papers that you have downloaded manually).

Usage (standalone):
    python agent6_manual_ingestor.py                 # watch pulled_pdfs/ continuously
    python agent6_manual_ingestor.py --once <file>   # ingest a single PDF directly

The script can also be imported and called programmatically:
    from research_assistant.agents.agent6_manual_ingestor import ingest_manual_pdf
    ingest_manual_pdf("pulled_pdfs/mypaper.pdf", citation_string="Smith et al. 2024")
"""

import os
import sys
import time
import threading
import argparse

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
except ImportError:
    Observer = None

    class FileSystemEventHandler:  # type: ignore[no-redef]
        """Fallback base class when watchdog is not installed (watch mode unavailable)."""

from research_assistant.config import PULLED_PDFS_DIR, MANUAL_COOLDOWN_SECONDS
from research_assistant.shared.fetch import is_saved_pdf
from research_assistant.shared.log import get_logger
from research_assistant.shared.ingestion import ingest_pdfs

logger = get_logger("agent6")


# ─── Core Ingestion Logic ──────────────────────────────────────────────────────


def ingest_manual_pdf(
    pdf_path: str,
    citation_string: str | None = None,
    workers: int = 1,
    force: bool = False,
    enable_ocr: bool | None = None,
    ocr_engine: str | None = None,
):
    """
    Ingest a single manually placed PDF into the vector database.

    Delegates to the shared ingestion path, so a PDF dropped here is subject to
    the same already-ingested check and manifest bookkeeping as one that arrives
    via Agent 3 — re-dropping a paper no longer re-parses it unless *force* is True.
    """
    if citation_string is None:
        from research_assistant.agents.agent3_ingestor import resolve_labels_for_pdfs

        labels = resolve_labels_for_pdfs([pdf_path])
        citation_string = labels.get(pdf_path) or os.path.splitext(os.path.basename(pdf_path))[0]

    logger.info("Ingesting %s (citation label: '%s')", pdf_path, citation_string)
    kwargs = {"skip_ingested": not force}
    if enable_ocr is not None:
        kwargs["enable_ocr"] = enable_ocr
    if ocr_engine is not None:
        kwargs["ocr_engine"] = ocr_engine
    return ingest_pdfs({pdf_path: citation_string}, workers=workers, **kwargs)


def ingest_directory(
    folder_path: str,
    workers: int = 1,
    force: bool = False,
    recursive: bool = True,
    enable_ocr: bool | None = None,
    ocr_engine: str | None = None,
) -> dict:
    """Ingest all PDF files found within a local directory into ChromaDB.

    Scans the folder, stages valid PDFs, and runs batch ingestion with the
    shared check/mark bookkeeping.
    """
    from research_assistant.shared.batch_uploader import scan_and_stage_directory

    staged = scan_and_stage_directory(folder_path, recursive=recursive)
    if not staged:
        logger.info("No valid PDFs found to ingest in %s", folder_path)
        return {"processed": 0, "skipped": 0, "inserted": 0, "failed": []}

    candidates = {p["path"]: p.get("title") or os.path.basename(p["path"]) for p in staged}
    logger.info("Batch ingesting %d paper(s) from %s...", len(candidates), folder_path)
    kwargs = {}
    if enable_ocr is not None:
        kwargs["enable_ocr"] = enable_ocr
    if ocr_engine is not None:
        kwargs["ocr_engine"] = ocr_engine
    return ingest_pdfs(candidates, workers=workers, skip_ingested=not force, **kwargs)


# ─── Watchdog Handler ─────────────────────────────────────────────────────────


class ManualPDFHandler(FileSystemEventHandler):
    """Debounced, serialized watchdog handler for the pulled_pdfs/ directory."""

    def __init__(self):
        self._timers: dict[str, threading.Timer] = {}
        self._lock = threading.Lock()
        self._ingest_lock = threading.Lock()

    def on_created(self, event):
        self._schedule(event)

    def on_moved(self, event):
        # Handles files moved/renamed into the directory
        self._schedule(event, use_dest=True)

    def _schedule(self, event, use_dest=False):
        path = getattr(event, "dest_path", None) if use_dest else event.src_path
        if not path or event.is_directory or not path.lower().endswith(".pdf"):
            return
        with self._lock:
            if path in self._timers:
                self._timers[path].cancel()
            timer = threading.Timer(MANUAL_COOLDOWN_SECONDS, self._process, args=[path])
            timer.daemon = True
            self._timers[path] = timer
            timer.start()
            logger.info(
                "PDF detected: %s — processing in %ds…",
                os.path.basename(path),
                MANUAL_COOLDOWN_SECONDS,
            )

    def _process(self, path):
        with self._lock:
            self._timers.pop(path, None)
        if not is_saved_pdf(path):
            logger.warning("Skipping %s — file missing or not a valid PDF.", os.path.basename(path))
            return
        with self._ingest_lock:
            try:
                ingest_manual_pdf(path)
            except Exception as exc:
                logger.exception("Manual PDF ingestion failed for %s: %s", os.path.basename(path), exc)


# ─── Entrypoint ───────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Agent 6 — Manual PDF Ingestor. Watches pulled_pdfs/ for new files."
    )
    parser.add_argument(
        "--once",
        metavar="PDF_PATH",
        help="Ingest a single PDF immediately instead of watching the directory.",
    )
    parser.add_argument(
        "--dir",
        metavar="FOLDER_PATH",
        help="Scan and batch ingest all PDFs within a folder.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes for parallel PDF parsing (default: 1).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-ingesting papers even if already recorded as ingested.",
    )
    parser.add_argument(
        "--citation",
        metavar="CITATION_STRING",
        default=None,
        help="Optional citation label for --once mode. Defaults to the PDF filename.",
    )
    parser.add_argument(
        "--ocr",
        dest="ocr",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable OCR extraction for scanned papers & notes without digital text.",
    )
    parser.add_argument(
        "--ocr-engine",
        choices=["easyocr", "vlm"],
        default=None,
        help="OCR engine: 'easyocr' (local GPU/CPU) or 'vlm' (vision model for handwritten notes).",
    )
    args = parser.parse_args()

    if args.dir:
        ingest_directory(
            args.dir,
            workers=args.workers,
            force=args.force,
            enable_ocr=args.ocr,
            ocr_engine=args.ocr_engine,
        )
        return

    if args.once:
        ingest_manual_pdf(
            args.once,
            citation_string=args.citation,
            workers=args.workers,
            force=args.force,
            enable_ocr=args.ocr,
            ocr_engine=args.ocr_engine,
        )
        return

    if Observer is None:
        logger.error("'watchdog' is not installed — watch mode is unavailable. Install watchdog or use --once / --dir.")
        sys.exit(1)

    os.makedirs(PULLED_PDFS_DIR, exist_ok=True)
    handler = ManualPDFHandler()
    observer = Observer()
    observer.schedule(handler, path=PULLED_PDFS_DIR, recursive=False)
    observer.start()

    logger.info("Watching '%s/' for manually placed PDFs…", PULLED_PDFS_DIR)
    logger.info("Drop any PDF into the folder to auto-ingest it into ChromaDB.")
    logger.info("Press Ctrl+C to stop.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Stopping watcher…")
        with handler._lock:
            for t in handler._timers.values():
                t.cancel()
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()
