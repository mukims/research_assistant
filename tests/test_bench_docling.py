"""Pure-function unit tests for scripts/bench_docling.py (no Docling required)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import fitz
import pytest

from scripts import bench_docling


def _make_pdf(path: Path, pages: int, chars_per_page: int = 600) -> Path:
    doc = fitz.open()
    line = "Quantum transport in mesoscopic conductors."
    lines_needed = max(1, (chars_per_page // (len(line) + 1)) + 1)
    body = ("\n".join([line] * lines_needed))[:chars_per_page]
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((50, 72), f"Page {i + 1}\n{body}")
    doc.save(str(path))
    doc.close()
    return path


def test_pick_pdfs_is_deterministic_and_filters_page_range_and_min_chars(tmp_path):
    too_short = _make_pdf(tmp_path / "short.pdf", pages=3, chars_per_page=1500)
    too_long = _make_pdf(tmp_path / "long.pdf", pages=45, chars_per_page=500)
    scan_like = _make_pdf(tmp_path / "scan.pdf", pages=10, chars_per_page=20)
    valid_a = _make_pdf(tmp_path / "valid_a.pdf", pages=8, chars_per_page=600)
    valid_b = _make_pdf(tmp_path / "valid_b.pdf", pages=12, chars_per_page=600)
    valid_c = _make_pdf(tmp_path / "valid_c.pdf", pages=15, chars_per_page=600)

    all_paths = [too_short, valid_c, too_long, valid_a, scan_like, valid_b]
    picked_1 = bench_docling.pick_pdfs(all_paths, n=2, page_range=(6, 40), min_chars=3000)
    picked_2 = bench_docling.pick_pdfs(
        list(reversed(all_paths)), n=2, page_range=(6, 40), min_chars=3000
    )

    expected_order = sorted(
        [valid_a, valid_b, valid_c],
        key=lambda p: hashlib.sha1(str(p).encode("utf-8")).hexdigest(),
    )[:2]
    assert picked_1 == expected_order
    assert picked_2 == expected_order


def test_summarize_computes_rates_and_counts():
    rows = [
        {"pages": 10, "seconds": 4.0, "rss_gb": 1.8, "ok": True},
        {"pages": 20, "seconds": 6.0, "rss_gb": 2.4, "ok": True},
        {"pages": 0, "seconds": 0.5, "rss_gb": 2.1, "ok": False},
    ]
    summary = bench_docling.summarize(rows, threads=6, batch=1)
    assert set(summary.keys()) >= {
        "threads",
        "batch",
        "papers",
        "pages",
        "extract_s",
        "s_per_paper",
        "pages_per_s",
        "peak_rss_gb",
        "errors",
    }
    assert summary["threads"] == 6
    assert summary["batch"] == 1
    assert summary["papers"] == 2
    assert summary["pages"] == 30
    assert summary["errors"] == 1
    assert summary["extract_s"] == pytest.approx(10.0)
    assert summary["s_per_paper"] == pytest.approx(5.0)
    assert summary["pages_per_s"] == pytest.approx(3.0)
    assert summary["peak_rss_gb"] == pytest.approx(2.4)


def test_child_env_isolates_data_dir_and_sets_docling_knobs(tmp_path):
    env = bench_docling.child_env(threads=6, batch=1, out=tmp_path)
    assert env["CITATION_DOCLING_NUM_THREADS"] == "6"
    assert env["CITATION_DOCLING_BATCH_SIZE"] == "1"
    assert env["DOCLING_DISABLE_OCR"] == "1"
    data_dir = Path(env["CITATION_DATA_DIR"]).resolve()
    assert str(data_dir).startswith(str(tmp_path.resolve()))
