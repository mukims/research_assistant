"""Pure-function unit tests for scripts/bench_docling.py (no Docling required)."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import fitz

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


class TestBenchDocling(unittest.TestCase):
    def test_pick_pdfs_is_deterministic_and_filters_page_range_and_min_chars(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            too_short = _make_pdf(tmp_path / "short.pdf", pages=3, chars_per_page=1500)
            too_long = _make_pdf(tmp_path / "long.pdf", pages=45, chars_per_page=500)
            scan_like = _make_pdf(tmp_path / "scan.pdf", pages=10, chars_per_page=20)
            valid_a = _make_pdf(tmp_path / "valid_a.pdf", pages=8, chars_per_page=600)
            valid_b = _make_pdf(tmp_path / "valid_b.pdf", pages=12, chars_per_page=600)
            valid_c = _make_pdf(tmp_path / "valid_c.pdf", pages=15, chars_per_page=600)

            all_paths = [too_short, valid_c, too_long, valid_a, scan_like, valid_b]
            picked_1 = bench_docling.pick_pdfs(
                all_paths, n=2, page_range=(6, 40), min_chars=3000
            )
            picked_2 = bench_docling.pick_pdfs(
                list(reversed(all_paths)), n=2, page_range=(6, 40), min_chars=3000
            )

            expected_order = sorted(
                [valid_a, valid_b, valid_c],
                key=lambda p: hashlib.sha1(str(p).encode("utf-8")).hexdigest(),
            )[:2]
            self.assertEqual(picked_1, expected_order)
            self.assertEqual(picked_2, expected_order)

    def test_summarize_computes_rates_and_counts(self):
        rows = [
            {"pages": 10, "seconds": 4.0, "rss_gb": 1.8, "ok": True},
            {"pages": 20, "seconds": 6.0, "rss_gb": 2.4, "ok": True},
            {"pages": 0, "seconds": 0.5, "rss_gb": 2.1, "ok": False},
        ]
        summary = bench_docling.summarize(rows, threads=6, batch=1)
        self.assertTrue(
            {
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
            <= set(summary.keys())
        )
        self.assertEqual(summary["threads"], 6)
        self.assertEqual(summary["batch"], 1)
        self.assertEqual(summary["papers"], 2)
        self.assertEqual(summary["pages"], 30)
        self.assertEqual(summary["errors"], 1)
        self.assertAlmostEqual(summary["extract_s"], 10.0)
        self.assertAlmostEqual(summary["s_per_paper"], 5.0)
        self.assertAlmostEqual(summary["pages_per_s"], 3.0)
        self.assertAlmostEqual(summary["peak_rss_gb"], 2.4)

    def test_child_env_isolates_data_dir_and_sets_docling_knobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env = bench_docling.child_env(threads=6, batch=1, out=tmp_path)
            self.assertEqual(env["CITATION_DOCLING_NUM_THREADS"], "6")
            self.assertEqual(env["CITATION_DOCLING_BATCH_SIZE"], "1")
            self.assertEqual(env["DOCLING_DISABLE_OCR"], "1")
            data_dir = Path(env["CITATION_DATA_DIR"]).resolve()
            self.assertTrue(str(data_dir).startswith(str(tmp_path.resolve())))


if __name__ == "__main__":
    unittest.main()
