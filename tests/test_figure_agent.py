"""Hermetic unit tests for the Agentic Multi-Panel VLM Figure Extractor and Batch JSONL Runner."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from research_assistant import config
from research_assistant.shared.figure_agent import (
    compute_image_sha256,
    detect_whitespace_subpanels,
    extract_figure_readout,
    load_cached_figure_analysis,
    resolve_figure_vlm_target,
    save_cached_figure_analysis,
)
from research_assistant.shared.universal_schema import FigurePanelReadout, FigureVisualAnalysis
from scripts.extract_figures_batch import export_batch_jsonl, import_batch_jsonl


def _make_two_panel_figure(path: str) -> None:
    """Create a 400x240 synthetic figure with two dark plot panels separated by a pure white gutter."""
    arr = np.full((240, 400, 3), 255, dtype=np.uint8)
    # Panel (a) on left: x in [20, 175]
    arr[25:215, 20:175] = 60
    # Pure white vertical gutter in x in [176, 224]
    # Panel (b) on right: x in [225, 380]
    arr[25:215, 225:380] = 90
    Image.fromarray(arr).save(path, format="PNG")


class TestAgenticFigureExtractor(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = self.tmpdir.name
        self.cache_dir = os.path.join(self.root, "fig_cache")
        self.fig_path = os.path.join(self.root, "fig2.png")
        _make_two_panel_figure(self.fig_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_pass1_sufficient_skips_pass2_zoom_and_caches(self) -> None:
        calls: list[tuple[str, str]] = []

        def fake_vlm(prompt: str, img_file: str, backend: str, model: str) -> str:
            calls.append((prompt, img_file))
            return json.dumps({
                "figure_type": "line_plot",
                "summary": "Conductance G versus gate voltage V_g showing quantized plateaus.",
                "axes_and_units": ["x-axis: V_g (V)", "y-axis: G (2e^2/h)"],
                "key_findings": ["First plateau stabilizes at G = 1.0 (2e^2/h) for V_g = -1.4 V."],
                "panels": [],
                "is_sufficient": True,
                "subpanels_to_zoom": [],
            })

        res = extract_figure_readout(
            self.fig_path,
            caption="Figure 2: Quantized conductance plateau at 4.2 K.",
            citing_sentences=["As shown in Fig. 2, conductance reaches 2e^2/h."],
            cache_dir=self.cache_dir,
            vlm_call_fn=fake_vlm,
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(len(calls), 1)
        self.assertFalse(res.zoomed)
        self.assertIn("V_g = -1.4 V", res.format_readout())

        # Second call hits SHA-256 disk cache with zero VLM invocations
        res_cached = extract_figure_readout(
            self.fig_path,
            caption="Figure 2: Quantized conductance plateau at 4.2 K.",
            cache_dir=self.cache_dir,
            vlm_call_fn=lambda *a: (_ for _ in ()).throw(AssertionError("Cache miss!")),
        )
        self.assertIsNotNone(res_cached)
        assert res_cached is not None
        self.assertEqual(res_cached.summary, res.summary)

    def test_pass2_multipanel_zoom_crops_flagged_bboxes_and_merges_readouts(self) -> None:
        calls: list[str] = []

        def fake_vlm(prompt: str, img_file: str, backend: str, model: str) -> str:
            calls.append(img_file)
            if len(calls) == 1:
                return json.dumps({
                    "figure_type": "multi_panel",
                    "summary": "Two-panel comparison of critical temperature and specific heat.",
                    "axes_and_units": ["x-axis: Temperature T (K)"],
                    "key_findings": ["Overall superconducting transition near 42 K."],
                    "panels": [],
                    "is_sufficient": False,
                    "subpanels_to_zoom": [
                        {"panel_id": "a", "bbox_norm": [0.05, 0.02, 0.95, 0.46], "reason": "Small inset ticks"},
                        {"panel_id": "b", "bbox_norm": [0.05, 0.54, 0.95, 0.98], "reason": "Dense legend"},
                    ],
                })
            if "[a]" in prompt:
                return json.dumps({
                    "panel_id": "a",
                    "axes_and_units": ["y-axis: Resistivity rho (mOhm cm)"],
                    "description": "Zero-resistance onset occurs sharply at T_c = 42.5 K.",
                })
            return json.dumps({
                "panel_id": "b",
                "axes_and_units": ["y-axis: Delta C / T (mJ mol^-1 K^-2)"],
                "description": "Specific-heat jump peaks at 68 mJ mol^-1 K^-2 at 42.5 K.",
            })

        res = extract_figure_readout(
            self.fig_path,
            caption="Fig. 3: (a) Resistivity and (b) specific heat anomaly.",
            use_cache=False,
            cache_dir=self.cache_dir,
            vlm_call_fn=fake_vlm,
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(len(calls), 3)
        self.assertTrue(res.zoomed)
        self.assertEqual(len(res.panels), 2)
        formatted = res.format_readout()
        self.assertIn("T_c = 42.5 K", formatted)
        self.assertIn("68 mJ mol^-1 K^-2", formatted)

    def test_whitespace_gutter_fallback_when_vlm_omits_bboxes(self) -> None:
        gutters = detect_whitespace_subpanels(self.fig_path)
        self.assertEqual(len(gutters), 2)
        self.assertEqual([g[0] for g in gutters], ["a", "b"])

        call_count = {"n": 0}

        def fake_vlm(prompt: str, img_file: str, backend: str, model: str) -> str:
            call_count["n"] += 1
            if call_count["n"] == 1:
                return json.dumps({
                    "figure_type": "multi_panel",
                    "summary": "Side-by-side survival curves.",
                    "axes_and_units": [],
                    "key_findings": [],
                    "panels": [],
                    "is_sufficient": False,
                    "subpanels_to_zoom": [],
                })
            return json.dumps({
                "panel_id": "a" if "[a]" in prompt else "b",
                "axes_and_units": ["Time (months)"],
                "description": "Median progression-free survival 18.2 months.",
            })

        res = extract_figure_readout(
            self.fig_path,
            caption="Figure 4: (a) Overall survival and (b) progression-free survival.",
            use_cache=False,
            vlm_call_fn=fake_vlm,
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertTrue(res.zoomed)
        self.assertEqual(call_count["n"], 3)

    def test_backend_resolution_switches_between_cloud_and_ollama(self) -> None:
        b_cloud, m_cloud = resolve_figure_vlm_target(backend="gemini")
        self.assertEqual(b_cloud, "openai")
        self.assertEqual(m_cloud, config.DEFAULT_GEMINI_MODEL)

        b_local, m_local = resolve_figure_vlm_target(backend="ollama")
        self.assertEqual(b_local, "ollama")
        self.assertEqual(m_local, config.DEFAULT_OLLAMA_MODEL)

    def test_batch_jsonl_export_and_import_round_trip(self) -> None:
        manifest = {
            "fig2.png": {
                "image_path": self.fig_path,
                "caption": "Fig. 2: Spectral gap scaling.",
                "document": "paper_1.pdf",
                "label": "Figure 2",
            }
        }
        req_jsonl = os.path.join(self.root, "requests.jsonl")
        resp_jsonl = os.path.join(self.root, "responses.jsonl")

        with unittest.mock.patch("research_assistant.shared.figure_agent.figure_cache_dir", return_value=self.cache_dir):
            n_exported = export_batch_jsonl(manifest, req_jsonl)
            self.assertEqual(n_exported, 1)

            with open(req_jsonl, encoding="utf-8") as fh:
                req_obj = json.loads(fh.readline())
            key = req_obj["key"]
            sha = compute_image_sha256(self.fig_path)
            self.assertTrue(key.startswith(sha + "::"))

            batch_reply = {
                "key": key,
                "response": {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps({
                                            "figure_type": "scatter_plot",
                                            "summary": "Linear gap scaling Delta = 0.31 eV.",
                                            "axes_and_units": ["1/L (nm^-1)", "Delta (eV)"],
                                            "key_findings": ["Extrapolated bulk gap is 0.31 eV."],
                                            "panels": [
                                                {"panel_id": "a", "description": "Finite-size fit R^2 = 0.998."}
                                            ],
                                            "is_sufficient": True,
                                        })
                                    }
                                ]
                            }
                        }
                    ]
                },
            }
            with open(resp_jsonl, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(batch_reply) + "\n")

            stats = import_batch_jsonl(resp_jsonl, manifest, zoom_followups=False)
            self.assertEqual(stats["imported"], 1)

            loaded = load_cached_figure_analysis(self.fig_path, cache_dir=self.cache_dir)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertIn("0.31 eV", loaded.format_readout())


if __name__ == "__main__":
    unittest.main()
