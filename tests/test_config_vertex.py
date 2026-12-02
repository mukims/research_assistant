"""Tests for LLM_BACKEND=vertex configuration and live refresh."""
from __future__ import annotations

import importlib
import os
import unittest
from unittest.mock import patch

from research_assistant import config


class TestConfigVertex(unittest.TestCase):
    def setUp(self):
        self._saved_real_env = getattr(config, "_REAL_ENV", None)

    def tearDown(self):
        config._REAL_ENV = self._saved_real_env
        importlib.reload(config)

    def _reload_config(self, **env: str):
        merged = {"CITATION_DISABLE_DOTENV": "1", **env}
        with patch.dict(os.environ, merged, clear=True):
            config._REAL_ENV = frozenset(os.environ)
            importlib.reload(config)
            return config

    def test_vertex_defaults(self):
        c = self._reload_config(LLM_BACKEND="vertex", VERTEX_PROJECT="p1")
        self.assertEqual(c.LLM_BACKEND, "vertex")
        self.assertEqual(c.DEFAULT_VERTEX_MODEL, "google/gemma-4-26b-a4b-it-maas")
        self.assertEqual(c.LLM_MODEL, c.DEFAULT_VERTEX_MODEL)
        self.assertEqual(c.CHAT_MODEL, c.DEFAULT_VERTEX_MODEL)
        self.assertEqual(c.JUDGEMENT_MODEL, c.DEFAULT_VERTEX_MODEL)
        self.assertEqual(
            (c.EMBED_BACKEND, c.EMBED_MODEL, c.EMBED_IMAGES),
            ("ollama", "embeddinggemma-2", True),
        )
        self.assertEqual(c.CHAT_WINDOW_TOKENS, 32768)
        self.assertEqual(c.VERTEX_PROJECT, "p1")
        self.assertEqual(c.VERTEX_LOCATION, "global")
        self.assertEqual(c.HOSTED_BACKENDS, ("openai", "vertex"))

    def test_vertex_wins_over_gemini_key_and_legacy_model(self):
        with patch.dict(
            os.environ,
            {
                "CITATION_DISABLE_DOTENV": "1",
                "LLM_BACKEND": "vertex",
                "VERTEX_PROJECT": "p1",
                "GEMINI_API_KEY": "k",
                "CITATION_LLM_MODEL": "gemma4:e2b",
                "CITATION_CHAT_MODEL": "gemma4:e2b-mlx",
            },
            clear=True,
        ):
            config._REAL_ENV = frozenset(os.environ)
            c = importlib.reload(config)
            self.assertEqual(c.LLM_BACKEND, "vertex")
            self.assertEqual(c.LLM_MODEL, c.DEFAULT_VERTEX_MODEL)
            self.assertEqual(c.CHAT_MODEL, c.DEFAULT_VERTEX_MODEL)
            self.assertEqual(c.JUDGEMENT_MODEL, c.DEFAULT_VERTEX_MODEL)
            self.assertEqual(os.environ["CITATION_LLM_MODEL"], "gemma4:e2b")

    def test_vertex_honours_an_explicit_non_legacy_model(self):
        c = self._reload_config(
            LLM_BACKEND="vertex",
            VERTEX_PROJECT="p1",
            CITATION_CHAT_MODEL="other-maas",
        )
        self.assertEqual(c.CHAT_MODEL, "other-maas")
        self.assertEqual(c.LLM_MODEL, c.DEFAULT_VERTEX_MODEL)

    def test_project_falls_back_to_google_cloud_project(self):
        c = self._reload_config(LLM_BACKEND="vertex", GOOGLE_CLOUD_PROJECT="p2")
        self.assertEqual(c.VERTEX_PROJECT, "p2")

    def test_refresh_dotenv_matches_import_time_vertex_settings(self):
        c = self._reload_config()
        self.assertEqual(c.LLM_BACKEND, "ollama")
        self.assertIsNone(c.VERTEX_PROJECT)
        with patch.dict(
            os.environ,
            {
                "CITATION_DISABLE_DOTENV": "1",
                "LLM_BACKEND": "vertex",
                "VERTEX_PROJECT": "p1",
                "VERTEX_LOCATION": "europe-west1",
            },
            clear=True,
        ):
            c._apply_env_settings()
            self.assertEqual(
                (
                    c.LLM_BACKEND,
                    c.LLM_MODEL,
                    c.CHAT_MODEL,
                    c.JUDGEMENT_MODEL,
                    c.EMBED_BACKEND,
                    c.EMBED_MODEL,
                    c.EMBED_IMAGES,
                    c.CHAT_WINDOW_TOKENS,
                    c.VERTEX_PROJECT,
                    c.VERTEX_LOCATION,
                ),
                (
                    "vertex",
                    c.DEFAULT_VERTEX_MODEL,
                    c.DEFAULT_VERTEX_MODEL,
                    c.DEFAULT_VERTEX_MODEL,
                    "ollama",
                    "embeddinggemma-2",
                    True,
                    32768,
                    "p1",
                    "europe-west1",
                ),
            )

    def test_gemini_and_ollama_defaults_unchanged(self):
        c_gem = self._reload_config(GEMINI_API_KEY="gem-key")
        self.assertEqual(c_gem.LLM_BACKEND, "openai")
        self.assertEqual(c_gem.LLM_MODEL, c_gem.DEFAULT_GEMINI_MODEL)
        self.assertEqual(c_gem.JUDGEMENT_MODEL, c_gem.DEFAULT_GEMINI_MODEL)

        c_oll = self._reload_config()
        self.assertEqual(c_oll.LLM_BACKEND, "ollama")
        self.assertEqual(c_oll.LLM_MODEL, c_oll.DEFAULT_OLLAMA_MODEL)
        self.assertIsNone(c_oll.JUDGEMENT_MODEL)


if __name__ == "__main__":
    unittest.main()
