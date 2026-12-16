"""Tests for Vertex-mode UI model picker and setup preflight checks."""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from research_assistant import config
from research_assistant.shared import preflight
from research_assistant.ui import common


class _FakeTagsResp:
    def __init__(self, names: list[str], status_code: int = 200):
        self.status_code = status_code
        self._names = names

    def json(self):
        return {"models": [{"name": n} for n in self._names]}


def _tags_with(*names: str):
    return lambda url, timeout=None, **kw: _FakeTagsResp(list(names))


class TestVertexUi(unittest.TestCase):
    def test_vertex_picker_offers_only_gemma(self):
        with patch.object(config, "LLM_BACKEND", "vertex"), \
             patch.object(config, "CHAT_MODEL", config.DEFAULT_VERTEX_MODEL), \
             patch.object(config, "GEMINI_API_KEY", "fake-gemini-key"), \
             patch.dict(os.environ, {"OLLAMA_HOST": "http://ollama:11434"}, clear=False), \
             patch("research_assistant.shared.llm.list_ollama_models") as list_ollama_models:
            choices = common._get_model_choices()
        self.assertEqual(
            choices,
            [
                {
                    "label": f"✨ Gemma 4 26B (Vertex): {config.DEFAULT_VERTEX_MODEL}",
                    "model": config.DEFAULT_VERTEX_MODEL,
                    "backend": "vertex",
                }
            ],
        )
        list_ollama_models.assert_not_called()

    def test_preflight_vertex_checks_project_not_ollama_chat(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(config, "LLM_BACKEND", "vertex"), \
                 patch.object(config, "VERTEX_PROJECT", "proj-vertex-1"), \
                 patch.object(config, "CHAT_MODEL", config.DEFAULT_VERTEX_MODEL), \
                 patch.object(config, "EMBED_BACKEND", "ollama"), \
                 patch.object(config, "EMBED_MODEL", "embeddinggemma-2"), \
                 patch.object(config, "DATA_DIR", tmp):
                checks = {
                    c.name: c
                    for c in preflight.run_checks(
                        http_get=_tags_with("embeddinggemma-2:latest"),
                        grobid_alive=lambda: True,
                        open_store=lambda: object(),
                    )
                }
        self.assertTrue(checks["Model backend"].ok)
        self.assertEqual(checks["Model backend"].detail, "Vertex project: proj-vertex-1")
        self.assertNotIn("Chat model", checks)
        self.assertTrue(checks["Embedding model"].ok)

    def test_preflight_vertex_without_project_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(config, "LLM_BACKEND", "vertex"), \
                 patch.object(config, "VERTEX_PROJECT", None), \
                 patch.object(config, "EMBED_BACKEND", "ollama"), \
                 patch.object(config, "EMBED_MODEL", "embeddinggemma-2"), \
                 patch.object(config, "DATA_DIR", tmp):
                checks = {
                    c.name: c
                    for c in preflight.run_checks(
                        http_get=_tags_with("embeddinggemma-2:latest"),
                        grobid_alive=lambda: True,
                        open_store=lambda: object(),
                    )
                }
        self.assertFalse(checks["Model backend"].ok)
        self.assertIn("VERTEX_PROJECT", checks["Model backend"].detail)
        self.assertEqual(
            checks["Model backend"].fix, "Set VERTEX_PROJECT (or GOOGLE_CLOUD_PROJECT)"
        )


if __name__ == "__main__":
    unittest.main()
