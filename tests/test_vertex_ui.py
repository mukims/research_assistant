"""Tests for Vertex-mode UI model picker and setup preflight checks."""
from __future__ import annotations

import os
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


def test_vertex_picker_offers_only_gemma(monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "vertex")
    monkeypatch.setattr(config, "CHAT_MODEL", config.DEFAULT_VERTEX_MODEL)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "fake-gemini-key")
    with patch.dict(os.environ, {"OLLAMA_HOST": "http://ollama:11434"}, clear=False), \
         patch("research_assistant.shared.llm.list_ollama_models") as list_ollama_models:
        choices = common._get_model_choices()
    assert choices == [
        {
            "label": f"✨ Gemma 4 26B (Vertex): {config.DEFAULT_VERTEX_MODEL}",
            "model": config.DEFAULT_VERTEX_MODEL,
            "backend": "vertex",
        }
    ]
    list_ollama_models.assert_not_called()


def test_preflight_vertex_checks_project_not_ollama_chat(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LLM_BACKEND", "vertex")
    monkeypatch.setattr(config, "VERTEX_PROJECT", "proj-vertex-1")
    monkeypatch.setattr(config, "CHAT_MODEL", config.DEFAULT_VERTEX_MODEL)
    monkeypatch.setattr(config, "EMBED_BACKEND", "ollama")
    monkeypatch.setattr(config, "EMBED_MODEL", "embeddinggemma-2")
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))

    checks = {
        c.name: c
        for c in preflight.run_checks(
            http_get=_tags_with("embeddinggemma-2:latest"),
            grobid_alive=lambda: True,
            open_store=lambda: object(),
        )
    }
    assert checks["Model backend"].ok
    assert checks["Model backend"].detail == "Vertex project: proj-vertex-1"
    assert "Chat model" not in checks
    assert checks["Embedding model"].ok


def test_preflight_vertex_without_project_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LLM_BACKEND", "vertex")
    monkeypatch.setattr(config, "VERTEX_PROJECT", None)
    monkeypatch.setattr(config, "EMBED_BACKEND", "ollama")
    monkeypatch.setattr(config, "EMBED_MODEL", "embeddinggemma-2")
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))

    checks = {
        c.name: c
        for c in preflight.run_checks(
            http_get=_tags_with("embeddinggemma-2:latest"),
            grobid_alive=lambda: True,
            open_store=lambda: object(),
        )
    }
    assert not checks["Model backend"].ok
    assert "VERTEX_PROJECT" in checks["Model backend"].detail
    assert checks["Model backend"].fix == "Set VERTEX_PROJECT (or GOOGLE_CLOUD_PROJECT)"
