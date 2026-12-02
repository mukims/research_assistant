"""Tests for LLM_BACKEND=vertex configuration and live refresh."""
from __future__ import annotations

import importlib
import os
from unittest.mock import patch

import pytest

from research_assistant import config


@pytest.fixture
def reload_config():
    saved_real_env = getattr(config, "_REAL_ENV", None)

    def _load(**env: str):
        merged = {"CITATION_DISABLE_DOTENV": "1", **env}
        with patch.dict(os.environ, merged, clear=True):
            config._REAL_ENV = frozenset(os.environ)
            importlib.reload(config)
            return config

    yield _load
    config._REAL_ENV = saved_real_env
    importlib.reload(config)


def test_vertex_defaults(reload_config):
    c = reload_config(LLM_BACKEND="vertex", VERTEX_PROJECT="p1")
    assert c.LLM_BACKEND == "vertex"
    assert c.DEFAULT_VERTEX_MODEL == "google/gemma-4-26b-a4b-it-maas"
    assert c.LLM_MODEL == c.CHAT_MODEL == c.JUDGEMENT_MODEL == c.DEFAULT_VERTEX_MODEL
    assert (c.EMBED_BACKEND, c.EMBED_MODEL, c.EMBED_IMAGES) == (
        "ollama",
        "embeddinggemma-2",
        True,
    )
    assert c.CHAT_WINDOW_TOKENS == 32768
    assert c.VERTEX_PROJECT == "p1"
    assert c.VERTEX_LOCATION == "global"
    assert c.HOSTED_BACKENDS == ("openai", "vertex")


def test_vertex_wins_over_gemini_key_and_legacy_model(reload_config):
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
        assert c.LLM_BACKEND == "vertex"
        assert c.LLM_MODEL == c.DEFAULT_VERTEX_MODEL
        assert c.CHAT_MODEL == c.DEFAULT_VERTEX_MODEL
        assert c.JUDGEMENT_MODEL == c.DEFAULT_VERTEX_MODEL
        # Must not rewrite os.environ in vertex mode
        assert os.environ["CITATION_LLM_MODEL"] == "gemma4:e2b"


def test_vertex_honours_an_explicit_non_legacy_model(reload_config):
    c = reload_config(
        LLM_BACKEND="vertex",
        VERTEX_PROJECT="p1",
        CITATION_CHAT_MODEL="other-maas",
    )
    assert c.CHAT_MODEL == "other-maas"
    assert c.LLM_MODEL == c.DEFAULT_VERTEX_MODEL


def test_project_falls_back_to_google_cloud_project(reload_config):
    c = reload_config(LLM_BACKEND="vertex", GOOGLE_CLOUD_PROJECT="p2")
    assert c.VERTEX_PROJECT == "p2"


def test_refresh_dotenv_matches_import_time_vertex_settings(reload_config):
    c = reload_config()
    assert c.LLM_BACKEND == "ollama"
    assert c.VERTEX_PROJECT is None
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
        assert (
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
        ) == (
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
        )


def test_gemini_and_ollama_defaults_unchanged(reload_config):
    c_gem = reload_config(GEMINI_API_KEY="gem-key")
    assert c_gem.LLM_BACKEND == "openai"
    assert c_gem.LLM_MODEL == c_gem.DEFAULT_GEMINI_MODEL
    assert c_gem.JUDGEMENT_MODEL == c_gem.DEFAULT_GEMINI_MODEL

    c_oll = reload_config()
    assert c_oll.LLM_BACKEND == "ollama"
    assert c_oll.LLM_MODEL == c_oll.DEFAULT_OLLAMA_MODEL
    assert c_oll.JUDGEMENT_MODEL is None
