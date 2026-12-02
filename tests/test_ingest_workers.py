"""Tests for CITATION_INGEST_WORKERS configuration and ingest_pdfs call sites."""
from __future__ import annotations

import importlib
import os
from unittest.mock import patch

import pytest

from research_assistant import config
from research_assistant.tasks import retrieval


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


def test_default_is_one(reload_config):
    c = reload_config()
    assert c.INGEST_WORKERS == 1


def test_env_sets_workers(reload_config):
    c = reload_config(CITATION_INGEST_WORKERS="3")
    assert c.INGEST_WORKERS == 3


def test_non_positive_clamps_to_one(reload_config):
    assert reload_config(CITATION_INGEST_WORKERS="0").INGEST_WORKERS == 1
    assert reload_config(CITATION_INGEST_WORKERS="-4").INGEST_WORKERS == 1


def test_retrieval_ingest_passes_config_workers(monkeypatch, tmp_path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    monkeypatch.setattr(config, "INGEST_WORKERS", 3)

    with patch.object(retrieval, "get_ingested_documents", return_value=set()), \
         patch.object(retrieval, "ingest_pdfs", return_value={"inserted": 1}) as mock_ingest:
        retrieval.check_or_ingest_paper(str(pdf), title="Sample")
        assert mock_ingest.call_args.kwargs["workers"] == 3

    with patch("research_assistant.agents.agent1_extractor.extract_citations_from_pdf"), \
         patch("research_assistant.agents.agent2_fetcher.fetch_papers", return_value={str(pdf): "Ref"}), \
         patch.object(retrieval, "ingest_pdfs", return_value={"inserted": 1}) as mock_ingest2:
        retrieval._ensure_references_built_for_pdf(str(pdf))
        assert mock_ingest2.call_args.kwargs["workers"] == 3
