"""Tests for CITATION_INGEST_WORKERS configuration and ingest_pdfs call sites."""
from __future__ import annotations

import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_assistant import config
from research_assistant.tasks import retrieval


class TestIngestWorkers(unittest.TestCase):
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

    def test_default_is_one(self):
        c = self._reload_config()
        self.assertEqual(c.INGEST_WORKERS, 1)

    def test_env_sets_workers(self):
        c = self._reload_config(CITATION_INGEST_WORKERS="3")
        self.assertEqual(c.INGEST_WORKERS, 3)

    def test_non_positive_clamps_to_one(self):
        self.assertEqual(self._reload_config(CITATION_INGEST_WORKERS="0").INGEST_WORKERS, 1)
        self.assertEqual(self._reload_config(CITATION_INGEST_WORKERS="-4").INGEST_WORKERS, 1)

    def test_retrieval_ingest_passes_config_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "sample.pdf"
            pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
            with patch.object(config, "INGEST_WORKERS", 3):
                with patch.object(retrieval, "get_ingested_documents", return_value=set()), \
                     patch.object(retrieval, "ingest_pdfs", return_value={"inserted": 1}) as mock_ingest:
                    retrieval.check_or_ingest_paper(str(pdf), title="Sample")
                    self.assertEqual(mock_ingest.call_args.kwargs["workers"], 3)

                with patch("research_assistant.agents.agent1_extractor.extract_citations_from_pdf"), \
                     patch("research_assistant.agents.agent2_fetcher.fetch_papers", return_value={str(pdf): "Ref"}), \
                     patch.object(retrieval, "ingest_pdfs", return_value={"inserted": 1}) as mock_ingest2:
                    retrieval._ensure_references_built_for_pdf(str(pdf))
                    self.assertEqual(mock_ingest2.call_args.kwargs["workers"], 3)


if __name__ == "__main__":
    unittest.main()
