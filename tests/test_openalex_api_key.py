"""Tests for end-to-end OPENALEX_API_KEY propagation and content.openalex.org PDF fetching."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

from research_assistant import config
from research_assistant.agents import agent0_discoverer, agent2_fetcher
from research_assistant.shared import academic_apis, fetch, pipeline_status
from research_assistant.shared.source_key import source_key
from research_assistant.transfer import prior_art

REPO_ROOT = str(Path(__file__).resolve().parent.parent)


class TestOpenAlexApiKeyIntegration(unittest.TestCase):
    def test_dotenv_hierarchy_loads_home_then_project_then_data_and_propagates_openalex_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            home_dir = Path(tmp) / "home"
            proj_dir = Path(tmp) / "proj"
            data_dir = Path(tmp) / "data"
            home_dir.mkdir()
            proj_dir.mkdir()
            data_dir.mkdir()

            (home_dir / ".env").write_text("OPENALEX_API_KEY=from_home_key\nUNPAYWALL_EMAIL=home@example.org\n")
            (proj_dir / ".env").write_text("UNPAYWALL_EMAIL=proj@example.org\n")

            script = f"""
import os
from research_assistant import config
from research_assistant.agents import agent0_discoverer, agent2_fetcher
from research_assistant.shared import academic_apis

assert config.OPENALEX_API_KEY == "from_home_key", config.OPENALEX_API_KEY
assert config.UNPAYWALL_EMAIL == "proj@example.org", config.UNPAYWALL_EMAIL
assert agent0_discoverer.OPENALEX_API_KEY == "from_home_key"
assert agent2_fetcher.OPENALEX_API_KEY == "from_home_key"
assert academic_apis.OPENALEX_API_KEY == "from_home_key"
print("OK")
"""
            env = {
                "PATH": os.environ["PATH"],
                "HOME": str(home_dir),
                "CITATION_DATA_DIR": str(data_dir),
            }
            # Copy config.py project-level behavior via subprocess with custom HOME;
            # since PROJECT_ROOT is REPO_ROOT (which has no OPENALEX_API_KEY in .env),
            # also verify load_env_files hierarchy directly.
            merged: dict[str, str] = {}
            config.load_env_files(
                [str(home_dir / ".env"), str(proj_dir / ".env"), str(data_dir / ".env")],
                protected=frozenset(),
                environ=merged,
            )
            self.assertEqual(merged["OPENALEX_API_KEY"], "from_home_key")
            self.assertEqual(merged["UNPAYWALL_EMAIL"], "proj@example.org")

            out = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "from research_assistant import config; "
                        "from research_assistant.agents import agent0_discoverer, agent2_fetcher; "
                        "from research_assistant.shared import academic_apis; "
                        "assert config.OPENALEX_API_KEY == 'from_home_key'; "
                        "assert agent0_discoverer.OPENALEX_API_KEY == 'from_home_key'; "
                        "assert agent2_fetcher.OPENALEX_API_KEY == 'from_home_key'; "
                        "assert academic_apis.OPENALEX_API_KEY == 'from_home_key'; "
                        "print('OK')"
                    ),
                ],
                env=env,
                capture_output=True,
                text=True,
                cwd=REPO_ROOT,
            )
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(out.stdout.strip(), "OK")

    def test_agent0_search_openalex_passes_api_key_and_extracts_content_pdf_url(self):
        payload = {
            "results": [
                {
                    "id": "https://openalex.org/W3177828909",
                    "display_name": "Highly accurate protein structure prediction with AlphaFold",
                    "doi": "https://doi.org/10.1038/s41586-021-03819-2",
                    "publication_year": 2021,
                    "cited_by_count": 25000,
                    "has_content": {"pdf": True, "grobid_xml": True},
                    "best_oa_location": {"pdf_url": None, "landing_page_url": "https://doi.org/10.1038/s41586-021-03819-2"},
                    "open_access": {"oa_url": None},
                    "authorships": [{"author": {"display_name": "John Jumper"}}],
                }
            ]
        }
        resp = MagicMock(status_code=200)
        resp.json.return_value = payload

        with patch.object(agent0_discoverer, "OPENALEX_API_KEY", "oa-secret-123"), \
             patch.object(agent0_discoverer, "OPENALEX_MAILTO", "me@example.org"), \
             patch.object(agent0_discoverer.requests, "get", return_value=resp) as mock_get:
            hits = agent0_discoverer._search_openalex("AlphaFold structure prediction", 5)

        params = mock_get.call_args.kwargs["params"]
        self.assertEqual(params["api_key"], "oa-secret-123")
        self.assertEqual(params["mailto"], "me@example.org")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["openalex_id"], "W3177828909")
        self.assertEqual(hits[0]["pdf_url"], "https://content.openalex.org/works/W3177828909.pdf")
        self.assertNotIn("oa-secret-123", hits[0]["pdf_url"])

        # Without OPENALEX_API_KEY, api_key param and content.openalex.org URL are omitted
        with patch.object(agent0_discoverer, "OPENALEX_API_KEY", None), \
             patch.object(agent0_discoverer, "OPENALEX_MAILTO", None), \
             patch.object(agent0_discoverer.requests, "get", return_value=resp) as mock_get_no_key:
            hits_no_key = agent0_discoverer._search_openalex("AlphaFold structure prediction", 5)
        self.assertNotIn("api_key", mock_get_no_key.call_args.kwargs["params"])
        self.assertIsNone(hits_no_key[0]["pdf_url"])

    def test_call_openalex_api_passes_api_key_and_skips_plan_upgrade_retry(self):
        ok_resp = MagicMock(status_code=200)
        ok_resp.json.return_value = {"id": "https://openalex.org/W12345"}

        with patch.object(academic_apis, "_rate_limit"), \
             patch.object(academic_apis, "OPENALEX_API_KEY", "oa-key-xyz"), \
             patch.object(academic_apis, "OPENALEX_MAILTO", "me@example.org"), \
             patch.object(academic_apis.requests, "get", return_value=ok_resp) as mock_get:
            res = academic_apis.call_openalex_api("10.1038/s41586-021-03819-2")
        self.assertEqual(res["id"], "https://openalex.org/W12345")
        called_url = mock_get.call_args.args[0]
        self.assertIn("api_key=oa-key-xyz", called_url)
        self.assertIn("mailto=me%40example.org", called_url)

        # HTTP 429 "Plan upgrade required" must fail immediately without sleeping/retrying
        plan_resp = MagicMock(status_code=429, text='{"error": "Plan upgrade required"}', headers={})
        with patch.object(academic_apis, "_rate_limit"), \
             patch.object(academic_apis, "OPENALEX_API_KEY", "oa-key-xyz"), \
             patch.object(academic_apis.requests, "get", return_value=plan_resp) as mock_plan_get, \
             patch.object(academic_apis.time, "sleep") as mock_sleep:
            self.assertIsNone(academic_apis.call_openalex_api("quantum transport"))
        self.assertEqual(mock_plan_get.call_count, 1)
        mock_sleep.assert_not_called()

    def test_collect_openalex_oa_urls_orders_content_server_after_repos_and_before_publisher(self):
        work = {
            "id": "https://openalex.org/W3177828909",
            "has_content": {"pdf": True},
            "open_access": {"oa_url": "https://publisher.example.com/article.pdf"},
            "locations": [
                {
                    "pdf_url": "https://arxiv.org/pdf/2107.00001",
                    "landing_page_url": "https://arxiv.org/abs/2107.00001",
                    "source": {"type": "repository"},
                }
            ],
        }
        urls = academic_apis._collect_openalex_oa_urls(work, api_key="oa-key")
        self.assertEqual(urls[0], "https://arxiv.org/pdf/2107.00001.pdf")
        self.assertIn("https://content.openalex.org/works/W3177828909.pdf", urls)
        self.assertIn("https://publisher.example.com/article.pdf", urls)
        self.assertLess(
            urls.index("https://arxiv.org/pdf/2107.00001.pdf"),
            urls.index("https://content.openalex.org/works/W3177828909.pdf"),
        )
        self.assertLess(
            urls.index("https://content.openalex.org/works/W3177828909.pdf"),
            urls.index("https://publisher.example.com/article.pdf"),
        )

        # Explicitly False has_content.pdf skips content.openalex.org
        work_no_pdf = dict(work, has_content={"pdf": False})
        urls_no_pdf = academic_apis._collect_openalex_oa_urls(work_no_pdf, api_key="oa-key")
        self.assertNotIn("https://content.openalex.org/works/W3177828909.pdf", urls_no_pdf)

    def test_fetch_download_pdf_injects_api_key_privately_and_redacts_errors(self):
        class _FakeStreamResp:
            status_code = 200
            headers = {}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_content(self, chunk_size=8192):
                yield b"%PDF-1.4 content server bytes"

        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "out.pdf")
            # Without key -> clean refusal, zero HTTP calls
            with patch.object(config, "OPENALEX_API_KEY", None), \
                 patch.object(fetch.requests, "get") as mock_no_key:
                ok, reason = fetch.download_pdf("https://content.openalex.org/works/W99999.pdf", dest)
            self.assertFalse(ok)
            self.assertIn("OPENALEX_API_KEY", reason)
            mock_no_key.assert_not_called()

            # With key -> appends api_key to request URL and writes valid PDF
            with patch.object(config, "OPENALEX_API_KEY", "super-secret-oa-key"), \
                 patch.object(fetch.requests, "get", return_value=_FakeStreamResp()) as mock_with_key:
                ok, reason = fetch.download_pdf("https://content.openalex.org/works/W99999.pdf", dest)
            self.assertTrue(ok)
            self.assertIsNone(reason)
            self.assertIn("api_key=super-secret-oa-key", mock_with_key.call_args.args[0])
            self.assertTrue(os.path.isfile(dest))

            # Network error redacts api_key from returned reason
            err = requests.ConnectionError(
                "Failed for url: https://content.openalex.org/works/W99999.pdf?api_key=super-secret-oa-key"
            )
            with patch.object(config, "OPENALEX_API_KEY", "super-secret-oa-key"), \
                 patch.object(fetch.requests, "get", side_effect=err):
                ok_err, reason_err = fetch.download_pdf("https://content.openalex.org/works/W99999.pdf", dest)
            self.assertFalse(ok_err)
            self.assertNotIn("super-secret-oa-key", reason_err)
            self.assertIn("api_key=REDACTED", reason_err)

    def test_prior_art_redacts_api_key_from_error_messages(self):
        def _failing_get(url, params):
            raise requests.HTTPError(f"429 Error for {url}?api_key={params.get('api_key')}")

        client = prior_art.PriorArtClient(get_json=_failing_get, get_text=lambda u, p: "")
        with patch.object(config, "OPENALEX_API_KEY", "secret-oa-token"):
            res = client.check("Technique X", ["conductivity"], "summary text")
        self.assertNotIn("secret-oa-token", res.error or "")

    def test_agent2_fetcher_upgrades_exhausted_abstract_via_openalex_content_once_key_is_set(self):
        ref = {
            "raw_reference": "Jumper J. Highly accurate protein structure prediction with AlphaFold. Nature 2021.",
            "source_file": "seed.pdf",
            "title": "Highly accurate protein structure prediction with AlphaFold",
            "authors": ["J. Jumper"],
            "year": 2021,
            "doi": "10.1038/s41586-021-03819-2",
            "doi_confidence": "high",
            "xml_id": "b1",
        }
        key = source_key(ref)

        with tempfile.TemporaryDirectory() as tmp:
            dl_path = os.path.join(tmp, "downloaded.json")
            fail_path = os.path.join(tmp, "failed.json")
            pdfs_dir = os.path.join(tmp, "pulled_pdfs")
            idx_path = os.path.join(tmp, "paper_index.json")
            status_path = os.path.join(tmp, "pipeline_status.json")
            os.makedirs(pdfs_dir)

            # Previously saved as abstract_only with oa_exhausted=True BEFORE OPENALEX_API_KEY existed
            with open(dl_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        key: {
                            "key": key,
                            "path": None,
                            "evidence_tier": "abstract_only",
                            "abstract": "Existing abstract text of more than fifty characters for testing.",
                            "oa_exhausted": True,
                            "provider": "openalex",
                            "fetched_at": "2026-11-01T00:00:00Z",
                            "title": ref["title"],
                            "doi": ref["doi"],
                        }
                    },
                    fh,
                )

            fake_biblio = {
                "title": ref["title"],
                "abstract": "Existing abstract text of more than fifty characters for testing.",
                "doi": ref["doi"],
                "openalex_id": "W3177828909",
                "has_openalex_pdf": True,
                "oa_pdf_url": "https://content.openalex.org/works/W3177828909.pdf",
                "oa_pdf_urls": ["https://content.openalex.org/works/W3177828909.pdf"],
            }

            def _fake_dl(url, dest):
                self.assertEqual(url, "https://content.openalex.org/works/W3177828909.pdf")
                with open(dest, "wb") as out:
                    out.write(b"%PDF-1.4 full pdf from content.openalex.org")
                return True, None

            pipeline_status.set_status_path(status_path)
            try:
                with patch.object(config, "OPENALEX_API_KEY", "oa-live-key"), \
                     patch.object(agent2_fetcher, "OPENALEX_API_KEY", "oa-live-key"), \
                     patch.object(agent2_fetcher, "DOWNLOADED_JSON_PATH", dl_path), \
                     patch.object(agent2_fetcher, "FAILED_DOWNLOADS_PATH", fail_path), \
                     patch.object(agent2_fetcher, "PULLED_PDFS_DIR", pdfs_dir), \
                     patch.object(agent2_fetcher, "PAPER_INDEX_PATH", idx_path), \
                     patch.object(agent2_fetcher, "_load_references", return_value=[ref]), \
                     patch.object(agent2_fetcher, "try_unpaywall", return_value=(False, "HTTP 403 publisher blocked")), \
                     patch.object(agent2_fetcher, "try_europepmc", return_value=(False, "not in Europe PMC")), \
                     patch.object(agent2_fetcher, "try_arxiv", return_value=(False, "not on arXiv")), \
                     patch.object(agent2_fetcher, "fetch_bibliometrics_and_abstract", return_value=fake_biblio), \
                     patch.object(agent2_fetcher, "download_pdf", side_effect=_fake_dl), \
                     patch.object(agent2_fetcher.time, "sleep", lambda s: None):
                    agent2_fetcher.fetch_papers()
            finally:
                pipeline_status.set_status_path(None)

            with open(dl_path, encoding="utf-8") as fh:
                updated = json.load(fh)
            self.assertEqual(updated[key]["evidence_tier"], "full_text")
            self.assertEqual(updated[key]["provider"], "openalex_content")
            self.assertTrue(os.path.isfile(updated[key]["path"]))

    def test_try_openalex_content_direct_helper(self):
        ref = {
            "title": "Highly accurate protein structure prediction with AlphaFold",
            "authors": ["J. Jumper"],
            "year": 2021,
            "doi": "10.1038/s41586-021-03819-2",
        }
        oa_work = {
            "id": "https://openalex.org/W3177828909",
            "title": ref["title"],
            "has_content": {"pdf": True},
        }
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "w3177828909.pdf")

            def _fake_dl(url, d):
                self.assertEqual(url, "https://content.openalex.org/works/W3177828909.pdf")
                with open(d, "wb") as fh:
                    fh.write(b"%PDF-1.4 stub")
                return True, None

            with patch.object(agent2_fetcher, "OPENALEX_API_KEY", "oa-key"), \
                 patch("research_assistant.shared.academic_apis.call_openalex_api", return_value=oa_work), \
                 patch.object(agent2_fetcher, "download_pdf", side_effect=_fake_dl):
                ok, reason = agent2_fetcher.try_openalex_content(ref["doi"], ref, dest)
            self.assertTrue(ok)
            self.assertIsNone(reason)
            self.assertTrue(os.path.isfile(dest))

    def test_long_retry_after_429_aborts_immediately_without_sleeping_and_trips_circuit_breaker(self):
        quota_429 = MagicMock(
            status_code=429,
            text='{"error": "Rate limit exceeded"}',
            headers={"Retry-After": "53167"},
        )
        # 1. _search_openalex must never sleep 53,167s and must not retry or run the 3-word fallback
        with patch.object(agent0_discoverer.requests, "get", return_value=quota_429) as mock_oa_get, \
             patch.object(agent0_discoverer.time, "sleep") as mock_oa_sleep:
            with self.assertRaises(RuntimeError) as ctx:
                agent0_discoverer._search_openalex(
                    "Generation of Scientific Ideas using LLMs", limit=5, retries=3
                )
        self.assertIn("53167s", str(ctx.exception))
        self.assertEqual(mock_oa_get.call_count, 1)
        mock_oa_sleep.assert_not_called()

        # 2. call_openalex_api must also skip immediately on long Retry-After without sleeping 5s
        with patch.object(academic_apis, "_rate_limit"), \
             patch.object(academic_apis.requests, "get", return_value=quota_429) as mock_api_get, \
             patch.object(academic_apis.time, "sleep") as mock_api_sleep:
            self.assertIsNone(academic_apis.call_openalex_api("10.1038/s41586-021-03819-2"))
        self.assertEqual(mock_api_get.call_count, 1)
        mock_api_sleep.assert_not_called()

        # 3. iterative_search trips OpenAlex on pass 1, logs an Activity Log notice, and finishes via arXiv
        with tempfile.TemporaryDirectory() as tmp:
            status_path = os.path.join(tmp, "status.json")
            pipeline_status.set_status_path(status_path)
            try:
                pipeline_status.clear_status(keep_events=False)
                oa_calls = {"n": 0}

                def _failing_oa(q, lim):
                    oa_calls["n"] += 1
                    raise RuntimeError("OpenAlex HTTP 429 daily quota/rate limit reached (Retry-After=53167s)")

                def _ok_arxiv(q, lim):
                    return [
                        {
                            "title": f"Paper for {q}",
                            "arxiv_id": "2409.12345",
                            "doi": None,
                            "pmid": None,
                            "authors": ["A. Researcher"],
                            "year": 2024,
                            "citation_count": 10,
                            "abstract": "Automated scientific hypothesis generation with large language models.",
                            "pdf_url": "https://arxiv.org/pdf/2409.12345.pdf",
                        }
                    ]

                profile = agent0_discoverer._heuristic_context("Generation of Scientific Ideas using LLMs")
                with patch.dict(
                    agent0_discoverer._PROVIDERS,
                    {"openalex": _failing_oa, "arxiv": _ok_arxiv},
                    clear=True,
                ), patch.object(
                    agent0_discoverer,
                    "chat",
                    return_value=MagicMock(
                        content='{"refined_query": "LLM scientific discovery benchmark", "gap_analysis": "gap"}'
                    ),
                ):
                    cands, trace = agent0_discoverer.iterative_search(
                        profile, providers=["openalex", "arxiv"], limit=5
                    )

                self.assertEqual(oa_calls["n"], 1, "OpenAlex should be skipped on iterations 2 and 3")
                self.assertGreaterEqual(len(cands), 1)
                st = pipeline_status.get_status()
                self.assertTrue(
                    any("OpenAlex rate/quota limit reached; continuing via arXiv" in ev for ev in st["recent_events"]),
                    f"Expected quota fallback notice in recent_events, got: {st['recent_events']}",
                )
            finally:
                pipeline_status.set_status_path(None)


if __name__ == "__main__":
    unittest.main()
