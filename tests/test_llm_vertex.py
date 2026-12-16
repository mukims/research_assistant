"""Tests for Vertex AI routing, token refresh, and 401 retry in shared/llm.py."""
from __future__ import annotations

import concurrent.futures
import os
import threading
import time
import types
import unittest
from unittest.mock import ANY, MagicMock, patch

import httpx
import openai

from research_assistant import config
from research_assistant.shared import llm, vertex_auth

MAAS = config.DEFAULT_VERTEX_MODEL
VERTEX_URL = "https://aiplatform.googleapis.com/v1/projects/proj-v/locations/global/endpoints/openapi"
MSGS = [{"role": "user", "content": "hello"}]


def _auth_error(status: int = 401) -> openai.AuthenticationError:
    req = httpx.Request("POST", VERTEX_URL + "/chat/completions")
    resp = httpx.Response(status, request=req)
    return openai.AuthenticationError("token expired", response=resp, body=None)


def _ok_resp(text: str):
    msg = types.SimpleNamespace(content=text)
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=msg)],
        usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        model=MAAS,
    )


def _chunk(text: str | None):
    delta = types.SimpleNamespace(content=text)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=delta)])


class TestLlmVertex(unittest.TestCase):
    def setUp(self):
        p1 = patch.object(config, "VERTEX_PROJECT", "proj-v")
        p2 = patch.object(config, "VERTEX_LOCATION", "global")
        p1.start()
        p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)
        llm._UNUSABLE_CLOUD_KEYS.clear()
        self.addCleanup(llm._UNUSABLE_CLOUD_KEYS.clear)
        llm._CLIENT_CACHE.clear()
        self.addCleanup(llm._CLIENT_CACHE.clear)

    def test_maas_id_routes_to_vertex_not_ollama(self):
        self.assertEqual(llm._infer_backend("gemma-4-26b-a4b-it-maas", None), "vertex")
        self.assertEqual(llm._infer_backend("google/gemma-4-26b-a4b-it-maas", None), "vertex")
        self.assertEqual(llm._infer_backend("gemma4:e2b", None), "ollama")
        self.assertEqual(llm._infer_backend("google/gemma-4-26b-a4b-it-maas", "ollama"), "ollama")

    def test_vertex_chat_uses_vertex_url_and_fresh_token(self):
        client = MagicMock()
        client.chat.completions.create.return_value = _ok_resp("ok")
        with patch.object(vertex_auth, "get_access_token", return_value="t1") as tok_mock, \
             patch.object(llm, "_get_openai_client", return_value=client) as get_client:
            res = llm.chat(MSGS, model=MAAS)
        self.assertEqual(res.content, "ok")
        tok_mock.assert_called_once_with()
        get_client.assert_called_once_with(base_url=VERTEX_URL, api_key="t1", timeout=ANY)

    def test_vertex_401_refreshes_once_and_retries(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = [_auth_error(401), _ok_resp("hi")]
        tokens = iter(["t1", "t2"])
        with patch.object(
            vertex_auth, "get_access_token", side_effect=lambda force_refresh=False: next(tokens)
        ) as tok_mock, patch.object(
            llm, "_get_openai_client", return_value=client
        ) as get_client:
            res = llm.chat(MSGS, model=MAAS)
        self.assertEqual(res.content, "hi")
        tok_mock.assert_any_call(force_refresh=True)
        self.assertEqual(get_client.call_args_list[0].kwargs["api_key"], "t1")
        self.assertEqual(get_client.call_args_list[1].kwargs["api_key"], "t2")

    def test_vertex_second_401_raises_and_never_blacklists_or_falls_back(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = [_auth_error(401), _auth_error(401)]
        tokens = iter(["t1", "t2"])
        with patch.object(
            vertex_auth, "get_access_token", side_effect=lambda force_refresh=False: next(tokens)
        ), patch.object(llm, "_get_openai_client", return_value=client), patch.object(
            llm, "_ollama_chat"
        ) as ollama_chat:
            with self.assertRaises(openai.AuthenticationError):
                llm.chat(MSGS, model=MAAS)
        self.assertFalse(llm._UNUSABLE_CLOUD_KEYS)
        ollama_chat.assert_not_called()

    def test_vertex_stream_retries_when_nothing_yielded(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = [
            _auth_error(401),
            iter([_chunk("a"), _chunk("b")]),
        ]
        tokens = iter(["t1", "t2"])
        with patch.object(
            vertex_auth, "get_access_token", side_effect=lambda force_refresh=False: next(tokens)
        ) as tok_mock, patch.object(llm, "_get_openai_client", return_value=client):
            out = list(llm.chat_stream(MSGS, model=MAAS))
        self.assertEqual(out, ["a", "b"])
        tok_mock.assert_any_call(force_refresh=True)

    def test_vertex_stream_does_not_retry_after_first_chunk(self):
        def _midstream_fail():
            yield _chunk("a")
            raise _auth_error(401)

        client = MagicMock()
        client.chat.completions.create.return_value = _midstream_fail()
        with patch.object(vertex_auth, "get_access_token", return_value="t1") as tok_mock, \
             patch.object(llm, "_get_openai_client", return_value=client), \
             patch.object(llm, "_ollama_stream") as ollama_stream:
            gen = llm.chat_stream(MSGS, model=MAAS)
            self.assertEqual(next(gen), "a")
            with self.assertRaises(openai.AuthenticationError):
                next(gen)
        tok_mock.assert_called_once_with()
        ollama_stream.assert_not_called()

    def test_vertex_missing_project_raises_clear_error(self):
        with patch.object(config, "VERTEX_PROJECT", None):
            with self.assertRaisesRegex(ValueError, "VERTEX_PROJECT"):
                llm.chat(MSGS, model=MAAS)

    def test_unknown_backend_error_names_vertex(self):
        with patch.object(llm, "LLM_BACKEND", "bogus"):
            with self.assertRaisesRegex(ValueError, "vertex"):
                llm.chat(MSGS, model="custom-unknown")
            with self.assertRaisesRegex(ValueError, "vertex"):
                llm.chat_stream(MSGS, model="custom-unknown")

    def test_get_openai_client_defaults_max_retries_from_config_and_keeps_3_tuple_key(self):
        with patch("openai.OpenAI", side_effect=lambda **kw: MagicMock(kwargs=kw)) as openai_cls:
            c1 = llm._get_openai_client(VERTEX_URL, "t1", 60.0)
            c2 = llm._get_openai_client(VERTEX_URL, "t1", 60.0)
        self.assertIs(c1, c2)
        openai_cls.assert_called_once_with(
            base_url=VERTEX_URL, api_key="t1", timeout=60.0, max_retries=5
        )
        self.assertIn((VERTEX_URL, "t1", 60.0), llm._CLIENT_CACHE)
        self.assertIs(llm._CLIENT_CACHE[(VERTEX_URL, "t1", 60.0)], c1)

        llm._CLIENT_CACHE.clear()
        with patch.object(config, "LLM_MAX_RETRIES", 7), \
             patch("openai.OpenAI", side_effect=lambda **kw: MagicMock(kwargs=kw)) as openai_cls:
            c3 = llm._get_openai_client(VERTEX_URL, "t1", 60.0)
        openai_cls.assert_called_once_with(
            base_url=VERTEX_URL, api_key="t1", timeout=60.0, max_retries=7
        )
        self.assertIn((VERTEX_URL, "t1", 60.0), llm._CLIENT_CACHE)
        self.assertIs(llm._CLIENT_CACHE[(VERTEX_URL, "t1", 60.0)], c3)

    def test_get_openai_client_explicit_max_retries_uses_4_tuple_key_and_allows_zero(self):
        with patch("openai.OpenAI", side_effect=lambda **kw: MagicMock(kwargs=kw)) as openai_cls:
            c_default = llm._get_openai_client(VERTEX_URL, "t1", 60.0)
            c_two = llm._get_openai_client(VERTEX_URL, "t1", 60.0, max_retries=2)
            c_zero = llm._get_openai_client(VERTEX_URL, "t1", 60.0, max_retries=0)
            c_zero_again = llm._get_openai_client(VERTEX_URL, "t1", 60.0, max_retries=0)

        self.assertIs(c_zero, c_zero_again)
        self.assertIsNot(c_default, c_two)
        self.assertIsNot(c_default, c_zero)
        self.assertIsNot(c_two, c_zero)
        self.assertEqual(openai_cls.call_count, 3)
        self.assertEqual(openai_cls.call_args_list[0].kwargs["max_retries"], 5)
        self.assertEqual(openai_cls.call_args_list[1].kwargs["max_retries"], 2)
        self.assertEqual(openai_cls.call_args_list[2].kwargs["max_retries"], 0)
        self.assertIn((VERTEX_URL, "t1", 60.0), llm._CLIENT_CACHE)
        self.assertIn((VERTEX_URL, "t1", 60.0, 2), llm._CLIENT_CACHE)
        self.assertIn((VERTEX_URL, "t1", 60.0, 0), llm._CLIENT_CACHE)

    def test_get_openai_client_cold_start_is_locked_single_construction(self):
        barrier = threading.Barrier(8)
        calls = 0

        def _slow_openai(**kw):
            nonlocal calls
            calls += 1
            time.sleep(0.02)
            return MagicMock(kwargs=kw)

        def _worker():
            barrier.wait(timeout=5)
            return llm._get_openai_client(VERTEX_URL, "cold", 60.0)

        with patch("openai.OpenAI", side_effect=_slow_openai):
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                clients = list(pool.map(lambda _: _worker(), range(8)))

        self.assertEqual(calls, 1)
        self.assertTrue(all(c is clients[0] for c in clients))

    def test_evict_cached_openai_client_evicts_3_and_4_tuple_keys(self):
        k3 = (VERTEX_URL, "t1", 60.0)
        k4 = (VERTEX_URL, "t1", 60.0, 5)
        other = (VERTEX_URL, "t2", 60.0)
        llm._CLIENT_CACHE[k3] = object()
        llm._CLIENT_CACHE[k4] = object()
        llm._CLIENT_CACHE[other] = object()

        llm._evict_cached_openai_client(VERTEX_URL, "t1")

        self.assertNotIn(k3, llm._CLIENT_CACHE)
        self.assertNotIn(k4, llm._CLIENT_CACHE)
        self.assertIn(other, llm._CLIENT_CACHE)

    def test_config_tunables_defaults_and_refresh_clears_client_cache(self):
        self.assertGreaterEqual(config.MAX_CONCURRENT_PIPELINES, 1)
        self.assertEqual(config.MAX_CONCURRENT_READONLY_JOBS, 5)
        self.assertEqual(config.MAX_QUEUED_JOBS_PER_USER, 3)
        self.assertEqual(config.LLM_MAX_RETRIES, 5)
        for attr in (
            "MAX_CONCURRENT_PIPELINES",
            "MAX_CONCURRENT_READONLY_JOBS",
            "MAX_QUEUED_JOBS_PER_USER",
            "LLM_MAX_RETRIES",
        ):
            self.assertIn(attr, config._REFRESHABLE_ATTRS)

        old_values = {k: getattr(config, k) for k in config._REFRESHABLE_ATTRS}
        llm._CLIENT_CACHE[(VERTEX_URL, "stale", 60.0)] = object()
        try:
            with patch.dict(
                os.environ,
                {
                    "CITATION_MAX_CONCURRENT_PIPELINES": "2",
                    "CITATION_MAX_CONCURRENT_READONLY_JOBS": "7",
                    "CITATION_MAX_QUEUED_JOBS_PER_USER": "4",
                    "CITATION_LLM_MAX_RETRIES": "8",
                },
                clear=False,
            ):
                config._apply_env_settings()
                config._propagate_config_changes(old_values)
                self.assertEqual(config.MAX_CONCURRENT_PIPELINES, 2)
                self.assertEqual(config.MAX_CONCURRENT_READONLY_JOBS, 7)
                self.assertEqual(config.MAX_QUEUED_JOBS_PER_USER, 4)
                self.assertEqual(config.LLM_MAX_RETRIES, 8)
                self.assertEqual(llm._CLIENT_CACHE, {})
        finally:
            refreshed = {k: getattr(config, k) for k in config._REFRESHABLE_ATTRS}
            config._apply_env_settings()
            config._propagate_config_changes(refreshed)


if __name__ == "__main__":
    unittest.main()
