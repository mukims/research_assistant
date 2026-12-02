"""Tests for Vertex AI routing, token refresh, and 401 retry in shared/llm.py."""
from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()
