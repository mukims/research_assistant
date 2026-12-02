"""Tests for Vertex AI routing, token refresh, and 401 retry in shared/llm.py."""
from __future__ import annotations

import types
from unittest.mock import ANY, MagicMock, patch

import httpx
import openai
import pytest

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


@pytest.fixture(autouse=True)
def _clean_llm_state(monkeypatch):
    monkeypatch.setattr(config, "VERTEX_PROJECT", "proj-v")
    monkeypatch.setattr(config, "VERTEX_LOCATION", "global")
    llm._UNUSABLE_CLOUD_KEYS.clear()
    yield
    llm._UNUSABLE_CLOUD_KEYS.clear()


def test_maas_id_routes_to_vertex_not_ollama():
    assert llm._infer_backend("gemma-4-26b-a4b-it-maas", None) == "vertex"
    assert llm._infer_backend("google/gemma-4-26b-a4b-it-maas", None) == "vertex"
    assert llm._infer_backend("gemma4:e2b", None) == "ollama"
    assert llm._infer_backend("google/gemma-4-26b-a4b-it-maas", "ollama") == "ollama"


def test_vertex_chat_uses_vertex_url_and_fresh_token():
    client = MagicMock()
    client.chat.completions.create.return_value = _ok_resp("ok")
    with patch.object(vertex_auth, "get_access_token", return_value="t1") as tok_mock, \
         patch.object(llm, "_get_openai_client", return_value=client) as get_client:
        res = llm.chat(MSGS, model=MAAS)
    assert res.content == "ok"
    tok_mock.assert_called_once_with()
    get_client.assert_called_once_with(base_url=VERTEX_URL, api_key="t1", timeout=ANY)


def test_vertex_401_refreshes_once_and_retries():
    client = MagicMock()
    client.chat.completions.create.side_effect = [_auth_error(401), _ok_resp("hi")]
    tokens = iter(["t1", "t2"])
    with patch.object(
        vertex_auth, "get_access_token", side_effect=lambda force_refresh=False: next(tokens)
    ) as tok_mock, patch.object(
        llm, "_get_openai_client", return_value=client
    ) as get_client:
        res = llm.chat(MSGS, model=MAAS)
    assert res.content == "hi"
    tok_mock.assert_any_call(force_refresh=True)
    assert get_client.call_args_list[0].kwargs["api_key"] == "t1"
    assert get_client.call_args_list[1].kwargs["api_key"] == "t2"


def test_vertex_second_401_raises_and_never_blacklists_or_falls_back():
    client = MagicMock()
    client.chat.completions.create.side_effect = [_auth_error(401), _auth_error(401)]
    tokens = iter(["t1", "t2"])
    with patch.object(
        vertex_auth, "get_access_token", side_effect=lambda force_refresh=False: next(tokens)
    ), patch.object(llm, "_get_openai_client", return_value=client), patch.object(
        llm, "_ollama_chat"
    ) as ollama_chat:
        with pytest.raises(openai.AuthenticationError):
            llm.chat(MSGS, model=MAAS)
    assert not llm._UNUSABLE_CLOUD_KEYS
    ollama_chat.assert_not_called()


def test_vertex_stream_retries_when_nothing_yielded():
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
    assert out == ["a", "b"]
    tok_mock.assert_any_call(force_refresh=True)


def test_vertex_stream_does_not_retry_after_first_chunk():
    def _midstream_fail():
        yield _chunk("a")
        raise _auth_error(401)

    client = MagicMock()
    client.chat.completions.create.return_value = _midstream_fail()
    with patch.object(vertex_auth, "get_access_token", return_value="t1") as tok_mock, \
         patch.object(llm, "_get_openai_client", return_value=client), \
         patch.object(llm, "_ollama_stream") as ollama_stream:
        gen = llm.chat_stream(MSGS, model=MAAS)
        assert next(gen) == "a"
        with pytest.raises(openai.AuthenticationError):
            next(gen)
    tok_mock.assert_called_once_with()
    ollama_stream.assert_not_called()


def test_vertex_missing_project_raises_clear_error(monkeypatch):
    monkeypatch.setattr(config, "VERTEX_PROJECT", None)
    with pytest.raises(ValueError, match="VERTEX_PROJECT"):
        llm.chat(MSGS, model=MAAS)


def test_unknown_backend_error_names_vertex():
    with patch.object(llm, "LLM_BACKEND", "bogus"):
        with pytest.raises(ValueError, match="vertex"):
            llm.chat(MSGS, model="custom-unknown")
        with pytest.raises(ValueError, match="vertex"):
            llm.chat_stream(MSGS, model="custom-unknown")
