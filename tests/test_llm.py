"""Tests for the backend-agnostic LLM layer.

chat_stream() exists so agent 7 can stream without importing a provider SDK.
Both backends must yield plain string deltas and skip the empty frames each
API emits, so agent code sees one contract.
"""

import types
import unittest
from unittest.mock import MagicMock, patch

import research_assistant.shared.llm as llm


def _ollama_chunk(text):
    return types.SimpleNamespace(message=types.SimpleNamespace(content=text))


def _openai_chunk(text):
    delta = types.SimpleNamespace(content=text)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=delta)])


class TestChatStreamOllama(unittest.TestCase):
    def test_yields_content_deltas_in_order(self):
        fake = MagicMock()
        fake.Client.return_value = fake
        fake.chat.return_value = iter(
            [_ollama_chunk("Hel"), _ollama_chunk("lo"), _ollama_chunk("!")]
        )
        with patch.dict("sys.modules", {"ollama": fake}), \
             patch.object(llm, "LLM_BACKEND", "ollama"):
            self.assertEqual(
                list(llm.chat_stream([{"role": "user", "content": "hi"}])),
                ["Hel", "lo", "!"],
            )

    def test_empty_deltas_are_skipped(self):
        fake = MagicMock()
        fake.Client.return_value = fake
        fake.chat.return_value = iter(
            [_ollama_chunk(""), _ollama_chunk("x"), _ollama_chunk(None)]
        )
        with patch.dict("sys.modules", {"ollama": fake}), \
             patch.object(llm, "LLM_BACKEND", "ollama"):
            self.assertEqual(
                list(llm.chat_stream([{"role": "user", "content": "hi"}])), ["x"]
            )

    def test_options_are_forwarded(self):
        """CHAT_OLLAMA_OPTIONS carries flash-attention / KV-cache tuning."""
        fake = MagicMock()
        fake.Client.return_value = fake
        fake.chat.return_value = iter([_ollama_chunk("x")])
        with patch.dict("sys.modules", {"ollama": fake}), \
             patch.object(llm, "LLM_BACKEND", "ollama"):
            list(llm.chat_stream([{"role": "user", "content": "hi"}],
                                 options={"num_ctx": 4096}))
        self.assertEqual(fake.chat.call_args.kwargs["options"], {"num_ctx": 4096})

    def test_default_options_num_ctx_when_omitted(self):
        """chat_stream() defaults options to num_ctx=4096 when omitted."""
        fake = MagicMock()
        fake.Client.return_value = fake
        fake.chat.return_value = iter([_ollama_chunk("x")])
        with patch.dict("sys.modules", {"ollama": fake}), \
             patch.object(llm, "LLM_BACKEND", "ollama"):
            list(llm.chat_stream([{"role": "user", "content": "hi"}]))
        self.assertEqual(fake.chat.call_args.kwargs["options"], {"num_ctx": 4096})


class TestChatStreamOpenAI(unittest.TestCase):
    def test_yields_content_deltas_and_skips_role_only_frames(self):
        stream = [_openai_chunk(None), _openai_chunk("Hi"), _openai_chunk(None)]
        client = MagicMock()
        client.chat.completions.create.return_value = iter(stream)
        module = types.SimpleNamespace(OpenAI=MagicMock(return_value=client))
        with patch.dict("sys.modules", {"openai": module}), \
             patch.object(llm, "LLM_BACKEND", "openai"):
            self.assertEqual(
                list(llm.chat_stream([{"role": "user", "content": "hi"}])), ["Hi"]
            )

    def test_chunk_with_no_choices_is_skipped(self):
        """Some gateways emit a usage-only terminal frame."""
        stream = [types.SimpleNamespace(choices=[]), _openai_chunk("ok")]
        client = MagicMock()
        client.chat.completions.create.return_value = iter(stream)
        module = types.SimpleNamespace(OpenAI=MagicMock(return_value=client))
        with patch.dict("sys.modules", {"openai": module}), \
             patch.object(llm, "LLM_BACKEND", "openai"):
            self.assertEqual(
                list(llm.chat_stream([{"role": "user", "content": "hi"}])), ["ok"]
            )


class TestUnknownBackend(unittest.TestCase):
    def test_raises_eagerly_not_on_first_next(self):
        """A bad backend must fail at the call, not when iteration starts."""
        with patch.object(llm, "LLM_BACKEND", "nope"):
            with self.assertRaises(ValueError):
                llm.chat_stream([{"role": "user", "content": "hi"}])


def _openai_reply(text):
    msg = types.SimpleNamespace(content=text)
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=msg)],
        usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
    )


def _ollama_reply(text):
    return types.SimpleNamespace(
        message=types.SimpleNamespace(content=text),
        prompt_eval_count=1,
        eval_count=1,
    )


class TestChatResultModel(unittest.TestCase):
    """The provider names the model that answered; the judge records it."""

    def _openai(self, reply):
        client = MagicMock()
        client.chat.completions.create.return_value = reply
        module = types.SimpleNamespace(OpenAI=MagicMock(return_value=client))
        with patch.dict("sys.modules", {"openai": module}), \
             patch.object(llm, "LLM_BACKEND", "openai"):
            return llm.chat([{"role": "user", "content": "hi"}])

    def test_openai_result_carries_the_model(self):
        reply = _openai_reply("ok")
        reply.model = "m-001"
        self.assertEqual(self._openai(reply).model, "m-001")

    def test_no_model_in_the_response_is_none(self):
        self.assertIsNone(self._openai(_openai_reply("ok")).model)

    def test_a_non_string_model_is_never_recorded(self):
        """MagicMock responses answer any attribute; that is not a model id."""
        reply = MagicMock()
        reply.choices[0].message.content = "ok"
        self.assertIsNone(self._openai(reply).model)

    def test_ollama_result_carries_the_model(self):
        reply = _ollama_reply("ok")
        reply.model = "gemma4:e2b"
        fake = MagicMock()
        fake.Client.return_value = fake
        fake.chat.return_value = reply
        with patch.dict("sys.modules", {"ollama": fake}), patch.object(llm, "LLM_BACKEND", "ollama"):
            self.assertEqual(llm.chat([{"role": "user", "content": "hi"}]).model, "gemma4:e2b")

    def test_ollama_dict_response_carries_the_model(self):
        fake = MagicMock()
        fake.Client.return_value = fake
        fake.chat.return_value = {"model": "gemma4:e2b", "message": {"content": "ok"}}
        with patch.dict("sys.modules", {"ollama": fake}), patch.object(llm, "LLM_BACKEND", "ollama"):
            result = llm.chat([{"role": "user", "content": "hi"}])
        self.assertEqual((result.content, result.model), ("ok", "gemma4:e2b"))


class TestChatTemperatureOpenAI(unittest.TestCase):
    def _run(self, **kwargs):
        client = MagicMock()
        client.chat.completions.create.return_value = _openai_reply("ok")
        module = types.SimpleNamespace(OpenAI=MagicMock(return_value=client))
        with patch.dict("sys.modules", {"openai": module}), \
             patch.object(llm, "LLM_BACKEND", "openai"):
            llm.chat([{"role": "user", "content": "hi"}], **kwargs)
        return client.chat.completions.create.call_args.kwargs

    def test_temperature_absent_when_not_given(self):
        """The default call must stay byte-for-byte what it is today."""
        self.assertNotIn("temperature", self._run())

    def test_temperature_forwarded(self):
        self.assertEqual(self._run(temperature=0.0)["temperature"], 0.0)

    def test_options_are_ignored_by_openai(self):
        """ollama runtime options have no OpenAI equivalent."""
        self.assertNotIn("options", self._run(options={"num_ctx": 8192}))


class TestChatTemperatureOllama(unittest.TestCase):
    def _run(self, **kwargs):
        fake = MagicMock()
        fake.Client.return_value = fake
        fake.chat.return_value = _ollama_reply("ok")
        with patch.dict("sys.modules", {"ollama": fake}), \
             patch.object(llm, "LLM_BACKEND", "ollama"):
            llm.chat([{"role": "user", "content": "hi"}], **kwargs)
        return fake.chat.call_args.kwargs

    def test_options_absent_when_not_given(self):
        """When options are omitted, ollama receives default options with num_ctx=4096."""
        self.assertEqual(self._run()["options"], {"num_ctx": 4096})

    def test_temperature_lands_inside_options(self):
        self.assertEqual(self._run(temperature=0.0)["options"], {"num_ctx": 4096, "temperature": 0.0})

    def test_options_and_temperature_merge(self):
        merged = self._run(temperature=0.0, options={"num_ctx": 8192})["options"]
        self.assertEqual(merged, {"num_ctx": 8192, "temperature": 0.0})

    def test_caller_options_dict_is_not_mutated(self):
        """A module-level config constant must not grow a temperature key."""
        opts = {"num_ctx": 8192}
        fake = MagicMock()
        fake.Client.return_value = fake
        fake.chat.return_value = _ollama_reply("ok")
        with patch.dict("sys.modules", {"ollama": fake}), \
             patch.object(llm, "LLM_BACKEND", "ollama"):
            llm.chat([{"role": "user", "content": "hi"}], temperature=0.0, options=opts)
        self.assertEqual(opts, {"num_ctx": 8192})


class TestNomicPrefixes(unittest.TestCase):
    """nomic-embed-text expects task prefixes; v1 vectors were made without
    them, so the wrapper applies only under INDEX_VERSION >= 2."""

    def setUp(self):
        llm._embeddings_singleton = None
        self.addCleanup(setattr, llm, "_embeddings_singleton", None)
        self.calls = []
        inner = types.SimpleNamespace(
            embed_documents=lambda texts: (self.calls.append(("docs", list(texts))), [[0.0]] * len(texts))[1],
            embed_query=lambda text: (self.calls.append(("query", text)), [0.0])[1],
        )
        ollama_mod = types.ModuleType("langchain_ollama")
        ollama_mod.OllamaEmbeddings = lambda model: inner
        p = patch.dict("sys.modules", {"langchain_ollama": ollama_mod}); p.start(); self.addCleanup(p.stop)
        p = patch.object(llm, "EMBED_BACKEND", "ollama"); p.start(); self.addCleanup(p.stop)
        p = patch.object(llm, "EMBED_MODEL", "nomic-embed-text"); p.start(); self.addCleanup(p.stop)

    def test_v2_prefixes_documents_and_queries(self):
        with patch.object(llm, "INDEX_VERSION", 2):
            emb = llm.get_embeddings()
            emb.embed_documents(["a", "b"])
            emb.embed_query("q")
        self.assertEqual(self.calls, [("docs", ["search_document: a", "search_document: b"]),
                                      ("query", "search_query: q")])

    def test_v1_is_unprefixed(self):
        with patch.object(llm, "INDEX_VERSION", 1):
            emb = llm.get_embeddings()
            emb.embed_documents(["a"])
            emb.embed_query("q")
        self.assertEqual(self.calls, [("docs", ["a"]), ("query", "q")])

    def test_non_nomic_model_is_unprefixed_even_on_v2(self):
        with patch.object(llm, "INDEX_VERSION", 2), patch.object(llm, "EMBED_MODEL", "mxbai-embed-large"):
            emb = llm.get_embeddings()
            emb.embed_query("q")
        self.assertEqual(self.calls, [("query", "q")])


class TestChatStreamTemperature(unittest.TestCase):
    def test_ollama_gets_temperature_in_a_copied_options_dict(self):
        fake = MagicMock()
        fake.Client.return_value = fake
        fake.chat.return_value = iter([_ollama_chunk("x")])
        opts = {"num_ctx": 4096}
        with patch.dict("sys.modules", {"ollama": fake}), patch.object(llm, "LLM_BACKEND", "ollama"):
            list(llm.chat_stream([{"role": "user", "content": "q"}], options=opts, temperature=0.3))
        sent = fake.chat.call_args.kwargs["options"]
        self.assertEqual(sent, {"num_ctx": 4096, "temperature": 0.3})
        self.assertEqual(opts, {"num_ctx": 4096})  # caller's dict untouched

    def test_ollama_without_temperature_sends_options_as_is(self):
        fake = MagicMock()
        fake.Client.return_value = fake
        fake.chat.return_value = iter([_ollama_chunk("x")])
        with patch.dict("sys.modules", {"ollama": fake}), patch.object(llm, "LLM_BACKEND", "ollama"):
            list(llm.chat_stream([{"role": "user", "content": "q"}], options={"num_ctx": 8192}))
        self.assertEqual(fake.chat.call_args.kwargs["options"], {"num_ctx": 8192})

    def test_openai_gets_temperature(self):
        fake_openai = MagicMock()
        client = fake_openai.OpenAI.return_value
        client.chat.completions.create.return_value = iter([_openai_chunk("x")])
        with patch.dict("sys.modules", {"openai": fake_openai}), patch.object(llm, "LLM_BACKEND", "openai"):
            list(llm.chat_stream([{"role": "user", "content": "q"}], temperature=0.3))
        self.assertEqual(client.chat.completions.create.call_args.kwargs["temperature"], 0.3)


class TestOllamaTimeout(unittest.TestCase):
    """A stuck local model must not hang a pipeline job forever (only one job
    runs at a time, so a hang blocks everything): every Ollama call goes
    through a Client that carries CITATION_OLLAMA_TIMEOUT."""

    def test_ollama_calls_carry_a_timeout(self):
        fake = MagicMock()
        fake.Client.return_value.chat.return_value = _ollama_reply("ok")
        with patch.dict("sys.modules", {"ollama": fake}):
            llm.chat([{"role": "user", "content": "hi"}], backend="ollama")
        fake.Client.assert_called_once_with(host=llm._ollama_host(), timeout=600)
        fake.Client.return_value.chat.assert_called_once()

    def test_streaming_carries_the_timeout_too(self):
        fake = MagicMock()
        fake.Client.return_value.chat.return_value = iter([_ollama_chunk("x")])
        with patch.dict("sys.modules", {"ollama": fake}), patch.object(llm, "LLM_BACKEND", "ollama"):
            list(llm.chat_stream([{"role": "user", "content": "hi"}]))
        fake.Client.assert_called_once_with(host=llm._ollama_host(), timeout=600)

    def test_model_listing_carries_the_timeout_too(self):
        fake = MagicMock()
        fake.Client.return_value.list.return_value = {"models": [{"name": "gemma4:e2b"}]}
        with patch.dict("sys.modules", {"ollama": fake}):
            self.assertEqual(llm.list_ollama_models(), ["gemma4:e2b"])
        fake.Client.assert_called_once_with(host=llm._ollama_host(), timeout=600)

    def test_one_client_is_reused_across_calls(self):
        fake = MagicMock()
        fake.Client.return_value.chat.return_value = _ollama_reply("ok")
        with patch.dict("sys.modules", {"ollama": fake}):
            llm.chat([{"role": "user", "content": "a"}], backend="ollama")
            llm.chat([{"role": "user", "content": "b"}], backend="ollama")
        fake.Client.assert_called_once()

    def test_timeout_follows_the_configured_value(self):
        fake = MagicMock()
        fake.Client.return_value.chat.return_value = _ollama_reply("ok")
        with patch.dict("sys.modules", {"ollama": fake}), \
             patch.object(llm, "OLLAMA_REQUEST_TIMEOUT", 42):
            llm.chat([{"role": "user", "content": "hi"}], backend="ollama")
        fake.Client.assert_called_once_with(host=llm._ollama_host(), timeout=42)


class TestCloudToOllamaFallback(unittest.TestCase):
    def setUp(self):
        llm._UNUSABLE_CLOUD_KEYS.clear()
        self.addCleanup(llm._UNUSABLE_CLOUD_KEYS.clear)

    def test_falls_back_to_ollama_on_depleted_gemini_credits_and_caches_trip(self):
        err_402 = RuntimeError("Error code: 402 - Your prepayment credits are depleted.")
        with patch.object(llm, "LLM_BACKEND", "openai"), \
             patch.object(llm, "GEMINI_API_KEY", "depleted-key-123"), \
             patch.object(llm, "OPENAI_API_KEY", "depleted-key-123"), \
             patch.object(llm, "_openai_chat", side_effect=err_402) as mock_cloud, \
             patch.object(llm, "list_ollama_models", return_value=["gemma4:e2b"]), \
             patch.object(llm, "_ollama_chat", return_value=llm.ChatResult(content="local reply", model="gemma4:e2b")) as mock_local:
            r1 = llm.chat([{"role": "user", "content": "q1"}], model="gemini-3.5-flash-lite")
            r2 = llm.chat([{"role": "user", "content": "q2"}], model="gemini-3.5-flash-lite")

        self.assertEqual(r1.content, "local reply")
        self.assertEqual(r2.content, "local reply")
        # First call tried cloud and tripped the billing circuit-breaker; second went straight to Ollama
        self.assertEqual(mock_cloud.call_count, 1)
        self.assertEqual(mock_local.call_count, 2)

    def test_falls_back_to_ollama_when_api_key_missing(self):
        err_missing = RuntimeError("The api_key client option must be set")
        with patch.object(llm, "LLM_BACKEND", "openai"), \
             patch.object(llm, "GEMINI_API_KEY", None), \
             patch.object(llm, "OPENAI_API_KEY", None), \
             patch.object(llm, "_openai_chat", side_effect=err_missing), \
             patch.object(llm, "list_ollama_models", return_value=["qwen2.5:7b"]), \
             patch.object(llm, "_ollama_chat", return_value=llm.ChatResult(content="fallback ok", model="qwen2.5:7b")) as mock_local:
            res = llm.chat([{"role": "user", "content": "hello"}])

        self.assertEqual(res.content, "fallback ok")
        self.assertEqual(mock_local.call_args.args[1], "qwen2.5:7b")

    def test_reraises_original_cloud_error_when_ollama_also_unavailable(self):
        err_cloud = RuntimeError("Error code: 402 - credits are depleted")
        with patch.object(llm, "LLM_BACKEND", "openai"), \
             patch.object(llm, "_openai_chat", side_effect=err_cloud), \
             patch.object(llm, "list_ollama_models", return_value=[]), \
             patch.object(llm, "_ollama_chat", side_effect=ConnectionRefusedError("Ollama down")):
            with self.assertRaises(RuntimeError) as ctx:
                llm.chat([{"role": "user", "content": "hello"}])
            self.assertIn("402", str(ctx.exception))

    def test_stream_falls_back_to_ollama_before_first_chunk(self):
        def failing_stream(*args, **kwargs):
            raise RuntimeError("Error code: 402 - credits are depleted")
            yield  # pragma: no cover

        with patch.object(llm, "LLM_BACKEND", "openai"), \
             patch.object(llm, "_openai_stream", side_effect=failing_stream), \
             patch.object(llm, "list_ollama_models", return_value=["gemma4:e2b"]), \
             patch.object(llm, "_ollama_stream", return_value=iter(["local ", "stream"])):
            chunks = list(llm.chat_stream([{"role": "user", "content": "hi"}]))

        self.assertEqual(chunks, ["local ", "stream"])


if __name__ == "__main__":
    unittest.main()
