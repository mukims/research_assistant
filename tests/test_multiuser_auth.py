"""Tests for shared-password + named user auth, Switch user session clearing,
and cloud multi-user UI guardrails (sidebar badge, GROBID controls, Metrics tab).
"""
from __future__ import annotations

import base64
import os
import sys
import threading
import types
import unittest
from unittest.mock import PropertyMock, patch

from research_assistant import config
from research_assistant.shared import pipeline_status, run_jobs
from research_assistant.ui import common
from tests.app_harness import HAVE_STREAMLIT, run_page


def _run_app_test(at):
    """Run an AppTest with clean singleton DG form state and restore sys.modules['__main__']."""
    try:
        from streamlit.delta_generator_singletons import context_dg_stack, get_dg_singleton_instance

        inst = get_dg_singleton_instance()
        for dg in (getattr(inst, "main_dg", None), getattr(inst, "sidebar_dg", None), getattr(inst, "event_dg", None)):
            if dg is not None and hasattr(dg, "_form_data"):
                dg._form_data = None
        context_dg_stack.set((inst.main_dg,))
    except Exception:
        pass
    main = sys.modules["__main__"]
    try:
        at.run()
    finally:
        sys.modules["__main__"] = main
    return at


def _auth_gate_script():
    import streamlit as st
    from research_assistant.ui import common

    ok = common._check_auth()
    st.session_state["_auth_ok"] = ok


def _sidebar_badge_script():
    import streamlit as st
    from research_assistant.ui import common

    with st.sidebar:
        common._render_sidebar_user_badge()


def _auth_and_sidebar_script():
    import streamlit as st
    from research_assistant.ui import common

    ok = common._check_auth()
    st.session_state["_auth_ok"] = ok
    if ok:
        with st.sidebar:
            common._render_sidebar_user_badge()


def _grobid_controls_script():
    from research_assistant.ui import grobid as ui_grobid

    ui_grobid._render_grobid_controls()


def _grobid_notice_script():
    from research_assistant.ui import grobid as ui_grobid

    ui_grobid._render_docker_fallback_notice()


def _metrics_tab_script():
    from research_assistant.ui import metrics_tab

    metrics_tab.render_metrics_tab()


def _corpus_tab_script():
    from research_assistant.ui import corpus_tab

    corpus_tab.render_corpus_tab(chunks=0, papers=0)


class TestMultiuserHelpers(unittest.TestCase):
    def test_normalise_user_name_trims_collapses_and_truncates(self):
        slug, display = common.normalise_user_name("  Alice   Smith  ")
        self.assertEqual(slug, "alice-smith")
        self.assertEqual(display, "Alice Smith")

        slug2, display2 = common.normalise_user_name("Dr. J. O'Connor-van der Berg")
        self.assertEqual(slug2, "dr-j-o-connor-van-der-berg")
        self.assertEqual(display2, "Dr. J. O'Connor-van der Berg")

        # Long display (>40) and slug (>32) where 32nd char would be a hyphen
        raw_long = "a" * 31 + " " + "b" * 20
        slug_long, display_long = common.normalise_user_name(raw_long)
        self.assertEqual(len(display_long), 40)
        self.assertEqual(slug_long, "a" * 31)
        self.assertFalse(slug_long.endswith("-"))
        self.assertLessEqual(len(slug_long), 32)

    def test_normalise_user_name_rejects_blank_and_punctuation_only(self):
        for raw in ("", "   ", "\t\n", "---", "!!!", "@#$%^&*()"):
            with self.subTest(raw=raw):
                slug, _display = common.normalise_user_name(raw)
                self.assertEqual(slug, "")

    def test_is_cloud_multiuser_mode(self):
        with patch.dict(os.environ, {}, clear=False), patch.object(config, "LLM_BACKEND", "ollama"):
            os.environ.pop("K_SERVICE", None)
            self.assertFalse(common.is_cloud_multiuser_mode())

        with patch.dict(os.environ, {"K_SERVICE": "marvin-srv"}, clear=False), patch.object(
            config, "LLM_BACKEND", "ollama"
        ):
            self.assertTrue(common.is_cloud_multiuser_mode())

        with patch.dict(os.environ, {}, clear=False), patch.object(config, "LLM_BACKEND", "vertex"):
            os.environ.pop("K_SERVICE", None)
            self.assertTrue(common.is_cloud_multiuser_mode())

    def test_get_current_user_defaults_and_reads_session_state(self):
        fake_st = types.SimpleNamespace(session_state={})
        with patch.object(common, "st", fake_st):
            self.assertEqual(common.get_current_user(), ("local", "Local User"))

            fake_st.session_state["current_user"] = "alice-smith"
            fake_st.session_state["current_user_display"] = "Alice Smith"
            self.assertEqual(common.get_current_user(), ("alice-smith", "Alice Smith"))

            fake_st.session_state["current_user_display"] = ""
            self.assertEqual(common.get_current_user(), ("alice-smith", "alice-smith"))


class TestAuthCookieCrypto(unittest.TestCase):
    def test_cookie_roundtrip_and_never_embeds_raw_password(self):
        secret = "super-sensitive-team-passphrase-99"
        token = common.create_auth_cookie(
            "alice-smith",
            "Alice Smith",
            secret,
            ttl_seconds=common.AUTH_COOKIE_TTL_SECONDS,
            now=1_700_000_000,
        )
        self.assertNotIn(secret, token)
        payload_b64, _sig = token.split(".", 1)
        padded = payload_b64 + ("=" * (-len(payload_b64) % 4))
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        self.assertNotIn(secret, decoded)

        verified = common.verify_auth_cookie(token, secret, now=1_700_000_000 + 3600)
        self.assertEqual(verified, ("alice-smith", "Alice Smith"))

    def test_cookie_rejects_tampered_payload_signature_rotated_secret_and_expiry(self):
        secret = "team-secret-v1"
        issued = 1_700_000_000
        token = common.create_auth_cookie(
            "alice-smith",
            "Alice Smith",
            secret,
            ttl_seconds=600,
            now=issued,
        )
        payload_b64, sig = token.split(".", 1)

        # Valid 1s before expiry; rejected at exact expiry and after
        self.assertEqual(
            common.verify_auth_cookie(token, secret, now=issued + 599),
            ("alice-smith", "Alice Smith"),
        )
        self.assertIsNone(common.verify_auth_cookie(token, secret, now=issued + 600))
        self.assertIsNone(common.verify_auth_cookie(token, secret, now=issued + 9999))

        # Rotated APP_PASSWORD invalidates existing cookies
        self.assertIsNone(common.verify_auth_cookie(token, "team-secret-v2", now=issued + 10))

        # Tampered signature rejected
        flipped_char = "0" if sig[-1] != "0" else "1"
        tampered_sig_token = f"{payload_b64}.{sig[:-1]}{flipped_char}"
        self.assertIsNone(common.verify_auth_cookie(tampered_sig_token, secret, now=issued + 10))

        # Tampered payload with original signature rejected
        other_token = common.create_auth_cookie("bob-jones", "Bob Jones", secret, ttl_seconds=600, now=issued)
        other_payload_b64, _ = other_token.split(".", 1)
        forged = f"{other_payload_b64}.{sig}"
        self.assertIsNone(common.verify_auth_cookie(forged, secret, now=issued + 10))

        # Malformed inputs rejected safely
        for bad in (None, "", "   ", "not-a-token", "abc.def", f"{payload_b64}.{'z' * 64}"):
            with self.subTest(bad=bad):
                self.assertIsNone(common.verify_auth_cookie(bad, secret, now=issued + 10))

        with self.assertRaises(ValueError):
            common._build_cookie_iframe_html("bad;injected=1", 600)


@unittest.skipUnless(HAVE_STREAMLIT, "needs streamlit")
class TestLoginAndSwitchUser(unittest.TestCase):
    def test_check_auth_returns_true_when_password_unset(self):
        from streamlit.testing.v1 import AppTest

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("APP_PASSWORD", None)
            at = _run_app_test(AppTest.from_function(_auth_gate_script))

        self.assertEqual([e.value for e in at.exception], [])
        self.assertTrue(at.session_state["_auth_ok"])
        self.assertEqual(len(at.text_input), 0)

    def test_check_auth_requires_valid_name_and_env_password(self):
        from streamlit.testing.v1 import AppTest

        with patch.dict(os.environ, {"APP_PASSWORD": "team-secret"}, clear=False):
            at = _run_app_test(AppTest.from_function(_auth_gate_script))
            self.assertFalse(at.session_state["_auth_ok"])
            self.assertEqual([ti.label for ti in at.text_input], ["Your Name", "Access Code"])

            # Blank name with right password -> rejected
            at.text_input[0].set_value("   ")
            at.text_input[1].set_value("team-secret")
            at.button[0].click()
            at = _run_app_test(at)
            self.assertFalse(at.session_state["_auth_ok"])
            self.assertTrue(at.error)

            # Punctuation-only name with right password -> rejected
            at.text_input[0].set_value("---!!!")
            at.text_input[1].set_value("team-secret")
            at.button[0].click()
            at = _run_app_test(at)
            self.assertFalse(at.session_state["_auth_ok"])
            self.assertTrue(at.error)

            # Valid name with wrong password -> rejected
            at.text_input[0].set_value("Alice Smith")
            at.text_input[1].set_value("wrong-pass")
            at.button[0].click()
            at = _run_app_test(at)
            self.assertFalse(at.session_state["_auth_ok"])
            self.assertTrue(at.error)

            # Valid name with right password -> authenticated
            at.text_input[0].set_value("  Alice   Smith  ")
            at.text_input[1].set_value("team-secret")
            at.button[0].click()
            at = _run_app_test(at)
            self.assertEqual([e.value for e in at.exception], [])
            self.assertTrue(at.session_state["_auth_ok"])
            self.assertTrue(at.session_state["authenticated"])
            self.assertEqual(at.session_state["current_user"], "alice-smith")
            self.assertEqual(at.session_state["current_user_display"], "Alice Smith")

    def test_check_auth_requires_current_user_even_if_authenticated_flag_set(self):
        from streamlit.testing.v1 import AppTest

        with patch.dict(os.environ, {"APP_PASSWORD": "team-secret"}, clear=False):
            at = AppTest.from_function(_auth_gate_script)
            at.session_state["authenticated"] = True
            at = _run_app_test(at)
            self.assertFalse(at.session_state["_auth_ok"])
            self.assertEqual([ti.label for ti in at.text_input], ["Your Name", "Access Code"])

    def test_check_auth_supports_streamlit_secrets_password(self):
        from streamlit.testing.v1 import AppTest

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("APP_PASSWORD", None)
            at = AppTest.from_function(_auth_gate_script)
            at.secrets["password"] = "secret-from-toml"
            at = _run_app_test(at)
            self.assertFalse(at.session_state["_auth_ok"])

            at.text_input[0].set_value("Bob Jones")
            at.text_input[1].set_value("secret-from-toml")
            at.button[0].click()
            at = _run_app_test(at)
            self.assertTrue(at.session_state["_auth_ok"])
            self.assertEqual(at.session_state["current_user"], "bob-jones")
            self.assertEqual(at.session_state["current_user_display"], "Bob Jones")

    def test_sidebar_badge_hidden_in_local_unauthenticated_mode(self):
        from streamlit.testing.v1 import AppTest

        with patch.dict(os.environ, {}, clear=False), patch.object(config, "LLM_BACKEND", "ollama"):
            os.environ.pop("K_SERVICE", None)
            at = _run_app_test(AppTest.from_function(_sidebar_badge_script))

        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(len(at.sidebar.subheader), 0)
        self.assertEqual(len(at.sidebar.markdown), 0)
        self.assertEqual(len(at.sidebar.button), 0)

    def test_switch_user_clears_session_state_without_cancelling_server_jobs(self):
        from streamlit.testing.v1 import AppTest

        gate = threading.Event()
        job_id = "auth-switch-job-1"
        run_jobs.remove_job(job_id)

        def _bg_runner():
            gate.wait(timeout=5)
            return {"status": "done"}

        job = run_jobs.start_job(job_id, "Alice running job", _bg_runner, origin="audit")
        self.addCleanup(gate.set)
        self.addCleanup(run_jobs.remove_job, job_id)

        at = AppTest.from_function(_sidebar_badge_script)
        at.session_state["authenticated"] = True
        at.session_state["current_user"] = "alice-smith"
        at.session_state["current_user_display"] = "Alice Smith"
        at.session_state["active_job"] = job_id
        at.session_state["active_job_origin"] = "audit"
        at.session_state["audit_result"] = {"ok": True}
        at.session_state["audit_query"] = "seed.pdf"
        at.session_state["build_result"] = {"ok": True}
        at.session_state["build_query"] = "q"
        at.session_state["idea_result"] = {"ok": True}
        at.session_state["idea_query"] = "idea"
        at.session_state["idea_prefilled_query"] = "prefill"
        at.session_state["batch_result"] = {"results": []}
        at.session_state["verification:draft.txt"] = {"verdict": "Supported"}
        at.session_state["chat_agent"] = object()
        at.session_state["chat_scratchpad"] = ["msg"]
        at.session_state["chat_pending_query"] = "pending"
        at.session_state["latest_transfer_result"] = {"best": 1}
        at.session_state["transfer_prefilled_query"] = "tq"
        at.session_state["planner_active_graph"] = {"nodes": []}
        at.session_state["planner_last_report"] = "rep"
        at.session_state["processed_upload_paper_1"] = "path.pdf"
        at.session_state["chat_model"] = "some-model"
        at.session_state["llm_backend"] = "vertex"
        at.session_state["show_team_runs_audit"] = True
        at.session_state["recent_runs_audit"] = ["r1"]
        at.query_params["job"] = job_id

        with patch.dict(os.environ, {}, clear=False), patch.object(config, "LLM_BACKEND", "ollama"):
            os.environ.pop("K_SERVICE", None)
            at = _run_app_test(at)
            self.assertEqual([e.value for e in at.exception], [])
            self.assertEqual(len(at.sidebar.subheader), 0)
            self.assertIn("Alice Smith", " ".join(m.value for m in at.sidebar.markdown))
            switch_btn = next(b for b in at.sidebar.button if b.label == "Switch user")

            with patch.object(run_jobs, "cancel_job", wraps=run_jobs.cancel_job) as cancel_spy, \
                 patch.object(pipeline_status, "request_cancel", wraps=pipeline_status.request_cancel) as req_cancel_spy:
                switch_btn.click()
                at = _run_app_test(at)
                cancel_spy.assert_not_called()
                req_cancel_spy.assert_not_called()

        self.assertEqual([e.value for e in at.exception], [])
        for cleared_key in (
            "authenticated",
            "current_user",
            "current_user_display",
            "active_job",
            "active_job_origin",
            "audit_result",
            "audit_query",
            "build_result",
            "build_query",
            "idea_result",
            "idea_query",
            "idea_prefilled_query",
            "batch_result",
            "verification:draft.txt",
            "chat_agent",
            "chat_scratchpad",
            "chat_pending_query",
            "latest_transfer_result",
            "transfer_prefilled_query",
            "planner_active_graph",
            "planner_last_report",
            "processed_upload_paper_1",
            "chat_model",
            "llm_backend",
            "show_team_runs_audit",
            "recent_runs_audit",
        ):
            self.assertNotIn(cleared_key, at.session_state)
        self.assertNotIn("job", at.query_params)
        self.assertTrue(at.session_state["_logged_out_clear_cookie"])
        self.assertEqual(job.state, "running")
        gate.set()
        if job.thread is not None:
            job.thread.join(timeout=5)
        self.assertEqual(job.state, "done")

    def test_login_issues_pending_cookie_and_refresh_auto_restores_session(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        emitted: list[tuple[str, int]] = []
        real_emit = common._emit_cookie_iframe
        with patch.dict(os.environ, {"APP_PASSWORD": "team-secret"}, clear=False), \
             patch.object(
                 common,
                 "_emit_cookie_iframe",
                 side_effect=lambda val, ttl: (emitted.append((val, ttl)), real_emit(val, ttl))[1],
             ):
            at = _run_app_test(AppTest.from_function(_auth_gate_script))
            self.assertFalse(at.session_state["_auth_ok"])
            self.assertEqual(emitted, [])

            at.text_input[0].set_value("Alice Smith")
            at.text_input[1].set_value("team-secret")
            at.button[0].click()
            at = _run_app_test(at)
            self.assertEqual([e.value for e in at.exception], [])
            self.assertTrue(at.session_state["_auth_ok"])
            issued_token = at.session_state["_pending_auth_cookie"]
            self.assertEqual(
                common.verify_auth_cookie(issued_token, "team-secret"),
                ("alice-smith", "Alice Smith"),
            )
            self.assertEqual(emitted, [(issued_token, common.AUTH_COOKIE_TTL_SECONDS)])

        # Simulate browser refresh (brand-new AppTest session carrying st.context.cookies)
        with patch.dict(os.environ, {"APP_PASSWORD": "team-secret"}, clear=False), \
             patch.object(
                 type(st.context),
                 "cookies",
                 new_callable=PropertyMock,
                 return_value={common.AUTH_COOKIE_NAME: issued_token},
             ):
            at_refresh = _run_app_test(AppTest.from_function(_auth_gate_script))

        self.assertEqual([e.value for e in at_refresh.exception], [])
        self.assertTrue(at_refresh.session_state["_auth_ok"])
        self.assertTrue(at_refresh.session_state["authenticated"])
        self.assertEqual(at_refresh.session_state["current_user"], "alice-smith")
        self.assertEqual(at_refresh.session_state["current_user_display"], "Alice Smith")
        self.assertEqual(len(at_refresh.text_input), 0)

    def test_rotated_password_rejects_old_cookie_and_clears_browser_cookie(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        old_token = common.create_auth_cookie("alice-smith", "Alice Smith", "old-team-secret")
        emitted: list[tuple[str, int]] = []
        real_emit = common._emit_cookie_iframe
        with patch.dict(os.environ, {"APP_PASSWORD": "new-rotated-secret"}, clear=False), \
             patch.object(
                 type(st.context),
                 "cookies",
                 new_callable=PropertyMock,
                 return_value={common.AUTH_COOKIE_NAME: old_token},
             ), \
             patch.object(
                 common,
                 "_emit_cookie_iframe",
                 side_effect=lambda val, ttl: (emitted.append((val, ttl)), real_emit(val, ttl))[1],
             ):
            at = _run_app_test(AppTest.from_function(_auth_gate_script))

        self.assertEqual([e.value for e in at.exception], [])
        self.assertFalse(at.session_state["_auth_ok"])
        self.assertEqual([ti.label for ti in at.text_input], ["Your Name", "Access Code"])
        self.assertEqual(emitted, [("", 0)])

    def test_switch_user_blocks_stale_websocket_cookie_and_allows_relogin(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        alice_token = common.create_auth_cookie("alice-smith", "Alice Smith", "team-secret")
        with patch.dict(os.environ, {"APP_PASSWORD": "team-secret"}, clear=False), \
             patch.object(
                 type(st.context),
                 "cookies",
                 new_callable=PropertyMock,
                 return_value={common.AUTH_COOKIE_NAME: alice_token},
             ):
            # Initial page load auto-logs Alice in from cookie
            at = _run_app_test(AppTest.from_function(_auth_and_sidebar_script))
            self.assertEqual([e.value for e in at.exception], [])
            self.assertTrue(at.session_state["_auth_ok"])
            self.assertEqual(at.session_state["current_user"], "alice-smith")

            # Clicking Switch user on the SAME WebSocket (where st.context.cookies still holds alice_token)
            # must NOT auto-re-authenticate Alice; it must show the login form and emit Max-Age=0 clear iframe.
            switch_btn = next(b for b in at.sidebar.button if b.label == "Switch user")
            switch_btn.click()
            at = _run_app_test(at)
            self.assertEqual([e.value for e in at.exception], [])
            self.assertFalse(at.session_state["_auth_ok"])
            self.assertTrue(at.session_state["_logged_out_clear_cookie"])
            self.assertEqual([ti.label for ti in at.text_input], ["Your Name", "Access Code"])

            # Now Bob signs in on that same page -> authenticated as Bob with Bob's new cookie queued
            at.text_input[0].set_value("Bob Jones")
            at.text_input[1].set_value("team-secret")
            at.button[0].click()
            at = _run_app_test(at)
            self.assertEqual([e.value for e in at.exception], [])
            self.assertTrue(at.session_state["_auth_ok"])
            self.assertNotIn("_logged_out_clear_cookie", at.session_state)
            self.assertEqual(at.session_state["current_user"], "bob-jones")
            self.assertEqual(at.session_state["current_user_display"], "Bob Jones")
            bob_token = at.session_state["_pending_auth_cookie"]
            self.assertEqual(
                common.verify_auth_cookie(bob_token, "team-secret"),
                ("bob-jones", "Bob Jones"),
            )


@unittest.skipUnless(HAVE_STREAMLIT, "needs streamlit")
class TestCloudUIGuardrails(unittest.TestCase):
    def test_grobid_controls_hide_stop_restart_start_in_vertex_cloud_mode(self):
        from streamlit.testing.v1 import AppTest
        from research_assistant.agents.grobid_controller import GrobidAgent, GrobidStatus
        from research_assistant.ui import grobid as ui_grobid

        scenarios = [
            ("RUNNING", True, True),
            ("RUNNING", False, True),
            ("STARTING", False, False),
            ("STOPPED", False, False),
            ("ERROR", False, False),
        ]
        for state, docker_ok, alive in scenarios:
            with self.subTest(state=state, docker_ok=docker_ok, alive=alive):
                ui_grobid._clear_grobid_cache()
                status = GrobidStatus(
                    is_alive=alive,
                    state=state,
                    message="status",
                    server_url="http://localhost:8070",
                    docker_available=docker_ok,
                    container_name="grobid",
                )
                with patch.dict(os.environ, {}, clear=False), \
                     patch.object(config, "LLM_BACKEND", "vertex"), \
                     patch.object(GrobidAgent, "check_status", return_value=status):
                    os.environ.pop("K_SERVICE", None)
                    at = _run_app_test(AppTest.from_function(_grobid_controls_script))

                labels = [b.label for b in at.button]
                self.assertIn("Check service health", labels)
                self.assertNotIn("⏹️ Stop", labels)
                self.assertNotIn("🔄 Restart", labels)
                self.assertNotIn("▶️ Start GROBID", labels)

    def test_grobid_controls_keep_stop_restart_start_in_local_mode(self):
        from streamlit.testing.v1 import AppTest
        from research_assistant.agents.grobid_controller import GrobidAgent, GrobidStatus
        from research_assistant.ui import grobid as ui_grobid

        ui_grobid._clear_grobid_cache()
        running = GrobidStatus(
            is_alive=True,
            state="RUNNING",
            message="ok",
            server_url="http://localhost:8070",
            docker_available=True,
            container_name="grobid",
        )
        with patch.dict(os.environ, {}, clear=False), \
             patch.object(config, "LLM_BACKEND", "ollama"), \
             patch.object(GrobidAgent, "check_status", return_value=running):
            os.environ.pop("K_SERVICE", None)
            at = _run_app_test(AppTest.from_function(_grobid_controls_script))
        labels = [b.label for b in at.button]
        self.assertIn("⏹️ Stop", labels)
        self.assertIn("🔄 Restart", labels)

        ui_grobid._clear_grobid_cache()
        stopped = GrobidStatus(
            is_alive=False,
            state="STOPPED",
            message="stopped",
            server_url="http://localhost:8070",
            docker_available=True,
            container_name="grobid",
        )
        with patch.dict(os.environ, {}, clear=False), \
             patch.object(config, "LLM_BACKEND", "ollama"), \
             patch.object(GrobidAgent, "check_status", return_value=stopped):
            os.environ.pop("K_SERVICE", None)
            at = _run_app_test(AppTest.from_function(_grobid_controls_script))
        self.assertIn("▶️ Start GROBID", [b.label for b in at.button])

    def test_grobid_fallback_notice_uses_sidecar_info_in_vertex_mode(self):
        from streamlit.testing.v1 import AppTest
        from research_assistant.ui import grobid as ui_grobid

        ui_grobid._clear_grobid_cache()
        with patch.dict(os.environ, {}, clear=False), \
             patch.object(config, "LLM_BACKEND", "vertex"), \
             patch.object(ui_grobid, "_check_docker_and_grobid", return_value=(False, False)):
            os.environ.pop("K_SERVICE", None)
            at = _run_app_test(AppTest.from_function(_grobid_notice_script))

        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(len(at.warning), 0)
        self.assertEqual(len(at.info), 1)
        self.assertIn("GROBID sidecar is not running", at.info[0].value)

    def test_metrics_tab_hides_clear_live_log_in_cloud_multiuser_mode(self):
        from streamlit.testing.v1 import AppTest
        from research_assistant.ui import metrics_tab

        snapshot = {
            "fetch": {"success_rate": None, "downloaded": 0, "failed": 0},
            "corpus": {"ingested_docs": 0, "extracted_citations": 0},
            "task_planner": {"runs": 0, "total_tasks": 0},
            "auditor_eval": None,
        }
        with patch.dict(os.environ, {}, clear=False), \
             patch.object(config, "LLM_BACKEND", "vertex"), \
             patch.object(metrics_tab, "load_events", return_value=[]), \
             patch.object(metrics_tab, "collect_system_snapshot", return_value=snapshot):
            os.environ.pop("K_SERVICE", None)
            at = _run_app_test(AppTest.from_function(_metrics_tab_script))

        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual([s.label for s in at.selectbox], ["Time window"])
        self.assertEqual([b.label for b in at.button], ["Refresh"])

        with patch.dict(os.environ, {}, clear=False), \
             patch.object(config, "LLM_BACKEND", "ollama"), \
             patch.object(metrics_tab, "load_events", return_value=[]), \
             patch.object(metrics_tab, "collect_system_snapshot", return_value=snapshot):
            os.environ.pop("K_SERVICE", None)
            at_local = _run_app_test(AppTest.from_function(_metrics_tab_script))

        self.assertEqual([e.value for e in at_local.exception], [])
        self.assertEqual([b.label for b in at_local.button], ["Refresh", "Clear live log"])

    def test_corpus_tab_hides_local_directory_in_cloud_multiuser_mode(self):
        from streamlit.testing.v1 import AppTest
        from research_assistant.shared import manifest

        cloud_cases = [
            ("vertex_backend", {"K_SERVICE": None}, "vertex"),
            ("k_service_env", {"K_SERVICE": "marvin-srv"}, "ollama"),
        ]
        for case_name, env_delta, backend in cloud_cases:
            with self.subTest(case=case_name):
                with patch.dict(os.environ, {}, clear=False), \
                     patch.object(config, "LLM_BACKEND", backend), \
                     patch.object(manifest, "load", return_value={}):
                    for k, v in env_delta.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
                    at = _run_app_test(AppTest.from_function(_corpus_tab_script))
                    self.assertEqual([e.value for e in at.exception], [])
                    tab_labels = [t.label for t in at.tabs]
                    self.assertEqual(
                        tab_labels,
                        ["Multi-file / ZIP upload", "Paste DOIs / arXiv IDs / URLs"],
                    )
                    self.assertNotIn("Scan local directory", tab_labels)
                    self.assertNotIn("Local folder path on machine", [ti.label for ti in at.text_input])

                    ingest_btn = next(b for b in at.button if b.label == "Add to shared library")
                    ingest_btn.click()
                    at = _run_app_test(at)
                    self.assertEqual([e.value for e in at.exception], [])
                    self.assertEqual(len(at.warning), 1)

    def test_corpus_tab_keeps_local_directory_in_local_mode(self):
        from streamlit.testing.v1 import AppTest
        from research_assistant.shared import manifest

        with patch.dict(os.environ, {}, clear=False), \
             patch.object(config, "LLM_BACKEND", "ollama"), \
             patch.object(manifest, "load", return_value={}):
            os.environ.pop("K_SERVICE", None)
            at = _run_app_test(AppTest.from_function(_corpus_tab_script))

        self.assertEqual([e.value for e in at.exception], [])
        tab_labels = [t.label for t in at.tabs]
        self.assertEqual(
            tab_labels,
            [
                "Multi-file / ZIP upload",
                "Scan local directory",
                "Paste DOIs / arXiv IDs / URLs",
            ],
        )
        self.assertIn("Local folder path on machine", [ti.label for ti in at.text_input])

    def test_app_page_vertex_cloud_guardrails_and_sidebar_subheaders(self):
        page = run_page(
            before="""
            config.LLM_BACKEND = "vertex"
            """,
            after="""
            out["sidebar_buttons"] = [b.label for b in at.sidebar.button]
            out["all_buttons"] = [b.label for b in at.button]
            """,
        )
        self.assertEqual(page["exceptions"], [])
        self.assertEqual(
            page["sidebar_subheaders"],
            ["My runs", "Shared library", "System health"],
        )
        self.assertIn("Check service health", page["sidebar_buttons"])
        self.assertNotIn("⏹️ Stop", page["sidebar_buttons"])
        self.assertNotIn("🔄 Restart", page["sidebar_buttons"])
        self.assertNotIn("▶️ Start GROBID", page["sidebar_buttons"])
        self.assertNotIn("Clear live log", page["all_buttons"])
        self.assertIn("Multi-file / ZIP upload", page["tabs"])
        self.assertIn("Paste DOIs / arXiv IDs / URLs", page["tabs"])
        self.assertNotIn("Scan local directory", page["tabs"])


if __name__ == "__main__":
    unittest.main()
