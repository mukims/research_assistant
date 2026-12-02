"""Tests for Vertex AI OpenAI-compatible endpoint URL and access-token caching."""
from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from research_assistant.shared import vertex_auth


def _make_fake_creds(tokens: list[str], expiries: list[datetime | None]):
    fake = MagicMock()
    fake.token = None
    fake.expiry = None
    idx = {"i": 0}

    def _refresh(_request):
        i = idx["i"]
        fake.token = tokens[min(i, len(tokens) - 1)]
        fake.expiry = expiries[min(i, len(expiries) - 1)]
        idx["i"] = i + 1

    fake.refresh.side_effect = _refresh
    return fake


class TestVertexAuth(unittest.TestCase):
    def setUp(self):
        vertex_auth.reset_cache()
        self.addCleanup(vertex_auth.reset_cache)

    def test_base_url_builds_global_openapi_endpoint(self):
        self.assertEqual(
            vertex_auth.vertex_base_url("p1"),
            "https://aiplatform.googleapis.com/v1/projects/p1/locations/global/endpoints/openapi",
        )
        self.assertEqual(
            vertex_auth.vertex_base_url("p1", "europe-west1"),
            "https://aiplatform.googleapis.com/v1/projects/p1/locations/europe-west1/endpoints/openapi",
        )

    def test_base_url_requires_project(self):
        with self.assertRaisesRegex(ValueError, "VERTEX_PROJECT"):
            vertex_auth.vertex_base_url("")
        with self.assertRaisesRegex(ValueError, "VERTEX_PROJECT"):
            vertex_auth.vertex_base_url(None)

    def test_token_is_cached_while_fresh(self):
        now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
        fake = _make_fake_creds(["t1", "t2"], [now_naive + timedelta(hours=1)])
        with patch("google.auth.default", return_value=(fake, "p1")), patch(
            "google.auth.transport.requests.Request"
        ):
            self.assertEqual(vertex_auth.get_access_token(), "t1")
            self.assertEqual(vertex_auth.get_access_token(), "t1")
        self.assertEqual(fake.refresh.call_count, 1)

    def test_token_refreshes_inside_margin(self):
        now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
        fake = _make_fake_creds(
            ["t1", "t2"],
            [now_naive + timedelta(seconds=120), now_naive + timedelta(hours=1)],
        )
        with patch("google.auth.default", return_value=(fake, "p1")), patch(
            "google.auth.transport.requests.Request"
        ):
            self.assertEqual(vertex_auth.get_access_token(), "t1")
            self.assertEqual(vertex_auth.get_access_token(), "t2")
        self.assertEqual(fake.refresh.call_count, 2)

    def test_force_refresh_always_refreshes(self):
        now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
        fake = _make_fake_creds(
            ["t1", "t2"],
            [now_naive + timedelta(hours=1), now_naive + timedelta(hours=1)],
        )
        with patch("google.auth.default", return_value=(fake, "p1")), patch(
            "google.auth.transport.requests.Request"
        ):
            self.assertEqual(vertex_auth.get_access_token(), "t1")
            self.assertEqual(vertex_auth.get_access_token(force_refresh=True), "t2")
        self.assertEqual(fake.refresh.call_count, 2)

    def test_default_called_with_cloud_platform_scope(self):
        now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
        fake = _make_fake_creds(["t1"], [now_naive + timedelta(hours=1)])
        with patch("google.auth.default", return_value=(fake, "p1")) as default_mock, patch(
            "google.auth.transport.requests.Request"
        ):
            self.assertEqual(vertex_auth.get_access_token(), "t1")
            self.assertEqual(vertex_auth.get_access_token(), "t1")
        default_mock.assert_called_once_with(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )


if __name__ == "__main__":
    unittest.main()
