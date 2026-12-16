"""Unit tests for the Marvin editorial UI redesign:
1. Zero st.metric summary grids in Audit, Cite Draft, Library, and Sidebar.
2. Plain-English takeaways and deterministic filter bucket ordering.
3. Answer-first result ordering on Audit Paper vs. Explore Topic.
4. Consistent "Marvin" branding (no "the Citebot") and top-level Performance tab.
5. Cloud-mode Chat and Sidebar decluttering.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path
from unittest.mock import patch

from research_assistant import config
from research_assistant.ui import audit as ui_audit
from research_assistant.ui import draft_tab
from research_assistant.ui import layout
from research_assistant.ui import results as ui_results
from tests.app_harness import HAVE_STREAMLIT, run_page

ROOT = Path(__file__).resolve().parents[1]


class TestZeroMetricBoxesAndBranding(unittest.TestCase):
    def test_researcher_tabs_and_sidebar_have_zero_metric_calls(self):
        checked_files = (
            ROOT / "app.py",
            ROOT / "research_assistant" / "ui" / "audit.py",
            ROOT / "research_assistant" / "ui" / "draft_tab.py",
            ROOT / "research_assistant" / "ui" / "corpus_tab.py",
        )
        for path in checked_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            metric_calls = [
                node.lineno
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "metric"
            ]
            self.assertEqual(
                metric_calls,
                [],
                f"{path.name} must not render st.metric boxes (found on lines {metric_calls})",
            )

    def test_marvin_branding_and_navigation_order(self):
        self.assertEqual(
            layout.MAIN_TABS,
            [
                "Audit paper",
                "Cite draft",
                "Explore topic",
                "Research chat",
                "Library",
                "Performance",
                "Guide & Labs",
            ],
        )
        for rel in ("app.py", "research_assistant/ui/common.py", "research_assistant/ui/results.py"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("Citebot", text, f"{rel} still mentions 'Citebot'")


class TestPlainEnglishTakeawaysAndBuckets(unittest.TestCase):
    def test_attention_leads_when_contradicted_or_unsupported_items_exist(self):
        items = [
            {"outcome": "judged", "judgement": "Supports", "claim": "c1"},
            {"outcome": "judged", "judgement": "Does not support", "claim": "c2"},
            {"outcome": "not_downloaded", "judgement": None, "claim": "c3"},
        ]
        buckets = ui_audit.build_audit_filter_buckets(items)
        keys = [k for k, _lbl, _it in buckets]
        self.assertEqual(keys, ["attention", "supported", "missing", "all"])

        takeaway = ui_audit.summarize_audit_takeaway(items)
        self.assertIn("reviewed first", takeaway)
        self.assertFalse(any(ch.isdigit() for ch in takeaway), f"Takeaway should be plain prose, got: {takeaway}")

    def test_supported_leads_when_no_flagged_items_exist(self):
        items = [
            {"outcome": "judged", "judgement": "Supports", "claim": "c1"},
            {"outcome": "judged", "judgement": "Partially supports", "claim": "c2"},
        ]
        buckets = ui_audit.build_audit_filter_buckets(items)
        self.assertEqual([k for k, _lbl, _it in buckets], ["supported"])
        takeaway = ui_audit.summarize_audit_takeaway(items)
        self.assertIn("no unsupported claims flagged", takeaway)

    def test_draft_takeaway_covers_flagged_clean_and_unmatched(self):
        clean_msg = draft_tab.summarize_draft_takeaway({"total": 4, "judged": 4, "Supports": 4})
        self.assertIn("no unsupported claims flagged", clean_msg)

        flagged_msg = draft_tab.summarize_draft_takeaway(
            {"total": 4, "judged": 4, "Supports": 2, "Contradicts": 2}
        )
        self.assertIn("reviewed first", flagged_msg)

        unmatched_msg = draft_tab.summarize_draft_takeaway({"total": 5, "judged": 0})
        self.assertIn("None of the inserted citations could be matched", unmatched_msg)


class TestAnswerFirstResultOrdering(unittest.TestCase):
    def test_audit_origin_renders_citation_audit_before_synthesis(self):
        order: list[str] = []
        final = {
            "seed_path": "/tmp/seed.pdf",
            "citation_audit": {"totals": {"total": 1}, "results": [{"outcome": "judged", "judgement": "Supports"}]},
            "answer": {"suggestion": "Synthesis text", "selected": [{"key": "P1", "citation": "Paper 1"}]},
        }
        with patch.object(ui_results, "_render_seed_citation_audit", side_effect=lambda *a, **k: order.append("audit")), \
             patch.object(ui_results, "_render_synthesis", side_effect=lambda *a, **k: order.append("synthesis")), \
             patch.object(ui_results, "_render_supporting_evidence", side_effect=lambda *a, **k: order.append("supporting")):
            ui_results._render_build(final, "topic", origin="audit")
        self.assertEqual(order, ["audit", "synthesis", "supporting"])

    def test_idea_origin_renders_synthesis_before_supporting_and_audit(self):
        order: list[str] = []
        final = {
            "seed_path": "/tmp/seed.pdf",
            "answer": {"suggestion": "Synthesis text", "selected": [{"key": "P1", "citation": "Paper 1"}]},
        }
        with patch.object(ui_results, "_render_seed_citation_audit", side_effect=lambda *a, **k: order.append("audit")), \
             patch.object(ui_results, "_render_synthesis", side_effect=lambda *a, **k: order.append("synthesis")), \
             patch.object(ui_results, "_render_supporting_evidence", side_effect=lambda *a, **k: order.append("supporting")):
            ui_results._render_build(final, "topic", origin="idea")
        self.assertEqual(order, ["synthesis", "supporting", "audit"])


@unittest.skipUnless(HAVE_STREAMLIT, "needs streamlit")
class TestCloudPageAndOptionsDefaults(unittest.TestCase):
    def test_audit_tab_keeps_synthesize_on_by_default_and_cloud_hides_model_pickers(self):
        page = run_page(
            before='config.LLM_BACKEND = "vertex"',
            after="""
            out["toggle_defaults"] = {t.label: t.value for t in at.toggle}
            out["sidebar_selectboxes"] = [s.label for s in at.sidebar.selectbox]
            out["metrics_count"] = len(at.metric) + len(at.sidebar.metric)
            """,
        )
        self.assertEqual(page["exceptions"], [])
        self.assertTrue(page["toggle_defaults"].get("Synthesize answer"))
        self.assertEqual(page["sidebar_selectboxes"], [])
        # Only the Performance tab's operational KPIs exist on the page (4 + 4 = 8)
        self.assertEqual(page["metrics_count"], 8)


if __name__ == "__main__":
    unittest.main()
