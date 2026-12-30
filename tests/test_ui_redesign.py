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


class TestStickyMainTabs(unittest.TestCase):
    def test_only_primary_main_tabs_carry_main_tabs_key(self):
        app_path = ROOT / "app.py"
        tree = ast.parse(app_path.read_text(encoding="utf-8"), filename=str(app_path))
        tabs_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "tabs"
        ]
        self.assertGreaterEqual(len(tabs_calls), 2)

        keyed_main = []
        for call in tabs_calls:
            kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
            is_main = bool(call.args and isinstance(call.args[0], ast.Name) and call.args[0].id == "MAIN_TABS")
            if is_main:
                self.assertIn("key", kw_map, "MAIN_TABS st.tabs() call must set key='main_tabs'")
                self.assertIsInstance(kw_map["key"], ast.Constant)
                self.assertEqual(kw_map["key"].value, "main_tabs")
                keyed_main.append(call)
            else:
                if "key" in kw_map and isinstance(kw_map["key"], ast.Constant):
                    self.assertNotEqual(kw_map["key"].value, "main_tabs")
        self.assertEqual(len(keyed_main), 1)

    def test_sticky_css_pins_only_top_level_tablist_with_opaque_theme_background(self):
        app_css = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn(".stTabs.st-key-main_tabs", app_css)
        self.assertIn('> div > :is([role="tablist"], [data-baseweb="tab-list"])', app_css)
        self.assertNotIn('.st-key-main_tabs [role="tablist"]', app_css)
        self.assertIn("position: sticky;", app_css)
        self.assertIn("top: 3.75rem;", app_css)
        self.assertIn("light-dark(#ffffff, #0e1117)", app_css)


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


class TestInlineOptionsAndFastSynthesisDefault(unittest.TestCase):
    def test_explore_and_audit_tabs_do_not_hide_controls_in_options_expander(self):
        for rel in ("research_assistant/ui/idea_tab.py", "research_assistant/ui/audit_tab.py"):
            path = ROOT / rel
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            options_expanders = [
                node.lineno
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "Options"
            ]
            self.assertEqual(
                options_expanders,
                [],
                f"{rel} must show form controls directly without an 'Options' expander (lines {options_expanders})",
            )

    def test_explore_topic_synthesis_depth_defaults_to_fast_single_pass(self):
        path = ROOT / "research_assistant" / "ui" / "idea_tab.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        depth_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "selectbox"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "Synthesis depth"
        ]
        self.assertEqual(len(depth_calls), 1)
        kw_map = {kw.arg: kw.value for kw in depth_calls[0].keywords if kw.arg is not None}
        options = ast.literal_eval(kw_map["options"])
        index = ast.literal_eval(kw_map["index"]) if "index" in kw_map else 0
        self.assertEqual(options[index], "single")


@unittest.skipUnless(HAVE_STREAMLIT, "needs streamlit")
class TestCloudPageAndOptionsDefaults(unittest.TestCase):
    def test_audit_tab_defaults_synthesize_off_for_fast_triage_and_cloud_hides_model_pickers(self):
        page = run_page(
            before='config.LLM_BACKEND = "vertex"',
            after="""
            out["synthesize_toggles"] = [t.value for t in at.toggle if t.label == "Synthesize answer"]
            out["sidebar_selectboxes"] = [s.label for s in at.sidebar.selectbox]
            out["metrics_count"] = len(at.metric) + len(at.sidebar.metric)
            out["expanders"] = [e.label for e in at.expander]
            out["synthesis_depth"] = [s.value for s in at.selectbox if s.label == "Synthesis depth"]
            out["inline_inputs"] = [ti.label for ti in at.text_input]
            """,
        )
        self.assertEqual(page["exceptions"], [])
        # Audit tab defaults Synthesize answer OFF for fast triage; Explore topic defaults it ON
        self.assertEqual(page["synthesize_toggles"], [False, True])
        self.assertEqual(page["sidebar_selectboxes"], [])
        # Only the Performance tab's operational KPIs exist on the page (4 + 4 = 8)
        self.assertEqual(page["metrics_count"], 8)
        # Controls on Explore topic and Audit paper render inline without an Options expander
        self.assertNotIn("Options", page["expanders"])
        self.assertEqual(page["synthesis_depth"], ["single"])
        self.assertIn("Seed paper URL (optional)", page["inline_inputs"])
        self.assertIn("Research topic / question (optional)", page["inline_inputs"])


if __name__ == "__main__":
    unittest.main()
