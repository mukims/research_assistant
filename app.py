"""
Streamlit front-end for the Research Assistant pipeline (also the container entry
point).

This file lays out the page: the sidebar, then the tabs in ui/layout.py (the auditor
first; the experimental planner and technique transfer sit under Labs). What each tab
does lives in research_assistant/ui/, one module per tab (audit_tab, idea_tab,
draft_tab, chat_tab, help_tab, transfer_tab; the planner tab is
research_assistant/tasks/ui.py). The modules they share
are common (auth, the cached search index), results (showing one finished run),
audit (the citation-audit report), jobs (background runs), status and grobid (the
sidebar widgets).
"""

import importlib
import os
import sys

import streamlit as st

from research_assistant import config

if not hasattr(config, "refresh_dotenv"):
    _prev_cfg = {
        k: getattr(config, k, None)
        for k in (
            "GEMINI_API_KEY", "LLM_BACKEND", "EMBED_BACKEND", "OPENAI_BASE_URL",
            "OPENAI_API_KEY", "HF_TOKEN", "LLM_MODEL", "CHAT_MODEL", "EMBED_MODEL",
            "EMBED_IMAGES", "CHAT_WINDOW_TOKENS", "JUDGEMENT_MODEL",
            "UNPAYWALL_EMAIL", "USER_AGENT", "OPENALEX_MAILTO", "S2_API_KEY",
        )
    }
    importlib.reload(config)
    config._propagate_config_changes(_prev_cfg)
    for _ui_mod in ("research_assistant.ui.common", "research_assistant.ui.preflight"):
        if _ui_mod in sys.modules:
            importlib.reload(sys.modules[_ui_mod])
    st.cache_data.clear()
elif config.refresh_dotenv():
    st.cache_data.clear()

from research_assistant.ui.audit_tab import render_audit_tab
from research_assistant.ui.chat_tab import render_chat_tab
from research_assistant.ui.common import (
    _check_auth,
    _corpus_stats,
    _render_sidebar_backend_controls,
    _render_sidebar_user_badge,
    is_cloud_multiuser_mode,
)
from research_assistant.ui.corpus_tab import render_corpus_tab
from research_assistant.ui.draft_tab import render_draft_tab
from research_assistant.ui.grobid import _render_docker_fallback_notice, _render_grobid_controls
from research_assistant.ui.help_tab import render_help_tab
from research_assistant.ui.idea_tab import render_idea_tab
from research_assistant.ui.layout import LAB_TABS, MAIN_TABS
from research_assistant.ui.metrics_tab import render_metrics_tab
from research_assistant.ui.preflight import render_preflight_banner, render_preflight_sidebar
from research_assistant.ui.transfer_tab import render_transfer_tab
from research_assistant.ui.status import _render_live_pipeline_status, _render_sidebar_pipeline_status

st.set_page_config(page_title="Marvin", layout="wide")
os.makedirs(config.DATA_DIR, exist_ok=True)

if not _check_auth():
    st.stop()

if not ("unittest" in sys.modules or os.environ.get("PYTEST_CURRENT_TEST")):
    try:
        from research_assistant.shared import run_jobs as _startup_run_jobs
        _startup_run_jobs.ensure_startup_reconciled()
    except Exception:
        pass

# ─── UI Styling ─────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    /* Marvin Editorial Workspace Theme */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid rgba(128, 128, 128, 0.18);
        padding-bottom: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px 6px 0 0;
        padding: 8px 14px;
        font-weight: 500;
        font-size: 0.92rem;
        transition: all 0.15s ease;
    }
    .stTabs [aria-selected="true"] {
        font-weight: 600;
        border-bottom: 2px solid #4f46e5;
    }
    /* Keep primary navigation tabs always visible while scrolling deep in chat or audit views */
    [data-testid="stApp"] {
        --marvin-tabbar-bg: #ffffff;
    }
    @media (prefers-color-scheme: dark) {
        [data-testid="stApp"] {
            --marvin-tabbar-bg: #0e1117;
        }
    }
    @supports (color: light-dark(#ffffff, #0e1117)) {
        [data-testid="stApp"] {
            --marvin-tabbar-bg: light-dark(#ffffff, #0e1117);
        }
    }
    :is(
        .stTabs.st-key-main_tabs,
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stTabs"]
    ) > div > :is([role="tablist"], [data-baseweb="tab-list"]),
    :is(
        .stTabs.st-key-main_tabs,
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stTabs"]
    ) > [data-baseweb="tab-list"] {
        position: sticky;
        top: 3.75rem;
        z-index: 50;
        padding-top: 0.25rem;
        background-color: var(--marvin-tabbar-bg, #ffffff);
        box-shadow:
            -0.5rem 0 0 0 var(--marvin-tabbar-bg, #ffffff),
            0.5rem 0 0 0 var(--marvin-tabbar-bg, #ffffff),
            0 -0.35rem 0 0 var(--marvin-tabbar-bg, #ffffff),
            -0.5rem -0.35rem 0 0 var(--marvin-tabbar-bg, #ffffff),
            0.5rem -0.35rem 0 0 var(--marvin-tabbar-bg, #ffffff),
            0 1px 0 0 rgba(128, 128, 128, 0.16);
    }
    [data-testid="stAppViewContainer"]:has([data-testid="stHeader"]:empty) :is(
        .stTabs.st-key-main_tabs,
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stTabs"]
    ) > div > :is([role="tablist"], [data-baseweb="tab-list"]),
    [data-testid="stAppViewContainer"]:has([data-testid="stHeader"]:empty) :is(
        .stTabs.st-key-main_tabs,
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stTabs"]
    ) > [data-baseweb="tab-list"] {
        top: 0;
    }
    :is(
        .stTabs.st-key-main_tabs,
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stTabs"]
    ) > [data-testid^="stTabsScroll"] {
        top: 0.25rem;
        z-index: 51;
    }
    @media print {
        :is(
            .stTabs.st-key-main_tabs,
            [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stTabs"]
        ) > div > :is([role="tablist"], [data-baseweb="tab-list"]),
        :is(
            .stTabs.st-key-main_tabs,
            [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stTabs"]
        ) > [data-baseweb="tab-list"] {
            position: static;
            box-shadow: none;
        }
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.15s ease;
    }
    div[data-testid="stExpander"] {
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.16);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─── Sidebar ────────────────────────────────────────────────────────────────

cloud_mode = is_cloud_multiuser_mode()
chunks, papers = _corpus_stats()

with st.sidebar:
    _render_sidebar_user_badge()
    st.subheader("My runs")
    _render_sidebar_pipeline_status()
    st.divider()

    st.subheader("Shared library")
    st.caption(f"Indexed literature · **{papers:,} papers**")
    st.divider()

    if cloud_mode:
        st.session_state.setdefault("chat_model", config.CHAT_MODEL)
        st.session_state.setdefault("chat_backend", config.LLM_BACKEND)
        st.session_state.setdefault("llm_model", config.LLM_MODEL)
        st.session_state.setdefault("llm_backend", config.LLM_BACKEND)
        st.subheader("System health")
        _render_grobid_controls()
    else:
        st.subheader("Backend")
        _render_sidebar_backend_controls()
        st.divider()
        st.subheader("System health")
        _render_grobid_controls()
        if (st.session_state.get("llm_backend") or config.LLM_BACKEND) == "openai" and not config.OPENAI_API_KEY:
            st.error("No OPENAI_API_KEY / GEMINI_API_KEY / HF_TOKEN set.")
        render_preflight_sidebar()


# ─── Main ───────────────────────────────────────────────────────────────────

render_preflight_banner()

st.title("Marvin")
st.caption(
    "Audit manuscript citations against primary sources, ground drafts in your shared literature library, "
    "and explore prior work."
)

_render_docker_fallback_notice()

(tab_audit, tab_draft, tab_idea, tab_chat, tab_corpus, tab_metrics, tab_guide_labs) = st.tabs(
    MAIN_TABS,
    key="main_tabs",
)

with tab_audit:
    render_audit_tab()

with tab_draft:
    render_draft_tab(chunks)

with tab_idea:
    render_idea_tab()

with tab_chat:
    render_chat_tab(chunks)

with tab_corpus:
    render_corpus_tab(chunks, papers)

with tab_metrics:
    render_metrics_tab()

with tab_guide_labs:
    sub_help, sub_planner, sub_transfer = st.tabs(["How to use", *LAB_TABS])
    with sub_help:
        render_help_tab()
    with sub_planner:
        _render_live_pipeline_status("tab_planner")
        from research_assistant.tasks.ui import render_planner_tab
        render_planner_tab()
    with sub_transfer:
        render_transfer_tab()
