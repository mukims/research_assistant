"""Tab: simple performance metrics dashboard for retrieval, validation, and other tools."""

from __future__ import annotations

import streamlit as st

from research_assistant.shared.metrics import (
    clear_metrics,
    collect_system_snapshot,
    load_events,
    summarize_metrics,
)
from research_assistant.ui.common import is_cloud_multiuser_mode

_WINDOW_OPTIONS = {
    "All time": None,
    "Last 1 hour": 1.0,
    "Last 24 hours": 24.0,
    "Last 7 days": 168.0,
}

_CATEGORY_LABELS = {
    "retrieval": "Retrieval",
    "validation": "Validation",
    "ingestion": "Ingestion",
    "fetch": "Fetch",
    "extraction": "Extraction",
    "llm": "LLM Calls",
    "tasks": "Task Execution",
}


def _fmt_ms(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    return f"{ms:.0f} ms"


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.1f}%"


def render_metrics_tab() -> None:
    st.subheader("System performance")
    st.caption(
        "Read-only latency, reliability, and quality telemetry across retrieval, citation verification, "
        "ingestion, and model calls."
    )

    cloud_mode = is_cloud_multiuser_mode()
    if cloud_mode:
        col_win, col_refresh = st.columns([3, 1])
        col_reset = None
    else:
        col_win, col_refresh, col_reset = st.columns([2, 1, 1])
    with col_win:
        window_label = st.selectbox(
            "Time window",
            options=list(_WINDOW_OPTIONS.keys()),
            index=0,
            key="metrics_time_window",
            label_visibility="collapsed",
        )
    with col_refresh:
        if st.button("Refresh", key="metrics_refresh_btn", use_container_width=True):
            st.rerun()
    if col_reset is not None:
        with col_reset:
            if st.button(
                "Clear live log",
                key="metrics_clear_btn",
                use_container_width=True,
                help="Reset recorded live tool telemetry (does not touch corpus or eval files).",
            ):
                clear_metrics()
                st.rerun()

    since_hours = _WINDOW_OPTIONS[window_label]
    events = load_events(since_hours=since_hours)
    summary = summarize_metrics(events=events)
    overall = summary["overall"]

    # ── Top-level KPIs ──────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recorded Tool Calls", overall["calls"])
    c2.metric(
        "Success Rate",
        _fmt_pct(overall["success_rate"]) if overall["calls"] else "n/a",
        delta=f"{overall['error_count']} errors" if overall["error_count"] else None,
        delta_color="inverse" if overall["error_count"] else "off",
    )
    c3.metric("Median Latency (P50)", _fmt_ms(overall["p50_ms"]) if overall["calls"] else "n/a")
    c4.metric("Tail Latency (P95)", _fmt_ms(overall["p95_ms"]) if overall["calls"] else "n/a")

    # ── Category Breakdown ──────────────────────────────────────────────────
    by_cat = summary["by_category"]
    if by_cat:
        st.markdown("#### By Task Category")
        cat_rows = []
        for cat, stats in by_cat.items():
            q = stats.get("quality") or {}
            notes = []
            if "avg_hits" in q:
                notes.append(f"avg {q['avg_hits']} hits, {q.get('empty_hit_rate', 0)*100:.0f}% empty")
            if "verdicts" in q:
                notes.append(
                    ", ".join(f"{k}: {v}" for k, v in sorted(q["verdicts"].items()))
                )
            if "total_papers" in q or "total_chunks" in q:
                notes.append(f"{q.get('total_papers', 0)} papers, {q.get('total_chunks', 0)} chunks")
            if "models" in q:
                notes.append(
                    ", ".join(f"{k} ({v})" for k, v in sorted(q["models"].items()))
                )
            cat_rows.append(
                {
                    "Category": _CATEGORY_LABELS.get(cat, cat.title()),
                    "Calls": stats["calls"],
                    "Success %": round(stats["success_rate"] * 100, 1),
                    "Avg (ms)": stats["avg_ms"],
                    "P50 (ms)": stats["p50_ms"],
                    "P95 (ms)": stats["p95_ms"],
                    "Quality / Notes": " | ".join(notes) if notes else "—",
                }
            )
        st.dataframe(cat_rows, use_container_width=True, hide_index=True)

        # ── Per-Tool Table ──────────────────────────────────────────────────
        by_tool = summary["by_tool"]
        if by_tool:
            st.markdown("#### By Tool")
            tool_rows = [
                {
                    "Category": _CATEGORY_LABELS.get(st_t["category"], st_t["category"]),
                    "Tool": st_t["tool"],
                    "Calls": st_t["calls"],
                    "Success %": round(st_t["success_rate"] * 100, 1),
                    "Avg (ms)": st_t["avg_ms"],
                    "P95 (ms)": st_t["p95_ms"],
                    "Max (ms)": st_t["max_ms"],
                    "Last Error": st_t["last_error"] or "",
                }
                for st_t in by_tool.values()
            ]
            st.dataframe(tool_rows, use_container_width=True, hide_index=True)

        with st.expander("Recent Tool Calls (latest 50)", expanded=False):
            recent_rows = [
                {
                    "Time (UTC)": ev.get("ts", ""),
                    "Category": ev.get("category", ""),
                    "Tool": ev.get("tool", ""),
                    "OK": "✅" if ev.get("ok", True) else "❌",
                    "Duration (ms)": ev.get("duration_ms", 0.0),
                    "Meta": str(ev.get("meta") or {}),
                    "Error": ev.get("error") or "",
                }
                for ev in reversed(events[-50:])
            ]
            st.dataframe(recent_rows, use_container_width=True, hide_index=True)
    else:
        st.info(
            "No live tool calls recorded yet in this window. Run a citation audit, draft search, "
            "chat query, or ingestion to populate live latency and reliability metrics."
        )

    # ── Pipeline & Eval Health Snapshot ─────────────────────────────────────
    st.divider()
    st.markdown("#### Pipeline & Eval Health Snapshot")
    snapshot = collect_system_snapshot()

    fetch = snapshot["fetch"]
    corpus = snapshot["corpus"]
    tp = snapshot["task_planner"]

    s1, s2, s3, s4 = st.columns(4)
    s1.metric(
        "Fetch Success Rate",
        _fmt_pct(fetch["success_rate"]),
        delta=f"{fetch['downloaded']} ok / {fetch['failed']} failed"
        if (fetch["downloaded"] or fetch["failed"])
        else None,
        delta_color="off",
    )
    s2.metric("Ingested Docs", corpus["ingested_docs"])
    s3.metric("Extracted Citations", corpus["extracted_citations"])
    s4.metric(
        "Task Planner Runs",
        tp["runs"],
        delta=f"{tp['total_tasks']} tasks" if tp["total_tasks"] else None,
        delta_color="off",
    )

    ae = snapshot.get("auditor_eval")
    if ae and ae.get("metrics"):
        st.markdown(f"**Latest Auditor Benchmark** (`{ae['file']}`)")
        eval_rows = [
            {"Benchmark": k.replace("_", " ").title(), "Score": _fmt_pct(v)}
            for k, v in ae["metrics"].items()
            if isinstance(v, (int, float))
        ]
        if ae.get("tei_resolution_rate") is not None:
            eval_rows.append(
                {
                    "Benchmark": "Corpus TEI Claim Resolution",
                    "Score": f"{_fmt_pct(ae['tei_resolution_rate'])} "
                    f"({ae['tei_claims_resolved']}/{ae['tei_claims_total']})",
                }
            )
        st.dataframe(eval_rows, use_container_width=True, hide_index=True)

    re_snap = snapshot.get("rag_eval")
    if re_snap:
        table_lbl = f" · `{re_snap['table']}` (`{re_snap.get('embedder', '')}`)" if re_snap.get("table") else ""
        st.markdown(f"**Latest RAG Pipeline Benchmark** (`{re_snap['file']}`{table_lbl})")
        rag_rows = []
        if re_snap.get("intra_hit5") is not None:
            mrr_str = f" (MRR {re_snap['intra_mrr']:.3f})" if re_snap.get("intra_mrr") is not None else ""
            rag_rows.append({"RAG Surface / Metric": "Intra-Doc Delivered Context Hit@5 (Hybrid)", "Score": f"{_fmt_pct(re_snap['intra_hit5'])}{mrr_str}"})
        if re_snap.get("doc_recall10") is not None:
            dmrr_str = f" (MRR {re_snap['doc_mrr']:.3f})" if re_snap.get("doc_mrr") is not None else ""
            rag_rows.append({"RAG Surface / Metric": "Open-Corpus Document Recall@10 (Hybrid)", "Score": f"{_fmt_pct(re_snap['doc_recall10'])}{dmrr_str}"})
        if re_snap.get("judge_strict_acc") is not None:
            len_str = f" (Lenient {_fmt_pct(re_snap['judge_lenient_acc'])})" if re_snap.get("judge_lenient_acc") is not None else ""
            rag_rows.append({"RAG Surface / Metric": "Held-Out Citation Judge Strict Accuracy", "Score": f"{_fmt_pct(re_snap['judge_strict_acc'])}{len_str}"})
        if re_snap.get("verifier_strict_acc") is not None:
            rag_rows.append({"RAG Surface / Metric": "Live Corpus Verifier Strict Accuracy", "Score": _fmt_pct(re_snap["verifier_strict_acc"])})
        if re_snap.get("synthesis_faithful_rate") is not None:
            kv_str = f" (Key Validity {_fmt_pct(re_snap['synthesis_key_validity'])})" if re_snap.get("synthesis_key_validity") is not None else ""
            rag_rows.append({"RAG Surface / Metric": "Literature Synthesis [P#] Claim Faithfulness", "Score": f"{_fmt_pct(re_snap['synthesis_faithful_rate'])}{kv_str}"})
        if re_snap.get("chat_faithful_rate") is not None:
            cr_str = f" (Condense Recovery {_fmt_pct(re_snap['chat_condense_recovery'])})" if re_snap.get("chat_condense_recovery") is not None else ""
            rag_rows.append({"RAG Surface / Metric": "Multi-Turn Chat [S#] Claim Faithfulness", "Score": f"{_fmt_pct(re_snap['chat_faithful_rate'])}{cr_str}"})
        if rag_rows:
            st.dataframe(rag_rows, use_container_width=True, hide_index=True)
