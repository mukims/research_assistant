"""Pipeline progress widgets: the sidebar summary and the live panel at the top of each tab."""

from __future__ import annotations

from datetime import datetime, timezone
import html
from typing import Optional

import streamlit as st

from research_assistant import config
from research_assistant.shared import pipeline_status, run_jobs
from research_assistant.ui.common import _is_ingest_locked, get_current_user


_STAGE_DEFAULT_UNITS: dict[str, str] = {
    "discover": "items",
    "ingest_seed": "papers",
    "extract": "manuscripts",
    "fetch": "references",
    "ingest_refs": "papers",
}

_TAB_STOP_LABELS: dict[str, str] = {
    "tab_audit": "from Audit paper tab",
    "tab_idea": "from Explore topic tab",
    "tab_corpus": "from Library tab",
    "tab_transfer": "from Technique transfer tab",
    "tab_planner": "from Task planner tab",
    "tab1": "from Audit paper tab",
}


def _stop_location_label(key_suffix: str) -> str:
    return _TAB_STOP_LABELS.get(str(key_suffix or ""), "from live status banner")


def _resolve_item_unit(status: dict) -> str:
    explicit = str(status.get("item_unit") or "").strip()
    if explicit:
        return explicit
    detail_l = str(status.get("detail") or "").lower()
    if "chunk" in detail_l:
        return "chunks"
    if "summar" in detail_l:
        return "summaries"
    if "citation" in detail_l or "judg" in detail_l or "verif" in detail_l or "claim" in detail_l:
        return "citations"
    if "sentence" in detail_l:
        return "sentences"
    if "iteration" in detail_l or "search pass" in detail_l:
        return "search passes"
    if "abstract" in detail_l:
        return "abstracts"
    if "reference" in detail_l:
        return "references"
    stage = str(status.get("stage") or "").strip()
    return _STAGE_DEFAULT_UNITS.get(stage, "")


def format_elapsed_runtime(started_at: str | None) -> str:
    """Format an ISO-8601 started_at timestamp into a concise elapsed duration string."""
    if not started_at:
        return ""
    try:
        start_dt = datetime.fromisoformat(str(started_at).replace("Z", "+00:00"))
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=timezone.utc)
        elapsed_sec = max(0, int((datetime.now(timezone.utc) - start_dt).total_seconds()))
        if elapsed_sec >= 3600:
            hrs = elapsed_sec // 3600
            mins = (elapsed_sec % 3600) // 60
            return f"{hrs}h {mins:02d}m"
        if elapsed_sec >= 60:
            mins = elapsed_sec // 60
            secs = elapsed_sec % 60
            return f"{mins}m {secs}s"
        return f"{elapsed_sec}s"
    except Exception:
        return ""


def format_progress_bar(status: dict, *, include_stage_prefix: bool = False) -> tuple[float, str]:
    """Compute (progress_fraction, label_text) with accurate item units and step bounds."""
    stage_lbl = status.get("stage_label") or status.get("stage") or "Processing"
    try:
        curr_step = max(1, int(status.get("current_step") or 1))
    except (ValueError, TypeError):
        curr_step = 1
    try:
        tot_steps = max(1, int(status.get("total_steps") or 5))
    except (ValueError, TypeError):
        tot_steps = 5
    try:
        item_c = max(0, int(status.get("item_current") or 0))
        item_t = max(0, int(status.get("item_total") or 0))
    except (ValueError, TypeError):
        item_c, item_t = 0, 0

    if item_t > 0:
        pct = min(1.0, max(0.0, item_c / item_t))
        unit = _resolve_item_unit(status)
        unit_part = f" {unit}" if unit else ""
        count_txt = f"{item_c:,} / {item_t:,}{unit_part} ({int(pct * 100)}%)"
        if include_stage_prefix:
            return pct, f"Step {curr_step}/{tot_steps}: {stage_lbl} — {count_txt}"
        return pct, count_txt

    if tot_steps <= 1:
        pct = 0.15
    else:
        pct = min(0.95, max(0.05, (curr_step - 0.5) / tot_steps))
    if include_stage_prefix:
        return pct, f"Step {curr_step}/{tot_steps}: {stage_lbl}"
    return pct, f"Step {curr_step} of {tot_steps}"


def render_workflow_stepper(status: dict) -> None:
    """Render a compact visual checklist of workflow stages on main tab cards."""
    steps = status.get("workflow_steps")
    if not isinstance(steps, list) or len(steps) <= 1:
        return
    lines: list[str] = []
    for idx, entry in enumerate(steps, start=1):
        if not isinstance(entry, dict):
            continue
        step_num = entry.get("step") or idx
        label = str(entry.get("label") or entry.get("key") or f"Step {step_num}")
        state = str(entry.get("state") or "pending")
        summary = str(entry.get("summary") or "").strip()
        if state == "done":
            sum_part = f" — *{summary}*" if summary else ""
            lines.append(f"- ✅ **Step {step_num}. {label}**{sum_part}")
        elif state == "active":
            lines.append(f"- 🔵 **Step {step_num}. {label}** *(in progress)*")
        elif state == "skipped":
            lines.append(f"- ⏭️ ~~Step {step_num}. {label}~~ *(skipped)*")
        else:
            lines.append(f"- ⚪ Step {step_num}. {label}")
    if lines:
        st.markdown("\n".join(lines))


def _build_doc_inspector_pills(doc: dict) -> list[str]:
    """Assemble ordered human-readable metadata pills for an active PDF/document."""
    pills: list[str] = []
    pages = int(doc.get("pages") or 0)
    if pages > 0:
        pills.append(f"📄 {pages:,} page{'s' if pages != 1 else ''}")

    figures = doc.get("figures")
    imgs_emb = doc.get("images_embedded")
    raw_imgs = doc.get("images") if doc.get("images") is not None else doc.get("embedded_images")
    if figures is not None:
        fn = int(figures or 0)
        if imgs_emb is not None and int(imgs_emb or 0) > 0 and int(imgs_emb) != fn:
            pills.append(f"🖼️ {fn} figure{'s' if fn != 1 else ''} ({int(imgs_emb)} cropped)")
        else:
            pills.append(f"🖼️ {fn} figure{'s' if fn != 1 else ''}")
    elif raw_imgs is not None and int(raw_imgs or 0) >= 0 and pages > 0:
        rn = int(raw_imgs or 0)
        pills.append(f"🖼️ {rn} image{'s' if rn != 1 else ''}")

    tables = doc.get("tables")
    if tables is not None and int(tables or 0) > 0:
        tn = int(tables)
        pills.append(f"📊 {tn} table{'s' if tn != 1 else ''}")

    formulas = doc.get("formulas")
    if formulas is not None and int(formulas or 0) > 0:
        eq_n = int(formulas)
        pills.append(f"∑ {eq_n} equation{'s' if eq_n != 1 else ''}")

    refs = doc.get("references")
    if refs is not None and int(refs or 0) > 0:
        ref_n = int(refs)
        pills.append(f"📖 {ref_n} reference{'s' if ref_n != 1 else ''}")

    chunks = doc.get("chunks")
    if chunks is not None and int(chunks or 0) > 0:
        cn = int(chunks)
        pills.append(f"🧩 {cn:,} chunk{'s' if cn != 1 else ''}")

    size_lbl = str(doc.get("size_label") or "").strip()
    if size_lbl:
        pills.append(f"📦 {size_lbl}")
    return pills


def build_active_document_and_tqdm_html(
    status: dict,
    *,
    include_stage_prefix: bool = True,
    now_epoch: Optional[float] = None,
) -> str:
    """Build a single self-contained, theme-adaptive HTML block for the Active Document Inspector + tqdm bar.

    Rendering both inside a single st.markdown(..., unsafe_allow_html=True) node keeps
    sibling element indices invariant across @st.fragment ticks so Streamlit expanders
    below never duplicate or lose open/closed state.
    """
    stage_lbl = str(status.get("stage_label") or status.get("stage") or "Processing").strip()
    substage = str(status.get("substage") or "").strip()
    detail = str(status.get("detail") or "").strip()
    curr_item = str(status.get("current_item_name") or "").strip()
    try:
        curr_step = max(1, int(status.get("current_step") or 1))
        tot_steps = max(1, int(status.get("total_steps") or 5))
    except (TypeError, ValueError):
        curr_step, tot_steps = 1, 5

    unit = _resolve_item_unit(status)
    tm = pipeline_status.compute_tqdm_metrics(status, unit_override=unit, now_epoch=now_epoch)

    doc_raw = status.get("active_doc")
    doc = dict(doc_raw) if isinstance(doc_raw, dict) else None

    style_block = (
        "<style>"
        "@keyframes marvinTqdmSlide{0%{background-position:0 0}100%{background-position:28px 0}}"
        ".marvin-live-wrap{margin:0.35rem 0 0.55rem 0;display:flex;flex-direction:column;gap:0.6rem}"
        ".marvin-doc-box{border:1px solid rgba(128,128,128,0.22);border-radius:10px;padding:0.68rem 0.85rem;"
        "background:var(--secondary-background-color,rgba(128,128,128,0.05))}"
        ".marvin-doc-top{display:flex;flex-wrap:wrap;align-items:flex-start;justify-content:space-between;gap:0.5rem}"
        ".marvin-doc-role{font-size:0.72rem;font-weight:600;text-transform:uppercase;letter-spacing:0.04em;opacity:0.68}"
        ".marvin-doc-title{font-size:0.95rem;font-weight:600;line-height:1.35;margin-top:0.12rem;word-break:break-word}"
        ".marvin-doc-sub{font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;"
        "font-size:0.76rem;opacity:0.72;margin-top:0.14rem;word-break:break-all}"
        ".marvin-doc-ext{font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;"
        "font-size:0.73rem;padding:0.12rem 0.48rem;border-radius:6px;border:1px solid rgba(128,128,128,0.25);"
        "background:var(--background-color,transparent);opacity:0.85;white-space:nowrap}"
        ".marvin-doc-pills{display:flex;flex-wrap:wrap;gap:0.38rem;margin-top:0.5rem}"
        ".marvin-doc-pill{font-size:0.76rem;font-weight:500;padding:0.14rem 0.5rem;border-radius:6px;"
        "border:1px solid rgba(128,128,128,0.22);background:var(--background-color,rgba(255,255,255,0.5))}"
        ".marvin-doc-batch{font-size:0.76rem;opacity:0.76;margin-top:0.48rem;padding-top:0.4rem;"
        "border-top:1px solid rgba(128,128,128,0.16);line-height:1.35}"
        ".marvin-tqdm-box{display:flex;flex-direction:column;gap:0.32rem}"
        ".marvin-tqdm-hdr{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:0.4rem 0.8rem}"
        ".marvin-tqdm-task{font-size:0.84rem;font-weight:600}"
        ".marvin-tqdm-stat{font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;"
        "font-variant-numeric:tabular-nums;font-size:0.8rem;opacity:0.92}"
        ".marvin-tqdm-track{width:100%;height:13px;border-radius:7px;padding:2px;box-sizing:border-box;"
        "background:var(--secondary-background-color,rgba(128,128,128,0.14));border:1px solid rgba(128,128,128,0.24);overflow:hidden}"
        ".marvin-tqdm-fill{height:100%;border-radius:4px;background-color:#4f46e5;"
        "background-image:linear-gradient(45deg,rgba(255,255,255,0.2) 25%,transparent 25%,transparent 50%,"
        "rgba(255,255,255,0.2) 50%,rgba(255,255,255,0.2) 75%,transparent 75%,transparent);"
        "background-size:28px 28px;animation:marvinTqdmSlide 0.95s linear infinite;transition:width 0.28s ease}"
        ".marvin-tqdm-ftr{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:0.35rem 0.75rem;"
        "font-size:0.77rem;opacity:0.76}"
        ".marvin-tqdm-ascii{font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;letter-spacing:-0.02em}"
        "</style>"
    )

    doc_html = ""
    if doc is not None:
        role_txt = html.escape(str(doc.get("role") or "Active document"))
        title_txt = html.escape(str(doc.get("title") or curr_item or "Document"))
        sub_bits: list[str] = []
        fname = str(doc.get("filename") or "").strip()
        if fname and fname.lower() != str(doc.get("title") or "").strip().lower():
            sub_bits.append(fname)
        if doc.get("arxiv_id"):
            sub_bits.append(f"arXiv:{doc['arxiv_id']}")
        if doc.get("doi"):
            sub_bits.append(f"doi:{doc['doi']}")
        sub_html = (
            f'<div class="marvin-doc-sub">{html.escape(" · ".join(sub_bits))}</div>'
            if sub_bits
            else ""
        )
        ext_val = str(doc.get("extractor") or "").strip()
        ext_html = f'<span class="marvin-doc-ext">{html.escape(ext_val)}</span>' if ext_val else ""
        pills = _build_doc_inspector_pills(doc)
        pills_html = (
            '<div class="marvin-doc-pills">'
            + "".join(f'<span class="marvin-doc-pill">{html.escape(p)}</span>' for p in pills)
            + "</div>"
            if pills
            else ""
        )
        b_note = str(doc.get("batch_note") or "").strip()
        batch_html = f'<div class="marvin-doc-batch">{html.escape(b_note)}</div>' if b_note else ""
        doc_html = (
            '<div class="marvin-doc-box">'
            '<div class="marvin-doc-top">'
            f'<div style="min-width:0;flex:1"><div class="marvin-doc-role">{role_txt}</div>'
            f'<div class="marvin-doc-title">{title_txt}</div>{sub_html}</div>'
            f"{ext_html}</div>"
            f"{pills_html}{batch_html}</div>"
        )
    elif curr_item:
        role_txt = html.escape(substage if substage else "Working on")
        doc_html = (
            '<div class="marvin-doc-box">'
            f'<div class="marvin-doc-role">{role_txt}</div>'
            f'<div class="marvin-doc-title">{html.escape(curr_item)}</div>'
            "</div>"
        )

    task_core = substage if (substage and substage.lower() != stage_lbl.lower()) else stage_lbl
    if include_stage_prefix:
        task_title = f"Step {curr_step}/{tot_steps} · {task_core}"
    else:
        task_title = task_core

    if tm["has_items"] and tm["item_current"] == 0:
        fill_pct = 4.0
    else:
        fill_pct = max(2.0, round(float(tm["pct"]) * 100.0, 1)) if status.get("active", True) else round(float(tm["pct"]) * 100.0, 1)
    fill_pct = min(100.0, fill_pct)

    footer_detail = detail if (detail and detail.lower() != substage.lower()) else ""
    ftr_html = (
        '<div class="marvin-tqdm-ftr">'
        f'<span class="marvin-tqdm-ascii">{html.escape(tm["ascii_bar"])}</span>'
        f'<span>{html.escape(footer_detail)}</span>'
        "</div>"
    )

    tqdm_html = (
        '<div class="marvin-tqdm-box">'
        '<div class="marvin-tqdm-hdr">'
        f'<span class="marvin-tqdm-task">{html.escape(task_title)}</span>'
        f'<span class="marvin-tqdm-stat">{html.escape(tm["readout"])}</span>'
        "</div>"
        f'<div class="marvin-tqdm-track"><div class="marvin-tqdm-fill" style="width:{fill_pct}%"></div></div>'
        f"{ftr_html}"
        "</div>"
    )

    return f'{style_block}<div class="marvin-live-wrap">{doc_html}{tqdm_html}</div>'


def render_active_document_and_tqdm(
    status: dict,
    *,
    include_stage_prefix: bool = True,
) -> None:
    """Render the Active Document Inspector and tqdm progress bar cleanly in Streamlit."""
    html_block = build_active_document_and_tqdm_html(
        status,
        include_stage_prefix=include_stage_prefix,
    )
    try:
        st.markdown(html_block, unsafe_allow_html=True)
    except TypeError:
        # Fallback when a unit test monkeypatches st.markdown with a 1-arg lambda
        pct, bar_text = format_progress_bar(status, include_stage_prefix=include_stage_prefix)
        st.markdown(bar_text)
        if hasattr(st, "progress"):
            st.progress(pct, text=bar_text)


def render_pipeline_activity_log(
    status: dict,
    *,
    expanded: bool = False,
    max_items: int = 25,
    title: str = "Pipeline activity log",
    empty_caption: str = "No events recorded yet.",
    show_when_empty: bool = False,
    expander_key: Optional[str] = None,
) -> None:
    """Render timestamped, chronological pipeline milestones (falling back to recent_events)."""
    event_log = status.get("event_log")
    formatted_lines: list[str] = []
    if isinstance(event_log, list) and event_log:
        for entry in event_log[-max_items:]:
            if not isinstance(entry, dict):
                continue
            msg = str(entry.get("message") or "").strip()
            if not msg:
                continue
            ts = str(entry.get("ts") or "").replace(" UTC", "").strip()
            if ts:
                formatted_lines.append(f"- `{ts}` · {msg}")
            else:
                formatted_lines.append(f"- {msg}")
    else:
        raw_events = status.get("recent_events")
        if isinstance(raw_events, list) and raw_events:
            for ev in raw_events[-max_items:]:
                ev_str = str(ev or "").strip()
                if ev_str:
                    formatted_lines.append(f"- {ev_str}")

    if not formatted_lines and not show_when_empty:
        return

    header = f"{title} ({len(formatted_lines)})" if formatted_lines else title
    exp_ctx = None
    if expander_key:
        try:
            exp_ctx = st.expander(header, expanded=expanded, key=expander_key)
        except TypeError:
            exp_ctx = st.expander(header, expanded=expanded)
    else:
        exp_ctx = st.expander(header, expanded=expanded)

    with exp_ctx:
        if formatted_lines:
            st.markdown("\n".join(formatted_lines))
        else:
            st.caption(empty_caption)


def _capacity_summary_text(all_active: list) -> str:
    p_running = run_jobs.lane_active_count("pipeline")
    r_running = run_jobs.lane_active_count("readonly")
    p_queued = sum(1 for j in all_active if getattr(j, "lane", "pipeline") == "pipeline" and j.state == "queued")
    r_queued = sum(1 for j in all_active if getattr(j, "lane", "pipeline") == "readonly" and j.state == "queued")
    p_cap = max(1, int(getattr(config, "MAX_CONCURRENT_PIPELINES", 1)))
    r_cap = max(1, int(getattr(config, "MAX_CONCURRENT_READONLY_JOBS", 5)))
    return (
        f"Server Capacity — Pipelines: {p_running}/{p_cap} active · {p_queued} queued | "
        f"Read-only: {r_running}/{r_cap} active · {r_queued} queued"
    )


def _render_status_body(status: dict, *, sidebar: bool = True, log_key: Optional[str] = None) -> None:
    stage_lbl = status.get("stage_label") or status.get("stage") or ("Processing" if sidebar else "Indexing papers")
    try:
        curr_step = max(1, int(status.get("current_step") or 1))
        tot_steps = max(1, int(status.get("total_steps") or 5))
    except (ValueError, TypeError):
        curr_step, tot_steps = 1, 5

    elapsed_str = format_elapsed_runtime(status.get("started_at"))
    if not sidebar:
        if elapsed_str:
            st.markdown(f"**Stage:** {stage_lbl} (Step {curr_step}/{tot_steps}) · ⏱️ `{elapsed_str}`")
        else:
            st.markdown(f"**Stage:** {stage_lbl} (Step {curr_step}/{tot_steps})")
        render_workflow_stepper(status)
        render_active_document_and_tqdm(status, include_stage_prefix=False)
        render_pipeline_activity_log(
            status,
            expanded=False,
            max_items=20,
            title="Pipeline activity log",
            show_when_empty=False,
            expander_key=log_key,
        )
        return

    st.markdown(f"**Stage:** {stage_lbl} (Step {curr_step}/{tot_steps})")

    substage = str(status.get("substage") or "").strip()
    if substage and substage.lower() != str(stage_lbl).strip().lower():
        st.caption(f"Current task: {substage}")

    doc_raw = status.get("active_doc")
    doc = dict(doc_raw) if isinstance(doc_raw, dict) else None
    raw_name = (doc.get("title") if doc else None) or status.get("current_item_name", "")
    curr_item = pipeline_status.short_text(raw_name, 60)
    if curr_item:
        st.markdown(f"**Current:** `{curr_item}`")
    if doc:
        pills = _build_doc_inspector_pills(doc)
        if pills:
            st.caption(" · ".join(pills[:4]))

    unit = _resolve_item_unit(status)
    tm = pipeline_status.compute_tqdm_metrics(status, unit_override=unit)
    st.progress(tm["pct"], text=tm["readout"])

    if elapsed_str:
        st.caption(f"Elapsed: {elapsed_str}")

    detail = str(status.get("detail") or "").strip()
    if detail and detail.lower() != substage.lower():
        st.caption(detail)

    render_pipeline_activity_log(
        status,
        expanded=False,
        max_items=20,
        title="Pipeline activity log",
        show_when_empty=True,
        expander_key=log_key,
    )


@st.fragment(run_every="3s")
def _render_sidebar_pipeline_status():
    try:
        user_slug, _user_display = get_current_user()
        all_active = run_jobs.list_active_jobs()
        all_slots = run_jobs.list_active_slots()
        any_active = bool(all_active or all_slots)
        my_active = [j for j in all_active if (getattr(j, "owner", "") or "local") == user_slug]
        my_slots = [s for s in all_slots if (s.get("owner") or "local") == user_slug]

        if my_active or my_slots:
            ordered = sorted(my_active, key=lambda j: (0 if j.state == "running" else 1, getattr(j, "queued_at", "")))
            for j in ordered:
                if j.state == "queued":
                    pos = run_jobs.queue_position(j.job_id)
                    pos_str = f"#{pos} in fair queue" if pos is not None else "in fair queue"
                    st.info(f"**Queued ({pos_str})** — `{pipeline_status.short_text(j.label, 42)}`")
                    if st.button(
                        "Cancel queued run",
                        key=f"sidebar_stop_pipeline_btn_{j.job_id}",
                        type="secondary",
                        use_container_width=True,
                    ):
                        run_jobs.cancel_job(j.job_id, reason="from sidebar")
                        st.rerun()
                else:
                    st.info(f"**Active run** — `{pipeline_status.short_text(j.label, 42)}`")
                    if st.button(
                        "Stop Pipeline",
                        key=f"sidebar_stop_pipeline_btn_{j.job_id}",
                        type="secondary",
                        use_container_width=True,
                        help="Immediately halt your active run safely",
                    ):
                        run_jobs.cancel_job(j.job_id, reason="from sidebar")
                        st.rerun()
                    j_status = pipeline_status.get_status(job_id=j.job_id)
                    if j.origin == "draft" and not j_status.get("active", False):
                        st.caption(f"Running draft job: `{pipeline_status.short_text(j.label, 42)}`")
                    else:
                        _render_status_body(j_status, sidebar=True, log_key=f"sb_log_{j.job_id}")
            for s in my_slots:
                s_jid = s["job_id"]
                s_lbl = pipeline_status.short_text(s.get("label") or "Batch ingestion", 42)
                st.info(f"**Active batch** — `{s_lbl}`")
                if st.button(
                    "Stop Pipeline",
                    key=f"sidebar_stop_pipeline_btn_{s_jid}",
                    type="secondary",
                    use_container_width=True,
                    help="Immediately halt your active batch ingestion safely",
                ):
                    if not run_jobs.cancel_job(s_jid, reason="from sidebar"):
                        pipeline_status.request_cancel("from sidebar", job_id=s_jid)
                    st.rerun()
                s_status = pipeline_status.get_status(job_id=s_jid)
                _render_status_body(s_status, sidebar=True, log_key=f"sb_slot_log_{s_jid}")
        elif any_active:
            other_count = len(all_active) + len(all_slots)
            st.markdown("🟢 **Ready** (no personal runs active)")
            st.caption(f"{other_count} run(s) by other researchers active or queued.")
        else:
            status = pipeline_status.get_status()
            if status.get("active", False):
                st.info("**Active run**")
                if st.button("Stop Pipeline", key="sidebar_stop_pipeline_btn", type="secondary", use_container_width=True, help="Immediately halt the active pipeline safely"):
                    cur_jid = status.get("current_job_id")
                    if not (cur_jid and run_jobs.cancel_job(cur_jid, reason="from sidebar")):
                        pipeline_status.request_cancel("from sidebar", job_id=cur_jid)
                    st.rerun()
                _render_status_body(status, sidebar=True, log_key="sb_global_active_log")
            else:
                st.markdown("🟢 **Ready for a new run**")
                last_completed = status.get("last_completed_at")
                if last_completed:
                    try:
                        comp_dt = datetime.fromisoformat(last_completed.replace("Z", "+00:00"))
                        time_str = comp_dt.strftime("%H:%M UTC")
                        summary = (status.get("last_summary") or "").strip()
                        if summary.startswith("(") and summary.endswith(")"):
                            summary = summary[1:-1].strip()
                        summary_part = f" ({summary})" if summary else ""
                        st.caption(f"Last completed: {time_str}{summary_part}")
                    except Exception:
                        pass
                render_pipeline_activity_log(
                    status,
                    expanded=False,
                    max_items=20,
                    title="Recent activity log",
                    show_when_empty=False,
                    expander_key="sb_recent_idle_log",
                )

        st.caption(_capacity_summary_text(all_active))
    except Exception:
        st.caption("Run status temporarily unavailable")


@st.fragment(run_every="3s")
def _render_live_pipeline_status(key_suffix="tab1"):
    try:
        user_slug, _user_display = get_current_user()
        all_active = run_jobs.list_active_jobs()
        all_slots = run_jobs.list_active_slots()
        any_active = bool(all_active or all_slots)
        tracked_jid = None
        if key_suffix in ("tab_audit", "tab_idea"):
            tracked_jid = st.session_state.get("active_job") or st.query_params.get("job")
            if not tracked_jid:
                from research_assistant.ui.jobs import _discover_unattached_user_job

                tab_origin = "audit" if key_suffix == "tab_audit" else "idea"
                tracked_jid = _discover_unattached_user_job(tab_origin)
        my_active = [
            j for j in all_active
            if (getattr(j, "owner", "") or "local") == user_slug and j.job_id != tracked_jid
        ]
        my_slots = [s for s in all_slots if (s.get("owner") or "local") == user_slug]

        stop_loc = _stop_location_label(key_suffix)
        if my_active or my_slots:
            ordered = sorted(my_active, key=lambda j: (0 if j.state == "running" else 1, getattr(j, "queued_at", "")))
            for j in ordered:
                with st.container(border=True):
                    short_j_lbl = pipeline_status.short_text(j.label, 54)
                    if j.state == "queued":
                        pos = run_jobs.queue_position(j.job_id)
                        pos_str = f"#{pos} in fair queue" if pos is not None else "in fair queue"
                        col_title, col_stop = st.columns([3, 1])
                        with col_title:
                            st.markdown(f"##### Queued ({pos_str}): `{short_j_lbl}`")
                        with col_stop:
                            if st.button(
                                "Cancel queued run",
                                key=f"stop_pipeline_btn_{key_suffix}_{j.job_id}",
                                type="secondary",
                                use_container_width=True,
                            ):
                                run_jobs.cancel_job(j.job_id, reason=stop_loc)
                                st.rerun()
                        st.caption("Waiting for an available lane slot in the fair per-user queue.")
                    else:
                        col_title, col_stop = st.columns([3, 1])
                        with col_title:
                            st.markdown(f"##### Active run: `{short_j_lbl}`")
                        with col_stop:
                            if st.button(
                                "Stop Pipeline",
                                key=f"stop_pipeline_btn_{key_suffix}_{j.job_id}",
                                type="secondary",
                                use_container_width=True,
                                help="Immediately halt your active run safely",
                            ):
                                run_jobs.cancel_job(j.job_id, reason=stop_loc)
                                st.rerun()
                        j_status = pipeline_status.get_status(job_id=j.job_id)
                        if j.origin == "draft" and not j_status.get("active", False):
                            st.caption("Running draft cite/verify job on the server.")
                        else:
                            _render_status_body(j_status, sidebar=False, log_key=f"live_log_{key_suffix}_{j.job_id}")
            for s in my_slots:
                s_jid = s["job_id"]
                s_lbl = pipeline_status.short_text(s.get("label") or "Batch ingestion", 54)
                with st.container(border=True):
                    col_title, col_stop = st.columns([3, 1])
                    with col_title:
                        st.markdown(f"##### Active batch: `{s_lbl}`")
                    with col_stop:
                        if st.button(
                            "Stop Pipeline",
                            key=f"stop_pipeline_btn_{key_suffix}_{s_jid}",
                            type="secondary",
                            use_container_width=True,
                            help="Immediately halt your active batch ingestion safely",
                        ):
                            if not run_jobs.cancel_job(s_jid, reason=stop_loc):
                                pipeline_status.request_cancel(stop_loc, job_id=s_jid)
                            st.rerun()
                    s_status = pipeline_status.get_status(job_id=s_jid)
                    _render_status_body(s_status, sidebar=False, log_key=f"live_slot_log_{key_suffix}_{s_jid}")
            if (len(all_active) + len(all_slots)) > (len(my_active) + len(my_slots)):
                st.caption(_capacity_summary_text(all_active))
        elif any_active and not tracked_jid:
            st.info(_capacity_summary_text(all_active))
        elif not tracked_jid:
            active_status = pipeline_status.get_status()
            if active_status.get("active", False) or _is_ingest_locked():
                with st.container(border=True):
                    col_title, col_stop = st.columns([3, 1])
                    with col_title:
                        st.markdown("##### Pipeline active on server")
                    with col_stop:
                        if st.button("Stop Pipeline", key=f"stop_pipeline_btn_{key_suffix}", type="secondary", use_container_width=True, help="Immediately halt the active pipeline safely"):
                            cur_jid = active_status.get("current_job_id")
                            if not (cur_jid and run_jobs.cancel_job(cur_jid, reason=stop_loc)):
                                pipeline_status.request_cancel(stop_loc, job_id=cur_jid)
                            st.rerun()
                    _render_status_body(active_status, sidebar=False, log_key=f"live_global_log_{key_suffix}")
                    st.info(
                        "Another paper indexing process is actively running on the server. "
                        "Your upload or pipeline request will queue safely once a slot opens."
                    )
    except Exception:
        pass


_render_tab1_live_status = _render_live_pipeline_status
