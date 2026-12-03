"""Pipeline progress widgets: the sidebar summary and the live panel at the top of each tab."""

from __future__ import annotations

from datetime import datetime, timezone

import streamlit as st

from research_assistant import config
from research_assistant.shared import pipeline_status, run_jobs
from research_assistant.ui.common import _is_ingest_locked, get_current_user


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


def _render_status_body(status: dict, *, sidebar: bool = True) -> None:
    stage_lbl = status.get("stage_label") or status.get("stage") or ("Processing" if sidebar else "Indexing papers")
    try:
        curr_step = int(status.get("current_step") or 1)
        tot_steps = int(status.get("total_steps") or 5)
    except (ValueError, TypeError):
        curr_step, tot_steps = 1, 5
    st.markdown(f"**Stage:** {stage_lbl} (Step {curr_step}/{tot_steps})")

    curr_item = status.get("current_item_name", "")
    if curr_item:
        if sidebar:
            st.markdown(f"**Current:** `{curr_item[:60]}`")
        else:
            st.markdown(f"**Working on:** `{curr_item[:70]}`")

    try:
        item_c = int(status.get("item_current") or 0)
        item_t = int(status.get("item_total") or 0)
    except (ValueError, TypeError):
        item_c, item_t = 0, 0
    if item_t > 0:
        pct = min(1.0, max(0.0, item_c / item_t))
        st.progress(pct, text=f"{item_c} / {item_t} papers ({int(pct * 100)}%)")
    else:
        pct = min(1.0, max(0.0, curr_step / max(1, tot_steps)))
        st.progress(pct, text=f"Step {curr_step} of {tot_steps}" if sidebar else f"Step {curr_step} of {tot_steps}")

    if sidebar:
        started_at = status.get("started_at")
        if started_at:
            try:
                start_dt = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
                if start_dt.tzinfo is None:
                    start_dt = start_dt.replace(tzinfo=timezone.utc)
                elapsed_sec = int((datetime.now(timezone.utc) - start_dt).total_seconds())
                if elapsed_sec >= 60:
                    mins = elapsed_sec // 60
                    secs = elapsed_sec % 60
                    st.caption(f"Elapsed: {mins}m {secs}s")
                else:
                    st.caption(f"Elapsed: {max(0, elapsed_sec)}s")
            except Exception:
                pass

    detail = status.get("detail", "")
    if detail:
        st.caption(detail)

    events = status.get("recent_events", [])
    if sidebar:
        with st.expander("Activity log", expanded=False):
            if events:
                for ev in reversed(events):
                    st.markdown(f"- {ev}")
            else:
                st.caption("No events recorded yet.")
    elif events:
        with st.expander("Activity log", expanded=False):
            for ev in reversed(events[-5:]):
                st.write(ev)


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
                    st.info(f"**Queued ({pos_str})** — `{j.label[:40]}`")
                    if st.button(
                        "Cancel queued run",
                        key=f"sidebar_stop_pipeline_btn_{j.job_id}",
                        type="secondary",
                        use_container_width=True,
                    ):
                        run_jobs.cancel_job(j.job_id, reason=f"Cancelled by {user_slug} via sidebar")
                        st.rerun()
                else:
                    st.info(f"**Active run** — `{j.label[:40]}`")
                    if st.button(
                        "Stop Pipeline",
                        key=f"sidebar_stop_pipeline_btn_{j.job_id}",
                        type="secondary",
                        use_container_width=True,
                        help="Immediately halt your active run safely",
                    ):
                        run_jobs.cancel_job(j.job_id, reason=f"Stopped by {user_slug} via sidebar")
                        st.rerun()
                    j_status = pipeline_status.get_status(job_id=j.job_id)
                    if j.origin == "draft" and not j_status.get("active", False):
                        st.caption(f"Running draft job: `{j.label[:40]}`")
                    else:
                        _render_status_body(j_status, sidebar=True)
            for s in my_slots:
                s_jid = s["job_id"]
                s_lbl = (s.get("label") or "Batch ingestion")[:40]
                st.info(f"**Active batch** — `{s_lbl}`")
                if st.button(
                    "Stop Pipeline",
                    key=f"sidebar_stop_pipeline_btn_{s_jid}",
                    type="secondary",
                    use_container_width=True,
                    help="Immediately halt your active batch ingestion safely",
                ):
                    if not run_jobs.cancel_job(s_jid, reason=f"Stopped by {user_slug} via sidebar"):
                        pipeline_status.request_cancel(f"Stopped by {user_slug} via sidebar", job_id=s_jid)
                    st.rerun()
                s_status = pipeline_status.get_status(job_id=s_jid)
                _render_status_body(s_status, sidebar=True)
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
                    if not (cur_jid and run_jobs.cancel_job(cur_jid, reason="User stopped pipeline via sidebar")):
                        pipeline_status.request_cancel("User stopped pipeline via sidebar", job_id=cur_jid)
                    st.rerun()
                _render_status_body(status, sidebar=True)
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
                events = status.get("recent_events", [])
                if events:
                    with st.expander("Recent activity log", expanded=False):
                        for ev in reversed(events):
                            st.caption(ev)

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
        my_active = [
            j for j in all_active
            if (getattr(j, "owner", "") or "local") == user_slug and j.job_id != tracked_jid
        ]
        my_slots = [s for s in all_slots if (s.get("owner") or "local") == user_slug]

        if my_active or my_slots:
            ordered = sorted(my_active, key=lambda j: (0 if j.state == "running" else 1, getattr(j, "queued_at", "")))
            for j in ordered:
                with st.container(border=True):
                    if j.state == "queued":
                        pos = run_jobs.queue_position(j.job_id)
                        pos_str = f"#{pos} in fair queue" if pos is not None else "in fair queue"
                        col_title, col_stop = st.columns([3, 1])
                        with col_title:
                            st.markdown(f"##### Queued ({pos_str}): `{j.label[:50]}`")
                        with col_stop:
                            if st.button(
                                "Cancel queued run",
                                key=f"stop_pipeline_btn_{key_suffix}_{j.job_id}",
                                type="secondary",
                                use_container_width=True,
                            ):
                                run_jobs.cancel_job(j.job_id, reason=f"Cancelled by {user_slug} via {key_suffix}")
                                st.rerun()
                        st.caption("Waiting for an available lane slot in the fair per-user queue.")
                    else:
                        col_title, col_stop = st.columns([3, 1])
                        with col_title:
                            st.markdown(f"##### Active run: `{j.label[:50]}`")
                        with col_stop:
                            if st.button(
                                "Stop Pipeline",
                                key=f"stop_pipeline_btn_{key_suffix}_{j.job_id}",
                                type="secondary",
                                use_container_width=True,
                                help="Immediately halt your active run safely",
                            ):
                                run_jobs.cancel_job(j.job_id, reason=f"Stopped by {user_slug} via {key_suffix}")
                                st.rerun()
                        j_status = pipeline_status.get_status(job_id=j.job_id)
                        if j.origin == "draft" and not j_status.get("active", False):
                            st.caption("Running draft cite/verify job on the server.")
                        else:
                            _render_status_body(j_status, sidebar=False)
            for s in my_slots:
                s_jid = s["job_id"]
                s_lbl = (s.get("label") or "Batch ingestion")[:50]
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
                            if not run_jobs.cancel_job(s_jid, reason=f"Stopped by {user_slug} via {key_suffix}"):
                                pipeline_status.request_cancel(f"Stopped by {user_slug} via {key_suffix}", job_id=s_jid)
                            st.rerun()
                    s_status = pipeline_status.get_status(job_id=s_jid)
                    _render_status_body(s_status, sidebar=False)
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
                            if not (cur_jid and run_jobs.cancel_job(cur_jid, reason=f"User stopped pipeline via {key_suffix}")):
                                pipeline_status.request_cancel(f"User stopped pipeline via {key_suffix}", job_id=cur_jid)
                            st.rerun()
                    _render_status_body(active_status, sidebar=False)
                    st.info(
                        "Another paper indexing process is actively running on the server. "
                        "Your upload or pipeline request will queue safely once a slot opens."
                    )
    except Exception:
        pass


_render_tab1_live_status = _render_live_pipeline_status
