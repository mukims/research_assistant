"""Running the pipeline in the background, and finding, adopting and showing its runs."""

import os
import sys
import time
from typing import Optional

import streamlit as st

import orchestrate
from research_assistant import config
from research_assistant.shared import pipeline_status
from research_assistant.ui.common import _graph, get_current_user
from research_assistant.ui.results import _render_seed_and_downloads


def _cleanup_temp_seed(seed_file_path: str | None) -> None:
    orchestrate.cleanup_temp_seed_file(seed_file_path)


def _stage_ephemeral_seed_for_job(seed_file_path: str | None, job_id: str) -> str | None:
    """Persist an ephemeral /tmp upload into DATA_DIR/jobs/<job_id>/inputs/ so it survives restarts."""
    if not seed_file_path or not os.path.isfile(seed_file_path):
        return seed_file_path
    try:
        raw_dir_abs = os.path.abspath(config.RAW_DIR)
        data_dir_abs = os.path.abspath(config.DATA_DIR)
        seed_abs = os.path.abspath(seed_file_path)
        if (
            seed_abs == raw_dir_abs
            or seed_abs.startswith(raw_dir_abs + os.sep)
            or seed_abs == data_dir_abs
            or seed_abs.startswith(data_dir_abs + os.sep)
        ):
            return seed_file_path
        from research_assistant.shared import run_jobs

        with open(seed_file_path, "rb") as fh:
            staged_path = run_jobs.stage_job_input_bytes(
                job_id, os.path.basename(seed_file_path), fh.read()
            )
        try:
            os.unlink(seed_file_path)
        except OSError:
            pass
        return staged_path
    except Exception:
        return seed_file_path


def _execute_pipeline(
    inputs: dict,
    cfg: dict,
    display_q: str,
    on_snapshot=None,
    *,
    resume_state: Optional[dict] = None,
) -> dict:
    """Run the graph to completion (or resume from *resume_state*) and return its final state.

    Runs in a job thread (see shared/run_jobs.py): it must never touch
    Streamlit. Progress goes through pipeline_status — the file every
    session already polls — and *on_snapshot* receives the partial state
    after each node so a session can show the seed and its downloads while
    the run continues.
    """
    return orchestrate.execute_pipeline_run(
        inputs,
        cfg,
        display_q,
        resume_state=resume_state,
        on_snapshot=on_snapshot,
        graph_factory=_graph,
    )


def _start_pipeline_job(
    query: str,
    seed_url_val: str | None = None,
    seed_file_path: str | None = None,
    ask: bool = True,
    force: bool = False,
    audit_citations: bool = True,
    synthesis_mode: str | None = None,
    origin: str = "audit",
    enable_ocr: bool | None = None,
    check_uncited: bool | None = None,
    audit_max_claims: int | None = None,
    bib_path: str | None = None,
) -> str | None:
    """Start the pipeline as a server-side job and remember it in the URL.

    Returns the job id, or None when refused (e.g. per-user queue limit
    reached). The id is deterministic in the input and owner, so re-submitting
    the same paper while its run is active attaches to that run instead of
    starting a second one; re-submitting a previously timed-out run with
    force=False cleanly resumes from its checkpoint.
    """
    from research_assistant.shared import run_jobs

    user_slug, user_display = get_current_user()
    thread_seed = query or (os.path.basename(seed_file_path) if seed_file_path else "run")
    job_id = run_jobs.job_id_for(thread_seed, owner="" if user_slug == "local" else user_slug)

    if not force and run_jobs.get_job(job_id) is None:
        existing_rec = run_jobs.load_run(job_id)
        if existing_rec and existing_rec.get("state") in ("running", "queued"):
            run_jobs.reconcile_stale_runs()
            active_after = run_jobs.get_job(job_id)
            if active_after is not None and active_after.state in ("running", "queued"):
                _cleanup_temp_seed(seed_file_path)
                st.query_params["job"] = job_id
                st.session_state["active_job"] = job_id
                st.session_state["active_job_origin"] = origin
                return job_id
            existing_rec = run_jobs.load_run(job_id)
        if (
            existing_rec
            and existing_rec.get("state") == "timed_out"
            and not existing_rec.get("dismissed")
            and run_jobs.can_rehydrate_job(existing_rec)
        ):
            try:
                resumed = run_jobs.resume_job(job_id, manual=True, force=False)
            except run_jobs.JobQueueLimitReached as exc:
                _cleanup_temp_seed(seed_file_path)
                st.warning(
                    f"You already have {exc.limit} queued pipeline job(s). "
                    "Wait for one to start or cancel a queued run before submitting another.",
                    icon="⏳",
                )
                return None
            except run_jobs.JobBusy as busy:
                _cleanup_temp_seed(seed_file_path)
                st.warning(
                    f"A run is already active on the server ({busy.job.label}). "
                    "Wait for it to finish, or stop it from the sidebar, then submit again.",
                    icon="⏳",
                )
                return None
            if resumed is not None:
                _cleanup_temp_seed(seed_file_path)
                st.query_params["job"] = job_id
                st.session_state["active_job"] = job_id
                st.session_state["active_job_origin"] = origin
                return job_id

    seed_file_path = _stage_ephemeral_seed_for_job(seed_file_path, job_id)
    cfg = {"configurable": {"thread_id": job_id}}
    inputs = {
        "query": query,
        "workers": config.INGEST_WORKERS,
        "force": force,
        "ask": ask,
        "seed_url": seed_url_val,
        "seed_file": seed_file_path,
        "audit_citations": audit_citations,
        "check_uncited": check_uncited,
        "audit_max_claims": audit_max_claims,
        "bib_path": bib_path,
        "synthesis_mode": synthesis_mode,
        "enable_ocr": enable_ocr,
        # This session's sidebar choice rides with the run, so it is not read from
        # process-wide config (which another session or a running job would share).
        "model": st.session_state.get("llm_model"),
        "backend": st.session_state.get("llm_backend"),
    }
    display_q = query or (os.path.basename(seed_file_path) if seed_file_path else "") or (seed_url_val or "") or "topic"
    metadata = {
        "inputs": inputs,
        "seed_file_path": seed_file_path,
        "seed_url_val": seed_url_val,
        "query": query,
        "ask": ask,
        "audit_citations": audit_citations,
        "check_uncited": check_uncited,
        "audit_max_claims": audit_max_claims,
        "bib_path": bib_path,
        "synthesis_mode": synthesis_mode,
        "enable_ocr": enable_ocr,
        "label": display_q,
    }

    def runner(on_snapshot):
        return _execute_pipeline(inputs, cfg, display_q, on_snapshot=on_snapshot)

    try:
        run_jobs.start_job(
            job_id,
            display_q,
            runner,
            origin=origin,
            metadata=metadata,
            clear_cancel=True,
            lane="pipeline",
            queue=True,
            owner=user_slug,
            owner_display=user_display,
        )
    except run_jobs.JobQueueLimitReached as exc:
        _cleanup_temp_seed(seed_file_path)
        st.warning(
            f"You already have {exc.limit} queued pipeline job(s). "
            "Wait for one to start or cancel a queued run before submitting another.",
            icon="⏳",
        )
        return None
    except run_jobs.JobBusy as busy:
        _cleanup_temp_seed(seed_file_path)
        st.warning(
            f"A run is already active on the server ({busy.job.label}). "
            "Wait for it to finish, or stop it from the sidebar, then submit again.",
            icon="⏳",
        )
        return None
    st.query_params["job"] = job_id
    st.session_state["active_job"] = job_id
    st.session_state["active_job_origin"] = origin
    return job_id


def _resolve_job(job_id: str):
    """(state, final, error, origin) for a job id, from the registry first
    and the run record on disk second — the disk is what survives a server
    restart. state is queued | running | done | timed_out | failed | cancelled | None."""
    from research_assistant.shared import run_jobs

    job = run_jobs.get_job(job_id)
    if job is not None:
        if job.state in ("queued", "running"):
            return job.state, None, None, job.origin
        if job.state == "done":
            return "done", job.result, None, job.origin
        return job.state, job.snapshot or None, job.error, job.origin
    record = run_jobs.load_run(job_id)
    if record and record.get("state") in ("running", "queued"):
        run_jobs.reconcile_stale_runs()
        job = run_jobs.get_job(job_id)
        if job is not None:
            if job.state in ("queued", "running"):
                return job.state, None, None, job.origin
            if job.state == "done":
                return "done", job.result, None, job.origin
            return job.state, job.snapshot or None, job.error, job.origin
        record = run_jobs.load_run(job_id)
    if record:
        rec_state = record.get("state", "done")
        return rec_state, record.get("final") or {}, record.get("error"), record.get("origin", "audit")
    return None, None, None, None


def _adopt_job_result(final: dict, origin: str) -> None:
    """Put a finished run where the tabs already look for it."""
    if origin == "draft":
        # A draft run is neither an audit nor an idea run: it feeds the draft
        # tab's own keys and must leave the other tabs' results alone.
        written = final.get("written")
        if "verification" in final:
            st.session_state[f"verification:{written}"] = final["verification"]
            # After a refresh the cited draft itself is not in the session yet.
            st.session_state.setdefault("batch_result", written)
        else:
            # None is a result too: the citation-need check could not be aligned.
            st.session_state["batch_result"] = written
        st.session_state.pop("active_job", None)
        st.session_state.pop("active_job_origin", None)
        return
    label = final.get("query") or final.get("seed_label") or os.path.basename(final.get("seed_path") or "") or ""
    if origin == "idea":
        st.session_state["idea_result"] = final
        st.session_state["idea_query"] = label
    else:
        st.session_state["audit_result"] = final
        st.session_state["audit_query"] = label
        st.session_state["build_result"] = final
        st.session_state["build_query"] = label
    st.session_state.pop("active_job", None)
    st.session_state.pop("active_job_origin", None)


@st.fragment(run_every="2s")
def _render_job_progress(job_id: str):
    """The live view of a queued or running job. Rerenders every 2 s from
    job-scoped pipeline_status and the job's snapshot; when the job ends,
    reruns the whole app so the tab renders the result."""
    from research_assistant.shared import run_jobs

    job = run_jobs.get_job(job_id)
    if job is None or job.state not in ("queued", "running"):
        st.rerun(scope="app")
        return
    user_slug, _user_display = get_current_user()
    job_owner = getattr(job, "owner", "") or "local"
    is_owner = job_owner == user_slug
    origin_tab_lbl = {
        "audit": "from Audit paper tab",
        "idea": "from Explore topic tab",
        "draft": "from Cite draft tab",
    }.get(str(job.origin or ""), "from active run view")

    with st.container(border=True):
        short_job_lbl = pipeline_status.short_text(job.label, 68)
        if job.state == "queued":
            pos = run_jobs.queue_position(job_id)
            pos_str = f"#{pos} in fair queue" if pos is not None else "in fair queue"
            col_hdr, col_btn = st.columns([3, 1])
            with col_hdr:
                st.markdown(f"##### Queued — {pos_str}: `{short_job_lbl}`")
            with col_btn:
                if is_owner:
                    if st.button(
                        "Stop / Cancel my run",
                        key=f"job_cancel_btn_{job_id}",
                        type="secondary",
                        use_container_width=True,
                    ):
                        run_jobs.cancel_job(job_id, reason=origin_tab_lbl)
                        st.rerun(scope="app")
                else:
                    st.caption(f"Owner: {getattr(job, 'owner_display', '') or job_owner}")
            lane_lbl = "read-only" if getattr(job, "lane", "pipeline") == "readonly" else "pipeline"
            st.caption(
                f"Waiting for an available {lane_lbl} slot in the fair per-user queue. "
                "This page updates automatically."
            )
            return

        from research_assistant.ui.status import (
            format_elapsed_runtime,
            render_active_document_and_tqdm,
            render_pipeline_activity_log,
            render_workflow_stepper,
        )

        status = pipeline_status.get_status(job_id=job_id)
        elapsed_str = format_elapsed_runtime(status.get("started_at") or getattr(job, "started_at", None))
        elapsed_badge = f" · ⏱️ `{elapsed_str}`" if elapsed_str else ""

        col_hdr, col_btn = st.columns([3, 1])
        with col_hdr:
            auto_att = int((getattr(job, "metadata", None) or {}).get("auto_resume_attempts", 0) or 0)
            resumed_tag = " *(auto-resumed from timeout)*" if auto_att > 0 else ""
            st.markdown(f"##### Running: `{short_job_lbl}`{elapsed_badge}{resumed_tag}")
        with col_btn:
            if is_owner:
                if st.button(
                    "Stop / Cancel my run",
                    key=f"job_cancel_btn_{job_id}",
                    type="secondary",
                    use_container_width=True,
                ):
                    run_jobs.cancel_job(job_id, reason=origin_tab_lbl)
                    st.rerun(scope="app")
            else:
                st.caption(f"Owner: {getattr(job, 'owner_display', '') or job_owner}")

        if job.origin == "draft":
            st.caption(
                "Runs on the server one model call per sentence or citation. You can refresh this page "
                "or come back later — the result will be waiting here."
            )
        else:
            st.caption(
                "Runs on the server even if you refresh this page or switch tabs — the URL tracks this job "
                "and streams live results below as each stage finishes."
            )

        render_workflow_stepper(status)
        render_active_document_and_tqdm(status, include_stage_prefix=True)

        render_pipeline_activity_log(
            status,
            expanded=True,
            max_items=35,
            title="Pipeline activity log",
            show_when_empty=False,
            expander_key=f"job_activity_log_{job_id}",
        )

        if job.origin != "draft" and job.snapshot:
            _render_seed_and_downloads(job.snapshot.get("query") or job.label, job.snapshot)
            if isinstance(job.snapshot.get("citation_audit"), dict):
                from research_assistant.ui.audit import _render_seed_citation_audit

                _render_seed_citation_audit(
                    job.snapshot,
                    origin=f"{job.origin}_live",
                    is_streaming=True,
                )


def _clear_tab_results_for_origin(origin: str) -> None:
    if origin == "idea":
        st.session_state.pop("idea_result", None)
        st.session_state.pop("idea_query", None)
    elif origin == "draft":
        st.session_state.pop("batch_result", None)
    else:
        st.session_state.pop("audit_result", None)
        st.session_state.pop("audit_query", None)
        st.session_state.pop("build_result", None)
        st.session_state.pop("build_query", None)


def _render_interrupted_run_prompt(
    origin: str,
    error: Optional[str] = None,
    state: str = "failed",
    job_id: Optional[str] = None,
    final: Optional[dict] = None,
) -> None:
    """Prompt the user when a run timed out, stopped, or was interrupted:
    offer clean resumption from the checkpoint, full restart from beginning, or dismissal.
    """
    from research_assistant.shared import run_jobs, pipeline_status

    job = run_jobs.get_job(job_id) if job_id else None
    record = run_jobs.load_run(job_id) if job_id else None

    metadata = {}
    if job and getattr(job, "metadata", None):
        metadata.update(job.metadata)
    if record and record.get("metadata"):
        metadata.update(record["metadata"])

    final_snap = final if isinstance(final, dict) else {}
    if not final_snap and record and isinstance(record.get("final"), dict):
        final_snap = record["final"]

    inputs = metadata.get("inputs") or {}
    seed_file_path = (
        metadata.get("seed_file_path")
        or inputs.get("seed_file")
        or final_snap.get("seed_path")
        or (job.snapshot.get("seed_file") if job and job.snapshot else None)
        or (job.snapshot.get("seed_path") if job and job.snapshot else None)
    )
    label = (
        metadata.get("label")
        or (job.label if job else None)
        or (record.get("label") if record else None)
        or (os.path.basename(seed_file_path) if seed_file_path else "run")
    )

    interrupted_meta = (record.get("interrupted") if isinstance(record, dict) else None) or {}
    can_resume = bool(job_id and record and run_jobs.can_rehydrate_job(record))

    reason = error or final_snap.get("stopped")
    if not reason:
        if state == "timed_out":
            reason = "The previous run timed out before completion — progress was checkpointed safely."
        elif origin == "idea":
            reason = "Topic exploration was interrupted before completion."
        elif origin == "draft":
            reason = "Draft processing was interrupted before completion."
        else:
            reason = "The citation audit was interrupted or stopped before completion."

    title_prefix = (
        "Topic exploration"
        if origin == "idea"
        else ("Draft run" if origin == "draft" else "Citation audit")
    )

    with st.container(border=True):
        if state == "failed":
            st.error(f"**{title_prefix} error**: {reason}")
        elif state == "timed_out":
            st.warning(f"**{title_prefix} timed out**: {reason}")
        else:
            st.warning(f"**{title_prefix} interrupted**: {reason}")

        if seed_file_path:
            st.caption(f"Paper: `{os.path.basename(seed_file_path)}`")
        elif label:
            st.caption(f"Run: `{label}`")

        ckpt_bits = []
        if isinstance(interrupted_meta, dict) and interrupted_meta.get("stage_label"):
            s_lbl = interrupted_meta.get("stage_label")
            s_cur = interrupted_meta.get("current_step")
            s_tot = interrupted_meta.get("total_steps")
            step_part = f" (Step {s_cur}/{s_tot})" if s_cur and s_tot else ""
            item_cur = int(interrupted_meta.get("item_current") or 0)
            item_tot = int(interrupted_meta.get("item_total") or 0)
            item_part = f" — {item_cur}/{item_tot}" if item_tot > 0 else ""
            ckpt_bits.append(f"Reached **{s_lbl}**{step_part}{item_part}")
        done_nodes = final_snap.get("completed_nodes")
        if isinstance(done_nodes, list) and done_nodes:
            ckpt_bits.append("Completed stages: `" + ", ".join(str(n) for n in done_nodes) + "`")
        if ckpt_bits:
            st.caption(" · ".join(ckpt_bits))

        st.markdown("##### What would you like to do?")
        if can_resume:
            st.write(
                "Resume cleanly from the last saved checkpoint (skipping already-completed stages and items), "
                "restart from the beginning, or move on to a new run."
            )
            resume_btn_lbl = (
                "▶️ Resume from Point of Timeout"
                if state == "timed_out"
                else "▶️ Resume from Last Checkpoint"
            )
            if st.button(
                resume_btn_lbl,
                type="primary",
                use_container_width=True,
                key=f"btn_resume_{job_id or 'interrupted'}",
            ):
                if job_id and run_jobs.is_job_unwinding(job_id):
                    st.warning("Previous run is still stopping; please wait a moment and try again.", icon="⏳")
                else:
                    try:
                        resumed_job = run_jobs.resume_job(job_id, manual=True, force=False)
                    except run_jobs.JobQueueLimitReached as exc:
                        st.warning(
                            f"You already have {exc.limit} queued job(s). "
                            "Wait for one to start or cancel a queued run first.",
                            icon="⏳",
                        )
                        resumed_job = None
                    except run_jobs.JobBusy as busy:
                        st.warning(
                            f"A run is already active on the server ({busy.job.label}). "
                            "Wait for it to finish, then resume.",
                            icon="⏳",
                        )
                        resumed_job = None
                    if resumed_job is not None:
                        _clear_tab_results_for_origin(origin)
                        st.query_params["job"] = job_id
                        st.session_state["active_job"] = job_id
                        st.session_state["active_job_origin"] = origin
                        st.rerun(scope="app")
        else:
            st.write("Restart the pipeline from the beginning for this paper, or start with a new paper.")

        c_restart, c_new = st.columns(2)
        with c_restart:
            restart_type = "secondary" if can_resume else "primary"
            if st.button(
                "Restart Pipeline from Beginning",
                type=restart_type,
                use_container_width=True,
                key=f"btn_restart_{job_id or 'interrupted'}",
            ):
                if job_id and run_jobs.is_job_unwinding(job_id):
                    st.warning("Previous run is still stopping; please wait a moment and try again.", icon="⏳")
                elif can_resume and job_id:
                    try:
                        restarted_job = run_jobs.resume_job(job_id, manual=True, force=True)
                    except run_jobs.JobQueueLimitReached as exc:
                        st.warning(
                            f"You already have {exc.limit} queued job(s). "
                            "Wait for one to start or cancel a queued run first.",
                            icon="⏳",
                        )
                        restarted_job = None
                    except run_jobs.JobBusy as busy:
                        st.warning(
                            f"A run is already active on the server ({busy.job.label}). "
                            "Wait for it to finish, then restart.",
                            icon="⏳",
                        )
                        restarted_job = None
                    if restarted_job is not None:
                        _clear_tab_results_for_origin(origin)
                        st.query_params["job"] = job_id
                        st.session_state["active_job"] = job_id
                        st.session_state["active_job_origin"] = origin
                        st.rerun(scope="app")
                else:
                    if job_id:
                        pipeline_status.clear_cancel_request(job_id=job_id)
                        with pipeline_status.job_status_context(job_id):
                            pipeline_status.set_status(
                                active=False, stage="idle", stage_label="Idle",
                                detail="Restarting pipeline...", allow_clear_cancel=True,
                            )
                    elif not (run_jobs.list_active_jobs() or run_jobs.list_active_slots()):
                        pipeline_status.clear_cancel_request()
                        pipeline_status.set_status(
                            active=False, stage="idle", stage_label="Idle",
                            detail="Restarting pipeline...", allow_clear_cancel=True,
                        )
                    st.query_params.pop("job", None)
                    st.session_state.pop("active_job", None)
                    _clear_tab_results_for_origin(origin)
                    if job_id:
                        run_jobs.remove_job(job_id)

                    started: Optional[str] = "none"
                    if metadata.get("audit_only") and seed_file_path:
                        from research_assistant.ui.audit import _start_audit_job
                        started = _start_audit_job(seed_file_path, label=label, origin=origin, force=True)
                    elif seed_file_path or (inputs.get("query") or "").strip() or inputs.get("seed_url"):
                        started = _start_pipeline_job(
                            query=inputs.get("query", ""),
                            seed_url_val=inputs.get("seed_url"),
                            seed_file_path=seed_file_path,
                            ask=inputs.get("ask", True),
                            force=True,
                            audit_citations=inputs.get("audit_citations", True),
                            synthesis_mode=inputs.get("synthesis_mode"),
                            origin=origin,
                            enable_ocr=inputs.get("enable_ocr"),
                        )
                    if started:
                        st.rerun(scope="app")

        with c_new:
            dismiss_lbl = "Move on to a New Paper" if origin == "audit" else "Dismiss & Start New Run"
            if st.button(dismiss_lbl, use_container_width=True, key=f"btn_new_{job_id or 'interrupted'}"):
                if job_id and run_jobs.is_job_unwinding(job_id):
                    st.warning("Previous run is still stopping; please wait a moment and try again.", icon="⏳")
                else:
                    if job_id:
                        pipeline_status.clear_cancel_request(job_id=job_id)
                        with pipeline_status.job_status_context(job_id):
                            pipeline_status.set_status(
                                active=False, stage="idle", stage_label="Idle",
                                detail="Ready for new paper", allow_clear_cancel=True,
                            )
                        run_jobs.dismiss_run(job_id)
                        run_jobs.remove_job(job_id)
                    elif not (run_jobs.list_active_jobs() or run_jobs.list_active_slots()):
                        pipeline_status.clear_cancel_request()
                        pipeline_status.set_status(
                            active=False, stage="idle", stage_label="Idle",
                            detail="Ready for new paper", allow_clear_cancel=True,
                        )
                    st.query_params.pop("job", None)
                    st.session_state.pop("active_job", None)
                    st.session_state.pop("active_job_origin", None)
                    _clear_tab_results_for_origin(origin)
                    st.rerun(scope="app")


def _draft_result_adopted(final: dict) -> bool:
    """Has this session already taken a finished draft job's result? A refresh
    or a second browser has not; a later rerun of the same session has, and
    must not overwrite what the reader has done since."""
    if "verification" in final:
        return f"verification:{final.get('written')}" in st.session_state
    return "batch_result" in st.session_state


def _draft_job_kind(job_id: str) -> Optional[str]:
    """"cite" or "verify", from the job's metadata (registry, then disk)."""
    from research_assistant.shared import run_jobs

    job = run_jobs.get_job(job_id)
    if job is not None:
        return job.metadata.get("kind")
    record = run_jobs.load_run(job_id)
    return (record.get("metadata") or {}).get("kind") if record else None


def _discover_unattached_user_job(origin: str) -> Optional[str]:
    """Attach a returning user to their auto-resumed or timed-out run when `?job=` is absent."""
    from research_assistant.shared import run_jobs

    user_slug, _user_display = get_current_user()
    for active_j in run_jobs.list_active_jobs():
        j_owner = getattr(active_j, "owner", "") or "local"
        auto_att = int((getattr(active_j, "metadata", None) or {}).get("auto_resume_attempts", 0) or 0)
        if j_owner == user_slug and active_j.origin == origin and auto_att > 0:
            return active_j.job_id

    in_test_harness = "unittest" in sys.modules or bool(os.environ.get("PYTEST_CURRENT_TEST"))
    if in_test_harness and not getattr(run_jobs, "_ENABLE_UI_DISCOVERY_IN_TESTS", False):
        return None

    run_jobs.ensure_startup_reconciled()
    for active_j in run_jobs.list_active_jobs():
        j_owner = getattr(active_j, "owner", "") or "local"
        if j_owner == user_slug and active_j.origin == origin:
            return active_j.job_id

    resumable = run_jobs.list_resumable_runs(origin=origin, owner=user_slug, limit=1)
    for rec in resumable:
        if rec.get("state") == "timed_out":
            return rec.get("job_id")
    return None


def _handle_job_state(origin: str) -> bool:
    """Show a running job, adopt a finished one, explain a failed or timed-out one.

    The job id comes from this session (it started the run), from the URL
    (the page was refreshed, or opened elsewhere), or from startup timeout
    reconciliation for this user. Returns True when a running job or recovery
    card was rendered and the tab should show nothing else.
    """
    job_id = st.session_state.get("active_job") or st.query_params.get("job")
    if not job_id:
        job_id = _discover_unattached_user_job(origin)
        if not job_id:
            return False
    state, final, error, job_origin = _resolve_job(job_id)
    if job_origin not in (None, origin):
        return False  # belongs to the other tab
    if state in ("queued", "running"):
        _render_job_progress(job_id)
        return True
    if state == "done":
        if origin == "draft":
            if st.session_state.get("active_job") == job_id or not _draft_result_adopted(final or {}):
                _adopt_job_result(final or {}, "draft")
            return False
        already = st.session_state.get("idea_result" if origin == "idea" else "audit_result")
        if not already or st.session_state.get("active_job") == job_id:
            _adopt_job_result(final or {}, job_origin or origin)
        if origin == "audit" and final and final.get("stopped"):
            _render_interrupted_run_prompt(origin=origin, state="stopped", error=final.get("stopped"), job_id=job_id, final=final)
            return True
        return False
    if state == "timed_out":
        _render_interrupted_run_prompt(
            origin=origin,
            state="timed_out",
            error=error,
            job_id=job_id,
            final=final,
        )
        return True
    if state in ("failed", "cancelled"):
        if origin == "draft":
            # Say it once, then forget the job: left in the URL, a failed run's
            # error would repeat on every rerun and stack up beside the next,
            # unrelated one (a fresh upload error, say).
            kind = _draft_job_kind(job_id)
            st.session_state.pop("active_job", None)
            st.session_state.pop("active_job_origin", None)
            st.query_params.pop("job", None)
            if state == "failed":
                # One accurate error, not a traceback plus an unrelated message.
                what = "Verification" if kind == "verify" else "Citing"
                st.error(f"{what} failed: {error}", icon="❌")
            else:
                st.warning("The run was stopped before it finished.", icon="⏹️")
            return False
        if origin == "audit":
            _render_interrupted_run_prompt(origin=origin, state=state, error=error, job_id=job_id, final=final)
            return True
        st.session_state.pop("active_job", None)
        if state == "failed":
            st.error(f"The run failed: {error}", icon="❌")
        else:
            st.warning("The run was stopped before it finished.", icon="⏹️")
        return False
    st.info(
        f"No record of run `{job_id}` on this server — it may have been started before the last restart "
        "and not finished. Pick a recent run below or start a new one.",
        icon="ℹ️",
    )
    st.session_state.pop("active_job", None)
    return False


def _render_recent_runs(origin: str) -> None:
    """Open a finished run from disk without re-uploading anything."""
    from research_assistant.shared import run_jobs

    user_slug, _user_display = get_current_user()
    all_runs = run_jobs.list_runs(origin=origin, owner=None)
    if not all_runs:
        return
    with st.container(border=True):
        col_hdr, col_tog = st.columns([3, 1])
        with col_hdr:
            st.markdown("###### Recent runs")
        with col_tog:
            show_team = st.toggle("Show team runs", value=False, key=f"show_team_runs_{origin}")
        runs = all_runs if show_team else run_jobs.list_runs(origin=origin, owner=user_slug)
        if not runs:
            st.caption("No personal runs yet. Toggle **Show team runs** to view runs by other researchers.")
            return
        options: dict[str, str] = {}
        for r in runs:
            base = r.get("label") or r.get("seed_name") or r["job_id"]
            ts = (r.get("saved_at") or "")[:16].replace("T", " ")
            if show_team:
                who = r.get("owner_display") or r.get("owner") or "local"
                lbl = f"{base} — {who} — {ts}"
            else:
                lbl = f"{base} — {ts}"
            if lbl in options:
                short_id = r["job_id"][:6]
                lbl = f"{lbl} [{short_id}]"
            options[lbl] = r["job_id"]
        choice = st.selectbox("Open a finished run", list(options), key=f"recent_runs_{origin}", label_visibility="collapsed")
        if st.button("Open", key=f"open_recent_run_{origin}"):
            st.query_params["job"] = options[choice]
            st.session_state["active_job"] = options[choice]
            st.session_state["active_job_origin"] = origin
            st.rerun()
