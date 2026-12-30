"""Tab: cite and verify a whole draft. `chunks` is the corpus size shown in the sidebar."""

import json
import os
from typing import Literal

import streamlit as st

from research_assistant import config
from research_assistant.agents.agent8_verifier import verify_draft
from research_assistant.shared.draft_input import DraftInputError, read_draft, sidecar_path
from research_assistant.ui.common import _get_resources_mtime, get_cached_search_resources, get_current_user
from research_assistant.ui.jobs import _handle_job_state


def _run_cite(
    draft_path: str,
    out_path: str,
    search_resources,
    *,
    source_tex_path: str | None = None,
    source_docx_path: str | None = None,
) -> dict:
    """Job runner: cite the draft. Runs in a job thread (see shared/run_jobs.py),
    so it must never touch Streamlit; the session resolves *search_resources*
    first because the cache that holds them is a Streamlit one."""
    from research_assistant.agents import agent5_batch_citer
    from research_assistant.shared import pipeline_status

    pipeline_status.set_status(
        active=True,
        stage="respond",
        stage_label="Cite draft sentences",
        current_step=1,
        total_steps=1,
        item_unit="sentences",
        substage="Scanning draft sentences",
        detail="Grounding draft sentences against shared library…",
        workflow_steps=[
            {"key": "respond", "step": 1, "label": "Cite draft sentences", "state": "active", "summary": ""}
        ],
        reset_log=True,
    )
    pipeline_status.add_event("🚀 Started grounding and citing draft against shared library")
    try:
        citer_kwargs: dict = {"search_resources": search_resources}
        if source_tex_path:
            citer_kwargs["source_tex_path"] = source_tex_path
        if source_docx_path:
            citer_kwargs["source_docx_path"] = source_docx_path
        written = agent5_batch_citer.run_batch_citer(
            draft_path,
            out_path,
            **citer_kwargs,
        )
        if written and not pipeline_status.is_cancel_requested():
            pipeline_status.add_event("✅ Draft citing complete")
            pipeline_status.complete_workflow_step("respond", summary="Draft cited")
        return {"written": written}
    finally:
        pipeline_status.set_status(active=False, stage="idle", stage_label="Idle", detail="Draft citing complete")


def _run_verify(written: str, bib_path: str | None = None) -> dict:
    """Job runner: judge every citation in a cited draft. No Streamlit (job thread).
    The draft's path rides along so a session that was not there when the run
    started can file the result under the right draft."""
    from research_assistant.shared import pipeline_status

    pipeline_status.set_status(
        active=True,
        stage="respond",
        stage_label="Verify draft citations",
        current_step=1,
        total_steps=1,
        item_unit="citations",
        substage="Extracting cited claims from draft",
        detail="Verifying inserted citations against primary passages…",
        workflow_steps=[
            {"key": "respond", "step": 1, "label": "Verify draft citations", "state": "active", "summary": ""}
        ],
        reset_log=True,
    )
    pipeline_status.add_event("🚀 Started verifying cited draft against primary passages")
    try:
        ver_res = verify_draft(written, bib_path=bib_path) if bib_path else verify_draft(written)
        if not pipeline_status.is_cancel_requested():
            pipeline_status.add_event("✅ Draft citation verification complete")
            pipeline_status.complete_workflow_step("respond", summary="Verification complete")
        return {"verification": ver_res, "written": written}
    finally:
        pipeline_status.set_status(active=False, stage="idle", stage_label="Idle", detail="Draft verification complete")


def _start_draft_job(
    kind: Literal["cite", "verify"],
    text_or_path: str,
    *,
    raw_upload_name: str | None = None,
    raw_upload_bytes: bytes | None = None,
    bib_bytes: bytes | None = None,
) -> str | None:
    """Start citing a draft (*text_or_path* is its text) or verifying a cited
    one (*text_or_path* is the cited draft's path) as a server-side job and
    remember it in the URL, so a refresh finds the run again.

    Returns the job id, or None when it could not start (the reason is shown).
    """
    import tempfile

    from research_assistant.shared import pipeline_status, run_jobs

    user_slug, user_display = get_current_user()
    owner_for_id = "" if user_slug == "local" else user_slug
    draft_path = None
    out_path = None
    source_tex_path = None
    source_docx_path = None
    staged_bib_path = None
    if kind == "cite":
        try:
            cached_res = get_cached_search_resources(_get_resources_mtime())
        except Exception as exc:  # noqa: BLE001
            st.error(f"Citing failed: {exc}", icon="❌")
            return None
        os.makedirs(config.DRAFTS_DIR, exist_ok=True)
        # A fresh path per run: verification results are filed under it, so a
        # re-cited draft never shows an older draft's verification.
        with tempfile.NamedTemporaryFile(
            "w", suffix=".txt", dir=config.DRAFTS_DIR, delete=False, encoding="utf-8"
        ) as fh:
            fh.write(text_or_path)
            draft_path = fh.name
        out_path = sidecar_path(draft_path, "_cited.txt")
        low_up = (raw_upload_name or "").lower()
        if raw_upload_bytes and low_up.endswith(".tex"):
            source_tex_path = sidecar_path(draft_path, "_orig.tex")
            with open(source_tex_path, "wb") as tfh:
                tfh.write(raw_upload_bytes)
        elif raw_upload_bytes and low_up.endswith(".docx"):
            source_docx_path = sidecar_path(draft_path, "_orig.docx")
            with open(source_docx_path, "wb") as dfh:
                dfh.write(raw_upload_bytes)
        if bib_bytes:
            staged_bib_path = sidecar_path(out_path, ".bib")
            with open(staged_bib_path, "wb") as bfh:
                bfh.write(bib_bytes)
        job_id = run_jobs.job_id_for(f"draft-cite:{draft_path}", owner=owner_for_id)
        label = "Citing the draft"

        def runner():
            return _run_cite(
                draft_path,
                out_path,
                cached_res,
                source_tex_path=source_tex_path,
                source_docx_path=source_docx_path,
            )
    else:
        cand_bib = sidecar_path(text_or_path, ".bib")
        if os.path.isfile(cand_bib):
            staged_bib_path = cand_bib
        job_id = run_jobs.job_id_for(f"draft-verify:{text_or_path}", owner=owner_for_id)
        label = "Verifying citations"

        def runner():
            return _run_verify(text_or_path, bib_path=staged_bib_path)

    metadata = {"kind": kind, "label": label, "draft_path": draft_path or text_or_path}
    if out_path:
        metadata["out_path"] = out_path
    try:
        run_jobs.start_job(
            job_id,
            label,
            runner,
            origin="draft",
            metadata=metadata,
            clear_cancel=True,
            lane="readonly",
            queue=True,
            owner=user_slug,
            owner_display=user_display,
        )
    except run_jobs.JobQueueLimitReached as exc:
        if draft_path:
            try:
                os.unlink(draft_path)
            except OSError:
                pass
        st.warning(
            f"You already have {exc.limit} queued read-only job(s). "
            "Wait for one to start or cancel a queued run before submitting another.",
            icon="⏳",
        )
        return None
    except run_jobs.JobBusy as busy:
        if draft_path:
            try:
                os.unlink(draft_path)
            except OSError:
                pass
        st.warning(
            f"A run is already active on the server ({busy.job.label}). "
            "Wait for it to finish, or stop it from the sidebar, then submit again.",
            icon="⏳",
        )
        return None
    if kind == "cite":
        # The previous draft's result must not sit under this run's outcome.
        st.session_state.pop("batch_result", None)
    st.query_params["job"] = job_id
    st.session_state["active_job"] = job_id
    st.session_state["active_job_origin"] = "draft"
    return job_id


def summarize_draft_takeaway(totals: dict) -> str:
    """Plain-English verification summary for a cited draft without numeric metric boxes."""
    if not isinstance(totals, dict):
        return "Verification completed."
    flagged = int(totals.get("Contradicts", 0) or 0) + int(totals.get("Does not support", 0) or 0)
    unclear = int(totals.get("Unclear / insufficient evidence", 0) or 0)
    supported = int(totals.get("Supports", 0) or 0) + int(totals.get("Partially supports", 0) or 0)
    total = int(totals.get("total", 0) or 0)
    judged = int(totals.get("judged", 0) or 0)
    not_judged = max(0, total - judged)

    if total == 0:
        return "No citations were found in this draft to verify."
    if judged == 0 and not_judged > 0:
        return (
            "None of the inserted citations could be matched against sources currently in the library — "
            "open the verification report below for details."
        )
    if flagged > 0:
        return (
            "Some inserted citations conflict with or are not backed by the cited source text and should be reviewed first."
        )
    if unclear > 0 or not_judged > 0:
        if supported > 0:
            return (
                "No contradicted or unsupported citations were flagged; verified claims match the source text, "
                "with a subset requiring manual inspection."
            )
        return "Retrieved excerpts were inconclusive for the checked citations — review the report below manually."
    return "All checked citations match primary passages in the shared library, with no unsupported claims flagged."


def render_draft_tab(chunks):
    """Tab: cite and verify a whole draft. `chunks` is the corpus size shown in the sidebar."""
    st.subheader("Cite and verify a draft")
    st.caption(
        "Upload a draft (.txt, .md, .tex, or .docx) or paste text below. Compilable LaTeX (.tex) and Word (.docx) "
        "layouts are preserved on export, and an optional .bib file resolves pre-existing \\cite keys during verification."
    )
    if chunks == 0:
        st.info("No corpus yet — add papers in **Audit paper**, **Explore topic**, or **Library** first.")

    # A running or just-finished citing/verification job (this session's, or one
    # found in the URL after a refresh) is shown here instead of the form.
    if _handle_job_state("draft"):
        return

    up_c1, up_c2 = st.columns([2, 1])
    with up_c1:
        uploaded = st.file_uploader("Draft (.txt, .md, .tex, .docx)", type=["txt", "md", "tex", "docx"], key="batch_upload")
    with up_c2:
        uploaded_bib = st.file_uploader("Companion .bib (optional)", type=["bib"], key="batch_upload_bib")
    pasted = st.text_area("…or paste it here", height=200, key="batch_paste")
    run_batch = st.button("Cite the draft", type="primary", disabled=chunks == 0)

    if run_batch:
        raw_up_name = None
        raw_up_bytes = None
        bib_up_bytes = uploaded_bib.read() if uploaded_bib else None
        try:
            if uploaded:
                raw_up_name = uploaded.name
                raw_up_bytes = uploaded.read()
                text = read_draft(raw_up_name, raw_up_bytes)
            else:
                text = read_draft("pasted.txt", pasted.encode("utf-8"))
        except DraftInputError as exc:
            st.error(str(exc))
        else:
            if _start_draft_job(
                "cite",
                text,
                raw_upload_name=raw_up_name,
                raw_upload_bytes=raw_up_bytes,
                bib_bytes=bib_up_bytes,
            ):
                st.rerun()

    written = st.session_state.get("batch_result")
    if written is None and "batch_result" in st.session_state:
        st.error(
            "The citation-need check could not be aligned to the draft's "
            "sentences, so nothing was written. Try again, or shorten the draft "
            "if the model keeps truncating its reply."
        )
    elif written:
        with open(written, encoding="utf-8") as fh:
            cited = fh.read()
        st.markdown("###### Cited draft")
        st.text_area("Result", cited, height=260, key="batch_out")

        cited_tex_path = sidecar_path(written, "_cited.tex")
        cited_docx_path = sidecar_path(written, "_cited.docx")
        bib_out_path = sidecar_path(written, "_citations.bib")
        dl_cols = st.columns(4)
        dl_cols[0].download_button(
            "Download cited text",
            cited,
            file_name=os.path.basename(written),
            key=f"dl_cited_txt_{os.path.basename(written)}",
        )
        col_i = 1
        if os.path.isfile(cited_tex_path):
            with open(cited_tex_path, "r", encoding="utf-8") as tfh:
                dl_cols[col_i].download_button(
                    "Download cited .tex",
                    tfh.read(),
                    file_name="cited_manuscript.tex",
                    mime="application/x-tex",
                    key=f"dl_cited_tex_{os.path.basename(written)}",
                )
            col_i += 1
        if os.path.isfile(cited_docx_path):
            with open(cited_docx_path, "rb") as dfh:
                dl_cols[col_i].download_button(
                    "Download cited .docx",
                    dfh.read(),
                    file_name="cited_manuscript.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key=f"dl_cited_docx_{os.path.basename(written)}",
                )
            col_i += 1
        if os.path.isfile(bib_out_path):
            with open(bib_out_path, "r", encoding="utf-8") as bfh:
                bib_txt = bfh.read()
            if bib_txt.strip():
                dl_cols[min(col_i, 3)].download_button(
                    "Download BibTeX (.bib)",
                    bib_txt,
                    file_name="citations.bib",
                    mime="application/x-bibtex",
                    key=f"dl_cited_bib_{os.path.basename(written)}",
                )

        mapping_path = sidecar_path(written, "_citations.json")
        if os.path.exists(mapping_path):
            with open(mapping_path, encoding="utf-8") as fh:
                mapping = json.load(fh)
            with st.expander("Cited source mapping", expanded=False):
                st.json(mapping, expanded=False)

        report_path = sidecar_path(written, "_report.md")
        if os.path.exists(report_path):
            with open(report_path, encoding="utf-8") as fh:
                report = fh.read()
            with st.expander("Per-sentence decisions"):
                st.markdown(report)

        st.divider()
        st.caption(
            "Verification re-checks every inserted citation against the source it cites."
        )
        if st.button("Verify citations", key="verify_citations"):
            if _start_draft_job("verify", written):
                st.rerun()

        verification = st.session_state.get(f"verification:{written}")
        if verification:
            totals = verification.get("totals") or {}
            needs_review = sum(
                totals.get(j, 0)
                for j in ("Contradicts", "Does not support", "Unclear / insufficient evidence")
            )
            not_judged = max(0, int(totals.get("total", 0) or 0) - int(totals.get("judged", 0) or 0))

            with st.container(border=True):
                md_path = sidecar_path(written, "_verification.md")
                json_path = sidecar_path(written, "_verification.json")
                c_ver_h, c_ver_dl_md, c_ver_dl_json = st.columns([3, 1, 1])
                with c_ver_h:
                    st.markdown("##### Draft verification")
                    st.markdown(summarize_draft_takeaway(totals))
                if os.path.exists(md_path):
                    with open(md_path, encoding="utf-8") as fh:
                        report_md = fh.read()
                    with c_ver_dl_md:
                        st.download_button(
                            "Export Report (.md)",
                            data=report_md,
                            file_name=os.path.basename(md_path),
                            mime="text/markdown",
                            key=f"dl_verif_md_{os.path.basename(written)}",
                            help="Download verification report in Markdown",
                        )
                    if os.path.exists(json_path):
                        with open(json_path, encoding="utf-8") as jfh:
                            report_json = jfh.read()
                        with c_ver_dl_json:
                            st.download_button(
                                "Export Data (.json)",
                                data=report_json,
                                file_name=os.path.basename(json_path),
                                mime="application/json",
                                key=f"dl_verif_json_{os.path.basename(written)}",
                                help="Download raw JSON verification results",
                            )

                verif_items = verification.get("results") if isinstance(verification.get("results"), list) else []
                if verif_items:
                    att = [r for r in verif_items if isinstance(r, dict) and r.get("judgement") in ("Contradicts", "Does not support")]
                    supp = [r for r in verif_items if isinstance(r, dict) and r.get("judgement") in ("Supports", "Partially supports")]
                    other = [r for r in verif_items if isinstance(r, dict) and r not in att and r not in supp]
                    v_buckets = []
                    if att:
                        v_buckets.append(("Needs attention", att))
                    if supp:
                        v_buckets.append(("Verified & supported", supp))
                    if other:
                        v_buckets.append(("Inconclusive / unassessed", other))
                    if len(v_buckets) > 1:
                        v_buckets.append(("All checked citations", [r for r in verif_items if isinstance(r, dict)]))
                    if v_buckets:
                        v_labels = [lbl for lbl, _ in v_buckets]
                        v_choice = st.selectbox(
                            "Filter verified citations",
                            options=v_labels,
                            index=0,
                            key=f"draft_verif_filter_{os.path.basename(written)}",
                        )
                        chosen_rows = dict(v_buckets).get(v_choice, v_buckets[0][1])
                        for row in chosen_rows:
                            with st.container(border=True):
                                verdict_lbl = row.get("judgement") or row.get("outcome") or "Unassessed"
                                cite_lbl = row.get("citation") or row.get("key") or "Source"
                                st.markdown(f"**{verdict_lbl}** · {cite_lbl}")
                                d_left, d_right = st.columns(2)
                                with d_left:
                                    st.caption("Draft statement")
                                    st.markdown(f"> {row.get('sentence') or row.get('claim') or '—'}")
                                with d_right:
                                    st.caption("Passage in cited paper")
                                    span = row.get("supporting_span") or row.get("evidence") or "No passage retrieved."
                                    st.markdown(f"> {str(span)[:500]}")
                                if row.get("reason"):
                                    st.caption(f"Takeaway: {row['reason']}")

                if os.path.exists(md_path):
                    with st.expander(
                        "Full verification report",
                        expanded=(not verif_items) and (needs_review > 0 or not_judged > 0),
                    ):
                        st.markdown(report_md)
