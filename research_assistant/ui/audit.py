"""The citation-audit report for a seed paper, and the job that produces it."""

from __future__ import annotations

import json
import os
import re

import streamlit as st

from research_assistant.shared import pipeline_status
from research_assistant.ui.common import get_current_user

_VERDICT_BADGES = {
    "Supports": "🟢 Supports",
    "Partially supports": "🟡 Partially Supports",
    "Contradicts": "🔴 Contradicts",
    "Does not support": "🟠 Does Not Support",
    "Unclear / insufficient evidence": "⚪ Unclear / Insufficient Evidence",
}


_NOT_ASSESSED_BADGES = {
    "deferred_paywalled": "⏳ Deferred (Pending Evidence)",
    "not_downloaded": "🔒 Paywalled / Not In Corpus",
    "cap_exceeded": "⏸ Not Assessed (budget)",
    "cluster_skipped": "⏸ Not Assessed (cluster)",
    "not_attempted": "⏸ Not Assessed (backend down)",
    "retrieval_failed": "⏸ Not Assessed (retrieval failed)",
    "call_failed": "⏸ Not Assessed (model call failed)",
    "parse_failed": "⏸ Not Assessed (unparseable reply)",
    "no_evidence": "⏸ Not Assessed (no passages found)",
    "malformed_claim": "⏸ Not Assessed (sentence fragment)",
    "unresolved_ref": "⏸ Not Assessed (unmatched reference)",
}


def _audit_item_badge(item: dict) -> str:
    """The label a citation row wears. Outcome first: a verdict label is only
    ever shown for an item the judge produced a verdict for."""
    if not isinstance(item, dict):
        return "⏸ Not Assessed (unknown)"
    outcome = item.get("outcome")
    if outcome == "judged":
        return _VERDICT_BADGES.get(item.get("judgement") or "", "⚪ Unclear / Insufficient Evidence")
    if outcome == "not_a_claim":
        return f"🔧 Not a Claim ({item.get('role') or 'non-evidential'})"
    return _NOT_ASSESSED_BADGES.get(outcome or "", f"⏸ Not Assessed ({outcome or 'unknown'})")


def build_audit_filter_buckets(results: list) -> list[tuple[str, str, list[dict]]]:
    """Partition citation results into clean, non-overlapping filter buckets without count clutter."""
    from research_assistant.shared.seed_audit import unassessed_bucket

    valid_items = [r for r in (results or []) if isinstance(r, dict)]
    attention: list[dict] = []
    supported: list[dict] = []
    inconclusive: list[dict] = []
    missing: list[dict] = []
    non_claim: list[dict] = []

    for item in valid_items:
        outcome = item.get("outcome")
        judgement = item.get("judgement")
        if outcome == "judged":
            if judgement in ("Contradicts", "Does not support"):
                attention.append(item)
            elif judgement in ("Supports", "Partially supports"):
                supported.append(item)
            else:
                inconclusive.append(item)
        elif outcome in ("deferred_paywalled", "not_downloaded"):
            missing.append(item)
        elif unassessed_bucket(item) == "in_corpus_unjudged":
            inconclusive.append(item)
        else:
            non_claim.append(item)

    ordered = [
        ("attention", "Needs attention (contradicted or unsupported)", attention),
        ("supported", "Verified & supported", supported),
        ("inconclusive", "Inconclusive — check excerpt manually", inconclusive),
        ("missing", "Missing PDFs — upload to verify", missing),
        ("non_claim", "Method / software references (non-claim)", non_claim),
    ]
    non_empty = [(key, label, bucket_items) for key, label, bucket_items in ordered if bucket_items]
    if not non_empty:
        return [("all", "All citations", valid_items)]
    if len(non_empty) > 1:
        non_empty.append(("all", "All citations", valid_items))
    return non_empty


def summarize_audit_takeaway(results: list, totals: dict | None = None) -> str:
    """Plain-English audit summary sentence with zero competing metric boxes or count mismatches."""
    buckets = {k: items for k, _lbl, items in build_audit_filter_buckets(results) if k != "all"}
    has_attention = bool(buckets.get("attention"))
    has_supported = bool(buckets.get("supported"))
    has_inconclusive = bool(buckets.get("inconclusive"))
    has_missing = bool(buckets.get("missing"))

    if has_attention:
        parts = [
            "Some citations conflict with or are not reported in the cited source text and should be reviewed first."
        ]
        if has_supported:
            parts.append("Remaining verified claims match passages in the cited papers")
            if has_inconclusive or has_missing:
                parts[-1] += ", alongside citations with inconclusive excerpts or missing paywalled PDFs."
            else:
                parts[-1] += "."
        elif has_inconclusive or has_missing:
            parts.append("Other citations had inconclusive excerpts or missing full-text PDFs.")
        return " ".join(parts)

    if has_supported:
        if has_inconclusive and has_missing:
            return (
                "No contradicted or unsupported citations were flagged. Verified claims match the cited text, "
                "while remaining citations had inconclusive excerpts or missing paywalled PDFs."
            )
        if has_inconclusive:
            return (
                "No contradicted or unsupported citations were flagged. Verified claims match the cited text, "
                "with a subset requiring a manual check on inconclusive excerpts."
            )
        if has_missing:
            return (
                "All open-access citations match the cited literature with nothing flagged; "
                "remaining citations point to paywalled PDFs not yet in the library."
            )
        return "All evaluated citations match verbatim passages in the cited literature, with no unsupported claims flagged."

    if has_missing and not has_inconclusive:
        return (
            "Full-text PDFs for the cited references are not yet in the shared library — "
            "upload missing reference PDFs below to verify these statements."
        )
    if has_inconclusive:
        return "Retrieved passages were inconclusive for the evaluated citations — inspect the excerpts below manually."
    return "No empirical citation claims required verification in this document."


def _safe_explain_rubric(item: dict) -> str:
    from research_assistant.shared.seed_audit import explain_rubric_verdict

    try:
        return explain_rubric_verdict(item)
    except Exception:
        return ""


def _concise_item_takeaway(item: dict) -> str:
    outcome = item.get("outcome")
    reason = str(item.get("reason") or "").strip()
    if outcome == "judged":
        if reason:
            return reason
        rel_exp = str(item.get("reliability_explanation") or "").strip()
        if rel_exp:
            return rel_exp
        return _safe_explain_rubric(item) or "Evaluated against retrieved passages in the cited paper."
    if outcome == "deferred_paywalled":
        return (
            "Evaluation deferred — most cited references in this paragraph are missing from the library. "
            "Upload the missing PDFs below to verify."
        )
    if outcome == "not_downloaded":
        return "Reference Not Downloaded — full-text PDF was paywalled or unavailable, so this claim could not be checked."
    if reason:
        return reason
    rel_exp = str(item.get("reliability_explanation") or "").strip()
    if rel_exp:
        return rel_exp
    return _safe_explain_rubric(item) or "Not assessed."


def _render_rubric_diagnostics(item: dict) -> None:
    from research_assistant.shared.seed_audit import explain_verdict_steps

    meta_bits = []
    if item.get("judgement"):
        meta_bits.append(f"Verdict: `{item['judgement']}`")
    if item.get("confidence"):
        meta_bits.append(f"Confidence: `{item['confidence']}`")
    if item.get("evidence_sufficiency"):
        meta_bits.append(f"Sufficiency: `{item['evidence_sufficiency']}`")
    if meta_bits:
        st.caption(" · ".join(meta_bits))

    if item.get("reliability_badge"):
        rel_note = item.get("reliability_explanation") or ""
        st.caption(f"Reliability: `{item['reliability_badge']}`" + (f" — {rel_note}" if rel_note else ""))

    source_ass = item.get("source_assessment")
    if isinstance(source_ass, dict) and source_ass.get("badge"):
        grade_lbl = source_ass.get("grade_label") or ""
        rationale = source_ass.get("rationale") or ""
        st.caption(f"Source quality: `{source_ass['badge']}` ({grade_lbl}) · {rationale}")

    if item.get("search_query"):
        st.caption(f"Retrieval query: *{item['search_query']}*")

    if item.get("cited_summary"):
        st.caption(f"Cited paper summary: {item['cited_summary']}")

    slots = item.get("slots")
    if isinstance(slots, dict) and slots:
        slot_rows = []
        for slot_name in ("finding", "scope", "strength"):
            sdata = slots.get(slot_name)
            if isinstance(sdata, dict):
                asrt = sdata.get("assertion", "—")
                v = sdata.get("verdict", "—")
            else:
                asrt = "—"
                v = str(sdata or "—")
            slot_rows.append(f"| `{slot_name}` | {asrt} | `{v}` |")
        table_md = (
            "| Slot | Assertion | Evaluation |\n"
            "| :--- | :--- | :--- |\n"
            + "\n".join(slot_rows)
        )
        st.markdown(table_md)

    try:
        steps = explain_verdict_steps(item)
    except Exception:
        steps = []
    if steps:
        lines = [f"- **{lbl}:** {txt}" for lbl, txt in steps]
        st.markdown("\n".join(lines))


def _render_claim_item(item: dict) -> None:
    if not isinstance(item, dict):
        return
    ref_info = item.get("ref") if isinstance(item.get("ref"), dict) else {}
    ref_num = f"[{ref_info.get('index') or '?'}]"
    ref_title = str(ref_info.get("title") or item.get("cite_text") or "Unknown reference")
    ref_yr = f"({ref_info.get('year')})" if ref_info.get("year") else ""
    authors = ref_info.get("authors") if isinstance(ref_info.get("authors"), list) else []
    ref_auth = (", ".join(str(a) for a in authors[:2]) + (" et al." if len(authors) > 2 else "")) if authors else ""

    outcome = item.get("outcome")
    badge = _audit_item_badge(item)
    statement = str(item.get("sentence") or item.get("claim") or "—")

    with st.container(border=True):
        h_left, h_right = st.columns([5, 1])
        with h_left:
            st.markdown(f"**{badge}** · {ref_num} **{ref_title}** {ref_yr}")
            if ref_auth:
                st.caption(ref_auth)
        with h_right:
            if ref_info.get("doi"):
                doi_val = ref_info["doi"]
                st.markdown(f"[DOI ↗](https://doi.org/{doi_val})")

        c_claim, c_quote = st.columns(2)
        with c_claim:
            st.caption("Manuscript statement")
            st.markdown(f"> {statement}")
        with c_quote:
            st.caption("Passage in cited paper")
            if item.get("supporting_span"):
                span_txt = str(item["supporting_span"])
                st.markdown(f'> "{span_txt}"')
            elif item.get("evidence"):
                ev_txt = str(item["evidence"])[:600]
                st.markdown(f"> {ev_txt}")
            elif outcome == "deferred_paywalled":
                st.caption("Pending missing full-text PDFs in this paragraph.")
            elif outcome == "not_downloaded":
                st.caption("Full-text PDF is not in the shared library (paywalled or unavailable).")
            else:
                st.caption("No verbatim passage available.")

        if item.get("compound_missing_refs") and isinstance(item["compound_missing_refs"], list):
            c_missing = [m for m in item["compound_missing_refs"] if isinstance(m, dict)]
            if c_missing:
                c_names = [str(m.get("title") or f"[{m.get('index') or '?'}]") for m in c_missing]
                tail = " et al." if len(c_names) > 2 else ""
                joined_names = "; ".join(c_names[:2])
                st.caption(
                    f"Compound citation note: sentence also cites missing reference(s) ({joined_names}{tail}); "
                    "this source was evaluated on its own."
                )

        if item.get("artifacts") and isinstance(item["artifacts"], list):
            art_bits = [
                f"{a.get('label', 'Figure')} — {str(a.get('caption', ''))[:120]}"
                for a in item["artifacts"]
                if isinstance(a, dict) and a.get("caption")
            ]
            if art_bits:
                st.caption("Refers to: " + " · ".join(art_bits))

        takeaway = _concise_item_takeaway(item)
        st.markdown(f"**Takeaway:** {takeaway}")

        if outcome == "deferred_paywalled":
            missing_refs = item.get("paragraph_missing_refs")
            if isinstance(missing_refs, list):
                missing_titles = [
                    str(m.get("title") or f"[{m.get('index') or '?'}] {m.get('doi') or 'Unknown'}")
                    for m in missing_refs
                    if isinstance(m, dict)
                ]
                if missing_titles:
                    st.caption("Missing references in paragraph: " + "; ".join(missing_titles))

        if outcome == "judged":
            short_title = ref_title[:45]
            with st.expander(f"Rubric details · {badge} · {ref_num} {short_title}", expanded=False):
                _render_rubric_diagnostics(item)


def _render_deferred_uploads(audit: dict, final: dict, seed_path: str | None, stem: str, origin: str) -> None:
    from research_assistant.shared.seed_audit import (
        get_deferred_missing_references,
        save_and_register_reference_pdf,
    )

    deferred_missing = get_deferred_missing_references(audit)
    if not deferred_missing:
        return

    st.caption("Upload full-text PDFs for missing references below to include them in verification:")
    for idx, ref in enumerate(deferred_missing):
        if not isinstance(ref, dict):
            continue
        raw_xid = ref.get("xml_id") or str(ref.get("index") or idx)
        xid = re.sub(r"[^\w\-]", "_", str(raw_xid))
        ref_idx = ref.get("index")
        ref_idx_str = f"[{ref_idx}] " if ref_idx is not None else ""
        ref_title = str(ref.get("title") or "Unknown Title")
        ref_authors = ref.get("authors") if isinstance(ref.get("authors"), list) else []
        ref_year = ref.get("year")
        ref_doi = ref.get("doi")

        with st.container(border=True):
            st.markdown(f"**{ref_idx_str}{ref_title}**")

            meta_line = []
            if ref_authors:
                auth_str = ", ".join(str(a) for a in ref_authors[:3])
                if len(ref_authors) > 3:
                    auth_str += " et al."
                meta_line.append(f"Authors: {auth_str}")
            if ref_year:
                meta_line.append(f"Year: {ref_year}")
            if ref_doi:
                meta_line.append(f"[doi:{ref_doi}](https://doi.org/{ref_doi})")
            if meta_line:
                st.caption(" · ".join(meta_line))
            elif ref.get("raw_reference"):
                raw_snip = str(ref["raw_reference"])[:140]
                st.caption(f"Reference: *{raw_snip}*")

            affected = ref.get("affected_claims") or []
            dep_count = len(affected)
            with st.expander(f"Dependent Statement(s) in Seed Paper ({dep_count})", expanded=False):
                if affected:
                    for aff_sent in affected:
                        st.markdown(f'> "{aff_sent}"')
                else:
                    st.caption("No dependent statements recorded.")

            uploader_key = f"{origin}_upload_ref_{stem}_{xid}"
            short_ref_title = ref_title[:45]
            uploaded_file = st.file_uploader(
                f"Upload PDF for {short_ref_title}…",
                type=["pdf"],
                key=uploader_key,
                help="Upload the full-text PDF to unblock evaluation of citations to this work.",
            )

            if uploaded_file is not None:
                proc_key = f"processed_upload_{stem}_{xid}_{uploaded_file.size}"
                legacy_key = f"processed_upload_{stem}_{xid}"
                if (
                    proc_key not in st.session_state
                    and st.session_state.get(legacy_key) != uploaded_file.size
                ):
                    seed_name = os.path.basename(seed_path) if seed_path else ""
                    try:
                        reg_entry = save_and_register_reference_pdf(
                            uploaded_file.read(),
                            ref,
                            seed_pdf_name=seed_name,
                            original_filename=uploaded_file.name,
                        )
                        st.session_state[proc_key] = reg_entry
                        st.session_state[legacy_key] = uploaded_file.size
                        st.toast(f"Uploaded & indexed {ref_title}")
                    except Exception as exc:
                        st.error(f"Failed to process uploaded PDF: {exc}")

                if (
                    proc_key in st.session_state
                    or st.session_state.get(legacy_key) == uploaded_file.size
                ):
                    st.success(
                        f"PDF `{uploaded_file.name}` uploaded and indexed in knowledge base. Ready for re-audit."
                    )

    if seed_path and os.path.exists(seed_path):
        if st.button(
            "Re-run audit with uploaded papers",
            key=f"{origin}_btn_rerun_audit_uploaded",
            type="primary",
        ):
            label = final.get("seed_label") or final.get("query") or stem
            if _start_audit_job(seed_path, label=label, origin=origin, force=True, existing_final=final):
                st.rerun()


def _render_seed_citation_audit(final, origin="audit"):
    """The audit report for a run. `origin` is the tab drawing it ("audit" or "idea")."""
    if not isinstance(final, dict):
        return

    audit = final.get("citation_audit")
    seed_path = final.get("seed_path") or (audit.get("seed_path") if isinstance(audit, dict) else None)

    if not audit and seed_path and os.path.exists(seed_path):
        from research_assistant.shared.seed_audit import find_tei_for_seed

        if find_tei_for_seed(seed_path):
            with st.container(border=True):
                st.markdown("###### Citation verification")
                st.caption(
                    "Verify whether the references cited inside this paper support the statements made in its text."
                )
                if st.button(
                    "Verify paper citations",
                    key=f"{origin}_btn_run_seed_audit",
                    type="secondary",
                ):
                    label = (
                        final.get("seed_label")
                        or final.get("query")
                        or (os.path.splitext(os.path.basename(seed_path))[0] if seed_path else "seed_paper")
                    )
                    if _start_audit_job(seed_path, label=label, origin=origin, force=True, existing_final=final):
                        st.rerun()

    if not isinstance(audit, dict) or not audit:
        return

    totals = audit.get("totals") if isinstance(audit.get("totals"), dict) else {}
    results = audit.get("results") if isinstance(audit.get("results"), list) else []

    if not results:
        if audit.get("error"):
            err_msg = audit["error"]
            st.info(f"Citation verification: {err_msg}")
        return

    with st.container(border=True):
        from research_assistant.shared.seed_audit import (
            generate_seed_audit_markdown,
            get_deferred_missing_references,
        )

        stem = os.path.splitext(os.path.basename(seed_path))[0] if seed_path else "seed_paper"

        if final.get("from_cache") or audit.get("from_cache"):
            summary = final.get("cross_check_summary") or audit.get("cross_check_summary") or {}
            dur = summary.get("duration_seconds") if isinstance(summary, dict) else None
            dur_str = f" ({dur:.1f}s)" if isinstance(dur, (int, float)) else ""
            st.caption(f"Loaded from audit cache and cross-checked against current library{dur_str}.")

        if audit.get("aborted") and isinstance(audit["aborted"], dict):
            ab = audit["aborted"]
            st.error(
                f"Verification stopped early ({ab.get('reason')}) — remaining citations were not checked. "
                "Re-run once the model backend is reachable."
            )
            from research_assistant.ui.jobs import _render_interrupted_run_prompt

            _render_interrupted_run_prompt(
                origin=origin,
                state="aborted",
                error=ab.get("reason"),
                job_id=st.session_state.get("active_job") or st.query_params.get("job"),
                final=final,
            )

        # Header + Plain-English Takeaway (Option B — zero summary metric boxes!) + Exports
        c_title, c_dl1, c_dl2 = st.columns([3, 1, 1])
        with c_title:
            st.markdown("##### Citation verification")
            st.markdown(summarize_audit_takeaway(results, totals))

        md_report = generate_seed_audit_markdown(audit, seed_title=stem)
        with c_dl1:
            st.download_button(
                "Export Report (.md)",
                data=md_report,
                file_name=f"{stem}_citation_verification_report.md",
                mime="text/markdown",
                key=f"{origin}_btn_dl_seed_audit_md",
                help="Download complete verification report in Markdown.",
            )
        with c_dl2:
            st.download_button(
                "Export Data (.json)",
                data=json.dumps(audit, indent=2, ensure_ascii=False),
                file_name=f"{stem}_citation_audit.json",
                mime="application/json",
                key=f"{origin}_btn_dl_seed_audit_json",
                help="Download structured JSON verification data.",
            )

        buckets = build_audit_filter_buckets(results)
        bucket_labels = [lbl for _key, lbl, _items in buckets]
        label_to_bucket = {lbl: (key, b_items) for key, lbl, b_items in buckets}

        select_fn = getattr(st, "selectbox", None)
        if callable(select_fn):
            chosen_label = select_fn(
                "Filter citations",
                options=bucket_labels,
                index=0,
                key=f"{origin}_audit_filter_{stem}",
            )
        else:
            chosen_label = bucket_labels[0]
        selected_key, selected_items = label_to_bucket.get(chosen_label, buckets[0][0::2] if False else (buckets[0][0], buckets[0][2]))

        for it in selected_items:
            _render_claim_item(it)

        has_deferred = bool(
            totals.get("deferred_paywalled", 0)
            or any(isinstance(r, dict) and r.get("outcome") == "deferred_paywalled" for r in results)
        )
        deferred_missing = get_deferred_missing_references(audit) if has_deferred else []
        if deferred_missing:
            if selected_key == "missing":
                _render_deferred_uploads(audit, final, seed_path, stem, origin)
            else:
                with st.expander("Missing reference PDFs — upload to verify", expanded=False):
                    _render_deferred_uploads(audit, final, seed_path, stem, origin)

        uncited_claims = audit.get("uncited_claims") if isinstance(audit.get("uncited_claims"), list) else []
        if uncited_claims:
            with st.expander("Statements possibly needing attribution", expanded=False):
                st.caption("Uncited sentences in the manuscript body flagged by the citation-worthiness check.")
                for uc in uncited_claims:
                    if not isinstance(uc, dict):
                        continue
                    sec_lbl = uc.get("section_heading") or uc.get("section") or "body"
                    sent_txt = uc.get("sentence", "")
                    st.markdown(f'- **[{sec_lbl}]** "{sent_txt}"')

        if seed_path and os.path.exists(seed_path):
            if st.button("Re-run Seed Citation Audit", key=f"{origin}_btn_rerun_seed_audit"):
                label = final.get("seed_label") or final.get("query") or stem
                if _start_audit_job(seed_path, label=label, origin=origin, force=True, existing_final=final):
                    st.rerun()


def _start_audit_job(
    seed_file_path: str,
    label: str,
    origin: str = "audit",
    force: bool = True,
    existing_final: dict | None = None,
) -> str | None:
    """Re-run only the citation audit for a paper whose seed and references
    are already in the corpus — the case where a cached report exists but
    the judge never ran on it, or when the user explicitly triggers a re-run.
    Same job machinery as the full pipeline, so it too survives a refresh."""
    from research_assistant.shared import run_jobs
    from research_assistant.shared.seed_audit import audit_seed_citations

    user_slug, user_display = get_current_user()
    job_id = run_jobs.job_id_for(
        os.path.basename(seed_file_path),
        owner="" if user_slug == "local" else user_slug,
    )

    def runner():
        pipeline_status.set_status(
            active=True, stage="respond", stage_label="Auditing citations",
            current_step=5, total_steps=5, detail=f"Auditing citations for: {label[:50]}",
        )
        pipeline_status.add_event(f"Auditing citations: {label[:40]}")
        try:
            audit = audit_seed_citations(seed_file_path, force=force, skip_if_cached=not force)
            pipeline_status.add_event("Seed citation audit complete")
            result = dict(existing_final or {})
            result.update({
                "seed_path": seed_file_path,
                "seed_label": label,
                "citation_audit": audit,
                "audit_only": True,
            })
            return result
        finally:
            pipeline_status.set_status(active=False, stage="idle", stage_label="Idle", detail="Audit complete")

    metadata = {
        "seed_file_path": seed_file_path,
        "label": label,
        "audit_only": True,
        "origin": origin,
        "force": force,
    }
    try:
        run_jobs.start_job(
            job_id,
            label,
            runner,
            origin=origin,
            metadata=metadata,
            clear_cancel=True,
            lane="readonly",
            queue=True,
            owner=user_slug,
            owner_display=user_display,
        )
    except run_jobs.JobQueueLimitReached as exc:
        st.warning(
            f"You already have {exc.limit} queued read-only job(s). "
            "Wait for one to start or cancel a queued run before submitting another."
        )
        return None
    except run_jobs.JobBusy as busy:
        st.warning(
            f"A run is already active on the server ({busy.job.label}). "
            "Wait for it to finish, or stop it from the sidebar, then submit again."
        )
        return None
    stale = ("idea_result", "idea_query") if origin == "idea" else ("audit_result", "audit_query", "build_result", "build_query")
    for key in stale:
        st.session_state.pop(key, None)
    st.query_params["job"] = job_id
    st.session_state["active_job"] = job_id
    st.session_state["active_job_origin"] = origin
    return job_id
