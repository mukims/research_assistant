"""Tab: audit the citations of an uploaded manuscript against its references."""

import json
import os
import shutil
import tempfile
import time
import uuid
from typing import Literal

import streamlit as st

from research_assistant import config
from research_assistant.shared import pipeline_status, run_jobs
from research_assistant.shared.atomic import atomic_write_json
from research_assistant.shared.log import get_logger
from research_assistant.shared.paper_index import download_manifests_lock
from research_assistant.ui.audit import _start_audit_job
from research_assistant.ui.common import (
    _corpus_stats,
    _get_resources_mtime,
    get_cached_search_resources,
    get_current_user,
)
from research_assistant.ui.jobs import _handle_job_state, _render_recent_runs, _start_pipeline_job
from research_assistant.ui.results import _render_build
from research_assistant.ui.status import _render_live_pipeline_status

logger = get_logger("app")


def _research_answer_for_session(query: str, on_progress):
    """Related-work synthesis on this session's sidebar model (not the config default)."""
    from research_assistant.shared import retrieve

    return retrieve.research_answer(
        query,
        on_progress=on_progress,
        model=st.session_state.get("llm_model"),
        backend=st.session_state.get("llm_backend"),
    )


AUDIT_ONE_PAPER_ONLY = "Audit takes exactly one paper. To index several, use **Add papers to library**."


def _audit_mode(n_files: int, action: Literal["audit", "library"]) -> Literal["audit", "library", "error"]:
    """What a button press does, given how many PDFs the upload staged.

    The form used to guess from the count (one PDF audited, several were only
    indexed) and said so only in a tooltip. Now the button is the intent and the
    count can only contradict it: auditing needs exactly one paper.
    """
    if action == "library":
        return "library"
    return "audit" if n_files == 1 else "error"


def _stage_for_action(
    uploaded_files, action: Literal["audit", "library"], raw_dir: str | None = None
) -> tuple[list[dict], Literal["audit", "library", "error"]]:
    """Stage an upload and decide what the press does; only a valid press leaves files in RAW_DIR.

    agent1_extractor.run_extractor() processes every PDF in RAW_DIR, so PDFs staged there for an
    audit press that is then refused were processed by the user's next audit. The upload is staged
    in a temporary directory first (a ZIP counts by the PDFs staged from it) and copied into RAW_DIR,
    under the name staging gave it, only for a valid mode. Nothing already in RAW_DIR is removed.
    On "error" the records still describe what was found, but no file is kept.
    """
    from research_assistant.shared.batch_uploader import unpack_and_stage_uploads

    raw_dir = raw_dir or config.RAW_DIR
    tmp = tempfile.mkdtemp(prefix="marvin-upload-")
    try:
        staged = unpack_and_stage_uploads(uploaded_files, destination_dir=tmp)
        mode = _audit_mode(len(staged), action)
        if mode != "error" and staged:
            os.makedirs(raw_dir, exist_ok=True)
            for item in staged:
                dest = os.path.join(raw_dir, os.path.basename(item["path"]))
                # Overwrites a same-named file, as staging straight into RAW_DIR always did.
                shutil.copyfile(item["path"], dest)
                item["path"] = dest
        return staged, mode
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _record_staged_downloads(staged: list[dict]) -> None:
    """Merge staged upload records into DOWNLOADED_JSON_PATH under download_manifests_lock."""
    with download_manifests_lock():
        dl_manifest: dict = {}
        if os.path.exists(config.DOWNLOADED_JSON_PATH):
            with open(config.DOWNLOADED_JSON_PATH, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                dl_manifest = loaded
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for p in staged:
            k = p.get("key") or os.path.basename(p["path"])
            dl_manifest[k] = {
                "key": k,
                "title": p.get("title") or os.path.basename(p["path"]),
                "doi": p.get("doi"),
                "arxiv_id": p.get("arxiv_id"),
                "path": p["path"],
                "source": "upload",
                "fetched_at": now_iso,
            }
        atomic_write_json(config.DOWNLOADED_JSON_PATH, dl_manifest, ensure_ascii=False)


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def render_audit_tab():
    """Tab: audit the citations of an uploaded manuscript against its references."""
    _render_live_pipeline_status("tab_audit")

    st.subheader("Audit a manuscript")
    st.caption(
        "Upload a research manuscript (PDF or ZIP) to extract in-text citations, retrieve open-access references, "
        "and verify every claim against primary passages."
    )

    with st.form("upload_papers_form"):
        uploaded_files = st.file_uploader(
            "Select research paper(s) (.pdf or .zip)",
            type=["pdf", "zip"],
            accept_multiple_files=True,
            help="Upload one PDF to audit its citations, or several PDFs (or a .zip archive) to add to your library. "
            "The button you press decides which.",
        )
        exp_fn = getattr(st, "expander", None)
        opts_ctx = exp_fn("Options", expanded=False) if callable(exp_fn) else _NullContext()
        with opts_ctx:
            pdf_query = st.text_input(
                "Research topic / question (optional)",
                placeholder="e.g. computational modeling of lipid nanocarriers (leave blank to infer from paper)",
                help="If provided, used to synthesize an answer across the papers.",
            )
            c1, c2, c3 = st.columns(3)
            ask = c1.toggle("Synthesize answer", value=True, help="Formulate related-work synthesis.")
            force = c2.toggle("Force re-run", value=False)
            enable_ocr = c3.toggle(
                "Enable OCR",
                value=True,
                help="Enable OCR for scanned papers or notes without a digital text layer.",
            )
        b1, b2, _ = st.columns([1, 1, 2])
        submitted_audit = b1.form_submit_button(
            "Audit this paper",
            type="primary",
            help="Audit the in-text citations of one paper against the references it cites.",
        )
        submitted_library = b2.form_submit_button(
            "Add papers to library",
            help="Index one or more papers (or a .zip) into your corpus without auditing them.",
        )

    action = "audit" if submitted_audit else "library" if submitted_library else None
    if action:
        if not uploaded_files:
            st.warning("Please upload one or more PDF files (or a .zip) to begin.", icon="⚠️")
        else:
            staged, mode = _stage_for_action(uploaded_files, action)
            if not staged:
                st.error(
                    "No valid PDF documents found in the uploaded files. Check that files contain valid PDF headers (%PDF-).",
                    icon="⚠️",
                )
            elif mode == "error":
                st.error(AUDIT_ONE_PAPER_ONLY, icon="⚠️")
            elif mode == "audit":
                seed_file_path = staged[0]["path"]
                effective_q = pdf_query.strip()
                from research_assistant.shared.seed_audit import (
                    AUDIT_SCHEMA_VERSION,
                    cross_check_seed_audit,
                    get_cached_seed_audit,
                )

                raw_cached = get_cached_seed_audit(seed_file_path) if not force else None
                legacy_cache = bool(
                    raw_cached and raw_cached.get("audit_schema_version", 1) < AUDIT_SCHEMA_VERSION
                )
                cached = None if legacy_cache else raw_cached
                # A record exists but the judge never ran on it (backend was
                # down): the corpus already holds the seed and its references,
                # so only the audit is re-run — as a job, not in this session.
                stale = (
                    None if (cached or force or legacy_cache)
                    else get_cached_seed_audit(seed_file_path, include_failed=True)
                )
                if stale:
                    for key in ("audit_result", "audit_query", "build_result", "build_query"):
                        st.session_state.pop(key, None)
                    st.info(
                        "The previous audit of this paper never reached the judge (the model backend was down). "
                        "Its references are already indexed — re-running just the audit.",
                        icon="🔁",
                    )
                    _start_audit_job(
                        seed_file_path,
                        label=effective_q or staged[0].get("title") or os.path.basename(seed_file_path),
                        origin="audit",
                    )
                elif cached:
                    with st.status(
                        "⚡ Found existing audit — cross-checking references and reliability…",
                        expanded=True,
                    ) as status:
                        cached_res = get_cached_search_resources(_get_resources_mtime())
                        cc_cap = config.CITATION_AUDIT_MAX_CLAIMS if config.CITATION_AUDIT_MAX_CLAIMS > 0 else -1
                        audit_res, summary = cross_check_seed_audit(
                            seed_file_path, cached, search_resources=cached_res, max_new_claims=cc_cap
                        )
                        status.update(
                            label=f"Done — cross-checked in {summary['duration_seconds']:.1f}s!",
                            state="complete",
                        )

                    effective_final_q = (
                        effective_q
                        or staged[0].get("title")
                        or os.path.basename(seed_file_path)
                    )
                    final = {
                        "seed_path": seed_file_path,
                        "seed_label": effective_final_q,
                        "citation_audit": audit_res,
                        "from_cache": True,
                        "cross_check_summary": summary,
                    }
                    st.session_state["audit_result"] = final
                    st.session_state["audit_query"] = effective_final_q
                    st.session_state["build_result"] = final
                    st.session_state["build_query"] = effective_final_q
                else:
                    # The ten-minute path runs as a server-side job: this
                    # session (or any other, after a refresh) follows it by
                    # the job id in the URL and adopts the result when done.
                    for key in ("audit_result", "audit_query", "build_result", "build_query"):
                        st.session_state.pop(key, None)
                    _start_pipeline_job(
                        query=effective_q,
                        seed_url_val=None,
                        seed_file_path=seed_file_path,
                        ask=ask,
                        force=force,
                        audit_citations=True,
                        origin="audit",
                    )
            else:
                with st.status(f"Batch ingesting {len(staged)} papers into corpus…", expanded=True) as status:
                    batch_progress = st.progress(0.0, text=f"Preparing to ingest {len(staged)} papers…")
                    st.write(f"📁 Unpacked {len(staged)} documents.")
                    candidates = {p["path"]: p.get("title") or os.path.basename(p["path"]) for p in staged}

                    from research_assistant.shared.ingestion import ingest_pdfs

                    def _on_batch_progress(status_or_item_c=None, item_t=None, name=None, **kwargs):
                        try:
                            if isinstance(status_or_item_c, dict):
                                st_dict = status_or_item_c
                                item_c = st_dict.get("item_current", 0)
                                item_t = st_dict.get("item_total", 0)
                                name = st_dict.get("current_item_name") or st_dict.get("name") or ""
                                progress = st_dict.get("progress")
                                message = st_dict.get("detail") or st_dict.get("message") or ""
                                stage = st_dict.get("stage") or ""
                            else:
                                item_c = status_or_item_c if status_or_item_c is not None else 0
                                item_t = item_t if item_t is not None else 0
                                name = name or ""
                                progress = None
                                message = ""
                                stage = ""

                            if progress is not None:
                                try:
                                    pct = min(1.0, max(0.0, float(progress)))
                                except (ValueError, TypeError):
                                    pct = 0.0
                            else:
                                try:
                                    c_flt = float(item_c) if item_c is not None else 0.0
                                    t_flt = float(item_t) if item_t is not None else 0.0
                                    pct = min(1.0, max(0.0, c_flt / t_flt)) if t_flt > 0.0 else 0.0
                                except (ValueError, TypeError, ZeroDivisionError):
                                    pct = 0.0

                            name_str = str(name)[:40] if name is not None else ""
                            try:
                                has_t = float(item_t) > 0 if item_t is not None else False
                            except (ValueError, TypeError):
                                has_t = False

                            display_txt = str(message) if message else (
                                f"Parsing paper [{item_c}/{item_t}]: {name_str}" if has_t else f"Parsing paper: {name_str}"
                            )
                            batch_progress.progress(pct, text=display_txt)
                        except Exception:
                            pass

                    user_slug, user_display = get_current_user()
                    batch_id = f"batch-audit-{user_slug}-{uuid.uuid4().hex[:8]}"
                    batch_progress.progress(0.0, text="Waiting for an available pipeline slot…")

                    with pipeline_status.job_status_context(batch_id):
                        with run_jobs.acquire_lane_slot(
                            "pipeline",
                            batch_id,
                            owner=user_slug,
                            owner_display=user_display,
                            label="Batch Paper Ingestion",
                        ):
                            batch_progress.progress(0.0, text=f"Starting ingestion of {len(candidates)} papers…")
                            pipeline_status.register_progress_callback(_on_batch_progress)
                            try:
                                with pipeline_status.track_stage(
                                    "ingest_refs",
                                    "Batch Paper Ingestion",
                                    current_step=1,
                                    total_steps=1,
                                    item_total=len(candidates),
                                    detail=f"Batch ingesting {len(candidates)} papers",
                                    mark_idle_on_exit=True,
                                    last_summary=f"Batch ingested {len(candidates)} paper(s)",
                                ):
                                    ingest_res = ingest_pdfs(
                                        candidates,
                                        workers=config.INGEST_WORKERS,
                                        skip_ingested=not force,
                                        enable_ocr=enable_ocr,
                                    )
                            finally:
                                pipeline_status.unregister_progress_callback(_on_batch_progress)

                    if pipeline_status.is_cancel_requested(job_id=batch_id):
                        status.update(label="Batch ingestion stopped by user", state="error")
                        st.warning("Batch ingestion stopped by user.", icon="⏹️")
                    else:
                        if ingest_res.get("figure_images"):
                            st.write(f"🖼️ Embedded {ingest_res['figure_images']} figure(s)/table(s).")
                        scanned_empty = ingest_res.get("scanned_or_empty", [])
                        inserted = ingest_res.get("inserted", 0)
                        processed = ingest_res.get("processed", len(candidates))
                        skipped = ingest_res.get("skipped", 0)
                        st.write(f"✓ Parsed {processed} paper(s), skipped {skipped} duplicates, inserted {inserted} new chunks.")
                        if scanned_empty:
                            st.warning(f"⚠️ {len(scanned_empty)} file(s) had no extractable text: {', '.join(scanned_empty[:5])}")
                        summ = ingest_res.get("summaries") or {}
                        if summ.get("failed"):
                            st.warning(
                                f"⚠️ {summ['failed']} of {summ.get('attempted', summ['failed'])} paper summaries "
                                f"failed ({summ.get('error') or 'unknown error'}). Those papers will not be "
                                "found by topic search until their summaries are rebuilt."
                            )

                        try:
                            _record_staged_downloads(staged)
                        except Exception as e:
                            logger.warning("Could not update downloaded.json: %s", e)

                        answer = None
                        effective_q = pdf_query.strip() or (staged[0].get("title") if staged else "")
                        if ask and effective_q:
                            st.write("🧠 Formulating related-work synthesis across uploaded collection…")
                            from research_assistant.shared import retrieve

                            def _on_progress(stage, payload):
                                if stage == "shortlist":
                                    st.write("📚 Reading " + ", ".join(f"{p['key']} {p['citation'][:50]}" for p in payload["papers"]))
                                elif stage == "notes":
                                    mark = "📝" if payload.get("relevant", True) else "➖"
                                    st.write(f"{mark} {payload['key']} · {payload['citation'][:60]} ({payload.get('seconds', '?')}s)")
                                elif stage == "synthesis":
                                    st.write(f"🧠 Synthesis written ({payload.get('seconds', '?')}s)")

                            try:
                                answer = _research_answer_for_session(effective_q, _on_progress)
                            except Exception as exc:
                                logger.error("Synthesis failed: %s", exc)
                                answer = {
                                    "suggestion": f"Synthesis encountered an error: {exc}",
                                    "citations": [],
                                    "passages": [],
                                }

                        status.update(label=f"Done — {len(staged)} paper(s) indexed!", state="complete")

                        final = {
                            "seed_path": staged[0]["path"] if staged else None,
                            "seed_label": f"Uploaded collection ({len(staged)} papers)",
                            "batch_uploaded": staged,
                            "answer": answer,
                        }
                        effective_final_q = effective_q or "Uploaded paper collection"
                        st.session_state["audit_result"] = final
                        st.session_state["audit_query"] = effective_final_q
                        st.session_state["build_result"] = final
                        st.session_state["build_query"] = effective_final_q
                        _corpus_stats.clear()

    # A running job renders its own live view; a finished one is adopted
    # into session state here, so the read below must come after the call.
    job_running = _handle_job_state("audit")
    audit_res = st.session_state.get("audit_result") or st.session_state.get("build_result")
    if job_running:
        pass
    elif audit_res and (
        audit_res.get("citation_audit")
        or audit_res.get("audit")
        or audit_res.get("batch_uploaded")
        or audit_res.get("seed_path")
    ):
        _render_build(audit_res, st.session_state.get("audit_query") or st.session_state.get("build_query", ""))
    else:
        _render_recent_runs("audit")
        st.markdown("---")
        st.markdown(
            "##### How manuscript auditing works\n\n"
            "1. **Upload a manuscript** (`.pdf`) or add a batch of papers (`.zip`).\n"
            "2. **Reference extraction**: In-text citation markers are matched against the bibliography.\n"
            "3. **Open-access retrieval**: Full-text PDFs of cited works are fetched into the shared library.\n"
            "4. **Claim verification**: Every statement is checked side-by-side against passages in the cited paper."
        )
