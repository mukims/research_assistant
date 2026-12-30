"""
orchestrate.py — run the whole pipeline for one research idea, as a LangGraph.

    python orchestrate.py --query "topological protection in disordered wires"
    python orchestrate.py --query "..." --ask --workers 4 --force

The graph:

    START
      │
      ▼
    discover ──(no seed, --ask)──► fallback ──► END   answer from the model alone
      │       ──(no seed, no --ask)──────────► END
      ▼
    ingest_seed        index the seed paper itself, not just what it cites
      │
      ▼
    extract  ──(both strategies found nothing)────► END
      │
      ▼
    fetch              open-access PDFs for the seed's references   (Agent 2)
      │
      ▼
    ingest_refs        chunk, embed, summarise everything fetched   (Agent 3)
      │
      ├──(--ask)──► respond ──► END                 two-stage retrieval + synthesis
      └─────────────────────────► END

Each node wraps the same agent entry point you'd otherwise call by hand, and
every agent keeps its own on-disk state (seed_papers.json,
extracted_citations.json, downloaded.json, the ChromaDB store) — so a run that
dies partway is resumed by simply running this again.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import threading
import time
from typing import Callable, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, END, StateGraph

from research_assistant.agents import (
    agent0_discoverer, agent1_extractor, agent2_fetcher, agent3_ingestor,
)
from research_assistant import config
from research_assistant.config import GROBID_SERVER
from research_assistant.shared.ingestion import ingest_pdfs
from research_assistant.shared.log import get_logger
from research_assistant.shared import pipeline_status

logger = get_logger("orchestrate")


# ─── Graph state ─────────────────────────────────────────────────────────────


class _Inputs(TypedDict):
    query: str
    workers: int
    force: bool
    ask: bool


class PipelineState(_Inputs, total=False):
    # Optional: seed straight from this PDF / arXiv link instead of searching
    # (the fallback when the search finds nothing open-access).
    seed_url: Optional[str]
    # Optional: seed directly from an uploaded or local PDF file.
    seed_file: Optional[str]
    # Filled in as the graph runs.
    seed_path: Optional[str]
    seed_label: Optional[str]
    seed_paths: Optional[dict[str, str]]
    seed_top_k: Optional[int]
    fetch_max_papers: Optional[int]
    fetched_keys: Optional[list[str]]
    enable_ocr: Optional[bool]
    references_ok: bool
    extraction: Optional[dict]
    answer: Optional[dict]
    citation_audit: Optional[dict]
    audit_citations: Optional[bool]
    check_uncited: Optional[bool]
    audit_max_claims: Optional[int]
    bib_path: Optional[str]
    stopped: Optional[str]   # reason the run ended early, if it did
    discovery_trace: Optional[dict]
    context_profile: Optional[dict]
    synthesis_mode: Optional[str]
    # The session's chat model for this run (sidebar choice). None → the
    # configured default. Carried in state, not read from config, so a model
    # picked in one browser session cannot change another session's run.
    model: Optional[str]
    backend: Optional[str]
    # Checkpoint bookkeeping for resuming timed-out / interrupted runs cleanly.
    completed_nodes: Optional[list[str]]
    resumed_from_node: Optional[str]


_SNAPSHOT_TLS = threading.local()


def _banner(title: str) -> None:
    logger.info("─" * 60)
    logger.info(title)
    logger.info("─" * 60)


def resolve_seed_pdf_path(seed_path: str | None) -> str | None:
    """Resolve a seed PDF path even after Stage 3 moves it into RAW_DIR/processed/."""
    if not seed_path:
        return None
    if os.path.isfile(seed_path):
        return seed_path
    base = os.path.basename(seed_path)
    for sub in ("", "processed", "failed"):
        cand = os.path.join(config.RAW_DIR, sub, base) if sub else os.path.join(config.RAW_DIR, base)
        if os.path.isfile(cand):
            return cand
    try:
        from research_assistant.shared.ingestion import pdf_key
        from research_assistant.shared.paper_index import PaperIndex

        idx = PaperIndex.load(config.PAPER_INDEX_PATH)
        entry = idx.get(pdf_key(seed_path))
        if entry and entry.path and os.path.isfile(entry.path):
            return entry.path
    except Exception:
        pass
    return seed_path


def _append_completed_node(state: PipelineState, node_name: str) -> list[str]:
    prev = list(state.get("completed_nodes") or [])
    if node_name not in prev:
        prev.append(node_name)
    return prev


def _recover_fetched_keys_for_seeds(state: PipelineState) -> list[str] | None:
    """Reconstruct target source_keys for the seed's bibliography from extracted_citations.json."""
    if not os.path.isfile(config.EXTRACTED_CITATIONS_PATH):
        return None
    seed_paths_map = state.get("seed_paths") or {}
    seed_names = {os.path.basename(p) for p in seed_paths_map.keys() if p}
    if not seed_names and state.get("seed_path"):
        seed_names.add(os.path.basename(state["seed_path"]))
    if not seed_names:
        return None
    try:
        from research_assistant.shared.source_key import source_key

        with open(config.EXTRACTED_CITATIONS_PATH, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        refs = payload.get("references") if isinstance(payload, dict) else None
        if not isinstance(refs, list):
            return None
        matched_refs = [r for r in refs if isinstance(r, dict) and r.get("source_file") in seed_names]
        if not matched_refs:
            return None
        keys = {k for r in matched_refs if (k := source_key(r))}
        return sorted(keys) if keys else None
    except Exception:
        return None


def _cancel_stop_reason() -> str:
    if pipeline_status.is_timed_out_requested():
        return "Previous run timed out"
    return "Pipeline stopped by user via UI"


# ─── Nodes ───────────────────────────────────────────────────────────────────


def discover(state: PipelineState) -> dict:
    if pipeline_status.is_cancel_requested():
        return {"stopped": _cancel_stop_reason()}
    query = (state.get("query") or "").strip()
    force = state.get("force", False)
    seed_url = (state.get("seed_url") or "").strip()
    seed_file = (state.get("seed_file") or "").strip()

    with pipeline_status.track_stage("discover", "Finding seed paper", current_step=1, total_steps=5):
        if seed_file:
            _banner("discover — seeding from uploaded / local PDF")
            fname = os.path.basename(seed_file)
            pipeline_status.update_progress(
                substage="Validating uploaded document",
                detail=f"Loading uploaded manuscript: {pipeline_status.short_text(fname, 60)}",
                current_item_name=pipeline_status.short_text(fname, 65),
            )
            path = agent0_discoverer.discover_from_file(query, seed_file, force=force)
            fail = f"could not load seed PDF ({fname}) — file is missing or not a valid PDF"
        elif seed_url:
            _banner("discover — seeding from the supplied link")
            short_url = pipeline_status.short_text(seed_url, 60)
            pipeline_status.update_progress(
                substage="Downloading paper from URL",
                detail=f"Downloading manuscript from link: {short_url}",
                current_item_name=short_url,
            )
            path = agent0_discoverer.discover_from_url(query, seed_url, force=force)
            fail = f"could not download a PDF from {seed_url}"
        else:
            _banner("discover — finding a seed paper")
            short_q = pipeline_status.short_text(query, 55)
            pipeline_status.update_progress(
                substage="Searching open-access literature",
                detail=f"Searching arXiv, OpenAlex & Semantic Scholar for: {short_q}",
                current_item_name=short_q,
            )
            seed_top_k = state.get("seed_top_k")
            if seed_top_k is not None:
                path = agent0_discoverer.discover(query, force=force, top_k=seed_top_k)
            else:
                path = agent0_discoverer.discover(query, force=force)
            fail = (
                "no open-access PDF found for that query — supply an arXiv or "
                "open-access PDF link or upload a PDF to seed from directly"
            )

        if not path:
            pipeline_status.add_event(
                f"⚠️ No open-access seed PDF found for query: {pipeline_status.short_text(query, 50)}"
            )
            return {"seed_path": None, "stopped": fail}
        if pipeline_status.is_cancel_requested():
            return {"seed_path": path, "stopped": _cancel_stop_reason()}

        seed = agent0_discoverer.get_seed(query) or {}
        if not seed:
            seed, q = agent0_discoverer.get_seed_by_path(path)
            if q:
                query = q
            else:
                seed = {}

        label = seed.get("title") or seed.get("key") or os.path.basename(path)
        seed_paths = {path: label}
        for extra in seed.get("additional_seeds") or []:
            if isinstance(extra, dict) and extra.get("path") and os.path.exists(extra["path"]):
                extra_label = extra.get("title") or extra.get("key") or os.path.basename(extra["path"])
                seed_paths[extra["path"]] = extra_label

        from research_assistant.shared.pdf_metadata import format_pdf_stats_brief, inspect_pdf_stats

        seed_stats = inspect_pdf_stats(path, title_hint=label) if os.path.isfile(path) else {}
        resolved_seed_title = seed_stats.get("title") or label
        extra_note = f" (+{len(seed_paths) - 1} more)" if len(seed_paths) > 1 else ""
        short_label = pipeline_status.short_text(resolved_seed_title, 62)
        seed_brief = format_pdf_stats_brief(seed_stats, include_chunks=False)
        brief_sfx = f" ({seed_brief})" if seed_brief else ""
        ready_verb = "Manuscript ready" if seed_file else ("Downloaded seed paper" if seed_url else "Selected seed paper")
        seed_doc_card = (
            {
                **seed_stats,
                "title": resolved_seed_title,
                "role": "Uploaded manuscript" if seed_file else "Seed paper",
            }
            if seed_stats
            else None
        )
        pipeline_status.add_event(f"✅ {ready_verb}: {short_label}{extra_note}{brief_sfx}")
        pipeline_status.update_progress(
            current_item_name=short_label,
            substage="",
            detail=f"{ready_verb}: {short_label}{extra_note}{brief_sfx}",
            active_doc=seed_doc_card,
        )
        step1_sum = f"{short_label}{extra_note}" + (f" · {seed_brief}" if seed_brief else "")
        pipeline_status.complete_workflow_step("discover", summary=step1_sum)
        result: dict = {
            "seed_path": path,
            "seed_label": label,
            "seed_paths": seed_paths,
        }
        trace = agent0_discoverer.get_discovery_trace(query)
        if trace:
            result["discovery_trace"] = trace
            if trace.get("context_profile"):
                result["context_profile"] = trace["context_profile"]
        if query and query != state.get("query"):
            result["query"] = query
        return result


def ingest_seed(state: PipelineState) -> dict:
    if pipeline_status.is_cancel_requested():
        return {"stopped": _cancel_stop_reason()}
    # Fast-path pure manuscript audits (Tab 1 default: audit_citations=True, ask=False)
    # so Phase-1 bibliography/retraction triage starts immediately without waiting minutes
    # for Docling + VLM + summary indexing on the seed manuscript itself.
    if state.get("audit_citations") is True and state.get("ask") is False:
        logger.info("Direct citation audit mode: proceeding straight to bibliography extraction.")
        return {}
    _banner("ingest_seed — indexing the seed paper itself")
    label = state.get("seed_label") or os.path.basename(state.get("seed_path", "seed"))
    raw_seed_map = state.get("seed_paths") or {state["seed_path"]: label}
    seed_map: dict[str, str] = {}
    for p, lbl in raw_seed_map.items():
        resolved = resolve_seed_pdf_path(p) or p
        seed_map[resolved] = lbl

    ingest_kwargs = {
        "workers": state.get("workers", 1),
        "skip_ingested": not state.get("force", False),
    }
    if state.get("enable_ocr") is not None:
        ingest_kwargs["enable_ocr"] = state["enable_ocr"]

    from research_assistant.shared.pdf_metadata import inspect_pdf_stats

    first_seed_path = next(iter(seed_map.keys()), "")
    seed_doc_stats = inspect_pdf_stats(first_seed_path, title_hint=label) if os.path.isfile(first_seed_path) else {}
    short_lbl = pipeline_status.short_text(seed_doc_stats.get("title") or label, 60)
    seed_cnt_str = pipeline_status.pluralize(len(seed_map), "seed paper")
    with pipeline_status.track_stage("ingest_seed", "Indexing seed paper", current_step=2, total_steps=5, item_unit="papers"):
        pipeline_status.update_progress(
            current_item_name=short_lbl,
            item_unit="papers",
            substage="Indexing seed paper into shared library",
            detail=f"Indexing {seed_cnt_str}: {short_lbl}",
            active_doc={**seed_doc_stats, "role": "Indexing seed paper"} if seed_doc_stats else None,
        )
        pipeline_status.add_event(f"📥 Indexing {seed_cnt_str}: {short_lbl}")
        ingest_pdfs(seed_map, **ingest_kwargs)
        if pipeline_status.is_cancel_requested():
            return {"stopped": _cancel_stop_reason()}
        pipeline_status.add_event(f"✅ Indexed {seed_cnt_str}: {short_lbl}")
        pipeline_status.complete_workflow_step("ingest_seed", summary=f"{seed_cnt_str} indexed")
        return {}


def extract(state: PipelineState) -> dict:
    if pipeline_status.is_cancel_requested():
        return {"stopped": _cancel_stop_reason()}
    _banner("extract — mining the seed's reference list")
    seed_paths_map = state.get("seed_paths") or {}
    target_pdfs = [p for p in seed_paths_map.keys() if p]
    if not target_pdfs and state.get("seed_path"):
        target_pdfs = [state["seed_path"]]

    with pipeline_status.track_stage(
        "extract",
        "Extracting reference list",
        current_step=3,
        total_steps=5,
        item_unit="manuscripts",
        substage="Parsing bibliography entries",
        detail="Extracting bibliography and inline citation markers from manuscript…",
    ):
        from research_assistant.shared.universal_extractor import detect_document_format

        primary_seed = resolve_seed_pdf_path(target_pdfs[0]) if target_pdfs else None
        seed_fmt = detect_document_format(primary_seed) if (primary_seed and os.path.isfile(primary_seed)) else "pdf"

        if seed_fmt in {"tex", "docx", "md", "txt"} and primary_seed:
            from research_assistant.audit.manuscript_claims import (
                extract_claims_from_manuscript,
                register_manuscript_references_for_fetcher,
            )

            ms_name = os.path.basename(primary_seed)
            pipeline_status.update_progress(
                item_current=0,
                item_total=1,
                item_unit="manuscripts",
                current_item_name=pipeline_status.short_text(ms_name, 65),
                substage=f"Parsing {seed_fmt.upper()} manuscript & bibliography",
                detail=f"Extracting inline citations and reference entries from {pipeline_status.short_text(ms_name, 55)}…",
            )
            m_claims, m_bib, _ = extract_claims_from_manuscript(primary_seed, bib_path=state.get("bib_path"))
            ref_n = register_manuscript_references_for_fetcher(primary_seed, m_bib, claims=m_claims)
            result = {"reference_count": ref_n, "pdf_count": 1, "format": seed_fmt}
            if ref_n:
                pipeline_status.add_event(
                    f"📖 Extracted {pipeline_status.pluralize(ref_n, 'reference')} "
                    f"and {pipeline_status.pluralize(len(m_claims), 'in-text citation')} "
                    f"from {seed_fmt.upper()} manuscript"
                )
        elif target_pdfs:
            try:
                result = agent1_extractor.run_extractor(target_pdfs=target_pdfs)
            except TypeError:
                result = agent1_extractor.run_extractor()
        else:
            result = agent1_extractor.run_extractor()

        if pipeline_status.is_cancel_requested():
            return {"stopped": _cancel_stop_reason()}
        if not result or not result.get("reference_count"):
            if seed_fmt in {"tex", "docx", "md", "txt"}:
                fail_msg = (
                    "No references could be parsed from the uploaded manuscript or companion .bib file. "
                    "Include a References section or attach a .bib bibliography."
                )
            else:
                # Both strategies came up empty: GROBID down *and* no recognisable numbered
                # reference list. There is nothing to fetch, so stop — but say which failed.
                fail_msg = (
                    "No references could be extracted from the seed paper. GROBID at "
                    f"{GROBID_SERVER} is unreachable and pattern-based extraction found no "
                    "numbered reference list — the PDF may be a scan with no text layer. "
                    f"Check: curl {GROBID_SERVER}/api/isalive"
                )
            pipeline_status.add_event("⚠️ No references could be extracted from the manuscript")
            return {"references_ok": False, "stopped": fail_msg}

        ref_total = int(result.get("reference_count") or 0)
        extract_summary = f"{pipeline_status.pluralize(ref_total, 'reference')} extracted"

        # Phase-1 (<10s) instant bibliography, fabrication & retraction triage snapshot
        triage_audit: Optional[dict] = None
        snap_cb = getattr(_SNAPSHOT_TLS, "on_snapshot", None)
        if callable(snap_cb) and state.get("audit_citations") and primary_seed and not os.environ.get("PYTEST_CURRENT_TEST"):
            try:
                from research_assistant.audit.biblio_check import verify_bibliography_entries
                from research_assistant.shared import seed_audit as _sa

                pipeline_status.update_progress(
                    substage="Checking bibliography against Crossref & OpenAlex",
                    detail=f"Verifying {pipeline_status.pluralize(ref_total, 'reference')} for catalog accuracy and retractions…",
                )
                if seed_fmt in {"tex", "docx", "md", "txt"}:
                    triage_claims = m_claims
                else:
                    tei_p = _sa.find_tei_for_seed(primary_seed)
                    triage_claims = _sa.extract_seed_citation_claims(tei_p, seed_pdf_path=primary_seed) if tei_p else []
                if triage_claims:
                    bib_triage = verify_bibliography_entries(triage_claims)
                    preview_items = [
                        {**dict(tc), "outcome": tc.get("outcome") or "not_attempted"}
                        for tc in triage_claims
                    ]
                    triage_totals = _sa.compute_totals(preview_items)
                    bib_summary = bib_triage.get("summary", {}) if isinstance(bib_triage, dict) else {}
                    triage_totals["bibliography"] = bib_summary
                    verified_cnt = int(bib_summary.get("Correct", 0) or 0)
                    flagged_cnt = int(bib_summary.get("Major inconsistency", 0) or 0) + int(
                        bib_summary.get("Minor inconsistency", 0) or 0
                    )
                    retracted_cnt = int(bib_summary.get("retracted", 0) or 0)
                    bib_bits = [f"{verified_cnt} verified in catalog"]
                    if flagged_cnt:
                        bib_bits.append(f"{pipeline_status.pluralize(flagged_cnt, 'metadata discrepancy', 'metadata discrepancies')}")
                    if retracted_cnt:
                        bib_bits.append(f"{retracted_cnt} retracted")
                    pipeline_status.add_event(f"🔎 Bibliography catalog check: {', '.join(bib_bits)}")
                    extract_summary = f"{pipeline_status.pluralize(ref_total, 'reference')} · {verified_cnt} catalog-verified"
                    triage_audit = {
                        "audit_schema_version": _sa.AUDIT_SCHEMA_VERSION,
                        "seed_path": primary_seed,
                        "seed_name": os.path.basename(primary_seed),
                        "phase": "triage",
                        "totals": triage_totals,
                        "results": preview_items,
                        "bibliography_audit": bib_triage,
                    }
                    snap_cb({**state, "references_ok": True, "extraction": result, "citation_audit": triage_audit, "_last_node": "extract_triage"})
            except Exception as exc:
                logger.debug("Phase-1 triage snapshot skipped: %s", exc)

        pipeline_status.complete_workflow_step("extract", summary=extract_summary)
        extract_out: dict = {"references_ok": True, "extraction": result}
        if triage_audit is not None:
            extract_out["citation_audit"] = triage_audit
        return extract_out


def fetch(state: PipelineState) -> dict:
    if pipeline_status.is_cancel_requested():
        return {"stopped": _cancel_stop_reason()}
    _banner("fetch — downloading the referenced papers (Agent 2)")
    seed_paths_map = state.get("seed_paths") or {}
    seed_names = [os.path.basename(p) for p in seed_paths_map.keys() if p]
    if not seed_names and state.get("seed_path"):
        seed_names = [os.path.basename(state["seed_path"])]
    seed_name = seed_names[0] if seed_names else None
    # When citation auditing is requested, never truncate the seed's bibliography
    effective_max_papers = 0 if state.get("audit_citations") else state.get("fetch_max_papers")
    with pipeline_status.track_stage(
        "fetch",
        "Fetching referenced papers",
        current_step=4,
        total_steps=5,
        item_unit="references",
        substage="Retrieving open-access full texts & abstracts",
        detail="Checking shared library and open-access repositories for cited papers…",
    ):
        try:
            fetched_keys = agent2_fetcher.fetch_papers(
                source_file=seed_name if len(seed_names) <= 1 else None,
                source_files=seed_names if len(seed_names) > 1 else None,
                context_profile=state.get("context_profile"),
                max_papers=effective_max_papers,
            )
        except TypeError:
            fetched_keys = agent2_fetcher.fetch_papers()
        out: dict = {}
        if fetched_keys is not None:
            out["fetched_keys"] = sorted(fetched_keys)
        if pipeline_status.is_cancel_requested():
            out["stopped"] = _cancel_stop_reason()
            return out
        return out


def ingest_refs(state: PipelineState) -> dict:
    if pipeline_status.is_cancel_requested():
        return {"stopped": _cancel_stop_reason()}
    _banner("ingest_refs — ingesting the reference PDFs (Agent 3)")
    ingest_kwargs: dict = {
        "workers": state.get("workers", 1),
        "force": state.get("force", False),
    }
    target_keys = state.get("fetched_keys")
    if target_keys is None:
        target_keys = _recover_fetched_keys_for_seeds(state)
    if target_keys is not None:
        ingest_kwargs["target_keys"] = target_keys

    with pipeline_status.track_stage(
        "ingest_refs",
        "Ingesting and summarizing papers",
        current_step=5,
        total_steps=5,
        item_unit="papers",
        substage="Preparing cited papers for indexing",
        detail="Checking which cited papers need parsing and indexing…",
    ):
        agent3_ingestor.run_ingestor(**ingest_kwargs)
        if pipeline_status.is_cancel_requested():
            return {"stopped": _cancel_stop_reason()}
        return {}


def respond(state: PipelineState) -> dict:
    if pipeline_status.is_cancel_requested():
        return {"stopped": _cancel_stop_reason()}
    _banner("respond — related-work synthesis and/or citation audit")
    from research_assistant.shared import retrieve  # imported here so corpus-building stays light

    target_name = pipeline_status.short_text(
        (state.get("query") or "").strip()
        or state.get("seed_label")
        or os.path.basename(state.get("seed_path") or "")
        or "manuscript",
        58,
    )
    wants_ask = bool(state.get("ask"))
    wants_audit = bool(state.get("audit_citations") and state.get("seed_path"))
    if wants_ask and wants_audit:
        resp_stage_lbl = "Synthesize related work & verify citations"
        resp_init_detail = f"Synthesizing related work and verifying citations for {target_name}"
    elif wants_audit:
        resp_stage_lbl = "Verify in-text citations"
        resp_init_detail = f"Preparing primary-source citation audit for {target_name}"
    else:
        resp_stage_lbl = "Synthesizing answer"
        resp_init_detail = f"Synthesizing related-work response for {target_name}"

    with pipeline_status.track_stage(
        "respond",
        resp_stage_lbl,
        current_step=5,
        total_steps=5,
        detail=resp_init_detail,
    ):
        result = state.get("answer") if not state.get("force", False) else None
        if wants_ask:
            if result is not None:
                pipeline_status.add_event("⚡ Reusing completed related-work synthesis from checkpoint")
            else:
                pipeline_status.update_progress(
                    substage="Shortlisting relevant papers",
                    current_item_name="",
                    detail=f"Selecting relevant papers from library for: {target_name}",
                )
                pipeline_status.add_event(f"✍️ Synthesizing related work for: {target_name}")
                synth_mode = state.get("synthesis_mode") or config.SYNTHESIS_MODE
                synth_progress_state = {"total": 0, "done": 0}

                def _on_synth_progress(p_stage: str, payload: dict) -> None:
                    if p_stage == "shortlist":
                        papers = payload.get("papers") or []
                        synth_progress_state["total"] = len(papers)
                        synth_progress_state["done"] = 0
                        p_cnt = pipeline_status.pluralize(len(papers), "relevant paper")
                        pipeline_status.update_progress(
                            item_current=0,
                            item_total=len(papers),
                            item_unit="papers",
                            substage="Retrieving passages from shortlisted papers",
                            detail=f"Shortlisted {p_cnt}; reading key passages…",
                        )
                        pipeline_status.add_event(f"📚 Shortlisted {p_cnt} for related-work synthesis")
                    elif p_stage == "notes":
                        synth_progress_state["done"] += 1
                        done_n = synth_progress_state["done"]
                        tot_n = max(done_n, synth_progress_state["total"])
                        cit_lbl = pipeline_status.short_text(payload.get("citation") or payload.get("key") or "", 55)
                        pipeline_status.update_progress(
                            item_current=done_n,
                            item_total=tot_n,
                            item_unit="papers",
                            current_item_name=cit_lbl,
                            substage="Extracting per-paper reading notes",
                            detail=f"Read paper {done_n}/{tot_n}: {cit_lbl}",
                        )
                    elif p_stage == "drafting":
                        tot_n = int(payload.get("count") or synth_progress_state["total"] or 0)
                        pipeline_status.update_progress(
                            item_current=tot_n,
                            item_total=tot_n,
                            item_unit="papers",
                            current_item_name="",
                            substage="Writing grounded synthesis",
                            detail=f"Drafting related-work synthesis across {pipeline_status.pluralize(tot_n, 'paper')}…",
                        )
                    elif p_stage == "synthesis":
                        pipeline_status.update_progress(
                            current_item_name="",
                            substage="",
                            detail=f"Related-work synthesis written ({payload.get('seconds', '?')}s)",
                        )

                result = retrieve.research_answer(
                    state["query"],
                    mode=synth_mode,
                    on_progress=_on_synth_progress,
                    model=state.get("model"),
                    backend=state.get("backend"),
                )
                cited_n = len((result or {}).get("citations") or [])
                cited_note = f" ({pipeline_status.pluralize(cited_n, 'source')} cited)" if cited_n else ""
                pipeline_status.add_event(f"✅ Related-work synthesis complete{cited_note}")
                snap_cb = getattr(_SNAPSHOT_TLS, "on_snapshot", None)
                if callable(snap_cb) and result is not None:
                    try:
                        snap_cb({**state, "answer": result, "_last_node": "respond_synthesis"})
                    except Exception:
                        pass

        if pipeline_status.is_cancel_requested():
            partial_out: dict = {"stopped": _cancel_stop_reason()}
            if result is not None:
                partial_out["answer"] = result
            return partial_out

        audit_result = None
        if wants_audit:
            try:
                from research_assistant.shared import seed_audit

                pipeline_status.update_progress(
                    item_current=0,
                    item_total=0,
                    item_unit="citations",
                    current_item_name="",
                    substage="Extracting & matching in-text citations",
                    detail=f"Matching in-text claims to cited sources in {target_name}…",
                )
                pipeline_status.add_event(f"🔍 Auditing in-text citations in {target_name}…")
                resolved_seed = resolve_seed_pdf_path(state["seed_path"]) or state["seed_path"]
                audit_force = bool(state.get("force", False))
                if not audit_force:
                    existing_audit = seed_audit.get_cached_seed_audit(resolved_seed)
                    if existing_audit and existing_audit.get("audit_schema_version", 1) < getattr(seed_audit, "AUDIT_SCHEMA_VERSION", 2):
                        audit_force = True
                eff_max_claims = (
                    int(state["audit_max_claims"])
                    if state.get("audit_max_claims") is not None
                    else config.CITATION_AUDIT_MAX_CLAIMS
                )
                snap_cb = getattr(_SNAPSHOT_TLS, "on_snapshot", None)

                def _stream_audit_progress(live_audit: dict) -> None:
                    if callable(snap_cb):
                        snap_payload = {**state, "citation_audit": live_audit, "_last_node": "respond_audit_stream"}
                        if result is not None:
                            snap_payload["answer"] = result
                        snap_cb(snap_payload)

                prior_ca = state.get("citation_audit")
                resolved_base = os.path.basename(resolved_seed)
                precomputed_bib_audit = (
                    prior_ca.get("bibliography_audit")
                    if isinstance(prior_ca, dict)
                    and prior_ca.get("phase") == "triage"
                    and isinstance(prior_ca.get("bibliography_audit"), dict)
                    and (not prior_ca.get("seed_name") or prior_ca.get("seed_name") == resolved_base)
                    else None
                )

                audit_result = seed_audit.audit_seed_citations(
                    resolved_seed,
                    max_claims=eff_max_claims,
                    force=audit_force,
                    check_uncited=state.get("check_uncited"),
                    bib_path=state.get("bib_path"),
                    on_progress_snapshot=_stream_audit_progress if callable(snap_cb) else None,
                    bibliography_audit=precomputed_bib_audit,
                )
                if not pipeline_status.is_cancel_requested():
                    tot_d = (audit_result or {}).get("totals") if isinstance(audit_result, dict) else {}
                    if isinstance(tot_d, dict) and int(tot_d.get("judged", 0) or 0) > 0:
                        sup_n = int(tot_d.get("Supports", 0) or 0) + int(tot_d.get("Partially supports", 0) or 0)
                        flg_n = int(tot_d.get("Contradicts", 0) or 0) + int(tot_d.get("Does not support", 0) or 0)
                        unc_n = int(tot_d.get("Unclear / insufficient evidence", 0) or 0)
                        summary_bits = [f"{sup_n} supported"]
                        if flg_n:
                            summary_bits.append(f"{flg_n} flagged for review")
                        if unc_n:
                            summary_bits.append(f"{unc_n} unclear")
                        audit_summary_txt = ", ".join(summary_bits)
                        pipeline_status.add_event(f"✅ Citation audit complete ({audit_summary_txt})")
                        pipeline_status.complete_workflow_step("respond", summary=audit_summary_txt)
                    else:
                        pipeline_status.add_event("✅ Seed citation audit complete")
                        pipeline_status.complete_workflow_step("respond", summary="Citation audit complete")
            except BaseException as e:
                if pipeline_status.is_cancellation(e):
                    raise
                logger.warning("Seed citation audit encountered an error: %s", e)
                audit_result = {"error": str(e), "totals": {"total": 0, "judged": 0}, "results": []}
        elif wants_ask:
            cited_n = len((result or {}).get("citations") or [])
            pipeline_status.complete_workflow_step(
                "respond",
                summary=f"Synthesis complete ({pipeline_status.pluralize(cited_n, 'source')} cited)" if cited_n else "Synthesis complete",
            )

        out: dict = {}
        if result is not None:
            out["answer"] = result
        if audit_result is not None:
            out["citation_audit"] = audit_result
        if pipeline_status.is_cancel_requested():
            out["stopped"] = _cancel_stop_reason()
            return out
        return out


def fallback(state: PipelineState) -> dict:
    """No seed paper — answer the query from the model's own knowledge."""
    if pipeline_status.is_cancel_requested():
        return {"stopped": _cancel_stop_reason()}
    _banner("fallback — no corpus, answering from general knowledge")
    from research_assistant.prompts import NO_CORPUS_FALLBACK
    from research_assistant.shared.llm import chat

    with pipeline_status.track_stage("respond", "Synthesizing fallback answer", current_step=5, total_steps=5, detail="Generating ungrounded answer from general knowledge"):
        pipeline_status.add_event("💭 Generating ungrounded fallback answer…")
        try:
            text = chat(
                [{"role": "user", "content": NO_CORPUS_FALLBACK.format(query=state["query"])}],
                model=state.get("model"), backend=state.get("backend"),
            ).content
        except Exception as e:  # noqa: BLE001
            if pipeline_status.is_cancellation(e):
                raise
            logger.error("Fallback answer failed: %s", e)
            return {}
        return {"answer": {"suggestion": text, "citations": [], "passages": [], "ungrounded": True}}


# ─── Edges ───────────────────────────────────────────────────────────────────


def _entry_node(state: PipelineState) -> str:
    """Select the starting LangGraph node, skipping verified completed stages on resume."""
    if state.get("force"):
        return "discover"
    completed = set(state.get("completed_nodes") or [])
    if not completed:
        return "discover"

    resolved_seed = resolve_seed_pdf_path(state.get("seed_path"))
    if "discover" not in completed or not resolved_seed or not os.path.isfile(resolved_seed):
        return "discover"

    if "ingest_seed" not in completed:
        return "ingest_seed"
    if os.path.exists(config.INGESTED_MANIFEST_PATH):
        try:
            from research_assistant.shared import manifest
            from research_assistant.shared.ingestion import pdf_key

            ingested_keys = set(manifest.load().keys())
            seed_map = state.get("seed_paths") or {resolved_seed: ""}
            if any(pdf_key(p) not in ingested_keys for p in seed_map if p):
                return "ingest_seed"
        except Exception:
            pass

    if "extract" not in completed or not state.get("references_ok"):
        return "extract"
    if not state.get("extraction") and not os.path.exists(config.EXTRACTED_CITATIONS_PATH):
        return "extract"

    if "fetch" not in completed:
        return "fetch"

    if "ingest_refs" not in completed:
        return "ingest_refs"

    if state.get("ask") or state.get("audit_citations"):
        if "respond" in completed and (not state.get("ask") or state.get("answer")) and (
            not state.get("audit_citations") or state.get("citation_audit")
        ):
            return END
        return "respond"
    return END


def _after_discover(state: PipelineState) -> str:
    if state.get("stopped"):
        return END
    if state.get("seed_path"):
        return "ingest_seed"
    # No paper to build on. Answer from general knowledge if the caller wanted
    # an answer and a research query was provided; otherwise just stop.
    return "fallback" if (state.get("ask") and (state.get("query") or "").strip()) else END


def _after_extract(state: PipelineState) -> str:
    if state.get("stopped"):
        return END
    return "fetch" if state.get("references_ok") else END


def _after_ingest_refs(state: PipelineState) -> str:
    if state.get("stopped"):
        return END
    return "respond" if (state.get("ask") or state.get("audit_citations")) else END


def _make_tracked_node(node_name: str, default_fn: Callable):
    def _tracked(state: PipelineState) -> dict:
        fn = globals().get(node_name, default_fn)
        out = dict(fn(state) or {})
        if not out.get("stopped") and not pipeline_status.is_cancel_requested():
            audit_res = out.get("citation_audit")
            if not (node_name == "respond" and isinstance(audit_res, dict) and audit_res.get("aborted")):
                out["completed_nodes"] = _append_completed_node(state, node_name)
        return out

    _tracked.__name__ = f"_{node_name}_node"
    return _tracked


def build_graph():
    g = StateGraph(PipelineState)
    g.add_node("discover", _make_tracked_node("discover", discover))
    g.add_node("ingest_seed", _make_tracked_node("ingest_seed", ingest_seed))
    g.add_node("extract", _make_tracked_node("extract", extract))
    g.add_node("fetch", _make_tracked_node("fetch", fetch))
    g.add_node("ingest_refs", _make_tracked_node("ingest_refs", ingest_refs))
    g.add_node("respond", _make_tracked_node("respond", respond))
    g.add_node("fallback", _make_tracked_node("fallback", fallback))

    g.add_conditional_edges(
        START,
        _entry_node,
        ["discover", "ingest_seed", "extract", "fetch", "ingest_refs", "respond", END],
    )
    g.add_conditional_edges("discover", _after_discover, ["ingest_seed", "fallback", END])
    g.add_edge("ingest_seed", "extract")
    g.add_conditional_edges("extract", _after_extract, ["fetch", END])
    g.add_edge("fetch", "ingest_refs")
    g.add_conditional_edges("ingest_refs", _after_ingest_refs, ["respond", END])
    g.add_edge("respond", END)
    g.add_edge("fallback", END)

    return g.compile(checkpointer=MemorySaver())


# ─── Checkpoint Merge & Headless Runner ──────────────────────────────────────

_RESUME_CARRY_KEYS = (
    "seed_path",
    "seed_label",
    "seed_paths",
    "references_ok",
    "extraction",
    "fetched_keys",
    "discovery_trace",
    "context_profile",
    "answer",
    "completed_nodes",
    "query",
)


def merge_resume_inputs(inputs: dict, resume_state: Optional[dict]) -> dict:
    """Overlay *inputs* onto a saved partial *resume_state* when resuming with force=False."""
    merged = dict(inputs)
    if not resume_state or not isinstance(resume_state, dict) or merged.get("force"):
        return merged

    for key in _RESUME_CARRY_KEYS:
        if key == "query":
            if not (merged.get("query") or "").strip() and resume_state.get("query"):
                merged["query"] = resume_state["query"]
            continue
        if key in resume_state and resume_state[key] is not None:
            merged[key] = resume_state[key]

    if merged.get("seed_path"):
        merged["seed_path"] = resolve_seed_pdf_path(merged["seed_path"])
    if isinstance(merged.get("seed_paths"), dict):
        merged["seed_paths"] = {
            (resolve_seed_pdf_path(p) or p): lbl
            for p, lbl in merged["seed_paths"].items()
            if p
        }
    merged.pop("stopped", None)
    entry = _entry_node(merged)
    if entry != "discover" and entry != END:
        merged["resumed_from_node"] = entry
    return merged


def cleanup_temp_seed_file(seed_file_path: str | None) -> None:
    """Remove an ephemeral staged upload outside DATA_DIR once a run succeeds."""
    if not seed_file_path:
        return
    try:
        raw_dir_abs = os.path.abspath(config.RAW_DIR)
        data_dir_abs = os.path.abspath(config.DATA_DIR)
        seed_abs = os.path.abspath(seed_file_path)
        if seed_abs == raw_dir_abs or seed_abs.startswith(raw_dir_abs + os.sep):
            return
        if seed_abs == data_dir_abs or seed_abs.startswith(data_dir_abs + os.sep):
            # Job-scoped staged inputs under DATA_DIR/jobs/<job_id>/inputs/ are cleaned by run_jobs on completion.
            if os.path.join(data_dir_abs, "jobs") + os.sep in seed_abs:
                if os.path.exists(seed_file_path):
                    os.unlink(seed_file_path)
            return
        if os.path.exists(seed_file_path):
            os.unlink(seed_file_path)
    except OSError:
        pass


def execute_pipeline_run(
    inputs: dict,
    cfg: dict,
    display_q: str,
    *,
    resume_state: Optional[dict] = None,
    on_snapshot: Optional[Callable[[dict], None]] = None,
    graph_factory: Optional[Callable] = None,
) -> dict:
    """Execute the pipeline graph in a worker thread (no Streamlit dependencies).

    Supports clean resumption from *resume_state* at the first unfinished stage.
    """
    effective_inputs = merge_resume_inputs(inputs, resume_state)
    graph = (graph_factory or build_graph)()
    final: dict = dict(effective_inputs)

    start_node = _entry_node(effective_inputs)
    if start_node == END:
        start_stage = "respond"
    else:
        start_stage = start_node if start_node in pipeline_status.STAGE_METADATA else "discover"
    wf_steps = pipeline_status.build_pipeline_workflow_steps(
        has_file=bool(effective_inputs.get("seed_file") or effective_inputs.get("seed_path")),
        has_url=bool(effective_inputs.get("seed_url")),
        ask=bool(effective_inputs.get("ask")),
        audit_citations=bool(effective_inputs.get("audit_citations")),
    )
    completed_set = set(effective_inputs.get("completed_nodes") or [])
    for wf_entry in wf_steps:
        if wf_entry["key"] in completed_set:
            wf_entry["state"] = "done"

    matched_step = next((s for s in wf_steps if s["key"] == start_stage), None)
    tot_steps = len(wf_steps) if wf_steps else 5
    if matched_step is not None:
        step_num, step_lbl = int(matched_step["step"]), str(matched_step["label"])
    else:
        step_num, step_lbl = pipeline_status.STAGE_METADATA.get(start_stage, (1, "Finding seed paper"))

    is_resumed = bool(completed_set) and not effective_inputs.get("force")
    short_disp = pipeline_status.short_text(display_q, 55)

    if is_resumed:
        done_str = ", ".join(effective_inputs.get("completed_nodes") or [])
        detail_msg = f"Resuming at {step_lbl} for: {short_disp}"
        event_msg = f"⏩ Resuming run at Step {step_num}/{tot_steps} ({step_lbl}) — already completed: {done_str}"
    else:
        detail_msg = f"Starting pipeline for: {short_disp}"
        event_msg = f"🚀 Pipeline started for: {short_disp}"

    pipeline_status.set_status(
        active=True,
        stage=start_stage,
        stage_label=step_lbl,
        current_step=step_num,
        total_steps=tot_steps,
        detail=detail_msg,
        workflow_steps=wf_steps,
        reset_log=not is_resumed,
    )
    pipeline_status.add_event(event_msg)

    if on_snapshot is not None and is_resumed:
        on_snapshot({**final, "_last_node": "resume_init"})

    prev_hook = getattr(_SNAPSHOT_TLS, "on_snapshot", None)
    _SNAPSHOT_TLS.on_snapshot = on_snapshot
    succeeded = False
    try:
        for update in graph.stream(effective_inputs, cfg, stream_mode="updates"):
            if pipeline_status.is_cancel_requested():
                break
            for node, payload in update.items():
                payload_dict = dict(payload or {})
                if (
                    "completed_nodes" not in payload_dict
                    and not payload_dict.get("stopped")
                    and not pipeline_status.is_cancel_requested()
                ):
                    audit_res = payload_dict.get("citation_audit")
                    if not (node == "respond" and isinstance(audit_res, dict) and audit_res.get("aborted")):
                        payload_dict["completed_nodes"] = _append_completed_node(final, node)
                final.update(payload_dict)
                if on_snapshot is not None:
                    on_snapshot({**final, "_last_node": node})
                if payload_dict.get("stopped"):
                    break
            if pipeline_status.is_cancel_requested():
                break
        if pipeline_status.is_timed_out_requested():
            pipeline_status.add_event("⚠️ Pipeline timed out — progress checkpointed for clean resume")
            pipeline_status.set_status(
                active=False, stage="idle", stage_label="Idle", detail="Pipeline timed out"
            )
            raise pipeline_status.PipelineTimeoutError("Previous run timed out")
        if pipeline_status.is_cancel_requested():
            pipeline_status.add_event("⏹️ Pipeline stopped by user")
            pipeline_status.set_status(
                active=False, stage="idle", stage_label="Idle", detail="Pipeline stopped by user"
            )
            raise pipeline_status.PipelineCancelledError("Pipeline stopped by user")
        state_obj = graph.get_state(cfg)
        if state_obj is not None and getattr(state_obj, "values", None):
            merged_final = dict(final)
            merged_final.update(state_obj.values)
            final = merged_final
        if final.get("stopped"):
            stop_txt = pipeline_status.short_text(final["stopped"], 80)
            pipeline_status.add_event(f"⚠️ Pipeline stopped early: {stop_txt}")
            pipeline_status.set_status(
                active=False, stage="idle", stage_label="Idle", detail=f"Stopped: {stop_txt}"
            )
        else:
            succeeded = True
            now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            short_done = pipeline_status.short_text(final.get("seed_label") or display_q, 55)
            pipeline_status.add_event(f"✅ Pipeline completed: {short_done}")
            pipeline_status.set_status(
                active=False,
                stage="idle",
                stage_label="Idle",
                detail="Pipeline complete",
                last_completed_at=now_iso,
                last_summary=f"Completed {short_done}",
            )
        return final
    except (pipeline_status.PipelineTimeoutError, pipeline_status.PipelineCancelledError):
        raise
    except BaseException as e:  # noqa: BLE001
        if pipeline_status.is_timeout(e) or pipeline_status.is_timed_out_requested():
            pipeline_status.add_event("⚠️ Pipeline timed out")
            pipeline_status.set_status(
                active=False, stage="idle", stage_label="Idle", detail="Pipeline timed out"
            )
        elif pipeline_status.is_cancellation(e):
            pipeline_status.add_event("⚠️ Pipeline cancelled")
            pipeline_status.set_status(
                active=False, stage="idle", stage_label="Idle", detail="Pipeline cancelled"
            )
        else:
            detail_str = pipeline_status.format_exception_detail(e)
            pipeline_status.add_event(f"❌ Pipeline failed: {detail_str}")
            pipeline_status.set_status(
                active=False, stage="idle", stage_label="Idle", detail=f"Pipeline failed: {detail_str}"
            )
        raise
    finally:
        _SNAPSHOT_TLS.on_snapshot = prev_hook
        if succeeded:
            cleanup_temp_seed_file(inputs.get("seed_file"))


# ─── Entry point ─────────────────────────────────────────────────────────────


def run(
    query: str = "",
    workers: int = 1,
    force: bool = False,
    ask: bool = False,
    seed_url: str | None = None,
    seed_file: str | None = None,
    audit_citations: bool = False,
    seed_top_k: int | None = None,
    fetch_max_papers: int | None = None,
    resume: str | bool | None = None,
) -> int:
    # A CLI invocation starts a fresh run. A sidebar Stop that outlived the run it was
    # meant for would otherwise end this one at its first checkpoint.
    pipeline_status.clear_cancel_request()
    app = build_graph()
    from research_assistant.shared import run_jobs

    if isinstance(resume, str) and resume not in ("", "auto"):
        job_id = resume
    else:
        thread_key = query or (os.path.basename(seed_file) if seed_file else "") or (seed_url or "") or "run"
        job_id = run_jobs.job_id_for(thread_key)
    thread_id = job_id[:12]
    graph_cfg = {"configurable": {"thread_id": thread_id}}

    resume_state: dict | None = None
    if not force:
        run_jobs.reconcile_stale_runs(auto_resume=False)
        existing_rec = run_jobs.load_run(job_id)
        if existing_rec and (
            resume
            or (config.AUTO_RESUME_TIMED_OUT and existing_rec.get("state") == "timed_out")
        ):
            resume_state = existing_rec.get("final") if isinstance(existing_rec.get("final"), dict) else None
            meta_in = (existing_rec.get("metadata") or {}).get("inputs") or {}
            if not query and meta_in.get("query"):
                query = meta_in["query"]
            if not seed_file and meta_in.get("seed_file"):
                seed_file = meta_in["seed_file"]
            if not seed_url and meta_in.get("seed_url"):
                seed_url = meta_in["seed_url"]

    raw_inputs = {
        "query": query,
        "workers": workers,
        "force": force,
        "ask": ask,
        "seed_url": seed_url,
        "seed_file": seed_file,
        "audit_citations": audit_citations,
        "seed_top_k": seed_top_k,
        "fetch_max_papers": fetch_max_papers,
    }
    effective_inputs = merge_resume_inputs(raw_inputs, resume_state)
    start_node = _entry_node(effective_inputs)
    start_stage = start_node if start_node in pipeline_status.STAGE_METADATA else "discover"
    wf_steps = pipeline_status.build_pipeline_workflow_steps(
        has_file=bool(effective_inputs.get("seed_file") or effective_inputs.get("seed_path")),
        has_url=bool(effective_inputs.get("seed_url")),
        ask=bool(effective_inputs.get("ask")),
        audit_citations=bool(effective_inputs.get("audit_citations")),
    )
    completed_set = set(effective_inputs.get("completed_nodes") or [])
    for wf_entry in wf_steps:
        if wf_entry["key"] in completed_set:
            wf_entry["state"] = "done"

    matched_step = next((s for s in wf_steps if s["key"] == start_stage), None)
    tot_steps = len(wf_steps) if wf_steps else 5
    if matched_step is not None:
        step_num, step_lbl = int(matched_step["step"]), str(matched_step["label"])
    else:
        step_num, step_lbl = pipeline_status.STAGE_METADATA.get(start_stage, (1, "Finding seed paper"))
    is_resumed = bool(completed_set) and not force

    query_display = query or (os.path.basename(seed_file) if seed_file else "") or (seed_url or "") or "topic"
    short_q_disp = pipeline_status.short_text(query_display, 55)
    pipeline_status.set_status(
        active=True,
        stage=start_stage,
        stage_label=step_lbl,
        current_step=step_num,
        total_steps=tot_steps,
        detail=(
            f"Resuming at {step_lbl} for: {short_q_disp}"
            if is_resumed
            else f"Starting pipeline for: {short_q_disp}"
        ),
        workflow_steps=wf_steps,
        reset_log=not is_resumed,
    )
    if is_resumed:
        done_str = ", ".join(effective_inputs.get("completed_nodes") or [])
        pipeline_status.add_event(
            f"⏩ Resuming run at Step {step_num}/{tot_steps} ({step_lbl}) — already completed: {done_str}"
        )
    else:
        pipeline_status.add_event(f"🚀 Pipeline started for: {short_q_disp}")

    metadata = {"inputs": raw_inputs, "seed_file_path": seed_file, "seed_url_val": seed_url, "query": query, "label": query_display}
    final: PipelineState = dict(effective_inputs)
    try:
        run_jobs.save_run(job_id, final, label=query_display, origin="cli", metadata=metadata, state="running")
    except Exception:
        pass

    try:
        for update in app.stream(
            effective_inputs,
            config=graph_cfg,
            stream_mode="values",
        ):
            final = update
            try:
                run_jobs.save_run(job_id, dict(final), label=query_display, origin="cli", metadata=metadata, state="running")
            except Exception:
                pass
            if pipeline_status.is_cancel_requested() or final.get("stopped"):
                break
    except BaseException as exc:
        is_to = pipeline_status.is_timeout(exc) or pipeline_status.is_timed_out_requested()
        end_st = "timed_out" if is_to else ("cancelled" if pipeline_status.is_cancellation(exc) else "failed")
        detail_str = pipeline_status.format_exception_detail(exc)
        try:
            run_jobs.save_run(job_id, dict(final), label=query_display, origin="cli", metadata=metadata, state=end_st, error=detail_str)
        except Exception:
            pass
        if is_to:
            pipeline_status.add_event("⚠️ Pipeline timed out — checkpoint saved for clean resume")
            pipeline_status.set_status(active=False, stage="idle", stage_label="Idle", detail="Pipeline timed out")
        elif pipeline_status.is_cancellation(exc):
            pipeline_status.add_event("⚠️ Pipeline cancelled (session reloaded or stopped)")
            pipeline_status.set_status(
                active=False,
                stage="idle",
                stage_label="Idle",
                detail="Pipeline cancelled",
            )
        else:
            logger.exception("Pipeline failed: %s", exc)
            pipeline_status.add_event(f"❌ Pipeline failed: {detail_str}")
            pipeline_status.set_status(
                active=False,
                stage="idle",
                stage_label="Idle",
                detail=f"Pipeline failed: {detail_str}",
            )
        raise

    stopped = final.get("stopped")
    if stopped or pipeline_status.is_cancel_requested():
        is_to = pipeline_status.is_timed_out_requested()
        stop_reason = stopped or _cancel_stop_reason()
        short_stop = pipeline_status.short_text(stop_reason, 80)
        logger.warning("Pipeline stopped: %s", stop_reason)
        pipeline_status.add_event(f"⚠️ Pipeline stopped early: {short_stop}")
        pipeline_status.set_status(
            active=False,
            stage="idle",
            stage_label="Idle",
            detail=f"Stopped: {short_stop}",
        )
        try:
            run_jobs.save_run(
                job_id,
                dict(final),
                label=query_display,
                origin="cli",
                metadata=metadata,
                state="timed_out" if is_to else ("cancelled" if pipeline_status.is_cancel_requested() else "failed"),
                error=stop_reason,
            )
        except Exception:
            pass
    else:
        effective_query = final.get("query") or query or final.get("seed_label") or "paper"
        short_eff = pipeline_status.short_text(effective_query, 55)
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        pipeline_status.add_event(f"✅ Pipeline completed: {short_eff}")
        pipeline_status.set_status(
            active=False,
            stage="idle",
            stage_label="Idle",
            detail="Pipeline completed successfully",
            last_completed_at=now_iso,
            last_summary=f"Completed query: {short_eff}",
        )
        try:
            run_jobs.save_run(job_id, dict(final), label=query_display, origin="cli", metadata=metadata, state="done")
        except Exception:
            pass

    result = final.get("answer")
    if result:
        if result.get("ungrounded"):
            print("\n=== ANSWER (not grounded in retrieved papers) ===")
        else:
            print("\n--- Grounding references ---")
            for cit in result["citations"]:
                print(f" > {cit}")
            print("\n=== SUGGESTION ===")
        print(result["suggestion"])
        print("==================\n")
    elif ask and not stopped:
        logger.info("Nothing in the corpus matched the query yet.")

    effective_query = final.get("query") or query or final.get("seed_label") or "paper"
    logger.info("Pipeline complete for: %s", effective_query)
    return 1 if stopped else 0


def main():
    parser = argparse.ArgumentParser(description="Run the full pipeline for one research idea.")
    parser.add_argument("--query", default="", help="The research idea to seed from.")
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Parallel worker processes for the ingestion stages.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-run every stage even if its output already exists.",
    )
    parser.add_argument(
        "--ask", action="store_true",
        help="After building the corpus, answer the original query with Agent 4.",
    )
    parser.add_argument(
        "--seed-url",
        help="Seed from this PDF / arXiv link instead of searching for a paper.",
    )
    parser.add_argument(
        "--seed-file",
        help="Seed directly from a local PDF file instead of searching.",
    )
    parser.add_argument(
        "--audit-citations", action="store_true", default=False,
        help="Audit in-text citations from the seed paper against fetched references.",
    )
    parser.add_argument(
        "--top-k", type=int, default=None,
        help="Number of top-ranked open-access seed papers to download during discovery.",
    )
    parser.add_argument(
        "--max-papers", type=int, default=None,
        help="Max top-ranked cited references Agent 2 should fetch (0 = unlimited; ignored under --audit-citations).",
    )
    parser.add_argument(
        "--resume", nargs="?", const="auto", default=None,
        help="Resume a previous timed-out or interrupted run cleanly from its checkpoint (optionally pass JOB_ID).",
    )
    args = parser.parse_args()

    if not args.query and not args.seed_file and not args.seed_url and not args.resume:
        parser.error("Must provide --query, --seed-file, --seed-url, or --resume")

    raise SystemExit(run(
        args.query, workers=args.workers, force=args.force, ask=args.ask,
        seed_url=args.seed_url, seed_file=args.seed_file,
        audit_citations=args.audit_citations, seed_top_k=args.top_k,
        fetch_max_papers=args.max_papers, resume=args.resume,
    )
    )


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
