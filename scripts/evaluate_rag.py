#!/usr/bin/env python3
"""Evaluate Marvin's end-to-end RAG architecture across traditional IR, ablations, and generative surfaces.

Computes HitRate@K, Recall@K, Precision@K, F1@K, MRR@K, MAP@K, nDCG@K (with 95%
bootstrap confidence intervals and latency percentiles), component-by-component
context ablations, and cross-model Rubric V1.6 claim faithfulness across all 4
Marvin RAG surfaces:
  1. Open-corpus document retrieval & Stage-1 LLM gating (legacy 3-seed + multi-domain TEI gold)
  2. Intra-document & whole-corpus passage/chunk retrieval (human.jsonl + verified multimodal spans)
  3. Citation Auditor & Verifier grounding (stratified Index v3 vs. Index v5 audits + live held-out Judge & Corpus Verifier)
  4. Generative Literature Synthesis ([P#] research_answer) & Multi-Turn Research Chat ([S#] Agent 7)

Usage:
    python3 scripts/evaluate_rag.py
    python3 scripts/evaluate_rag.py --suite doc,passage,auditor
    python3 scripts/evaluate_rag.py --with-llm --suite all
    python3 scripts/evaluate_rag.py --compare data/eval/rag/results/A.json data/eval/rag/results/B.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import glob
import json
import os
import re
import sys
import time
from typing import Any

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from research_assistant import config
from research_assistant.eval.citer_gold import CASES_DIR, load_cases as load_citer_cases
from research_assistant.eval.rag_metrics import (
    DECISIVE_JUDGEMENTS,
    DEFAULT_KS,
    aggregate_chat_scores,
    aggregate_query_scores,
    aggregate_synthesis_scores,
    compare_rag_reports,
    dedupe_ranked,
    extract_keyed_claim_sentences,
    render_rag_report,
    score_single_query,
    summarize_audit_rag_triad,
    summarize_stratified_audits,
)
from research_assistant.judgement.evidence import assemble_evidence, supplement_referenced_artifacts
from research_assistant.shared.atomic import atomic_write_json
from research_assistant.shared.db import load_search_resources, open_store
from research_assistant.shared.lance_store import escape_tantivy_query, row_to_metadata
from research_assistant.shared.metrics import load_events, summarize_metrics
from research_assistant.shared.search import (
    expand_neighbours,
    format_chunk_for_context,
    rerank_candidates,
    supplement_intra_doc_lexical_hits,
)

RESULTS_DIR = os.path.join(config.DATA_DIR, "eval", "rag", "results")
HUMAN_CASES_PATH = os.path.join(_REPO_ROOT, "research_assistant", "judgement", "cases", "human.jsonl")
EXPANDED_DOC_CASES_PATH = os.path.join(str(CASES_DIR), "doc_retrieval_expanded.jsonl")
VERIFIED_PASSAGE_CASES_PATH = os.path.join(str(CASES_DIR), "passage_verified_v5.jsonl")
SYNTHESIS_CASES_PATH = os.path.join(str(CASES_DIR), "synthesis_rag_cases.jsonl")
CHAT_CASES_PATH = os.path.join(str(CASES_DIR), "chat_multiturn_cases.jsonl")

ALL_RETRIEVERS = (
    "fts",
    "fts_rerank",
    "vector",
    "hybrid",
    "hybrid_lex_rescue",
    "hybrid_rerank",
    "two_stage_summary",
    "two_stage",
)
CHUNK_ONLY_RETRIEVERS = frozenset({
    "fts",
    "fts_rerank",
    "vector",
    "hybrid",
    "hybrid_lex_rescue",
    "hybrid_rerank",
})
DENSE_RETRIEVERS = frozenset({
    "vector",
    "hybrid",
    "hybrid_lex_rescue",
    "hybrid_rerank",
    "two_stage_summary",
    "two_stage",
})
ALL_SUITES = ("doc", "passage", "auditor", "synthesis", "chat")

_CITE_BRACKET_RE = re.compile(r"\[[0-9,\s\-\u2013\u2014]+\]")
_NORM_RE = re.compile(r"[^a-z0-9]+")


class _CachedReadAdapter:
    """Read-only per-document row cache wrapping ``table_adapter`` for scoring
    ``expand_neighbours`` and ``supplement_referenced_artifacts`` across thousands of
    top-K evaluation slots without repeating full-table LanceDB scans on the same PDF."""

    is_lancedb = True

    def __init__(self, base_adapter) -> None:
        self._base = base_adapter
        self._has_arrow_table = hasattr(base_adapter, "table")
        self._doc_rows: dict[str, list[dict[str, Any]]] = {}

    def _rows_for_doc(self, document: str) -> list[dict[str, Any]]:
        if document not in self._doc_rows:
            esc = document.replace("'", "''")
            rows = (
                self._base.table.search()
                .where(f"document = '{esc}'")
                .select(["chunk_id", "document", "citation_source", "stored_form", "section", "seq", "page", "page_first", "page_last", "tier", "text", "content_hash", "metadata_json"])
                .limit(10000)
                .to_list()
            )
            rows.sort(key=lambda r: int(r.get("seq", 0)))
            for r in rows:
                r["_parsed_meta"] = row_to_metadata(r)
            self._doc_rows[document] = rows
        return self._doc_rows[document]

    def get_neighbours(
        self,
        document: str,
        stored_form: str,
        seq: int,
        window: int = 1,
        exclude_types: set[str] | None = None,
        figure_id: str | None = None,
    ) -> tuple[str, str]:
        if not self._has_arrow_table:
            return self._base.get_neighbours(
                document, stored_form, seq, window=window, exclude_types=exclude_types, figure_id=figure_id
            )
        if window <= 0:
            return "", ""
        sf_low = (stored_form or "").strip().lower()
        non_contig = sf_low in {"caption", "table", "formula", "footnote"}
        clean_fig = (figure_id or "").strip()
        if non_contig and not clean_fig:
            return "", ""
        excl = exclude_types or set()
        matches = []
        for r in self._rows_for_doc(document):
            r_sf = r.get("stored_form", "text_chunk")
            if r_sf != stored_form or r_sf in excl:
                continue
            r_seq = int(r.get("seq", 0))
            if (seq - window) <= r_seq <= (seq + window):
                if non_contig and str(r["_parsed_meta"].get("figure_id") or "").strip() != clean_fig:
                    continue
                matches.append(r)
        before = [r.get("text", "") for r in matches if int(r.get("seq", 0)) < seq]
        after = [r.get("text", "") for r in matches if int(r.get("seq", 0)) > seq]
        return "\n".join(before), "\n".join(after)

    def get_linked_chunks(
        self,
        document: str,
        linked_seqs_csv: str,
        exclude_types: set[str] | None = None,
        max_links: int = 2,
    ) -> list[tuple[int, str, dict]]:
        if not self._has_arrow_table:
            return self._base.get_linked_chunks(
                document, linked_seqs_csv, exclude_types=exclude_types, max_links=max_links
            )
        if not document or not linked_seqs_csv:
            return []
        seq_ints: list[int] = []
        for tok in str(linked_seqs_csv).split(","):
            ts = tok.strip()
            if ts.isdigit():
                seq_ints.append(int(ts))
            if len(seq_ints) >= max_links:
                break
        if not seq_ints:
            return []
        wanted = set(seq_ints)
        excl = exclude_types or set()
        out: list[tuple[int, str, dict]] = []
        seen: set[int] = set()
        for r in self._rows_for_doc(document):
            if r.get("stored_form") in excl:
                continue
            s_val = int(r.get("seq", 0))
            if s_val in wanted and s_val not in seen:
                seen.add(s_val)
                out.append((s_val, r.get("text", ""), r["_parsed_meta"]))
                if len(out) >= max_links:
                    break
        return out

    def find_document_chunks(
        self,
        document: str,
        exclude_types: set[str] | None = None,
    ) -> list[tuple[int, str, dict]]:
        if not self._has_arrow_table:
            return self._base.find_document_chunks(document, exclude_types=exclude_types)
        excl = exclude_types or set()
        return [
            (int(r.get("seq", 0)), r.get("text", ""), r["_parsed_meta"])
            for r in self._rows_for_doc(document)
            if r.get("stored_form") not in excl
        ]

    def find_chunk_by_seq(
        self,
        document: str,
        seq: int,
        exclude_types: set[str] | None = None,
    ) -> tuple[int, str, dict] | None:
        if not self._has_arrow_table:
            return self._base.find_chunk_by_seq(document, seq, exclude_types=exclude_types)
        excl = exclude_types or set()
        cands = [
            r for r in self._rows_for_doc(document)
            if int(r.get("seq", 0)) == int(seq) and r.get("stored_form") not in excl
        ]
        if not cands:
            return None
        cands.sort(key=lambda r: 0 if r.get("stored_form") == "text_chunk" else 1)
        r0 = cands[0]
        return int(r0.get("seq", seq)), r0.get("text", ""), r0["_parsed_meta"]

    def get(
        self,
        where: dict[str, Any] | None = None,
        limit: int | None = None,
        include: list[str] | None = None,
    ) -> dict[str, list[Any]]:
        if not self._has_arrow_table or not isinstance(where, dict) or not isinstance(where.get("document"), str):
            if hasattr(self._base, "get"):
                return self._base.get(where=where, limit=limit, include=include)
            return {"documents": [], "metadatas": []}
        rows = self._rows_for_doc(where["document"])
        if limit is not None and limit > 0:
            rows = rows[:limit]
        return {
            "documents": [r.get("text", "") for r in rows],
            "metadatas": [r["_parsed_meta"] for r in rows],
        }


class _TableAdapterProxy:
    """Lightweight texts proxy carrying ``table_adapter`` so ``expand_neighbours``
    invokes ``get_neighbours`` and ``get_linked_chunks`` directly."""

    def __init__(self, table_adapter) -> None:
        self.table_adapter = table_adapter


def _progress(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[eval {ts}] {msg}", file=sys.stderr, flush=True)


def _norm(text: str) -> str:
    return _NORM_RE.sub(" ", (text or "").lower()).strip()


def _clean_context_query(context: str, fallback: str) -> str:
    if not context:
        return fallback
    cleaned = context.replace("\u00ab", " ").replace("\u00bb", " ")
    cleaned = _CITE_BRACKET_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned or fallback


def _seed_stem_norm(name: str) -> str:
    stem = os.path.splitext(os.path.basename(name))[0].lower()
    stem = re.sub(r"_[0-9]+$", "", stem)
    return re.sub(r"v\d+$", "", stem)


def find_seed_documents(seed_stem: str, all_docs: set[str]) -> set[str]:
    stem = _seed_stem_norm(seed_stem)
    out: set[str] = set()
    for doc in all_docs:
        d_norm = _seed_stem_norm(doc)
        if d_norm == stem or (len(stem) >= 6 and stem in d_norm):
            out.add(doc)
    return out


def _load_jsonl(path: str) -> list[dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def resolve_default_llm_targets(
    gen_backend: str | None,
    gen_model: str | None,
    audit_backend: str | None,
    audit_model: str | None,
) -> tuple[str, str, str, str]:
    """Resolve primary generation/judge LLM and cross-model faithfulness auditor LLM."""
    if gen_backend:
        g_back = gen_backend.strip().lower()
    elif config.VERTEX_PROJECT:
        g_back = "vertex"
    else:
        g_back = config.LLM_BACKEND

    if gen_model:
        g_mod = gen_model.strip()
    elif g_back == "vertex":
        g_mod = config.DEFAULT_VERTEX_MODEL
    elif g_back == "openai" and config.GEMINI_API_KEY:
        g_mod = config.DEFAULT_GEMINI_MODEL
    else:
        g_mod = config.LLM_MODEL

    # Cross-model auditor: prefer Gemini API when primary is Vertex/Ollama so a distinct model family grades claims
    if audit_backend:
        a_back = audit_backend.strip().lower()
    elif g_back != "openai" and config.GEMINI_API_KEY:
        a_back = "openai"
    elif g_back != "vertex" and config.VERTEX_PROJECT:
        a_back = "vertex"
    else:
        a_back = g_back

    if audit_model:
        a_mod = audit_model.strip()
    elif a_back == "openai" and config.GEMINI_API_KEY:
        a_mod = config.DEFAULT_GEMINI_MODEL
    elif a_back == "vertex":
        a_mod = config.DEFAULT_VERTEX_MODEL
    else:
        a_mod = g_mod

    return g_back, g_mod, a_back, a_mod


def probe_embedder() -> tuple[Any | None, dict[str, Any]]:
    """Return (embeddings_instance, status_dict) without bypassing environment guardrails."""
    try:
        from research_assistant.shared.llm import get_embeddings

        emb = get_embeddings()
        t0 = time.perf_counter()
        vec = emb.embed_query("quantum transport retrieval probe")
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return emb, {
            "ok": True,
            "backend": config.EMBED_BACKEND,
            "model": config.EMBED_MODEL,
            "dim": len(vec),
            "probe_ms": ms,
        }
    except Exception as exc:  # noqa: BLE001
        return None, {
            "ok": False,
            "backend": config.EMBED_BACKEND,
            "model": config.EMBED_MODEL,
            "error": f"{type(exc).__name__}: {exc}",
        }


def probe_llm(backend: str | None = None, model: str | None = None) -> dict[str, Any]:
    eff_back = backend or config.LLM_BACKEND
    eff_mod = model or config.LLM_MODEL
    try:
        from research_assistant.shared.llm import chat

        t0 = time.perf_counter()
        reply = chat([{"role": "user", "content": "Reply with OK"}], model=eff_mod, backend=eff_back)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "backend": eff_back,
            "model": eff_mod,
            "probe_ms": ms,
            "reply_preview": (reply.content or "").strip()[:32],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "backend": eff_back,
            "model": eff_mod,
            "error": f"{type(exc).__name__}: {exc}",
        }


def prewarm_embed_cache(
    embedder: Any | None,
    queries: list[str],
    cache: dict[str, tuple[list[float], float]],
    batch_size: int = 32,
) -> None:
    """Pre-embed unique queries: measure exact single-query latency on the first 20
    queries, then batch-embed the remainder via ``embed_documents`` (~10x faster)."""
    if embedder is None:
        return
    missing = [q for q in dict.fromkeys(queries) if q and q not in cache]
    if not missing:
        return
    probe_n = min(20, len(missing))
    single_times: list[float] = []
    for q in missing[:probe_n]:
        t0 = time.perf_counter()
        vec = embedder.embed_query(q)
        ms = (time.perf_counter() - t0) * 1000.0
        cache[q] = (vec, ms)
        single_times.append(ms)
    single_times.sort()
    med_ms = single_times[len(single_times) // 2] if single_times else 200.0

    rest = missing[probe_n:]
    if not rest:
        return
    if hasattr(embedder, "embed_documents"):
        for start in range(0, len(rest), batch_size):
            batch = rest[start : start + batch_size]
            try:
                vecs = embedder.embed_documents(batch)
                for q, v in zip(batch, vecs):
                    cache[q] = (v, med_ms)
            except Exception:
                for q in batch:
                    t0 = time.perf_counter()
                    v = embedder.embed_query(q)
                    cache[q] = (v, (time.perf_counter() - t0) * 1000.0)
    else:
        for q in rest:
            t0 = time.perf_counter()
            v = embedder.embed_query(q)
            cache[q] = (v, (time.perf_counter() - t0) * 1000.0)


def _non_vector_columns(table_adapter) -> list[str]:
    names = list(getattr(getattr(table_adapter, "table", None), "schema", None).names or [])
    return [c for c in names if c != "vector"]


def _fuse_rrf_rows(
    fts_rows: list[dict[str, Any]],
    vec_rows: list[dict[str, Any]],
    top_k: int,
    rrf_k: int = config.RRF_K,
) -> list[dict[str, Any]]:
    """Bit-identical Reciprocal Rank Fusion matching ``LanceTableAdapter.search_hybrid``."""
    fused_scores: dict[str, float] = {}
    lookup: dict[str, dict[str, Any]] = {}
    for rank, hit in enumerate(fts_rows):
        cid = hit.get("chunk_id")
        if not cid:
            continue
        fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (rank + 1 + rrf_k))
        lookup[cid] = hit
    for rank, hit in enumerate(vec_rows):
        cid = hit.get("chunk_id")
        if not cid:
            continue
        fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (rank + 1 + rrf_k))
        lookup[cid] = hit
    ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    out: list[dict[str, Any]] = []
    for cid, rrf_score in ranked:
        h = lookup[cid]
        out.append({
            "chunk_id": cid,
            "chunk_index": int(h.get("seq", 0)),
            "text": h.get("text", ""),
            "metadata": h.get("_parsed_meta") or row_to_metadata(h),
            "rrf_score": round(rrf_score, 5),
        })
    return out


def run_multi_retrievers_single_pass(
    modes: list[str],
    table_adapter,
    cached_reader: _CachedReadAdapter,
    embedder: Any | None,
    query: str,
    top_k: int,
    *,
    claim_text: str | None = None,
    doc_filter: set[str] | None = None,
    exclude_docs: set[str] | None = None,
    embed_cache: dict[str, tuple[list[float], float]] | None = None,
) -> tuple[dict[str, tuple[list[dict[str, Any]], float]], list[dict[str, Any]], float]:
    """Execute at most ONE LanceDB FTS scan and ONE LanceDB Vector scan (projected
    without the raw float vector payload) for *query*, deriving all requested chunk
    retriever modes bit-identically. Also returns (hyb_200_hits, emb_plus_hyb_ms) for two_stage."""
    excl_types = set(config.EXCLUDED_FROM_EVIDENCE)
    where_sql = table_adapter._build_where_sql(doc_filter, excl_types, exclude_docs)
    base_cols = _non_vector_columns(table_adapter)

    pool_k = max(40, min(200, top_k * 2)) if top_k >= 100 else max(40, top_k * 3)
    k_cand_base = max(60, min(1200, top_k * 10)) if (doc_filter or exclude_docs) else max(15, top_k * 3)
    k_cand_pool = max(k_cand_base, min(1200, pool_k * 6) if (doc_filter or exclude_docs) else pool_k * 3)
    scan_limit = max(top_k, pool_k, k_cand_base, k_cand_pool, 200)

    need_fts = any(m in modes for m in ("fts", "fts_rerank", "hybrid", "hybrid_lex_rescue", "hybrid_rerank", "two_stage", "two_stage_gated"))
    need_vec = any(m in modes for m in ("vector", "hybrid", "hybrid_lex_rescue", "hybrid_rerank", "two_stage", "two_stage_gated"))

    fts_rows: list[dict[str, Any]] = []
    fts_ms = 0.0
    if need_fts:
        sanitized = escape_tantivy_query(query)
        if sanitized.strip():
            t0 = time.perf_counter()
            fts_q = table_adapter.table.search(sanitized, query_type="fts")
            if where_sql:
                fts_q = fts_q.where(where_sql)
            if base_cols:
                fts_q = fts_q.select([*base_cols, "_score"])
            fts_rows = fts_q.limit(scan_limit).to_list()
            fts_ms = (time.perf_counter() - t0) * 1000.0
            for r in fts_rows:
                r["_parsed_meta"] = row_to_metadata(r)

    vec_rows: list[dict[str, Any]] = []
    vec_ms = 0.0
    emb_ms = 0.0
    if need_vec:
        if embedder is None:
            raise RuntimeError("Dense retrievers require a live embedder.")
        q_vec, emb_ms = _embed_with_timing_cache(embedder, query, embed_cache)
        t0 = time.perf_counter()
        vec_q = table_adapter.table.search(q_vec, query_type="vector")
        if hasattr(vec_q, "metric"):
            try:
                vec_q = vec_q.metric("cosine")
            except Exception:
                pass
        if where_sql:
            try:
                vec_q = vec_q.where(where_sql, prefilter=True)
            except TypeError:
                vec_q = vec_q.where(where_sql)
        if base_cols:
            vec_q = vec_q.select([*base_cols, "_distance"])
        vec_rows = vec_q.limit(scan_limit).to_list()
        vec_ms = (time.perf_counter() - t0) * 1000.0
        for r in vec_rows:
            r["_parsed_meta"] = row_to_metadata(r)

    def _fts_dicts(limit_n: int) -> list[dict[str, Any]]:
        out_f: list[dict[str, Any]] = []
        for pos, h in enumerate(fts_rows[:limit_n]):
            raw_s = h.get("_score")
            out_f.append({
                "chunk_id": h.get("chunk_id", ""),
                "chunk_index": int(h.get("seq", 0)),
                "text": h.get("text", ""),
                "metadata": h["_parsed_meta"],
                "score": float(raw_s) if raw_s is not None else (1.0 / (pos + 1.0)),
            })
        return out_f

    def _vec_dicts(limit_n: int) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": h.get("chunk_id", ""),
                "chunk_index": int(h.get("seq", 0)),
                "text": h.get("text", ""),
                "metadata": h["_parsed_meta"],
                "score": float(h.get("_distance", 0.0)),
                "_distance": float(h.get("_distance", 0.0)),
            }
            for h in vec_rows[:limit_n]
        ]

    results_by_mode: dict[str, tuple[list[dict[str, Any]], float]] = {}

    if "fts" in modes:
        results_by_mode["fts"] = (_fts_dicts(top_k), fts_ms)

    if "fts_rerank" in modes:
        t_rr = time.perf_counter()
        cands = _fts_dicts(pool_k)
        if doc_filter:
            cands = supplement_intra_doc_lexical_hits(
                [claim_text or query, query], doc_filter, cached_reader, None, None, cands, exclude_types=excl_types
            )
        rr_hits = rerank_candidates(
            query, cands, top_k=top_k, claim_text=claim_text or query, neighbour_window=1, primary_k=min(5, top_k)
        )
        results_by_mode["fts_rerank"] = (rr_hits, fts_ms + (time.perf_counter() - t_rr) * 1000.0)

    if "vector" in modes:
        results_by_mode["vector"] = (_vec_dicts(top_k), emb_ms + vec_ms)

    hyb_base: list[dict[str, Any]] = []
    hyb_rrf_ms = 0.0
    if any(m in modes for m in ("hybrid", "hybrid_lex_rescue", "two_stage", "two_stage_gated")):
        t_f = time.perf_counter()
        hyb_base = _fuse_rrf_rows(fts_rows[:k_cand_base], vec_rows[:k_cand_base], top_k=max(top_k, 200))
        hyb_rrf_ms = (time.perf_counter() - t_f) * 1000.0

    hyb_total_ms = emb_ms + vec_ms + fts_ms + hyb_rrf_ms
    if "hybrid" in modes:
        results_by_mode["hybrid"] = (hyb_base[:top_k], hyb_total_ms)

    if "hybrid_lex_rescue" in modes:
        if doc_filter:
            t_lr = time.perf_counter()
            cands_pool = _fuse_rrf_rows(fts_rows[:k_cand_pool], vec_rows[:k_cand_pool], top_k=pool_k)
            rescued = supplement_intra_doc_lexical_hits(
                [claim_text or query, query],
                doc_filter,
                cached_reader,
                None,
                None,
                cands_pool[: max(1, top_k - 1)],
                exclude_types=excl_types,
                max_extra=2,
            )
            seen_k = {((h.get("metadata") or {}).get("document"), h.get("chunk_index")) for h in rescued}
            for h in cands_pool:
                hk = ((h.get("metadata") or {}).get("document"), h.get("chunk_index"))
                if hk not in seen_k:
                    rescued.append(h)
                    seen_k.add(hk)
                if len(rescued) >= top_k:
                    break
            results_by_mode["hybrid_lex_rescue"] = (rescued[:top_k], hyb_total_ms + (time.perf_counter() - t_lr) * 1000.0)
        else:
            results_by_mode["hybrid_lex_rescue"] = (hyb_base[:top_k], hyb_total_ms)

    if "hybrid_rerank" in modes:
        t_hrr = time.perf_counter()
        cands_pool = _fuse_rrf_rows(fts_rows[:k_cand_pool], vec_rows[:k_cand_pool], top_k=pool_k)
        if doc_filter:
            cands_pool = supplement_intra_doc_lexical_hits(
                [claim_text or query, query], doc_filter, cached_reader, None, None, cands_pool, exclude_types=excl_types
            )
        hrr_hits = rerank_candidates(
            query, cands_pool, top_k=top_k, claim_text=claim_text or query, neighbour_window=1, primary_k=min(5, top_k)
        )
        results_by_mode["hybrid_rerank"] = (hrr_hits, hyb_total_ms + (time.perf_counter() - t_hrr) * 1000.0)

    return results_by_mode, hyb_base[:200], hyb_total_ms


def _embed_with_timing_cache(
    embedder: Any,
    query: str,
    cache: dict[str, tuple[list[float], float]] | None,
) -> tuple[list[float], float]:
    """Return (query_vector, original_embed_ms). Reuses deterministic query vectors
    across retriever ablations while preserving real single-query embed latency."""
    if cache is not None and query in cache:
        vec, orig_ms = cache[query]
        return vec, orig_ms
    t0 = time.perf_counter()
    vec = embedder.embed_query(query)
    emb_ms = (time.perf_counter() - t0) * 1000.0
    if cache is not None:
        cache[query] = (vec, emb_ms)
    return vec, emb_ms


def search_fts_only(
    table_adapter,
    query: str,
    top_k: int,
    doc_filter: set[str] | None = None,
    exclude_types: set[str] | None = None,
    exclude_docs: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Run native LanceDB Tantivy Full-Text Search (BM25/lexical baseline)."""
    sanitized = escape_tantivy_query(query)
    if not sanitized.strip():
        return []
    where_sql = table_adapter._build_where_sql(doc_filter, exclude_types, exclude_docs)
    fts_q = table_adapter.table.search(sanitized, query_type="fts")
    if where_sql:
        fts_q = fts_q.where(where_sql)
    rows = fts_q.limit(top_k).to_list()
    results: list[dict[str, Any]] = []
    for pos, h in enumerate(rows):
        raw_score = h.get("_score")
        score_val = float(raw_score) if raw_score is not None else (1.0 / (pos + 1.0))
        results.append({
            "chunk_id": h.get("chunk_id", ""),
            "chunk_index": int(h.get("seq", 0)),
            "text": h.get("text", ""),
            "metadata": row_to_metadata(h),
            "score": score_val,
        })
    return results


def run_chunk_retriever(
    mode: str,
    table_adapter,
    embedder,
    query: str,
    top_k: int,
    claim_text: str | None = None,
    doc_filter: set[str] | None = None,
    exclude_docs: set[str] | None = None,
    embed_cache: dict[str, tuple[list[float], float]] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Execute one chunk-level retrieval strategy and return (hits, realistic_latency_ms)."""
    excl_types = set(config.EXCLUDED_FROM_EVIDENCE)
    if mode == "fts":
        t0 = time.perf_counter()
        hits = search_fts_only(
            table_adapter,
            query,
            top_k=top_k,
            doc_filter=doc_filter,
            exclude_types=excl_types,
            exclude_docs=exclude_docs,
        )
        return hits, (time.perf_counter() - t0) * 1000.0

    if mode == "fts_rerank":
        t0 = time.perf_counter()
        pool_k = max(40, top_k * 3)
        cands = search_fts_only(
            table_adapter,
            query,
            top_k=pool_k,
            doc_filter=doc_filter,
            exclude_types=excl_types,
            exclude_docs=exclude_docs,
        )
        if doc_filter:
            cands = supplement_intra_doc_lexical_hits(
                [claim_text or query, query],
                doc_filter,
                table_adapter,
                None,
                None,
                cands,
                exclude_types=excl_types,
            )
        hits = rerank_candidates(
            query,
            cands,
            top_k=top_k,
            claim_text=claim_text or query,
            neighbour_window=1,
            primary_k=min(5, top_k),
        )
        return hits, (time.perf_counter() - t0) * 1000.0

    if embedder is None:
        raise RuntimeError(f"Retriever {mode!r} requires a live dense embedder.")

    q_vec, emb_ms = _embed_with_timing_cache(embedder, query, embed_cache)
    t_search = time.perf_counter()

    if mode == "vector":
        hits = table_adapter.search_vector(
            q_vec,
            top_k=top_k,
            doc_filter=doc_filter,
            exclude_types=excl_types,
            exclude_docs=exclude_docs,
        )
        return hits, emb_ms + (time.perf_counter() - t_search) * 1000.0

    if mode == "hybrid":
        hits = table_adapter.search_hybrid(
            query=query,
            query_vector=q_vec,
            top_k=top_k,
            doc_filter=doc_filter,
            exclude_types=excl_types,
            exclude_docs=exclude_docs,
        )
        return hits, emb_ms + (time.perf_counter() - t_search) * 1000.0

    if mode == "hybrid_lex_rescue":
        pool_k = max(40, top_k * 3) if doc_filter else top_k
        cands = table_adapter.search_hybrid(
            query=query,
            query_vector=q_vec,
            top_k=pool_k,
            doc_filter=doc_filter,
            exclude_types=excl_types,
            exclude_docs=exclude_docs,
        )
        if doc_filter:
            # Keep top-(top_k - extra) hybrid hits and append rescued lexical chunks at the boundary
            rescued_all = supplement_intra_doc_lexical_hits(
                [claim_text or query, query],
                doc_filter,
                table_adapter,
                None,
                None,
                cands[: max(1, top_k - 1)],
                exclude_types=excl_types,
                max_extra=2,
            )
            seen_keys = {
                ((h.get("metadata") or {}).get("document"), h.get("chunk_index"))
                for h in rescued_all
            }
            for h in cands:
                k = ((h.get("metadata") or {}).get("document"), h.get("chunk_index"))
                if k not in seen_keys:
                    rescued_all.append(h)
                    seen_keys.add(k)
                if len(rescued_all) >= top_k:
                    break
            hits = rescued_all[:top_k]
        else:
            hits = cands[:top_k]
        return hits, emb_ms + (time.perf_counter() - t_search) * 1000.0

    if mode == "hybrid_rerank":
        pool_k = max(40, top_k * 3)
        cands = table_adapter.search_hybrid(
            query=query,
            query_vector=q_vec,
            top_k=pool_k,
            doc_filter=doc_filter,
            exclude_types=excl_types,
            exclude_docs=exclude_docs,
        )
        if doc_filter:
            cands = supplement_intra_doc_lexical_hits(
                [claim_text or query, query],
                doc_filter,
                table_adapter,
                None,
                None,
                cands,
                exclude_types=excl_types,
            )
        hits = rerank_candidates(
            query,
            cands,
            top_k=top_k,
            claim_text=claim_text or query,
            neighbour_window=1,
            primary_k=min(5, top_k),
        )
        return hits, emb_ms + (time.perf_counter() - t_search) * 1000.0

    raise ValueError(f"Unsupported chunk retriever mode: {mode!r}")


def load_corpus_index_metadata(table_adapter, summary_adapter=None) -> tuple[dict[str, str], dict[str, Any]]:
    """Build {document: citation_source} map and corpus health stats from LanceDB."""
    total_rows = table_adapter.count()
    arr = (
        table_adapter.table.search()
        .select(["document", "citation_source", "stored_form"])
        .limit(max(350000, total_rows + 100))
        .to_arrow()
    )
    docs_list = arr["document"].to_pylist()
    cites_list = arr["citation_source"].to_pylist()
    forms_list = arr["stored_form"].to_pylist()

    doc_to_cite: dict[str, str] = {}
    form_counts: dict[str, int] = {}
    for d, c, f in zip(docs_list, cites_list, forms_list):
        if d and d not in doc_to_cite:
            doc_to_cite[d] = c or ""
        f_key = str(f or "unknown")
        form_counts[f_key] = form_counts.get(f_key, 0) + 1

    meta = getattr(table_adapter, "metadata", {}) or {}
    stats = {
        "table": table_adapter.name,
        "total_chunks": total_rows,
        "unique_documents": len(doc_to_cite),
        "summary_count": summary_adapter.count() if summary_adapter is not None else 0,
        "embedder": meta.get("embedder", config.EMBED_MODEL),
        "embedder_build": meta.get("embedder_build", ""),
        "stored_forms": form_counts,
    }
    return doc_to_cite, stats


def resolve_citer_gold_docs(
    cases: list[dict[str, Any]],
    doc_to_cite: dict[str, str],
) -> list[dict[str, Any]]:
    """Attach ``gold_docs`` (resolved against active LanceDB filenames and normalized titles) to cited cases."""
    norm_cite_to_docs: dict[str, set[str]] = {}
    for doc, cite_src in doc_to_cite.items():
        nc = _norm(cite_src)
        if nc:
            norm_cite_to_docs.setdefault(nc, set()).add(doc)

    all_docs = set(doc_to_cite)
    prepared: list[dict[str, Any]] = []
    for c in cases:
        if c.get("kind") != "cited":
            continue
        gold = set(c.get("author_documents") or []) & all_docs
        for ref in c.get("author_refs") or []:
            nt = _norm(ref.get("title") or "")
            if len(nt) < 18:
                continue
            if nt in norm_cite_to_docs:
                gold |= norm_cite_to_docs[nt]
                continue
            for nc, ds in norm_cite_to_docs.items():
                if nt in nc:
                    gold |= ds
        if gold:
            item = dict(c)
            item["gold_docs"] = sorted(gold)
            prepared.append(item)
    return prepared


def resolve_passage_cases(
    raw_cases: list[dict[str, Any]],
    table_adapter,
    doc_to_cite: dict[str, str],
    *,
    decisive_only: bool = True,
) -> list[dict[str, Any]]:
    """Map human-verified or audit span_verified claim-evidence pairs to exact (document, seq) chunks in active LanceDB."""
    cases = (
        [c for c in raw_cases if c.get("expected_judgement") in DECISIVE_JUDGEMENTS]
        if decisive_only
        else list(raw_cases)
    )
    excl_types = set(config.EXCLUDED_FROM_EVIDENCE)
    doc_chunks_cache: dict[str, list[tuple[int, str, str]]] = {}

    def _get_doc_chunks(doc_name: str) -> list[tuple[int, str, str]]:
        if doc_name not in doc_chunks_cache:
            escaped_doc = doc_name.replace("'", "''")
            rows = table_adapter.table.search().where(f"document = '{escaped_doc}'").limit(4000).to_list()
            parsed: list[tuple[int, str, str]] = []
            for r in rows:
                if r.get("stored_form") in excl_types:
                    continue
                txt = str(r.get("text") or "")
                nt = _norm(txt)
                if len(nt) >= 20:
                    parsed.append((int(r.get("seq", 0)), txt, nt))
            doc_chunks_cache[doc_name] = parsed
        return doc_chunks_cache[doc_name]

    prepared: list[dict[str, Any]] = []
    for h in cases:
        ev = str(h.get("supporting_span") or h.get("citation_evidence") or "")
        parts = [
            p.strip()
            for p in re.split(r"\[\u2026\]|\[\.\.\.\]|\.\.\.|\u2026|\n\n", ev)
            if len(_norm(p)) >= 32
        ]
        if not parts and h.get("citation_evidence"):
            parts = [
                p.strip()
                for p in re.split(r"\[\u2026\]|\[\.\.\.\]|\n\n", str(h["citation_evidence"]))
                if len(_norm(p)) >= 32
            ]
        if not parts:
            continue

        cand_docs: set[str] = set()
        for rd in h.get("resolved_documents") or []:
            if rd in doc_to_cite:
                cand_docs.add(rd)
        raw_doc = h.get("document")
        if raw_doc and raw_doc in doc_to_cite:
            cand_docs.add(raw_doc)

        cs_norm = _norm(h.get("citation_source") or "")
        if not cand_docs and len(cs_norm) >= 14:
            for d, d_cs in doc_to_cite.items():
                nd = _norm(d_cs)
                if nd == cs_norm or (len(cs_norm) >= 18 and cs_norm in nd):
                    cand_docs.add(d)

        if not cand_docs:
            for part in parts[:3]:
                q_words = _norm(part).split()[:14]
                q_str = " ".join(q_words)
                if not q_str:
                    continue
                hits = search_fts_only(table_adapter, q_str, top_k=8, exclude_types=excl_types)
                np_part = _norm(part)
                for hit in hits:
                    ht = _norm(hit.get("text") or "")
                    if (len(np_part) >= 40 and np_part[:45] in ht) or (len(ht) >= 40 and ht[:45] in np_part):
                        doc_hit = (hit.get("metadata") or {}).get("document")
                        if doc_hit:
                            cand_docs.add(doc_hit)
                if cand_docs:
                    break

        gold_strict: set[str] = set()
        matched_docs: set[str] = set()
        for td in sorted(cand_docs):
            for seq, _raw_txt, rt in _get_doc_chunks(td):
                for part in parts:
                    np_p = _norm(part)
                    head_match = len(np_p) >= 40 and np_p[:48] in rt
                    tail_match = len(np_p) >= 40 and np_p[-48:] in rt
                    exact_short = len(np_p) < 40 and np_p in rt
                    rev_match = len(rt) >= 40 and rt[:48] in np_p
                    if head_match or tail_match or exact_short or rev_match:
                        gold_strict.add(f"{td}::{seq}")
                        matched_docs.add(td)
                        break

        if not gold_strict:
            continue

        gold_window: set[str] = set()
        graded_window: dict[str, float] = {}
        for key in gold_strict:
            doc_part, seq_str = key.rsplit("::", 1)
            seq_num = int(seq_str)
            gold_window.add(key)
            graded_window[key] = 2.0
            for delta in (-1, 1):
                adj_key = f"{doc_part}::{seq_num + delta}"
                gold_window.add(adj_key)
                if adj_key not in graded_window:
                    graded_window[adj_key] = 1.0

        rec = dict(h)
        rec["resolved_documents"] = sorted(matched_docs)
        rec["gold_strict"] = sorted(gold_strict)
        rec["gold_window"] = sorted(gold_window)
        rec["graded_window"] = graded_window
        rec["gold_norm_snippets"] = [_norm(p) for p in parts if len(_norm(p)) >= 32]
        prepared.append(rec)

    return prepared


def resolve_human_passage_cases(
    table_adapter,
    doc_to_cite: dict[str, str],
    cases_path: str = HUMAN_CASES_PATH,
) -> list[dict[str, Any]]:
    return resolve_passage_cases(_load_jsonl(cases_path), table_adapter, doc_to_cite, decisive_only=True)


def evaluate_open_corpus_documents(
    cases: list[dict[str, Any]],
    retrievers: list[str],
    table_adapter,
    summary_adapter,
    embedder,
    all_docs: set[str],
    ks: tuple[int, ...] = DEFAULT_KS,
    *,
    include_context_query: bool = True,
    with_llm_gate: bool = False,
    gen_model: str | None = None,
    gen_backend: str | None = None,
    embed_cache: dict[str, tuple[list[float], float]] | None = None,
) -> dict[str, Any]:
    """Benchmark 1: Whole-corpus document retrieval against author-cited papers."""
    if embed_cache is None:
        embed_cache = {}
    max_k = max(ks)
    chunk_scan_k = max(120, max_k * 6)
    excluded_by_seed = {
        seed: find_seed_documents(seed, all_docs)
        for seed in {c["seed"] for c in cases}
    }

    slice_fns = {
        "by_role": lambda r: set(r["case"].get("roles") or []),
        "by_section": lambda r: [r["case"].get("section") or "unknown"],
        "by_domain": lambda r: [r["case"].get("domain") or "quantum_and_condensed_matter"],
    }

    active_retrievers = list(retrievers)
    if with_llm_gate and "two_stage" in active_retrievers and "two_stage_gated" not in active_retrievers:
        active_retrievers.append("two_stage_gated")

    cached_reader = _CachedReadAdapter(table_adapter)
    query_kinds = ("raw_query", "context_query") if include_context_query else ("raw_query",)

    # Batch pre-warm embeddings across all queries for this open-corpus suite
    if any(r in DENSE_RETRIEVERS for r in active_retrievers):
        all_qs: list[str] = []
        for qk in query_kinds:
            for c in cases:
                raw_s = c["sentence"]
                all_qs.append(raw_s if qk == "raw_query" else _clean_context_query(c.get("context") or "", raw_s))
        prewarm_embed_cache(embedder, all_qs, embed_cache)

    out: dict[str, Any] = {
        "n_cases": len(cases),
        "excluded_seed_docs": {k: sorted(v) for k, v in sorted(excluded_by_seed.items())},
        "raw_query": {},
        "context_query": {},
    }

    for query_kind in query_kinds:
        modes_for_qk = [r for r in active_retrievers if not (r == "two_stage_gated" and query_kind != "raw_query")]
        records_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes_for_qk}

        for idx_c, c in enumerate(cases, start=1):
            if idx_c % 100 == 0:
                _progress(f"  {query_kind}: {idx_c}/{len(cases)} open-corpus queries scored...")
            raw_sent = c["sentence"]
            q_text = raw_sent if query_kind == "raw_query" else _clean_context_query(c.get("context") or "", raw_sent)
            excl_docs = excluded_by_seed.get(c["seed"], set())
            gold_set = set(c["gold_docs"])

            try:
                chunk_results, hyb_200, hyb_ms = run_multi_retrievers_single_pass(
                    modes_for_qk,
                    table_adapter,
                    cached_reader,
                    embedder,
                    query=q_text,
                    top_k=chunk_scan_k,
                    claim_text=raw_sent,
                    doc_filter=None,
                    exclude_docs=excl_docs,
                    embed_cache=embed_cache,
                )
            except Exception as exc:  # noqa: BLE001
                err_s = f"{type(exc).__name__}: {exc}"
                for m in modes_for_qk:
                    records_by_mode[m].append({"id": c["id"], "case": c, "error": err_s})
                continue

            for m in modes_for_qk:
                if m in chunk_results:
                    hits_m, ms_m = chunk_results[m]
                    ranked_docs = dedupe_ranked((h.get("metadata") or {}).get("document") for h in hits_m)[:max_k]
                    records_by_mode[m].append({
                        "id": c["id"],
                        "case": c,
                        "latency_ms": round(ms_m, 2),
                        "ranked_top5": ranked_docs[:5],
                        "metrics": score_single_query(ranked_docs, gold_set, ks=ks),
                    })

            if any(m in modes_for_qk for m in ("two_stage_summary", "two_stage", "two_stage_gated")):
                try:
                    if embedder is None or summary_adapter is None:
                        raise RuntimeError("two_stage requires live embedder and summary table.")
                    q_vec, emb_ms = _embed_with_timing_cache(embedder, q_text, embed_cache)
                    t_sum = time.perf_counter()
                    sum_hits = summary_adapter.search_vector(
                        q_vec,
                        top_k=max(config.DOC_SELECT_K, max_k),
                        exclude_docs=excl_docs,
                    )
                    sum_ms = (time.perf_counter() - t_sum) * 1000.0

                    if "two_stage_summary" in modes_for_qk:
                        ranked_sum = dedupe_ranked((h.get("metadata") or {}).get("document") for h in sum_hits)[:max_k]
                        records_by_mode["two_stage_summary"].append({
                            "id": c["id"],
                            "case": c,
                            "latency_ms": round(emb_ms + sum_ms, 2),
                            "ranked_top5": ranked_sum[:5],
                            "metrics": score_single_query(ranked_sum, gold_set, ks=ks),
                        })

                    sum_docs_k = dedupe_ranked((h.get("metadata") or {}).get("document") for h in sum_hits)[: config.DOC_SELECT_K]
                    flat_all = [
                        (h.get("metadata") or {}).get("document")
                        for h in hyb_200
                        if (h.get("metadata") or {}).get("document") not in set(sum_docs_k)
                    ]
                    if "two_stage" in modes_for_qk:
                        flat_docs = dedupe_ranked(flat_all)[: max(config.DOC_FLAT_K, max_k)]
                        ranked_ts = dedupe_ranked(sum_docs_k + flat_docs)[:max_k]
                        records_by_mode["two_stage"].append({
                            "id": c["id"],
                            "case": c,
                            "latency_ms": round(hyb_ms + sum_ms, 2),
                            "ranked_top5": ranked_ts[:5],
                            "metrics": score_single_query(ranked_ts, gold_set, ks=ks),
                        })

                    if "two_stage_gated" in modes_for_qk:
                        from research_assistant.shared.retrieve import gate_documents

                        t_gate = time.perf_counter()
                        shortlist_entries: list[dict[str, Any]] = []
                        seen_sl: set[str] = set()
                        for h in sum_hits[: config.DOC_SELECT_K]:
                            d_name = (h.get("metadata") or {}).get("document")
                            if d_name and d_name not in seen_sl:
                                seen_sl.add(d_name)
                                shortlist_entries.append({
                                    "document": d_name,
                                    "citation": (h.get("metadata") or {}).get("citation_source", ""),
                                    "summary": h.get("text", ""),
                                })
                        for fd in dedupe_ranked(flat_all)[: config.DOC_FLAT_K]:
                            esc_fd = fd.replace("'", "''")
                            s_rows = summary_adapter.table.search().where(f"document = '{esc_fd}'").limit(1).to_list()
                            if s_rows:
                                shortlist_entries.append({
                                    "document": fd,
                                    "citation": s_rows[0].get("citation_source", ""),
                                    "summary": s_rows[0].get("summary") or s_rows[0].get("text") or "",
                                })
                        kept = gate_documents(q_text, shortlist_entries, model=gen_model, backend=gen_backend)
                        gate_ms = (time.perf_counter() - t_gate) * 1000.0
                        ranked_gated = dedupe_ranked(r["document"] for r in kept)[:max_k]
                        records_by_mode["two_stage_gated"].append({
                            "id": c["id"],
                            "case": c,
                            "latency_ms": round(hyb_ms + sum_ms + gate_ms, 2),
                            "ranked_top5": ranked_gated[:5],
                            "metrics": score_single_query(ranked_gated, gold_set, ks=ks),
                        })
                except Exception as exc:  # noqa: BLE001
                    err_ts = f"{type(exc).__name__}: {exc}"
                    for ts_m in ("two_stage_summary", "two_stage", "two_stage_gated"):
                        if ts_m in modes_for_qk and len(records_by_mode[ts_m]) < idx_c:
                            records_by_mode[ts_m].append({"id": c["id"], "case": c, "error": err_ts})

        for m in modes_for_qk:
            out[query_kind][m] = aggregate_query_scores(
                records_by_mode[m],
                ks=ks,
                slice_extractors=slice_fns if query_kind == "raw_query" else None,
            )

    return out


def _slot_delivers_gold(
    expanded_hit: dict[str, Any],
    gold_strict: set[str],
    gold_norm_snippets: list[str],
) -> set[str]:
    """Determine which strict gold chunk keys are covered by one delivered context slot
    (including real ``expand_neighbours`` prose neighbours, ``linked_seqs`` cross-linked
    tables/figures/formulas/footnotes, and ``[VLM Visual Readout]`` blocks)."""
    meta = expanded_hit.get("metadata") or {}
    doc = str(meta.get("document") or "")
    seq = expanded_hit.get("chunk_index")
    covered: set[str] = set()
    if doc and isinstance(seq, int):
        primary_key = f"{doc}::{seq}"
        if primary_key in gold_strict:
            covered.add(primary_key)
        sf = str(meta.get("stored_form") or meta.get("type") or "text_chunk").lower()
        if sf not in {"caption", "table", "formula", "footnote"}:
            for d in (-1, 1):
                k_adj = f"{doc}::{seq + d}"
                if k_adj in gold_strict and (expanded_hit.get("context_before") or expanded_hit.get("context_after")):
                    covered.add(k_adj)
        linked_csv = str(meta.get("linked_seqs") or "").strip()
        if linked_csv:
            for tok in linked_csv.split(","):
                ts = tok.strip()
                if ts.isdigit():
                    lk = f"{doc}::{int(ts)}"
                    if lk in gold_strict:
                        covered.add(lk)

    if covered or not gold_norm_snippets or not doc:
        return covered

    # Also verify formatted delivered block (captures multi-chunk split tables & VLM readouts)
    block_txt = "\n".join(
        p for p in (
            expanded_hit.get("context_before", ""),
            format_chunk_for_context(expanded_hit.get("text", ""), meta),
            expanded_hit.get("context_after", ""),
        )
        if p
    )
    norm_block = _norm(block_txt)
    if not norm_block:
        return covered
    for gk in gold_strict:
        g_doc, _ = gk.rsplit("::", 1)
        if g_doc != doc:
            continue
        if any(
            (len(sn) >= 40 and (sn[:48] in norm_block or sn[-48:] in norm_block))
            or (len(sn) < 40 and sn in norm_block)
            for sn in gold_norm_snippets
        ):
            covered.add(gk)
    return covered


def score_real_delivered_context(
    hits: list[dict[str, Any]],
    claim_query: str,
    table_adapter,
    gold_strict: set[str],
    graded_window: dict[str, float],
    gold_norm_snippets: list[str],
    ks: tuple[int, ...],
    *,
    scoped: bool,
) -> dict[str, Any]:
    """Score the real prompt context delivered by ``expand_neighbours`` (including ``linked_seqs``
    and VLM readouts) plus ``supplement_referenced_artifacts`` on intra-document lookups."""
    proxy = _TableAdapterProxy(table_adapter)
    cloned = [dict(h, metadata=dict(h.get("metadata") or {})) for h in hits]
    expanded = expand_neighbours(cloned, proxy, None, window=1)
    if scoped and expanded:
        doc_names = {(h.get("metadata") or {}).get("document") for h in expanded if (h.get("metadata") or {}).get("document")}
        for d_name in sorted(doc_names):
            expanded = supplement_referenced_artifacts(expanded, claim_query, d_name, table_adapter, None, None)
        # Ensure any newly appended artifact chunks also have formatted context
        expanded = expand_neighbours(expanded, proxy, None, window=1)

    # Deduplicate primary slots by (document, chunk_index) preserving rank order
    unique_slots: list[dict[str, Any]] = []
    seen_slot_keys: set[str] = set()
    ranked_keys: list[str] = []
    for h in expanded:
        sk = f"{(h.get('metadata') or {}).get('document', '')}::{h.get('chunk_index', -1)}"
        if sk in seen_slot_keys:
            continue
        seen_slot_keys.add(sk)
        unique_slots.append(h)
        ranked_keys.append(sk)

    slot_cov: list[set[str]] = [
        _slot_delivers_gold(h, gold_strict, gold_norm_snippets)
        for h in unique_slots
    ]

    first_hit_rank: int | None = None
    for idx, cov in enumerate(slot_cov, start=1):
        if cov:
            first_hit_rank = idx
            break
    mrr_val = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0

    # Build graded relevance crediting any slot that delivers a strict gold chunk via linked_seqs/VLM/neighbours
    effective_graded = dict(graded_window)
    for sk, cov in zip(ranked_keys, slot_cov):
        if cov:
            effective_graded[sk] = max(effective_graded.get(sk, 0.0), 2.0 if sk in gold_strict else 1.5)

    by_k: dict[str, dict[str, float]] = {}
    for k in ks:
        top_covs = slot_cov[:k]
        delivered_gold: set[str] = set()
        hit_slots = 0
        for cov in top_covs:
            if cov:
                hit_slots += 1
                delivered_gold |= cov
        hit_val = 1.0 if delivered_gold else 0.0
        rec_val = (len(delivered_gold) / len(gold_strict)) if gold_strict else 0.0
        prec_val = (hit_slots / k) if k > 0 else 0.0
        f1_val = (2.0 * prec_val * rec_val / (prec_val + rec_val)) if (prec_val + rec_val) > 0 else 0.0
        slot_mrr = mrr_val if (first_hit_rank is not None and first_hit_rank <= k) else 0.0
        base_q = score_single_query(ranked_keys, set(effective_graded), ks=(k,), graded_relevance=effective_graded)
        by_k[str(k)] = {
            "hit_rate": hit_val,
            "recall": rec_val,
            "precision": prec_val,
            "f1": f1_val,
            "mrr": slot_mrr,
            "map": base_q["at_k"][str(k)]["map"],
            "ndcg": base_q["at_k"][str(k)]["ndcg"],
        }

    return {
        "mrr": mrr_val,
        "n_gold": len(gold_strict),
        "n_retrieved": len(unique_slots),
        "first_hit_rank": first_hit_rank,
        "at_k": by_k,
    }


def evaluate_passage_retrieval(
    cases: list[dict[str, Any]],
    retrievers: list[str],
    table_adapter,
    embedder,
    *,
    include_whole_corpus: bool = True,
    embed_cache: dict[str, tuple[list[float], float]] | None = None,
) -> dict[str, Any]:
    """Benchmark 2: Intra-document and whole-corpus chunk/passage retrieval with real context-delivery ablation."""
    if embed_cache is None:
        embed_cache = {}
    chunk_retrievers = [r for r in retrievers if r in CHUNK_ONLY_RETRIEVERS]
    cached_reader = _CachedReadAdapter(table_adapter)
    if any(r in DENSE_RETRIEVERS for r in chunk_retrievers):
        prewarm_embed_cache(embedder, [c["claim"] for c in cases], embed_cache)
    intra_ks = (1, 3, 5, 10)
    whole_ks = (1, 3, 5, 10, 20)

    slice_fns = {
        "by_judgement": lambda r: [r["case"].get("expected_judgement") or "unknown"],
        "by_modality": lambda r: [r["case"].get("evidence_modality") or ("figure_or_artifact" if "figure_ref" in (r["case"].get("tags") or []) else "prose")],
        "by_domain": lambda r: [r["case"].get("domain") or "quantum_and_condensed_matter"],
    }

    def _run_scope(scoped: bool, ks: tuple[int, ...]) -> dict[str, dict[str, Any]]:
        max_k = max(ks)
        strict_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in chunk_retrievers}
        window_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in chunk_retrievers}
        delivered_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in chunk_retrievers}

        for c in cases:
            claim_q = c["claim"]
            doc_filter = set(c["resolved_documents"]) if scoped else None
            gold_strict = set(c["gold_strict"])
            gold_window = set(c["gold_window"])
            graded_window = c["graded_window"]
            gold_snippets = c.get("gold_norm_snippets") or []

            try:
                by_mode, _, _ = run_multi_retrievers_single_pass(
                    chunk_retrievers,
                    table_adapter,
                    cached_reader,
                    embedder,
                    query=claim_q,
                    top_k=max_k,
                    claim_text=claim_q,
                    doc_filter=doc_filter,
                    exclude_docs=None,
                    embed_cache=embed_cache,
                )
            except Exception as exc:  # noqa: BLE001
                err_str = f"{type(exc).__name__}: {exc}"
                for r_mode in chunk_retrievers:
                    strict_by_mode[r_mode].append({"id": c["id"], "case": c, "error": err_str})
                    window_by_mode[r_mode].append({"id": c["id"], "case": c, "error": err_str})
                    delivered_by_mode[r_mode].append({"id": c["id"], "case": c, "error": err_str})
                continue

            for r_mode in chunk_retrievers:
                hits, ret_ms = by_mode[r_mode]
                ranked_chunk_keys = [
                    f"{(h.get('metadata') or {}).get('document', '')}::{h.get('chunk_index', -1)}"
                    for h in hits
                ]
                t_exp = time.perf_counter()
                deliv_metrics = score_real_delivered_context(
                    hits,
                    claim_q,
                    cached_reader,
                    gold_strict,
                    graded_window,
                    gold_snippets,
                    ks=ks,
                    scoped=scoped,
                )
                deliv_ms = round(ret_ms + (time.perf_counter() - t_exp) * 1000.0, 2)
                ret_ms_round = round(ret_ms, 2)

                strict_by_mode[r_mode].append({
                    "id": c["id"],
                    "case": c,
                    "latency_ms": ret_ms_round,
                    "metrics": score_single_query(ranked_chunk_keys, gold_strict, ks=ks),
                })
                window_by_mode[r_mode].append({
                    "id": c["id"],
                    "case": c,
                    "latency_ms": ret_ms_round,
                    "metrics": score_single_query(
                        ranked_chunk_keys,
                        gold_window,
                        ks=ks,
                        graded_relevance=graded_window,
                    ),
                })
                delivered_by_mode[r_mode].append({
                    "id": c["id"],
                    "case": c,
                    "latency_ms": deliv_ms,
                    "metrics": deliv_metrics,
                })

        strict_summary = {
            m: aggregate_query_scores(strict_by_mode[m], ks=ks, slice_extractors=slice_fns)
            for m in chunk_retrievers
        }
        window_summary = {
            m: aggregate_query_scores(window_by_mode[m], ks=ks, slice_extractors=slice_fns)
            for m in chunk_retrievers
        }
        delivered_summary = {
            m: aggregate_query_scores(delivered_by_mode[m], ks=ks, slice_extractors=slice_fns)
            for m in chunk_retrievers
        }
        return {
            "strict_chunk": strict_summary,
            "window_expanded": window_summary,
            "delivered_context": delivered_summary,
        }

    out: dict[str, Any] = {
        "n_cases": len(cases),
        "intra_document": _run_scope(scoped=True, ks=intra_ks),
    }
    if include_whole_corpus:
        out["whole_corpus"] = _run_scope(scoped=False, ks=whole_ks)
    return out


def load_saved_seed_audits() -> list[dict[str, Any]]:
    """Load saved seed audit payloads (generated >= 2026-11-03) from data/raw/seed_audits."""
    pattern = os.path.join(config.DATA_DIR, "raw", "seed_audits", "*_audit.json")
    audits: list[dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception:  # noqa: BLE001
            continue
        gen = str(payload.get("generated") or "")
        if gen >= "2026-11-03" and payload.get("results"):
            audits.append(payload)
    return audits


def evaluate_live_judge_and_verifier(
    table_adapter,
    embedder,
    doc_to_cite: dict[str, str],
    *,
    gen_model: str,
    gen_backend: str,
    workers: int = 3,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run held-out Rubric V1.6 Judge benchmark (n=78, zero prompt leaks) AND live
    end-to-end Corpus Verifier benchmark on corpus-resolvable held-out cases."""
    from research_assistant.judgement.evalset import DEFAULT_CASE_FILES, load_cases, split_held_out
    from research_assistant.judgement.judge import (
        PROMPT_TEMPLATE,
        compose_context,
        filter_relevant_artifacts,
        judge,
    )
    from research_assistant.judgement.metrics import score as score_judge

    held_cases, refused_cases = split_held_out(load_cases(DEFAULT_CASE_FILES), PROMPT_TEMPLATE)
    leaked_non_prompt = [c["id"] for c in refused_cases if c.get("source") != "prompt_example"]
    if leaked_non_prompt:
        raise RuntimeError(f"Prompt leakage detected in non-prompt cases: {leaked_non_prompt}")
    held_out = [c for c in held_cases if c.get("source") != "prompt_example"]

    def _eval_judge_case(c: dict[str, Any]) -> dict[str, Any]:
        rel_arts = filter_relevant_artifacts(c.get("claim"), c.get("artifacts"))
        sec = c.get("section_heading") if rel_arts else None
        ctx = compose_context(c.get("context"), section=sec, artifacts=rel_arts)
        t0 = time.perf_counter()
        try:
            v = judge(c["claim"], c["citation_evidence"], model=gen_model, context=ctx, backend=gen_backend)
            return {
                "case": c,
                "got": v["judgement"],
                "verdict": v,
                "seconds": time.perf_counter() - t0,
                "run": 1,
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "case": c,
                "got": None,
                "verdict": None,
                "seconds": time.perf_counter() - t0,
                "run": 1,
                "error": f"{type(exc).__name__}: {exc}",
            }

    eff_workers = 1 if gen_backend == "ollama" else max(1, workers)
    if eff_workers <= 1:
        j_results = [_eval_judge_case(c) for c in held_out]
    else:
        j_results = [None] * len(held_out)  # type: ignore[list-item]
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {pool.submit(_eval_judge_case, c): idx for idx, c in enumerate(held_out)}
            for fut in concurrent.futures.as_completed(futs):
                j_results[futs[fut]] = fut.result()

    judge_summary = score_judge(j_results)
    judge_summary["leaked_non_prompt_cases"] = leaked_non_prompt

    # Live end-to-end Corpus Verifier slice on held-out cases whose cited document exists in LanceDB
    verifier_summary: dict[str, Any] = {}
    if embedder is not None:
        norm_cs_map: dict[str, set[str]] = {}
        for d, cs in doc_to_cite.items():
            ncs = _norm(cs)
            if ncs:
                norm_cs_map.setdefault(ncs, set()).add(d)

        resolvable: list[tuple[dict[str, Any], set[str]]] = []
        for c in held_out:
            target_docs: set[str] = set()
            if c.get("document") and c["document"] in doc_to_cite:
                target_docs.add(c["document"])
            ncs = _norm(c.get("citation_source") or "")
            if not target_docs and len(ncs) >= 16:
                if ncs in norm_cs_map:
                    target_docs |= norm_cs_map[ncs]
                else:
                    for k_cs, ds in norm_cs_map.items():
                        if ncs in k_cs:
                            target_docs |= ds
            if target_docs:
                resolvable.append((c, target_docs))

        proxy = _TableAdapterProxy(table_adapter)

        def _eval_verifier_case(item: tuple[dict[str, Any], set[str]]) -> dict[str, Any]:
            c, t_docs = item
            t0 = time.perf_counter()
            try:
                hits, _ = run_chunk_retriever(
                    "hybrid_rerank",
                    table_adapter,
                    embedder,
                    query=c["claim"],
                    top_k=config.JUDGEMENT_ESCALATE_TOP_K,
                    claim_text=c["claim"],
                    doc_filter=t_docs,
                )
                top_hits = expand_neighbours(hits[: config.JUDGEMENT_TOP_K], proxy, None, window=1)
                for d_name in sorted(t_docs):
                    top_hits = supplement_referenced_artifacts(top_hits, c["claim"], d_name, table_adapter, None, None)
                ev_text = assemble_evidence(top_hits, max_chars=config.JUDGEMENT_PASS1_MAX_CHARS)
                rel_arts = filter_relevant_artifacts(c.get("claim"), c.get("artifacts"))
                sec = c.get("section_heading") if rel_arts else None
                ctx = compose_context(c.get("context"), section=sec, artifacts=rel_arts)
                v = judge(c["claim"], ev_text, model=gen_model, context=ctx, backend=gen_backend)
                if v["judgement"] in ("Unclear / insufficient evidence", "Does not support") and len(hits) > config.JUDGEMENT_TOP_K:
                    esc_hits = expand_neighbours(hits[: config.JUDGEMENT_ESCALATE_TOP_K], proxy, None, window=1)
                    for d_name in sorted(t_docs):
                        esc_hits = supplement_referenced_artifacts(esc_hits, c["claim"], d_name, table_adapter, None, None)
                    ev_esc = assemble_evidence(esc_hits, max_chars=config.JUDGEMENT_ESCALATE_MAX_CHARS)
                    if len(ev_esc) > len(ev_text):
                        v2 = judge(c["claim"], ev_esc, model=gen_model, context=ctx, backend=gen_backend)
                        v2["escalated"] = True
                        v2["first_judgement"] = v["judgement"]
                        v = v2
                return {
                    "case": c,
                    "got": v["judgement"],
                    "verdict": v,
                    "seconds": time.perf_counter() - t0,
                    "run": 1,
                    "error": None,
                }
            except Exception as exc:  # noqa: BLE001
                return {
                    "case": c,
                    "got": None,
                    "verdict": None,
                    "seconds": time.perf_counter() - t0,
                    "run": 1,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        if resolvable:
            if eff_workers <= 1:
                v_results = [_eval_verifier_case(it) for it in resolvable]
            else:
                v_results = [None] * len(resolvable)  # type: ignore[list-item]
                with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    futs = {pool.submit(_eval_verifier_case, it): idx for idx, it in enumerate(resolvable)}
                    for fut in concurrent.futures.as_completed(futs):
                        v_results[futs[fut]] = fut.result()
            verifier_summary = score_judge(v_results)
            verifier_summary["n_skipped_no_corpus_doc"] = len(held_out) - len(resolvable)

    return judge_summary, verifier_summary


def _select_stratified_claims(claims: list[dict[str, Any]], max_claims: int) -> list[dict[str, Any]]:
    """Deterministically pick up to *max_claims* evenly spaced attributed sentences across an answer."""
    valid_claims = [c for c in claims if c.get("keys")]
    if max_claims <= 0 or len(valid_claims) <= max_claims:
        return valid_claims
    out: list[dict[str, Any]] = []
    n = len(valid_claims)
    for i in range(max_claims):
        idx = min(n - 1, int(round(i * (n - 1) / max(1, max_claims - 1))))
        if valid_claims[idx] not in out:
            out.append(valid_claims[idx])
    return out


def _audit_decomposed_claims(
    claims_to_audit: list[dict[str, Any]],
    key_to_evidence: dict[str, str],
    *,
    audit_model: str,
    audit_backend: str,
) -> list[dict[str, Any]]:
    """Cross-model Rubric V1.6 claim verification against exact delivered [P#]/[S#] passages."""
    from research_assistant.judgement.judge import judge

    work_items: list[tuple[dict[str, Any], str]] = []
    for item in claims_to_audit:
        ev_blocks = [key_to_evidence[k] for k in item["keys"] if key_to_evidence.get(k)]
        if ev_blocks:
            work_items.append((item, "\n\n[…]\n\n".join(ev_blocks)[:18000]))
    if not work_items:
        return []

    def _run_one(pair: tuple[dict[str, Any], str]) -> dict[str, Any]:
        item, combined_ev = pair
        t0 = time.perf_counter()
        try:
            v = judge(item["claim"], combined_ev, model=audit_model, backend=audit_backend)
            return {
                "claim": item["claim"],
                "keys": item["keys"],
                "judgement": v["judgement"],
                "span_verified": v.get("span_verified"),
                "supporting_span": v.get("supporting_span", ""),
                "judge_model": v.get("judge_model", audit_model),
                "seconds": round(time.perf_counter() - t0, 2),
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "claim": item["claim"],
                "keys": item["keys"],
                "judgement": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

    if audit_backend == "ollama" or len(work_items) <= 1:
        return [_run_one(w) for w in work_items]

    verdicts: list[dict[str, Any]] = [None] * len(work_items)  # type: ignore[list-item]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(work_items))) as pool:
        futs = {pool.submit(_run_one, w): idx for idx, w in enumerate(work_items)}
        for fut in concurrent.futures.as_completed(futs):
            verdicts[futs[fut]] = fut.result()
    return verdicts


def evaluate_synthesis_rag(
    cases: list[dict[str, Any]],
    all_docs: set[str],
    *,
    gen_model: str,
    gen_backend: str,
    audit_model: str,
    audit_backend: str,
    max_claims_per_answer: int = 4,
) -> dict[str, Any]:
    """Benchmark 4A: End-to-end Literature Synthesis (`retrieve.research_answer` `[P#]`)."""
    from research_assistant.shared import retrieve

    records: list[dict[str, Any]] = []
    for c in cases:
        targets = set(c.get("target_documents") or []) & all_docs
        if not targets:
            continue
        q = c["query"]
        t_start = time.perf_counter()
        try:
            shortlist = retrieve.shortlist_documents(q)
            sl_docs = dedupe_ranked(r["document"] for r in shortlist if r.get("document"))
            sl_hits_set = set(sl_docs) & targets

            ans = retrieve.research_answer(q, model=gen_model, backend=gen_backend)
            total_ms = (time.perf_counter() - t_start) * 1000.0
            if not ans:
                raise RuntimeError("research_answer returned None")

            selected = ans.get("selected") or []
            sel_docs = dedupe_ranked(r["document"] for r in selected if r.get("document"))
            sel_hits_set = set(sel_docs) & targets

            valid_keys = set(ans.get("keys") or {})
            decomp = extract_keyed_claim_sentences(ans.get("suggestion") or "", key_prefix="P", valid_keys=valid_keys)

            key_to_doc = {r["key"]: r["document"] for r in selected if r.get("key") and r.get("document")}
            cited_docs = {key_to_doc[k] for k in decomp["valid_used_keys"] if k in key_to_doc}
            cited_hits_set = cited_docs & targets

            # Reconstruct exact delivered passage context per P# key for cross-model faithfulness auditing
            passages_by_key: dict[str, list[dict[str, Any]]] = {}
            for p_hit in ans.get("passages") or []:
                pk = p_hit.get("key")
                if pk:
                    passages_by_key.setdefault(pk, []).append(p_hit)
            key_to_evidence: dict[str, str] = {}
            eff_per_paper_max = retrieve.effective_synthesis_per_paper_max_chars(gen_backend)
            for r in selected:
                rk = r.get("key")
                if not rk:
                    continue
                p_list = passages_by_key.get(rk) or []
                if p_list:
                    key_to_evidence[rk] = retrieve.format_passages(p_list, eff_per_paper_max)
                else:
                    key_to_evidence[rk] = str(r.get("summary") or "")

            sampled_claims = _select_stratified_claims(decomp["claims"], max_claims=max_claims_per_answer)
            claim_verdicts = _audit_decomposed_claims(
                sampled_claims,
                key_to_evidence,
                audit_model=audit_model,
                audit_backend=audit_backend,
            )

            timings = ans.get("timings") or {}
            records.append({
                "id": c["id"],
                "case": c,
                "shortlist_docs": sl_docs,
                "selected_docs": sel_docs,
                "cited_docs": sorted(cited_docs),
                "shortlist_target_hit": 1.0 if sl_hits_set else 0.0,
                "shortlist_target_recall": len(sl_hits_set) / len(targets),
                "post_gate_target_hit": 1.0 if sel_hits_set else 0.0,
                "post_gate_target_recall": len(sel_hits_set) / len(targets),
                "gate_target_survival": (len(sel_hits_set) / len(sl_hits_set)) if sl_hits_set else None,
                "gate_keep_ratio": (len(sel_docs) / len(sl_docs)) if sl_docs else None,
                "cited_target_hit": 1.0 if cited_hits_set else 0.0,
                "cited_target_recall": len(cited_hits_set) / len(targets),
                "key_validity_rate": decomp["key_validity_rate"],
                "unverified_key_count": len(ans.get("unverified_citations") or []),
                "irrelevant_cited_count": len(ans.get("irrelevant_cited") or []),
                "attribution_density": decomp["attribution_density"],
                "n_papers_cited": len(cited_docs),
                "gate_ms": float(timings.get("gate", 0.0)) * 1000.0,
                "map_ms": float(timings.get("map", 0.0)) * 1000.0,
                "reduce_ms": float(timings.get("reduce", 0.0)) * 1000.0,
                "total_ms": round(total_ms, 2),
                "claim_verdicts": claim_verdicts,
            })
        except Exception as exc:  # noqa: BLE001
            records.append({
                "id": c["id"],
                "case": c,
                "error": f"{type(exc).__name__}: {exc}",
            })

    summary = aggregate_synthesis_scores(records)
    summary["records_preview"] = [
        {
            "id": r["id"],
            "error": r.get("error"),
            "shortlist_target_hit": r.get("shortlist_target_hit"),
            "post_gate_target_hit": r.get("post_gate_target_hit"),
            "cited_target_hit": r.get("cited_target_hit"),
            "key_validity_rate": r.get("key_validity_rate"),
            "n_claims_audited": len(r.get("claim_verdicts") or []),
            "total_ms": r.get("total_ms"),
        }
        for r in records
    ]
    return summary


def _lookup_full_source_chunk(table_adapter, src: dict[str, Any]) -> str:
    """Fetch the full untruncated chunk text delivered to Agent 7 for source ``[S#]``."""
    delivered = src.get("delivered_text")
    if isinstance(delivered, str) and delivered.strip():
        return delivered
    doc = src.get("document")
    cidx = src.get("chunk_index")
    if doc and isinstance(cidx, int) and hasattr(table_adapter, "find_chunk_by_seq"):
        found = table_adapter.find_chunk_by_seq(doc, cidx, exclude_types=set(config.EXCLUDED_FROM_EVIDENCE))
        if found and found[1]:
            return format_chunk_for_context(found[1], found[2])
    return str(src.get("text") or "")


def evaluate_multiturn_chat_rag(
    cases: list[dict[str, Any]],
    table_adapter,
    all_docs: set[str],
    *,
    gen_model: str,
    gen_backend: str,
    audit_model: str,
    audit_backend: str,
    max_claims_per_turn: int = 2,
) -> dict[str, Any]:
    """Benchmark 4B: 3-turn Multi-Turn Research Chat Studio (`Agent 7` `[S#]`)."""
    from research_assistant.agents.agent7_research_chat import ResearchChat

    resources = load_search_resources()
    scenario_records: list[dict[str, Any]] = []

    for sc in cases:
        targets = set(sc.get("target_documents") or []) & all_docs
        if not targets:
            continue
        try:
            agent = ResearchChat(
                top_k=5,
                search_resources=resources,
                mode="explore",
                model=gen_model,
                backend=gen_backend,
            )
            turn_records: list[dict[str, Any]] = []
            scenario_retrieved_docs: set[str] = set()

            for t_idx, t_spec in enumerate(sc.get("turns") or [], start=1):
                prev_focus = set(agent.focus_documents)
                user_msg = t_spec["user"]
                t_mode = t_spec.get("mode") or "explore"
                t0 = time.perf_counter()
                try:
                    raw_answer = "".join(agent.stream_turn(user_msg, mode=t_mode))
                    turn_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    t_state = agent.turns[-1]
                    condensed = str(t_state.get("condensed_query") or user_msg)
                    sources = t_state.get("sources") or []
                    warnings = t_state.get("warnings") or []
                    budget = dict(agent.last_budget or {})

                    turn_docs = {s["document"] for s in sources if s.get("document")}
                    scenario_retrieved_docs |= turn_docs
                    target_hit = 1.0 if (turn_docs & targets) else 0.0

                    must_rec = [str(x).lower() for x in (t_spec.get("must_recover_any") or []) if x]
                    cond_rec: float | None = None
                    if t_idx >= 2 and must_rec:
                        cond_low = condensed.lower()
                        cond_rec = 1.0 if any(tok in cond_low for tok in must_rec) else 0.0

                    focus_ret: float | None = None
                    if t_idx >= 2 and prev_focus:
                        focus_ret = 1.0 if (turn_docs & prev_focus) else 0.0

                    valid_keys = {s["key"] for s in sources if s.get("key")}
                    decomp = extract_keyed_claim_sentences(raw_answer, key_prefix="S", valid_keys=valid_keys)

                    key_to_evidence = {
                        s["key"]: _lookup_full_source_chunk(table_adapter, s)
                        for s in sources
                        if s.get("key")
                    }
                    sampled_claims = _select_stratified_claims(decomp["claims"], max_claims=max_claims_per_turn)
                    claim_verdicts = _audit_decomposed_claims(
                        sampled_claims,
                        key_to_evidence,
                        audit_model=audit_model,
                        audit_backend=audit_backend,
                    )

                    budget_ok = (
                        int(budget.get("prompt_tokens_est") or 0) + int(budget.get("reserve") or 0)
                    ) <= int(budget.get("window") or 32768)

                    turn_records.append({
                        "turn_index": t_idx,
                        "mode": t_mode,
                        "user_message": user_msg,
                        "condensed_query": condensed,
                        "was_rewritten": condensed.strip() != user_msg.strip(),
                        "condensation_recovered": cond_rec,
                        "focus_retained": focus_ret,
                        "target_source_hit": target_hit,
                        "key_validity_rate": decomp["key_validity_rate"],
                        "warning_count": len(warnings),
                        "budget_ok": budget_ok,
                        "attribution_density": decomp["attribution_density"],
                        "latency_ms": turn_ms,
                        "claim_verdicts": claim_verdicts,
                    })
                except Exception as exc:  # noqa: BLE001
                    turn_records.append({
                        "turn_index": t_idx,
                        "user_message": user_msg,
                        "error": f"{type(exc).__name__}: {exc}",
                    })

            scenario_records.append({
                "id": sc["id"],
                "case": sc,
                "scenario_target_recall": len(scenario_retrieved_docs & targets) / len(targets),
                "turns": turn_records,
            })
        except Exception as exc:  # noqa: BLE001
            scenario_records.append({
                "id": sc["id"],
                "case": sc,
                "error": f"{type(exc).__name__}: {exc}",
            })

    summary = aggregate_chat_scores(scenario_records)
    summary["scenarios_preview"] = [
        {
            "id": r["id"],
            "error": r.get("error"),
            "scenario_target_recall": r.get("scenario_target_recall"),
            "turns": [
                {
                    "turn": t.get("turn_index"),
                    "condensed_query": t.get("condensed_query"),
                    "condensation_recovered": t.get("condensation_recovered"),
                    "focus_retained": t.get("focus_retained"),
                    "target_source_hit": t.get("target_source_hit"),
                    "key_validity_rate": t.get("key_validity_rate"),
                    "n_claims_audited": len(t.get("claim_verdicts") or []),
                    "latency_ms": t.get("latency_ms"),
                    "error": t.get("error"),
                }
                for t in (r.get("turns") or [])
            ],
        }
        for r in scenario_records
    ]
    return summary


def parse_retrievers_arg(raw: str, embedder_ok: bool) -> list[str]:
    if raw.strip().lower() == "auto":
        if embedder_ok:
            return list(ALL_RETRIEVERS)
        return ["fts", "fts_rerank"]
    chosen = [x.strip() for x in raw.split(",") if x.strip()]
    unknown = [x for x in chosen if x not in ALL_RETRIEVERS]
    if unknown:
        raise ValueError(f"Unknown retriever(s) {unknown}; choose from {ALL_RETRIEVERS} or 'auto'.")
    return chosen


def parse_suites_arg(raw: str) -> set[str]:
    if raw.strip().lower() == "all":
        return set(ALL_SUITES)
    chosen = {x.strip().lower() for x in raw.split(",") if x.strip()}
    unknown = chosen - set(ALL_SUITES)
    if unknown:
        raise ValueError(f"Unknown suite(s) {sorted(unknown)}; choose from {ALL_SUITES} or 'all'.")
    return chosen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Evaluate Marvin's RAG pipeline across traditional IR, ablations, and generative RAG surfaces."
    )
    ap.add_argument(
        "--retrievers",
        default="auto",
        help=f"Comma-separated retrievers ({','.join(ALL_RETRIEVERS)}) or 'auto'.",
    )
    ap.add_argument(
        "--suite",
        default="all",
        help="Comma-separated suites to run (doc,passage,auditor,synthesis,chat) or 'all'.",
    )
    ap.add_argument(
        "--with-llm",
        action="store_true",
        help="Also run live LLM evaluations (Two-Stage Gate, Held-Out Judge & Corpus Verifier, Synthesis [P#], Multi-Turn Chat [S#]).",
    )
    ap.add_argument("--gen-backend", default=None, help="Override primary generation/judge backend (e.g. vertex, openai, ollama).")
    ap.add_argument("--gen-model", default=None, help="Override primary generation/judge model.")
    ap.add_argument("--audit-backend", default=None, help="Override cross-model faithfulness auditor backend.")
    ap.add_argument("--audit-model", default=None, help="Override cross-model faithfulness auditor model.")
    ap.add_argument("--max-claims-per-answer", type=int, default=4, help="Max stratified [P#] claims audited per synthesis answer.")
    ap.add_argument("--max-claims-per-turn", type=int, default=2, help="Max stratified [S#] claims audited per chat turn.")
    ap.add_argument("--judge-workers", type=int, default=3, help="Concurrent worker threads for hosted live judge evaluations.")
    ap.add_argument("--out", default=RESULTS_DIR, help="Directory to write JSON and Markdown evaluation reports.")
    ap.add_argument("--json", action="store_true", help="Print JSON payload instead of Markdown summary.")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="Compare two saved RAG evaluation JSON files.")
    ap.add_argument(
        "--record-telemetry",
        action="store_true",
        help="Write tool_metrics.jsonl events during benchmark evaluation (disabled by default to keep live telemetry clean).",
    )
    args = ap.parse_args(argv)

    if not args.record_telemetry and os.environ.get("CITATION_RECORD_EVAL_METRICS") != "1":
        os.environ.setdefault("CITATION_METRICS_ENABLED", "0")

    if args.compare:
        with open(args.compare[0], encoding="utf-8") as fa, open(args.compare[1], encoding="utf-8") as fb:
            print(compare_rag_reports(json.load(fa), json.load(fb)))
        return 0

    suites = parse_suites_arg(args.suite)
    gen_back, gen_mod, aud_back, aud_mod = resolve_default_llm_targets(
        args.gen_backend, args.gen_model, args.audit_backend, args.audit_model
    )

    client = open_store()
    table_adapter = client.get_collection(config.LANCE_TABLE_NAME)
    try:
        summary_adapter = client.get_collection(config.SUMMARY_COLLECTION_NAME)
    except Exception:  # noqa: BLE001
        summary_adapter = None

    doc_to_cite, corpus_stats = load_corpus_index_metadata(table_adapter, summary_adapter)
    all_docs = set(doc_to_cite)
    embedder, emb_status = probe_embedder()

    if args.with_llm:
        llm_status = probe_llm(backend=gen_back, model=gen_mod)
        if (aud_back, aud_mod) == (gen_back, gen_mod):
            audit_llm_status = dict(llm_status)
        else:
            audit_llm_status = probe_llm(backend=aud_back, model=aud_mod)
    else:
        llm_status = {"ok": False, "backend": gen_back, "model": gen_mod, "error": "skipped (pass --with-llm)"}
        audit_llm_status = {"ok": False, "backend": aud_back, "model": aud_mod, "error": "skipped (pass --with-llm)"}

    retrievers = parse_retrievers_arg(args.retrievers, embedder_ok=bool(emb_status.get("ok")))
    embed_cache: dict[str, tuple[list[float], float]] = {}

    doc_eval: dict[str, Any] = {}
    expanded_doc_eval: dict[str, Any] = {}
    if "doc" in suites:
        _progress(f"Running Open-Corpus Document Retrieval on {corpus_stats['table']}...")
        citer_raw = load_citer_cases()
        citer_prepared = resolve_citer_gold_docs(citer_raw, doc_to_cite)
        doc_eval = evaluate_open_corpus_documents(
            citer_prepared,
            retrievers=retrievers,
            table_adapter=table_adapter,
            summary_adapter=summary_adapter,
            embedder=embedder,
            all_docs=all_docs,
            include_context_query=True,
            with_llm_gate=bool(args.with_llm and llm_status.get("ok")),
            gen_model=gen_mod,
            gen_backend=gen_back,
            embed_cache=embed_cache,
        )
        _progress(f"Finished legacy 3-seed doc retrieval (n={len(citer_prepared)}).")
        exp_raw = _load_jsonl(EXPANDED_DOC_CASES_PATH)
        if exp_raw:
            combined_prepared = resolve_citer_gold_docs(citer_raw + exp_raw, doc_to_cite)
            _progress(f"Running expanded multi-domain doc retrieval (n={len(combined_prepared)})...")
            expanded_doc_eval = evaluate_open_corpus_documents(
                combined_prepared,
                retrievers=retrievers,
                table_adapter=table_adapter,
                summary_adapter=summary_adapter,
                embedder=embedder,
                all_docs=all_docs,
                include_context_query=False,
                with_llm_gate=False,
                embed_cache=embed_cache,
            )
            _progress("Finished expanded multi-domain doc retrieval.")

    passage_eval: dict[str, Any] = {}
    expanded_passage_eval: dict[str, Any] = {}
    if "passage" in suites:
        _progress("Resolving and scoring human.jsonl passage retrieval...")
        human_prepared = resolve_human_passage_cases(table_adapter, doc_to_cite)
        passage_eval = evaluate_passage_retrieval(
            human_prepared,
            retrievers=retrievers,
            table_adapter=table_adapter,
            embedder=embedder,
            include_whole_corpus=True,
            embed_cache=embed_cache,
        )
        _progress(f"Finished human.jsonl passage retrieval (n={len(human_prepared)}).")
        ver_raw = _load_jsonl(VERIFIED_PASSAGE_CASES_PATH)
        if ver_raw:
            ver_prepared = resolve_passage_cases(ver_raw, table_adapter, doc_to_cite, decisive_only=True)
            if ver_prepared:
                _progress(f"Scoring expanded verified-span & artifact passage retrieval (n={len(ver_prepared)})...")
                expanded_passage_eval = evaluate_passage_retrieval(
                    ver_prepared,
                    retrievers=retrievers,
                    table_adapter=table_adapter,
                    embedder=embedder,
                    include_whole_corpus=False,
                    embed_cache=embed_cache,
                )
                _progress("Finished expanded verified-span passage retrieval.")

    triad_summary: dict[str, Any] = {}
    stratified_triad: dict[str, Any] = {}
    live_judge_summary: dict[str, Any] | None = None
    live_verifier_summary: dict[str, Any] | None = None
    if "auditor" in suites:
        saved_audits = load_saved_seed_audits()
        triad_summary = summarize_audit_rag_triad(saved_audits)
        stratified_triad = summarize_stratified_audits(saved_audits)
        if args.with_llm and llm_status.get("ok"):
            _progress("Running live Held-Out Citation Judge (n=78) and Corpus Verifier...")
            live_judge_summary, live_verifier_summary = evaluate_live_judge_and_verifier(
                table_adapter,
                embedder,
                doc_to_cite,
                gen_model=gen_mod,
                gen_backend=gen_back,
                workers=args.judge_workers,
            )
            _progress("Finished Held-Out Judge and Corpus Verifier.")

    synthesis_summary: dict[str, Any] | None = None
    if "synthesis" in suites and args.with_llm and llm_status.get("ok") and emb_status.get("ok"):
        syn_cases = _load_jsonl(SYNTHESIS_CASES_PATH)
        if syn_cases:
            _progress(f"Running live Generative Synthesis [P#] + cross-model audit (n={len(syn_cases)})...")
            eff_aud_back = aud_back if audit_llm_status.get("ok") else gen_back
            eff_aud_mod = aud_mod if audit_llm_status.get("ok") else gen_mod
            synthesis_summary = evaluate_synthesis_rag(
                syn_cases,
                all_docs=all_docs,
                gen_model=gen_mod,
                gen_backend=gen_back,
                audit_model=eff_aud_mod,
                audit_backend=eff_aud_back,
                max_claims_per_answer=args.max_claims_per_answer,
            )
            _progress("Finished Generative Synthesis evaluation.")

    chat_summary: dict[str, Any] | None = None
    if "chat" in suites and args.with_llm and llm_status.get("ok") and emb_status.get("ok"):
        chat_cases = _load_jsonl(CHAT_CASES_PATH)
        if chat_cases:
            _progress(f"Running live Multi-Turn Research Chat [S#] + cross-model audit (n={len(chat_cases)} x 3 turns)...")
            eff_aud_back = aud_back if audit_llm_status.get("ok") else gen_back
            eff_aud_mod = aud_mod if audit_llm_status.get("ok") else gen_mod
            chat_summary = evaluate_multiturn_chat_rag(
                chat_cases,
                table_adapter=_CachedReadAdapter(table_adapter),
                all_docs=all_docs,
                gen_model=gen_mod,
                gen_backend=gen_back,
                audit_model=eff_aud_mod,
                audit_backend=eff_aud_back,
                max_claims_per_turn=args.max_claims_per_turn,
            )
            _progress("Finished Multi-Turn Research Chat evaluation.")

    telemetry_summary = summarize_metrics(events=load_events())

    now_utc = datetime.now(timezone.utc)
    report: dict[str, Any] = {
        "generated": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "index_version": config.INDEX_VERSION,
        "suites_evaluated": sorted(suites),
        "retrievers_evaluated": retrievers,
        "corpus": corpus_stats,
        "backend_status": {
            "embedder": emb_status,
            "llm": llm_status,
            "audit_llm": audit_llm_status,
        },
        "open_corpus_document_retrieval": doc_eval,
        "expanded_open_corpus_document_retrieval": expanded_doc_eval,
        "passage_context_retrieval": passage_eval,
        "expanded_passage_retrieval": expanded_passage_eval,
        "rag_grounding_and_faithfulness": triad_summary,
        "stratified_audit_triad": stratified_triad,
        "live_judge_held_out": live_judge_summary,
        "live_verifier_held_out": live_verifier_summary,
        "synthesis_rag_evaluation": synthesis_summary,
        "multiturn_chat_rag_evaluation": chat_summary,
        "telemetry_latency_summary": {
            "overall": telemetry_summary.get("overall"),
            "by_tool": telemetry_summary.get("by_tool"),
        },
    }

    os.makedirs(args.out, exist_ok=True)
    stamp = now_utc.strftime("%Y%m%d-%H%M%S")
    tag = f"v{config.INDEX_VERSION}"
    json_path = os.path.join(args.out, f"{stamp}-{tag}-rag-eval.json")
    md_path = os.path.join(args.out, f"{stamp}-{tag}-rag-eval.md")
    md_text = render_rag_report(report)

    atomic_write_json(json_path, report)
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md_text + "\n")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(md_text)
        print(f"\nWritten JSON: {json_path}")
        print(f"Written Report: {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
