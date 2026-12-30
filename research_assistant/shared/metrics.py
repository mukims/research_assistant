"""
metrics.py — Lightweight performance telemetry for Marvin's tools.

Tracks latency, success/error rates, and domain-specific quality signals
across tool categories:
  - retrieval  (hybrid_search, rerank_candidates, research_answer)
  - validation (citation_judge, verify_draft)
  - ingestion  (ingest_pdfs)
  - fetch      (fetch_papers)
  - extraction (extract_citations)
  - llm        (llm_chat)
  - tasks      (task_run)

Events are appended as JSON Lines to ``<DATA_DIR>/tool_metrics.jsonl``
(overridable via ``CITATION_METRICS_PATH`` or ``set_metrics_path()``).
All recording is thread-safe and defensive — telemetry never breaks callers.
"""

from __future__ import annotations

import contextlib
from datetime import datetime, timedelta, timezone
import glob
import json
import math
import os
import threading
import time
from typing import Any, Iterator, Optional

_WRITE_LOCK = threading.Lock()
_METRICS_PATH_OVERRIDE: Optional[str] = None

CATEGORY_ORDER = (
    "retrieval",
    "validation",
    "ingestion",
    "fetch",
    "extraction",
    "llm",
    "tasks",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(ts: str) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return None


def _metrics_enabled() -> bool:
    return os.environ.get("CITATION_METRICS_ENABLED", "1").lower() not in (
        "0",
        "false",
        "no",
    )


def set_metrics_path(path: Optional[str]) -> None:
    """Override the JSONL metrics file path (useful for tests)."""
    global _METRICS_PATH_OVERRIDE
    _METRICS_PATH_OVERRIDE = path


def get_metrics_path() -> str:
    """Return the path to the tool metrics JSONL log."""
    if _METRICS_PATH_OVERRIDE is not None:
        return _METRICS_PATH_OVERRIDE
    env_path = os.environ.get("CITATION_METRICS_PATH")
    if env_path:
        return env_path
    try:
        from research_assistant import config

        return os.path.join(config.DATA_DIR, "tool_metrics.jsonl")
    except Exception:
        return os.path.join("data", "tool_metrics.jsonl")


def record_metric(
    category: str,
    tool: str,
    duration_ms: float,
    ok: bool = True,
    error: Optional[str] = None,
    meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Append a single tool performance event to the JSONL log."""
    event: dict[str, Any] = {
        "ts": _now_iso(),
        "category": str(category or "other").strip().lower(),
        "tool": str(tool or "unknown").strip(),
        "duration_ms": round(max(0.0, float(duration_ms)), 2),
        "ok": bool(ok),
        "error": (str(error)[:300] if error else None),
        "meta": dict(meta) if isinstance(meta, dict) else {},
    }
    if not _metrics_enabled():
        return event

    try:
        path = get_metrics_path()
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        line = json.dumps(event, ensure_ascii=False, default=str) + "\n"
        with _WRITE_LOCK:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line)
    except Exception:
        # Telemetry must never fail the caller.
        pass
    return event


@contextlib.contextmanager
def track_tool(
    category: str,
    tool: str,
    meta: Optional[dict[str, Any]] = None,
) -> Iterator[dict[str, Any]]:
    """Context manager that times a tool call and records its outcome.

    Yields a mutable ``meta`` dict so callers can attach result details
    (e.g. ``m["hits"] = len(results)``, ``m["verdict"] = res["judgement"]``).
    """
    extra: dict[str, Any] = dict(meta) if isinstance(meta, dict) else {}
    t0 = time.perf_counter()
    ok = True
    err_msg: Optional[str] = None
    try:
        yield extra
    except BaseException as exc:
        ok = False
        err_msg = f"{type(exc).__name__}: {exc}".strip(": ")
        raise
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        record_metric(
            category=category,
            tool=tool,
            duration_ms=elapsed_ms,
            ok=ok,
            error=err_msg,
            meta=extra,
        )


def clear_metrics() -> None:
    """Truncate/remove the current metrics JSONL file."""
    path = get_metrics_path()
    with _WRITE_LOCK:
        if os.path.exists(path):
            os.remove(path)


def load_events(
    limit: Optional[int] = None,
    category: Optional[str] = None,
    since_hours: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Load recorded tool metric events, optionally filtered by category and age."""
    path = get_metrics_path()
    if not os.path.exists(path):
        return []

    cutoff: Optional[datetime] = None
    if since_hours is not None and since_hours > 0:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=float(since_hours))

    cat_filter = category.strip().lower() if category else None
    events: list[dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                if cat_filter and str(ev.get("category", "")).lower() != cat_filter:
                    continue
                if cutoff is not None:
                    dt = _parse_iso(str(ev.get("ts", "")))
                    if dt is None or dt < cutoff:
                        continue
                events.append(ev)
    except OSError:
        return []

    if limit is not None and limit > 0 and len(events) > limit:
        return events[-limit:]
    return events


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(sorted_vals[lo], 2)
    frac = rank - lo
    return round(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]), 2)


def _aggregate_group(events: list[dict[str, Any]]) -> dict[str, Any]:
    calls = len(events)
    if calls == 0:
        return {
            "calls": 0,
            "ok_count": 0,
            "error_count": 0,
            "success_rate": 0.0,
            "avg_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "max_ms": 0.0,
            "total_ms": 0.0,
            "last_ts": "",
            "last_error": None,
        }

    ok_count = sum(1 for e in events if e.get("ok", True))
    error_count = calls - ok_count
    durations = sorted(max(0.0, float(e.get("duration_ms", 0.0) or 0.0)) for e in events)
    total_ms = sum(durations)
    last_error = None
    for e in reversed(events):
        if not e.get("ok", True) and e.get("error"):
            last_error = e["error"]
            break

    return {
        "calls": calls,
        "ok_count": ok_count,
        "error_count": error_count,
        "success_rate": round(ok_count / calls, 4),
        "avg_ms": round(total_ms / calls, 2),
        "p50_ms": _percentile(durations, 50),
        "p95_ms": _percentile(durations, 95),
        "max_ms": round(durations[-1], 2),
        "total_ms": round(total_ms, 2),
        "last_ts": str(events[-1].get("ts", "")),
        "last_error": last_error,
    }


def _category_quality(category: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract category-specific quality metrics from event metadata."""
    quality: dict[str, Any] = {}
    if category == "retrieval":
        hit_vals = [
            int(e["meta"]["hits"])
            for e in events
            if isinstance(e.get("meta"), dict) and isinstance(e["meta"].get("hits"), (int, float))
        ]
        if hit_vals:
            zero_hits = sum(1 for h in hit_vals if h == 0)
            quality["avg_hits"] = round(sum(hit_vals) / len(hit_vals), 2)
            quality["total_hits"] = sum(hit_vals)
            quality["empty_hit_rate"] = round(zero_hits / len(hit_vals), 4)
    elif category == "validation":
        verdicts: dict[str, int] = {}
        total_claims = 0
        for e in events:
            meta = e.get("meta") if isinstance(e.get("meta"), dict) else {}
            v = meta.get("verdict")
            if isinstance(v, str) and v.strip():
                verdicts[v.strip()] = verdicts.get(v.strip(), 0) + 1
            if isinstance(meta.get("total_claims"), (int, float)):
                total_claims += int(meta["total_claims"])
        if verdicts:
            quality["verdicts"] = verdicts
        if total_claims:
            quality["total_claims_verified"] = total_claims
    elif category == "ingestion":
        papers = 0
        chunks = 0
        for e in events:
            meta = e.get("meta") if isinstance(e.get("meta"), dict) else {}
            if isinstance(meta.get("papers"), (int, float)):
                papers += int(meta["papers"])
            if isinstance(meta.get("chunks"), (int, float)):
                chunks += int(meta["chunks"])
        if papers or chunks:
            quality["total_papers"] = papers
            quality["total_chunks"] = chunks
    elif category == "fetch":
        downloaded = 0
        failed = 0
        for e in events:
            meta = e.get("meta") if isinstance(e.get("meta"), dict) else {}
            if isinstance(meta.get("downloaded"), (int, float)):
                downloaded += int(meta["downloaded"])
            if isinstance(meta.get("failed"), (int, float)):
                failed += int(meta["failed"])
        if downloaded or failed:
            quality["total_downloaded"] = downloaded
            quality["total_failed"] = failed
    elif category == "llm":
        models: dict[str, int] = {}
        for e in events:
            meta = e.get("meta") if isinstance(e.get("meta"), dict) else {}
            m = meta.get("model")
            if isinstance(m, str) and m.strip():
                models[m.strip()] = models.get(m.strip(), 0) + 1
        if models:
            quality["models"] = models
    elif category == "tasks":
        passed = sum(
            1
            for e in events
            if isinstance(e.get("meta"), dict) and e["meta"].get("passed") is True
        )
        failed = sum(
            1
            for e in events
            if isinstance(e.get("meta"), dict) and e["meta"].get("passed") is False
        )
        if passed or failed:
            quality["tasks_passed"] = passed
            quality["tasks_failed"] = failed
    return quality


def summarize_metrics(
    events: Optional[list[dict[str, Any]]] = None,
    since_hours: Optional[float] = None,
) -> dict[str, Any]:
    """Aggregate tool performance events into overall, per-category, and per-tool stats."""
    if events is None:
        events = load_events(since_hours=since_hours)

    overall = _aggregate_group(events)

    cat_buckets: dict[str, list[dict[str, Any]]] = {}
    tool_buckets: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        cat = str(ev.get("category") or "other").lower()
        tool = str(ev.get("tool") or "unknown")
        cat_buckets.setdefault(cat, []).append(ev)
        tool_buckets.setdefault(f"{cat}.{tool}", []).append(ev)

    ordered_cats = [c for c in CATEGORY_ORDER if c in cat_buckets] + sorted(
        c for c in cat_buckets if c not in CATEGORY_ORDER
    )
    by_category: dict[str, dict[str, Any]] = {}
    for cat in ordered_cats:
        stats = _aggregate_group(cat_buckets[cat])
        stats["quality"] = _category_quality(cat, cat_buckets[cat])
        by_category[cat] = stats

    by_tool: dict[str, dict[str, Any]] = {}
    for key in sorted(tool_buckets.keys()):
        cat, tool_name = key.split(".", 1)
        stats = _aggregate_group(tool_buckets[key])
        stats["category"] = cat
        stats["tool"] = tool_name
        by_tool[key] = stats

    return {
        "generated_at": _now_iso(),
        "overall": overall,
        "by_category": by_category,
        "by_tool": by_tool,
    }


def _read_json_safe(path: str) -> Any:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def collect_system_snapshot(
    data_dir: Optional[str] = None,
    workspace_runs_dir: Optional[str] = None,
) -> dict[str, Any]:
    """Collect a point-in-time health snapshot from Marvin's persisted manifests and evals."""
    if data_dir is None:
        try:
            from research_assistant import config

            data_dir = config.DATA_DIR
        except Exception:
            data_dir = "data"

    if workspace_runs_dir is None:
        workspace_runs_dir = os.path.join(os.path.dirname(os.path.abspath(data_dir)), "workspace_runs")

    # 1. Fetch & Corpus manifests (prefer active ingested_v5.json, fallback to ingested_v3.json)
    downloaded = _read_json_safe(os.path.join(data_dir, "downloaded.json"))
    failed = _read_json_safe(os.path.join(data_dir, "failed_downloads.json"))
    ingested = _read_json_safe(os.path.join(data_dir, "ingested_v5.json"))
    if ingested is None:
        ingested = _read_json_safe(os.path.join(data_dir, "ingested_v3.json"))
    extracted = _read_json_safe(os.path.join(data_dir, "extracted_citations.json"))

    dl_count = len(downloaded) if isinstance(downloaded, (dict, list)) else 0
    fail_count = len(failed) if isinstance(failed, (dict, list)) else 0
    fetch_total = dl_count + fail_count
    fetch_rate = round(dl_count / fetch_total, 4) if fetch_total > 0 else None

    ingested_count = len(ingested) if isinstance(ingested, (dict, list)) else 0
    extracted_count = len(extracted) if isinstance(extracted, (dict, list)) else 0

    # 2. Latest Auditor eval (covers retrieval + validation benchmarks)
    auditor_eval: Optional[dict[str, Any]] = None
    auditor_files = sorted(
        glob.glob(os.path.join(data_dir, "eval", "auditor", "results", "*.json"))
    )
    if auditor_files:
        raw_eval = _read_json_safe(auditor_files[-1])
        if isinstance(raw_eval, dict):
            tei_list = raw_eval.get("corpus_tei_telemetry") or []
            total_tei_claims = sum(int(t.get("total_claims", 0)) for t in tei_list if isinstance(t, dict))
            total_tei_resolved = sum(int(t.get("resolved", 0)) for t in tei_list if isinstance(t, dict))
            auditor_eval = {
                "file": os.path.basename(auditor_files[-1]),
                "generated": raw_eval.get("generated", ""),
                "metrics": raw_eval.get("metrics") or {},
                "held_out_cases": (raw_eval.get("evalset_health") or {}).get("held_out_cases"),
                "tei_claims_total": total_tei_claims,
                "tei_claims_resolved": total_tei_resolved,
                "tei_resolution_rate": (
                    round(total_tei_resolved / total_tei_claims, 4)
                    if total_tei_claims > 0
                    else None
                ),
            }

    # 3. Latest RAG eval scorecard (open-corpus, intra-doc, judge, synthesis, chat)
    rag_eval: Optional[dict[str, Any]] = None
    rag_files = sorted(
        glob.glob(os.path.join(data_dir, "eval", "rag", "results", "*-rag-eval.json"))
    )
    if rag_files:
        raw_rag = _read_json_safe(rag_files[-1])
        if isinstance(raw_rag, dict):
            r_corpus = raw_rag.get("corpus") or {}
            doc_suite = (raw_rag.get("expanded_open_corpus_document_retrieval") or {}).get("raw_query") or (
                raw_rag.get("open_corpus_document_retrieval") or {}
            ).get("raw_query") or {}
            doc_hyb = doc_suite.get("hybrid") or doc_suite.get("fts") or {}
            intra_deliv = (
                ((raw_rag.get("passage_context_retrieval") or {}).get("intra_document") or {}).get("delivered_context")
                or {}
            )
            intra_hyb = intra_deliv.get("hybrid") or intra_deliv.get("fts") or {}
            intra_rerank = intra_deliv.get("hybrid_rerank") or intra_deliv.get("fts_rerank") or {}
            live_j = raw_rag.get("live_judge_held_out") or {}
            live_v = raw_rag.get("live_verifier_held_out") or {}
            syn_ev = raw_rag.get("synthesis_rag_evaluation") or {}
            chat_ev = raw_rag.get("multiturn_chat_rag_evaluation") or {}
            rag_eval = {
                "file": os.path.basename(rag_files[-1]),
                "generated": raw_rag.get("generated", ""),
                "table": r_corpus.get("table", ""),
                "embedder": r_corpus.get("embedder", ""),
                "total_chunks": r_corpus.get("total_chunks", 0),
                "unique_documents": r_corpus.get("unique_documents", 0),
                "doc_mrr": doc_hyb.get("mrr"),
                "doc_recall10": ((doc_hyb.get("at_k") or {}).get("10") or {}).get("recall"),
                "intra_mrr": intra_hyb.get("mrr"),
                "intra_hit5": ((intra_hyb.get("at_k") or {}).get("5") or {}).get("hit_rate"),
                "intra_rerank_mrr": intra_rerank.get("mrr"),
                "intra_rerank_hit5": ((intra_rerank.get("at_k") or {}).get("5") or {}).get("hit_rate"),
                "judge_strict_acc": live_j.get("strict_acc"),
                "judge_lenient_acc": live_j.get("lenient_acc"),
                "verifier_strict_acc": live_v.get("strict_acc"),
                "synthesis_faithful_rate": ((syn_ev.get("claim_faithfulness") or {}).get("faithful_rate")),
                "synthesis_key_validity": syn_ev.get("key_validity_rate"),
                "chat_faithful_rate": ((chat_ev.get("claim_faithfulness") or {}).get("faithful_rate")),
                "chat_condense_recovery": chat_ev.get("condensation_entity_recovery_rate"),
            }

    # 4. Task planner runs
    task_runs = 0
    total_planned_tasks = 0
    task_statuses: dict[str, int] = {}
    if workspace_runs_dir and os.path.isdir(workspace_runs_dir):
        for plan_path in sorted(glob.glob(os.path.join(workspace_runs_dir, "*", "plan.json"))):
            plan = _read_json_safe(plan_path)
            if isinstance(plan, dict):
                task_runs += 1
                tasks = plan.get("tasks") or []
                task_items = list(tasks.values()) if isinstance(tasks, dict) else (tasks if isinstance(tasks, list) else [])
                total_planned_tasks += len(task_items)
                for t in task_items:
                    if isinstance(t, dict):
                        st = str(t.get("status") or "planned")
                        task_statuses[st] = task_statuses.get(st, 0) + 1

    return {
        "fetch": {
            "downloaded": dl_count,
            "failed": fail_count,
            "success_rate": fetch_rate,
        },
        "corpus": {
            "ingested_docs": ingested_count,
            "extracted_citations": extracted_count,
        },
        "auditor_eval": auditor_eval,
        "rag_eval": rag_eval,
        "task_planner": {
            "runs": task_runs,
            "total_tasks": total_planned_tasks,
            "statuses": task_statuses,
        },
    }


def format_metrics_report(
    summary: dict[str, Any],
    snapshot: Optional[dict[str, Any]] = None,
) -> str:
    """Format a compact, human-readable performance report for terminal output."""
    lines: list[str] = []
    ov = summary.get("overall") or {}
    lines.append("=== Marvin Tool Performance Metrics ===")
    lines.append(
        f"Live calls: {ov.get('calls', 0)} | "
        f"Success: {ov.get('success_rate', 0.0) * 100:.1f}% | "
        f"Avg: {ov.get('avg_ms', 0.0):.1f} ms | "
        f"P50: {ov.get('p50_ms', 0.0):.1f} ms | "
        f"P95: {ov.get('p95_ms', 0.0):.1f} ms"
    )

    by_cat = summary.get("by_category") or {}
    if by_cat:
        lines.append("")
        lines.append("By Category:")
        lines.append(
            f"  {'Category':<14} {'Calls':>6} {'Success':>8} {'Avg ms':>9} {'P50 ms':>9} {'P95 ms':>9}  Details"
        )
        for cat, st in by_cat.items():
            q = st.get("quality") or {}
            details_parts = []
            if "avg_hits" in q:
                details_parts.append(
                    f"avg_hits={q['avg_hits']} empty={q.get('empty_hit_rate', 0)*100:.0f}%"
                )
            if "verdicts" in q:
                v_str = ", ".join(f"{k}:{v}" for k, v in sorted(q["verdicts"].items()))
                details_parts.append(f"verdicts=[{v_str}]")
            if "total_papers" in q or "total_chunks" in q:
                details_parts.append(
                    f"papers={q.get('total_papers', 0)} chunks={q.get('total_chunks', 0)}"
                )
            if "models" in q:
                m_str = ", ".join(f"{k}:{v}" for k, v in sorted(q["models"].items()))
                details_parts.append(f"models=[{m_str}]")
            lines.append(
                f"  {cat:<14} {st['calls']:>6} {st['success_rate']*100:>7.1f}% "
                f"{st['avg_ms']:>9.1f} {st['p50_ms']:>9.1f} {st['p95_ms']:>9.1f}  "
                f"{' | '.join(details_parts)}"
            )

    by_tool = summary.get("by_tool") or {}
    if by_tool:
        lines.append("")
        lines.append("By Tool:")
        lines.append(
            f"  {'Tool':<32} {'Calls':>6} {'Success':>8} {'Avg ms':>9} {'P95 ms':>9}"
        )
        for key, st in by_tool.items():
            lines.append(
                f"  {key:<32} {st['calls']:>6} {st['success_rate']*100:>7.1f}% "
                f"{st['avg_ms']:>9.1f} {st['p95_ms']:>9.1f}"
            )

    if snapshot:
        lines.append("")
        lines.append("=== Pipeline & Eval Health Snapshot ===")
        fetch = snapshot.get("fetch") or {}
        f_rate = fetch.get("success_rate")
        f_rate_str = f"{f_rate * 100:.1f}%" if f_rate is not None else "n/a"
        corpus = snapshot.get("corpus") or {}
        lines.append(
            f"Fetch: {fetch.get('downloaded', 0)} downloaded, "
            f"{fetch.get('failed', 0)} failed (success rate: {f_rate_str})"
        )
        lines.append(
            f"Corpus: {corpus.get('ingested_docs', 0)} ingested docs, "
            f"{corpus.get('extracted_citations', 0)} extracted citations"
        )
        ae = snapshot.get("auditor_eval")
        if ae:
            lines.append(f"Latest Auditor Eval ({ae.get('file', '')}):")
            for k, v in (ae.get("metrics") or {}).items():
                if isinstance(v, (int, float)):
                    lines.append(f"  - {k}: {v * 100:.1f}%")
            if ae.get("tei_resolution_rate") is not None:
                lines.append(
                    f"  - corpus_tei_resolution: {ae['tei_claims_resolved']}/{ae['tei_claims_total']} "
                    f"({ae['tei_resolution_rate'] * 100:.1f}%)"
                )
        re_snap = snapshot.get("rag_eval")
        if re_snap:
            lines.append(
                f"Latest RAG Eval ({re_snap.get('file', '')}, table={re_snap.get('table', '')}):"
            )
            if re_snap.get("intra_hit5") is not None:
                lines.append(f"  - intra_doc_delivered_hit@5: {re_snap['intra_hit5'] * 100:.1f}%")
            if re_snap.get("doc_recall10") is not None:
                lines.append(f"  - open_corpus_doc_recall@10: {re_snap['doc_recall10'] * 100:.1f}%")
            if re_snap.get("judge_strict_acc") is not None:
                lines.append(f"  - held_out_judge_strict_acc: {re_snap['judge_strict_acc'] * 100:.1f}%")
            if re_snap.get("synthesis_faithful_rate") is not None:
                lines.append(f"  - synthesis_claim_faithfulness: {re_snap['synthesis_faithful_rate'] * 100:.1f}%")
            if re_snap.get("chat_faithful_rate") is not None:
                lines.append(f"  - chat_claim_faithfulness: {re_snap['chat_faithful_rate'] * 100:.1f}%")
        tp = snapshot.get("task_planner") or {}
        if tp.get("runs"):
            lines.append(
                f"Task Planner: {tp['runs']} run(s), {tp['total_tasks']} planned task(s)"
            )

    return "\n".join(lines)
