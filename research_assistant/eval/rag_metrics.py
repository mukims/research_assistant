"""Traditional Information Retrieval (IR) and end-to-end RAG evaluation metrics.

Pure standard-library scoring helpers for evaluating Marvin's RAG architecture
across:
  1. Open-corpus document retrieval & two-stage LLM gating
  2. Intra-document & whole-corpus passage/context retrieval (including multimodal slices)
  3. Citation Auditor / Verifier RAG Triad grounding & stratified v3/v5 history
  4. Generative Literature Synthesis ([P#] citation hygiene & cross-model faithfulness)
  5. Multi-Turn Research Chat ([S#] condensation recovery, focus retention & faithfulness)
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import random
import re
import statistics as st
from typing import Any, Callable, Iterable, Sequence


DEFAULT_KS: tuple[int, ...] = (1, 3, 5, 10, 20)
V5_CUTOFF_ISO: str = "2026-12-11T04:21:00"

DECISIVE_JUDGEMENTS: frozenset[str] = frozenset({
    "Supports",
    "Partially supports",
    "Contradicts",
})
FAITHFUL_JUDGEMENTS: frozenset[str] = frozenset({
    "Supports",
    "Partially supports",
})
PRIMARY_BODY_SECTIONS: frozenset[str] = frozenset({
    "results",
    "methods",
    "discussion",
    "experimental",
    "methodology",
    "analysis",
})
FRAMING_ONLY_SECTIONS: frozenset[str] = frozenset({
    "abstract",
    "introduction",
    "background",
    "related_work",
    "overview",
})
ARTIFACT_SECTIONS: frozenset[str] = frozenset({
    "caption",
    "table",
    "formula",
    "footnote",
})

_SUGGESTION_TAIL_RE = re.compile(
    r"(?:^|\n)###?\s*(?:💡\s*)?(?:Suggested\s+Next\s+Questions|Next\s+Research\s+Directions|Follow-up\s+Questions|Brainstorming\s+Vectors)\b.*",
    re.DOTALL | re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[\(\"])|\n+")


def dedupe_ranked(items: Iterable[Any]) -> list[Any]:
    """Preserve first-appearance rank order while removing duplicates (e.g. chunks -> unique docs)."""
    seen: set[Any] = set()
    out: list[Any] = []
    for item in items:
        if item is None or item == "" or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def hit_rate_at_k(ranked: Sequence[Any], gold: set[Any], k: int) -> float:
    if k <= 0 or not gold:
        return 0.0
    top = ranked[:k]
    return 1.0 if any(x in gold for x in top) else 0.0


def recall_at_k(ranked: Sequence[Any], gold: set[Any], k: int) -> float:
    if k <= 0 or not gold:
        return 0.0
    hits = len(set(ranked[:k]) & gold)
    return hits / len(gold)


def precision_at_k(ranked: Sequence[Any], gold: set[Any], k: int) -> float:
    if k <= 0:
        return 0.0
    unique_top = dedupe_ranked(ranked)[:k]
    hits = sum(1 for x in unique_top if x in gold)
    return hits / k


def f1_at_k(ranked: Sequence[Any], gold: set[Any], k: int) -> float:
    p = precision_at_k(ranked, gold, k)
    r = recall_at_k(ranked, gold, k)
    if (p + r) == 0.0:
        return 0.0
    return (2.0 * p * r) / (p + r)


def reciprocal_rank(ranked: Sequence[Any], gold: set[Any], k: int | None = None) -> float:
    if not gold:
        return 0.0
    unique_ranked = dedupe_ranked(ranked)
    window = unique_ranked if k is None else unique_ranked[: max(0, k)]
    for idx, item in enumerate(window, start=1):
        if item in gold:
            return 1.0 / idx
    return 0.0


def average_precision_at_k(ranked: Sequence[Any], gold: set[Any], k: int) -> float:
    if k <= 0 or not gold:
        return 0.0
    unique_top = dedupe_ranked(ranked)[:k]
    hits = 0
    acc = 0.0
    for idx, item in enumerate(unique_top, start=1):
        if item in gold:
            hits += 1
            acc += hits / idx
    denom = min(len(gold), k)
    return acc / denom if denom > 0 else 0.0


def ndcg_at_k(ranked: Sequence[Any], relevance: dict[Any, float] | set[Any], k: int) -> float:
    """Normalized Discounted Cumulative Gain at cutoff *k* (supports binary sets or graded dicts)."""
    if k <= 0 or not relevance:
        return 0.0
    if isinstance(relevance, set):
        rel_map: dict[Any, float] = {item: 1.0 for item in relevance}
    else:
        rel_map = {item: float(val) for item, val in relevance.items() if float(val) > 0.0}
    if not rel_map:
        return 0.0

    unique_top = dedupe_ranked(ranked)[:k]
    dcg = 0.0
    for idx, item in enumerate(unique_top, start=1):
        rel = rel_map.get(item, 0.0)
        if rel > 0.0:
            dcg += (math.pow(2.0, rel) - 1.0) / math.log2(idx + 1.0)

    ideal_gains = sorted(rel_map.values(), reverse=True)[:k]
    idcg = sum(
        (math.pow(2.0, rel) - 1.0) / math.log2(idx + 1.0)
        for idx, rel in enumerate(ideal_gains, start=1)
    )
    return (dcg / idcg) if idcg > 0.0 else 0.0


def score_single_query(
    ranked: Sequence[Any],
    gold: set[Any],
    ks: Sequence[int] = DEFAULT_KS,
    graded_relevance: dict[Any, float] | None = None,
) -> dict[str, Any]:
    """Compute traditional IR metrics for a single query."""
    unique_ranked = dedupe_ranked(ranked)
    rel_target: dict[Any, float] | set[Any] = graded_relevance if graded_relevance else gold
    out: dict[str, Any] = {
        "mrr": reciprocal_rank(unique_ranked, gold, k=None),
        "n_gold": len(gold),
        "n_retrieved": len(unique_ranked),
        "first_hit_rank": None,
    }
    for idx, item in enumerate(unique_ranked, start=1):
        if item in gold:
            out["first_hit_rank"] = idx
            break

    by_k: dict[str, dict[str, float]] = {}
    for k in ks:
        by_k[str(k)] = {
            "hit_rate": hit_rate_at_k(unique_ranked, gold, k),
            "recall": recall_at_k(unique_ranked, gold, k),
            "precision": precision_at_k(unique_ranked, gold, k),
            "f1": f1_at_k(unique_ranked, gold, k),
            "mrr": reciprocal_rank(unique_ranked, gold, k=k),
            "map": average_precision_at_k(unique_ranked, gold, k),
            "ndcg": ndcg_at_k(unique_ranked, rel_target, k),
        }
    out["at_k"] = by_k
    return out


def bootstrap_ci(
    values: Sequence[float | None],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float | None]:
    """Bootstrap mean and (1 - alpha) confidence interval for a metric sample."""
    vals = [float(v) for v in values if v is not None]
    n = len(vals)
    if n == 0:
        return {"mean": None, "ci_low": None, "ci_high": None}
    mean_val = sum(vals) / n
    if n == 1 or n_boot <= 0:
        return {"mean": mean_val, "ci_low": mean_val, "ci_high": mean_val}

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += vals[rng.randrange(n)]
        means.append(sample_sum / n)
    means.sort()
    lo_idx = max(0, min(n_boot - 1, int((alpha / 2.0) * n_boot)))
    hi_idx = max(0, min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot) - 1))
    return {
        "mean": mean_val,
        "ci_low": means[lo_idx],
        "ci_high": means[hi_idx],
    }


def _percentile(sorted_vals: Sequence[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_latencies(latencies_ms: Sequence[float | None]) -> dict[str, float | None]:
    vals = sorted(float(x) for x in latencies_ms if x is not None and x >= 0.0)
    if not vals:
        return {"n": 0, "mean_ms": None, "p50_ms": None, "p90_ms": None, "p95_ms": None}
    return {
        "n": len(vals),
        "mean_ms": round(sum(vals) / len(vals), 2),
        "p50_ms": round(st.median(vals), 2),
        "p90_ms": round(_percentile(vals, 90.0) or 0.0, 2),
        "p95_ms": round(_percentile(vals, 95.0) or 0.0, 2),
    }


def _safe_mean(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return (sum(clean) / len(clean)) if clean else None


def aggregate_query_scores(
    records: Sequence[dict[str, Any]],
    ks: Sequence[int] = DEFAULT_KS,
    slice_extractors: dict[str, Callable[[dict[str, Any]], Iterable[str]]] | None = None,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Aggregate per-query IR metric dicts into mean metrics, 95% CIs, latency stats, and slices."""
    valid = [r for r in records if not r.get("error") and "metrics" in r]
    n = len(valid)
    mrr_vals = [float(r["metrics"]["mrr"]) for r in valid]

    at_k_summary: dict[str, dict[str, float | None]] = {}
    ci_95: dict[str, dict[str, float | None]] = {
        "mrr": bootstrap_ci(mrr_vals, n_boot=n_boot),
    }

    metric_names = ("hit_rate", "recall", "precision", "f1", "mrr", "map", "ndcg")
    for k in ks:
        sk = str(k)
        at_k_summary[sk] = {}
        for m_name in metric_names:
            series = [float(r["metrics"]["at_k"][sk][m_name]) for r in valid if sk in r["metrics"]["at_k"]]
            at_k_summary[sk][m_name] = (sum(series) / len(series)) if series else None
            if k in (1, 5, 10) and m_name in ("hit_rate", "recall", "ndcg", "mrr"):
                ci_key = f"{m_name}@{k}"
                ci_95[ci_key] = bootstrap_ci(series, n_boot=n_boot)

    latencies = [float(r["latency_ms"]) for r in valid if r.get("latency_ms") is not None]

    slices: dict[str, dict[str, Any]] = {}
    if slice_extractors:
        for slice_name, fn in slice_extractors.items():
            grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in valid:
                for label in fn(r):
                    if label:
                        grouped[str(label)].append(r)
            slices[slice_name] = {}
            for label, grp in sorted(grouped.items()):
                grp_mrr = sum(float(x["metrics"]["mrr"]) for x in grp) / len(grp)
                k5 = "5" if "5" in at_k_summary else str(ks[0])
                k10 = "10" if "10" in at_k_summary else k5
                slices[slice_name][label] = {
                    "n": len(grp),
                    "mrr": grp_mrr,
                    f"hit_rate@{k5}": sum(float(x["metrics"]["at_k"][k5]["hit_rate"]) for x in grp) / len(grp),
                    f"recall@{k5}": sum(float(x["metrics"]["at_k"][k5]["recall"]) for x in grp) / len(grp),
                    f"ndcg@{k5}": sum(float(x["metrics"]["at_k"][k5]["ndcg"]) for x in grp) / len(grp),
                    f"recall@{k10}": sum(float(x["metrics"]["at_k"][k10]["recall"]) for x in grp) / len(grp),
                }

    return {
        "n_queries": n,
        "n_errors": sum(1 for r in records if r.get("error")),
        "mrr": (sum(mrr_vals) / n) if n else None,
        "at_k": at_k_summary,
        "ci_95": ci_95,
        "latency": summarize_latencies(latencies),
        "slices": slices,
    }


def summarize_audit_rag_triad(audits: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute end-to-end RAG grounding, context sufficiency, and faithfulness metrics
    across saved or live Citation Auditor payloads."""
    n_audits = 0
    total_claims = 0
    evidential_downloaded = 0
    full_text_downloaded = 0
    abstract_only_downloaded = 0
    context_retrieved = 0
    body_section_hits = 0
    full_text_body_hits = 0
    artifact_section_hits = 0
    full_text_artifact_hits = 0
    intro_only_hits = 0
    full_text_intro_only_hits = 0
    judged = 0
    decisive_verdicts = 0
    full_text_judged = 0
    full_text_decisive = 0
    abstract_only_judged = 0
    abstract_only_decisive = 0
    spans_emitted = 0
    spans_verified = 0
    decisive_with_verified_span = 0
    secondhand_cite_leaks = 0
    rubric_clean = 0
    verdict_counts: Counter[str] = Counter()
    reliability_counts: Counter[str] = Counter()
    models_seen: Counter[str] = Counter()

    _SKIPPED_OUTCOMES = frozenset({
        "not_a_claim",
        "not_attempted",
        "malformed_claim",
        "not_downloaded",
        "deferred_paywalled",
        "unresolved_ref",
        "cap_exceeded",
        "cluster_skipped",
    })

    for aud in audits:
        results = aud.get("results") or []
        if not results:
            continue
        n_audits += 1
        model_name = str(aud.get("model") or "unknown")
        models_seen[model_name] += 1

        for item in results:
            total_claims += 1
            outcome = item.get("outcome")
            is_abs_only = str(item.get("evidence_tier") or "").strip().lower() == "abstract_only"
            if item.get("downloaded") and outcome not in _SKIPPED_OUTCOMES:
                evidential_downloaded += 1
                if is_abs_only:
                    abstract_only_downloaded += 1
                else:
                    full_text_downloaded += 1
                hits_n = int(item.get("evidence_hits") or 0)
                if hits_n > 0 or bool(item.get("evidence")):
                    context_retrieved += 1
                secs = [str(s).strip().lower() for s in (item.get("evidence_sections") or []) if s]
                if any(s in PRIMARY_BODY_SECTIONS for s in secs):
                    body_section_hits += 1
                    if not is_abs_only:
                        full_text_body_hits += 1
                if any(s in ARTIFACT_SECTIONS for s in secs):
                    artifact_section_hits += 1
                    if not is_abs_only:
                        full_text_artifact_hits += 1
                if secs and all(s in FRAMING_ONLY_SECTIONS for s in secs):
                    intro_only_hits += 1
                    if not is_abs_only:
                        full_text_intro_only_hits += 1

            if outcome == "judged" and item.get("judgement"):
                judged += 1
                if is_abs_only:
                    abstract_only_judged += 1
                else:
                    full_text_judged += 1
                verdict = str(item["judgement"])
                verdict_counts[verdict] += 1
                rel = str(item.get("reliability") or "UNRESOLVED").upper()
                reliability_counts[rel] += 1

                is_decisive = verdict in DECISIVE_JUDGEMENTS
                if is_decisive or verdict == "Does not support":
                    decisive_verdicts += 1
                    if is_abs_only:
                        abstract_only_decisive += 1
                    else:
                        full_text_decisive += 1

                span = str(item.get("supporting_span") or "").strip()
                sv = item.get("span_verified")
                if span:
                    spans_emitted += 1
                    if sv is True:
                        spans_verified += 1
                if is_decisive and sv is True:
                    decisive_with_verified_span += 1

                if item.get("span_cites_others") is True:
                    secondhand_cite_leaks += 1

                violations = item.get("rubric_violations") or []
                mismatch = bool(item.get("rubric_mismatch"))
                if not violations and not mismatch:
                    rubric_clean += 1

    def _rate(num: int, den: int) -> float | None:
        return (num / den) if den > 0 else None

    decisive_support_or_contra = sum(verdict_counts[v] for v in DECISIVE_JUDGEMENTS)
    return {
        "n_audits": n_audits,
        "models": dict(models_seen),
        "total_extracted_citations": total_claims,
        "evidential_downloaded": evidential_downloaded,
        "full_text_downloaded": full_text_downloaded,
        "abstract_only_downloaded": abstract_only_downloaded,
        "judged": judged,
        "full_text_judged": full_text_judged,
        "abstract_only_judged": abstract_only_judged,
        "context_retrieval_coverage": _rate(context_retrieved, evidential_downloaded),
        "body_section_grounding_rate": _rate(body_section_hits, evidential_downloaded),
        "full_text_body_grounding_rate": _rate(full_text_body_hits, full_text_downloaded),
        "artifact_grounding_rate": _rate(artifact_section_hits, evidential_downloaded),
        "full_text_artifact_grounding_rate": _rate(full_text_artifact_hits, full_text_downloaded),
        "intro_only_retrieval_rate": _rate(intro_only_hits, evidential_downloaded),
        "full_text_intro_only_rate": _rate(full_text_intro_only_hits, full_text_downloaded),
        "context_sufficiency_rate": _rate(decisive_verdicts, judged),
        "full_text_context_sufficiency_rate": _rate(full_text_decisive, full_text_judged),
        "abstract_only_context_sufficiency_rate": _rate(abstract_only_decisive, abstract_only_judged),
        "inconclusive_rate": _rate(verdict_counts.get("Unclear / insufficient evidence", 0), judged),
        "verbatim_quote_faithfulness": _rate(spans_verified, spans_emitted),
        "decisive_claim_verified_quote_rate": _rate(decisive_with_verified_span, decisive_support_or_contra),
        "secondhand_citation_leak_rate": _rate(secondhand_cite_leaks, judged),
        "rubric_compliance_rate": _rate(rubric_clean, judged),
        "verdicts": dict(verdict_counts),
        "reliability": dict(reliability_counts),
    }


def summarize_stratified_audits(
    audits: Sequence[dict[str, Any]],
    v5_cutoff: str = V5_CUTOFF_ISO,
) -> dict[str, dict[str, Any]]:
    """Stratify saved manuscript audits by index generation (v3 vs v5) and production model."""
    v3_all: list[dict[str, Any]] = []
    v5_all: list[dict[str, Any]] = []
    v3_prod_llm: list[dict[str, Any]] = []
    v5_prod_llm: list[dict[str, Any]] = []

    for aud in audits:
        if not (aud.get("results") or []):
            continue
        gen = str(aud.get("generated") or "")
        mod_low = str(aud.get("model") or "").lower()
        is_prod_26b = "26b" in mod_low or "maas" in mod_low
        if gen >= v5_cutoff:
            v5_all.append(aud)
            if is_prod_26b:
                v5_prod_llm.append(aud)
        elif gen >= "2026-11-03":
            v3_all.append(aud)
            if is_prod_26b:
                v3_prod_llm.append(aud)

    out: dict[str, dict[str, Any]] = {}
    for label, grp in (
        ("index_v5_all", v5_all),
        ("index_v3_all", v3_all),
        ("index_v5_production_26b", v5_prod_llm),
        ("index_v3_production_26b", v3_prod_llm),
    ):
        if grp:
            out[label] = summarize_audit_rag_triad(grp)
    return out


# ─── Generative RAG Claim Extraction & Faithfulness Scoring ──────────────────


def extract_keyed_claim_sentences(
    answer_text: str,
    key_prefix: str = "P",
    valid_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Decompose a cited Synthesis ([P#]) or Research Chat ([S#]) answer into
    attributable factual sentences and cited key lists."""
    pfx = re.escape(key_prefix)
    key_group_re = re.compile(rf"\[({pfx}\d+(?:\s*,\s*{pfx}\d+)*)\]")

    cleaned_body = _SUGGESTION_TAIL_RE.sub("", answer_text or "").strip()
    used_ordered: list[str] = []
    for m in key_group_re.finditer(cleaned_body):
        for k in re.split(r"\s*,\s*", m.group(1)):
            k_clean = k.strip()
            if k_clean and k_clean not in used_ordered:
                used_ordered.append(k_clean)

    raw_segments = _SENTENCE_SPLIT_RE.split(cleaned_body)
    factual_sentences: list[str] = []
    claims: list[dict[str, Any]] = []

    for seg in raw_segments:
        s = seg.strip().lstrip("-*•").strip()
        if not s or s.startswith("#"):
            continue
        # Strip leading markdown bold label bullet prefixes if short heading-only
        alpha_words = re.findall(r"[A-Za-z]{2,}", s)
        if len(alpha_words) < 3:
            continue
        if s.endswith("?"):
            continue

        factual_sentences.append(s)
        sent_keys: list[str] = []
        for m in key_group_re.finditer(s):
            for k in re.split(r"\s*,\s*", m.group(1)):
                kc = k.strip()
                if kc and kc not in sent_keys:
                    sent_keys.append(kc)
        if not sent_keys:
            continue

        claim_prose = key_group_re.sub("", s)
        claim_prose = re.sub(r"\s+([.,;:!?])", r"\1", claim_prose)
        claim_prose = " ".join(claim_prose.split()).strip()
        if len(re.findall(r"[A-Za-z]{2,}", claim_prose)) < 3:
            continue

        valid_sent_keys = [k for k in sent_keys if valid_keys is None or k in valid_keys]
        invalid_sent_keys = [k for k in sent_keys if valid_keys is not None and k not in valid_keys]
        claims.append({
            "claim": claim_prose,
            "raw_sentence": s,
            "keys": valid_sent_keys,
            "all_keys": sent_keys,
            "invalid_keys": invalid_sent_keys,
        })

    valid_used = [k for k in used_ordered if valid_keys is None or k in valid_keys]
    invalid_used = [k for k in used_ordered if valid_keys is not None and k not in valid_keys]
    total_used = len(used_ordered)
    key_validity = (len(valid_used) / total_used) if total_used > 0 else 1.0

    return {
        "total_factual_sentences": len(factual_sentences),
        "attributed_sentences": len(claims),
        "attribution_density": (len(claims) / len(factual_sentences)) if factual_sentences else 0.0,
        "used_keys": used_ordered,
        "valid_used_keys": valid_used,
        "invalid_used_keys": invalid_used,
        "key_validity_rate": key_validity,
        "claims": claims,
    }


def aggregate_claim_faithfulness(claim_verdicts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize cross-model Rubric V1.6 verdicts across decomposed answer claims."""
    valid = [v for v in claim_verdicts if not v.get("error") and v.get("judgement")]
    errors = sum(1 for v in claim_verdicts if v.get("error"))
    n = len(valid)
    counts: Counter[str] = Counter(str(v["judgement"]) for v in valid)

    def _rate(num: int) -> float | None:
        return (num / n) if n > 0 else None

    faithful = sum(1 for v in valid if v["judgement"] in FAITHFUL_JUDGEMENTS)
    strict_sup = counts.get("Supports", 0)
    span_ver = sum(1 for v in valid if v.get("span_verified") is True)
    faithful_ver = sum(
        1 for v in valid if v["judgement"] in FAITHFUL_JUDGEMENTS and v.get("span_verified") is True
    )
    return {
        "n_claims_audited": n,
        "n_errors": errors,
        "faithful_rate": _rate(faithful),
        "strict_supports_rate": _rate(strict_sup),
        "verified_span_rate": _rate(span_ver),
        "faithful_verified_span_rate": _rate(faithful_ver),
        "unsupported_rate": _rate(counts.get("Does not support", 0)),
        "contradicted_rate": _rate(counts.get("Contradicts", 0)),
        "unclear_rate": _rate(counts.get("Unclear / insufficient evidence", 0)),
        "verdicts": dict(counts),
    }


def aggregate_synthesis_scores(
    records: Sequence[dict[str, Any]],
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Aggregate Literature Synthesis (`research_answer`) RAG evaluation records."""
    valid = [r for r in records if not r.get("error")]
    n = len(valid)

    shortlist_hits = [float(r["shortlist_target_hit"]) for r in valid]
    shortlist_recs = [float(r["shortlist_target_recall"]) for r in valid]
    gate_hits = [float(r["post_gate_target_hit"]) for r in valid]
    gate_recs = [float(r["post_gate_target_recall"]) for r in valid]
    gate_survival = [float(r["gate_target_survival"]) for r in valid if r.get("gate_target_survival") is not None]
    gate_keep = [float(r["gate_keep_ratio"]) for r in valid if r.get("gate_keep_ratio") is not None]
    cited_hits = [float(r["cited_target_hit"]) for r in valid]
    cited_recs = [float(r["cited_target_recall"]) for r in valid]

    key_valid = [float(r["key_validity_rate"]) for r in valid]
    zero_halluc = [1.0 if int(r.get("unverified_key_count", 0)) == 0 else 0.0 for r in valid]
    irrel_leak = [1.0 if int(r.get("irrelevant_cited_count", 0)) > 0 else 0.0 for r in valid]
    attr_dens = [float(r["attribution_density"]) for r in valid]
    n_cited = [float(r.get("n_papers_cited", 0)) for r in valid]

    all_claim_verdicts: list[dict[str, Any]] = []
    case_faith_rates: list[float] = []
    for r in valid:
        cvs = r.get("claim_verdicts") or []
        all_claim_verdicts.extend(cvs)
        c_agg = aggregate_claim_faithfulness(cvs)
        if c_agg["faithful_rate"] is not None:
            case_faith_rates.append(float(c_agg["faithful_rate"]))

    claim_faith = aggregate_claim_faithfulness(all_claim_verdicts)

    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid:
        dom = str((r.get("case") or {}).get("domain") or "unknown")
        by_dom[dom].append(r)
    dom_summary: dict[str, Any] = {}
    for dom, grp in sorted(by_dom.items()):
        grp_cvs = [cv for x in grp for cv in (x.get("claim_verdicts") or [])]
        dom_summary[dom] = {
            "n": len(grp),
            "shortlist_target_hit_rate": _safe_mean([x["shortlist_target_hit"] for x in grp]),
            "post_gate_target_hit_rate": _safe_mean([x["post_gate_target_hit"] for x in grp]),
            "cited_target_hit_rate": _safe_mean([x["cited_target_hit"] for x in grp]),
            "key_validity_rate": _safe_mean([x["key_validity_rate"] for x in grp]),
            "faithful_rate": aggregate_claim_faithfulness(grp_cvs)["faithful_rate"],
        }

    return {
        "n_cases": n,
        "n_errors": sum(1 for r in records if r.get("error")),
        "shortlist_target_hit_rate": _safe_mean(shortlist_hits),
        "shortlist_target_recall": _safe_mean(shortlist_recs),
        "post_gate_target_hit_rate": _safe_mean(gate_hits),
        "post_gate_target_recall": _safe_mean(gate_recs),
        "gate_target_survival_rate": _safe_mean(gate_survival),
        "gate_keep_ratio": _safe_mean(gate_keep),
        "cited_target_hit_rate": _safe_mean(cited_hits),
        "cited_target_recall": _safe_mean(cited_recs),
        "key_validity_rate": _safe_mean(key_valid),
        "zero_hallucinated_key_rate": _safe_mean(zero_halluc),
        "irrelevant_cited_leak_rate": _safe_mean(irrel_leak),
        "mean_attribution_density": _safe_mean(attr_dens),
        "mean_papers_cited": _safe_mean(n_cited),
        "claim_faithfulness": claim_faith,
        "ci_95": {
            "shortlist_target_hit_rate": bootstrap_ci(shortlist_hits, n_boot=n_boot),
            "post_gate_target_hit_rate": bootstrap_ci(gate_hits, n_boot=n_boot),
            "cited_target_hit_rate": bootstrap_ci(cited_hits, n_boot=n_boot),
            "case_faithful_rate": bootstrap_ci(case_faith_rates, n_boot=n_boot),
        },
        "timings_ms": {
            "gate": summarize_latencies([r.get("gate_ms") for r in valid]),
            "map": summarize_latencies([r.get("map_ms") for r in valid]),
            "reduce": summarize_latencies([r.get("reduce_ms") for r in valid]),
            "total": summarize_latencies([r.get("total_ms") for r in valid]),
        },
        "by_domain": dom_summary,
    }


def aggregate_chat_scores(
    records: Sequence[dict[str, Any]],
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Aggregate 3-turn Multi-Turn Research Chat (`Agent 7`) evaluation records."""
    valid_scenarios = [r for r in records if not r.get("error") and r.get("turns")]
    turns_all = [t for r in valid_scenarios for t in (r.get("turns") or []) if not t.get("error")]
    turn_errors = sum(
        1 for r in records if r.get("error")
    ) + sum(
        1 for r in valid_scenarios for t in (r.get("turns") or []) if t.get("error")
    )

    followups = [t for t in turns_all if int(t.get("turn_index", 1)) >= 2]
    condense_rec = [
        float(t["condensation_recovered"])
        for t in followups
        if t.get("condensation_recovered") is not None
    ]
    condense_rewritten = [
        1.0 if bool(t.get("was_rewritten")) else 0.0
        for t in followups
    ]
    focus_retained = [
        float(t["focus_retained"])
        for t in followups
        if t.get("focus_retained") is not None
    ]

    t1_hits = [float(t["target_source_hit"]) for t in turns_all if int(t.get("turn_index", 1)) == 1]
    all_turn_hits = [float(t["target_source_hit"]) for t in turns_all]
    scen_recalls = [float(r["scenario_target_recall"]) for r in valid_scenarios if r.get("scenario_target_recall") is not None]

    key_valid = [float(t["key_validity_rate"]) for t in turns_all]
    zero_warn = [1.0 if int(t.get("warning_count", 0)) == 0 else 0.0 for t in turns_all]
    budget_ok = [1.0 if bool(t.get("budget_ok", True)) else 0.0 for t in turns_all]
    attr_dens = [float(t["attribution_density"]) for t in turns_all]

    all_claim_verdicts: list[dict[str, Any]] = []
    turn_faith_rates: list[float] = []
    for t in turns_all:
        cvs = t.get("claim_verdicts") or []
        all_claim_verdicts.extend(cvs)
        t_agg = aggregate_claim_faithfulness(cvs)
        if t_agg["faithful_rate"] is not None:
            turn_faith_rates.append(float(t_agg["faithful_rate"]))

    claim_faith = aggregate_claim_faithfulness(all_claim_verdicts)

    by_turn: dict[str, Any] = {}
    for tidx in sorted({int(t.get("turn_index", 1)) for t in turns_all}):
        grp = [t for t in turns_all if int(t.get("turn_index", 1)) == tidx]
        grp_cvs = [cv for x in grp for cv in (x.get("claim_verdicts") or [])]
        by_turn[f"turn_{tidx}"] = {
            "n": len(grp),
            "target_source_hit_rate": _safe_mean([x["target_source_hit"] for x in grp]),
            "condensation_recovery_rate": _safe_mean([
                x["condensation_recovered"] for x in grp if x.get("condensation_recovered") is not None
            ]),
            "focus_retention_rate": _safe_mean([
                x["focus_retained"] for x in grp if x.get("focus_retained") is not None
            ]),
            "key_validity_rate": _safe_mean([x["key_validity_rate"] for x in grp]),
            "faithful_rate": aggregate_claim_faithfulness(grp_cvs)["faithful_rate"],
            "p50_ms": summarize_latencies([x.get("latency_ms") for x in grp])["p50_ms"],
        }

    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid_scenarios:
        dom = str((r.get("case") or {}).get("domain") or "unknown")
        by_dom[dom].append(r)
    dom_summary: dict[str, Any] = {}
    for dom, grp in sorted(by_dom.items()):
        grp_turns = [t for s in grp for t in (s.get("turns") or []) if not t.get("error")]
        grp_cvs = [cv for t in grp_turns for cv in (t.get("claim_verdicts") or [])]
        dom_summary[dom] = {
            "n_scenarios": len(grp),
            "n_turns": len(grp_turns),
            "turn_target_hit_rate": _safe_mean([t["target_source_hit"] for t in grp_turns]),
            "condensation_recovery_rate": _safe_mean([
                t["condensation_recovered"] for t in grp_turns if t.get("condensation_recovered") is not None
            ]),
            "faithful_rate": aggregate_claim_faithfulness(grp_cvs)["faithful_rate"],
        }

    return {
        "n_scenarios": len(valid_scenarios),
        "n_turns": len(turns_all),
        "n_errors": turn_errors,
        "turn1_target_hit_rate": _safe_mean(t1_hits),
        "turn_target_hit_rate": _safe_mean(all_turn_hits),
        "scenario_target_recall": _safe_mean(scen_recalls),
        "condensation_entity_recovery_rate": _safe_mean(condense_rec),
        "condensation_rewritten_rate": _safe_mean(condense_rewritten),
        "followup_focus_retention_rate": _safe_mean(focus_retained),
        "key_validity_rate": _safe_mean(key_valid),
        "zero_warning_turn_rate": _safe_mean(zero_warn),
        "token_budget_compliance_rate": _safe_mean(budget_ok),
        "mean_attribution_density": _safe_mean(attr_dens),
        "claim_faithfulness": claim_faith,
        "ci_95": {
            "turn_target_hit_rate": bootstrap_ci(all_turn_hits, n_boot=n_boot),
            "condensation_entity_recovery_rate": bootstrap_ci(condense_rec, n_boot=n_boot),
            "turn_faithful_rate": bootstrap_ci(turn_faith_rates, n_boot=n_boot),
        },
        "latency": summarize_latencies([t.get("latency_ms") for t in turns_all]),
        "by_turn": by_turn,
        "by_domain": dom_summary,
    }


# ─── Markdown Formatting & Report Comparison ────────────────────────────────


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100.0:.1f}%"


def _fmt_num(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val:.3f}"


def _fmt_ci_pct(ci: dict[str, float | None] | None) -> str:
    if not ci or ci.get("mean") is None:
        return "n/a"
    lo, hi = ci.get("ci_low"), ci.get("ci_high")
    if lo is None or hi is None:
        return _fmt_pct(ci["mean"])
    return f"{ci['mean'] * 100.0:.1f}% [{lo * 100.0:.1f}%, {hi * 100.0:.1f}%]"


def render_ir_table(by_retriever: dict[str, dict[str, Any]], ks: Sequence[int] = (1, 3, 5, 10, 20)) -> str:
    """Format a Markdown comparison table across retrievers for key traditional IR cutoffs."""
    if not by_retriever:
        return "_No retrievers evaluated._"
    lines = [
        "| Retriever | n | MRR | Hit@1 | Hit@5 | Recall@5 | Precision@5 | nDCG@5 | MAP@5 | Recall@10 | nDCG@10 | P50 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, summary in by_retriever.items():
        ak = summary.get("at_k") or {}
        k1 = ak.get("1") or {}
        k5 = ak.get("5") or {}
        k10 = ak.get("10") or {}
        lat = summary.get("latency") or {}
        p50 = f"{lat['p50_ms']:.1f}" if lat.get("p50_ms") is not None else "n/a"
        lines.append(
            f"| `{name}` | {summary.get('n_queries', 0)} | {_fmt_num(summary.get('mrr'))} "
            f"| {_fmt_pct(k1.get('hit_rate'))} | {_fmt_pct(k5.get('hit_rate'))} "
            f"| {_fmt_pct(k5.get('recall'))} | {_fmt_pct(k5.get('precision'))} "
            f"| {_fmt_num(k5.get('ndcg'))} | {_fmt_num(k5.get('map'))} "
            f"| {_fmt_pct(k10.get('recall'))} | {_fmt_num(k10.get('ndcg'))} | {p50} |"
        )
    return "\n".join(lines)


def _render_triad_table(triad: dict[str, Any]) -> list[str]:
    rows = [
        "| RAG Triad / Grounding Metric | Value |",
        "|---|---:|",
        f"| Context Retrieval Coverage (`evidence_hits > 0`) | {_fmt_pct(triad.get('context_retrieval_coverage'))} |",
        f"| Primary Body-Section Grounding (`results`/`methods`/`discussion`) | {_fmt_pct(triad.get('body_section_grounding_rate'))} |",
    ]
    if triad.get("full_text_body_grounding_rate") is not None and (triad.get("abstract_only_downloaded") or 0) > 0:
        rows.append(
            f"| Full-Text Primary Body Grounding (`n = {triad.get('full_text_downloaded', 0)}`, excl. `abstract_only`) | {_fmt_pct(triad.get('full_text_body_grounding_rate'))} |"
        )
    if triad.get("artifact_grounding_rate") is not None:
        rows.append(f"| Multimodal / Artifact Grounding (`caption`/`table`/`formula`/`footnote`) | {_fmt_pct(triad.get('artifact_grounding_rate'))} |")
    if triad.get("intro_only_retrieval_rate") is not None:
        rows.append(f"| Introduction-Only Retrieval (`abstract`/`intro` only, all tiers) | {_fmt_pct(triad.get('intro_only_retrieval_rate'))} |")
    if triad.get("full_text_intro_only_rate") is not None and (triad.get("abstract_only_downloaded") or 0) > 0:
        rows.append(
            f"| Full-Text Introduction-Only Retrieval Trap (`n = {triad.get('full_text_downloaded', 0)}`, excl. paywalled `abstract_only`) | {_fmt_pct(triad.get('full_text_intro_only_rate'))} |"
        )
    rows.append(f"| Context Sufficiency Rate (Decisive Verdict vs. `Unclear`, all tiers) | {_fmt_pct(triad.get('context_sufficiency_rate'))} |")
    if triad.get("full_text_context_sufficiency_rate") is not None and (triad.get("abstract_only_judged") or 0) > 0:
        rows.append(
            f"| Full-Text Context Sufficiency Rate (`n = {triad.get('full_text_judged', 0)}`) vs. Paywalled `abstract_only` (`n = {triad.get('abstract_only_judged', 0)}`) | {_fmt_pct(triad.get('full_text_context_sufficiency_rate'))} vs. {_fmt_pct(triad.get('abstract_only_context_sufficiency_rate'))} |"
        )
    rows += [
        f"| Verbatim Quote Faithfulness (`span_verified` on emitted quotes) | {_fmt_pct(triad.get('verbatim_quote_faithfulness'))} |",
        f"| Decisive Verdict Verified-Quote Rate (`Supports`/`Partial`/`Contradicts`) | {_fmt_pct(triad.get('decisive_claim_verified_quote_rate'))} |",
        f"| Secondhand Citation Contamination (`span_cites_others`) | {_fmt_pct(triad.get('secondhand_citation_leak_rate'))} |",
        f"| Deterministic Rubric Compliance (`0` violations / mismatches) | {_fmt_pct(triad.get('rubric_compliance_rate'))} |",
    ]
    return rows


def render_rag_report(report: dict[str, Any]) -> str:
    """Render a full Markdown evaluation report from an ``evaluate_rag.py`` result payload."""
    lines: list[str] = [
        "# Marvin RAG Pipeline — Traditional & Generative Metrics Evaluation",
        "",
        f"- **Generated:** `{report.get('generated', '')}`",
    ]
    corpus = report.get("corpus") or {}
    if corpus:
        lines.append(
            f"- **Corpus Store (`{corpus.get('table', '')}`):** "
            f"`{corpus.get('total_chunks', 0):,}` chunks across `{corpus.get('unique_documents', 0):,}` papers "
            f"(summaries: `{corpus.get('summary_count', 0):,}`, embedder: `{corpus.get('embedder', 'unknown')}`)"
        )
    b_status = report.get("backend_status") or {}
    if b_status:
        emb_s = b_status.get("embedder") or {}
        llm_s = b_status.get("llm") or {}
        aud_s = b_status.get("audit_llm") or {}
        emb_label = f"live (`{emb_s.get('model', '')}`)" if emb_s.get("ok") else f"unavailable ({emb_s.get('error', 'not probed')})"
        llm_label = f"live (`{llm_s.get('model', '')}` via `{llm_s.get('backend', '')}`)" if llm_s.get("ok") else f"unavailable ({llm_s.get('error', 'not probed')})"
        lines.append(f"- **Dense Embedder Status:** {emb_label}")
        lines.append(f"- **Primary Generation/Judge LLM:** {llm_label}")
        if aud_s:
            aud_label = f"live (`{aud_s.get('model', '')}` via `{aud_s.get('backend', '')}`)" if aud_s.get("ok") else f"unavailable ({aud_s.get('error', 'not probed')})"
            lines.append(f"- **Cross-Model Faithfulness Auditor LLM:** {aud_label}")

    doc_suite = report.get("open_corpus_document_retrieval") or {}
    if doc_suite:
        lines += [
            "",
            "## 1. Open-Corpus Document Retrieval (Author-Cited Floor)",
            "",
            f"Evaluated `{doc_suite.get('n_cases', 0)}` legacy 3-seed author-cited claims "
            "(seed paper excluded from search; author citations serve as a conservative lower-bound floor).",
            "",
            "### 1A. Legacy 3-Seed Slice — Raw Claim Query",
            render_ir_table(doc_suite.get("raw_query") or {}),
        ]
        if doc_suite.get("context_query"):
            lines += [
                "",
                "### 1B. Legacy 3-Seed Slice — Paragraph-Window Contextualized Query",
                render_ir_table(doc_suite.get("context_query") or {}),
            ]
        exp_doc = report.get("expanded_open_corpus_document_retrieval") or {}
        if exp_doc and exp_doc.get("n_cases"):
            lines += [
                "",
                f"### 1C. Combined Multi-Domain Open-Corpus Suite (`n = {exp_doc['n_cases']}` across Physics, Materials & AI/ML)",
                render_ir_table(exp_doc.get("raw_query") or {}),
            ]

    passage_suite = report.get("passage_context_retrieval") or {}
    if passage_suite:
        lines += [
            "",
            "## 2. Passage / Chunk Context Retrieval & Context-Delivery Ablations",
            "",
            f"Evaluated `{passage_suite.get('n_cases', 0)}` human-verified decisive claim-evidence pairs (`human.jsonl`) "
            "mapped to exact ground-truth chunks in LanceDB.",
            "",
            "### 2A. Intra-Document Passage Retrieval (`doc_filter={cited_paper}`)",
            "#### Strict Exact-Chunk Match (Before `expand_neighbours`)",
            render_ir_table((passage_suite.get("intra_document") or {}).get("strict_chunk") or {}),
            "",
            "#### Seq ± 1 Window Match (Contiguous Prose Neighbours Only)",
            render_ir_table((passage_suite.get("intra_document") or {}).get("window_expanded") or {}),
            "",
            "#### Full Delivered Prompt Context (`expand_neighbours` + `linked_seqs` + VLM Readouts + Artifact Supplement)",
            render_ir_table((passage_suite.get("intra_document") or {}).get("delivered_context") or {}),
            "",
            "### 2B. Whole-Corpus Passage Retrieval (Unfiltered)",
            "#### Strict Exact-Chunk Match",
            render_ir_table((passage_suite.get("whole_corpus") or {}).get("strict_chunk") or {}),
            "",
            "#### Full Delivered Prompt Context",
            render_ir_table((passage_suite.get("whole_corpus") or {}).get("delivered_context") or {}),
        ]
        exp_pas = report.get("expanded_passage_retrieval") or {}
        if exp_pas and exp_pas.get("n_cases"):
            lines += [
                "",
                f"### 2C. Expanded Verified-Span & Multimodal Artifact Suite (`n = {exp_pas['n_cases']}`)",
                "#### Intra-Document Strict Exact-Chunk Match",
                render_ir_table((exp_pas.get("intra_document") or {}).get("strict_chunk") or {}),
                "",
                "#### Intra-Document Full Delivered Context (`expand_neighbours` + `linked_seqs` + VLM Readouts)",
                render_ir_table((exp_pas.get("intra_document") or {}).get("delivered_context") or {}),
            ]

    triad = report.get("rag_grounding_and_faithfulness") or {}
    strat_triad = report.get("stratified_audit_triad") or {}
    if strat_triad:
        lines += ["", "## 3. End-to-End Citation Auditor Grounding & Stratified v3 vs. v5 Audits"]
        for key, label in (
            ("index_v5_all", "Index v5 Production Audits (All Models)"),
            ("index_v3_all", "Index v3 Historical Audits (All Models)"),
            ("index_v5_production_26b", "Index v5 Controlled Slice (Production 26B Judge)"),
            ("index_v3_production_26b", "Index v3 Controlled Slice (Production 26B Judge)"),
        ):
            st_item = strat_triad.get(key)
            if st_item and st_item.get("n_audits", 0) > 0:
                lines += [
                    "",
                    f"### {label} (`{st_item['n_audits']}` audits, `{st_item['evidential_downloaded']}` downloaded claims, `{st_item['judged']}` judged)",
                    *_render_triad_table(st_item),
                ]
    elif triad and triad.get("n_audits", 0) > 0:
        lines += [
            "",
            "## 3. End-to-End RAG Grounding, Context Sufficiency & Faithfulness",
            "",
            f"Aggregated across `{triad['n_audits']}` manuscript audit runs "
            f"(`{triad['total_extracted_citations']}` extracted citations, `{triad['evidential_downloaded']}` downloaded evidential claims, "
            f"`{triad['judged']}` LLM-judged claims).",
            "",
            *_render_triad_table(triad),
        ]

    live_judge = report.get("live_judge_held_out") or {}
    if live_judge and live_judge.get("n"):
        sig = live_judge.get("signals") or {}
        lat = live_judge.get("latency") or {}
        lines += [
            "",
            "### Held-Out Citation Judge Benchmark (`0` Prompt Leaks)",
            f"- **Held-out cases (`n = {live_judge['n']}`):** Strict Accuracy `{_fmt_pct(live_judge.get('strict_acc'))}` · "
            f"Lenient Accuracy `{_fmt_pct(live_judge.get('lenient_acc'))}` · "
            f"Unverified Span Rate `{_fmt_pct(sig.get('span_unverified'))}` · "
            f"Rubric Mismatch `{_fmt_pct(sig.get('rubric_mismatch'))}` · "
            f"Median Latency `{lat.get('median', 0.0):.2f}s` (P90 `{lat.get('p90', 0.0):.2f}s`)",
        ]

    syn_eval = report.get("synthesis_rag_evaluation") or {}
    if syn_eval and syn_eval.get("n_cases"):
        cf = syn_eval.get("claim_faithfulness") or {}
        ci = syn_eval.get("ci_95") or {}
        tm = syn_eval.get("timings_ms") or {}
        tot_p50 = (tm.get("total") or {}).get("p50_ms")
        lines += [
            "",
            f"## 4. Generative Literature Synthesis (`research_answer` `[P#]`, `n = {syn_eval['n_cases']}`)",
            "",
            "| Synthesis RAG Metric | Score / 95% CI |",
            "|---|---:|",
            f"| Stage-1 Shortlist Target Hit Rate | {_fmt_ci_pct(ci.get('shortlist_target_hit_rate'))} |",
            f"| Post-LLM-Gate Target Hit Rate | {_fmt_ci_pct(ci.get('post_gate_target_hit_rate'))} |",
            f"| LLM Doc-Gate Target Survival Rate | {_fmt_pct(syn_eval.get('gate_target_survival_rate'))} (kept `{_fmt_pct(syn_eval.get('gate_keep_ratio'))}` of shortlist) |",
            f"| Final Cited `[P#]` Target Hit Rate | {_fmt_ci_pct(ci.get('cited_target_hit_rate'))} |",
            f"| `[P#]` Citation Key Validity (`0` hallucinated keys) | {_fmt_pct(syn_eval.get('key_validity_rate'))} (`{_fmt_pct(syn_eval.get('zero_hallucinated_key_rate'))}` clean answers) |",
            f"| Irrelevant-Note Citation Leak Rate | {_fmt_pct(syn_eval.get('irrelevant_cited_leak_rate'))} |",
            f"| Factual Sentence Attribution Density | {_fmt_pct(syn_eval.get('mean_attribution_density'))} |",
            f"| Cross-Model Claim Faithfulness (`Supports`/`Partial`, `n = {cf.get('n_claims_audited', 0)}`) | {_fmt_pct(cf.get('faithful_rate'))} (per-topic: {_fmt_ci_pct(ci.get('case_faithful_rate'))}) |",
            f"| Cross-Model Verified Verbatim Span Rate | {_fmt_pct(cf.get('verified_span_rate'))} |",
            f"| Cross-Model Unsupported / Contradicted Rate | {_fmt_pct((cf.get('unsupported_rate') or 0.0) + (cf.get('contradicted_rate') or 0.0)) if cf.get('n_claims_audited') else 'n/a'} |",
            f"| End-to-End Synthesis Latency (P50) | {f'{tot_p50 / 1000.0:.2f}s' if tot_p50 is not None else 'n/a'} |",
        ]

    chat_eval = report.get("multiturn_chat_rag_evaluation") or {}
    if chat_eval and chat_eval.get("n_turns"):
        cf = chat_eval.get("claim_faithfulness") or {}
        ci = chat_eval.get("ci_95") or {}
        lat = chat_eval.get("latency") or {}
        p50 = lat.get("p50_ms")
        lines += [
            "",
            f"## 5. Multi-Turn Research Chat Studio (`Agent 7` `[S#]`, `{chat_eval.get('n_scenarios', 0)}` scenarios / `{chat_eval['n_turns']}` turns)",
            "",
            "| Multi-Turn Chat RAG Metric | Score / 95% CI |",
            "|---|---:|",
            f"| Turn-1 Anchor Target Source Hit Rate | {_fmt_pct(chat_eval.get('turn1_target_hit_rate'))} |",
            f"| Follow-Up Standalone Condensation Entity Recovery (Turns 2–3) | {_fmt_ci_pct(ci.get('condensation_entity_recovery_rate'))} |",
            f"| Follow-Up `focus_documents` Retention Rate (Turns 2–3) | {_fmt_pct(chat_eval.get('followup_focus_retention_rate'))} |",
            f"| All-Turn Target Source Hit Rate | {_fmt_ci_pct(ci.get('turn_target_hit_rate'))} |",
            f"| `[S#]` Citation Key Validity | {_fmt_pct(chat_eval.get('key_validity_rate'))} (`{_fmt_pct(chat_eval.get('zero_warning_turn_rate'))}` warning-free turns) |",
            f"| Token-Window Budget Compliance (`prompt + reserve <= window`) | {_fmt_pct(chat_eval.get('token_budget_compliance_rate'))} |",
            f"| Factual Sentence Attribution Density | {_fmt_pct(chat_eval.get('mean_attribution_density'))} |",
            f"| Cross-Model Claim Faithfulness (`Supports`/`Partial`, `n = {cf.get('n_claims_audited', 0)}`) | {_fmt_pct(cf.get('faithful_rate'))} (per-turn: {_fmt_ci_pct(ci.get('turn_faithful_rate'))}) |",
            f"| Cross-Model Verified Verbatim Span Rate | {_fmt_pct(cf.get('verified_span_rate'))} |",
            f"| Per-Turn Response Latency (P50) | {f'{p50 / 1000.0:.2f}s' if p50 is not None else 'n/a'} |",
        ]

    return "\n".join(lines)


def compare_rag_reports(a: dict[str, Any], b: dict[str, Any]) -> str:
    """Compare two saved ``evaluate_rag.py`` JSON payloads side by side (e.g. Index v3 -> Index v5)."""
    ta = (a.get("corpus") or {}).get("table") or "Run A"
    tb = (b.get("corpus") or {}).get("table") or "Run B"
    lines = [f"# RAG Evaluation Comparison (`{ta}` -> `{tb}`)", ""]
    sections = [
        ("Open-Corpus Doc Retrieval — Legacy 3-Seed (Raw Query)", ("open_corpus_document_retrieval", "raw_query")),
        ("Open-Corpus Doc Retrieval — Combined Multi-Domain (Raw Query)", ("expanded_open_corpus_document_retrieval", "raw_query")),
        ("Intra-Doc Passage Retrieval — human.jsonl (Strict Chunk)", ("passage_context_retrieval", "intra_document", "strict_chunk")),
        ("Intra-Doc Passage Retrieval — human.jsonl (Window ±1)", ("passage_context_retrieval", "intra_document", "window_expanded")),
        ("Intra-Doc Passage Retrieval — human.jsonl (Full Delivered Context)", ("passage_context_retrieval", "intra_document", "delivered_context")),
        ("Whole-Corpus Passage Retrieval — human.jsonl (Window ±1)", ("passage_context_retrieval", "whole_corpus", "window_expanded")),
        ("Whole-Corpus Passage Retrieval — human.jsonl (Full Delivered Context)", ("passage_context_retrieval", "whole_corpus", "delivered_context")),
        ("Expanded Verified-Span & Artifact Passage Retrieval (Delivered Context)", ("expanded_passage_retrieval", "intra_document", "delivered_context")),
    ]

    def _dig(d: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
        cur: Any = d
        for p in path:
            if not isinstance(cur, dict):
                return {}
            cur = cur.get(p) or {}
        return cur if isinstance(cur, dict) else {}

    for title, path in sections:
        sa = _dig(a, path)
        sb = _dig(b, path)
        common = sorted(set(sa) & set(sb))
        if not common:
            continue
        lines.append(f"## {title}")
        for r_name in common:
            ra, rb = sa[r_name], sb[r_name]
            k1a = (ra.get("at_k") or {}).get("1") or {}
            k1b = (rb.get("at_k") or {}).get("1") or {}
            k5a = (ra.get("at_k") or {}).get("5") or {}
            k5b = (rb.get("at_k") or {}).get("5") or {}
            lines.append(
                f"- `{r_name}`: MRR {_fmt_num(ra.get('mrr'))} -> {_fmt_num(rb.get('mrr'))} | "
                f"Hit@1 {_fmt_pct(k1a.get('hit_rate'))} -> {_fmt_pct(k1b.get('hit_rate'))} | "
                f"Hit@5 {_fmt_pct(k5a.get('hit_rate'))} -> {_fmt_pct(k5b.get('hit_rate'))} | "
                f"Recall@5 {_fmt_pct(k5a.get('recall'))} -> {_fmt_pct(k5b.get('recall'))} | "
                f"nDCG@5 {_fmt_num(k5a.get('ndcg'))} -> {_fmt_num(k5b.get('ndcg'))}"
            )
        lines.append("")

    ja, jb = a.get("live_judge_held_out") or {}, b.get("live_judge_held_out") or {}
    if ja and jb:
        lines.append("## Held-Out Citation Judge (`n = 78`)")
        nsa = ((ja.get("by_transform") or {}).get("number_swap") or {}).get("strict")
        nsb = ((jb.get("by_transform") or {}).get("number_swap") or {}).get("strict")
        lines.append(
            f"- Strict Acc: {_fmt_pct(ja.get('strict_acc'))} -> {_fmt_pct(jb.get('strict_acc'))} | "
            f"Lenient Acc: {_fmt_pct(ja.get('lenient_acc'))} -> {_fmt_pct(jb.get('lenient_acc'))} | "
            f"`number_swap`: {_fmt_pct(nsa)} -> {_fmt_pct(nsb)}"
        )
        lines.append("")

    va, vb = a.get("live_verifier_held_out") or {}, b.get("live_verifier_held_out") or {}
    if va and vb:
        lines.append("## Live Corpus Verifier (`n = 61`)")
        lines.append(
            f"- Strict Acc: {_fmt_pct(va.get('strict_acc'))} -> {_fmt_pct(vb.get('strict_acc'))} | "
            f"Lenient Acc: {_fmt_pct(va.get('lenient_acc'))} -> {_fmt_pct(vb.get('lenient_acc'))}"
        )
        lines.append("")

    syna, synb = a.get("synthesis_rag_evaluation") or {}, b.get("synthesis_rag_evaluation") or {}
    if syna and synb:
        cfa, cfb = syna.get("claim_faithfulness") or {}, synb.get("claim_faithfulness") or {}
        lines.append("## Generative Literature Synthesis (`[P#]`)")
        lines.append(
            f"- Cited Target Hit: {_fmt_pct(syna.get('cited_target_hit_rate'))} -> {_fmt_pct(synb.get('cited_target_hit_rate'))} | "
            f"Key Validity: {_fmt_pct(syna.get('key_validity_rate'))} -> {_fmt_pct(synb.get('key_validity_rate'))} | "
            f"Claim Faithfulness: {_fmt_pct(cfa.get('faithful_rate'))} -> {_fmt_pct(cfb.get('faithful_rate'))}"
        )
        lines.append("")

    cha, chb = a.get("multiturn_chat_rag_evaluation") or {}, b.get("multiturn_chat_rag_evaluation") or {}
    if cha and chb:
        cfa, cfb = cha.get("claim_faithfulness") or {}, chb.get("claim_faithfulness") or {}
        lines.append("## Multi-Turn Research Chat (`Agent 7` `[S#]`)")
        lines.append(
            f"- Turn Target Hit: {_fmt_pct(cha.get('turn_target_hit_rate'))} -> {_fmt_pct(chb.get('turn_target_hit_rate'))} | "
            f"Condense Recovery: {_fmt_pct(cha.get('condensation_entity_recovery_rate'))} -> {_fmt_pct(chb.get('condensation_entity_recovery_rate'))} | "
            f"Claim Faithfulness: {_fmt_pct(cfa.get('faithful_rate'))} -> {_fmt_pct(cfb.get('faithful_rate'))} | "
            f"Unclear Rate: {_fmt_pct(cfa.get('unclear_rate'))} -> {_fmt_pct(cfb.get('unclear_rate'))}"
        )
        lines.append("")

    return "\n".join(lines).strip()
