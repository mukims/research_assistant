"""
Agent 8 — Verifier.

Audits an already-cited draft. For every \\cite{key} Agent 5 inserted, this
re-retrieves the best-matching chunk from the cited source and asks the
judgement prompt whether that evidence actually supports the claim.

It reports; it does not gate. A citation Agent 5 got wrong is still in the
draft — this flags it, with a slot-level verdict and a verbatim span, and
leaves the correction to the author. Making it a gate would put a
per-sentence LLM call back in Agent 5's hot path, which is the cost Agent 5's
batched citation-need check exists to avoid.

Evidence is re-retrieved rather than replayed because Agent 5 does not persist
the chunk text it cited — only the source metadata. The question this answers
is therefore "does this source's strongest evidence for this claim support
it?", which fails in the safe direction: it cannot manufacture support the
source does not contain.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
from datetime import datetime

from research_assistant.shared.claim_text import (
    _cite_keys,
    cite_token,
    describe_citation_locus,
    format_judge_claim,
    split_into_sentences,
)
from research_assistant.config import (
    CITATION_JUDGEMENT_SECOND_PASS,
    EXCLUDED_FROM_EVIDENCE,
    JUDGEMENT_ESCALATE_MAX_CHARS,
    JUDGEMENT_ESCALATE_TOP_K,
    JUDGEMENT_EVIDENCE_MAX_CHARS,
    JUDGEMENT_MODEL,
    JUDGEMENT_NEIGHBOUR_WINDOW,
    JUDGEMENT_PASS1_MAX_CHARS,
    JUDGEMENT_TOP_K,
    LLM_MODEL,
)
from research_assistant import config as _config
from research_assistant.judgement.evidence import (
    assemble_evidence,
    collect_evidence_figure_images,
    should_hydrate_missing_figure_vlm,
    effective_evidence_max_chars,
    load_best_section_evidence,
    load_short_paper_evidence,
    needs_escalation,
    supplement_referenced_artifacts,
    _warn_if_context_is_tight,
)
from research_assistant.judgement.judge import (
    DERIVED_FIELDS,
    PROVENANCE_FIELDS,
    REQUIRED_FIELDS,
    JudgementParseError,
    guard_abstract_only_verdict,
    infer_evidence_tier,
    judge,
)
from research_assistant.audit.resolver import (
    _load_downloaded_manifest,
    enrich_item_bibliometrics,
    match_manifest_for_verifier,
)
from research_assistant.judgement.policy import evaluate_reliability
from research_assistant.judgement.source_assessor import assess_source
from research_assistant.shared import pipeline_status
from research_assistant.shared.atomic import atomic_write, atomic_write_json
from research_assistant.shared.claim_text import tidy_punctuation
from research_assistant.shared.draft_input import sidecar_path
from research_assistant.shared.log import get_logger
from research_assistant.shared.retry import retry
from research_assistant.shared.search import (
    expand_neighbours,
    hybrid_search,
    rerank_candidates,
    supplement_intra_doc_lexical_hits,
)
from research_assistant.shared.seed_audit import (
    _extract_claim_keywords,
    _get_document_fallback_chunks,
)

logger = get_logger("agent8")

# " \cite{x}." must become "." and not " .", and the gap the removal leaves
# behind must collapse — the claim is handed to a model as prose.
_CITE_RE = re.compile(r"\\cite[pt]?(?:\[[^\]]*\])?\{[^}]*\}")
_MULTI_SPACE_RE = re.compile(r"\s+")


def invert_citation_mapping(mapping: dict) -> dict:
    """``{citation_source: cite_key}`` → ``{cite_key: citation_source}``.

    Agent 5 writes _citations.json keyed by source because that is how it
    builds the registry; every consumer here starts from a key found in the
    draft, so the mapping is inverted once up front.
    """
    return {key: source for source, key in mapping.items()}


def strip_citations(sentence: str) -> str:
    """The sentence as prose, with every LaTeX citation removed."""
    text = _CITE_RE.sub("", sentence)
    return tidy_punctuation(text)


def resolve_documents(collection, citation_source: str, cache: dict) -> set:
    """Documents whose chunks carry *citation_source*.

    hybrid_search filters on ``metadata["document"]``, but a citation key
    resolves to a ``citation_source``. This is the bridge between the two.
    Cached because a source cited twenty times is one lookup, not twenty.
    """
    if citation_source in cache:
        return cache[citation_source]

    try:
        kwargs = {"where": {"citation_source": citation_source}, "include": ["metadatas"]}
        if getattr(collection, "is_lancedb", False):
            kwargs["limit"] = collection.count()
        batch = collection.get(**kwargs)
        documents = {
            meta.get("document")
            for meta in (batch.get("metadatas") or [])
            if meta and meta.get("document")
        }
    except Exception as exc:
        logger.warning("Could not resolve source %r: %s", citation_source, exc)
        documents = set()

    cache[citation_source] = documents
    return documents


# A "sentence" carrying two or more cite keys and more words than any real
# sentence has is almost always two sentences whose boundary was lost when
# the citation was inserted. Both verdicts on it are then about the wrong
# claim; say so in the record.
COMPOUND_WORDS = 40


def citation_pairs(sentences: list, key_to_source: dict) -> list:
    """One record per (sentence, cited source) pair, in draft order.

    A sentence citing three sources is judged three times: each source is a
    separate claim about a separate paper.
    """
    pairs = []
    for index, sentence in enumerate(sentences):
        keys = _cite_keys(sentence)
        if not keys:
            continue
        claim = strip_citations(sentence)
        before = strip_citations(sentences[index - 1]) if index > 0 else ""
        after = strip_citations(sentences[index + 1]) if index + 1 < len(sentences) else ""
        context = " ".join(p for p in (before, f"«{claim}»", after) if p)
        compound = len(keys) >= 2 and len(claim.split()) > COMPOUND_WORDS
        if compound:
            logger.warning(
                "Sentence %d carries %d citations across %d words — a lost sentence "
                "boundary? Both verdicts will be about the combined claim.",
                index + 1, len(keys), len(claim.split()),
            )
        tok_cites: dict[int, dict] = {}
        key_tokens: dict[str, list[int]] = {}
        tok_sent = sentence
        if len(keys) >= 2:
            tok_counter = 0

            def _to_tokens(m):
                nonlocal tok_counter
                raw_inner = m.group(0)
                is_paren = not raw_inner.lstrip().startswith("\\citet")
                ordered_inner = [k.strip() for k in m.group(0).split("{", 1)[-1].rstrip("}").split(",") if k.strip()]
                reps = []
                for sub_k in ordered_inner:
                    n = tok_counter
                    tok_counter += 1
                    tok_cites[n] = {"txt": sub_k, "parenthetical": is_paren}
                    key_tokens.setdefault(sub_k, []).append(n)
                    reps.append(cite_token(n))
                return " " + " ".join(reps) + " "

            tok_sent = _CITE_RE.sub(_to_tokens, sentence)

        for key in sorted(keys):
            source = key_to_source.get(key)
            pair_context = context
            focal_sentence = None
            target_clause = None
            attribution_mode = "single"
            if len(keys) >= 2:
                matching_ns = key_tokens.get(key) or []
                if len(matching_ns) == 1:
                    locus = describe_citation_locus(tok_sent, matching_ns[0], tok_cites)
                    focal_sentence = tidy_punctuation(locus["focal_sentence"])
                    target_clause = locus["target_clause"]
                    attribution_mode = locus["mode"]
                    focal_ctx = " ".join(p for p in (before, f"«{focal_sentence}»", after) if p)
                    pair_context = (
                        f"{focal_ctx}\n{locus['attribution_note']}"
                        if locus["attribution_note"]
                        else focal_ctx
                    )
                else:
                    def _mark_key(m):
                        raw_inner = m.group(0)
                        inner_keys = _cite_keys(raw_inner)
                        if key in inner_keys:
                            others = sorted(inner_keys - {key})
                            other_sfx = f" (grouped with {', '.join(others)})" if others else ""
                            return f"[THIS CITATION: {key}{other_sfx}]"
                        return f"[{','.join(sorted(inner_keys))}]"

                    focal_sentence = tidy_punctuation(_CITE_RE.sub(_mark_key, sentence))
                    attribution_mode = "multi_locus" if len(list(_CITE_RE.finditer(sentence))) >= 2 else "cluster"
                    focal_ctx = " ".join(p for p in (before, f"«{focal_sentence}»", after) if p)
                    note = (
                        f"[Target Citation Attribution: Evaluate ONLY the assertions anchored by "
                        f"[THIS CITATION: {key}], not sibling clauses anchored by other citations.]"
                    )
                    pair_context = f"{focal_ctx}\n{note}"
            pairs.append({
                "sentence_index": index,
                "sentence": sentence,
                "claim": claim,
                "focal_sentence": focal_sentence,
                "target_clause": target_clause,
                "attribution_mode": attribution_mode,
                "context": pair_context,
                "cite_key": key,
                "citation_source": source,
                "compound_sentence": compound,
                # Agent 5 already warns when the model invents a key; this is
                # where that shows up per sentence instead of once per run.
                "outcome": None if source else "orphaned",
            })
    return pairs


# Worst first: the reader is looking for citations to fix, and a report that
# opens with 90 lines of "Supports" buries them.
_SEVERITY = {
    "Contradicts": 0,
    "Does not support": 1,
    "Unclear / insufficient evidence": 2,
    "Partially supports": 3,
    "Supports": 4,
}

# Two attempts: shared.retry counts attempts, not retries.
_JUDGE_ATTEMPTS = 2


@retry(max_retries=_JUDGE_ATTEMPTS, backoff=1.0)
def _judge_once(claim, evidence, context=None, images=None):
    if images:
        return judge(claim, evidence, context=context, images=images)
    return judge(claim, evidence, context=context)


def _judgement_model() -> str:
    """The model that actually produces the verdicts.

    ``judge()`` hands ``JUDGEMENT_MODEL`` to ``chat()``, which falls back to
    ``LLM_MODEL`` only when it is unset. Naming ``LLM_MODEL`` unconditionally
    would attribute every verdict to a model that produced none of them the
    moment ``CITATION_JUDGEMENT_MODEL`` is set — which is the entire point of
    that override, since the audit is meant to be able to run on a stronger
    model than the one that drafted.
    """
    return JUDGEMENT_MODEL or LLM_MODEL


# Note: _warn_if_context_is_tight, assemble_evidence, and needs_escalation
# are imported from research_assistant.judgement.evidence and re-exported above.


def verify_draft(draft_path, citations_path=None, top_k=None,
                 search_resources=None, concurrency=None, *, resume: bool = True,
                 bib_path: str | None = None) -> dict:
    """Judge every citation in *draft_path* against its cited source.

    When ``_citation_evidence.json`` was written by Agent 5 alongside the draft,
    this replays the exact candidate chunk and evidence that justified the
    citation, eliminating the retrieval gap. Otherwise it falls back to
    resolving the cited paper and re-retrieving.

    Writes ``<draft>_verification.json`` and ``<draft>_verification.md``
    alongside the draft, matching agent 5's output naming.

    Returns:
        dict: the same record written to the JSON file.
    """
    import time as _time
    _t_verify_start = _time.perf_counter()
    if citations_path is None:
        citations_path = sidecar_path(draft_path, "_citations.json")

    if bib_path is None:
        cand_bib = sidecar_path(draft_path, ".bib")
        if os.path.isfile(cand_bib):
            bib_path = cand_bib

    has_citations_json = bool(citations_path and os.path.exists(citations_path))
    has_bib_file = bool(bib_path and os.path.isfile(bib_path))

    with open(draft_path, encoding="utf-8-sig") as fh:
        draft_text = fh.read()

    has_inline_bibitems = "\\bibitem" in draft_text
    if not has_citations_json and not has_bib_file and not has_inline_bibitems:
        raise FileNotFoundError(
            f"No citation mapping at {citations_path} (and no .bib file supplied). Agent 8 needs one to "
            "resolve \\cite keys back to sources — run Agent 5 or provide a .bib file."
        )

    raw_draft_for_bib = draft_text
    if draft_path.lower().endswith(".tex"):
        from research_assistant.shared.draft_input import tex_to_text
        draft_text = tex_to_text(draft_text)

    mapping: dict = {}
    if has_citations_json:
        with open(citations_path, encoding="utf-8") as fh:
            mapping = dict(json.load(fh) or {})

    unindexed_bib_by_key: dict[str, dict] = {}
    if has_bib_file or has_inline_bibitems:
        from research_assistant.shared.bib_parser import (
            parse_any_references,
            parse_thebibliography,
            resolve_bib_entries_to_corpus,
        )
        bib_entries = []
        if has_bib_file:
            with open(bib_path, encoding="utf-8-sig", errors="replace") as bfh:
                bib_entries.extend(parse_any_references(bfh.read()))
        if has_inline_bibitems:
            bib_entries.extend(parse_thebibliography(raw_draft_for_bib))
        if bib_entries:
            try:
                dl_man = _load_downloaded_manifest()
            except Exception:
                dl_man = {}
            probe_col = search_resources[0] if (isinstance(search_resources, tuple) and search_resources) else None
            if probe_col is None:
                try:
                    from research_assistant.shared.db import load_search_resources as _lsr
                    search_resources = _lsr()
                    probe_col = search_resources[0]
                except Exception:
                    probe_col = None
            bib_additions, unindexed_bib_by_key = resolve_bib_entries_to_corpus(
                bib_entries, downloaded_manifest=dl_man, collection=probe_col
            )
            existing_keys = set(mapping.values())
            for src_val, k_val in bib_additions.items():
                if k_val not in existing_keys and src_val not in mapping:
                    mapping[src_val] = k_val

    # Check for replayed evidence persisted by Agent 5
    if citations_path.endswith("_citations.json"):
        evidence_path = citations_path[: -len("_citations.json")] + "_citation_evidence.json"
    else:
        evidence_path = sidecar_path(citations_path, "_citation_evidence.json")
    if not os.path.exists(evidence_path):
        evidence_path = sidecar_path(draft_path, "_citation_evidence.json")

    evidence_registry = {}
    if os.path.exists(evidence_path):
        try:
            with open(evidence_path, encoding="utf-8") as efh:
                evidence_registry = json.load(efh)
            logger.info("Loaded replayed evidence for %d citation key(s) from %s", len(evidence_registry), evidence_path)
        except Exception as exc:
            logger.warning("Could not load evidence from %s: %s", evidence_path, exc)

    top_k = top_k or JUDGEMENT_TOP_K
    escalate_k = JUDGEMENT_ESCALATE_TOP_K if JUDGEMENT_ESCALATE_TOP_K > top_k else 0
    retrieve_k = max(top_k, escalate_k)
    from research_assistant.agents.agent5_batch_citer import split_paragraphs
    paras = split_paragraphs(draft_text)
    sentences = [s for p in paras for s in p]
    pairs = citation_pairs(sentences, invert_citation_mapping(mapping))
    if unindexed_bib_by_key:
        for p in pairs:
            if p.get("outcome") == "orphaned" and p.get("cite_key") in unindexed_bib_by_key:
                b_ref = unindexed_bib_by_key[p["cite_key"]]
                p["outcome"] = "not_downloaded"
                p["ref"] = b_ref
                p["citation_source"] = b_ref.get("title") or b_ref.get("raw_reference") or p["cite_key"]

    def _replayed_for(pair: dict):
        s_idx = pair.get("sentence_index")
        c_key = pair.get("cite_key")
        return evidence_registry.get(f"{s_idx}:{c_key}") or evidence_registry.get(c_key)

    needs_corpus_search = any(
        p.get("outcome") != "orphaned"
        and not ((_replayed_for(p) or {}).get("evidence"))
        for p in pairs
    )
    if search_resources is None:
        if needs_corpus_search:
            from research_assistant.shared.db import load_search_resources
            search_resources = load_search_resources()
        else:
            search_resources = (None, None, [], [])
    collection, bm25, texts, metadatas = search_resources

    if pairs:
        logger.info(
            "Verifying %d citation(s) across %d sentence(s) — one model call each.",
            len(pairs), len(sentences),
        )
        _warn_if_context_is_tight()

    doc_cache = {}
    # Pre-resolve unique cited sources only for pairs that will hit corpus search
    if collection is not None and needs_corpus_search:
        for p in pairs:
            src = p.get("citation_source")
            if src and src not in doc_cache and not ((_replayed_for(p) or {}).get("evidence")):
                resolve_documents(collection, src, doc_cache)

    def _verify_pair(i: int, pair: dict) -> dict:
        entry = dict(pair)
        logger.info("[%d/%d] %s", i, len(pairs), entry["claim"][:80])

        if entry["outcome"] in ("orphaned", "not_downloaded"):
            logger.info(" -> key %s outcome=%s.", entry["cite_key"], entry["outcome"])
            return entry

        judge_claim = format_judge_claim(
            entry["claim"],
            focal_sentence=entry.get("focal_sentence"),
            attribution_mode=entry.get("attribution_mode") or "single",
            target_clause=entry.get("target_clause"),
        )

        # 1. Replayed evidence path (ground truth from citation acceptance)
        replayed = _replayed_for(entry)
        if replayed and replayed.get("evidence"):
            entry["evidence"] = replayed["evidence"]
            entry["evidence_source"] = "replayed"
            entry["evidence_hits"] = 1
            if replayed.get("document"):
                entry["document"] = replayed["document"]
            if isinstance(replayed.get("metadata"), dict):
                enrich_item_bibliometrics(entry, hit_meta=replayed["metadata"])
            entry["escalated"] = False
            try:
                verdict = _judge_once(judge_claim, entry["evidence"], context=entry.get("context"))
            except JudgementParseError as exc:
                entry["outcome"] = "parse_failed"
                entry["raw"] = exc.raw
                logger.warning(" -> unusable reply on replayed evidence after %d attempts.", _JUDGE_ATTEMPTS)
                return entry
            except Exception as exc:
                if pipeline_status.is_cancellation(exc):
                    raise
                entry["outcome"] = "call_failed"
                entry["error_type"] = type(exc).__name__
                entry["raw"] = str(exc)
                logger.warning(" -> judging call failed on replayed evidence: %s: %s", type(exc).__name__, exc)
                return entry

            verdict = guard_abstract_only_verdict(verdict, entry.get("evidence_tier"))
            entry["outcome"] = "judged"
            entry.update({field: verdict[field] for field in sorted(REQUIRED_FIELDS)})
            entry.update({field: verdict[field] for field in sorted(DERIVED_FIELDS) if field in verdict})
            entry.update({field: verdict[field] for field in PROVENANCE_FIELDS if field in verdict})
            logger.info(" -> %s (%s confidence) [replayed evidence]", verdict["judgement"], verdict["confidence"])
            return entry

        # 2. Fallback search path (external draft, unpersisted evidence, or tests)
        documents = resolve_documents(collection, entry["citation_source"], doc_cache)
        if not documents:
            entry["outcome"] = "unresolved"
            logger.info(" -> source resolves to no documents in the corpus.")
            return entry

        raw_tc = entry.get("target_clause") or ""
        default_query = (
            (raw_tc if len(raw_tc.split()) >= 4 else f"{raw_tc} — {entry['claim']}")
            if raw_tc
            else entry["claim"]
        )
        search_query = entry.get("search_query") or default_query
        entry["search_query"] = search_query
        try:
            hits = hybrid_search(
                search_query, collection, bm25, texts, metadatas,
                top_k=retrieve_k, doc_filter=documents,
                exclude_types=EXCLUDED_FROM_EVIDENCE,
            )
        except Exception as exc:
            entry["outcome"] = "retrieval_failed"
            entry["error_type"] = type(exc).__name__
            entry["raw"] = str(exc)
            logger.warning(" -> retrieval failed: %s: %s", type(exc).__name__, exc)
            return entry

        # Fallback 1: Raw claim text
        if not hits and search_query != entry.get("claim") and entry.get("claim"):
            try:
                hits = hybrid_search(
                    entry["claim"], collection, bm25, texts, metadatas,
                    top_k=retrieve_k, doc_filter=documents,
                    exclude_types=EXCLUDED_FROM_EVIDENCE,
                )
                if hits:
                    entry["search_query_relaxed"] = entry["claim"]
            except Exception as exc:
                logger.debug("Fallback raw claim search failed for %s: %s", documents, exc)

        # Fallback 2: Claim keywords + reference title
        if not hits:
            ref_info = entry.get("ref") or {}
            kw = _extract_claim_keywords(entry.get("claim", ""), ref_info.get("title", ""))
            if kw and kw != search_query and kw != entry.get("claim"):
                try:
                    hits = hybrid_search(
                        kw, collection, bm25, texts, metadatas,
                        top_k=retrieve_k, doc_filter=documents,
                        exclude_types=EXCLUDED_FROM_EVIDENCE,
                    )
                    if hits:
                        entry["search_query_relaxed"] = kw
                except Exception as exc:
                    logger.debug("Fallback keyword search failed for %s: %s", documents, exc)

        # Fallback 3: Document fallback chunks
        if not hits:
            doc_hits = []
            for d in documents:
                dh = _get_document_fallback_chunks(d, collection, texts, metadatas, k=retrieve_k)
                if dh:
                    doc_hits.extend(dh)
            if doc_hits:
                hits = doc_hits[:retrieve_k]
                entry["search_query_relaxed"] = "[document fallback chunks]"

        if not hits:
            entry["outcome"] = "no_evidence"
            logger.info(" -> nothing retrieved from that source for this claim.")
            return entry

        hits = supplement_intra_doc_lexical_hits(
            [entry.get("claim", ""), search_query],
            documents,
            collection,
            texts,
            metadatas,
            hits,
            exclude_types=EXCLUDED_FROM_EVIDENCE,
        )
        hits = rerank_candidates(
            search_query,
            hits,
            top_k=max(retrieve_k, len(hits)),
            claim_text=entry.get("claim", ""),
            neighbour_window=JUDGEMENT_NEIGHBOUR_WINDOW,
            primary_k=top_k,
        )

        if not entry.get("document") and documents:
            entry["document"] = sorted(documents)[0]
        expand_neighbours(hits, texts, metadatas, window=JUDGEMENT_NEIGHBOUR_WINDOW)
        if entry.get("document") and len(documents) == 1:
            hits = supplement_referenced_artifacts(
                hits,
                entry.get("claim", ""),
                entry["document"],
                collection,
                texts,
                metadatas,
                scan_top_k=top_k,
                exclude_types=EXCLUDED_FROM_EVIDENCE,
            )
        for h in hits[:top_k]:
            if isinstance(h.get("metadata"), dict):
                enrich_item_bibliometrics(entry, hit_meta=h["metadata"])
        entry["evidence_tier"] = infer_evidence_tier(hits[:top_k], prior_tier=entry.get("evidence_tier"))

        def _select_verifier_images(active_hits: list[dict]) -> list[str]:
            fig_recs = collect_evidence_figure_images(
                active_hits,
                claim_text=entry.get("claim", ""),
                hydrate_missing_vlm=should_hydrate_missing_figure_vlm(),
            )
            if fig_recs:
                entry["evidence_figures"] = [
                    {k: v for k, v in fr.items() if k != "abs_path"} for fr in fig_recs
                ]
            if fig_recs and getattr(_config, "JUDGEMENT_MULTIMODAL_FIGURES", True):
                return [fr["abs_path"] for fr in fig_recs]
            return []

        def _call_verifier_judge(ev_text: str, ctx_text: str | None, img_paths: list[str]):
            if img_paths:
                return _judge_once(judge_claim, ev_text, context=ctx_text, images=img_paths)
            return _judge_once(judge_claim, ev_text, context=ctx_text)

        full_paper_used = False
        active_img_paths: list[str] = []
        if (
            top_k >= 2
            and len(documents) == 1
            and entry.get("evidence_tier") != "abstract_only"
            and entry.get("document")
        ):
            short_paper = load_short_paper_evidence(
                entry["document"],
                collection,
                texts,
                metadatas,
                exclude_types=EXCLUDED_FROM_EVIDENCE,
            )
            if short_paper is not None and short_paper["chunk_count"] > top_k:
                for ch in short_paper["chunks"]:
                    if isinstance(ch.get("metadata"), dict):
                        enrich_item_bibliometrics(entry, hit_meta=ch["metadata"])
                active_img_paths = _select_verifier_images(short_paper["chunks"])
                entry["evidence_tier"] = infer_evidence_tier(
                    short_paper["chunks"], prior_tier=entry.get("evidence_tier")
                )
                entry["evidence"] = short_paper["evidence"]
                entry["evidence_hits"] = short_paper["chunk_count"]
                entry["evidence_scope"] = "full_paper"
                full_paper_used = True

        if not full_paper_used:
            active_img_paths = _select_verifier_images(hits[:top_k])
            pass1_max_chars = (
                effective_evidence_max_chars(JUDGEMENT_PASS1_MAX_CHARS)
                if top_k >= 2
                else JUDGEMENT_EVIDENCE_MAX_CHARS
            )
            entry["evidence"] = assemble_evidence(hits[:top_k], pass1_max_chars)
            entry["evidence_hits"] = min(top_k, len(hits))
            entry["evidence_scope"] = "retrieved_chunks"
        entry["escalated"] = False
        try:
            verdict = _call_verifier_judge(entry["evidence"], entry.get("context"), active_img_paths)
            # Escalation
            if not full_paper_used and escalate_k and len(hits) > top_k and needs_escalation(verdict):
                entry["first_judgement"] = verdict["judgement"]
                entry["first_sufficiency"] = verdict["evidence_sufficiency"]
                active_img_paths = _select_verifier_images(hits[:escalate_k])
                esc_max_chars = (
                    effective_evidence_max_chars(JUDGEMENT_ESCALATE_MAX_CHARS)
                    if top_k >= 2
                    else JUDGEMENT_EVIDENCE_MAX_CHARS
                )
                entry["evidence"] = assemble_evidence(hits[:escalate_k], esc_max_chars)
                entry["evidence_hits"] = min(escalate_k, len(hits))
                entry["escalated"] = True
                logger.info(" -> %s on %d hit(s), sufficiency %s — judging again with %d hit(s).",
                            verdict["judgement"], top_k, verdict["evidence_sufficiency"], entry["evidence_hits"])
                verdict = _call_verifier_judge(entry["evidence"], entry.get("context"), active_img_paths)

            # Second Judge Pass (Pass-3 Section-Wide Escalation on long papers when still Unclear)
            if CITATION_JUDGEMENT_SECOND_PASS and (
                verdict.get("judgement") == "Unclear / insufficient evidence"
                or verdict.get("confidence") == "Low"
            ):
                if not full_paper_used and entry.get("document") and len(documents) == 1:
                    sec_ev = load_best_section_evidence(
                        entry["document"],
                        hits,
                        collection,
                        texts,
                        metadatas,
                        claim_text=entry.get("claim", ""),
                        exclude_types=EXCLUDED_FROM_EVIDENCE,
                    )
                    if sec_ev is not None and len(sec_ev["evidence"]) > len(entry.get("evidence") or ""):
                        entry["evidence"] = sec_ev["evidence"]
                        entry["evidence_hits"] = sec_ev["chunk_count"]
                        entry["evidence_scope"] = "section_escalated"
                        entry["escalated"] = True
                    elif len(hits) > top_k and not entry.get("escalated"):
                        entry["first_judgement"] = verdict.get("judgement", "Unclear / insufficient evidence")
                        entry["first_sufficiency"] = verdict.get("evidence_sufficiency", "unknown")
                        expanded_k = escalate_k if escalate_k else min(len(hits), top_k + 2)
                        esc_max_chars = (
                            effective_evidence_max_chars(JUDGEMENT_ESCALATE_MAX_CHARS)
                            if top_k >= 2
                            else JUDGEMENT_EVIDENCE_MAX_CHARS
                        )
                        entry["evidence"] = assemble_evidence(hits[:expanded_k], esc_max_chars)
                        entry["evidence_hits"] = min(expanded_k, len(hits))
                        entry["escalated"] = True
                elif not full_paper_used and len(hits) > top_k and not entry.get("escalated"):
                    entry["first_judgement"] = verdict.get("judgement", "Unclear / insufficient evidence")
                    entry["first_sufficiency"] = verdict.get("evidence_sufficiency", "unknown")
                    expanded_k = escalate_k if escalate_k else min(len(hits), top_k + 2)
                    esc_max_chars = (
                        effective_evidence_max_chars(JUDGEMENT_ESCALATE_MAX_CHARS)
                        if top_k >= 2
                        else JUDGEMENT_EVIDENCE_MAX_CHARS
                    )
                    entry["evidence"] = assemble_evidence(hits[:expanded_k], esc_max_chars)
                    entry["evidence_hits"] = min(expanded_k, len(hits))
                    entry["escalated"] = True

                adjudication_context = entry.get("context") or ""
                adjudication_note = (
                    f"Adjudication context (initial verdict was {verdict.get('judgement')} "
                    f"with {verdict.get('confidence')} confidence). Please re-read the evidence carefully "
                    f"to see if the claim is supported or partially supported."
                )
                combined_ctx = f"{adjudication_context}\n\n[Note: {adjudication_note}]".strip()
                if not active_img_paths:
                    active_img_paths = _select_verifier_images(hits[: max(top_k, escalate_k or top_k)])
                logger.info(" -> Second-pass adjudication triggered for %s (%s confidence)",
                            verdict.get("judgement"), verdict.get("confidence"))
                verdict2 = _call_verifier_judge(entry["evidence"], combined_ctx, active_img_paths)
                if verdict2.get("judgement"):
                    entry["first_pass_verdict"] = verdict.get("judgement")
                    entry["first_pass_confidence"] = verdict.get("confidence")
                    verdict = verdict2
        except JudgementParseError as exc:
            entry["outcome"] = "parse_failed"
            entry["raw"] = exc.raw
            logger.warning(" -> unusable reply after %d attempts.", _JUDGE_ATTEMPTS)
            return entry
        except Exception as exc:
            if pipeline_status.is_cancellation(exc):
                raise
            entry["outcome"] = "call_failed"
            entry["error_type"] = type(exc).__name__
            entry["raw"] = str(exc)
            logger.warning(" -> judging call failed: %s: %s", type(exc).__name__, exc)
            return entry

        verdict = guard_abstract_only_verdict(verdict, entry.get("evidence_tier"))
        entry["outcome"] = "judged"
        entry.update({field: verdict[field] for field in sorted(REQUIRED_FIELDS)})
        entry.update({field: verdict[field] for field in sorted(DERIVED_FIELDS) if field in verdict})
        entry.update({field: verdict[field] for field in PROVENANCE_FIELDS if field in verdict})
        logger.info(" -> %s (%s confidence)", verdict["judgement"], verdict["confidence"])
        return entry

    partial_path = sidecar_path(draft_path, "_verification_partial.json")
    input_sha1 = hashlib.sha1(
        (draft_text + "\0" + json.dumps(mapping, sort_keys=True)).encode("utf-8")
    ).hexdigest()
    resumable_outcomes = ("judged", "orphaned", "unresolved", "no_evidence")
    results: list[dict | None] = [None] * len(pairs)
    restored_count = 0

    if not resume:
        try:
            if os.path.exists(partial_path):
                os.unlink(partial_path)
        except OSError:
            pass
    elif os.path.exists(partial_path):
        try:
            with open(partial_path, "r", encoding="utf-8") as pf:
                partial_payload = json.load(pf)
            if (
                isinstance(partial_payload, dict)
                and partial_payload.get("input_sha1") == input_sha1
                and partial_payload.get("pair_count") == len(pairs)
                and isinstance(partial_payload.get("completed"), dict)
            ):
                for k_idx, saved_entry in partial_payload["completed"].items():
                    if str(k_idx).isdigit():
                        idx_num = int(k_idx)
                        if (
                            0 <= idx_num < len(pairs)
                            and isinstance(saved_entry, dict)
                            and saved_entry.get("outcome") in resumable_outcomes
                        ):
                            results[idx_num] = saved_entry
                            restored_count += 1
                if restored_count:
                    logger.info(
                        "Resumed %d/%d verified citation pair(s) from %s",
                        restored_count,
                        len(pairs),
                        partial_path,
                    )
        except Exception as exc:
            logger.warning("Could not load partial verification checkpoint %s: %s", partial_path, exc)

    def _save_partial_verification() -> None:
        completed_map = {
            str(idx_p): entry_p
            for idx_p, entry_p in enumerate(results)
            if isinstance(entry_p, dict) and entry_p.get("outcome") in resumable_outcomes
        }
        if not completed_map:
            return
        try:
            atomic_write_json(
                partial_path,
                {
                    "input_sha1": input_sha1,
                    "pair_count": len(pairs),
                    "completed": completed_map,
                },
            )
        except Exception as exc:
            logger.warning("Could not write partial verification checkpoint %s: %s", partial_path, exc)

    pending_indices = [idx_p for idx_p in range(len(pairs)) if results[idx_p] is None]
    from research_assistant.shared.seed_audit import _resolve_verify_concurrency

    workers = _resolve_verify_concurrency(concurrency)
    workers = max(1, min(workers, len(pending_indices))) if pending_indices else 1

    finished_all = False
    newly_verified_since_ckpt = 0
    done_pairs = restored_count
    if restored_count:
        pipeline_status.add_event(
            f"⏩ Resumed {restored_count}/{len(pairs)} previously verified citations from checkpoint"
        )
    if pending_indices:
        pipeline_status.add_event(
            f"🔍 Verifying {pipeline_status.pluralize(len(pending_indices), 'draft citation')} against source passages…"
        )
        pipeline_status.update_progress(
            item_current=done_pairs,
            item_total=max(1, len(pairs)),
            item_unit="citations",
            substage="Verifying inserted citations against primary passages",
            detail=f"Checking {pipeline_status.pluralize(len(pending_indices), 'citation')}…",
        )

    def _draft_verdict_tally() -> str:
        sup_n = 0
        flg_n = 0
        unc_n = 0
        for r_it in results:
            if not isinstance(r_it, dict) or r_it.get("outcome") != "judged":
                continue
            v = r_it.get("judgement")
            if v in ("Supports", "Partially supports"):
                sup_n += 1
            elif v in ("Contradicts", "Does not support"):
                flg_n += 1
            elif v:
                unc_n += 1
        if not (sup_n or flg_n or unc_n):
            return ""
        bits = [f"{sup_n} supported"]
        if flg_n:
            bits.append(f"{flg_n} flagged")
        if unc_n:
            bits.append(f"{unc_n} unclear")
        return ", ".join(bits)

    try:
        if workers <= 1:
            for idx_p in pending_indices:
                if pipeline_status.is_cancel_requested():
                    if pipeline_status.is_timed_out_requested():
                        raise pipeline_status.PipelineTimeoutError("Draft verification timed out")
                    raise pipeline_status.PipelineCancelledError("Draft verification stopped by user")
                results[idx_p] = _verify_pair(idx_p + 1, pairs[idx_p])
                done_pairs += 1
                newly_verified_since_ckpt += 1
                short_claim = pipeline_status.short_text(pairs[idx_p]["claim"], 60)
                tally_txt = _draft_verdict_tally()
                tally_suffix = f" · So far: {tally_txt}" if tally_txt else ""
                pipeline_status.update_progress(
                    item_current=done_pairs,
                    item_total=max(1, len(pairs)),
                    item_unit="citations",
                    current_item_name=short_claim,
                    substage="Verifying inserted citations against primary passages",
                    detail=f"Verified citation {done_pairs}/{len(pairs)}: {pipeline_status.short_text(short_claim, 42)}{tally_suffix}",
                )
                if newly_verified_since_ckpt >= 5:
                    _save_partial_verification()
                    newly_verified_since_ckpt = 0
        else:
            active_job_id = getattr(pipeline_status._local, "current_job_id", None)

            def _verify_with_ctx(i_num, pair_obj):
                if active_job_id:
                    with pipeline_status.job_status_context(active_job_id):
                        return _verify_pair(i_num, pair_obj)
                return _verify_pair(i_num, pair_obj)

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_idx = {
                    executor.submit(_verify_with_ctx, idx_p + 1, pairs[idx_p]): idx_p
                    for idx_p in pending_indices
                }
                for future in concurrent.futures.as_completed(future_to_idx):
                    idx_p = future_to_idx[future]
                    results[idx_p] = future.result()
                    done_pairs += 1
                    newly_verified_since_ckpt += 1
                    short_claim = pipeline_status.short_text(pairs[idx_p]["claim"], 60)
                    tally_txt = _draft_verdict_tally()
                    tally_suffix = f" · So far: {tally_txt}" if tally_txt else ""
                    pipeline_status.update_progress(
                        item_current=done_pairs,
                        item_total=max(1, len(pairs)),
                        item_unit="citations",
                        current_item_name=short_claim,
                        substage="Verifying inserted citations against primary passages",
                        detail=f"Verified citation {done_pairs}/{len(pairs)}: {pipeline_status.short_text(short_claim, 42)}{tally_suffix}",
                    )
                    if newly_verified_since_ckpt >= 5:
                        _save_partial_verification()
                        newly_verified_since_ckpt = 0
                    if pipeline_status.is_cancel_requested():
                        for pending_fut in future_to_idx:
                            if not pending_fut.done():
                                pending_fut.cancel()
                        if pipeline_status.is_timed_out_requested():
                            raise pipeline_status.PipelineTimeoutError("Draft verification timed out")
                        raise pipeline_status.PipelineCancelledError("Draft verification stopped by user")
        if pipeline_status.is_cancel_requested():
            if pipeline_status.is_timed_out_requested():
                raise pipeline_status.PipelineTimeoutError("Draft verification timed out")
            raise pipeline_status.PipelineCancelledError("Draft verification stopped by user")
        finished_all = True
    finally:
        if not finished_all:
            _save_partial_verification()

    try:
        downloaded_manifest = _load_downloaded_manifest()
    except Exception:
        downloaded_manifest = {}

    source_eval_cache: dict[tuple, dict] = {}
    manifest_match_cache: dict[tuple, dict | None] = {}
    for entry in results:
        dl_cache_key = (entry.get("document"), entry.get("citation_source"))
        if downloaded_manifest:
            if dl_cache_key not in manifest_match_cache:
                manifest_match_cache[dl_cache_key] = match_manifest_for_verifier(entry, downloaded_manifest)
            dl_match = manifest_match_cache[dl_cache_key]
        else:
            dl_match = None
        if dl_match:
            enrich_item_bibliometrics(entry, dl_entry=dl_match)
        paper_meta = dict(entry.get("metadata") or {})
        actual_venue = (
            paper_meta.get("venue")
            or paper_meta.get("journal")
            or paper_meta.get("container")
            or (entry.get("ref") or {}).get("venue")
            or (entry.get("ref") or {}).get("journal")
            or (entry.get("ref") or {}).get("container")
            or ""
        )
        if actual_venue and not paper_meta.get("venue"):
            paper_meta["venue"] = actual_venue
        if not paper_meta.get("title"):
            paper_meta["title"] = (entry.get("ref") or {}).get("title") or entry.get("citation_source") or ""

        eval_cache_key = (
            paper_meta.get("title"),
            paper_meta.get("venue"),
            paper_meta.get("doi"),
            paper_meta.get("arxiv_id"),
            paper_meta.get("is_retracted"),
            paper_meta.get("citation_count"),
            bool(entry.get("ref")),
        )
        if eval_cache_key in source_eval_cache:
            source_eval = dict(source_eval_cache[eval_cache_key])
        else:
            source_eval = assess_source(metadata=paper_meta, ref_info=entry.get("ref"))
            source_eval_cache[eval_cache_key] = source_eval
        entry["source_grade"] = source_eval["grade"]
        entry["source_assessment"] = source_eval
        # A rating is a statement about a verdict; an orphaned, unresolved or
        # failed entry has none, and must not be rated as if the judge had
        # looked and shrugged.
        rel_eval = evaluate_reliability(
            relation=entry.get("judgement"),
            source_grade=source_eval["grade"],
            confidence=entry.get("confidence"),
            span_verified=entry.get("span_verified"),
            rubric_violations=entry.get("rubric_violations"),
            rubric_mismatch=entry.get("rubric_mismatch", False),
            outcome=entry.get("outcome") or "judged",
            span_cites_others=entry.get("span_cites_others"),
            evidence_tier=entry.get("evidence_tier", "full_text"),
        )
        entry["reliability"] = rel_eval["rating"]
        entry["reliability_badge"] = rel_eval["badge"]
        entry["reliability_label"] = rel_eval["rating_label"]
        entry["reliability_explanation"] = rel_eval["explanation"]
        if entry.get("span_cites_others") and entry.get("supporting_span"):
            from research_assistant.audit.secondhand import (
                format_secondhand_trace,
                trace_secondhand_primary_sources,
            )

            if "secondhand_sources" not in entry:
                cited_doc = entry.get("document") or (dl_match.get("canonical_document") if dl_match else None)
                entry["secondhand_sources"] = trace_secondhand_primary_sources(
                    entry.get("supporting_span"),
                    cited_doc,
                    ref_info=entry.get("ref"),
                    downloaded_manifest=downloaded_manifest,
                )
            sh_note = format_secondhand_trace(entry.get("secondhand_sources"))
            if sh_note and sh_note not in entry["reliability_explanation"]:
                entry["reliability_explanation"] = f"{entry['reliability_explanation']} {sh_note}".strip()

    report = {
        "draft": os.path.abspath(draft_path),
        "citations": os.path.abspath(citations_path),
        "generated": datetime.now().isoformat(timespec="seconds"),
        "model": _judgement_model(),
        "top_k": top_k,
        "escalate_top_k": escalate_k,
        "results": results,
        "totals": _totals(results),
    }

    json_path = sidecar_path(draft_path, "_verification.json")
    atomic_write_json(json_path, report)
    logger.info("Saved verification record to %s", json_path)

    md_path = sidecar_path(draft_path, "_verification.md")
    _write_markdown(md_path, report)
    logger.info("Saved verification report to %s", md_path)

    try:
        if os.path.exists(partial_path):
            os.unlink(partial_path)
    except OSError:
        pass

    from research_assistant.shared.metrics import record_metric

    totals = report.get("totals") or {}
    record_metric(
        "validation",
        "verify_draft",
        (_time.perf_counter() - _t_verify_start) * 1000.0,
        ok=True,
        meta={
            "total_claims": int(totals.get("total", 0) or 0),
            "judged": int(totals.get("judged", 0) or 0),
            "unresolved": int(totals.get("unresolved", 0) or 0),
            "no_evidence": int(totals.get("no_evidence", 0) or 0),
        },
    )

    return report


def _totals(results) -> dict:
    totals = {
        "total": len(results),
        "judged": 0, "orphaned": 0, "unresolved": 0,
        "no_evidence": 0, "retrieval_failed": 0,
        "parse_failed": 0, "call_failed": 0,
    }
    for judgement in _SEVERITY:
        totals[judgement] = 0
    totals["rubric_mismatch"] = 0
    totals["span_unverified"] = 0
    for entry in results:
        totals[entry["outcome"]] = totals.get(entry["outcome"], 0) + 1
        if entry["outcome"] == "judged":
            totals[entry["judgement"]] = totals.get(entry["judgement"], 0) + 1
            if entry.get("rubric_mismatch"):
                totals["rubric_mismatch"] += 1
            if entry.get("span_verified") is False:
                totals["span_unverified"] += 1
    totals["reliability"] = {
        "high": sum(1 for r in results if r.get("reliability") == "HIGH"),
        "moderate": sum(1 for r in results if r.get("reliability") == "MODERATE"),
        "low": sum(1 for r in results if r.get("reliability") == "LOW"),
        "contradicted": sum(1 for r in results if r.get("reliability") == "CONTRADICTED"),
        "unsupported": sum(1 for r in results if r.get("reliability") == "UNSUPPORTED"),
        "unresolved": sum(1 for r in results if r.get("reliability") == "UNRESOLVED"),
    }
    return totals


def _write_markdown(path, report) -> None:
    totals = report["totals"]
    rel = totals.get("reliability") or {}
    lines = [
        f"# Verification Report — `{os.path.basename(report['draft'])}`",
        f"*Generated {report['generated']} · model `{report['model']}`*\n",
        "## Summary\n",
        "| Outcome | Count |",
        "|---------|-------|",
        f"| Citations checked | {totals['total']} |",
        f"| Judged | {totals['judged']} |",
        f"| **Contradicts** | **{totals.get('Contradicts', 0)}** |",
        f"| **Does not support** | **{totals.get('Does not support', 0)}** |",
        f"| Unclear / insufficient evidence | {totals.get('Unclear / insufficient evidence', 0)} |",
        f"| Partially supports | {totals.get('Partially supports', 0)} |",
        f"| Supports | {totals.get('Supports', 0)} |",
        f"| Key not in mapping | {totals['orphaned']} |",
        f"| Source not in corpus | {totals['unresolved']} |",
        f"| No evidence retrieved | {totals['no_evidence']} |",
        f"| Retrieval failed | {totals['retrieval_failed']} |",
        f"| Unusable model reply | {totals['parse_failed']} |",
        f"| Model call failed | {totals['call_failed']} |",
        "",
        "### Scientific Evidence Reliability\n",
        "| Reliability Tier | Count | Policy Standard |",
        "|------------------|-------|-----------------|",
        f"| 🟢 **High Reliability** | {rel.get('high', 0)} | Peer-reviewed primary research with verified verbatim evidence span |",
        f"| 🟡 **Moderate Reliability** | {rel.get('moderate', 0)} | Supported by preprints, secondary reviews, or qualified claims |",
        f"| 🟠 **Low / Flagged** | {rel.get('low', 0)} | Unverified spans, retracted/flawed sources, or rubric violations |",
        f"| 🔴 **Contradicted** | {rel.get('contradicted', 0)} | Directly refuted by cited literature under comparable conditions |",
        f"| 🟠 **Unsupported** | {rel.get('unsupported', 0)} | Retrieved passages do not report the finding |",
        f"| ⏳ **Unresolved / Pending** | {rel.get('unresolved', 0)} | Missing, paywalled, or insufficient evidence |",
        "",
        "---\n",
    ]

    judged = [e for e in report["results"] if e["outcome"] == "judged"]
    other = [e for e in report["results"] if e["outcome"] != "judged"]
    judged.sort(key=lambda e: (_SEVERITY.get(e["judgement"], 9), e["sentence_index"]))

    flagged = [e for e in judged if e["judgement"] != "Supports"]
    clean = [e for e in judged if e["judgement"] == "Supports"]

    if flagged:
        lines.append("## Citations to review\n")
        for entry in flagged:
            lines.extend(_entry_block(entry))

    if other:
        lines.append("## Not judged\n")
        for entry in other:
            lines.append(f"### Sentence {entry['sentence_index'] + 1} — {entry['outcome']}\n")
            lines.append(f"> {entry['sentence']}\n")
            lines.append(f"Key `{entry['cite_key']}`"
                         + (f" → {entry['citation_source']}" if entry["citation_source"] else "")
                         + "\n")
            if entry.get("reliability_explanation"):
                lines.append(f"*{entry['reliability_explanation']}*\n")
            # retrieval_failed and call_failed carry an exception type; naming
            # it is the difference between "fix the prompt" and "the endpoint
            # was down".
            if entry.get("error_type"):
                lines.append(f"**Error:** `{entry['error_type']}`\n")
            if entry.get("raw"):
                # Only parse_failed's `raw` is an actual model reply; the
                # failure outcomes carry an exception message.
                label = ("Raw reply" if entry["outcome"] == "parse_failed"
                         else "Error detail")
                lines.append(f"<details><summary>{label}</summary>\n")
                lines.append(f"```\n{entry['raw'][:2000]}\n```\n")
                lines.append("</details>\n")
            lines.append("---\n")

    if clean:
        lines.append("## Verified\n")
        for entry in clean:
            tag = " [📌 Ground truth accepted during citation]" if entry.get("evidence_source") == "replayed" else ""
            lines.append(
                f"- Sentence {entry['sentence_index'] + 1} — `{entry['cite_key']}` "
                f"({entry['confidence']} confidence, evidence "
                f"{entry['evidence_sufficiency']}){tag}: {entry['sentence']}"
            )
        lines.append("")

    with atomic_write(path) as fh:
        fh.write("\n".join(lines))


# Long enough to judge the verdict against, short enough that a page of
# flagged citations stays readable.
_EVIDENCE_CHARS = 400


def _blockquote(text, limit) -> str:
    """*text* as a single-line Markdown blockquote, truncated to *limit*.

    A retrieved chunk carries newlines, and a bare ``> `` prefix would leave
    every line after the first outside the quote.
    """
    flat = _MULTI_SPACE_RE.sub(" ", str(text)).strip()
    if len(flat) > limit:
        flat = flat[:limit].rstrip() + "…"
    return f"> {flat}"


def _entry_block(entry) -> list:
    slots = entry.get("slots", {})
    block = [
        f"### Sentence {entry['sentence_index'] + 1} — {entry['judgement']}\n",
        f"> {entry['sentence']}\n",
        f"**Cited source:** {entry['citation_source']} (`{entry['cite_key']}`)\n",
        f"**Confidence:** {entry['confidence']} · "
        f"**Evidence sufficiency:** {entry['evidence_sufficiency']}\n",
    ]
    if entry.get("reliability_badge"):
        block.append(f"🛡️ **Scientific Reliability:** `{entry['reliability_badge']}` — {entry.get('reliability_explanation', '')}\n")
    if entry.get("secondhand_sources"):
        from research_assistant.audit.secondhand import format_secondhand_trace

        sh_md = format_secondhand_trace(entry.get("secondhand_sources"), markdown_links=True)
        if sh_md:
            block.append(f"🔗 **Secondhand attribution trace:** {sh_md}\n")
    if entry.get("source_assessment", {}).get("badge"):
        src = entry["source_assessment"]
        block.append(f"🏛️ **Source Quality:** `{src['badge']}` ({src.get('grade_label', '')}) · *{src.get('rationale', '')}*\n")
    if entry.get("evidence_source") == "replayed":
        block.append("📌 **Evidence source:** Ground truth accepted during citation.\n")
    if entry.get("escalated"):
        first_j = entry.get("first_judgement") or entry.get("first_pass_verdict") or "unknown"
        first_s = entry.get("first_sufficiency") or "unknown"
        block.append(f"↻ **Escalated:** first verdict {first_j} "
                     f"(sufficiency {first_s}) on the top hit; "
                     f"re-judged on {entry.get('evidence_hits', '?')} hits.\n")
    if entry.get("compound_sentence"):
        block.append("⚠ **Compound sentence:** two or more citations in one long sentence — "
                     "a lost sentence boundary? This verdict is about the combined claim.\n")
    if entry.get("rubric_mismatch"):
        detail = "; ".join(entry.get("rubric_violations") or []) or "aggregate did not follow the slots"
        block.append(f"⚠ **Rubric:** model said {entry['model_judgement']}; the rules derive "
                     f"{entry['judgement']} ({detail}).\n")
    if entry.get("span_verified") is False:
        block.append("⚠ **Supporting span not found verbatim in the evidence** — treat it as a paraphrase.\n")
    block.extend([
        "| Slot | Assertion | Verdict |",
        "|------|-----------|---------|",
    ])
    for name in ("finding", "scope", "strength"):
        slot = slots.get(name, {})
        block.append(
            f"| `{name}` | {slot.get('assertion', '—')} | {slot.get('verdict', '—')} |"
        )
    block.append("")
    # The chunk the verdict rests on. §9.2 promises the report names it, and
    # for "Does not support" — the most actionable verdict — supporting_span
    # is legitimately null, so without this the reader gets three assertions
    # and no evidence text at all.
    if entry.get("evidence"):
        block.append("**Evidence judged:**\n"
                     + _blockquote(entry["evidence"], _EVIDENCE_CHARS) + "\n")
    if entry.get("supporting_span"):
        block.append("**Supporting span:**\n"
                     + _blockquote(entry["supporting_span"], _EVIDENCE_CHARS) + "\n")
    block.append(f"**Reason:** {entry.get('reason', '')}\n")
    block.append("---\n")
    return block


def main():
    parser = argparse.ArgumentParser(
        description="Agent 8 — verify the citations in an already-cited draft."
    )
    parser.add_argument("--draft", required=True, help="Path to the cited draft (.txt).")
    parser.add_argument("--citations", default=None,
                        help="Path to _citations.json. Defaults to the draft's sibling.")
    parser.add_argument("--bib", default=None,
                        help="Optional path to a .bib bibliography file for pre-existing \\cite keys.")
    parser.add_argument("--top-k", type=int, default=None,
                        help=f"Chunks judged per source (default {JUDGEMENT_TOP_K}).")
    parser.add_argument("--concurrency", type=int, default=None,
                        help="Parallel worker count (default 1, or CITATION_VERIFY_CONCURRENCY).")
    args = parser.parse_args()

    report = verify_draft(args.draft, args.citations, args.top_k, concurrency=args.concurrency, bib_path=args.bib)
    totals = report["totals"]
    flagged = sum(
        totals.get(j, 0)
        for j in ("Contradicts", "Does not support", "Unclear / insufficient evidence")
    )
    logger.info(
        "Checked %d citation(s): %d judged, %d need review, %d not judged.",
        totals["total"], totals["judged"], flagged,
        totals["total"] - totals["judged"],
    )


if __name__ == "__main__":
    main()
