"""
Two-stage retrieval.

Stage 1 — cheap: rank documents by the similarity of their *summary* to the
query and keep the top DOC_SELECT_K; add up to DOC_FLAT_K papers behind the
best whole-corpus hybrid chunks that the summaries missed; then (if DOC_GATE)
let the LLM drop the ones that aren't plausibly relevant prior work.
Summaries alone missed most author-cited papers (22-30% on the shortlist);
the flat papers recover many of them (45-48%), and the gate keeps ~97% of
the cited papers it sees.

Stage 2 — expensive: hybrid chunk search, but only over the documents that
survived stage 1.

As the corpus grows this keeps the detailed reading bounded to a handful of
papers (at most SYNTHESIS_MAX_PAPERS) instead of the whole store.
"""

import concurrent.futures
import re
import time

from research_assistant.config import (
    EXCLUDED_FROM_EVIDENCE,
    HOSTED_BACKENDS,
    LLM_BACKEND,
    SUMMARY_COLLECTION_NAME,
    DOC_SELECT_K,
    DOC_FLAT_K,
    DOC_GATE,
    GATE_BATCHED,
    DEFAULT_TOP_K,
    CHAT_OLLAMA_OPTIONS,
    SYNTHESIS_MODE,
    SYNTHESIS_MAX_PAPERS,
    SYNTHESIS_PER_PAPER_CHUNKS,
    SYNTHESIS_PER_PAPER_MAX_CHARS,
    SYNTHESIS_TEMPERATURE,
    SYNTHESIS_OLLAMA_OPTIONS,
)
from research_assistant.prompts import (
    DOC_RELEVANCE_GATE,
    DOC_RELEVANCE_GATE_BATCH,
    SYNTHESIS_SYSTEM,
    PAPER_NOTES_USER,
    SYNTHESIS_USER,
)
from research_assistant.shared.db import check_embedder, load_search_resources, open_store
from research_assistant.shared.llm import chat
from research_assistant.shared.log import get_logger
from research_assistant.shared.search import (
    expand_neighbours,
    format_chunk_for_context,
    hybrid_search,
    rerank_candidates,
    supplement_intra_doc_lexical_hits,
)


logger = get_logger("retrieve")


# ─── Stage 1 ────────────────────────────────────────────────────────────────


def rank_documents(query: str, k: int = DOC_SELECT_K) -> list[dict]:
    """Nearest document summaries. Returns [{document, citation, summary, score}]."""

    from research_assistant.shared.llm import get_embeddings

    client = open_store()
    try:
        col = client.get_collection(SUMMARY_COLLECTION_NAME)
    except Exception:
        logger.warning("No summary collection yet — has anything been ingested?")
        return []
    check_embedder(col)

    n = col.count()
    if not n:
        return []

    res = col.query(
        query_embeddings=[get_embeddings().embed_query(query)],
        n_results=min(k, n),
        include=["documents", "metadatas", "distances"],
    )
    docs_batch = res.get("documents") or []
    metas_batch = res.get("metadatas") or []
    dists_batch = res.get("distances") or []
    if not docs_batch or not docs_batch[0]:
        return []
    out = []
    for summary, meta, dist in zip(
        docs_batch[0], metas_batch[0], dists_batch[0]
    ):
        out.append({
            "document": (meta or {}).get("document", "?"),
            "citation": (meta or {}).get("citation_source", ""),
            "summary": summary,
            "score": round(1.0 - dist, 4),
        })
    return out


def document_summaries(documents) -> dict[str, str]:
    """The ingest-time summary of each named document, keyed by document.
    One store read for the lot; a document without a summary is absent
    from the result, and no summary collection at all is an empty dict."""

    return {d: r["summary"] for d, r in summary_records(documents).items()}


def summary_records(documents) -> dict[str, dict]:
    """{document: {summary, citation}} for each named document that has a
    summary — what the gate and the shortlist need. One store read."""

    wanted = sorted({d for d in documents if d})
    if not wanted:
        return {}
    client = open_store()
    try:
        col = client.get_collection(SUMMARY_COLLECTION_NAME)
    except Exception:
        logger.warning("No summary collection yet — has anything been ingested?")
        return {}
    check_embedder(col)
    got = col.get(ids=[f"sum::{d}" for d in wanted], include=["documents", "metadatas"])
    out: dict[str, dict] = {}
    for text, meta in zip(got.get("documents") or [], got.get("metadatas") or []):
        doc = (meta or {}).get("document")
        if doc and text:
            out[doc] = {"summary": text, "citation": (meta or {}).get("citation_source", "")}
    return out


# Chunks scanned for the flat papers: enough that six distinct papers turn up
# even when one paper owns many of the top chunks. ~0.5 s on 157k chunks.
_FLAT_CHUNKS = 200


def flat_documents(query: str, k: int = DOC_FLAT_K, exclude=()) -> list[dict]:
    """The first k distinct papers behind a whole-corpus hybrid chunk search,
    `exclude` left out, as shortlist entries (summary and citation from the
    summary store, score None, source "flat"). A paper with no summary is
    skipped: the gate judges summaries."""

    collection, bm25, texts, metadatas = load_search_resources()
    hits = hybrid_search(
        query, collection, bm25, texts, metadatas,
        top_k=_FLAT_CHUNKS, exclude_docs=set(exclude),
        exclude_types=EXCLUDED_FROM_EVIDENCE,
    )
    docs = []
    seen_docs = set(exclude)
    for h in hits:
        d = (h.get("metadata") or {}).get("document")
        if d and d not in seen_docs:
            seen_docs.add(d)
            docs.append(d)
    records = summary_records(docs)
    out = []
    for d in docs:
        if d in records:
            out.append({"document": d, "citation": records[d]["citation"],
                        "summary": records[d]["summary"], "score": None, "source": "flat"})
            if len(out) == k:
                break
    return out


def shortlist_documents(query: str, k: int = DOC_SELECT_K, flat_k: int = DOC_FLAT_K) -> list[dict]:
    """Stage 1: summary top-k, then up to flat_k papers from flat search that
    are not already on it. Empty when the corpus is; a failed flat search
    leaves the summary shortlist as it is."""

    ranked = rank_documents(query, k)
    for r in ranked:
        r["source"] = "summary"
    if not ranked or flat_k <= 0:
        return ranked
    try:
        extra = flat_documents(query, flat_k, exclude={r["document"] for r in ranked})
    except Exception as e:                          # noqa: BLE001 — stage 1 still has the summaries
        logger.warning("Flat search for the shortlist failed (%s) — summaries only.", e)
        extra = []
    return ranked + extra


_VERDICT_RE = re.compile(r"^\s*(\d+)\s*[:.)\-]\s*(YES|NO)\b", re.I | re.M)


def parse_gate_verdicts(text: str, n: int):
    """Exactly one verdict per summary, indexed by number, or None.

    Same rule as Agent 5's batched citation-need check: a reply that cannot
    be aligned to its inputs is not partially trusted — it is discarded and
    the per-summary path runs.
    """
    found = {}
    for m in _VERDICT_RE.finditer(text or ""):
        idx = int(m.group(1))
        if idx in found:
            return None
        found[idx] = m.group(2).upper() == "YES"
    if set(found) != set(range(1, n + 1)):
        return None
    return [found[i] for i in range(1, n + 1)]


def _gate_one_by_one(query: str, ranked: list[dict], *, model: str | None = None,
                     backend: str | None = None) -> list[dict]:
    kept = []
    for r in ranked:
        try:
            ans = chat([{
                "role": "user",
                "content": DOC_RELEVANCE_GATE.format(query=query, summary=r["summary"]),
            }], model=model, backend=backend).content.strip().upper()
        except Exception as e:
            logger.warning("Gate call failed for %s: %s — keeping it.", r["document"], e)
            kept.append(r)
            continue
        if ans.startswith("Y"):
            kept.append(r)
    return kept


def gate_documents(query: str, ranked: list[dict], *, model: str | None = None,
                   backend: str | None = None) -> list[dict]:
    """Ask the LLM to keep only the summaries that could be relevant prior work."""
    kept = None
    if GATE_BATCHED and ranked:
        summaries = "\n\n".join(f"{i}. {r['summary']}" for i, r in enumerate(ranked, 1))
        try:
            reply = chat([{
                "role": "user",
                "content": DOC_RELEVANCE_GATE_BATCH.format(query=query, n=len(ranked), summaries=summaries),
            }], model=model, backend=backend).content
            verdicts = parse_gate_verdicts(reply, len(ranked))
        except Exception as e:
            logger.warning("Batched gate call failed: %s — falling back to per-summary calls.", e)
            verdicts = None
        if verdicts is None:
            logger.info("Batched gate reply could not be aligned to %d summaries — per-summary calls.", len(ranked))
        else:
            kept = [r for r, keep in zip(ranked, verdicts) if keep]
    if kept is None:
        kept = _gate_one_by_one(query, ranked, model=model, backend=backend)

    if not kept:
        logger.info("Gate rejected everything — falling back to the top summary.")
        return ranked[:1]
    logger.info("Gate kept %d/%d documents.", len(kept), len(ranked))
    return kept


# ─── Shortlist → keys → per-paper passages ──────────────────────────────────


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def dedupe_shortlist(ranked: list[dict]) -> list[dict]:
    """The same paper under two document keys (an arXiv copy and a DOI copy)
    must not take two slots. Keyed on the normalised title; the higher
    stage-1 score wins; order is score-descending. Flat-search entries have
    no score: they lose to a scored copy and follow the scored entries in
    the order they came."""

    def rank(r):
        s = r.get("score", 0)
        return (s is not None, s if s is not None else 0)

    best = {}
    for r in ranked:
        k = _norm_title(r.get("citation")) or r["document"]
        if k not in best or rank(r) > rank(best[k]):
            best[k] = r
    return sorted(best.values(), key=lambda r: (not rank(r)[0], -rank(r)[1]))


def assign_keys(selected: list[dict]) -> dict:
    """P1..Pn in shortlist order. Short keys are what a 5B model reproduces
    exactly, and what check_citation_keys() can verify."""
    keys = {}
    for i, r in enumerate(selected, 1):
        r["key"] = f"P{i}"
        keys[r["key"]] = r.get("citation") or r["document"]
    return keys


def effective_synthesis_per_paper_max_chars(backend: str | None = None) -> int:
    """Return per-paper passage character budget, scaling safely on hosted 32k+ backends."""
    if SYNTHESIS_PER_PAPER_MAX_CHARS != 5000:
        return SYNTHESIS_PER_PAPER_MAX_CHARS
    eff_backend = (backend or LLM_BACKEND or "").lower()
    if eff_backend in HOSTED_BACKENDS:
        return 12000
    return SYNTHESIS_PER_PAPER_MAX_CHARS


def passages_per_paper(query: str, selected: list[dict], per_paper: int) -> dict:
    """One restricted hybrid search per shortlisted paper, so every paper on
    the shortlist is read — the global top-k left four of six unread."""
    collection, bm25, texts, metadatas = load_search_resources()
    has_live_corpus = (collection is not None) or bool(texts)
    out = {}
    for r in selected:
        doc_set = {r["document"]}
        hits = hybrid_search(
            query, collection, bm25, texts, metadatas,
            top_k=per_paper, doc_filter=doc_set,
            exclude_types=EXCLUDED_FROM_EVIDENCE,
        )
        if has_live_corpus and hits:
            hits = supplement_intra_doc_lexical_hits(
                [query],
                doc_set,
                collection,
                texts,
                metadatas,
                hits,
                exclude_types=EXCLUDED_FROM_EVIDENCE,
                max_extra=2,
            )
        hits = rerank_candidates(query, hits, top_k=per_paper, claim_text=query)
        if has_live_corpus and hits:
            hits = expand_neighbours(
                hits,
                texts,
                metadatas,
                window=1,
            )
        for h in hits:
            h["key"] = r["key"]
        out[r["key"]] = hits
    return out


def format_passages(hits: list[dict], max_chars: int) -> str:
    parts, total = [], 0
    seen_pieces: set[str] = set()
    for h in hits:
        m = h.get("metadata") or {}
        primary_txt = format_chunk_for_context(h.get("text", ""), m)
        cb = str(h.get("context_before") or "").strip()
        ca = str(h.get("context_after") or "").strip()
        if cb or ca:
            pieces = [p for p in (cb, primary_txt, ca) if p and p not in seen_pieces]
            if not pieces and primary_txt:
                pieces = [primary_txt]
            for p in pieces:
                seen_pieces.add(p)
            body = "\n".join(pieces)
        else:
            if primary_txt:
                seen_pieces.add(primary_txt)
            body = primary_txt
        block = f"(p.{m.get('page_first', m.get('page', '?'))}, {m.get('section') or 'text'}) {body}"
        room = max_chars - total
        if room <= 0:
            break
        block = block[:room]
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


# ─── Stage 2 ────────────────────────────────────────────────────────────────



def deep_search(query: str, documents, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """Hybrid chunk search restricted to `documents`."""
    collection, bm25, texts, metadatas = load_search_resources()
    hits = hybrid_search(
        query, collection, bm25, texts, metadatas,
        top_k=top_k, doc_filter=set(documents),
    )
    return rerank_candidates(query, hits, top_k=top_k, claim_text=query)



# ─── Map: notes per paper ───────────────────────────────────────────────────


def paper_notes(query: str, key: str, title: str, hits: list[dict], *, model: str | None = None,
                backend: str | None = None):
    """One call over one paper's passages. Returns (notes, relevant)."""
    passages = format_passages(hits, effective_synthesis_per_paper_max_chars(backend))
    text = chat(
        [{"role": "system", "content": SYNTHESIS_SYSTEM},
         {"role": "user", "content": PAPER_NOTES_USER.format(query=query, key=key, title=title, passages=passages)}],
        temperature=SYNTHESIS_TEMPERATURE, options=CHAT_OLLAMA_OPTIONS,
        model=model, backend=backend,
    ).content.strip()
    relevant = not text.lower().startswith("not relevant")
    return text, relevant


# ─── Reduce: the synthesis ──────────────────────────────────────────────────


def synthesise(query: str, material: str, n: int, *, model: str | None = None,
               backend: str | None = None) -> str:
    return chat(
        [{"role": "system", "content": SYNTHESIS_SYSTEM},
         {"role": "user", "content": SYNTHESIS_USER.format(query=query, n=n, material=material)}],
        temperature=SYNTHESIS_TEMPERATURE, options=SYNTHESIS_OLLAMA_OPTIONS,
        model=model, backend=backend,
    ).content.strip()


_KEY_GROUP_RE = re.compile(r"\[(P\d+(?:\s*,\s*P\d+)*)\]")


def check_citation_keys(text: str, valid_keys):
    """Keys the synthesis cites, in first-use order, and the ones that are
    not on the shortlist — a 5B model can invent a [P7] as easily as a fact."""
    used = []
    for m in _KEY_GROUP_RE.finditer(text or ""):
        for k in re.split(r"\s*,\s*", m.group(1)):
            if k not in used:
                used.append(k)
    unknown = [k for k in used if k not in valid_keys]
    return used, unknown


# ─── End to end ─────────────────────────────────────────────────────────────


def research_answer(query: str, top_k: int = DEFAULT_TOP_K, mode: str | None = None, on_progress=None,
                    *, model: str | None = None, backend: str | None = None) -> dict | None:
    """Shortlist papers → read each one → synthesise, citing by key.

    Returns None when the corpus is empty. Otherwise a dict shaped as before
    (``suggestion`` / ``citations`` / ``passages`` / ``selected``) plus
    ``mode``, ``keys`` (key → title), ``notes`` (map_reduce only),
    ``unverified_citations`` (keys not on the shortlist), ``irrelevant_cited``
    and ``timings``. ``on_progress(stage, payload)`` is called with
    ``shortlist``, ``notes`` (once per paper) and ``synthesis``.

    ``model`` / ``backend`` pick the chat model for this run (the session's
    sidebar choice). They are passed down as arguments, never read from
    config, so two sessions with different models do not interfere and the
    notes threads below need no context propagation. None keeps the configured
    default.
    """
    mode = (mode or SYNTHESIS_MODE).lower()
    if mode not in ("map_reduce", "single"):
        logger.warning("Unknown synthesis mode %r — using map_reduce.", mode)
        mode = "map_reduce"

    def emit(stage, payload):
        if on_progress:
            try:
                on_progress(stage, payload)
            except Exception as exc:                # noqa: BLE001 — progress must never break the answer
                logger.debug("on_progress raised: %s", exc)

    t_start = time.perf_counter()
    ranked = shortlist_documents(query)
    if not ranked:
        from research_assistant.shared.metrics import record_metric

        record_metric(
            "retrieval",
            "research_answer",
            (time.perf_counter() - t_start) * 1000.0,
            ok=True,
            meta={"mode": mode, "docs_selected": 0, "hits": 0},
        )
        return None

    t0 = time.perf_counter()
    selected = gate_documents(query, ranked, model=model, backend=backend) if DOC_GATE else ranked
    selected = dedupe_shortlist(selected)
    if len(selected) > SYNTHESIS_MAX_PAPERS:
        logger.info("Reading %d of the %d papers the gate kept.", SYNTHESIS_MAX_PAPERS, len(selected))
        selected = selected[:SYNTHESIS_MAX_PAPERS]
    keys = assign_keys(selected)
    t_gate = time.perf_counter() - t0
    emit("shortlist", {"papers": [{"key": r["key"], "citation": keys[r["key"]]} for r in selected]})

    per_paper = SYNTHESIS_PER_PAPER_CHUNKS if mode == "map_reduce" else 2
    try:
        passages = passages_per_paper(query, selected, per_paper)
    except Exception as e:
        logger.warning("Per-paper retrieval unavailable (%s) — using summaries only.", e)
        passages = {}
    all_hits = [h for r in selected for h in passages.get(r["key"], [])]

    notes, t_map = [], 0.0
    if mode == "map_reduce":
        t0 = time.perf_counter()

        def _get_note(r):
            key, title = r["key"], keys[r["key"]]
            hits = passages.get(key) or []
            t1 = time.perf_counter()
            if hits:
                try:
                    text, relevant = paper_notes(query, key, title, hits, model=model, backend=backend)
                except Exception as e:
                    logger.warning("Notes failed for %s (%s) — using its summary.", key, e)
                    text, relevant, hits = r.get("summary", ""), True, []
            else:
                text, relevant = r.get("summary", ""), True
            return {"key": key, "document": r["document"], "citation": title, "notes": text,
                    "relevant": relevant, "passages_used": len(hits), "seconds": round(time.perf_counter() - t1, 1)}

        from research_assistant import config as _cfg
        effective_backend = (backend or getattr(_cfg, "LLM_BACKEND", "ollama") or "ollama").lower()
        workers = 1 if effective_backend == "ollama" else (min(len(selected), 8) if selected else 1)
        if workers <= 1:
            for r in selected:
                note = _get_note(r)
                notes.append(note)
                emit("notes", note)
        else:
            notes = [None] * len(selected)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                fut_to_idx = {executor.submit(_get_note, r): idx for idx, r in enumerate(selected)}
                for fut in concurrent.futures.as_completed(fut_to_idx):
                    idx = fut_to_idx[fut]
                    note = fut.result()
                    notes[idx] = note
                    emit("notes", note)

        t_map = time.perf_counter() - t0
        material = "\n\n".join(f"[{n['key']}] {n['citation']}\n{n['notes']}" for n in notes)
    else:
        blocks = []
        for r in selected:
            hits = passages.get(r["key"]) or []
            body = format_passages(hits, effective_synthesis_per_paper_max_chars(backend)) if hits else r.get("summary", "")
            blocks.append(f"[{r['key']}] {keys[r['key']]}\n{body}")
        material = "\n\n".join(blocks)

    emit("drafting", {"count": len(selected)})
    t0 = time.perf_counter()
    answer = synthesise(query, material, len(selected), model=model, backend=backend)
    t_reduce = time.perf_counter() - t0
    emit("synthesis", {"seconds": round(t_reduce, 1)})

    used, unknown = check_citation_keys(answer, set(keys))
    irrelevant = {n["key"] for n in notes if not n["relevant"]}
    citations = [keys[k] for k in used if k in keys]
    total_sec = time.perf_counter() - t_start

    from research_assistant.shared.metrics import record_metric

    record_metric(
        "retrieval",
        "research_answer",
        total_sec * 1000.0,
        ok=True,
        meta={
            "mode": mode,
            "docs_selected": len(selected),
            "hits": len(all_hits),
            "unverified_citations": len(unknown),
        },
    )

    return {
        "suggestion": answer,
        "citations": citations,
        "passages": all_hits,
        "selected": selected,
        "mode": mode,
        "keys": keys,
        "notes": notes,
        "unverified_citations": unknown,
        "irrelevant_cited": [k for k in used if k in irrelevant],
        "timings": {"gate": round(t_gate, 1), "map": round(t_map, 1), "reduce": round(t_reduce, 1),
                    "total": round(total_sec, 1)},
    }

