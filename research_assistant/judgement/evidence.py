"""Evidence assembly and preparation for citation judgement.

Provides hit assembly, neighbor chaining, context window sanity checks,
and escalation predicate checks for claim-evidence verification.
"""

from research_assistant import config as _config
from research_assistant.config import (
    EXCLUDED_FROM_EVIDENCE,
    JUDGEMENT_EVIDENCE_MAX_CHARS,
    JUDGEMENT_MODEL,
    JUDGEMENT_OLLAMA_OPTIONS,
    JUDGEMENT_SHORT_PAPER_MAX_CHARS,
    JUDGEMENT_SHORT_PAPER_MIN_CHARS,
    LLM_BACKEND,
    LLM_MODEL,
)
from research_assistant.shared.log import get_logger

logger = get_logger("judgement.evidence")

_HIT_SEPARATOR = "\n\n[…]\n\n"
_SKIP_FULLTEXT_SECTIONS = frozenset({"references", "bibliography", "acknowledgements", "acknowledgments"})
# Prompt template (~21.7k chars) + claim/context/output headroom (~6.3k chars)
_OLLAMA_OVERHEAD_CHARS = 28000


def effective_evidence_max_chars(
    requested_max_chars: int,
    *,
    llm_backend: str | None = None,
    num_ctx: int | None = None,
) -> int:
    """Return the safe evidence character cap for the active judgement backend.

    Hosted APIs (Gemini / OpenAI) have large context windows and honour
    *requested_max_chars* directly. Local Ollama models have a fixed ``num_ctx``
    and silently truncate on overflow, so they are capped to the remaining
    headroom inside ``0.9 * num_ctx``.
    """
    backend = (llm_backend or _config.LLM_BACKEND or "").lower()
    base_floor = max(1, int(_config.JUDGEMENT_EVIDENCE_MAX_CHARS or JUDGEMENT_EVIDENCE_MAX_CHARS))
    req = max(base_floor, int(requested_max_chars or base_floor))
    if backend == "ollama":
        ctx = int(num_ctx if num_ctx is not None else (_config.JUDGEMENT_OLLAMA_OPTIONS or {}).get("num_ctx", 24576))
        safe_chars = max(base_floor, int(ctx * 0.9 * 4) - _OLLAMA_OVERHEAD_CHARS)
        return min(req, safe_chars)
    return req


def _judgement_model() -> str:
    """The model that actually produces the verdicts."""
    return JUDGEMENT_MODEL or LLM_MODEL


def _warn_if_context_is_tight():
    """A local model with a small context truncates the prompt silently."""
    if LLM_BACKEND != "ollama":
        return
    from research_assistant.judgement.judge import PROMPT_TEMPLATE

    approx_tokens = len(PROMPT_TEMPLATE) // 4
    logger.warning(
        "Judging with local model %s. The prompt alone is ~%d tokens and "
        "num_ctx is set to %s — if the model cannot honour that, Ollama "
        "truncates the prompt tail (where the worked examples are) without "
        "raising, and verdicts degrade silently.",
        _judgement_model(),
        approx_tokens,
        JUDGEMENT_OLLAMA_OPTIONS.get("num_ctx"),
    )


def assemble_evidence(hits, max_chars: int) -> str:
    """The text the judge sees: each hit wrapped in its neighbours, hits in
    rank order, separated, de-duplicated (including overlapping neighbour
    chunks), capped from the tail so the top hit is never the one cut."""
    parts, seen_blocks, seen_pieces = [], set(), set()
    for h in hits:
        raw_pieces = [
            p
            for p in (
                h.get("context_before", ""),
                h.get("text", ""),
                h.get("context_after", ""),
            )
            if p
        ]
        if not raw_pieces:
            continue
        full_block = "\n".join(raw_pieces)
        if full_block in seen_blocks:
            continue
        seen_blocks.add(full_block)

        unique_pieces = [p for p in raw_pieces if p not in seen_pieces]
        if not unique_pieces:
            continue
        for p in unique_pieces:
            seen_pieces.add(p)
        parts.append("\n".join(unique_pieces))
    out = _HIT_SEPARATOR.join(parts)
    return out[:max_chars]


def _collect_document_chunks_ordered(
    doc_name: str,
    collection,
    texts,
    metadatas,
    *,
    exclude_types=None,
) -> list[tuple[int, str, dict]]:
    """Fetch all evidence-eligible chunks for *doc_name* in document reading order."""
    if not doc_name:
        return []
    excl = exclude_types if exclude_types is not None else EXCLUDED_FROM_EVIDENCE
    raw_rows: list[tuple[int, int, str, dict]] = []

    if collection is not None and hasattr(collection, "find_document_chunks"):
        try:
            rows = collection.find_document_chunks(doc_name, exclude_types=excl)
            if isinstance(rows, list) and rows:
                for pos, row in enumerate(rows):
                    if not isinstance(row, (tuple, list)) or len(row) < 3:
                        continue
                    seq, txt, meta = row[0], row[1], row[2]
                    if not txt or not str(txt).strip():
                        continue
                    m = meta if isinstance(meta, dict) else {"document": doc_name}
                    if excl and (m.get("type") in excl or m.get("stored_form") in excl):
                        continue
                    form_rank = 0 if (m.get("stored_form") or m.get("type") or "text_chunk") == "text_chunk" else 1
                    seq_int = seq if isinstance(seq, int) else pos
                    raw_rows.append((seq_int, form_rank, str(txt), m))
        except Exception as exc:
            logger.debug("find_document_chunks failed for %s: %s", doc_name, exc)

    if not raw_rows and isinstance(texts, list) and isinstance(metadatas, list) and texts and metadatas:
        limit = min(len(texts), len(metadatas))
        for idx in range(limit):
            m = metadatas[idx]
            if not isinstance(m, dict) or m.get("document") != doc_name:
                continue
            if excl and (m.get("type") in excl or m.get("stored_form") in excl):
                continue
            txt = texts[idx]
            if not txt or not str(txt).strip():
                continue
            seq_val = m.get("seq") if isinstance(m.get("seq"), int) else idx
            form_rank = 0 if (m.get("stored_form") or m.get("type") or "text_chunk") == "text_chunk" else 1
            raw_rows.append((seq_val, form_rank, str(txt), m))

    if not raw_rows and collection is not None and hasattr(collection, "get"):
        try:
            res = collection.get(where={"document": doc_name}, limit=200, include=["documents", "metadatas"])
            if isinstance(res, dict):
                docs_l = res.get("documents")
                metas_l = res.get("metadatas") or []
                if isinstance(docs_l, list) and docs_l:
                    for pos, txt in enumerate(docs_l):
                        if not txt or not str(txt).strip():
                            continue
                        m = metas_l[pos] if pos < len(metas_l) and isinstance(metas_l[pos], dict) else {"document": doc_name}
                        if excl and (m.get("type") in excl or m.get("stored_form") in excl):
                            continue
                        seq_val = m.get("seq") if isinstance(m.get("seq"), int) else pos
                        form_rank = 0 if (m.get("stored_form") or m.get("type") or "text_chunk") == "text_chunk" else 1
                        raw_rows.append((seq_val, form_rank, str(txt), m))
        except Exception as exc:
            logger.debug("collection.get full-doc fallback failed for %s: %s", doc_name, exc)

    if not raw_rows:
        return []

    raw_rows.sort(key=lambda r: (r[0], r[1]))
    # Exclude trailing references/acknowledgements when body chunks exist
    body_rows = [
        r for r in raw_rows
        if str((r[3] or {}).get("section") or "").strip().lower() not in _SKIP_FULLTEXT_SECTIONS
    ]
    chosen = body_rows if body_rows else raw_rows

    deduped: list[tuple[int, str, dict]] = []
    seen_txt: set[str] = set()
    for seq_val, _, txt, m in chosen:
        if txt in seen_txt:
            continue
        seen_txt.add(txt)
        deduped.append((seq_val, txt, m))
    return deduped


def load_short_paper_evidence(
    doc_name: str,
    collection,
    texts,
    metadatas,
    *,
    max_chars: int | None = None,
    min_chars: int | None = None,
    exclude_types=None,
) -> dict | None:
    """Return full ordered text for a short paper when it fits inside the active context budget.

    Returns a dict with ``evidence``, ``chunks``, ``chunk_count``, ``total_chars``,
    ``sections``, and ``pages``; or ``None`` if the document is too long, abstract-only
    (single chunk), or too short/mock-sized.
    """
    req_max = max_chars if max_chars is not None else _config.JUDGEMENT_SHORT_PAPER_MAX_CHARS
    if req_max <= 0:
        return None
    eff_max = effective_evidence_max_chars(req_max)
    min_c = min_chars if min_chars is not None else _config.JUDGEMENT_SHORT_PAPER_MIN_CHARS

    chunks = _collect_document_chunks_ordered(
        doc_name, collection, texts, metadatas, exclude_types=exclude_types
    )
    if len(chunks) < 2:
        return None

    full_text = "\n".join(txt for _, txt, _ in chunks)
    total_chars = len(full_text)
    if total_chars < min_c:
        return None
    if total_chars > eff_max:
        if total_chars <= req_max:
            logger.info(
                "Short-paper full-text mode skipped for %s (%d chars > active backend cap %d; raise CITATION_JUDGEMENT_NUM_CTX to enable)",
                doc_name, total_chars, eff_max,
            )
        return None

    sections = sorted({(m or {}).get("section") for _, _, m in chunks} - {None})
    pages = sorted({(m or {}).get("page") for _, _, m in chunks} - {None})
    chunk_hits = [
        {"chunk_index": seq, "text": txt, "metadata": m}
        for seq, txt, m in chunks
    ]
    return {
        "evidence": full_text,
        "chunks": chunk_hits,
        "chunk_count": len(chunks),
        "total_chars": total_chars,
        "sections": sections,
        "pages": pages,
    }


def needs_escalation(verdict: dict) -> bool:
    """The first verdict says it did not see enough — by its own sufficiency
    rating, or by landing on a judgement that more evidence could overturn."""
    return (
        verdict.get("evidence_sufficiency") != "sufficient"
        or verdict.get("judgement") in ("Unclear / insufficient evidence", "Does not support")
    )
