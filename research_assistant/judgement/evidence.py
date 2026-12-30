"""Evidence assembly and preparation for citation judgement.

Provides hit assembly, neighbor chaining, context window sanity checks,
and escalation predicate checks for claim-evidence verification.
"""

import os
import re

from research_assistant import config as _config
from research_assistant.config import (
    EXCLUDED_FROM_EVIDENCE,
    JUDGEMENT_EVIDENCE_MAX_CHARS,
    JUDGEMENT_MAX_FIGURE_IMAGES,
    JUDGEMENT_MODEL,
    JUDGEMENT_OLLAMA_OPTIONS,
    JUDGEMENT_SECTION_ESCALATE_MAX_CHARS,
    JUDGEMENT_SHORT_PAPER_MAX_CHARS,
    JUDGEMENT_SHORT_PAPER_MIN_CHARS,
    LLM_BACKEND,
    LLM_MODEL,
)
from research_assistant.shared.log import get_logger
from research_assistant.shared.search import (
    _TECH_TOKEN_RE,
    extract_salient_claim_terms,
    format_chunk_for_context,
    resolve_chunk_vlm_readout,
)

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
        primary_txt = format_chunk_for_context(h.get("text", ""), h.get("metadata"))
        raw_pieces = [
            p
            for p in (
                h.get("context_before", ""),
                primary_txt,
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

    formatted_chunks = [
        (seq, format_chunk_for_context(txt, m), m)
        for seq, txt, m in chunks
    ]
    full_text = "\n".join(txt for _, txt, _ in formatted_chunks)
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

    sections = sorted({(m or {}).get("section") for _, _, m in formatted_chunks} - {None})
    pages = sorted({(m or {}).get("page") for _, _, m in formatted_chunks} - {None})
    chunk_hits = [
        {"chunk_index": seq, "text": txt, "metadata": m}
        for seq, txt, m in formatted_chunks
    ]
    return {
        "evidence": full_text,
        "chunks": chunk_hits,
        "chunk_count": len(chunks),
        "total_chars": total_chars,
        "sections": sections,
        "pages": pages,
    }


_ARTIFACT_MENTION_RE = re.compile(
    r"\b(?P<kind>fig(?:ure)?s?|tab(?:le)?s?)\.?\s*(?P<num>(?:s\s*)?\d+[a-z]?)\b",
    re.IGNORECASE,
)
_FIG_SUBPANEL_DIRECT_RE = re.compile(
    r"\bfig(?:ure)?s?\.?\s*(?P<base>(?:s\s*)?\d+)\s*"
    r"(?:\(\s*(?P<paren>[a-h](?:\s*(?:,|and|&|[–—\-])\s*[a-h])*)\s*\)"
    r"|(?P<inline>[a-h])(?:\s*(?:,|and|&|[–—\-])\s*(?P<inline2>[a-h]))?\b"
    r"|[,;:]?\s*panels?\s*\(?\s*(?P<panel_kw>[a-h])\s*\)?\b)",
    re.IGNORECASE,
)
_FRAMING_SECTION_NAMES = frozenset({
    "abstract", "introduction", "background", "related_work", "overview",
    "references", "bibliography", "acknowledgements", "acknowledgments",
})


def _extract_artifact_mentions(texts_to_scan: list[str]) -> list[tuple[str, str]]:
    """Extract ordered unique ``('figure' | 'table', '<normalized_num>')`` mentions (e.g. ``('table', '2')``)."""
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for block in texts_to_scan:
        if not block:
            continue
        for m in _ARTIFACT_MENTION_RE.finditer(block):
            raw_kind = m.group("kind").lower()
            kind = "table" if raw_kind.startswith("tab") else "figure"
            raw_num = re.sub(r"\s+", "", m.group("num").lower())
            # Strip trailing sub-panel letter ('2a' -> also match '2')
            base_num = re.sub(r"([0-9])[a-z]$", r"\1", raw_num)
            for candidate_num in dict.fromkeys((raw_num, base_num)):
                pair = (kind, candidate_num)
                if pair not in seen:
                    seen.add(pair)
                    found.append(pair)
    return found


def _expand_panel_letters(spec: str) -> list[str]:
    letters: list[str] = []
    clean = (spec or "").strip().lower()
    if not clean:
        return letters
    for part in re.split(r"(?:,|and|&)", clean):
        tok = part.strip(" ()")
        if not tok:
            continue
        m_rng = re.match(r"^([a-h])\s*[–—\-]\s*([a-h])$", tok)
        if m_rng:
            start_o, end_o = ord(m_rng.group(1)), ord(m_rng.group(2))
            if start_o <= end_o and (end_o - start_o) <= 5:
                for code in range(start_o, end_o + 1):
                    letters.append(chr(code))
            continue
        if len(tok) == 1 and "a" <= tok <= "h":
            letters.append(tok)
    return letters


def _extract_figure_subpanel_mentions(texts_to_scan: list[str]) -> dict[str, list[str]]:
    """Map figure numbers to explicitly referenced sub-panel letters (e.g. ``{'3': ['b']}``)."""
    by_fig: dict[str, list[str]] = {}
    for block in texts_to_scan:
        if not block:
            continue
        for m in _FIG_SUBPANEL_DIRECT_RE.finditer(block):
            base_num = re.sub(r"\s+", "", m.group("base").lower())
            candidates: list[str] = []
            if m.group("paren"):
                candidates.extend(_expand_panel_letters(m.group("paren")))
            if m.group("inline"):
                if m.group("inline2"):
                    raw_span = block[m.start("inline") : m.end("inline2")]
                    candidates.extend(_expand_panel_letters(raw_span))
                else:
                    candidates.append(m.group("inline").lower())
            if m.group("panel_kw"):
                candidates.append(m.group("panel_kw").lower())
            if candidates:
                bucket = by_fig.setdefault(base_num, [])
                for c_let in candidates:
                    if c_let not in bucket:
                        bucket.append(c_let)
    return by_fig


def _chunk_matches_artifact(txt: str, meta: dict, kind: str, num: str) -> bool:
    stored = str(meta.get("stored_form") or meta.get("type") or "").lower()
    sec = str(meta.get("section") or "").lower()
    is_artifact_chunk = stored in ("caption", "table") or sec in ("caption", "table") or bool(meta.get("figure_label"))
    if not is_artifact_chunk:
        return False
    label_hay = f"{meta.get('figure_label') or ''} {meta.get('section_raw') or ''} {(txt or '')[:140]}"
    prefix_pat = r"tab(?:le)?" if kind == "table" else r"fig(?:ure)?"
    pat = re.compile(rf"\b{prefix_pat}\.?\s*{re.escape(num)}(?![0-9])", re.IGNORECASE)
    return bool(pat.search(label_hay))


def supplement_referenced_artifacts(
    hits: list[dict],
    claim_text: str,
    doc_name: str,
    collection,
    texts,
    metadatas,
    *,
    scan_top_k: int = 3,
    max_artifacts: int = 3,
    exclude_types=None,
) -> list[dict]:
    """Deterministically pull Figure/Table chunks referenced by *claim_text* or top retrieved prose chunks."""
    if not hits or not doc_name:
        return hits
    scan_blocks = [claim_text or ""]
    for h in hits[: max(1, scan_top_k)]:
        scan_blocks.append(str(h.get("text") or ""))
        scan_blocks.append(str(h.get("context_before") or ""))
        scan_blocks.append(str(h.get("context_after") or ""))

    mentions = _extract_artifact_mentions(scan_blocks)

    all_chunks = _collect_document_chunks_ordered(
        doc_name, collection, texts, metadatas, exclude_types=exclude_types
    )
    if not all_chunks:
        return hits

    existing_texts = set()
    has_existing_artifact = False
    for h in hits:
        hm = h.get("metadata") or {}
        h_sf = str(hm.get("stored_form") or hm.get("type") or "").lower()
        h_sec = str(hm.get("section") or "").lower()
        if h_sf in ("table", "caption") or h_sec in ("table", "caption") or hm.get("figure_label"):
            has_existing_artifact = True
        for field_k in ("text", "context_before", "context_after"):
            val = str(h.get(field_k) or "").strip()
            if val:
                existing_texts.add(val)

    injected: list[dict] = []
    for kind, num in mentions:
        for seq_val, c_txt, c_meta in all_chunks:
            if not _chunk_matches_artifact(c_txt, c_meta or {}, kind, num):
                continue
            formatted = format_chunk_for_context(c_txt, c_meta)
            if c_txt in existing_texts or formatted in existing_texts:
                continue
            existing_texts.add(c_txt)
            existing_texts.add(formatted)
            injected.append({
                "chunk_index": seq_val,
                "text": c_txt,
                "metadata": c_meta or {"document": doc_name},
            })
            if len(injected) >= max_artifacts:
                break
        if len(injected) >= max_artifacts:
            break

    # Fallback: when a quantitative/tabular claim does not explicitly name "Table N" or "Fig. N",
    # rescue at most one high-overlap table/caption chunk matching numeric/technical claim tokens.
    if not injected and not mentions and not has_existing_artifact and claim_text:
        salient_terms = [t.lower() for t in extract_salient_claim_terms(claim_text, max_terms=14)]
        quant_tokens = [
            m.group(0).strip(".,;:()").lower()
            for m in _TECH_TOKEN_RE.finditer(claim_text)
            if any(ch.isdigit() for ch in m.group(0)) and len(m.group(0).strip()) >= 2
        ]
        if salient_terms and quant_tokens:
            best_art: tuple[float, int, str, dict] | None = None
            for seq_val, c_txt, c_meta in all_chunks:
                cm = c_meta or {}
                c_sf = str(cm.get("stored_form") or cm.get("type") or "").lower()
                c_sec = str(cm.get("section") or "").lower()
                if not (c_sf in ("table", "caption") or c_sec in ("table", "caption") or cm.get("figure_label")):
                    continue
                formatted = format_chunk_for_context(c_txt, cm)
                if c_txt in existing_texts or formatted in existing_texts:
                    continue
                hay_low = formatted.lower()
                q_hits = sum(1 for qt in quant_tokens if qt in hay_low)
                s_hits = sum(1 for st in salient_terms if st in hay_low)
                if q_hits >= 1 and s_hits >= max(2, min(4, len(salient_terms) // 3)):
                    score_art = (q_hits / len(quant_tokens)) + (s_hits / len(salient_terms))
                    if best_art is None or score_art > best_art[0]:
                        best_art = (score_art, seq_val, c_txt, cm)
            if best_art is not None:
                _, b_seq, b_txt, b_meta = best_art
                injected.append({
                    "chunk_index": b_seq,
                    "text": b_txt,
                    "metadata": b_meta or {"document": doc_name},
                })

    if not injected:
        return hits

    insert_at = min(len(hits), max(1, scan_top_k))
    return list(hits[:insert_at]) + injected + list(hits[insert_at:])


def load_best_section_evidence(
    doc_name: str,
    seed_hits: list[dict],
    collection,
    texts,
    metadatas,
    *,
    claim_text: str = "",
    max_chars: int | None = None,
    exclude_types=None,
) -> dict | None:
    """Assemble full reading-order prose + referenced artifacts of the highest-ranked body section for Pass-3 escalation."""
    if not doc_name or not seed_hits:
        return None
    req_max = max_chars if max_chars is not None else getattr(_config, "JUDGEMENT_SECTION_ESCALATE_MAX_CHARS", JUDGEMENT_SECTION_ESCALATE_MAX_CHARS)
    if req_max <= 0:
        return None
    eff_max = effective_evidence_max_chars(req_max)

    all_chunks = _collect_document_chunks_ordered(
        doc_name, collection, texts, metadatas, exclude_types=exclude_types
    )
    if len(all_chunks) < 2:
        return None

    # Choose the highest-ranked non-framing section_raw or section from seed_hits
    target_sec_raw = ""
    target_sec_kind = ""
    for h in seed_hits:
        m = h.get("metadata") or {}
        stored = str(m.get("stored_form") or m.get("type") or "text_chunk").lower()
        if stored in ("caption", "table", "footnote"):
            continue
        sec_k = str(m.get("section") or "").strip().lower()
        sec_r = str(m.get("section_raw") or "").strip()
        if sec_k and sec_k not in _FRAMING_SECTION_NAMES:
            target_sec_raw = sec_r
            target_sec_kind = sec_k
            break
    if not target_sec_kind and not target_sec_raw:
        top_m = (seed_hits[0].get("metadata") or {})
        target_sec_raw = str(top_m.get("section_raw") or "").strip()
        target_sec_kind = str(top_m.get("section") or "").strip().lower()

    section_rows: list[tuple[int, str, dict]] = []
    for seq_val, txt, m in all_chunks:
        meta = m or {}
        stored = str(meta.get("stored_form") or meta.get("type") or "text_chunk").lower()
        if stored in ("caption", "table"):
            continue
        sec_r = str(meta.get("section_raw") or "").strip()
        sec_k = str(meta.get("section") or "").strip().lower()
        if target_sec_raw and sec_r == target_sec_raw:
            section_rows.append((seq_val, txt, meta))
        elif not target_sec_raw and target_sec_kind and sec_k == target_sec_kind:
            section_rows.append((seq_val, txt, meta))

    if not section_rows and target_sec_kind:
        section_rows = [
            (seq_val, txt, m or {})
            for seq_val, txt, m in all_chunks
            if str((m or {}).get("section") or "").strip().lower() == target_sec_kind
            and str((m or {}).get("stored_form") or (m or {}).get("type") or "text_chunk").lower() not in ("caption", "table")
        ]

    if not section_rows:
        return None

    blocks = [format_chunk_for_context(txt, m) for _, txt, m in section_rows]
    mentions = _extract_artifact_mentions([claim_text] + [txt for _, txt, _ in section_rows])
    seen_art = set(blocks)
    for kind, num in mentions:
        for _, c_txt, c_meta in all_chunks:
            if _chunk_matches_artifact(c_txt, c_meta or {}, kind, num):
                fmt = format_chunk_for_context(c_txt, c_meta)
                if fmt not in seen_art:
                    seen_art.add(fmt)
                    blocks.append(fmt)

    assembled = "\n\n".join(b for b in blocks if b)[:eff_max]
    if not assembled.strip():
        return None
    sections = sorted({(m or {}).get("section") for _, _, m in section_rows} - {None})
    pages = sorted({(m or {}).get("page") for _, _, m in section_rows} - {None})
    return {
        "evidence": assembled,
        "chunk_count": len(blocks),
        "sections": sections,
        "pages": pages,
    }


_PLOT_CLAIM_CUE_RE = re.compile(
    r"\b(?:fig(?:ure)?s?\.?\s*(?:s\s*)?\d+|panel\s*\(?[a-z]\)|inset|plot(?:s|ted)?|curve(?:s)?|"
    r"graph(?:s)?|chart(?:s)?|histogram(?:s)?|heatmap(?:s)?|spectr(?:um|a)|micrograph(?:s)?|"
    r"phase\s+diagram|kaplan[\s\-–]meier|roc\s+curve|plateau(?:s|ed)?|saturat(?:es|ed|ion)|"
    r"peak(?:s|ed)?|slope(?:s)?|error\s+bars?)\b",
    re.IGNORECASE,
)


def is_figure_or_plot_claim(claim_text: str | None) -> bool:
    """Return True when *claim_text* explicitly references a figure/panel or quantitative plot feature."""
    if not claim_text:
        return False
    return bool(_PLOT_CLAIM_CUE_RE.search(str(claim_text)))


def should_hydrate_missing_figure_vlm() -> bool:
    """Return True when live judgement should lazily hydrate uncached figure VLM readouts."""
    if bool(getattr(_config, "JUDGEMENT_ON_DEMAND_FIGURE_VLM", False)):
        return True
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    return bool(getattr(_config, "FIGURE_VLM_ENABLED", False))


def collect_evidence_figure_images(
    hits: list[dict] | None,
    claim_text: str = "",
    *,
    max_images: int | None = None,
    hydrate_missing_vlm: bool = False,
    include_top_figure_hits: bool = True,
) -> list[dict]:
    """Resolve up to *max_images* verified on-disk figure crops from *hits* for multimodal judgement.

    Prioritizes figures explicitly named in *claim_text* (e.g., ``Fig. 3b``), attaches high-res
    sub-panel zoom crops when a specific panel letter is cited and bounding boxes exist, and
    optionally hydrates missing VLM readouts into ``figure_vlm_cache/`` on demand.
    """
    if not hits:
        return []
    cap = (
        int(getattr(_config, "JUDGEMENT_MAX_FIGURE_IMAGES", JUDGEMENT_MAX_FIGURE_IMAGES))
        if max_images is None
        else int(max_images)
    )
    if cap <= 0:
        return []

    explicit_figs = [
        num for kind, num in _extract_artifact_mentions([claim_text or ""]) if kind == "figure"
    ]
    subpanels_by_fig = _extract_figure_subpanel_mentions([claim_text or ""])
    for fig_num in subpanels_by_fig:
        if fig_num not in explicit_figs:
            explicit_figs.append(fig_num)
    allow_ranked_figs = bool(include_top_figure_hits or is_figure_or_plot_claim(claim_text))

    tier1: list[tuple[dict, dict, str]] = []
    tier2: list[tuple[dict, dict, str]] = []
    seen_abs: set[str] = set()

    for h in hits:
        meta = h.get("metadata")
        if not isinstance(meta, dict):
            continue
        if str(meta.get("figure_kind") or "").strip().lower() == "table":
            continue
        img_rel = str(meta.get("image_path") or "").strip()
        if not img_rel:
            continue
        abs_img = img_rel if os.path.isabs(img_rel) else os.path.join(_config.IMAGES_DIR, img_rel)
        if not os.path.isfile(abs_img) or abs_img in seen_abs:
            continue

        txt = str(h.get("text") or "")
        matched_explicit = any(_chunk_matches_artifact(txt, meta, "figure", num) for num in explicit_figs)
        if matched_explicit:
            seen_abs.add(abs_img)
            tier1.append((h, meta, abs_img))
        elif allow_ranked_figs:
            seen_abs.add(abs_img)
            tier2.append((h, meta, abs_img))

    chosen = (tier1 + tier2)[:cap]
    out: list[dict] = []
    seen_out_abs: set[str] = set()
    for h, meta, abs_img in chosen:
        if len(out) >= cap:
            break
        if hydrate_missing_vlm and not resolve_chunk_vlm_readout(meta):
            try:
                from research_assistant.shared.figure_agent import extract_figure_readout

                an = extract_figure_readout(
                    abs_img,
                    caption=str(h.get("text") or ""),
                    citing_sentences=[claim_text] if claim_text else None,
                )
                if an is not None:
                    ro = an.format_readout()
                    if ro:
                        meta["vlm_readout"] = ro
            except Exception as exc:
                logger.debug("On-demand VLM readout skipped for %s: %s", abs_img, exc)

        base_label = str(meta.get("figure_label") or meta.get("section_raw") or "Figure").strip()
        page_num = meta.get("page") if meta.get("page") is not None else meta.get("page_first")
        if abs_img not in seen_out_abs:
            seen_out_abs.add(abs_img)
            out.append({
                "label": base_label,
                "image_path": str(meta.get("image_path") or ""),
                "abs_path": abs_img,
                "page": page_num,
            })

        if subpanels_by_fig and len(out) < cap:
            txt = str(h.get("text") or "")
            matched_panels: list[str] = []
            for base_num, p_letters in subpanels_by_fig.items():
                if _chunk_matches_artifact(txt, meta, "figure", base_num):
                    for pl in p_letters:
                        if pl not in matched_panels:
                            matched_panels.append(pl)
            if matched_panels:
                from research_assistant.shared.figure_agent import crop_subpanel_zoom

                for pid in matched_panels:
                    if len(out) >= cap:
                        break
                    zoom_abs = crop_subpanel_zoom(abs_img, pid, images_dir=_config.IMAGES_DIR)
                    if zoom_abs and os.path.isfile(zoom_abs) and zoom_abs not in seen_out_abs:
                        seen_out_abs.add(zoom_abs)
                        try:
                            rel_zoom = (
                                os.path.relpath(zoom_abs, _config.IMAGES_DIR)
                                if os.path.commonpath([os.path.abspath(zoom_abs), os.path.abspath(_config.IMAGES_DIR)])
                                == os.path.abspath(_config.IMAGES_DIR)
                                else zoom_abs
                            )
                        except ValueError:
                            rel_zoom = zoom_abs
                        out.append({
                            "label": f"{base_label} (panel {pid} zoom)",
                            "image_path": rel_zoom,
                            "abs_path": zoom_abs,
                            "page": page_num,
                            "subpanel": pid,
                        })
    return out


def needs_escalation(verdict: dict) -> bool:
    """The first verdict says it did not see enough — by its own sufficiency
    rating, or by landing on a judgement that more evidence could overturn."""
    return (
        verdict.get("evidence_sufficiency") != "sufficient"
        or verdict.get("judgement") in ("Unclear / insufficient evidence", "Does not support")
    )
