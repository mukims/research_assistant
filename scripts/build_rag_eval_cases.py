#!/usr/bin/env python3
"""Deterministically build expanded RAG evaluation datasets across all 4 RAG surfaces.

Zero LLM calls (no synthetic LLM circularity) and strictly read-only on LanceDB.
Generates four committed JSONL benchmark files in ``research_assistant/eval/cases/``:
  1. ``doc_retrieval_expanded.jsonl`` — Multi-domain open-corpus document retrieval
     cases mined from local GROBID TEIs (capped per seed so no single paper dominates,
     disjoint from the 3 legacy ``citer_*.jsonl`` seeds).
  2. ``passage_verified_v5.jsonl`` — Decisive ``span_verified=True`` claim-evidence
     pairs mined from saved manuscript audits and resolved to exact LanceDB chunks
     (tagged by prose vs. table/caption/formula/footnote/VLM modality, disjoint from
     ``human.jsonl``).
  3. ``synthesis_rag_cases.jsonl`` — 18 multi-paper Literature Synthesis benchmark
     queries spanning Quantum/Condensed-Matter, Materials Discovery, and AI/LLMs,
     each paired with verified in-corpus target paper clusters.
  4. ``chat_multiturn_cases.jsonl`` — 14 three-turn Research Chat scenarios testing
     anchor retrieval, pronoun/anaphoric follow-up query condensation, focus-paper
     retention, and multi-paper contradiction/gap synthesis.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
from typing import Any

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from research_assistant import config
from research_assistant.eval.citer_gold import CASES_DIR, _short, _stem, cited_records, load_cases
from research_assistant.eval.rag_metrics import DECISIVE_JUDGEMENTS
from research_assistant.shared.seed_audit import (
    _load_downloaded_manifest,
    _match_downloaded_paper,
    extract_seed_citation_claims,
    find_tei_for_seed,
)

HUMAN_CASES_PATH = os.path.join(_REPO_ROOT, "research_assistant", "judgement", "cases", "human.jsonl")
_NORM_RE = re.compile(r"[^a-z0-9]+")
_LEGACY_SEED_STEMS = frozenset({"arxiv_2007.12504", "arxiv_2108.10114", "nature12952", "doi_10.1038_nature12952"})

# Seed domain classification rules (matched on filename stem or seed title keywords)
_SEED_DOMAIN_OVERRIDES: dict[str, str] = {
    "arxiv_2608.11415": "ai_llms_and_cs",
    "doi_10.1038_s41586-026-11044-y": "ai_llms_and_cs",
    "arxiv_2511.07448": "ai_llms_and_cs",
    "doi_10.1007_s10462-024-10888-y": "ai_llms_and_cs",
    "doi_10.48550_arxiv.2210.17323": "ai_llms_and_cs",
    "arxiv_2612.15100": "ai_llms_and_cs",
    "arxiv_1712.08266": "ai_llms_and_cs",
    "file_9e7e59561fdb5f32": "ai_llms_and_cs",
    "arxiv_2502.17119": "ai_llms_and_cs",
    "doi_10.1038_s41586-023-06735-9": "materials_and_chemistry",
    "doi_10.1038_s41586-023-06734-w": "materials_and_chemistry",
    "file_869dabfd8f8209c5": "materials_and_chemistry",
    "doi_10.1038_s41524-022-00696-9": "materials_and_chemistry",
    "doi_10.33774_coe-2025-9w4ph": "materials_and_chemistry",
    "doi_10.1038_s41699-026-00715-z": "materials_and_chemistry",
    "doi_10.1038_s41699-026-00680-7": "materials_and_chemistry",
    "file_351aacb8ad1d532c": "materials_and_chemistry",
    "doi_10.1021_acsomega.6c07967": "materials_and_chemistry",
    "arxiv_1706.08663": "materials_and_chemistry",
    "arxiv_0707.2164": "materials_and_chemistry",
    "doi_10.1088_1361-651x_ad9d63": "materials_and_chemistry",
}


def _norm(text: str) -> str:
    return _NORM_RE.sub(" ", (text or "").lower()).strip()


def _base_seed_stem(path_or_name: str) -> str:
    stem = os.path.splitext(os.path.basename(path_or_name))[0].lower()
    stem = re.sub(r"_[0-9]+$", "", stem)
    stem = re.sub(r"v[0-9]+$", "", stem)
    return stem


def classify_domain(seed_name: str, text_hint: str = "") -> str:
    stem = _base_seed_stem(seed_name)
    for prefix, dom in _SEED_DOMAIN_OVERRIDES.items():
        if stem == prefix or stem.startswith(prefix):
            return dom
    low = f"{stem} {text_hint}".lower()
    if any(k in low for k in ("language model", "llm", "transformer", "neural network", "agent", "benchmark", "dictionary", "reinforcement")):
        return "ai_llms_and_cs"
    if any(k in low for k in ("material", "synthesis", "inorganic", "crystal", "thermoelectric", "exfoliation", "electrolyte", "supercapacitor", "corrosion", "alloy", "catalyst")):
        return "materials_and_chemistry"
    return "quantum_and_condensed_matter"


def load_lancedb_corpus_tables() -> tuple[dict[str, list[dict[str, Any]]], set[str], dict[str, str]]:
    """Load v5 chunk rows grouped by document, v3 document set, and v5 {doc: citation_source}."""
    import lancedb

    db = lancedb.connect(config.LANCEDB_PATH)
    t5 = db.open_table("physics_papers_v5")
    arr5 = (
        t5.search()
        .select(["document", "citation_source", "stored_form", "section", "seq", "text", "metadata_json"])
        .limit(350000)
        .to_arrow()
    )
    v5_by_doc: dict[str, list[dict[str, Any]]] = {}
    doc_to_cite: dict[str, str] = {}
    for doc, cs, sf, sec, seq, txt, mj in zip(
        arr5["document"].to_pylist(),
        arr5["citation_source"].to_pylist(),
        arr5["stored_form"].to_pylist(),
        arr5["section"].to_pylist(),
        arr5["seq"].to_pylist(),
        arr5["text"].to_pylist(),
        arr5["metadata_json"].to_pylist(),
    ):
        if not doc:
            continue
        if doc not in doc_to_cite:
            doc_to_cite[doc] = str(cs or "")
        meta_extra: dict[str, Any] = {}
        if mj:
            try:
                parsed = json.loads(mj)
                if isinstance(parsed, dict):
                    meta_extra = parsed
            except Exception:
                pass
        v5_by_doc.setdefault(doc, []).append({
            "seq": int(seq or 0),
            "stored_form": str(sf or "text_chunk"),
            "section": str(sec or ""),
            "text": str(txt or ""),
            "norm_text": _norm(str(txt or "")),
            "meta": meta_extra,
        })

    v3_docs: set[str] = set()
    try:
        t3 = db.open_table("physics_papers_v3")
        arr3 = t3.search().select(["document"]).limit(300000).to_arrow()
        v3_docs = {d for d in arr3["document"].to_pylist() if d}
    except Exception:
        pass

    return v5_by_doc, v3_docs, doc_to_cite


def build_expanded_doc_retrieval_cases(
    v5_docs: set[str],
    v3_docs: set[str],
    manifest: dict[str, Any],
    max_per_seed: int = 24,
    max_seeds: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Mine diverse GROBID TEI seed manuscripts for clean author-cited open-corpus queries."""
    legacy_cases = load_cases()
    legacy_norms = {_norm(c["sentence"]) for c in legacy_cases}

    raw_pdfs = sorted(
        glob.glob(os.path.join(config.RAW_DIR, "*.pdf"))
        + glob.glob(os.path.join(config.RAW_DIR, "processed", "*.pdf"))
    )
    seen_base_stems: set[str] = set(_LEGACY_SEED_STEMS)
    seed_pools: list[tuple[str, str, str, list[dict[str, Any]], list[str]]] = []

    for pdf_path in raw_pdfs:
        b_stem = _base_seed_stem(pdf_path)
        if b_stem in seen_base_stems:
            continue
        # Skip duplicate numbered uploads like arxiv_2608.11188v1_2.pdf
        raw_stem = os.path.splitext(os.path.basename(pdf_path))[0]
        if re.search(r"v\d+_\d+$", raw_stem):
            continue
        tei = find_tei_for_seed(pdf_path)
        if not tei:
            continue
        try:
            claims = extract_seed_citation_claims(tei)
            recs = cited_records(claims, os.path.basename(pdf_path), manifest)
        except Exception:
            continue

        # Keep only records whose cited document actually exists in physics_papers_v5
        valid_recs: list[dict[str, Any]] = []
        all_cited_in_corpus: set[str] = set()
        for r in recs:
            in_v5 = [d for d in r["author_documents"] if d in v5_docs]
            if not in_v5:
                continue
            if _norm(r["sentence"]) in legacy_norms:
                continue
            r_copy = dict(r)
            r_copy["author_documents"] = in_v5
            r_copy["in_v3"] = all(d in v3_docs for d in in_v5)
            valid_recs.append(r_copy)
            all_cited_in_corpus.update(in_v5)

        if len(valid_recs) >= 6:
            seen_base_stems.add(b_stem)
            sample_hint = " ".join(x["sentence"] for x in valid_recs[:5])
            dom = classify_domain(pdf_path, sample_hint)
            seed_pools.append((dom, raw_stem, os.path.basename(pdf_path), valid_recs, sorted(all_cited_in_corpus)))

    # Select balanced seeds across the 3 domains, preferring rich in-corpus reference coverage
    by_dom: dict[str, list[tuple[str, str, str, list[dict[str, Any]], list[str]]]] = {}
    for entry in seed_pools:
        by_dom.setdefault(entry[0], []).append(entry)
    for dom in by_dom:
        # Deprioritize giant textbook file_9e7e59561fdb5f32 unless needed, sort others by count desc
        by_dom[dom].sort(key=lambda x: (0 if "9e7e5956" in x[1] else 1, len(x[3])), reverse=True)

    selected_seeds: list[tuple[str, str, str, list[dict[str, Any]], list[str]]] = []
    round_idx = 0
    dom_order = ("ai_llms_and_cs", "materials_and_chemistry", "quantum_and_condensed_matter")
    while len(selected_seeds) < max_seeds:
        added_any = False
        for dom in dom_order:
            bucket = by_dom.get(dom) or []
            if round_idx < len(bucket) and len(selected_seeds) < max_seeds:
                selected_seeds.append(bucket[round_idx])
                added_any = True
        if not added_any:
            break
        round_idx += 1

    rng = random.Random(42)
    out_cases: list[dict[str, Any]] = []
    seed_clusters: dict[str, list[str]] = {}
    seen_ids: set[str] = {c["id"] for c in legacy_cases}

    for dom, raw_stem, seed_filename, recs, cited_cluster in selected_seeds:
        seed_clusters[seed_filename] = cited_cluster
        pool = list(recs)
        if len(pool) > max_per_seed:
            rng.shuffle(pool)
            pool = sorted(pool[:max_per_seed], key=lambda r: (str(r.get("paragraph_id") or ""), int(r.get("sentence_index") or 0)))
        short_prefix = _short(raw_stem)
        for idx, rec in enumerate(pool, 1):
            cid = f"cexp_{short_prefix}_{idx:04d}"
            while cid in seen_ids:
                idx += 1
                cid = f"cexp_{short_prefix}_{idx:04d}"
            seen_ids.add(cid)
            out_cases.append({
                "id": cid,
                "seed": raw_stem,
                "seed_document": seed_filename if seed_filename in v5_docs else None,
                "kind": "cited",
                "domain": dom,
                "slice": "expanded_v5",
                **rec,
            })

    return out_cases, seed_clusters


def _classify_chunk_modality(chunk: dict[str, Any], claim_text: str) -> str:
    sf = chunk["stored_form"].lower()
    sec = chunk["section"].lower()
    meta = chunk["meta"]
    has_vlm = bool(meta.get("vlm_readout") or meta.get("image_sha256") or meta.get("image_path"))
    if sf == "formula" or sec == "formula":
        return "formula"
    if sf == "footnote" or sec == "footnote":
        return "footnote"
    if sf in ("caption", "table") or sec in ("caption", "table"):
        return "vlm_figure_or_caption" if has_vlm else "table_or_caption"
    if re.search(r"\b(?:fig(?:ure)?|tab(?:le)?)\.?\s*\d", claim_text or "", re.I):
        return "prose_citing_artifact"
    return "prose"


def build_verified_passage_cases(
    v5_by_doc: dict[str, list[dict[str, Any]]],
    v3_docs: set[str],
    doc_to_cite: dict[str, str],
) -> list[dict[str, Any]]:
    """Mine saved manuscript audits for span_verified=True decisive claims mapped to exact v5 chunks."""
    human_claims_norm: set[str] = set()
    if os.path.isfile(HUMAN_CASES_PATH):
        with open(HUMAN_CASES_PATH, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    human_claims_norm.add(_norm(json.loads(line).get("claim", "")))

    norm_cite_to_docs: dict[str, list[str]] = {}
    for d, cs in doc_to_cite.items():
        nc = _norm(cs)
        if nc:
            norm_cite_to_docs.setdefault(nc, []).append(d)

    excl_forms = set(config.EXCLUDED_FROM_EVIDENCE)
    audit_paths = sorted(glob.glob(os.path.join(config.RAW_DIR, "seed_audits", "*_audit.json")))

    out: list[dict[str, Any]] = []
    seen_claim_doc: set[tuple[str, str]] = set()

    for apath in audit_paths:
        try:
            with open(apath, encoding="utf-8") as fh:
                aud = json.load(fh)
        except Exception:
            continue
        seed_name = str(aud.get("seed_name") or os.path.basename(apath))
        for item in aud.get("results") or []:
            if item.get("outcome") != "judged" or item.get("span_verified") is not True:
                continue
            verdict = str(item.get("judgement") or "")
            if verdict not in DECISIVE_JUDGEMENTS:
                continue
            claim = str(item.get("claim") or "").strip()
            span = str(item.get("supporting_span") or "").strip()
            if len(_norm(claim)) < 30 or len(_norm(span)) < 30:
                continue
            if _norm(claim) in human_claims_norm:
                continue

            # Resolve target cited document in physics_papers_v5
            cand_docs: list[str] = []
            dl_path = str(item.get("downloaded_path") or item.get("pdf_path") or "")
            if dl_path:
                bn = os.path.basename(dl_path)
                if bn in v5_by_doc:
                    cand_docs.append(bn)
            raw_doc = str(item.get("document") or "")
            if raw_doc and raw_doc in v5_by_doc and raw_doc not in cand_docs:
                cand_docs.append(raw_doc)
            ref = item.get("ref") or {}
            ref_title_norm = _norm(str(ref.get("title") or item.get("citation_source") or ""))
            if not cand_docs and len(ref_title_norm) >= 16:
                if ref_title_norm in norm_cite_to_docs:
                    cand_docs.extend(norm_cite_to_docs[ref_title_norm])
                else:
                    for nc, ds in norm_cite_to_docs.items():
                        if ref_title_norm in nc:
                            cand_docs.extend(ds)

            span_pieces = [
                _norm(p)
                for p in re.split(r"\[\u2026\]|\[\.\.\.\]|\.\.\.|\u2026|\n", span)
                if len(_norm(p)) >= 28
            ]
            if not span_pieces:
                continue

            # Fallback global scan across v5 if metadata didn't name the file directly
            search_docs = cand_docs if cand_docs else [
                d for d, chs in v5_by_doc.items()
                if any(span_pieces[0][:42] in ch["norm_text"] for ch in chs)
            ][:3]

            matched_chunks: list[tuple[str, dict[str, Any]]] = []
            for d in search_docs:
                for ch in v5_by_doc.get(d, []):
                    if ch["stored_form"] in excl_forms:
                        continue
                    nt = ch["norm_text"]
                    if any(
                        (len(sp) >= 36 and (sp[:48] in nt or sp[-48:] in nt))
                        or (len(sp) < 36 and sp in nt)
                        for sp in span_pieces
                    ):
                        matched_chunks.append((d, ch))

            if not matched_chunks:
                continue

            primary_doc = matched_chunks[0][0]
            dedupe_key = (_norm(claim), primary_doc)
            if dedupe_key in seen_claim_doc:
                continue
            seen_claim_doc.add(dedupe_key)

            modalities = {_classify_chunk_modality(ch, claim) for _, ch in matched_chunks}
            # Prioritize non-prose modality label when one of the supporting chunks is an artifact
            chosen_mod = "prose"
            for m_pref in ("vlm_figure_or_caption", "table_or_caption", "formula", "footnote", "prose_citing_artifact"):
                if m_pref in modalities:
                    chosen_mod = m_pref
                    break

            gold_strict = sorted({f"{d}::{ch['seq']}" for d, ch in matched_chunks})
            resolved_docs = sorted({d for d, _ in matched_chunks})
            cid = f"pv5_{len(out) + 1:04d}"
            out.append({
                "id": cid,
                "seed": _base_seed_stem(seed_name),
                "domain": classify_domain(seed_name, claim),
                "claim": claim,
                "context": str(item.get("context") or ""),
                "expected_judgement": verdict,
                "supporting_span": span,
                "citation_evidence": str(item.get("evidence") or span),
                "document": primary_doc,
                "citation_source": doc_to_cite.get(primary_doc, ""),
                "resolved_documents": resolved_docs,
                "gold_strict_v5": gold_strict,
                "evidence_modality": chosen_mod,
                "in_v3": all(d in v3_docs for d in resolved_docs),
            })

    return out


def build_synthesis_cases(
    v5_docs: set[str],
    v3_docs: set[str],
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build 18 multi-paper Literature Synthesis benchmark cases anchored to verified corpus clusters."""
    specs = [
        # AI, LLMs & Computer Science (6)
        {
            "id": "syn_ai_01",
            "domain": "ai_llms_and_cs",
            "query": "How do epistemic reliability benchmarks evaluate scientific reasoning, citation faithfulness, and hallucination failure modes in large language models?",
            "anchor_seeds": ["arxiv_2608.11415v1.pdf", "doi_10.1038_s41586-026-11044-y.pdf"],
        },
        {
            "id": "syn_ai_02",
            "domain": "ai_llms_and_cs",
            "query": "How can research papers and scientific codebases be transformed into interactive, verifiable AI agents using structured tool interfaces?",
            "anchor_seeds": ["doi_10.1038_s41586-026-11044-y.pdf", "arxiv_2511.07448.pdf"],
        },
        {
            "id": "syn_ai_03",
            "domain": "ai_llms_and_cs",
            "query": "How can large language models be systematically used to generate, evaluate, and rank novel scientific research hypotheses beyond literature summarization?",
            "anchor_seeds": ["arxiv_2511.07448.pdf", "arxiv_2608.11415v1.pdf"],
        },
        {
            "id": "syn_ai_04",
            "domain": "ai_llms_and_cs",
            "query": "What post-training quantization and weight compression methods allow large generative transformer models to run accurately at low bit-widths?",
            "anchor_seeds": ["doi_10.48550_arxiv.2210.17323.pdf", "doi_10.1007_s10462-024-10888-y.pdf"],
        },
        {
            "id": "syn_ai_05",
            "domain": "ai_llms_and_cs",
            "query": "What architectural advances, pre-training objectives, and alignment techniques underpin modern large language model frameworks?",
            "anchor_seeds": ["doi_10.1007_s10462-024-10888-y.pdf", "file_9e7e59561fdb5f32.pdf"],
        },
        {
            "id": "syn_ai_06",
            "domain": "ai_llms_and_cs",
            "query": "Why do constant-time dynamic dictionary data structures require randomness, and what lower bounds apply to deterministic implementations?",
            "anchor_seeds": ["arxiv_2612.15100v1.pdf"],
        },
        # Materials Discovery & Chemistry (6)
        {
            "id": "syn_mat_01",
            "domain": "materials_and_chemistry",
            "query": "How do graph neural networks and active learning scale inorganic crystal structure discovery and thermodynamic stability prediction?",
            "anchor_seeds": ["doi_10.1038_s41586-023-06735-9.pdf", "doi_10.1038_s41586-023-06734-w.pdf"],
        },
        {
            "id": "syn_mat_02",
            "domain": "materials_and_chemistry",
            "query": "How do autonomous robotic laboratories integrate DFT phase diagrams, recipe planning, and X-ray diffraction characterization for solid-state inorganic synthesis?",
            "anchor_seeds": ["doi_10.1038_s41586-023-06734-w.pdf", "doi_10.1038_s41586-023-06735-9.pdf"],
        },
        {
            "id": "syn_mat_03",
            "domain": "materials_and_chemistry",
            "query": "How are denoising diffusion and hierarchical generative models used to design candidate crystalline and functional materials with target properties?",
            "anchor_seeds": ["doi_10.33774_coe-2025-9w4ph.pdf", "file_869dabfd8f8209c5.pdf"],
        },
        {
            "id": "syn_mat_04",
            "domain": "materials_and_chemistry",
            "query": "How do machine-learning interatomic potentials capture magnetic and electronic degrees of freedom in atomistic materials simulations?",
            "anchor_seeds": ["doi_10.1038_s41524-022-00696-9.pdf"],
        },
        {
            "id": "syn_mat_05",
            "domain": "materials_and_chemistry",
            "query": "What descriptors and high-throughput DFT workflows identify efficient two-dimensional thermoelectric materials with high figure of merit ZT?",
            "anchor_seeds": ["doi_10.1038_s41699-026-00715-z.pdf"],
        },
        {
            "id": "syn_mat_06",
            "domain": "materials_and_chemistry",
            "query": "How does solvent-free exfoliation of two-dimensional materials improve thermal conductivity in metal powder coatings and composites?",
            "anchor_seeds": ["doi_10.1038_s41699-026-00680-7.pdf"],
        },
        # Quantum Transport & Condensed-Matter Physics (6)
        {
            "id": "syn_phys_01",
            "domain": "quantum_and_condensed_matter",
            "query": "How can machine learning solve quantum inverse problems to reconstruct disorder, geometry, and tight-binding Hamiltonians from electronic conductance measurements?",
            "anchor_seeds": ["arxiv_2007.12504v1.pdf", "file_8421fee33600b6e5.pdf", "arxiv_2607.06866v1.pdf"],
        },
        {
            "id": "syn_phys_02",
            "domain": "quantum_and_condensed_matter",
            "query": "What signatures do stealthy hyperuniform spatial correlations imprint on quantum electronic transport and Anderson localization?",
            "anchor_seeds": ["arxiv_2608.11188v1.pdf", "arxiv_2607.06866v1.pdf"],
        },
        {
            "id": "syn_phys_03",
            "domain": "quantum_and_condensed_matter",
            "query": "How are continuous normalizing flows and flow-matching generative algorithms applied to quantum many-body physics and quantum device modeling?",
            "anchor_seeds": ["arxiv_2510.08462.pdf", "doi_10.48550_arxiv.2606.21256.pdf", "doi_10.1103_s6zj-vzdp.pdf"],
        },
        {
            "id": "syn_phys_04",
            "domain": "quantum_and_condensed_matter",
            "query": "How do DFT+U functionals enforcing the flat-plane condition mitigate delocalization and fractional-spin errors in strongly correlated systems?",
            "anchor_seeds": ["arxiv_2210.17404v1.pdf"],
        },
        {
            "id": "syn_phys_05",
            "domain": "quantum_and_condensed_matter",
            "query": "What experimental and theoretical evidence supports room-temperature magnetic order along zigzag edges of narrow graphene nanoribbons?",
            "anchor_seeds": ["doi_10.1038_nature13831.pdf"],
        },
        {
            "id": "syn_phys_06",
            "domain": "quantum_and_condensed_matter",
            "query": "How do bundle morphology, junction resistance, and percolation govern electrical conductivity in carbon nanotube thin-film networks?",
            "anchor_seeds": ["file_0b6a0ba746efbcc0.pdf"],
        },
    ]

    # Attach each anchor seed + its in-corpus cited reference PDFs so target_documents reflects the true topical cluster
    out: list[dict[str, Any]] = []
    for sp in specs:
        targets: list[str] = []
        for seed_fn in sp["anchor_seeds"]:
            if seed_fn in v5_docs and seed_fn not in targets:
                targets.append(seed_fn)
            raw_cand = os.path.join(config.RAW_DIR, seed_fn)
            if not os.path.isfile(raw_cand):
                raw_cand = os.path.join(config.RAW_DIR, "processed", seed_fn)
            tei = find_tei_for_seed(raw_cand) if os.path.isfile(raw_cand) else None
            if tei:
                try:
                    claims = extract_seed_citation_claims(tei)
                    for c in claims:
                        if not c.get("resolved"):
                            continue
                        dl = _match_downloaded_paper(c.get("ref") or {}, seed_fn, manifest)
                        if dl and dl.get("path"):
                            bn = os.path.basename(dl["path"])
                            if bn in v5_docs and bn not in targets:
                                targets.append(bn)
                                if len(targets) >= 12:
                                    break
                except Exception:
                    pass
        if not targets:
            raise RuntimeError(f"Synthesis spec {sp['id']} resolved 0 target documents in physics_papers_v5!")
        out.append({
            "id": sp["id"],
            "domain": sp["domain"],
            "query": sp["query"],
            "anchor_documents": [d for d in sp["anchor_seeds"] if d in v5_docs],
            "target_documents": targets,
            "in_v3": any(d in v3_docs for d in targets),
        })
    return out


def build_chat_multiturn_cases(
    synthesis_cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build 14 3-turn Research Chat scenarios testing condensation, focus retention, and synthesis."""
    syn_by_id = {s["id"]: s for s in synthesis_cases}
    scenarios = [
        # AI / LLMs / CS (4)
        {
            "id": "chat_ai_01",
            "syn_ref": "syn_ai_01",
            "turns": [
                {
                    "mode": "explore",
                    "user": "What does the TRACES benchmark measure regarding epistemic reliability in scientific reasoning by large language models?",
                },
                {
                    "mode": "methodology",
                    "user": "How is it structured methodologically, and what specific failure modes do models exhibit on those tasks?",
                    "must_recover_any": ["traces", "epistemic", "scientific reasoning", "reliability"],
                },
                {
                    "mode": "gaps",
                    "user": "What open gaps or limitations remain in evaluating citation and reasoning faithfulness across broader scientific workflows?",
                    "must_recover_any": ["faithfulness", "citation", "epistemic", "reasoning", "reliability"],
                },
            ],
        },
        {
            "id": "chat_ai_02",
            "syn_ref": "syn_ai_02",
            "turns": [
                {
                    "mode": "explore",
                    "user": "How are static scientific research papers converted into interactive AI agents with callable tools?",
                },
                {
                    "mode": "methodology",
                    "user": "How does that framework validate the generated tools and keep their outputs reliable?",
                    "must_recover_any": ["agent", "paper", "tool", "mcp", "interactive"],
                },
                {
                    "mode": "contradictions",
                    "user": "What trade-offs or failure risks arise between autonomous code execution and reproducibility in these paper-agent systems?",
                    "must_recover_any": ["agent", "reproducib", "tool", "paper"],
                },
            ],
        },
        {
            "id": "chat_ai_03",
            "syn_ref": "syn_ai_04",
            "turns": [
                {
                    "mode": "explore",
                    "user": "How does GPTQ perform one-shot post-training weight quantization for large generative pre-trained transformers?",
                },
                {
                    "mode": "methodology",
                    "user": "How does it use second-order Hessian information to compensate for rounding error without retraining?",
                    "must_recover_any": ["gptq", "quantiz", "transformer", "weight"],
                },
                {
                    "mode": "gaps",
                    "user": "At 3-bit or 4-bit precision, what accuracy degradation or activation-outlier challenges still remain across related quantization methods?",
                    "must_recover_any": ["quantiz", "bit", "gptq", "outlier", "transformer"],
                },
            ],
        },
        {
            "id": "chat_ai_04",
            "syn_ref": "syn_ai_03",
            "turns": [
                {
                    "mode": "explore",
                    "user": "What pipelines exist in the library for using large language models to discover and rank genuinely novel research ideas?",
                },
                {
                    "mode": "methodology",
                    "user": "How do they verify that a proposed idea is actually novel rather than paraphrasing prior literature?",
                    "must_recover_any": ["novel", "idea", "hypothesis", "llm", "language model"],
                },
                {
                    "mode": "contradictions",
                    "user": "Where do automated novelty judgements disagree with human domain experts, and what biases appear?",
                    "must_recover_any": ["novel", "expert", "human", "llm", "idea"],
                },
            ],
        },
        # Materials Discovery & Chemistry (5)
        {
            "id": "chat_mat_01",
            "syn_ref": "syn_mat_01",
            "turns": [
                {
                    "mode": "explore",
                    "user": "How did GNoME scale deep learning and graph neural networks to discover stable inorganic crystal structures?",
                },
                {
                    "mode": "methodology",
                    "user": "How did its active-learning symmetry and composition pipelines filter candidates against the convex hull?",
                    "must_recover_any": ["gnome", "crystal", "inorganic", "graph neural", "materials"],
                },
                {
                    "mode": "gaps",
                    "user": "What gap remains between zero-Kelvin DFT convex-hull stability and real-world experimental synthesizability?",
                    "must_recover_any": ["dft", "synthes", "stability", "convex hull", "crystal"],
                },
            ],
        },
        {
            "id": "chat_mat_02",
            "syn_ref": "syn_mat_02",
            "turns": [
                {
                    "mode": "explore",
                    "user": "How does the A-Lab autonomous laboratory plan, execute, and characterize solid-state inorganic powder syntheses?",
                },
                {
                    "mode": "methodology",
                    "user": "When an initial recipe fails to yield the target phase, how does its active-learning loop adapt the precursor or heating schedule?",
                    "must_recover_any": ["a-lab", "autonomous", "synthes", "inorganic", "solid-state", "xrd"],
                },
                {
                    "mode": "contradictions",
                    "user": "What experimental characterization ambiguities or phase-identification pitfalls arise in automated XRD interpretation?",
                    "must_recover_any": ["xrd", "diffraction", "phase", "a-lab", "autonomous", "synthes"],
                },
            ],
        },
        {
            "id": "chat_mat_03",
            "syn_ref": "syn_mat_03",
            "turns": [
                {
                    "mode": "explore",
                    "user": "How are diffusion models and hierarchical generative search applied to inverse materials design?",
                },
                {
                    "mode": "methodology",
                    "user": "How do those generative architectures enforce periodic lattice symmetries and valid atomic coordinates?",
                    "must_recover_any": ["diffusion", "generative", "material", "crystal", "hierarchical"],
                },
                {
                    "mode": "gaps",
                    "user": "Compared with high-throughput screening over known prototypes, where do generative materials models still struggle?",
                    "must_recover_any": ["generative", "diffusion", "material", "screening"],
                },
            ],
        },
        {
            "id": "chat_mat_04",
            "syn_ref": "syn_mat_04",
            "turns": [
                {
                    "mode": "explore",
                    "user": "How are machine-learning interatomic potentials extended to model magnetic moments alongside atomic positions?",
                },
                {
                    "mode": "methodology",
                    "user": "What training data and spin-dependent descriptors do they require to reproduce DFT forces and magnetic ordering?",
                    "must_recover_any": ["interatomic", "potential", "magnetic", "spin", "mlip"],
                },
                {
                    "mode": "gaps",
                    "user": "What limitations appear when transferring these magnetic potentials across temperatures or excited electronic states?",
                    "must_recover_any": ["magnetic", "potential", "interatomic", "electronic"],
                },
            ],
        },
        {
            "id": "chat_mat_05",
            "syn_ref": "syn_mat_05",
            "turns": [
                {
                    "mode": "explore",
                    "user": "How does high-throughput screening identify promising two-dimensional thermoelectric materials?",
                },
                {
                    "mode": "methodology",
                    "user": "How do they approximate lattice thermal conductivity and electronic transport coefficients without full anharmonic phonon calculations on every candidate?",
                    "must_recover_any": ["thermoelectric", "two-dimensional", "2d", "screening"],
                },
                {
                    "mode": "gaps",
                    "user": "What experimental doping or contact-resistance bottlenecks limit realizing those predicted ZT values in devices?",
                    "must_recover_any": ["thermoelectric", "zt", "2d", "two-dimensional"],
                },
            ],
        },
        # Quantum & Condensed-Matter Physics (5)
        {
            "id": "chat_phys_01",
            "syn_ref": "syn_phys_01",
            "turns": [
                {
                    "mode": "explore",
                    "user": "How can neural networks infer disorder parameters or tight-binding Hamiltonians of quantum ribbons from conductance traces?",
                },
                {
                    "mode": "methodology",
                    "user": "Which transport observables and energy-or-magnetic-field sweeps give the inverse model enough information to break degeneracies?",
                    "must_recover_any": ["conductance", "disorder", "quantum", "inverse", "ribbon", "hamiltonian"],
                },
                {
                    "mode": "gaps",
                    "user": "Why does phase loss or finite dephasing limit unique disorder reconstruction in mesoscopic waveguides?",
                    "must_recover_any": ["conductance", "disorder", "quantum", "inverse", "waveguide"],
                },
            ],
        },
        {
            "id": "chat_phys_02",
            "syn_ref": "syn_phys_02",
            "turns": [
                {
                    "mode": "explore",
                    "user": "How do stealthy hyperuniform disorder correlations alter quantum electronic transport compared with uncorrelated Anderson disorder?",
                },
                {
                    "mode": "methodology",
                    "user": "How can one infer that stealthiness parameter from transmission or conductance fluctuations?",
                    "must_recover_any": ["hyperuniform", "stealthy", "transport", "conductance", "quantum"],
                },
                {
                    "mode": "contradictions",
                    "user": "Across different energy regimes or dimensionalities, when do correlated potentials enhance transmission versus induce sharp mobility edges?",
                    "must_recover_any": ["hyperuniform", "correlated", "localization", "transport", "mobility"],
                },
            ],
        },
        {
            "id": "chat_phys_03",
            "syn_ref": "syn_phys_03",
            "turns": [
                {
                    "mode": "explore",
                    "user": "How are flow-matching generative algorithms used in quantum physics and quantum device characterization?",
                },
                {
                    "mode": "methodology",
                    "user": "What advantage does its conditional velocity-field training objective offer over diffusion score matching or MCMC sampling there?",
                    "must_recover_any": ["flow matching", "flow-matching", "flowmatching", "quantum"],
                },
                {
                    "mode": "gaps",
                    "user": "What scaling bottlenecks or symmetry constraints remain open when applying flow matching to larger quantum systems?",
                    "must_recover_any": ["flow", "quantum", "scaling", "symmetry"],
                },
            ],
        },
        {
            "id": "chat_phys_04",
            "syn_ref": "syn_phys_04",
            "turns": [
                {
                    "mode": "explore",
                    "user": "How is a DFT+U functional derived to explicitly satisfy the flat-plane condition for localized electrons?",
                },
                {
                    "mode": "methodology",
                    "user": "How does it treat fractional charge and fractional spin occupancy differently from standard Dudarev DFT+U?",
                    "must_recover_any": ["dft+u", "flat plane", "flat-plane", "functional"],
                },
                {
                    "mode": "contradictions",
                    "user": "On which transition-metal oxides or molecular dissociation tests does enforcing the flat-plane condition change band gaps or spin states?",
                    "must_recover_any": ["dft+u", "flat", "oxide", "spin", "band gap"],
                },
            ],
        },
        {
            "id": "chat_phys_05",
            "syn_ref": "syn_phys_06",
            "turns": [
                {
                    "mode": "explore",
                    "user": "How does network morphology govern electrical conductivity in carbon nanotube thin films?",
                },
                {
                    "mode": "methodology",
                    "user": "How do experimental and percolation models separate intrabundle tube resistance from intertube junction resistance in them?",
                    "must_recover_any": ["nanotube", "cnt", "conductivity", "morphology", "junction"],
                },
                {
                    "mode": "gaps",
                    "user": "What trade-offs emerge between optical transparency, film thickness, and sheet resistance across nanotube network preparation methods?",
                    "must_recover_any": ["nanotube", "conductivity", "junction", "resistance", "film"],
                },
            ],
        },
    ]

    out: list[dict[str, Any]] = []
    for sc in scenarios:
        syn = syn_by_id[sc["syn_ref"]]
        out.append({
            "id": sc["id"],
            "domain": syn["domain"],
            "anchor_documents": syn["anchor_documents"],
            "target_documents": syn["target_documents"],
            "in_v3": syn["in_v3"],
            "turns": sc["turns"],
        })
    return out


def _write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build deterministic expanded RAG benchmark JSONLs.")
    ap.add_argument("--out-dir", default=str(CASES_DIR), help="Target directory for benchmark JSONLs.")
    ap.add_argument("--max-per-seed", type=int, default=24, help="Max cited claims sampled per seed paper.")
    ap.add_argument("--max-seeds", type=int, default=16, help="Max expanded seed papers selected.")
    args = ap.parse_args(argv)

    v5_by_doc, v3_docs, doc_to_cite = load_lancedb_corpus_tables()
    v5_docs = set(v5_by_doc)
    manifest = _load_downloaded_manifest()

    doc_cases, _ = build_expanded_doc_retrieval_cases(
        v5_docs=v5_docs,
        v3_docs=v3_docs,
        manifest=manifest,
        max_per_seed=args.max_per_seed,
        max_seeds=args.max_seeds,
    )
    passage_cases = build_verified_passage_cases(
        v5_by_doc=v5_by_doc,
        v3_docs=v3_docs,
        doc_to_cite=doc_to_cite,
    )
    synthesis_cases = build_synthesis_cases(
        v5_docs=v5_docs,
        v3_docs=v3_docs,
        manifest=manifest,
    )
    chat_cases = build_chat_multiturn_cases(synthesis_cases)

    doc_path = os.path.join(args.out_dir, "doc_retrieval_expanded.jsonl")
    pas_path = os.path.join(args.out_dir, "passage_verified_v5.jsonl")
    syn_path = os.path.join(args.out_dir, "synthesis_rag_cases.jsonl")
    chat_path = os.path.join(args.out_dir, "chat_multiturn_cases.jsonl")

    _write_jsonl(doc_path, doc_cases)
    _write_jsonl(pas_path, passage_cases)
    _write_jsonl(syn_path, synthesis_cases)
    _write_jsonl(chat_path, chat_cases)

    dom_counts_doc: dict[str, int] = {}
    for c in doc_cases:
        dom_counts_doc[c["domain"]] = dom_counts_doc.get(c["domain"], 0) + 1
    mod_counts_pas: dict[str, int] = {}
    for c in passage_cases:
        mod_counts_pas[c["evidence_modality"]] = mod_counts_pas.get(c["evidence_modality"], 0) + 1

    print(f"Wrote {len(doc_cases)} expanded doc-retrieval cases -> {doc_path} (by domain: {dom_counts_doc})")
    print(f"Wrote {len(passage_cases)} verified passage cases -> {pas_path} (by modality: {mod_counts_pas})")
    print(f"Wrote {len(synthesis_cases)} synthesis cases -> {syn_path}")
    print(f"Wrote {len(chat_cases)} 3-turn chat scenarios ({len(chat_cases) * 3} turns) -> {chat_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
