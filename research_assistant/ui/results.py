"""Rendering one finished run: discovery trace, seed and downloads, shortlist, notes, synthesis, audit."""

import html
import os
import re
import time
from datetime import datetime

import streamlit as st

from research_assistant import config
from research_assistant.ui.audit import _render_seed_citation_audit
from research_assistant.ui.common import _manifest, _render_passages

def _render_discovery_trace(query, final):
    from research_assistant.agents import agent0_discoverer
    trace = final.get("discovery_trace")
    if not trace and query:
        trace = agent0_discoverer.get_discovery_trace(query)
    if not trace:
        return

    with st.expander("🔬 Literature Discovery Trace (Context & 3-Stage Search)", expanded=False):
        context = trace.get("context_profile") or final.get("context_profile")
        if context:
            st.markdown("##### 🧠 Formulated Scientific Context")
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown(f"**Primary Domain:** {context.get('primary_domain', 'N/A')}")
                st.markdown(f"**Core Problem:** {context.get('core_problem', 'N/A')}")
                subtopics = context.get("subtopics") or []
                if subtopics:
                    st.markdown(f"**Subtopics:** {', '.join(subtopics)}")
            with c2:
                ideal_type = str(context.get("ideal_paper_type") or "N/A").replace("_", " ").title()
                st.markdown(f"**Target Paper Type:** `{ideal_type}`")
                st.markdown(f"**Seed Criteria:** {context.get('seed_criteria', 'N/A')}")
                concepts = context.get("key_concepts") or []
                if concepts:
                    st.markdown(f"**Key Concepts:** {', '.join(concepts)}")

        search_trace = trace.get("search_trace") or {}
        iters = search_trace.get("iterations") or []
        if iters:
            st.markdown("---")
            total_cand = search_trace.get("total_candidates", len(iters))
            st.markdown(f"##### 🔍 3-Stage Iterative Search ({total_cand} candidates pooled)")
            for it in iters:
                it_num = it.get("iteration", 1)
                q_used = it.get("query_used", "")
                cands = it.get("candidates_found", 0)
                oa_cnt = it.get("open_access_count", 0)
                st.markdown(f"**Iteration {it_num}:** `\"{q_used}\"` — *{cands} candidates found ({oa_cnt} open-access)*")
                if it.get("gap_analysis"):
                    st.caption(f"↳ Gap Analysis: {it['gap_analysis']}")
                if it.get("pool_evaluation"):
                    st.caption(f"↳ Pool Evaluation: {it['pool_evaluation']}")

        ranked = trace.get("ranked_candidates") or []
        if ranked:
            st.markdown("---")
            st.markdown(f"##### 🏆 Evaluated Seed Candidates ({len(ranked)} scored)")
            for idx, cand in enumerate(ranked[:5], 1):
                score = cand.get("score")
                score_str = f"Score: {score:.1f}/10" if isinstance(score, (int, float)) else ""
                title = cand.get("title") or "Unknown Candidate"
                reasoning = cand.get("reasoning") or ""
                eval_method = cand.get("eval_method", "heuristic")
                badge = "🥇 Best Match" if idx == 1 else f"#{idx}"
                st.markdown(f"- **{badge}** {title} {f'· `{score_str}`' if score_str else ''}")
                if reasoning:
                    st.caption(f"↳ Reasoning ({eval_method}): {reasoning}")


def _render_seed_and_downloads(query, final):
    # If the pipeline stopped without establishing a seed, do not render phantom seeds or prior references.
    if not final.get("seed_path") and final.get("stopped"):
        return

    seeds = _manifest(config.SEED_PAPERS_PATH)
    seed = seeds.get(query) or {}
    if not seed and final.get("seed_path"):
        norm_path = os.path.abspath(final["seed_path"])
        base_name = os.path.basename(final["seed_path"])
        for s in reversed(list(seeds.values())):
            p = s.get("path")
            if p and (os.path.abspath(p) == norm_path or os.path.basename(p) == base_name):
                seed = s
                break
    # Query-key mismatch fallback: only if a seed was actually established for this run
    if not seed and final.get("seed_path") and len(seeds) == 1:
        seed = next(iter(seeds.values()))

    title = seed.get("title") or final.get("seed_label")
    if (title or seed) and final.get("seed_path"):
        with st.container(border=True):
            st.markdown(f"**Seed paper** — {title or seed.get('key', '—')}")
            bits = []
            if seed.get("url"):
                bits.append(f"[PDF]({seed['url']})")
            elif seed.get("source") == "upload":
                bits.append("Uploaded PDF")
            if seed.get("arxiv_id"):
                bits.append(f"arXiv:{seed['arxiv_id']}")
            if seed.get("doi"):
                bits.append(f"doi:{seed['doi']}")
            if seed.get("key"):
                bits.append(f"`{seed['key']}`")
            if bits:
                st.caption(" · ".join(bits))

        _render_discovery_trace(query, final)

    has_seed = bool(final.get("seed_path"))
    has_fetch_failures = bool(final.get("fetch_failures"))
    if (has_seed and (final.get("extraction") or final.get("references_ok") or final.get("answer"))) or has_fetch_failures:
        from research_assistant.agents.agent2_fetcher import source_key

        extracted_data = _manifest(config.EXTRACTED_CITATIONS_PATH)
        extracted_refs = extracted_data.get("references", []) if isinstance(extracted_data, dict) else []

        # Scope references to the active seed paper if known, avoiding global library bleeding
        seed_filename = os.path.basename(final.get("seed_path", "")) if final.get("seed_path") else None
        if seed_filename:
            scoped_refs = [
                r for r in extracted_refs
                if isinstance(r, dict) and (r.get("source_file") == seed_filename or r.get("cited_by") == seed_filename)
            ]
            if scoped_refs:
                extracted_refs = scoped_refs
        elif not has_seed:
            extracted_refs = []

        target_keys = {source_key(r) for r in extracted_refs if isinstance(r, dict) and source_key(r)} if extracted_refs else set()

        all_downloaded = _manifest(config.DOWNLOADED_JSON_PATH)
        all_failed = _manifest(config.FAILED_DOWNLOADS_PATH)
        if has_fetch_failures:
            all_failed = {f"fail_{i}": f for i, f in enumerate(final["fetch_failures"])}
        if not has_seed and "downloaded" in final:
            all_downloaded = {f"dl_{i}": d for i, d in enumerate(final["downloaded"])}

        if target_keys:
            downloaded = [rec for k, rec in all_downloaded.items() if k in target_keys]
            failed = [rec for k, rec in all_failed.items() if k in target_keys]
        else:
            downloaded = list(all_downloaded.values())
            failed = list(all_failed.values())

        if downloaded or failed:
            total_extracted = len(extracted_refs) if extracted_refs else (len(downloaded) + len(failed))
            label = f"Reference PDFs — {len(downloaded)} fetched, {len(failed)} unavailable"
            if total_extracted:
                label += f" ({total_extracted} references found)"
            with st.expander(
                label,
                expanded=bool(downloaded) and not final.get("answer") and not final.get("citation_audit"),
            ):
                for rec in downloaded:
                    t = rec.get("title") or rec.get("raw_reference") or rec.get("key")
                    st.markdown(f"- {t}")
                for rec in failed:
                    t = rec.get("title") or rec.get("raw_reference") or rec.get("key")
                    t_esc = html.escape(str(t or ""))
                    reason_esc = html.escape(str(rec.get("reason", "") or ""))
                    st.markdown(
                        f"- Unavailable: {t_esc}  \n  <sub>{reason_esc}</sub>",
                        unsafe_allow_html=True,
                    )


def _build_synthesis_markdown(query: str, answer: dict, final: dict | None = None) -> str:
    """Format the complete synthesis, shortlist, and per-paper notes as a Markdown document."""
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    topic_title = query or (final.get("seed_label") if final else None) or "Research Idea"
    lines = [
        f"# 🔬 Literature Synthesis: {topic_title}",
        f"*Generated by Marvin on {date_str}*",
        "",
        "## 📝 Related-Work Synthesis",
        "",
        answer.get("suggestion", "(No synthesis text)"),
        "",
    ]

    selected = answer.get("selected") or []
    if selected:
        lines.append("## 📚 Shortlisted Literature & Prior Work")
        for r in selected:
            key_tag = f"[{r.get('key', 'P')}] " if r.get("key") else ""
            score_val = r.get("score")
            score_str = f" *(Relevance score: {score_val:.2f})*" if isinstance(score_val, (int, float)) else ""
            lines.append(f"### {key_tag}{r.get('citation') or r.get('document')}{score_str}")
            if r.get("summary"):
                lines.append(f"{r['summary']}\n")
        lines.append("")

    notes = answer.get("notes") or []
    if notes:
        lines.append("## 🔍 Per-Paper Deep Notes")
        for n in notes:
            flag = "" if n.get("relevant", True) else " *(Flagged not relevant)*"
            lines.append(f"### [{n.get('key', 'P')}] {n.get('citation')}{flag}")
            lines.append(f"*{n.get('passages_used', 0)} passages analyzed*")
            lines.append(f"\n{n.get('notes', '')}\n")
        lines.append("")

    citations = answer.get("citations") or []
    if citations:
        lines.append("## 📑 Cited Sources")
        for c in citations:
            lines.append(f"- {c}")
        lines.append("")

    return "\n".join(lines)


def _build_synthesis_bibtex(answer: dict) -> str:
    """Generate BibTeX entries for papers shortlisted and cited in the synthesis."""
    selected = answer.get("selected") or []
    if not selected:
        return "% No references found in synthesis.\n"

    entries = []
    for r in selected:
        key = r.get("key", "ref")
        doc = r.get("document", "")
        citation = (r.get("citation") or doc).strip()

        # Parse citation string into author, year, title if possible
        parts = citation.split(maxsplit=2)
        author = "Unknown"
        year = "2024"
        title = citation
        if len(parts) >= 2 and parts[1].isdigit() and len(parts[1]) == 4:
            author = parts[0]
            year = parts[1]
            title = parts[2] if len(parts) > 2 else citation
        elif len(parts) >= 1:
            title = citation

        cite_key = f"{author.lower()}{year}_{key.lower()}"
        cite_key = re.sub(r"[^a-z0-9_]+", "", cite_key) or f"ref_{key.lower()}"

        entry = [
            f"@article{{{cite_key},",
            f"  author = {{{author}}},",
            f"  title = {{{{{title}}}}},",
            f"  year = {{{year}}},",
        ]
        if doc:
            entry.append(f"  note = {{Document: {doc}}},")
        entry.append("}\n")
        entries.append("\n".join(entry))

    return "\n".join(entries)


def _render_shortlist(selected):
    if not selected:
        return
    st.markdown(f"**Relevant prior work** — {len(selected)} paper(s)")
    downloads = _manifest(config.DOWNLOADED_JSON_PATH)
    seeds = _manifest(config.SEED_PAPERS_PATH)

    for r in selected:
        key_badge = f"[{r.get('key')}] " if r.get("key") else ""
        doc = r.get("document", "")
        cit = r.get("citation") or doc
        score_val = r.get("score")
        score_str = f" · score {score_val:.2f}" if isinstance(score_val, (int, float)) else (f" · score {score_val}" if score_val else "")
        label = f"{key_badge}{cit}{score_str}"
        with st.expander(label):
            doc_meta = downloads.get(doc) or seeds.get(doc) or {}
            links = []
            if doc_meta.get("url"):
                links.append(f"[PDF link]({doc_meta['url']})")
            if doc_meta.get("arxiv_id"):
                links.append(f"[arXiv:{doc_meta['arxiv_id']}](https://arxiv.org/abs/{doc_meta['arxiv_id']})")
            if doc_meta.get("doi"):
                links.append(f"[doi:{doc_meta['doi']}](https://doi.org/{doc_meta['doi']})")
            if links:
                st.caption(" · ".join(links))
            st.write(r.get("summary", ""))


def _synthesis_warnings(answer) -> list:
    """What the reader must be told about the synthesis's citations."""
    warnings = []
    unknown = answer.get("unverified_citations") or []
    if unknown:
        warnings.append(f"The synthesis cites {', '.join(unknown)}, which are not on the shortlist — "
                        "treat those sentences as unsupported.")
    irrelevant = answer.get("irrelevant_cited") or []
    if irrelevant:
        keys = answer.get("keys") or {}
        named = ", ".join(f"{k} ({keys.get(k, '?')})" for k in irrelevant)
        warnings.append(f"The synthesis cites {named}, whose notes say the paper is not relevant to the idea.")
    return warnings


def _render_notes(answer):
    notes = answer.get("notes") or []
    if not notes:
        return
    st.markdown(f"**What each paper says** — {len(notes)} paper(s) read")
    for n in notes:
        flag = "" if n.get("relevant", True) else " · not relevant"
        with st.expander(f"{n['key']} · {n['citation']}{flag}  ·  {n.get('passages_used', 0)} passage(s), {n.get('seconds', '?')}s"):
            st.write(n["notes"])


def _render_synthesis(answer, heading, query: str = "", final: dict | None = None):
    for w in _synthesis_warnings(answer):
        st.warning(w, icon="⚠️")
    with st.container(border=True):
        st.markdown(f"###### {heading}")
        st.markdown(answer["suggestion"])
    keys = answer.get("keys") or {}
    if keys:
        st.caption("Keys: " + " · ".join(f"{k} = {t}" for k, t in keys.items()))
    elif answer.get("citations"):
        st.caption("Sources: " + " · ".join(str(c) for c in answer["citations"]))
    t = answer.get("timings")
    if t:
        st.caption(f"{answer.get('mode', '')}: gate {t['gate']}s · notes {t['map']}s · synthesis {t['reduce']}s · total {t['total']}s")

    # Action Toolbar: Continue in Chat + Export Markdown + Export BibTeX
    col_chat, col_exp_md, col_exp_bib = st.columns([1.6, 1.2, 1.2])
    with col_chat:
        btn_key = f"brainstorm_btn_{abs(hash(query or heading))}"
        if st.button("Continue in Research chat", key=btn_key, use_container_width=True, help="Send this research topic and synthesized takeaways directly into Research chat"):
            sug = answer.get("suggestion", "")
            summary_snippet = sug[:280].replace("\n", " ") + ("..." if len(sug) > 280 else "")
            topic_label = query or (final.get("seed_label") if final else None) or "Research topic"
            st.session_state.setdefault("chat_scratchpad", []).append(f"[{topic_label}] {summary_snippet}")
            st.session_state["chat_pending_query"] = (
                f"Let's explore hypotheses and open questions on: '{topic_label}'. "
                f"Based on the literature synthesis, what are the primary gaps and untried methods?"
            )
            st.toast("Preloaded into Research chat — switch tabs to continue.")

    with col_exp_md:
        md_text = _build_synthesis_markdown(query, answer, final)
        st.download_button(
            "Export Synthesis (.md)",
            data=md_text,
            file_name=f"synthesis_{int(time.time())}.md",
            mime="text/markdown",
            use_container_width=True,
            help="Download synthesis report, literature shortlist, and per-paper notes as Markdown",
            key=f"dl_md_{abs(hash(query or heading))}",
        )

    with col_exp_bib:
        bib_text = _build_synthesis_bibtex(answer)
        st.download_button(
            "Export BibTeX (.bib)",
            data=bib_text,
            file_name=f"references_{int(time.time())}.bib",
            mime="application/x-bibtex",
            use_container_width=True,
            help="Download BibTeX entries for shortlisted literature",
            key=f"dl_bib_{abs(hash(query or heading))}",
        )


def _render_ungrounded_answer(answer):
    """An answer from general knowledge: no shortlist, no export buttons."""
    with st.container(border=True):
        st.markdown("###### Answer (not grounded in retrieved papers)")
        st.markdown(answer["suggestion"])


def _render_supporting_evidence(query, final, answer):
    """Render shortlisted papers, per-paper notes, retrieved passages, and seed/reference details cleanly below the primary output."""
    has_supporting = bool(
        (answer and (answer.get("selected") or answer.get("notes") or answer.get("passages")))
        or final.get("seed_path")
        or final.get("fetch_failures")
    )
    if not has_supporting:
        return
    with st.expander("Supporting shortlist, per-paper notes & reference PDFs", expanded=False):
        if answer and not answer.get("ungrounded"):
            _render_shortlist(answer.get("selected"))
            _render_notes(answer)
            _render_passages(answer.get("passages") or [])
        _render_seed_and_downloads(query, final)


def _render_build(final, query, origin="audit"):
    if final.get("batch_uploaded"):
        staged = final["batch_uploaded"]
        with st.container(border=True):
            st.markdown(f"**Uploaded paper collection** — {len(staged)} paper(s) indexed")
            for p in staged:
                title = p.get("title") or p.get("filename")
                bits = [f"`{p.get('filename')}`"]
                if p.get("doi"):
                    bits.append(f"doi:{p['doi']}")
                if p.get("arxiv_id"):
                    bits.append(f"arXiv:{p['arxiv_id']}")
                title_esc = html.escape(str(title or ""))
                bits_esc = [html.escape(str(b)) for b in bits]
                st.markdown(
                    f"- **{title_esc}**  \n  <small style='color:gray;'>{' · '.join(bits_esc)}</small>",
                    unsafe_allow_html=True,
                )

        answer = final.get("answer")
        if answer and answer.get("ungrounded"):
            _render_ungrounded_answer(answer)
        elif answer:
            _render_synthesis(answer, "Related-work synthesis", query=query, final=final)
            with st.expander("Supporting shortlist & per-paper notes", expanded=False):
                _render_shortlist(answer.get("selected"))
                _render_notes(answer)
                _render_passages(answer.get("passages") or [])
        else:
            st.info(
                "Library updated with uploaded papers. Switch to **Research chat** or **Cite draft** to query them."
            )
        _render_seed_citation_audit(final, origin)
        return

    if final.get("stopped"):
        _render_seed_and_downloads(query, final)
        st.warning(final["stopped"])
        if (
            "supply an arXiv" in final["stopped"]
            or "could not download" in final["stopped"]
            or "could not load seed PDF" in final["stopped"]
        ):
            st.info(
                "Upload a seed PDF or paste an arXiv/PDF link into **Seed paper URL** "
                "above and run again to ground the answer in primary literature."
            )
        if final.get("answer"):
            _render_ungrounded_answer(final["answer"])
        if origin == "audit":
            from research_assistant.ui.jobs import _render_interrupted_run_prompt
            _render_interrupted_run_prompt(
                origin=origin,
                state="stopped",
                error=final["stopped"],
                job_id=st.session_state.get("active_job") or st.query_params.get("job"),
                final=final,
            )
        return

    answer = final.get("answer")
    if origin == "audit":
        # Lead with Citation Verification at the top of Audit paper!
        _render_seed_citation_audit(final, origin)
        if answer and answer.get("ungrounded"):
            _render_ungrounded_answer(answer)
        elif answer:
            _render_synthesis(answer, "Related-work synthesis", query=query, final=final)
        elif not final.get("citation_audit"):
            st.info("Library updated. Switch to **Cite draft** or **Research chat** to query it.")
        _render_supporting_evidence(query, final, answer)
    else:
        # Lead with Literature Synthesis at the top of Explore topic!
        if answer and answer.get("ungrounded"):
            _render_ungrounded_answer(answer)
        elif answer:
            _render_synthesis(answer, "Literature synthesis", query=query, final=final)
        else:
            st.info("Library updated. Switch to **Cite draft** or **Research chat** to query it.")
        _render_supporting_evidence(query, final, answer)
        _render_seed_citation_audit(final, origin)
