# Scope

What this repository is, how far each part has got, and where it could go next.
It records decisions made and decisions still open — see
[Decisions still open](#decisions-still-open) and [ARCHITECTURE.md](ARCHITECTURE.md).

*Updated 2026-12-30 against `main` at `90430d7` + Index v5 / multi-format working-tree upgrades. Figures come from the maintainer's production corpus and deterministic evaluation artifacts; see [Where the numbers come from](#where-the-numbers-come-from).*

## What this repo is

One Python package, [`research_assistant/`](research_assistant/), serving four
products that share a multimodal verification and retrieval core.

**The shared core**

- **Universal 12-format ingestion & hybrid retrieval:** Format-agnostic extraction (`shared/universal_extractor.py`: `.pdf`, `.png`, `.jpg`, `.jpeg`, `.tiff`, `.tif`, `.docx`, `.html`, `.htm`, `.md`, `.txt`, `.tex`), Docling layout-aware AST parsing (with GROBID TEI and PyMuPDF fallbacks), 4-tier abstract recovery + Page-0 front-matter quarantine, `SectionHierarchyTracker` subsection inheritance, VLM RGB contact-sheet formula transcription + atomic prose-equation stitching (`shared/formula_vlm.py`), 2-pass agentic VLM figure/sub-panel readouts (`shared/figure_agent.py`), bidirectional `linked_seqs` cross-chunk pointers (`shared/chunking.py`), serverless LanceDB columnar storage (`shared/lance_store.py`) with embedded Tantivy full-text search, hybrid RRF search, domain-neutral intra-document lexical rescue, discourse-aware reranking (`shared/search.py`), and a two-stage summary + flat-chunk shortlist with batched LLM relevance gating (`shared/retrieve.py`).
- **Deduplication & bibliography hygiene:** Two-layer pre-parse deduplication (`shared/paper_index.py`, `shared/paper_header.py`) and three-layer bibliography reference-leak defense with Appendix/Supplement resumption (`shared/bibliography.py`, `shared/reference_repair.py`).
- **Multi-backend model layer:** Unified `chat()`, `chat_stream()`, and `get_embeddings()` over local Ollama (`gemma4:e2b`, `bge-m3`, `embeddinggemma-2`), any OpenAI-compatible or Gemini endpoint (`gemini-3.5-flash-lite`), and **Vertex AI MaaS** (`google/gemma-4-26b-a4b-it-maas` with ADC OAuth refresh and 401 retry in `shared/vertex_auth.py`), with live `.env` hot-reload (`config.refresh_dotenv()`) and zero silent cloud fallback on local installs.
- **Per-page hybrid OCR:** `triage_pdf_pages()` (`shared/ocr.py`) repairs individual scanned or font-corrupted pages inside digital PDFs with adaptive two-column gutter ordering across local EasyOCR (MPS/CUDA/CPU) and Vision LLMs (`ocr_engine="vlm"`).
- **Neuro-symbolic Judge & provenance forensics:** Rubric V1.6 three-slot claim–evidence evaluation (`finding`, `scope`, `strength`) whose aggregate verdict is derived and enforced in Python (`judgement/judge.py`), paired with `[Quantitative Unit Check]`, dual-provenance sign-preserving quote verification (`author_verbatim` vs. `figure_vlm`), multimodal cropped figure attachment, abstract-only guards, Phase-1 (`<10s`) OpenAlex + Crossref `update-to` bibliography/retraction triage (`audit/biblio_check.py`), secondhand primary-source bibliography tracing (`audit/secondhand.py`), and deterministic reliability grading (`judgement/source_assessor.py`, `judgement/policy.py`).
- **Local & multi-user private-cloud runtime:** Stateless 7-day HMAC-SHA256 named researcher cookie auth (`ui/common.py`), per-owner job isolation, a two-lane fair round-robin scheduler (`pipeline` and `readonly` lanes in `shared/run_jobs.py`), 30-minute stage watchdogs with auto-resume (`shared/pipeline_status.py`), and live tool telemetry (`shared/metrics.py`, `ui/metrics_tab.py`).

**The four products**

| Product | What it does | Where it lives | State |
|---|---|---|---|
| **A. Citation verification & manuscript authoring** | Audits a manuscript's in-text citations (`.pdf`, `.tex`+`.bib`, `.docx`, `.md`, `.txt`, or Quick-Check paste) against the cited papers' primary text, tables, equations, and figures; cites drafts non-destructively with round-trip `_cited.tex`, `_cited.docx`, and `_citations.bib` exports | Tabs *Audit paper*, *Cite draft*; Agents 4, 5, 8; `shared/seed_audit.py`; `audit/`; `judgement/`; `shared/draft_input.py`; `shared/bib_parser.py` | **Production (TRL 5 / TRL 4):** Monotonic DP dual-bibliography alignment, `[THIS CITATION]` sub-clause isolation, 3-pass escalation (`12k → 24k → 36k` + `45k` short-paper bypass), dual-provenance VLM figure judging, Crossref retraction propagation, secondhand primary-source tracing, pre-existing `.bib`/`\bibitem` resolution, and side-by-side editorial UI cards |
| **B. Literature discovery, synthesis & chat** | Idea → 3-iteration multi-provider seed discovery → reference corpus → `[P#]` related-work synthesis; `[S#]` multi-turn grounded chat across 5 lenses | Tabs *Explore topic*, *Research chat*, *Library*; Agents 0–3, 6, 7; `shared/retrieve.py` | **Production (TRL 4–5):** Dual-mode synthesis (`map_reduce` / `single`), `100%` `[P#]`/`[S#]` key validity, `32k` hosted / `4k` local chat windows, pronoun condensation, focus retention, and `89.3%–90.3%` cross-model claim faithfulness |
| **C. Paper-to-agent replication planner** | Paper → 6-phase dependency DAG of replication tasks across 6 agent roles, audited by a two-level critic and paired with `unittest` contract harnesses | Tab *Guide & Labs → Agent task planner*; `research_assistant/tasks/`; `orchestrate_tasks.py` | **Experimental (`Labs`, TRL 3):** Paper-scoped cited-method dereferencing, `MacroCritic` + `MicroCritic` (0–100 rubric), `DRY_RUN_VALIDATED` simulation vs. 2-cycle reflective `autonomous` mode, and Markdown/Antigravity bundle export |
| **D. Cross-disciplinary technique transfer** | Translates foundational methodologies across disciplines via operator-matched invariant technique cards to solve target bottlenecks | Tab *Guide & Labs → Technique transfer*; `research_assistant/transfer/`; `scripts/transfer.py` | **Experimental (`Labs`, TRL 3–4):** `1,095` extracted cards (`1,073` / `98.0%` verbatim-verified across `914` papers), 5 mathematical operator families, active OA scouting & two-topic bridging, Proposer–Critic–Rebuttal checks, decoupled OpenAlex/arXiv prior-art screening, and 8 hard zero-reward gates |

Around them: a LangGraph orchestrator (`orchestrate.py`), a directory watcher
(`watch.py`), a 7-tab editorial Streamlit UI (`app.py`, laid out in `research_assistant/ui/`),
`Makefile` + Docker Compose packaging (`Dockerfile`, `docker-compose*.yml`), a local
loopback launcher (`deploy/local.sh`), and scheduled GCE private-cloud / Cloud Run / L4 GPU deployment scripts ([deploy/README.md](deploy/README.md)).

## How well it works

| Measure | Result | Caveat / Context |
|---|---|---|
| **Intra-document evidence retrieval (Index v5)** | **`97.1%` `Hit@5`** (`81.6%` `Recall@5`, `MRR 0.844`) on `human.jsonl` (`n=34`); **`80.4%` `Hit@5`** (`89.6%` `Recall@10`) on multi-domain `n=214` | Delivered context (`expand_neighbours` + `linked_seqs` + VLM figure readouts) across AI/CS, Materials/Chemistry, and Quantum/Physics ([ARCHITECTURE.md](ARCHITECTURE.md) §19) |
| **Open-corpus document discovery (Index v5)** | **`59.5%` `Hit@10`** (`MRR 0.342`, `24.3%` `Hit@1`) via `two_stage` (`61.7%` `Hit@10` flat `hybrid`) across `n=420` claims & `3,316` docs | Self-citations excluded; live LLM `gate_documents` (`two_stage_gated`) **doubles `Hit@5` (`15.6% → 31.2%`)** on legacy `n=64`; author citations represent a strict lower-bound floor |
| **Citation Judge & Live Index-v5 Verifier** | **Live Verifier (`n=60`):** **`75.0%` strict / `78.3%` lenient** (`0` `Contradicts ↔ DNS` swaps, `89.5%` `Contradicts` recall, `100%` `number_swap`); **Held-out Judge (`n=78`):** `70.5%` strict / `76.9%` lenient on Vertex Gemma 4 26B (`88%` historical local V1.6 subset) | Zero prompt leakage (`split_held_out` NFKC guard). On controlled Index v5 full-text production audits (`n=93`): **`79.6%` context sufficiency**, **`0.0%` intro-only trap**, and **`100.0%` decisive verbatim quote verification** |
| **Deterministic Auditor & DP Bib Alignment** | **`100.0%`** across all 6 deterministic stages; **`95.8%–96.3%`** corpus TEI resolution; **`92.9%–100.0%`** multi-bibliography DP alignment | `align_biblstructs_to_pdf_groups()` lifted dual-bib resolution from `11.9% → 92.9%` (*Nature* `nature13831`) and `68.2% → 100.0%` (`arxiv_2007.12504v1`) |
| **Generative Literature Synthesis (`[P#]`)** | **`90.3%` `[83.3%, 97.2%]` claim faithfulness** (`95.8%` `span_verified`), **`100.0%` target hit & `[P#]` key validity** | `18` balanced 3-domain topics (`72` claims audited by independent model family `gemini-3.5-flash-lite`; `100%` faithfulness in AI/LLMs/CS) |
| **Multi-Turn Research Chat (`[S#]`)** | **`89.3%` `[82.1%, 95.2%]` claim faithfulness** (`1.2%` unsupported, `0%` contradicted), **`100%` pronoun condensation & focus retention** | `14` × 3-turn dialogues = `42` turns (`84` cross-model audited claims across AI/CS, Materials/Chem, and Physics) |
| **Draft Citer (`evaluate_citer.py`)** | `~55%` citation-need recall, `~85%` specificity; `18–22%` author-citation target precision | Scored against stripped author citations (`128` sentences across 3 seeds; valid un-cited corpus papers count as wrong under the author floor) |
| **Reference fetching & active corpus (Index v5)** | **`78.3%` OA fetch rate** (`2,091` downloaded / `581` failed); **`3,316` indexed docs**, **`225,278` chunks**, `28,084` figure crops, `22,261` VLM figure cache files | `bge-m3` (`1024-d`) + Tantivy FTS (`~1.15 GiB`); `16,738` logged live tool calls at **`98.6%` overall success** (`100.0%` across `5,476` retrieval and `67` batch ingest calls) |
| **Technique transfer card library** | **`1,095` cards** across `914` yielding papers (**`1,073` / `98.0%` verbatim-verified**) | Evaluated via leakage-guarded retrodiction harness (`4` positive/negative cases); multi-sector expansion beyond physics/ML remains open |

The automated test suite comprises **`2,909` test functions across `176` files** (hermetic, socket-blocked, zero external services required), and CI runs it on Python 3.10 and 3.12 alongside a full package import sweep.

## Known gaps

**Paywalled reference coverage ceiling (`27.9%` vs. `79.6%` sufficiency).**
Disaggregating Index v5 production audits showed that full-text documents achieve `79.6%` context sufficiency (`0.0%` intro-only trap), whereas paywalled references where only a 150-word abstract is publicly reachable (`evidence_tier="abstract_only"`) achieve `27.9%` sufficiency because `guard_abstract_only_verdict()` rightly refuses to treat abstract silence as refutation. Adding institutional/Zotero full-text connectors—and wiring the UI's `"Re-run audit with uploaded papers"` button directly to the fast incremental `cross_check_seed_audit()` path (`force=False, skip_if_cached=True`)—is the highest-leverage lever to cut remaining `Unclear` verdicts.

**Residual bibliographic venue normalization & minor audit edge cases.**
While `audit/biblio_check.py` now performs live OpenAlex + Crossref `update-to` retraction triage and expands journal abbreviations, `judgement/source_assessor.py` does not yet share `_VENUE_ABBREV_EXPANSIONS` or include `"CoRR"` in `_PREPRINT_VENUES` (misgrading `CoRR` preprints and ISO-4 review abbreviations like `"Rev. Mod. Phys."`), and `academic_apis.py:call_semantic_scholar_api()` still omits `venue,publicationVenue` from its default `fields` query parameter. In addition, three small edge cases remain queued for surgical patching (`audit/secondhand.py` PDF-tail fallback import name `pdf_refs`, `orchestrate.py` Phase-1 `"Retracted"` log capitalization, and `judge.py` `span_verified is not True` guard on empty quotes).

**Gold evaluation sample size & single-annotator labels.**
Although `scripts/evaluate_rag.py` now evaluates `420` open-corpus queries, `214` verified passages, `72` synthesis claims, and `84` chat claims across AI/CS, Materials/Chemistry, and Physics, the held-out Rubric V1.6 Judge gold set (`n = 78`) has thin support for `Partially supports` (`n = 5`), relies on a single human annotator (zero dual-annotator Cohen's κ), and does not yet include clinical/MedTech or legal/regulatory gold slices.

**Execution sandboxing & table parity in Pipeline 2 (`tasks/`).**
Simulation dry runs honestly report `DRY_RUN_VALIDATED`, and autonomous execution requires explicit consent (`--allow-untrusted-code` / UI checkbox). However, `tasks/sandbox.py` only scrubs environment variables (`python -E -s`) and caps CPU threads—it is **not** an OS container/microVM sandbox, and generated `unittest` harnesses validate file/schema/tensor contracts rather than automatically asserting numerical parity against metrics reported in the paper's tables.

**Single-hop citation crawling & academic-only prior art.**
Automatic corpus discovery still crawls one bibliography hop (no multi-hop backward or forward `"cited-by"` graph traversal yet), legacy LanceDB collection names retain the `physics_papers_*` prefix for backward store compatibility, `ui/transfer_tab.py` still executes synchronously in the Streamlit request thread, and `transfer/prior_art.py` queries `OpenAlex` + `arXiv` without global patent databases (*Lens.org, Espacenet, USPTO*).

## Suggested direction

1. **Lead with Citation Governance & Sovereign Authoring (Product A):** Patch the 4 minor audit edge cases and venue normalizations, add Zotero/institutional PDF connectors, build thin Overleaf/Word authoring plugins, and publish a dual-annotated multi-vertical (`1,000+` claim) SLA benchmark across Clinical/MedTech, AI Governance, and STEM publishing.
2. **Differentiate with Multimodal RAG v5 & Cross-Disciplinary Technique Transfer (Products B & D):** Move Technique Transfer onto the background job scheduler and add patent prior-art connectors (`Lens.org` / `USPTO`) for industrial R&D and IP white-space discovery.
3. **Keep the Agent Task Planner (`tasks/`) in `Labs`** with `DRY_RUN_VALIDATED` default badges until ephemeral rootless container sandboxing (`--network=none`) and Docling table-metric parity assertions land.

## Non-goals, for now

- Public multi-tenant SaaS hosting without OIDC/RBAC and container isolation (current multi-user VM mode targets trusted 5–50 researcher lab/team appliances behind `APP_PASSWORD`).
- Bypassing publisher paywalls beyond open-access repositories, authorized API keys (`OPENALEX_API_KEY`), and user-supplied PDFs.
- Mixing embedding models within one corpus version (enforced by `db.check_embedder()`; Index v3 pins `embeddinggemma-2` 768-d while Index v5 pins `bge-m3` 1024-d).

## Decisions still open

1. When to switch `config.py`'s unset local `CITATION_INDEX_VERSION` fallback from `3` (`embeddinggemma-2`) to `5` (`bge-m3`, already default on `deploy/vm-startup.sh`)?
2. Should `tasks/` (Pipeline 2) gain rootless Docker/Podman sandboxing in-repo or spin out into a dedicated container runner service?
3. When migrating to Index v6, should default LanceDB table names drop the legacy `physics_papers_*` prefix?
4. Next enterprise auth milestone: lightweight OIDC/SSO + per-team corpus RBAC on the private-VPC appliance, or a headless `POST /api/v1/audit` publisher webhook first?

## Where the numbers come from

The evaluation results, corpus statistics, and live telemetry come from `data/eval/rag/results/20261229-192319-v5-rag-eval.json`, `data/eval/auditor/results/20261229-164543-auditor-eval.json`, `data/tool_metrics.jsonl`, `data/raw/seed_audits/`, `data/downloaded.json`, `data/paper_index.json`, `data/transfer/cards.jsonl`, and `data/lancedb/` (`data/` is gitignored). The evaluation harnesses in the repository are:
[`scripts/evaluate_rag.py`](scripts/evaluate_rag.py),
[`scripts/build_rag_eval_cases.py`](scripts/build_rag_eval_cases.py),
[`scripts/evaluate_auditor.py`](scripts/evaluate_auditor.py),
[`scripts/evaluate_judge.py`](scripts/evaluate_judge.py),
[`scripts/evaluate_citer.py`](scripts/evaluate_citer.py),
[`scripts/evaluate_transfer.py`](scripts/evaluate_transfer.py), and
[`scripts/tool_metrics.py`](scripts/tool_metrics.py), alongside datasets under `research_assistant/judgement/cases/` and `research_assistant/eval/cases/`.
