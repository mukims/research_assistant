# Scope

What this repository is, how far each part has got, and where it could go next.
It records a decision to be made, not one already made — see
[Decisions still open](#decisions-still-open).

*Updated 2026-11-30 against `main` at `f2e8c16`. Figures come from the
maintainer's machine; see [Where the numbers come from](#where-the-numbers-come-from).*

## What this repo is

One Python package, [`research_assistant/`](research_assistant/), serving four
products that share a core.

**The shared core**

- Ingestion and retrieval: Docling layout-aware AST parsing (with GROBID TEI and PyMuPDF fallbacks), sentence-window chunking, serverless LanceDB columnar vector storage (`shared/lance_store.py`) with embedded Tantivy full-text search, hybrid search with Reciprocal Rank Fusion, intra-document lexical rescue, and a two-stage paper-summary + flat-chunk shortlist ([ARCHITECTURE.md](ARCHITECTURE.md) §4–5, §14, §17).
- Two-layer pre-parse deduplication (`shared/paper_index.py`, `shared/paper_header.py`) and three-layer bibliography reference-leak defense (`shared/bibliography.py`, `shared/reference_repair.py`).
- A model layer over Ollama, any OpenAI-compatible endpoint, or Gemini (`shared/llm.py`), with structured JSON schemas, client pooling, live `.env` reload (`config.refresh_dotenv()`), and zero-egress local privacy guarantees.
- A dual-tier OCR layer (`shared/ocr.py`, `shared/docling_extract.py`) gating `needs_ocr()` across local EasyOCR (MPS/CUDA/CPU) and multimodal Vision LLMs (`ocr_engine="vlm"`).
- The judge: a three-slot claim–evidence rubric (`finding`, `scope`, `strength`) whose aggregate verdict is derived and enforced in code, with minus-sign-preserving verbatim-span verification and abstract-only guards (`judgement/judge.py`).
- A bibliometric source assessor and deterministic reliability policy (`judgement/source_assessor.py`, `judgement/policy.py`) consuming persisted `venue`, `citation_count`, and `is_retracted` signals.
- Run status, telemetry, and a persistent, synchronized job cancellation ledger (`shared/pipeline_status.py`, `shared/run_jobs.py`).

**The four products**

| Product | What it does | Where it lives | State |
|---|---|---|---|
| **A. Citation verification** | Audits a published paper's in-text citations against the cited papers' text; cites a draft; grades each citation | Tabs *Citation auditor*, *Cite a draft*; Agents 5 and 8; `shared/seed_audit.py`; `audit/`; `judgement/` | Hardened with monotonic DP dual-bibliography alignment (`audit/pdf_refs.py`), sub-clause `[THIS CITATION]` locus isolation, bipartite `(sentence_idx, cite_key)` evidence replay, `.txt`/`.md`/`.tex`-safe sidecars, and evaluation harnesses |
| **B. Literature discovery and synthesis** | Idea → seed paper → reference corpus → related-work synthesis; grounded chat | Tabs *Research idea*, *Research chat*; Agents 0–3, 7; `shared/retrieve.py` | Works end to end with dual-mode synthesis (Map-Reduce / single-pass), `[P#]` key checking, and 5 chat lenses |
| **C. Paper-to-agent replication planner** | Paper → dependency graph of replication tasks, assigned to agent roles, schedulable and runnable | Tab *Agent task planner*; `research_assistant/tasks/`; `orchestrate_tasks.py` | Experimental (`Labs`): two-level critic rubrics, dry-run (`DRY_RUN_VALIDATED`) vs. autonomous (`CERTIFIED_REPLICABLE`) execution scorecards, two-cycle reflexion, and Markdown bundle materialization |
| **D. Cross-disciplinary technique transfer** | Translates foundational methodologies across disciplines to solve target computational/physical bottlenecks | Tab *Technique transfer*; `research_assistant/transfer/`; `scripts/transfer.py` | Experimental (`Labs`): `1,086` verbatim-verified cards, operator-signature matching, active LLM-guided scouting & two-topic bridging (`transfer/scout.py`), adversarial critic + rebuttal checks, and decoupled arXiv/OpenAlex prior-art scoring |

Around them: a LangGraph orchestrator (`orchestrate.py`), a directory watcher
(`watch.py`), a Streamlit UI (`app.py`, laid out in `research_assistant/ui/`),
`Makefile` + Docker Compose packaging (`Dockerfile`, `docker-compose.yml`), and a
local loopback launcher ([deploy/README.md](deploy/README.md)).

## How well it works

| Measure | Result | Caveat |
|---|---|---|
| Judge, strict accuracy (rubric V1.6) | 88%, against 77% for V1.5 | Held-out evaluation cases (`human.jsonl` + counterfactual `transforms.jsonl`); invariant prompt prefix cuts warm Ollama median latency by 35% (`68.8s → 44.4s`) |
| Seed bibliography resolution (DP alignment) | 92.9%–100.0% on multi-bibliography papers | `align_biblstructs_to_pdf_groups()` boosted resolution from `68.2% → 100.0%` (`arxiv_2007.12504v1`), `11.9% → 92.9%` (`nature13831`), and `81.1% → 98.9%` (`file_351aacb8ad1d532c`) |
| Citer: "does this sentence need a citation" | ~55% recall, ~85% specificity | Scored against the seed papers' own citations (`128` sentences across 3 seeds) |
| Citer: picks a reference the authors cited | 18–22% target precision, 12–14% end to end | Author citations are a floor, not the truth: a correct paper the authors did not cite counts as wrong. Compare runs; do not read these as accuracy. See §9.1 of [ARCHITECTURE.md](ARCHITECTURE.md) |
| Reference fetching & bibliometrics | ~39% full-text OA + Tier-2 abstract fallback; `822` `downloaded.json` records (`654` with resolved `venue`) | Unpaywall → Europe PMC → arXiv → OpenAlex/S2/Crossref bibliometric & OA URL recovery |
| Corpus (index v3, embeddinggemma-2 + LanceDB) | `2,155` indexed documents (`1,917` full-text PDFs + `238` abstract-only stubs), `1,938` `PaperIndex` entries, `14,668` figure crops | Docling multi-modal AST extraction (`PyPdfium` memory-bounded backend), LanceDB zero-copy Arrow storage, Tantivy FTS, and MVCC compaction |
| Technique transfer card library | `1,086` cards across `908` papers (`98.1%` verbatim span-verified) | Retrodiction harness (`4` physics/ML cases) active; full end-to-end Gate F3 generalization across non-physics verticals remains open |

The automated test suite comprises **2,526 test functions across 142 files** (hermetic, socket-blocked, zero external services required), and CI runs it on Python 3.10 and 3.12 alongside a full package import sweep.

## Known gaps

**Real-world `Unclear` rate on distributed evidence.**
Across saved full-paper seed audits, `Unclear / insufficient evidence` accounts for roughly `48%–71%` of judged claims because 3-to-6 chunk retrieval windows often miss multi-page mathematical derivations or implicit synthesis claims under strict verbatim-span rules.

**Heuristic venue tiering & authoring format limits.**
`DownloadedPaper` and `fetch_bibliometrics_and_abstract()` now persist `venue`, `citation_count`, and `is_retracted` from OpenAlex, Semantic Scholar, Crossref, and GROBID, and `source_assessor.py` covers major physics, ICT/AI (*NeurIPS, ICML, ICLR, CVPR, ACL, ACM CCS, IEEE S&P*), and clinical (*NEJM, The Lancet, JAMA, BMJ*) venues. However, venue grading is still regex/citation-threshold heuristic rather than backed by authoritative ISSN/CORE rankings or a live Crossref retraction watchdog. On the authoring side (Tab 2), `.tex` inputs are flattened to plain text with `\cite{}` tags rather than round-trip AST-preserved LaTeX + `.bib` or `.docx`, and pre-existing author `\cite{}` keys are marked `orphaned` by Agent 8 unless mapped.

**Coverage gaps.**
Tier-2 abstract-level fallback (`evidence_tier="abstract_only"`, capped below `HIGH`) and optional uncited-claim detection (`CITATION_AUDIT_CHECK_UNCITED`, CLI/config only) exist, while multi-hop reference crawling ("references of references" and forward "cited-by"), an expert-review queue, and UI exposure of embedded `figure_image` vectors remain open.

**Execution sandboxing in Pipeline 2.**
Simulation dry runs now honestly report `DRY_RUN_VALIDATED` rather than `CERTIFIED_REPLICABLE`, and autonomous execution requires explicit consent (`--allow-untrusted-code` / UI checkbox). However, `tasks/sandbox.py` only strips environment variables (`python -E -s`) and caps CPU threads — it is **not** an OS container/VM sandbox, and acceptance harnesses check structural contracts rather than reproducing paper table numbers automatically.

**Domain & operations.**
System prompts and collection names (`physics_papers_v3`) default to physics even though actual usage spans ML/ICT, nanomaterials, energy, and biomedicine. Operationally, `deploy/local.sh` and `docker-compose.yml` target single-user local loopback (`127.0.0.1`) under a single-flight `JobBusy` mutex and `data/ingest.lock`.

## Directions

These are not exclusive, but each pulls the repo toward a different centre.

### 1. A citation-integrity & evidence governance platform

The judge is the spine. The corpus exists to give it something to read.

- Authoritative Crossref Retraction Watchdog, ISSN/OpenAlex impact metrics, and CORE conference rankings in `source_assessor.py`.
- Non-destructive round-trip LaTeX (`.tex` + `.bib`) and Word (`.docx`) authoring integration, resolving pre-existing author citation keys in Agent 8.
- Hierarchical section-summary + multi-chunk retrieval and cascaded cross-encoder filtering to cut both the `Unclear` rate and per-claim LLM call fan-out.
- UI toggle for uncited-claim detection and an expert-review queue for `Unclear`, `Low`-confidence, and `Contradicts` verdicts.
- Multi-vertical dual-annotated evaluation benchmarks (ICT/AI, clinical/MedTech, physics) with inter-annotator agreement (Cohen's $\kappa$).

*Why this one:* it has the strongest existing evidence, it is what the README leads with, and each item above makes an existing guarantee stronger.

### 2. A grounded literature-review & cross-disciplinary R&D studio

Synthesis, chat, and technique transfer lead; verification backs every premise.

- Bi-directional multi-seed citation graph crawling (backward references + forward "cited-by").
- Batched asynchronous indexing in active transfer scouting (`transfer/scout.py`) and visual figure search in the UI.
- Expanded multi-sector retrodiction benchmarks for Technique Transfer.

### 3. Paper-to-replication workflow

The planner becomes an isolated specification & execution product.

- Ephemeral rootless container / microVM sandboxing (`--network=none`, read-only mounts, cgroups) replacing `sandbox.py`.
- Quantitative benchmark assertions extracted directly from Docling Markdown tables (`assertAlmostEqual` against reported paper metrics).
- Empirical evaluation on held-out ML/computational replication benchmarks.

## Suggested direction

1. Take direction 1 as the spine, paired with direction 2's cross-disciplinary technique transfer and local multimodal engine as deep-tech differentiators.
2. Keep the task planner marked experimental (`Labs`) with `DRY_RUN_VALIDATED` simulation badges until container sandboxing and quantitative table verification land.
3. Expand prompts, venue rankings, and evaluation gold sets horizontally beyond condensed-matter physics.

## Non-goals, for now

- Multi-tenant public SaaS hosting without container/auth isolation.
- Bypassing publisher paywalls beyond open-access repositories and user-supplied PDFs.
- Mixing embedding models within one corpus (enforced by `db.check_embedder()`; see [ARCHITECTURE.md](ARCHITECTURE.md) §6.2).

## Decisions still open

1. Which direction is the primary product spine? Everything above assumes direction 1.
2. Does `tasks/` (Pipeline 2) remain in-repo under `Labs` or spin out into a dedicated container-sandboxed runner?
3. Should default collection names and prompts become domain-neutral?
4. Who is the target deployment unit next: individual researchers on `127.0.0.1`, or multi-user R&D/editorial teams on an internal VPC appliance?

## Where the numbers come from

The evaluation results and corpus counts come from `data/eval/`, `data/raw/seed_audits/`, `data/failed_downloads.json`, `data/downloaded.json`, `data/paper_index.json`, and `data/lancedb/` on the maintainer's machine (`data/` is gitignored). The evaluation harnesses in the repository are:
[`scripts/evaluate_auditor.py`](scripts/evaluate_auditor.py),
[`scripts/evaluate_judge.py`](scripts/evaluate_judge.py),
[`scripts/evaluate_citer.py`](scripts/evaluate_citer.py), and
[`scripts/evaluate_transfer.py`](scripts/evaluate_transfer.py), alongside datasets under `research_assistant/judgement/cases/` and `research_assistant/eval/cases/`.
