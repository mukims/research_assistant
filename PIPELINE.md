# Marvin the Citebot — pipeline reference

> The full technical reference: every agent, every file it writes, every
> environment variable. The short version is the project
> [README](README.md).

A multi-agent pipeline that builds a citable knowledge base from physics papers.
From a one-line research idea it finds a seed paper, walks its reference list,
fetches the open-access PDFs it can find, and ingests them — chunk-level into a
hybrid (vector + keyword) index and paper-level as a one-paragraph summary. It
then answers two questions: *what has already been done on this idea* (a
related-work synthesis) and *which source backs this sentence* (a LaTeX
citation) — for one sentence or for a whole draft at once.

Retrieval is two-stage: match the idea against the paper **summaries** first,
let the LLM drop the off-topic ones, then run the detailed chunk search only
over what survives — so it stays fast as the corpus grows.

How to drive the app is in [HOW_TO_USE.md](HOW_TO_USE.md) (also shown in the
app's *How to use* tab). Setting up GROBID, which Agent 1 needs for good
reference extraction, is in
[Research_Assistant_GROBID_Guide.md](Research_Assistant_GROBID_Guide.md).
Design rationale for every major choice is in
[ARCHITECTURE.md](ARCHITECTURE.md).

Models run locally through [Ollama](https://ollama.com) by default, auto-select
the Google Gemini API when `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is configured
(`LLM_BACKEND=gemini`), or connect to any OpenAI-compatible API
(`LLM_BACKEND=openai`). A Streamlit UI ([app.py](app.py)) is included. The
bibliographic lookups (Agent 0: arXiv / OpenAlex / Semantic Scholar; Agent 2:
Crossref, Unpaywall, Europe PMC, arXiv, OpenAlex, Semantic Scholar) always go
out to those services.

It runs on one machine, for one user: `make up` ([deploy/local.sh](deploy/local.sh))
starts GROBID and the app on `127.0.0.1`, or `make docker-up` launches the
Docker Compose stack ([docker-compose.yml](docker-compose.yml)). See
[deploy/README.md](deploy/README.md).

## Pipeline

| Stage | Script | What it does |
|-------|--------|--------------|
| **Agent 0 — Discoverer** | [agent0_discoverer.py](research_assistant/agents/agent0_discoverer.py) | Takes a free-text research idea and searches relevance-ranked indexes in turn — arXiv, then OpenAlex, then Semantic Scholar — downloading the first result whose PDF actually fetches (paywalled publisher links are skipped, not fatal). Saves it into `data/raw/` under a `source_key`-derived name and records the query → paper in `seed_papers.json`. If nothing downloads, `--url` / `discover_from_url()` takes an arXiv or direct-PDF link instead, and `--seed-file` / `discover_from_file()` seeds from a PDF you already have — validating the magic bytes, reading a title / DOI / arXiv id out of it, and filing it under the same `source_key` scheme (falling back to a content hash). With that path the research query is optional: left blank, it is inferred from the paper's title or filename. From here the rest of the pipeline runs unchanged. |
| **Agent 1 — Extractor** | [agent1_extractor.py](research_assistant/agents/agent1_extractor.py) | Sends every PDF in `data/raw/` to a GROBID server and parses the TEI output into each paper's own metadata plus its full reference list (title, authors, year, DOI, raw string), scoring each consolidated DOI against the printed reference so grey-literature mismatches can be flagged. **When GROBID is unreachable — or returns no reference list for a particular paper — it falls back** to pattern-matching a numbered reference list (`[1]`, `1.`, `(1)`) out of that PDF's `pdftotext` output instead. The fallback is weaker (a raw string per reference, no DOIs, no authors/year), but it keeps the pipeline moving instead of dead-ending on a single external Java service. The path taken — `grobid`, `regex`, or `none` — is recorded per PDF, and a per-run count sits under `"extraction"` in `extracted_citations.json`. |
| **Agent 2 — Fetcher** | [agent2_fetcher.py](research_assistant/agents/agent2_fetcher.py) | Collapses the references to distinct sources, resolves a DOI per source (trusting Agent 1 when it was confident, otherwise asking Crossref with bidirectional title/author/year matching), and tries to download an open-access PDF from Unpaywall → Europe PMC → arXiv → OpenAlex/Semantic Scholar OA URLs (falling back to Tier-2 `abstract_only` records when full text is paywalled). Persists typed `DownloadedPaper` records (`venue`, `is_retracted`, `citation_count`, `doi`, `arxiv_id`, `abstract`) in `downloaded.json` / `failed_downloads.json` atomically so a crashed run resumes where it stopped. Definitive failures (paywalled, not indexed, 404) are skipped next run while transient ones (dropped connection, rate limit, 5xx) are retried; `backfill_failed_downloads()` unblocks recoverable entries. Two-layer duplicate guard: Layer 1 checks `data/paper_index.json` before downloading by DOI or arXiv ID and points to the existing file; Layer 2 drops duplicate PDFs before the Docling parse using GROBID's header with a Docling first-pages fallback. An end-of-run sweep writes `data/dedupe_report.json`. |
| **Agent 3 — Ingestor** | [agent3_ingestor.py](research_assistant/agents/agent3_ingestor.py) | For each downloaded PDF: Docling layout-aware AST extraction (`PyPdfium` memory-bounded backend, gating `needs_ocr()` via `enable_ocr` and supporting `easyocr` or `vlm` OCR; GROBID/PyMuPDF fallback) split into sentence-window chunks, embedded into serverless LanceDB (`data/lancedb/`) with embedded Tantivy FTS; **one LLM summary per paper** into `physics_summaries_v3`; and, for every figure, a caption chunk plus the cropped image itself embedded by `embeddinggemma-2` (tables are exported directly as Markdown). Tracks what is ingested in `data/ingested_v3.json` so re-runs are cheap, deduplicates abstract-only fallbacks against existing PDFs/stubs, and reports extraction mode counts (`docling`, `grobid`, `pymupdf`, `ocr`), failed summaries, and embedded figure images. |
| **Two-stage retrieval** | [shared/retrieve.py](research_assistant/shared/retrieve.py) | Stage 1: rank papers by summary similarity (`DOC_SELECT_K=6`) plus papers behind top whole-corpus hybrid chunks (`DOC_FLAT_K=6`) → batched LLM relevance gate → shortlist. Stage 2: hybrid chunk search restricted to the shortlist. `research_answer()` then reads every shortlisted paper — its own restricted search and, in `map_reduce` mode, its own notes — and synthesises what is established, where the papers differ, and the gap, citing by checkable `[P#]` keys. |
| **Agent 4 — Assistant** | [agent4_assistant.py](research_assistant/agents/agent4_assistant.py) | Given a single sentence of draft text, runs hybrid search over the corpus and asks the LLM to rewrite the sentence with the correct `\cite{key}` inserted, plus an explanation of why that source supports the claim. |
| **Agent 5 — Batch citer** | [agent5_batch_citer.py](research_assistant/agents/agent5_batch_citer.py) | Segments a whole `.txt`, `.md`, or `.tex` draft into sentences, batches an LLM citation-need check across them (aborting cleanly if numbered verdicts drift), and deterministically inserts `\cite{cite_N}` via the claim–evidence judge (`CITATION_CITER_JUDGE=True`) when a retrieved passage supports the claim verbatim. Uses `sidecar_path()` (`Path.with_name()`) to write `_citations.json`, bipartite `(sentence_idx, cite_key)` `_citation_evidence.json`, and `_report.md` without overwriting non-`.txt` (`paper.md` / `paper.tex`) outputs. |
| **Agent 6 — Manual ingestor** | [agent6_manual_ingestor.py](research_assistant/agents/agent6_manual_ingestor.py) | Watches `data/pulled_pdfs/` for PDFs dropped in by hand — papers Agent 2 couldn't find automatically — or batch-ingests directories (`--dir`) / single files (`--once <file>`) with `--ocr` and `--ocr-engine {easyocr,vlm}` through the shared `ingest_pdfs()` pipeline. |
| **Agent 7 — Research chat** | [agent7_research_chat.py](research_assistant/agents/agent7_research_chat.py) | A multi-turn conversational agent over the ingested corpus, with query condensation, 5 analytical lenses, turn-to-turn focus search, rolling memory folding, and `/sources` + `/export` commands. Streams answers token-by-token via `shared.llm.chat_stream()`. |
| **Agent 8 — Verifier** | [agent8_verifier.py](research_assistant/agents/agent8_verifier.py) | Audits an already-cited draft (or, via `shared/seed_audit.py`, a seed paper's own citations). Replays persisted `(sentence_idx, cite_key)` evidence from `_citation_evidence.json` when available, or re-retrieves from the cited paper (with intra-document lexical rescue and escalation from `JUDGEMENT_TOP_K=3` to `JUDGEMENT_ESCALATE_TOP_K=6`). Evaluates Rubric V1.6 (`finding` / `scope` / `strength`), derives the aggregate verdict in code, verifies verbatim supporting spans (preserving minus signs), enriches `venue` / `citation_count` / `is_retracted` from `downloaded.json`, and computes `SourceGrade` + `ReliabilityRating`. Writes `_verification.json` and `_verification.md` via `sidecar_path()`. |

Agent 0 just leaves a PDF in `data/raw/`, which is exactly what Agent 1 already
reads — nothing downstream needs to know it ran. The reference-list format
written by Agent 1 is consumed by Agent 2, whose manifest is consumed by
Agent 3, whose two indexes (chunks + summaries) are queried by the retrieval
layer and by Agents 4, 5 and 7.

During ingestion, duplicate PDFs are now dropped before the Docling full-text parse, using GROBID's header with a Docling first-pages fallback, including duplicate copies within one batch (keeping DOI files first, then arXiv, then alphabetical document key). Dropped files in `data/pulled_pdfs/` are deleted while preserving seed papers and user uploads in `data/raw/`. The post-parse check remains as a backstop reusing pre-parse headers.

Reference lists are kept out of the text chunks three ways: Docling items labelled `reference` are skipped, everything under a bibliography heading (`References`, `VI. References`, `Supplementary references`, `Notes and references`, `Bibliography`, `Literature`, `Works cited`, …) is skipped, and, inside any other section, a run of three or more consecutive reference entries is dropped ([shared/bibliography.py](research_assistant/shared/bibliography.py): an entry is a short paragraph with a citation mark such as `82, 165109 (2010)`, an arXiv id or a DOI). The count of what was kept out is logged per paper as `bib entries kept out`. Papers stored before the run rule existed are repaired by `scripts/repair_reference_leak.py`: the default dry run re-chunks each paper that has a reference-heavy chunk from its Docling cache (never a new conversion) and writes `data/reference_repair_plan.json`; `--apply` replaces only those papers' text chunks and needs Marvin stopped and a backup of `data/lancedb`.

**[orchestrate.py](orchestrate.py)** runs the whole chain for one research idea
as a **LangGraph** state machine:

```
discover ─(no seed, --ask)─► fallback ─► END      answer from the model alone
   │      ─(no seed)──────────────────► END
   ▼
ingest_seed ─► extract ─(both strategies found nothing)─► END
                 ▼
               fetch ─► ingest_refs ─(--ask or --audit-citations)─► respond ─► END
                             └───────────────────────────────────────────────► END
```

Each node wraps the same agent entry point you'd otherwise call by hand; the
conditional edges handle "no seed paper found" (answer from general knowledge,
still asking for a PDF link) and "neither extraction strategy found anything to
fetch". A dead GROBID server no longer ends the run on its own — Agent 1
degrades to the regex fallback instead (see the Agent 1 row above), so this
branch only fires when *that* also comes up empty. When `--audit-citations` is
passed, the `respond` node also runs `shared/seed_audit.py` to audit the seed
paper's in-text citations against its fetched references.
Every agent keeps its own on-disk state, so a run that dies partway is resumed
by running it again — finished stages no-op.

```bash
python orchestrate.py --query "topological protection in disordered quantum wires"
python orchestrate.py --query "..." --ask --workers 4
python orchestrate.py --seed-file path/to/paper.pdf --ask --audit-citations
python orchestrate.py --seed-url "https://arxiv.org/abs/2301.00001" --ask
```

**[watch.py](watch.py)** is the other entry point: instead of one query-driven
run, it watches `data/raw/`, `data/pulled_pdfs/` and `data/drafts/` and runs
the matching agents whenever a file appears in one of them (debounced per
directory), so you can leave it running and just drop files where they
belong.

```bash
python watch.py               # watch mode
python watch.py --chat        # watch mode + an interactive research chat in the foreground
```

## Layout

```
research_assistant/                the checkout root
├── pyproject.toml                 editable install; console entry points (marvin-orchestrate, marvin-tasks, marvin-watch) + pytest config
├── Makefile                       developer & ops targets (install, install-test, test, up, down, status, docker-up, dist)
├── Dockerfile  docker-compose.yml loopback containerized stack (marvin-app + grobid)
├── requirements.txt               the install (UI, orchestration, Docling + LanceDB ingestion)
├── requirements-test.txt          the light packages CI installs
├── .gitignore  .dockerignore  .env.example
│
├── app.py                         Streamlit page layout: sidebar, seven tabs (Labs holds two more; also the container entry point)
├── orchestrate.py                 LangGraph — one research idea or seed PDF, end to end
├── orchestrate_tasks.py           CLI for the Agent task planner (plan / show / query / run)
├── watch.py                       watchdog daemon — directory-driven
│
├── README.md  HOW_TO_USE.md  PIPELINE.md  ARCHITECTURE.md  SCOPE.md  Research_Assistant_GROBID_Guide.md
│                                  (HOW_TO_USE.md is also rendered in-app, tab 7)
│
├── research_assistant/            the installable package
│   ├── config.py                  every model name, path, tunable, and live .env refresh_dotenv()
│   ├── prompts.py                 every prompt sent to a model
│   ├── schemas.py                 inter-stage contracts: Reference, DownloadedPaper (with venue), SeedPaper
│   ├── agents/
│   │   ├── agent0_discoverer.py       idea / URL / file → seed paper
│   │   ├── agent1_extractor.py        PDF → reference list (GROBID + regex fallback)
│   │   ├── agent2_fetcher.py          references → open-access PDFs + bibliometrics
│   │   ├── agent3_ingestor.py         PDFs → LanceDB chunks + summaries
│   │   ├── agent4_assistant.py        one sentence → citation
│   │   ├── agent5_batch_citer.py      whole draft → cited draft + sidecars + report
│   │   ├── agent6_manual_ingestor.py  dropped file / directory → corpus
│   │   ├── agent7_research_chat.py    multi-turn chat over the corpus
│   │   ├── agent8_verifier.py         cited draft → claim–evidence audit
│   │   └── grobid_controller.py       agent-level re-export of shared/grobid_manager
│   ├── audit/                  modular citation audit helpers (used by shared/seed_audit and agent8)
│   │   ├── extractor.py        TEI claim & bibliography extraction
│   │   ├── pdf_refs.py         monotonic dynamic-programming alignment of GROBID biblStructs to PDF reference blocks
│   │   ├── resolver.py         reference matching, bibliometric/venue enrichment, query contextualization, summary attachment
│   │   └── report.py           verdict explanations, disaggregated reliability breakdown, and Markdown scorecard generation
│   ├── judgement/
│   │   ├── judge.py            claim–evidence rubric used by Agent 8, Agent 5, seed audit, and technique transfer
│   │   ├── prompt.md           the rubric prompt (frozen; invariant prefix cached across judgements)
│   │   ├── policy.py           deterministic reliability rating from verdict + source grade
│   │   ├── source_assessor.py  peer-reviewed / preprint / review / venue & citation-impact grading (physics, ICT/AI, clinical)
│   │   ├── evidence.py         evidence assembly, context-window warning, and escalation predicate
│   │   ├── evalset.py  metrics.py  harvest.py  labeling.py  transforms.py
│   │   │                       the judge evaluation harness (pure; scripts/ do the I/O)
│   │   └── cases/              labelled examples: cases.jsonl (in-prompt), human.jsonl, transforms.jsonl
│   ├── eval/
│   │   ├── citer_gold.py  citer_metrics.py   the citer's evaluation: a paper's own citations as ground truth
│   │   ├── transfer_cases.py  transfer_metrics.py  retrodiction cases and scoring for technique transfer
│   │   └── cases/              gold sets, one jsonl per seed paper, plus transfer_retro.jsonl
│   ├── tasks/                  the Agent task planner (Pipeline 2); its tab is tasks/ui.py
│   │   ├── extractor.py        paper methods → task graph (GROBID TEI, or PyMuPDF text)
│   │   ├── retrieval.py        paper-scoped reference subgraph + 4-facet retrieval + TechniqueCard linking
│   │   ├── iteration.py  critic.py   proposer–critic loop, at most three turns
│   │   ├── graph.py            DAG checks, topological waves, Mermaid / Markdown / Antigravity export
│   │   ├── roles.py  prompts.py  models.py   the six agent roles, their prompts, the data classes
│   │   ├── runner.py  harness.py  sandbox.py  workspace.py  ui.py
│   │   │                       wave execution (DRY_RUN_VALIDATED vs CERTIFIED_REPLICABLE), harnesses, stripped env, workspaces, UI
│   ├── transfer/               cross-disciplinary technique transfer (Pipeline 3); tab is ui/transfer_tab.py
│   │   ├── models.py  deps.py  Card, Passage, Premise, Bottleneck, MappingRow, Transfer, TechniqueLead, PriorArt, RunResult, Deps
│   │   ├── cards.py            technique card extraction, operator signatures, CardStore/CardIndex search, link repair, pruning
│   │   ├── chunk_store.py      ChunkStore protocol (LanceChunkStore / SequenceChunkStore) for fast chunk & neighbour lookup
│   │   ├── premises.py         premise grounding against ChunkStore and the claim–evidence judge
│   │   ├── prompts.py  replies.py  transfer/critique/revise/verify_rebuttal prompts and strict nested JSON validators
│   │   ├── stages.py           grounding, bottleneck abstraction, domain-echo discounting, isolated development, critique & rebuttal check
│   │   ├── scout.py            LLM-guided cross-disciplinary leads, two-topic bridging, and active OA card materialization
│   │   ├── engine.py           parallel seed development (ThreadPoolExecutor), TransferEngine, call accounting
│   │   ├── scoring.py          8 zero-reward gates, 10-item depth checklist, calibrated reward
│   │   ├── prior_art.py        decoupled arXiv + OpenAlex novelty verification with thread-safe rate limiting, retry, and date bounds
│   │   ├── render.py  store.py  executive Markdown reports, Mermaid trees, and atomic JSON/Markdown persistence
│   │   └── review.py           card review sheet generation and Gate F1 scoring
│   ├── ui/                     the Streamlit UI that app.py lays out, one module per concern
│   │   ├── layout.py  common.py  tab order, auth, cached search index, shared helpers
│   │   ├── audit_tab.py  draft_tab.py  idea_tab.py  chat_tab.py  corpus_tab.py  transfer_tab.py  help_tab.py
│   │   ├── results.py  audit.py  jobs.py  status.py  grobid.py  preflight.py
│   │   │                       finished runs, audit report/jobs, sidebar widgets, first-run preflight checks
│   └── shared/
│       ├── llm.py              backend-agnostic chat / chat_stream / embeddings (timeouts, JSON schemas, client pool)
│       ├── lance_store.py      LanceDB adapter: zero-copy cosine search, Tantivy FTS, prefiltering, MVCC compaction
│       ├── docling_extract.py  Docling multi-modal parser (PyPdfium backend): layout, figure crops, tables, needs_ocr() & VLM OCR routing
│       ├── ingestion.py        process → upsert → mark → index (two-layer dedupe, mode aliasing & paper_index integration)
│       ├── paper_index.py  paper_header.py  dedupe_sweep.py  store_dedupe.py
│       │                       canonical paper index, pre-parse header extraction, sweep & store duplicate cleanup
│       ├── bibliography.py  reference_repair.py
│       │                       unlabelled reference-run detection and Docling-cache chunk repair
│       ├── tokenize.py         NFKC normalisation, English Snowball stemming, stopword removal
│       ├── extract.py          legacy GROBID full-text TEI / PyMuPDF / OCR fallback extractor
│       ├── chunking.py         sentence windows packed within sections (preserves math/quantitative text)
│       ├── figures.py          figure crops: the cropping and the naming; the image embedding lives in ingest_v2
│       ├── ingest_v2.py        PDF → corpus entries: extract, chunk, caption, crop, embed the image
│       ├── ocr.py              Optical Character Recognition: local EasyOCR (MPS/CUDA/CPU) and Vision LLM
│       ├── batch_uploader.py   multi-PDF / ZIP upload, directory scanning, and SSRF-guarded identifier staging
│       ├── draft_input.py      safe decoding of .txt / .md / .tex drafts and extension-safe sidecar_path()
│       ├── academic_apis.py    unified rate-limited Crossref / OpenAlex / Semantic Scholar / arXiv / Unpaywall clients
│       ├── pdf_metadata.py     lightweight PDF header/title/DOI/arXiv metadata extraction
│       ├── preflight.py        first-run dependency & model checks
│       ├── seed_audit.py       seed paper's own citations → claims → judged against the corpus (UI tab 1)
│       ├── claim_text.py       GROBID paragraph → judgeable sentences, sub-clause locus focus, citation roles, context
│       ├── run_jobs.py         pipeline runs as server-side jobs that outlive the browser session
│       ├── pipeline_status.py  file-based progress, persistent cancellation ledger, and event history
│       ├── chat_context.py     the mechanics of a research-chat turn (pure)
│       ├── grobid_manager.py   GROBID lifecycle: start / stop / health (Docker, JAR or remote)
│       ├── manifest.py         what has been ingested (data/ingested_v3.json, abstract_only tracking)
│       ├── search.py           hybrid Tantivy/BM25 + dense with RRF, intra-doc lexical rescue, and section-diverse reranking
│       ├── retrieve.py         two-stage retrieval (summary + flat-chunk shortlist → deep chunk search)
│       ├── fetch.py            stream-a-PDF-to-disk-with-validation
│       ├── source_key.py       deterministic identity for a reference / document
│       ├── atomic.py           write-temp-then-replace, for every manifest on disk
│       └── db.py  log.py  retry.py
│
├── scripts/                        operator CLIs (run as PYTHONPATH=. python scripts/<name>.py)
│   ├── rebuild_corpus_docling.py   rebuild corpus into LanceDB with Docling extraction, figure crops, and zero-day compaction
│   ├── dedupe_corpus_pdfs.py       content-hash deduplication, alias mapping, and quarantine manifest generation
│   ├── dedupe_store.py             detect and clean up duplicate PDFs/stubs in the LanceDB store
│   ├── build_paper_index.py        backfill/build data/paper_index.json from PDFs on disk and manifests
│   ├── repair_reference_leak.py    dry-run and repair stored papers whose text chunks contain reference lists
│   ├── evaluate_auditor.py         6-stage deterministic + retrieval + optional --live-judge seed-auditor benchmark
│   ├── evaluate_judge.py           judge / verifier evaluation on the held-out set; --compare two runs
│   ├── evaluate_citer.py           citer evaluation against the seed papers' own citations
│   ├── evaluate_transfer.py        transfer evaluation and retrodiction benchmark runner
│   ├── build_cards.py              extract invariant technique cards (--prune-stale / --repair-links)
│   ├── review_cards.py             generate Gate F1 card review sheets (--sheet) and score ratings (--score)
│   ├── build_case_corpus.py        populate isolated case corpora for technique-transfer retrodiction benchmarks
│   ├── transfer.py                 CLI for technique transfer (--source-topic, --scout, --show-cards)
│   ├── judge_harvest.py  judge_label.py  judge_bench.py
│   ├── index_stats.py              chunk-length distribution of the active index
│   └── synth_compare.py            research_answer in both synthesis modes, side by side
├── notebooks/                      pipeline.ipynb: Agents 0-8 on one paper, swapping embedding and inference models
├── deploy/                         local.sh and migrate_setup.sh: run and check the stack on 127.0.0.1 (and its README)
├── tests/                          hermetic pytest suite (2,526 tests across 142 files; collects unittest.TestCase classes)
├── .github/workflows/tests.yml
└── data/                           all runtime state (gitignored; CITATION_DATA_DIR overrides)
    ├── raw/                        PDFs to process; raw/grobid_output/ caches GROBID's TEI
    │   └── seed_audits/            cached seed audits, history/ of every run, runs/ (job results)
    ├── pulled_pdfs/                PDFs from Agent 2, or dropped by hand for Agent 6
    ├── drafts/                     drop a .txt here and watch.py runs Agent 5 on it
    ├── docling_cache/              cached DoclingDocument JSON ASTs
    ├── eval/                       evaluation harness results (auditor/, judge/, transfer/)
    ├── lancedb/                    persistent LanceDB tables (physics_papers_v3, physics_summaries_v3, quarantine_chunks_v3)
    ├── transfer/                   technique cards (cards.jsonl), runs/, and evaluation results
    ├── jobs/                       server-side job status ledgers (<job_id>/status.json)
    ├── logs/
    ├── paper_index.json  dedupe_report.json  corpus_dedupe.json
    ├── seed_papers.json  extracted_citations.json  downloaded.json  failed_downloads.json
    ├── ingested_v3.json            the current ingestion manifest (embeddinggemma-2; CITATION_INDEX_VERSION=3)
    ├── images/                     figure crops; the source for any future image re-embed, so keep them
    ├── pipeline_status.json(.lock) live progress and persistent cancellation ledger
    └── ingest.lock                 flock held while a batch is ingesting
```

Three runnable entry points sit at the root because they are the things a user
actually invokes — `app.py`, `orchestrate.py`, `watch.py`; everything they
import lives in the `research_assistant` package, installed editable so it
resolves regardless of the working directory the scripts are run from.

Everything the pipeline **writes** now lives under `data/` (`CITATION_DATA_DIR`,
default `<project>/data`, no longer the repo root) — set it to a writable path
such as `/data` on a read-only or ephemeral host.

## Prerequisites

> **Not a developer?** [HOW_TO_USE.md](HOW_TO_USE.md) opens with a
> step-by-step setup walkthrough — every command verified on a clean machine,
> with a table of what each failure message means. Start there instead.

- Python 3.10–3.12 (CI runs 3.10 and 3.12; **not 3.13+** — `lxml==4.9.4` has
  no 3.13 wheel and fails to build from source against it):
  `pip install -e .` then `pip install -r requirements.txt`.
- **An LLM + embedding backend** (`LLM_BACKEND`, `EMBED_BACKEND`):
  - `ollama` (default) — a local [Ollama](https://ollama.com) daemon with the
    models in `config.py` pulled.

    `LLM_MODEL` and `CHAT_MODEL` default to `gemma4:e2b` and `EMBED_MODEL` to
    `embeddinggemma-2` (text and images, one space) — both run locally, so
    `ollama pull gemma4:e2b` and `ollama pull embeddinggemma-2` is the whole
    setup. A `CITATION_EMBED_MODEL` set in `.env` or `data/.env` wins over the
    default, so remove a leftover `nomic-embed-text` there. Override with
    `CITATION_LLM_MODEL` / `CITATION_CHAT_MODEL` / `CITATION_EMBED_MODEL`.

    **Where settings come from.** The precedence is: the real environment
    (variables exported when the process starts) > `data/.env` (under
    `CITATION_DATA_DIR`) > the project's `.env`. A `.env` file can add a
    variable but never override one you exported. Set
    `CITATION_DISABLE_DOTENV=1` to skip every `.env` file; the test suite does,
    so a key in your `.env` cannot reach a test run.
  - `openai` — any OpenAI-compatible endpoint (`OPENAI_BASE_URL`,
    `OPENAI_API_KEY`); `huggingface` for embeddings via `huggingface_hub`.
- **GROBID** for Agent 1 — `GROBID_SERVER` defaults to
  `http://localhost:8070` (`curl localhost:8070/api/isalive`). The expected
  setup is a local container:
  `docker run --rm -d --name grobid -p 8070:8070 grobid/grobid:0.8.1` —
  [Research_Assistant_GROBID_Guide.md](Research_Assistant_GROBID_Guide.md)
  covers installing Docker and troubleshooting it. You can point the env var
  at a hosted instance instead.

  A server that is down, or that returns no reference list for a paper, does
  not stop the pipeline — Agent 1 falls back to the weaker regex extraction
  for that paper (see the Agent 1 row above). Note that this degrades
  **silently**: references then carry no DOIs, authors or years, and Agent 2
  fetches noticeably less. Check the GROBID indicator before concluding the
  pipeline is performing badly.
- **Figure Extraction**: In the modern Docling extraction pipeline (`shared/docling_extract.py`),
  vector figures and visual plots are extracted directly with clean boundaries (no caption-box overlap),
  touching subpanels are merged, and decorative artifacts ($< 60\text{ px}$) are filtered.
  Under the legacy extraction path, figure coordinates rely on GROBID; if GROBID is down, legacy
  extraction falls back to PyMuPDF text and gets no figures.

## Usage

Install the package once, editable, so `research_assistant.*` resolves from
anywhere and the three root scripts can import it:

```bash
pip install -e .
pip install -r requirements.txt
```

The whole pipeline for one idea:

```bash
python orchestrate.py --query "topological protection in disordered quantum wires" --ask
```

Or run the stages by hand:

```bash
# 0. Seed from a research idea — finds and downloads a relevant paper into data/raw/
python -m research_assistant.agents.agent0_discoverer --query "topological protection in disordered quantum wires"
#    no open-access hit? give it a link:
python -m research_assistant.agents.agent0_discoverer --query "..." --url https://arxiv.org/abs/2401.12345
#    or seed from a PDF you already have — query optional, inferred from the paper:
python orchestrate.py --seed-file path/to/paper.pdf --ask
#    (or skip Agent 0 and drop your own PDF(s) into data/raw/ by hand)

# 1. Mine the reference list of everything in data/raw/
python -m research_assistant.agents.agent1_extractor        # -> extracted_citations.json

# 2. Download the open-access PDFs of those references
export UNPAYWALL_EMAIL="you@example.com"   # Unpaywall requires a contact address
python -m research_assistant.agents.agent2_fetcher          # -> pulled_pdfs/, downloaded.json, failed_downloads.json

# 3. Ingest the downloaded PDFs into the search index
python -m research_assistant.agents.agent3_ingestor         # -> data/lancedb/ (or legacy physics_vectordb/)
python -m research_assistant.agents.agent3_ingestor --workers 4 --force   # parallel parse, re-ingest everything

# 4. Ask for a citation for one sentence of draft text
python -m research_assistant.agents.agent4_assistant --text "Anderson localization suppresses diffusion in 1D." --top_k 3

# 5. Cite a whole draft
python -m research_assistant.agents.agent5_batch_citer --file draft.txt --out cited.txt

# 6. Ingest a PDF you downloaded by hand (Agent 2 couldn't reach it)
python -m research_assistant.agents.agent6_manual_ingestor --once path/to/paper.pdf

# 7. Chat with the corpus
python -m research_assistant.agents.agent7_research_chat

# Or run the reactive daemon instead of the per-query pipeline
python watch.py
```

Or the Streamlit UI (seven top-level tabs, with Labs housing the experimental
Agent task planner and Technique transfer workspaces, and the seventh tab
rendering `HOW_TO_USE.md`):

```bash
streamlit run app.py
```

## Configuration notes

- `config.py` is the single place for model names, directory paths, and every
  tunable (chunking thresholds, rate limits, RRF constant, batch sizes).
- Writes are anchored to `CITATION_DATA_DIR` (default: `<project>/data`);
  task-planner workspaces default to `CITATION_WORKSPACE_DIR` (`<project>/workspace_runs`).
  Code is anchored to the installed package, so scripts can be run from
  anywhere.
- Storage: serverless LanceDB disk-backed zero-copy vector store with cosine metric, MVCC compaction, and embedded Tantivy full-text search at `CITATION_LANCEDB_PATH` (default `<data>/lancedb`).
- Backend & live reload: `LLM_BACKEND`, `EMBED_BACKEND`, `GEMINI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_API_KEY` /
  `HF_TOKEN`, `CITATION_LLM_MODEL`, `CITATION_CHAT_MODEL`, `CITATION_EMBED_MODEL`, `LLM_REQUEST_TIMEOUT` (default `60`s), `CITATION_OLLAMA_TIMEOUT` (default `600`s). Credential edits to `.env` or `data/.env` hot-reload automatically via `config.refresh_dotenv()`.
- Ingestion & Docling: `CITATION_DOCLING_PDF_BACKEND` (`pypdfium2` default), `CITATION_DOCLING_BATCH_SIZE` (`1`), `CITATION_DOCLING_QUEUE_MAX_SIZE` (`4`), `CITATION_DOCLING_NUM_THREADS` (`2`), `CITATION_ENABLE_OCR` (`true`), `CITATION_OCR_ENGINE` (`easyocr` | `vlm`), `CITATION_OCR_MODEL_DIR`, `CITATION_IMAGES_DIR`, `CITATION_FIGURE_CROP_DPI`,
  `CITATION_SUMMARY_MODEL`, `CITATION_SUMMARY_MAX_CHARS`, `CITATION_CHUNK_TARGET_CHARS`,
  `CITATION_CHUNK_MAX_CHARS`, `GROBID_FULLTEXT_TIMEOUT`.
- Index: `CITATION_INDEX_VERSION` (3 default; 1 and 2 open the older read-only indexes and
  need their own `CITATION_EMBED_MODEL`). A collection records its embedder and refuses a different one.
- Retrieval: `CITATION_DOC_SELECT_K` (stage-1 summary shortlist size, default `6`),
  `CITATION_DOC_FLAT_K` (extra papers from whole-corpus hybrid hits, default `6`),
  `CITATION_DOC_GATE` (LLM relevance gate, default on),
  `CITATION_GATE_BATCHED` (batched relevance gate, default on),
  `CITATION_SYNTHESIS_MODE` (`map_reduce` default, or `single`),
  `CITATION_SYNTHESIS_PER_PAPER_CHUNKS`, `CITATION_SYNTHESIS_PER_PAPER_MAX_CHARS`,
  `CITATION_SYNTHESIS_TEMPERATURE`.
- Agent 1: `GROBID_SERVER`, `GROBID_BATCH_CONCURRENCY`.
- Agent 0 & Bibliometrics: `CITATION_SEARCH_PROVIDERS` (default `arxiv,openalex,semanticscholar`,
  tried in order), `UNPAYWALL_EMAIL`, `OPENALEX_MAILTO`, `OPENALEX_API_KEY` (optional OpenAlex key for elevated daily rate limits), `S2_API_KEY` (optional Semantic Scholar key).
- Verifier & Auditor: `CITATION_JUDGEMENT_MODEL`, `CITATION_JUDGEMENT_VOTES`, `CITATION_JUDGEMENT_SELECTIVE_VOTES` (`true`), `CITATION_JUDGEMENT_SECOND_PASS` (`true`), `CITATION_JUDGEMENT_TOP_K` (default `3`, escalates to `6`), `CITATION_JUDGEMENT_ESCALATE_TOP_K`, `CITATION_JUDGEMENT_NEIGHBOUR_WINDOW`, `CITATION_JUDGEMENT_EVIDENCE_MAX_CHARS`, `CITATION_AUDIT_MAX_CLAIMS` (default `100`), `CITATION_AUDIT_DEFERRED_PAYWALL_THRESHOLD` (default `0.90`), `CITATION_AUDIT_CHECK_UNCITED` (default `false`).
- Technique Transfer: `CITATION_TRANSFER_CRITIC_MODEL`, `CITATION_TRANSFER_TEMPERATURE`, `CITATION_TRANSFER_BOTTLENECK_TEMPERATURE`, `CITATION_TRANSFER_MAX_WORKERS` (default `3`), `CITATION_TRANSFER_SCOUT_MAX_PAPERS` (default `3`), `CITATION_TRANSFER_CONTESTED_PENALTY`, `CITATION_TRANSFER_PARTIAL_SHAPE_PENALTY`, `CITATION_TRANSFER_TUNE_PENALTY`.
- Misc: `APP_PASSWORD`, `CITATION_LOG_DIR`, `CITATION_LOG_FILE=0`.

## Pipeline 2: Scientific Paper-to-Agent Task Decomposition & Replication

While Pipeline 1 builds literature corpora and answers research questions, **Pipeline 2** deconstructs scientific papers into structured Directed Acyclic Graphs (DAGs) of executable tasks for autonomous AI agents.

```
                    ┌────────────────────────┐
                    │ Scientific Paper (TEI) │
                    └───────────┬────────────┘
                                │
                                ▼
                    ┌────────────────────────┐
                    │ Protocol Miner / LLM   │
                    └───────────┬────────────┘
                                │
                                ▼
                    ┌────────────────────────┐
                    │ TaskGraph DAG Engine   │
                    │ - Cycle Detection (DFS)│
                    │ - Wave Scheduling      │
                    └───────────┬────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
┌──────────────┐        ┌──────────────┐        ┌──────────────┐
│  DevOps &    │        │ Scientific   │        │   Model      │
│  Environment │        │ Data Engine  │        │ Architect    │
└───────┬──────┘        └───────┬──────┘        └───────┬──────┘
        └───────────────────────┼───────────────────────┘
                                │
        ┌───────────────────────┴───────────────────────┐
        ▼                                               ▼
┌──────────────┐                                ┌──────────────┐
│  Experiment  │                                │ Evaluation & │
│  Runner      │                                │ Replication  │
└───────┬──────┘                                └───────┬──────┘
        └───────────────────────┬───────────────────────┘
                                ▼
                    ┌────────────────────────┐
                    │ Replication Scorecard  │
                    │ & Artifact Validation  │
                    └────────────────────────┘
```

### Components & Architecture

| Module | Location | Responsibilities |
|---|---|---|
| **Models & Graph Engine** | `research_assistant.tasks.models` | Strongly-typed dataclasses (`Task`, `TaskGraph`, `ArtifactContract`), enums (`TaskCategory`, `TaskStatus`, `AgentRole`, `ArtifactType`), cycle detection via DFS, missing dependency validation, topological wave decomposition, and task readiness calculation. |
| **Protocol Miner** | `research_assistant.tasks.extractor` | Parses TEI XML or plain text for methodology, equations, algorithms, tables, and benchmarks. Prompts LLM to deconstruct the paper into dependency-linked tasks with automatic fallback to a deterministic heuristic replication graph. Automatically triggers Markdown bundle materialization upon completion. |
| **Context Retrieval & Subgraphs** | `research_assistant.tasks.retrieval` | Builds paper-scoped reference subgraphs, dereferences methodological citations against the corpus, performs 4-facet retrieval (data, architecture, hyperparameters, evaluation), and compiles a grounded `TaskContextPack` for every task. |
| **Two-Level Critic Engine** | `research_assistant.tasks.critic` | Hierarchical critique engine (`MacroCritic`, `MicroCritic`, `RubricScorecard`). Scrutinizes DAG topology, mandatory 6 scientific phases, wave parallelizability, deliverable collision prevention (`BLOCKING`), graph size caps, instruction specificity, artifact contracts, CPU thread safety, and tensor dimensionality bloat warnings. |
| **Proposer-Critic Refinement** | `research_assistant.tasks.iteration` | Multi-turn refinement engine (`ProposerCriticEngine`). Runs up to 3 turns between proposer and critic to iteratively eliminate blocking flaws and optimize replication quality. |
| **Test Harness Generator** | `research_assistant.tasks.harness` | Generates deterministic Python test harnesses (`harness_<task_id>.py`) asserting file existence, minimum byte sizes, non-empty outputs, and tensor/tabular schemas. |
| **Agent Roles & Prompts** | `research_assistant.tasks.roles` | Specialized role definitions, capabilities, tool access, and dynamic task prompt formatting for 6 personas: `devops_agent`, `data_engineer`, `model_architect`, `experiment_runner`, `evaluation_agent`, and `audit_agent`. Includes instructions for maintaining `rationale.md`. |
| **Reflexion Runner & Dispatcher** | `research_assistant.tasks.runner` | Orchestrates topological wave execution, manages artifact routing between parent/child tasks, writes pre-execution `rationale.md` files (AUTOMAT protocol), separates simulation ratings (`DRY_RUN_VALIDATED` / `DRY_RUN_PARTIAL` / `DRY_RUN_FAILED`, failing tasks if contract harnesses fail) from autonomous ratings (`CERTIFIED_REPLICABLE` / `PARTIALLY_REPLICATED` / `REPLICATION_FAILED`), executes Two-Cycle Reflexion against test harnesses with structured error diagnostics, and compiles `execution_scorecard.md`. |
| **Workspace Manager** | `research_assistant.tasks.workspace` | Creates and manages dedicated paper root directories (`workspace_runs/<paper_id>/`), strictly protected from persistent data directories. Materializes the complete Markdown bundle (`plan.md`, `dag.md`, `scorecard.md`, `paper_summary.md`, `rationale.md`, `rationales/*.md`, `README.md`, `plan.json`, `antigravity_specs.json`). |
| **Graph Visualizer & Exporter** | `research_assistant.tasks.graph` | Color-coded Mermaid DAG flowcharts, comprehensive executive Markdown execution plans, Google Antigravity subagent invocation payloads, and atomic JSON persistence. |
| **Streamlit Interface** | `research_assistant.tasks.ui` | The **Agent task planner (experimental)** tab under Labs in `app.py`: interactive paper selection, upload staging, instant DAG synthesis, live pan/zoom Mermaid flowcharts, expandable task cards, and single-click wave execution. |
| **CLI Orchestrator** | `orchestrate_tasks.py` | Command-line interface (`marvin-tasks`) for planning (`plan`), inspecting (`show`), querying the paper's reference subgraph (`query`), and running (`run`, requiring `--allow-untrusted-code` for `--mode autonomous`) task graphs. |

### Two-Level Hierarchical Critic & Quantitative Rubric Scorecard

To ensure replication workflows are scientifically rigorous and safe to run, `critic.py` implements a two-level evaluation engine:

1. **MacroCritic (Global Graph & Topology)**:
   - **Topology**: Enforces DAG acyclicity, catches self-loops, and flags missing upstream dependencies.
   - **6 Mandatory Scientific Phases**: Verifies that the workflow spans `environment_setup`, `data_preprocessing`, `model_implementation`, `sanity_smoke_test`, `training_or_simulation`, and `metric_evaluation` / `verification_audit`.
   - **Wave Serialization**: Flags warnings if parallelizable independent tasks are unnecessarily serialized into a single line.
   - **Output Deliverable Collisions (AUTOMAT)**: Flags `macro_duplicate_output_*` as `BLOCKING` if two different tasks claim the same output file path.
   - **Graph Complexity Bloat (AUTOMAT)**: Flags `macro_graph_complexity_bloat` as `WARNING` if the graph contains >12 tasks.

2. **MicroCritic (Task-Level Contracts & Execution Safety)**:
   - **Instruction Specificity**: Flags vague task descriptions (<60 characters) and requires explicit mathematical algorithm formulation (e.g. reciprocal wavevectors and spectral cutoffs for stealthy hyperuniform disorder).
   - **Artifact Contracts**: Requires explicit file extensions and formal `ArtifactContract` schemas (shape and dtype for tensors, column dictionaries for tabular data, required keys for metrics JSON).
   - **Intra-Task Duplicate Deliverables (AUTOMAT)**: Flags `micro_contract_duplicate_out_*` as `BLOCKING` if a task lists identical output paths.
   - **Deliverable Bloat (AUTOMAT)**: Flags `micro_contract_bloat_*` as `WARNING` if an individual task declares >8 deliverables.
   - **Tensor Dimensionality Bloat (AUTOMAT)**: Flags `micro_tensor_dim_bloat_*` as `WARNING` if a tensor shape specifies dimensions >50,000 without dimensionality reduction.
   - **CPU Hardware Bounds**: Flags `cpu_oversubscription` as `BLOCKING` if compute/training tasks do not explicitly bound CPU threads (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`).

3. **Rubric Scorecard (0–100)**:
   - Evaluates three quantitative sub-scores: Topology Score, Contract Score, and Testability/CPU Safety Score.
   - A scorecard passes (`is_passing = True`) only when there are **0 blocking flaws**.

### AUTOMAT Principles: Hypothesis Logging & Complexity Control

Adapted from the AUTOMAT autoresearch framework (Cobelli & Sanvito, *Digital Discovery*, 2026):

- **Hypothesis Logging Protocol (`idea.md` / `rationale.md`)**:
  Before executing code, `runner.py` materializes `<workspace>/rationales/<task_id>_rationale.md` and updates `<workspace>/rationale.md` structured into three mandatory sections:
  1. *1. Problem Knowledge*: Objective, prerequisites, and paper context excerpts.
  2. *2. Scientific Insight*: Mathematical formulations, physical invariants, reality conditions, and symmetries.
  3. *3. Implementation Strategy & Complexity Bounds*: Output deliverables, formal artifact contracts, thread caps, and acceptance criteria.
- **Complexity and Redundancy Caps**:
  Prevents unconstrained agentic feature/deliverable explosion by blocking duplicate deliverables across or within tasks, warning on deliverable counts >8, and capping unpruned tensor dimensions at 50,000.

### Dedicated Paper Root Workspaces & Markdown Bundles

Whenever a paper is uploaded (via UI) or deconstructed (via API or CLI), `workspace.py` creates `workspace_runs/<paper_id>/` and drops a complete Markdown bundle:
- `README.md`: Workspace manifest and wave summary.
- `plan.md`: Human-readable and agent-executable replication DAG.
- `dag.md`: Interactive Mermaid diagram.
- `scorecard.md`: Two-level critic rubric scorecard and identified flaws.
- `paper_summary.md`: Extracted methodology, sections, equations, and tables.
- `rationale.md`: Master hypothesis and execution rationale.
- `rationales/*.md`: Per-task scientific rationales for each subagent.
- `plan.json` & `antigravity_specs.json`: Machine-readable specifications.

### CLI Usage

```bash
# 1. Deconstruct a paper into a task graph JSON
python orchestrate_tasks.py plan path/to/paper.tei.xml --format json -o plan.json

# 2. View the execution plan as Markdown or Mermaid diagram
python orchestrate_tasks.py show plan.json --format markdown
python orchestrate_tasks.py show plan.json --format mermaid

# 3. Query the paper's reference subgraph for a task
python orchestrate_tasks.py query plan.json -q "Hamiltonian spectral cutoff" --scope subgraph

# 4. Execute the planned task graph (dry-run simulation -> DRY_RUN_VALIDATED)
python orchestrate_tasks.py run plan.json --mode simulation --report-out report.md
```

## Pipeline 3: Cross-Disciplinary Technique Transfer (Methodology Translation)

**Pipeline 3** (`research_assistant/transfer/`) mines the corpus (and optionally scouts live open-access literature) for foundational techniques established in other disciplines and translates them to overcome target computational or experimental bottlenecks.

```
                    ┌────────────────────────┐
                    │ Target Problem Query   │
                    │ (+ Optional Source Fld)│
                    └───────────┬────────────┘
                                │
                                ▼
                    ┌────────────────────────┐
                    │ Card Search & Scouting │
                    │ (Operator-Matched)     │
                    └───────────┬────────────┘
                                │
                                ▼
                    ┌────────────────────────┐
                    │ Analogical Mapping     │
                    │ & Identifiability Check│
                    └───────────┬────────────┘
                                │
                                ▼
                    ┌────────────────────────┐
                    │ Adversarial Critic     │
                    │ Objections & Rebuttals │
                    └───────────┬────────────┘
                                │
                                ▼
                    ┌────────────────────────┐
                    │ Decoupled Prior-Art    │
                    │ & Deterministic Score  │
                    └────────────────────────┘
```

### Transfer Engine Architecture

| Module | Location | Responsibilities |
|---|---|---|
| **Transfer Engine & Deps** | `research_assistant.transfer.engine`, `deps.py` | Orchestrates grounding, optional active scouting, candidate card search, parallel seed development (`ThreadPoolExecutor`, `TRANSFER_MAX_WORKERS`), `TransferEngine`, and call accounting. |
| **Card Indexing & ChunkStore** | `research_assistant.transfer.cards`, `chunk_store.py` | Builds, stores, repairs (`repair_evidence_links`), prunes, and searches invariant `Card` structures (`CardStore`, `CardIndex`) with 5-family mathematical operator signatures; `ChunkStore` (`LanceChunkStore` / `SequenceChunkStore`) decouples `(document, seq)` lookups from offset scans. |
| **Active Scouting & Bridging** | `research_assistant.transfer.scout` | Proposes cross-disciplinary `TechniqueLead`s, supports two-topic bridging (`source_topic`), fetches missing target/source OA papers from arXiv/OpenAlex, ingests them, and materializes new verified technique cards dynamically. |
| **Stages, Premises & Replies** | `research_assistant.transfer.stages`, `premises.py`, `prompts.py`, `replies.py` | Problem grounding, 3/4-tier bottleneck abstraction (with forward-problem guards), baseline-echo filtering, domain-echo discounting (`_domain_echo_factor`), isolated transfer development, adversarial critique, revision, rebuttal verification, and nested JSON reply validation (`ReplyValidationError`). |
| **Data Models** | `research_assistant.transfer.models` | Dataclasses for `Passage`, `Premise`, `Bottleneck`, `Card`, `MappingRow`, `Identifiability`, `Step`, `Critique`, `PriorArt` (with `error` telemetry), `Scores`, `TechniqueLead`, `Transfer`, and `RunResult`. |
| **Scoring & Prior Art** | `research_assistant.transfer.scoring`, `prior_art.py` | Enforces 8 hard zero-reward gates, evaluates the 10-item `DEPTH_CHECKS` rubric, calibrates reward, and queries OpenAlex (`OPENALEX_API_KEY` supported) and arXiv independently with thread-safe rate limiting (`ARXIV_RATE_LIMIT` lock), retry, and query caching. |
| **Renderer, Store & Review** | `research_assistant.transfer.render`, `store.py`, `review.py` | Generates Markdown dossiers and Mermaid trees, atomically saves JSON + Markdown runs to `data/transfer/runs/`, and generates/scores Gate F1 card review sheets. |

### CLI Usage

```bash
# 1. Extract technique cards across the corpus (resumes incrementally; --prune-stale / --repair-links available)
python scripts/build_cards.py

# 2. Search candidate cards and bottlenecks for a query
python scripts/transfer.py -q "inverse problem parameter recovery under correlated noise" --show-cards

# 3. Execute full transfer run (optionally bridging from a source discipline with active OA scouting)
python scripts/transfer.py -q "inverse problem parameter recovery under correlated noise"
python scripts/transfer.py -q "inverse problem parameter recovery under correlated noise" -s "compressed sensing" --scout

# 4. Generate or score Gate F1 card review sheets
python scripts/review_cards.py --sheet

# 5. Evaluate transfer accuracy against retrodiction benchmarks
python scripts/evaluate_transfer.py --retrieval-only
```

## Development

```bash
make install-test   # or: pip install -e . && pip install -r requirements-test.txt
make test           # or: CITATION_LOG_FILE=0 python -m pytest tests/ -v
```

The suite (`2,526` tests across `142` files) exercises pure logic — citation parsing, monotonic DP bibliography alignment, paper naming, extractor
filing, ingestion bookkeeping, retrieval ranking, rubric enforcement, task decomposition, dry-run/autonomous DAG execution, and technique transfer — with outbound TCP sockets blocked, needing no
PyTorch, LLM backend, or GROBID. CI
(`.github/workflows/tests.yml`) runs it on Python 3.10 and 3.12 and separately
import-sweeps every module in the package to catch a broken import that no
test happens to cover.
