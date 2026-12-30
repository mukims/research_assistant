# Marvin — User Guide

Welcome to **Marvin**, your academic research workspace.

This system builds and searches an evidence-grounded academic literature library, cites scientific manuscripts, verifies citations side-by-side against full-text source papers, and supports interactive literature exploration.

---

## Interface Overview

```
┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                                          Marvin                                                                 │
│                                                                                                                                 │
│ [Audit paper] [Cite draft] [Explore topic] [Research chat] [Library] [Performance] [Guide & Labs]                              │
└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

| Tab | Purpose | Primary Input | Key Deliverables |
|---|---|---|---|
| **Tab 1: Audit paper** | Audit in-text citations in a manuscript against cited primary sources, or batch-add papers to the library | Manuscript (`.pdf`, `.docx`, `.tex`, `.bib`, `.md`, `.txt`, `.zip`) or **Quick check** pasted prose + references | Phase-1 (`<10s`) catalog/retraction triage, plain-English takeaways, side-by-side statement vs. cited-passage cards, dual-provenance VLM figure crops, secondhand source trace, paywall upload cards, optional synthesis |
| **Tab 2: Cite draft** | Non-destructively insert verified `\cite{}` attributions into a draft and audit every citation | Draft (`.txt`, `.md`, `.tex`, `.docx`, or pasted) + optional companion `.bib` | Cited draft (zero prose rewriting), compilable round-trip **`_cited.tex`**, **`_cited.docx`**, and **`_citations.bib`**, sentence report, and Agent 8 verification of inserted + pre-existing `.bib`/`\bibitem` keys |
| **Tab 3: Explore topic** | Synthesize existing library literature or discover & ingest new open-access papers from a topic | Topic query, uploaded seed PDF, or arXiv/PDF link | 3-iteration discovered seed paper(s), snowballed OA references, per-paper reading notes, `[P#]`-checked 3-part synthesis, BibTeX/Markdown export, 1-click Research Chat handoff |
| **Tab 4: Research chat** | Multi-turn conversational research studio grounded in your local library | Plain-English research questions | Token-by-token streaming answers, 5 analytical lenses, keyed sources `[S#]`, pronoun condensation, focus retention, clickable follow-up chips, persistent scratchpad |
| **Tab 5: Library** | Browse/search the corpus, upload across 12 formats, scan directories, or resolve DOIs/URLs | Files across 12 formats (`.pdf`, scans, `.docx`, `.html`, `.tex`, `.md`, `.txt`), `.zip`, folder path, or DOIs/arXiv IDs | Direct batch ingestion into LanceDB & Tantivy FTS via Universal Extractor, per-page hybrid 2-column OCR (`easyocr` / `vlm`), and interactive `PaperIndex` explorer |
| **Tab 6: Performance** | Inspect live tool telemetry, latency percentiles, error rates, and benchmark health | Time-window filter (`1h`, `24h`, `7d`, `All time`) | Live `tool_metrics.jsonl` KPIs (`Calls`, `Success %`, `P50`, `P95`), per-category/tool tables, corpus download rates, and latest Auditor & Index-v5 RAG evaluation scorecards |
| **Tab 7: Guide & Labs → How to use** | Interactive documentation, workflow walkthroughs, and FAQ | None | This user guide rendered live inside the application |
| **Tab 7: Guide & Labs → Agent task planner (experimental)** | Deconstruct scientific papers into 6-phase dependency DAGs for coding agents | Paper PDF, library selection, TEI XML, or plain-text methods | Dependency DAG flowchart, topological wave schedule, `MacroCritic` + `MicroCritic` (0–100) scorecard, Antigravity agent specs, `DRY_RUN_VALIDATED` or autonomous replication scorecard |
| **Tab 7: Guide & Labs → Technique transfer (experimental)** | Discover and adapt methods from external scientific fields to solve target bottlenecks | Problem statement / bottleneck (+ optional source discipline & live OA scouting) | Operator-matched technique cards, role-by-role analogy mappings, identifiability analysis, critic/rebuttal debate, OpenAlex + arXiv prior-art check, and Markdown/JSON dossiers |

---

## ⚡ Sidebar Controls & Telemetry

The left sidebar provides persistent visibility and control over background operations and system resources:

### 1. Real-Time Telemetry & Progress
- **Status Indicator**: Shows active personal/queued runs during execution or `🟢 Ready for a new run` when idle.
- **Workflow-Aware Stage Checklist**: Renders a sequential stage roadmap tailored to the active workflow (e.g., for manuscript audits: *1. Prepare manuscript* → *2. Extract bibliography & check catalog* → *3. Retrieve cited papers* → *4. Read & index new references* → *5. Verify in-text citations*; for topic exploration: 6 sequential stages separating *Read & summarize referenced papers* from *Synthesize related-work answer*), marking each finished stage with its outcome summary.
- **Unit-Accurate Progress & Sub-Stage Context**: Shows elapsed runtime, plain-English active sub-task (e.g. *Checking bibliography against Crossref & OpenAlex*, *Building semantic search vectors*, *Verifying claims against primary source passages*), human-readable paper titles, and accurate progress units (`references`, `papers`, `chunks`, `summaries`, `citations`, `sentences`, `search passes`).
- **Timestamped Pipeline Activity Log**: Chronological `HH:MM:SS` milestone log expanded automatically on the active run card (and collapsible in the sidebar), reporting run-scoped reference availability, catalog checks, indexing summaries, and live citation-verdict tallies without mid-word truncations.

### 2. Cooperative Pipeline Cancellation
- **"⏹️ Stop Pipeline" Button**: Appears in the sidebar and at the top of active tabs whenever a background job is running.
- **Persistent Job Cancellation Ledger**: Cancellation requests are atomically synchronized across `data/pipeline_status.json` and `data/jobs/<job_id>/status.json`. Flags persist across progress ticks without being overwritten, cleanly halting worker execution loops.
- **Safe Item-Boundary Abort**: Cancellation is checked between discrete items (between individual PDF downloads, PDF parsings, summary calls, and graph nodes). It **never** aborts mid-write or inside an in-flight LLM call, ensuring LanceDB Arrow tables and Tantivy FTS index files are never corrupted.

### 3. Multi-User Sessions, Corpus & System Metrics
- **Named Researcher Sessions & Fair Job Lanes**: When `APP_PASSWORD` is configured (local or private-cloud VM), signing in with **Your Name** + **Access Code** stores a 7-day HMAC-SHA256 browser cookie (`marvin_auth`). Active runs under **My runs** are isolated per researcher (`Switch user` logs out without aborting your server-side background jobs), scheduled fairly across two lanes (`pipeline` and `readonly`, up to 3 queued runs/user/lane) with a 30-minute stall watchdog and automatic crash/timeout resume. Toggle **Show team runs** under Recent Runs to browse colleagues' completed analyses.
- **Corpus Counters**: Total indexed documents, total chunks, median chunk size (typically ~1,000–1,200 characters), and total figure/table captions.
- **Storage Engine**: Serverless LanceDB zero-copy vector store (`physics_papers_v5` / `physics_summaries_v5` on Index v5 with `bge-m3` 1024-d, or `physics_papers_v3` / `physics_summaries_v3` on local Index v3 with `embeddinggemma-2` 768-d) with cosine metric, MVCC compaction, and embedded Tantivy FTS.
- **Active Backend Telemetry & Live `.env` Reload**: Displays the current inference backend (Vertex AI `google/gemma-4-26b-a4b-it-maas`, Google Gemini `gemini-3.5-flash-lite`, OpenAI-compatible, or local Ollama `gemma4:e2b`), active embeddings (`bge-m3` or `embeddinggemma-2`), and GROBID service status. Modifying `.env` or `data/.env` while the app is open automatically propagates updated API keys and contact emails (`config.refresh_dotenv()`) without a restart.
- **GROBID Service Controls**: Includes buttons to inspect GROBID health (cached with 10s TTL), view diagnostics, or restart the container if running locally in Docker.

---

## 📑 Detailed Tab Instructions

---

### Tab 1 — Audit paper (Multi-Format Citation Auditor, Quick Check & Ingestion)

Tab 1 is the primary verification workspace for auditing citations in research manuscripts and adding documents to your library.

#### 1. Input Modes
Choose between **Upload manuscript** and **Quick check (paste text + references)**:
* **Audit this paper (single manuscript in `.pdf`, `.docx`, `.tex` + optional `.bib`, `.md`, `.txt`, or single-paper `.zip`)**:
  1. Upload your manuscript (for LaTeX drafts with external BibTeX, upload both `.tex` and `.bib` together).
  2. *(Optional)* Enter a **Research topic / question** to guide an accompanying related-work synthesis. If left blank, the topic is inferred from the manuscript title.
  3. Configure controls (**Synthesize answer**, **Force re-run**, **Enable OCR**, **Flag uncited claims**, and **Max citations to judge** where `0` = check all).
  4. Click **Audit this paper**.
  5. *What happens:* Marvin runs a `<10s` Phase-1 bibliography & retraction check against OpenAlex and Crossref (`update-to` retractions), parses claims and references (via GROBID TEI + monotonic dynamic-programming dual-bibliography alignment for PDFs, or pure-Python `.tex`/`.bib`/`.docx`/`.md` parsing in `audit/manuscript_claims.py`), downloads open-access references + Tier-2 abstracts, indexes new references into LanceDB, isolates `[THIS CITATION]` sub-clauses in multi-citation sentences, runs 3-pass intra-document retrieval + multimodal VLM figure verification under Rubric V1.6, and traces secondhand citations to their primary source (`audit/secondhand.py`).
* **Quick check (paste text + references)**:
  1. Select **Quick check (paste text + references)**, paste a section or paragraph containing `[1]` or `(Author, Year)` / `\cite{key}` markers alongside your reference list or BibTeX entries, and run an instant audit without creating a file first.
* **Add papers to library (multiple files or `.zip` archive)**:
  1. Drop multiple papers or a `.zip` archive and click **Add papers to library** for direct deduplicated LanceDB + Tantivy FTS ingestion without running a citation audit.

---

#### 2. Execution Controls

| Control | Default | What It Does | When to Change |
|---|---|---|---|
| **Synthesize answer** | `OFF` (Audit) / `ON` (Explore) | Appends a structured multi-paper related-work synthesis alongside the audit. | Turn `ON` when you want a cross-paper overview of the cited bibliography. |
| **Force re-run** | `OFF` | Bypasses cached audit results (`AUDIT_SCHEMA_VERSION = 2`) and re-evaluates from scratch. | Turn `ON` after changing model backends or pipeline settings. |
| **Enable OCR** | `ON` | Repairs scanned or font-corrupted pages via per-page hybrid OCR (`triage_pdf_pages`) while keeping clean digital pages on fast `PyPdfium` parsing. | Turn `OFF` only if you want to skip image-only scans completely. |
| **Flag uncited claims** | `OFF` | Scans uncited body sentences (`detect_uncited_claims`) to flag empirical assertions that appear to need a reference. | Turn `ON` during pre-submission manuscript review. |
| **Max citations to judge** | `100` (`0` = all) | Caps the number of prioritized claims sent to the Rubric V1.6 judge. | Set to `0` to verify every evidential citation in very long review papers. |

---

#### 3. Understanding Tab 1 Editorial Audit Outputs

Once execution finishes, Tab 1 presents an editorial review layout designed for fast verification:

##### A. Plain-English Takeaways & Catalog Triage Banner
- **Audit Summary Banner (`summarize_audit_takeaway`)**: Plain-English summary of how many claims were checked, supported, flagged for attention, or left inconclusive due to paywalls.
- **Bibliography Catalog & Retraction Check (`summarize_bibliography_audit`)**: Reports how many cited references matched Crossref/OpenAlex records, flags metadata discrepancies (`Minor` / `Major inconsistency`), and highlights any **⛔ Retracted** sources (automatically downgrading claims resting on retracted papers).

##### B. Non-Overlapping Filter Buckets & Side-by-Side Comparison Cards
Filter claims across **`Needs attention`** (contradicted, unsupported, partial scope/strength, secondhand, or uncited), **`Supported`**, **`Inconclusive`** (`Unclear` / paywalled `abstract_only`), **`Missing PDFs`**, **`Non-claims`** (software/method/section pointers), and **`All citations`**:
- **Left Column (*Manuscript statement*)**: Your original sentence with the focal `[THIS CITATION]` sub-clause highlighted.
- **Right Column (*Passage in cited paper*)**: The exact verbatim quote (or explicitly badged `[Author Caption]` + `[VLM Visual Readout]` with inline cropped figure/sub-panel PNGs), section & page provenance, secondhand primary-source trace (`Paper A → Paper B → Primary Source C`), and a collapsible **Rubric details** drawer showing the 3-slot (`Finding`, `Scope`, `Strength`) grades and `SourceGrade` / `ReliabilityRating`.
- **Interactive Paywall Upload Cards**: Missing paywalled references provide direct DOI links and drag-and-drop PDF uploaders to add institutional copies to the library and re-run.

##### C. Reports & Downloads
- Click **📥 Download Audit Report (.md)** for a formatted Markdown report or **📥 Download Audit Data (.json)** for the complete structured JSON payload.

---

### Tab 2 — Cite draft (Non-Destructive Multi-Format Citer & Agent 8 Verifier)

Use Tab 2 to attribute an uncited or partially cited draft strictly from papers in your library—without rewriting your prose—and audit every citation.

```
┌──────────────────────────────────────────────────────────────────────────────────────────────┐
│                                Stage 1: Batch Citation (Agent 5)                             │
│  Upload (.txt/.md/.tex/.docx + optional .bib) or paste ──▶ [ Cite draft ]                    │
│  ──▶ Non-rewritten cited text + compilable _cited.tex / _cited.docx / _citations.bib         │
│                                                                                              │
│                                Stage 2: Rigorous Audit (Agent 8)                             │
│  [ Verify citations ] ──▶ Side-by-side statement vs. passage cards + .md / .json reports     │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

#### Stage 1: Automated Batch Citation (Agent 5)
1. **Input**: Upload a `.txt`, `.md`, `.tex`, or `.docx` draft (plus an optional companion `.bib` file so pre-existing citation keys resolve cleanly), or paste text directly.
   - **Pre-existing citations preserved**: Sentences that already carry `\cite`, `\citep`, or `\citet` tags are skipped during insertion and kept intact.
   - **Non-destructive round-trip exports**: Unlike older versions that flattened LaTeX to plain text, Agent 5 now splices newly verified `\cite{cite_N}` tags back into your original source structure—producing downloadable, compilable **`_cited.tex`** (via `reconstruct_cited_tex`), formatted **`_cited.docx`** (preserving Word styles and tables via `reconstruct_cited_docx`), and ready-to-compile **`_citations.bib`** (`entries_to_bibtex`).
2. **Click "Cite the draft"**:
   - **Sentence Segmentation & Batched Need Check**: Splits prose into grammatical sentences and classifies citation-worthy assertions in aligned batches of 20.
   - **Rubric-Gated Attribution (`CITATION_CITER_JUDGE=True`)**: Searches the corpus and runs Rubric V1.6 `judge()` before inserting any key—splicing `\cite{cite_N}` *only* when a passage passes `Supports` (or flagged `Partially supports`) with `span_verified=True`, and leaving unsupported sentences uncited rather than guessing.
3. **Stage 1 Deliverables**:
   - Copyable cited text + download buttons for **Cited Markdown/Text**, **`_cited.tex`**, **`_cited.docx`**, **`_citations.bib`**, key map (`_citations.json`), bipartite `(sentence_idx, cite_key)` evidence log (`_citation_evidence.json`), and per-sentence decision log (`_report.md`).

---

#### Stage 2: Verification Audit (Agent 8)
1. **Click "Verify citations"** (or upload an already-cited `.tex + .bib` / `.docx` directly in **Tab 1: Audit paper**):
   - Agent 8 replays persisted `(sentence_idx, cite_key)` evidence for newly inserted citations and resolves pre-existing author `\cite{}` keys against companion `.bib` / inline `\bibitem` entries (`resolve_bib_entries_to_corpus`), marking matched corpus papers for full Rubric V1.6 evaluation and unindexed `.bib` entries as `not_downloaded` (only keys absent from both `_citations.json` and `.bib`/`\bibitem` are marked `orphaned`).
   - Evaluates **Finding**, **Scope**, and **Strength** (plus deterministic `[Quantitative Unit Check]` for ≥ 20% shared-unit numerical deltas), escalating across Pass 1 (`top-3`, `12,000` chars) → Pass 2 (`top-6`, `24,000` chars) → Pass 3 section-wide (`36,000` chars).
2. **Verification Deliverables**:
   - Plain-English draft verification takeaway banner, side-by-side **Draft statement vs. Cited passage** cards, and downloadable **`.md`** and **`.json`** audit reports.

---

### Tab 3 — Research idea (Literature Discovery & Synthesis)

Use Tab 3 to explore a new research topic or hypothesis from scratch without uploading a PDF.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ Research idea:                                                                         │
│ [ topological protection in disordered quantum wires                                  ]│
│                                                                                        │
│ Seed paper URL (optional):                                                             │
│ [ https://arxiv.org/abs/2401.12345                                                    ]│
│                                                                                        │
│ [x] Synthesize answer   [ ] Force re-run                                               │
│ [ Explore Research Idea ]                                                              │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

#### Step-by-Step Instructions:
1. **Enter your topic**: Type your research question or idea into **Research idea** (or pick a starter from **Example Research Topics**).
2. *(Optional)* **Anchor with a Seed URL or PDF**: Paste a direct arXiv or PDF link into **Seed paper URL**, or upload a **Seed paper PDF** directly.
3. **Configure Controls**: Adjust **Synthesize answer**, **Audit seed citations**, **Synthesis depth** (defaults to `Fast (Single-pass)`; switch to `Deep (Map-Reduce notes)` for per-paper note extraction), **Force re-run**, and **Enable OCR** directly on the main form.
4. **Click "Explore Research Idea"**:
   - **Agent 0** searches arXiv, OpenAlex, and Semantic Scholar for candidate literature and downloads the seed paper.
   - **Agents 1 & 2** extract the seed's references and fetch open-access connected literature.
   - **Agent 3** chunks, embeds, and indexes all papers into LanceDB and the embedded Tantivy FTS index.
   - **Synthesis Engine** reads shortlisted papers and formulates a structured 3-part related-work synthesis.

#### Tab 3 Deliverables:
- **Seed & Downloads Card**: Lists the anchor paper and all successfully downloaded literature with DOIs.
- **Per-Paper Notes**: What each shortlisted paper establishes, its experimental/theoretical methods, and its caveats.
- **Related-Work Synthesis**:
  1. *What is established*: Consensus findings across papers.
  2. *Where the papers differ*: Competing hypotheses, contradictory observations, or divergent conditions.
  3. *The gap*: Unaddressed questions and future research directions.
- **Evidence Passages**: Verbatim excerpts from the literature with cosine similarity scores.

---

### Tab 4 — Research chat (Interactive Brainstorming Studio - Agent 7)

Tab 4 is not a generic chatbot. It is an **interactive research brainstorming studio** designed for pair-thinking, hypothesis generation, and literature debate over your indexed library.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  Brainstorming Lens: [ 🧭 Explore (Broad connections) ▼ ]  [ 🗑️ Reset ] [ 📥 Export ] │
│  ┌──────────────────────────────────────────────────────────────────────────────────┐  │
│  │ 📝 Brainstorm Scratchpad & Pinned Ideas (3 pinned)                          [▼]  │  │
│  └──────────────────────────────────────────────────────────────────────────────────┘  │
│                                                                                        │
│  User: How does carrier mobility scale with thickness in MoS2?                        │
│  Searched literature for: "thickness dependent carrier mobility monolayer few-layer"  │
│                                                                                        │
│  Agent 7: In few-layer MoS2, field-effect mobility increases from 10 cm²/Vs in         │
│  monolayers up to ~100 cm²/Vs in 5-10 layer flakes [S1], primarily due to...          │
│                                                                                        │
│  ▶ Sources Used (3): [S1] Radisavljevic et al. · [S2] Das et al.                      │
│  [ 📌 Pin Takeaway to Scratchpad ]                                                     │
│                                                                                        │
│  💡 Suggested Next Questions:                                                          │
│  [ What scattering mechanisms dominate in monolayers? ]  [ Compare hBN encapsulation ]│
└────────────────────────────────────────────────────────────────────────────────────────┘
```

#### 1. The Five Analytical Lenses
Use the dropdown at the top left to switch the analytical focus of the discussion:

1. **🧭 Explore (Broad connections)**: Synthesizes high-level themes, maps out foundational principles, and connects distinct threads across papers.
2. **💡 Gaps (Literature blind spots)**: Actively identifies untested parameter regimes, unmeasured variables, and unanswered questions explicitly noted by authors.
3. **⚔️ Contradictions (Competing theories)**: Identifies conflicting data points, competing theoretical models, or irreconcilable experimental results between different groups.
4. **🧪 Hypotheses (Novel proposals)**: Formulates novel, testable research hypotheses bridging separate studies in your library.
5. **🔬 Methodology (Protocols & measurement)**: Focuses on sample preparation methods, synthesis routes, measurement conditions, error bounds, and simulation techniques.

*Tip:* When you switch lenses, quick starter questions appear below the toolbar to help prompt exploration in that mode.

---

#### 2. Advanced Retrieval & Memory Architecture

* **Automated Query Condensation**:
  * In a multi-turn conversation, you can ask pronouns or shorthand follow-ups (e.g., *"What about at cryogenic temperatures?"*).
  * Agent 7 uses a zero-temperature model pass to rewrite the query into an independent, keyword-dense literature search query before retrieving.
* **Turn-to-Turn Focus Search**:
  * In addition to global hybrid search, the system performs a dedicated search restricted to the papers cited in your immediate prior turn, enabling seamless follow-up questions.
* **Dynamic Context Window Budgeting (`CHAT_WINDOW_TOKENS`)**:
  * When running on Google Gemini, the agent utilizes a **32,768-token window**, retaining dozens of conversation turns verbatim.
  * When running on local CPU Ollama, it maintains a strictly enforced **4,096-token budget** to prevent CPU lockups.
* **Rolling Conversation Memory**:
  * If conversation length approaches the token window limit, older turns are not lost; they are automatically condensed into a rolling `MEMORY` block that stays in the system prompt.

---

#### 3. Interactive Tools in Tab 4

* **Interactive Source Inspector (`▶ Sources Used`)**:
  * Expand the source list under any response to see each cited reference `[S#]`.
  * Inspect the exact document title, section heading, page number, and verbatim passage text used to construct the answer.
* **Suggested Next Questions (Clickable Chips)**:
  * At the end of each response, the assistant generates 2–3 logical follow-up questions.
  * Click any chip to immediately submit that question for the next turn.
* **Brainstorm Scratchpad & Pinned Ideas**:
  * Click **📌 Pin Takeaway to Scratchpad** under any assistant response to save key findings, or type a custom note in the scratchpad drawer.
  * Pinned notes persist throughout your session and are automatically included in exports.
* **Exporting Sessions**:
  * Click **📥 Export (.md)** to download a complete, formatted Markdown transcript with conversation history, cited sources, and pinned notes.
  * Click **💾 Export JSON** for structured programmatic analysis.

---

### Tab 5 — Library (12-Format Ingestion, Search, Folder Scan & OCR)

Tab 5 manages your local or team knowledge base directly inside LanceDB and the embedded Tantivy FTS index.

#### 1. Library Sub-Tabs & Ingestion Sources
* **🔎 Browse & Search**: Run hybrid semantic + BM25 queries directly across your library and filter the interactive `PaperIndex` document inventory (`ingested_v5.json` / `ingested_v3.json` joined with `PaperIndex`, `downloaded.json`, and `seed_papers.json`) by title, author, venue, DOI, or arXiv ID.
* **📁 Upload Files (12 Universal Formats + `.zip` + DOIs/URLs)**:
  - Drag and drop `.pdf`, `.png`, `.jpg`, `.jpeg`, `.tiff`, `.tif`, `.docx`, `.html`, `.htm`, `.md`, `.txt`, or `.tex` files, or an entire `.zip` archive (up to 500 MB total, 100 MB single-file ZIP-bomb protection).
  - Or paste a list of DOIs, arXiv IDs, or direct PDF URLs (one per line) for SSRF-guarded open-access resolution.
* **📂 Scan Local Directory** *(local mode only; hidden automatically in cloud multi-user mode)*:
  - Point Marvin to any local directory on disk (e.g. `/Users/you/papers/`) with optional recursive scanning.

#### 2. Per-Page Hybrid OCR & Multimodal Extraction
* **Per-Page Triage (`triage_pdf_pages`)**: Clean digital pages stay on fast `PyPdfium` parsing while scanned or font-corrupted pages inside digital/hybrid PDFs are re-OCRed automatically with adaptive two-column gutter ordering (`easyocr` offline on MPS/CUDA/CPU, or `vlm` via Vertex/Gemini/Ollama vision).
* **Equations, Footnotes & Figures**: Preserves footnotes (`FootnoteItem`), stitches VLM-transcribed equations onto surrounding symbol definitions, and links prose paragraphs bidirectionally (`linked_seqs`) to tables and VLM-analyzed figures.

---

### Tab 6 — Performance (Live Tool Telemetry & Evaluation Health)

Tab 6 provides read-only operational observability over `data/tool_metrics.jsonl` and corpus evaluation artifacts:
* **Time-Window Filter**: Filter live telemetry across `Last 1 hour`, `Last 24 hours`, `Last 7 days`, or `All time`.
* **Top KPI Banner & Category Breakdowns**: Tracks total calls, success rate, and `Avg` / `P50` / `P95` latencies across `retrieval` (`hybrid_search`, `rerank_candidates`, `research_answer`), `validation` (`citation_judge`), `ingestion` (`ingest_pdfs`), and `llm` (`llm_chat`), alongside model call shares and live verdict distributions.
* **Pipeline & Eval Health Snapshot**: Displays OA reference download success rates, total ingested documents, Task Planner run counts, and headline accuracy/faithfulness metrics from the latest `auditor-eval.json` and `rag-eval.json` runs (plus recent error diagnostics).

---

### Tab 7 — Guide & Labs (`How to use` + Experimental R&D Workspaces)

Tab 7 nests three sub-tabs: **How to use** (this live user guide) and two experimental **Labs** engines (**Agent task planner** and **Technique transfer**—treat what those two produce as leads, not settled findings).

#### Labs: Agent task planner (experimental — Scientific Paper-to-Agent Task Decomposition)

The Agent task planner (the first sub-tab under **Labs**) deconstructs complex scientific papers into structured Directed Acyclic Graphs (DAGs) of executable tasks assigned to specialized AI subagents for autonomous replication.

##### 1. Input Options & Automatic Workspace Creation
* **Select Ingested Paper**: Pick an existing paper from your local library or TEI extraction directory.
* **Upload New Paper**: Upload a new `.pdf`, GROBID `.tei.xml`, or plain text `.txt` methodology notes.
* **📁 Instant Workspace Materialization**: As soon as a paper is uploaded or deconstructed, the system automatically creates a dedicated root directory at `workspace_runs/<paper_id>/` (anchored safely outside persistent databases). It copies the manuscript and immediately drops:
  - `README.md`: Workspace overview and execution waves manifest.
  - `paper_summary.md`: Extracted abstract, theoretical methodology sections, and tables.

##### 2. Configuration & Synthesis
* **⚡ Fast Heuristic Mode**: Instantly generates an authentic replication graph covering all scientific phases without querying an external LLM (ideal for offline use and fast CI).
* **Execution Mode**: Choose between:
  - **🧪 Dry-Run Simulation**: Validates graph acyclicity, generates task rationales, checks prerequisite inputs, and writes deterministic dummy deliverables.
  - **🤖 Autonomous Agent Execution**: Uses specialized coding subagents to synthesize code, executes tasks against generated test harnesses in a subprocess, and applies Two-Cycle Reflexion with structured failure diagnostics if an assertion fails.
* Click **⚡ Deconstruct into Task Graph**.

##### 3. Complete Markdown Bundle Materialization
Upon deconstruction, the paper's root directory (`workspace_runs/<paper_id>/`) is automatically populated with a full suite of Markdown files:
- [`plan.md`](#): The complete replication DAG specification with wave sequencing, inputs, deliverables, and acceptance criteria.
- [`dag.md`](#): Interactive Mermaid flowchart dependency diagram.
- [`scorecard.md`](#): Quantitative rubric scorecard from the Two-Level Critic Engine.
- [`paper_summary.md`](#): Formatted abstract, methodology, equations, and tables extracted from the paper.
- [`rationale.md`](#): Master scientific hypothesis, physical invariants, and complexity bounds.
- [`rationales/<task_id>_rationale.md`](#): Individual task rationales documenting *Problem Knowledge*, *Scientific Insight*, and *Implementation Strategy & Complexity Bounds*.
- [`plan.json`](#) & [`antigravity_specs.json`](#): Machine-readable execution specifications.

##### 4. The Two-Level Critic Engine & Quantitative Rubric
Before any task executes, the graph is scrutinized by a Two-Level Critic:
* **MacroCritic**:
  - Checks for DAG cycles, self-loops, and missing upstream dependencies.
  - Enforces mandatory coverage across the **6 Scientific Replication Phases**: `environment_setup`, `data_preprocessing`, `model_implementation`, `sanity_smoke_test`, `training_or_simulation`, and `metric_evaluation` / `verification_audit`.
  - Flags **cross-task deliverable collisions** (`macro_duplicate_output_*` as `BLOCKING`) to prevent output ownership conflicts.
  - Warns against over-fragmented graph bloat (>12 tasks).
* **MicroCritic**:
  - Enforces operational instruction specificity (mathematical formulations, cutoff wavevectors).
  - Enforces formal `ArtifactContract` schemas (tensor shapes, dtypes, tabular columns, JSON keys).
  - Enforces single-threaded CPU safety (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`).
  - Flags intra-task duplicate outputs (`BLOCKING`), deliverable bloat (>8 deliverables), and unpruned tensor dimensionality bloat (>50,000 dimensions).
* **Rubric Scorecard (0–100)**: Computes quantitative scores for topology, contracts, and testability.

##### 5. Deliverables & Views
* **📊 Interactive DAG Flowchart**: Dynamic pan/zoom Mermaid diagram color-coded by task category and agent role.
* **📑 Execution Schedule & Tasks**: Tasks grouped into parallel execution waves with expandable task cards showing objectives, required input artifacts, deliverables, acceptance criteria checkboxes, and context excerpts from the paper.
* **🤖 Antigravity Agent Specs**: Formatted subagent invocation specs ready for multi-agent delegation.
* **🚀 Dispatch & Execution**: Single-click execution across waves with progress tracking, artifact hash calculation, and automated generation of a **Replication Scorecard**:
  - **Simulation Dry Run**: Emits `DRY_RUN_VALIDATED` (`DRY_RUN_PARTIAL` / `DRY_RUN_FAILED` if any contract harness fails), explicitly noting that stub deliverables were tested rather than scientific code.
  - **Autonomous Mode** (requires acknowledging the unsandboxed-code checkbox): Emits `CERTIFIED_REPLICABLE`, `PARTIALLY_REPLICATED`, or `REPLICATION_FAILED` based on subprocess harness pass rates.
* **📥 Downloads**: Export the complete plan as JSON, Markdown, or Antigravity JSON.

---

#### Labs: Technique transfer (experimental — Cross-Disciplinary Methodology Discovery)

The Technique transfer sub-tab (the second one under **Labs**) discovers and adapts techniques from unrelated scientific disciplines to overcome target bottlenecks in your research.

```
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                   Technique Transfer Engine                                      │
│                                                                                                  │
│  [Problem / Bottleneck] ──▶ Card Search / Scout ──▶ Analogical Mapping ──▶ Critic ──▶ Scorecard  │
│  (+ Optional Source Field)   (Operator-Matched)      (Identifiability)     Debate     (Prior Art)│
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

##### 1. Input & Discovery Options
* **Target Problem or Bottleneck**: Enter your specific physical question, computational bottleneck, or mathematical obstacle (e.g. `recovering continuous parameters from noisy spectra` or `phase retrieval in high-dimensional non-convex optimization`).
* **Source Discipline / Bridge Topic (optional)**: Specify a second discipline (e.g. `compressed sensing` or `statistical mechanics`) to steer cross-disciplinary technique bridging toward that field.
* **Active LLM-Guided Discovery (`enable_scout`)**: When enabled, proposes cross-disciplinary technique leads for each bottleneck, searches arXiv/OpenAlex for missing open-access papers, ingests them, and builds verified technique cards on the fly.
* **Example Starters**: Click any of the pre-filled chips to explore canonical transfer scenarios:
  - *Inverse problem parameter recovery under correlated noise*
  - *Topological protection in disordered one-dimensional lattices*
  - *Phase retrieval in high-dimensional non-convex optimization*
  - *Diffusion-based generative sampling with physical conservation laws*
* **Candidate Cards to Explore**: Slider controlling how many candidate methods from the card index are mapped and evaluated per bottleneck.
* **Prior Art Cutoff Year**: Optional filter to restrict prior-art validation to literature published before a certain year (useful for retrodiction benchmarks).
* **Proposal Temperature**: Sampling temperature balancing conservative analogical mappings with creative cross-disciplinary transfers.

##### 2. The 4 Transfer Pipeline Stages
1. **Technique Cards, Operator Matching & Bottleneck Abstraction**: Matches your abstracted bottlenecks against invariant technique cards (`data/transfer/cards.jsonl`), combining dense cosine similarity, lexical overlap, 5-family mathematical operator-signature bonuses, baseline-echo filtering, and domain-echo discounting.
2. **Analogical Role-by-Role Mapping (Parallel Seed Development)**: Develops candidate seeds in parallel (`CITATION_TRANSFER_MAX_WORKERS`, default 3) and formulates each transfer:
   - Maps source variables/entities directly to target domain counterparts.
   - Assesses mathematical identifiability (whether target observations mathematically determine unknown parameters).
   - Formulates concrete implementation steps, baseline benchmarks, specific predictions, and refutation criteria.
3. **Adversarial Critic Debate & Rebuttal Verification**: An adversarial reviewer raises strict domain objections (e.g., breakdown of scale separation, gauge ambiguity, non-convexity). The proposer must refute each objection with mathematical reasoning or concede the limitation, and the critic verifies whether each rebuttal holds.
4. **Calibrated Scoring & Resilient Prior-Art Verification**:
   - Gating criteria: Rejects transfers with contradicted premises, fatal conceded assumptions, unverified cards, off-target metrics, or unidentified parameters.
   - Depth & alignment scoring: Evaluates the 10-item structural transfer checklist and calibrates reward by premise support, problem-shape match, mechanism overlap, and contested/tune penalties.
   - Prior-art search: Queries OpenAlex (`OPENALEX_API_KEY` supported) and arXiv independently with thread-safe rate limiting and retry so single-provider throttling never silences surviving hits.

##### 3. Deliverables & Inspection Views
Completed runs are automatically persisted as JSON and Markdown under `data/transfer/runs/`.
* **📄 Full Transfer Report**: Formatted Markdown document containing complete mapping tables, mathematical formulations, critic objections, rebuttals, critic checks, refutation tests, and prior art status.
* **🌳 Transfer Tree**: Interactive Mermaid diagram visualizing the lineage from target bottleneck to source cards, transfer proposals, and final verdicts.
* **💾 Raw JSON**: Machine-readable JSON export of the entire transfer payload (`RunResult`).

---

### Tab 7 — How to use (In-App Reference)

Tab 7 renders this complete guide directly within the web application, providing instant access to instructions, toggle descriptions, and troubleshooting steps without needing to inspect code or terminal consoles.

---

## ❓ Frequently Asked Questions & Best Practices

### 1. What does the "Score" mean in Tab 1?
The score shown beside shortlisted papers in Tab 1 is a **semantic topic relevance score**:
$$\text{Relevance Score} = 1.0 - \text{Cosine Distance}$$
It measures how closely the paper's summary matches your research query. It is a retrieval metric used to select relevant papers, **not** a verification of claim truthfulness.

### 2. How are figures and plots verified without confusing AI descriptions for author prose?
Legacy `figure_image` and v2 `figure_description` rows remain excluded from retrieval (`EXCLUDED_FROM_EVIDENCE`). In **Index v5**, `shared/figure_agent.py` performs a 2-pass agentic VLM readout (zooming individual multi-panel sub-plots when needed) and `judgement/evidence.py` enforces **Dual-Provenance Verification**: author-written caption text is labeled `[Author Caption — Figure N]` (`provenance="author_verbatim"`), whereas AI plot readouts are distinctly labeled `[VLM Visual Readout — Figure N]` (`provenance="figure_vlm"`) and paired with the actual cropped figure PNG attached to multimodal judge calls. Every audit card badges which provenance backed the verdict so visual readouts never masquerade as author-written sentences.

### 3. What should I do if a paper is paywalled?
1. Check Tab 1's **⏳ Pending Evidence (Deferred)** tab.
2. Review the missing paper title and DOI.
3. Download the PDF using your institutional or personal access.
4. Drop the PDF into the corresponding uploader card and click **⚡ Re-run Audit with Uploaded Papers**.

### 4. How do I clear or reset the corpus?
Your indexed data lives in the `data/` directory. 
- To start a new project while keeping the app clean, you can point `CITATION_DATA_DIR` to a different directory.
- Never manually delete vector database files while the application or ingestion daemon is running.

---

## 💻 Local Developer & Setup Guide

### 1. Environment Requirements
- **Operating System**: Linux (Ubuntu 22.04+, Debian 12) or macOS (Apple Silicon or Intel).
- **Python**: `>= 3.10, < 3.13` (Python 3.11 or 3.12 recommended).
- **Docker**: For running the GROBID TEI extraction container.
- **RAM**: Minimum 8 GB (12 GB+ recommended for local Ollama).

---

### 2. Quickstart Installation

```bash
# 1. Clone repository
git clone https://github.com/mukims/research_assistant.git
cd research_assistant

# 2. Create and activate Python virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies in editable mode
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# 4. Start GROBID Docker service
docker run --rm -d --name grobid -p 8070:8070 grobid/grobid:0.8.1

# 5. Set up inference & embedding models
# Option A: Local Ollama (Default Index v3 CPU; or pull bge-m3 when CITATION_INDEX_VERSION=5)
ollama pull gemma4:e2b
ollama pull embeddinggemma-2
# For Index v5 (1024-d bge-m3 + Universal Extractor):
# ollama pull bge-m3 && export CITATION_INDEX_VERSION=5

# Option B: Hosted Google Gemini or Vertex AI Gemma 4 26B MaaS
export GEMINI_API_KEY="your-gemini-api-key"
# Or on GCP with Application Default Credentials:
# export LLM_BACKEND=vertex VERTEX_PROJECT="your-gcp-project-id" CITATION_INDEX_VERSION=5

# 6. Run automated test suite (2,909 hermetic tests)
make test          # or: CITATION_LOG_FILE=0 pytest tests/ -q

# 7. Start GROBID + application on 127.0.0.1 (recommended)
make up            # or: deploy/local.sh up  (Docker Compose alternative: make docker-up)
```

---

### 3. Essential Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(None)* | Activates hosted Gemini inference (`gemini-3.5-flash-lite` via Google's OpenAI-compatible endpoint). |
| `LLM_BACKEND` | `ollama` (`openai` if Gemini key set) | Inference backend: `ollama` (local), `openai` (OpenAI/Gemini-compatible), or `vertex` (`google/gemma-4-26b-a4b-it-maas`). |
| `VERTEX_PROJECT` | *(None)* | GCP project ID for `LLM_BACKEND=vertex` (uses auto-refreshed ADC OAuth tokens). |
| `CITATION_CHAT_MODEL` | `gemma4:e2b` / `gemini-3.5-flash-lite` / `google/gemma-4-26b-a4b-it-maas` | Model used for research chat and literature synthesis. |
| `APP_PASSWORD` | *(None)* | Optional access code enabling named researcher login and 7-day HMAC-SHA256 session cookies (`marvin_auth`). |
| `UNPAYWALL_EMAIL` | *(None)* | Contact email required for Unpaywall OA lookups and Crossref/OpenAlex polite pools. |
| `OPENALEX_API_KEY` | *(None)* | Optional OpenAlex API key unlocking 30 req/s and `content.openalex.org` full-text PDF downloads. |
| `CITATION_LANCEDB_PATH`| `data/lancedb` | Path to persistent serverless LanceDB tables (`physics_papers_v5` / `physics_papers_v3`). |
| `LLM_REQUEST_TIMEOUT` | `60` | Request timeout in seconds for hosted LLM calls (`CITATION_OLLAMA_TIMEOUT=600` for local Ollama). |
| `CITATION_EMBED_MODEL`| `bge-m3` (`v5`) / `embeddinggemma-2` (`v3`) | Embedding model verified per index by `db.check_embedder()`. |
| `CITATION_INDEX_VERSION` | `3` (`5` on GCE VM) | Active corpus schema version: `5` = Universal Extractor + VLM figure readouts + `bge-m3` (1024-d); `3` = local fallback (`embeddinggemma-2` 768-d); `4` = Cloud Run `gemini-embedding-001`. |
| `CITATION_CHAT_WINDOW_TOKENS` | `32768` (hosted) / `4096` (Ollama) | Maximum token budget Agent 7 uses for conversation fitting before rolling memory folding. |
| `CITATION_DATA_DIR` | `data/` | Path to persistent storage volume containing LanceDB tables, pulled PDFs, VLM & Docling caches, telemetry, and manifests. |
