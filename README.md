# Marvin the Citebot 🤖

*Autonomous Academic Research Assistant*

**He cites your draft for you. He also judges you for not reading the papers.**

Hand him a half-written manuscript and a vague research idea. He'll find the
seed paper, raid its references, read every open-access PDF you were
"definitely going to get to", and put a `\cite{}` in every sentence that
needs one.

Then he checks his own work. For every citation, he confirms the paper
actually says what you claimed. If it doesn't, he tells you. He will not lie
for you. He has standards, even if you've abandoned yours.

Marvin blames AI for all of this. Humans used to read papers, he says. Now
they ask a chatbot, get a confident answer, and cite a paper that doesn't
exist. Every `\cite{}` Marvin writes points at a PDF he has actually read;
there is no other kind in his index.

The irony of being an AI himself is not lost on him. It's a big part of why
he's so miserable.

He didn't start out as a citation tool. He started because I wanted something
to brainstorm with — smart enough to be worth arguing with, and grounded
enough that it could only argue from papers it had actually read. That's still
the heart of him: hand him an idea and he tells you what's already been done
on it, then argues about the rest in the chat tab. The citing came later, once
he'd read everything anyway and had opinions about your draft.

He has a side job too. Hand him a paper and he reads its method as a recipe:
a dependency graph of replication tasks — environment, data, model, training,
evaluation, audit — each assigned to a specialised coding-agent role. He
considers this beneath him, and does it anyway. See the **Agent task planner**
tab below.

And a newer one, which he trusts least of all: give him a problem and he goes
looking in other fields for a technique that already solved something of the
same shape. See [Borrowing from other fields](#borrowing-from-other-fields).

## A note on where he lives

By default, Marvin lives on your machine and nowhere else. `deploy/local.sh up`
starts him on `127.0.0.1` with GROBID for company, and nothing outside the room
can knock. If you want a small research group to share one corpus without
handing unpublished drafts to third-party SaaS, `deploy/gcp_cpu_vm.sh` puts the
same stack on a scheduled private-cloud CPU VM behind Caddy HTTPS, a 7-day
HMAC-signed researcher access cookie (`APP_PASSWORD`), a two-lane fair job
queue, Vertex AI `google/gemma-4-26b-a4b-it-maas`, and local CPU `bge-m3`
embeddings (Index v5). How both work is in [deploy/README.md](deploy/README.md).

With local models he can be miserable for free, forever. See
[Running him at home](#running-him-at-home).

> Marvin introduces himself consistently across the application, user guide, and pipeline.

## What he does

Seven top-level tabs (`research_assistant/ui/layout.py`). The sixth,
**Performance**, tracks live tool latency, error rates, and corpus/eval health.
The seventh, **Guide & Labs**, holds the instructions (which nobody reads, which
he has noticed) alongside the experimental **Agent task planner** and
**Technique transfer** workspaces: treat what those two produce as leads, not
findings.

| Tab | You give him | He gives you |
|-----|--------------|--------------|
| **Audit paper** | one manuscript (`.pdf`, `.docx`, `.tex`, `.bib`, `.md`, `.txt`, or `.zip`) to **Audit this paper**, **Quick check (paste text + references)**, or multiple files / a ZIP to **Add papers to library** | Phase-1 (`<10s`) Crossref + OpenAlex bibliography & retraction triage; GROBID TEI + monotonic dynamic-programming dual-bibliography alignment (or pure-Python `.tex`/`.bib`/`.docx`/`.md` claim extraction); open-access reference fetching; 3-pass intra-document retrieval + 2-pass VLM figure/sub-panel judging with dual provenance (`author_verbatim` vs. `figure_vlm`); secondhand primary-source bibliography tracing (`Paper A → Paper B → Paper C`); optional uncited-claim detection; plain-English editorial takeaways; side-by-side *Manuscript statement vs. Cited passage* cards; DOI upload cards for paywalled references; and optional related-work synthesis |
| **Cite draft** | a `.txt`, `.md`, `.tex`, or `.docx` draft (plus optional companion `.bib`), uploaded or pasted | a non-rewritten cited draft where every inserted `\cite{cite_N}` passed Rubric V1.6 verbatim verification, downloadable compilable round-trip **`_cited.tex`**, formatted **`_cited.docx`**, and **`_citations.bib`** files, a key → source map (`_citations.json`), bipartite evidence log (`_citation_evidence.json`), a sentence-by-sentence report (`_report.md`), and an Agent 8 verdict on both newly inserted and pre-existing `.bib`/`\bibitem` citations |
| **Explore topic** | a research idea, an uploaded seed PDF, or a seed link (arXiv or direct URL) | a corpus built via 3-iteration adaptive discovery (`arXiv` → `OpenAlex` → `Semantic Scholar`) + reference snowballing, starter prompt exploration, a `[P#]`-checked synthesis of what's already been done (fast single-pass or deep Map-Reduce notes), an optional audit of the seed paper, Markdown/BibTeX export, and an instant handoff button to brainstorm the findings in Research Chat |
| **Research chat** | questions | streamed `[S#]`-grounded answers over the corpus across 5 analytical lenses (`explore`, `gaps`, `contradictions`, `hypotheses`, `methodology`), with pronoun condensation, turn-to-turn focus retention, clickable follow-up chips, and `.md`/`.json` transcript export |
| **Library** | files across 12 formats (`.pdf`, `.png`, `.jpg`, `.jpeg`, `.tiff`, `.tif`, `.docx`, `.html`, `.htm`, `.md`, `.txt`, `.tex`), a `.zip` archive, a local folder, or a list of DOIs/arXiv IDs/URLs | batch ingestion into serverless LanceDB and embedded Tantivy FTS via the Universal Extractor, continuous parallel parse + pipelined commit workers, two-layer pre-parse deduplication, per-page hybrid 2-column OCR (`easyocr` or `vlm`), and a `PaperIndex`-backed corpus explorer |
| **Performance** | an optional time-window filter (`1h`, `24h`, `7d`, `All time`) | live operational telemetry from `tool_metrics.jsonl` (call counts, success rates, `P50`/`P95` latencies, model and verdict distributions) plus corpus download rates and the latest deterministic Auditor & Index-v5 RAG benchmark scorecards |
| **Guide & Labs** | either nothing (**How to use**), a paper (**Agent task planner**, experimental), or a technical bottleneck (**Technique transfer**, experimental) | [HOW_TO_USE.md](HOW_TO_USE.md) rendered live in-app; a 6-phase replication task DAG audited by `MacroCritic` + `MicroCritic` (`DRY_RUN_VALIDATED` simulation or 2-cycle reflective `autonomous` execution); or an operator-matched cross-disciplinary technique transfer dossier with live OA scouting, adversarial critic/rebuttal checks, and decoupled OpenAlex + arXiv prior-art scoring |

Cite draft and Research chat need a corpus, so build one in Library,
Audit paper, or Explore topic first. Citing a single sentence is not a tab;
it is Agent 4 on the command line (see [PIPELINE.md](PIPELINE.md)).

## How he works

Marvin is nine agents in a trench coat, joined by files on disk rather than
function calls, so when one of them dies halfway — and one of them will — the
run resumes where it stopped.

```
research idea ─┐
PDF / ZIP ─────┼─► Agent 0  find a seed paper           arXiv → OpenAlex → Semantic Scholar
Folder / URLs ─┤   Agent 1  raid its reference list     GROBID, regex fallback when it's down
Scanned notes ─┘   Agent 2  fetch open-access PDFs      Unpaywall → Europe PMC → arXiv
                   Agent 3  read, chunk, embed, summarise   LanceDB + Tantivy FTS, one summary per paper
                            │ (Docling multimodal parsing + local EasyOCR / VLM for scans)
            ┌───────────────┼──────────────────────┐
            ▼               ▼                      ▼
        Agent 4         Agent 5 ──► Agent 8     Agent 7
        one sentence    whole draft, then       multi-turn chat
        → \cite{key}    audit every \cite       over the corpus

        Agent 6  ingests PDFs you drop in by hand, scans entire folders, or parses image-only notes
```

Agent 4 is the command-line way to cite one sentence. The app's **Citation
auditor** tab runs the same chain on a published paper and points Agent 8 at the
paper's *own* citations.

The **Agent task planner** is a second pipeline (`research_assistant/tasks/`,
[PIPELINE.md](PIPELINE.md) calls it Pipeline 2). It reads the paper's methods
(GROBID TEI, or PyMuPDF text for a bare PDF). If the paper is already in the
corpus it retrieves evidence for four facets — data, architecture,
hyperparameters, evaluation — from it (`TASK_ENABLE_AUTO_INGEST=1` ingests the
paper first), and constructs a paper-scoped reference subgraph to dereference
methodological citations.

A proposer–critic loop of at most three turns rewrites the task graph against a
**Two-Level Hierarchical Critic Engine**:
- **MacroCritic**: Verifies DAG acyclicity, dependency validity, topological wave
  parallelizability, and mandatory coverage across the six scientific phases
  (`environment_setup`, `data_preprocessing`, `model_implementation`,
  `sanity_smoke_test`, `training_or_simulation`, `metric_evaluation` / `verification_audit`).
  Also enforces single-owner deliverables (`macro_duplicate_output_*` blocking)
  and warns against over-fragmented graph bloat (>12 tasks).
- **MicroCritic**: Scrutinizes task instruction specificity (operational parameters,
  first-principles algorithms), enforces formal `ArtifactContract` schemas
  (shapes, dtypes, columns, keys), prevents intra-task duplicate outputs and
  deliverable bloat (>8 deliverables), warns against unpruned tensor bloat (>50,000 dimensions),
  and strictly verifies hardware CPU bounds (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`).
- **Quantitative Rubric Scorecards (0–100)**: Rates topology, contracts, and testability.

Whenever a paper is uploaded or asked to be deconstructed, the system creates a
dedicated root directory (`workspace_runs/<paper_id>/`) and automatically drops a
complete suite of inspectable Markdown artifacts:
- [`plan.md`](#): Complete DAG replication plan with wave sequencing and artifact contracts.
- [`dag.md`](#): Mermaid flowchart dependency diagram.
- [`scorecard.md`](#): Quantitative critic rubric scorecard and identified flaws.
- [`paper_summary.md`](#): Extracted abstract, theoretical framework, methodology sections, and tables.
- [`rationale.md`](#): Consolidated scientific hypothesis and complexity bounds (adapting the AUTOMAT protocol).
- [`rationales/*.md`](#): Individual subagent task rationales documenting *Problem Knowledge*, *Scientific Insight*, and *Implementation Strategy*.
- [`README.md`](#): Workspace index and execution waves manifest.
- [`plan.json`](#) & [`antigravity_specs.json`](#): Machine-readable specifications for autonomous multi-agent teams.

When executed, a **Two-Cycle Reflexion Runner** runs tasks wave-by-wave, generates
deterministic acceptance test harnesses, parses structured failure diagnostics
(exit code, error type, failing assertions, missing files, tracebacks), and gives
failing tasks one reflection cycle to refine deliverables before compiling a
final `execution_scorecard.md`. Read the scorecard for what it is: simulation
mode (`--mode simulation`) validates DAG wiring and contract schemas over stub
artifacts and earns `DRY_RUN_VALIDATED` (`DRY_RUN_PARTIAL` / `DRY_RUN_FAILED` if
a contract check fails), never `CERTIFIED_REPLICABLE`. Even in `--mode autonomous`,
`CERTIFIED_REPLICABLE` (at 99%+) and `PARTIALLY_REPLICATED` (from 70%) measure the
share of tasks whose generated contract harness passed — not whether the paper's
reported benchmark numbers were reproduced.

Retrieval is two-stage so his reading stays bounded as the corpus grows:
shortlist papers by their one-paragraph **paper summaries** plus the papers
behind the best whole-corpus chunks, let the model drop the off-topic ones,
then run the detailed hybrid (vector + keyword) chunk search only over what
survives (at most 8 papers).

Agent 8 is the one that keeps him honest. For every `\cite{}` Agent 5
inserted — or, in the Citation auditor, every in-text citation in the paper you
uploaded — it pulls the best-matching passage back out of that paper and puts
the claim through a rubric — finding, scope, strength — before deciding
whether the evidence supports it. As an auditor it reports; it doesn't gate. A
bad citation stays in your draft, flagged, with the passage that failed to back
it up.

The same judge also stands at Agent 5's door (`CITATION_CITER_JUDGE`, on by
default): a candidate source is only inserted if the judge would pass it, and
a sentence nothing passes is left uncited. That costs up to three judge calls
per sentence instead of one rewrite — cheap on a hosted API, slow on a CPU
model, and the run logs a warning once when the backend is Ollama.
`CITATION_CITER_JUDGE=0` restores the rewrite path.

Every agent, every file he writes and every knob is in
[PIPELINE.md](PIPELINE.md). The reasoning behind each design choice is in
[ARCHITECTURE.md](ARCHITECTURE.md).

## Borrowing from other fields

Good ideas often arrive from somewhere else. A restricted Boltzmann machine, built
for machine learning, became a compact wavefunction for many-body physics. A
Chebyshev expansion became a way to get a density of states without diagonalising
anything. Marvin's newest job is to find the next one: give him a problem, and he
looks through the corpus for a technique another field uses on a problem with the
same shape. Then he proposes the transfer, argues against it, and scores it. It
runs directly from the **Technique transfer** tab in the UI or from the command line in four stages (`research_assistant/transfer/`):

1. **Technique cards.** `scripts/build_cards.py` reads every paper in the corpus
   once and writes a card for each method in it that someone in another field
   could carry out (`--prune-stale` drops removed papers; `--repair-links`
   re-links stale chunk sequences via Arrow projection without LLM calls). A card
   holds the method's own name, the problem it solves (worded so that no material,
   system or field is named), how it works in two to five steps, and one sentence
   from the paper as evidence, which the judge checks. Surveys, databases and
   benchmarks get no card, on purpose.
2. **Bottlenecks & active scouting.** For your problem he grounds himself in the
   nearest papers (or, when `--scout` / **Active LLM-Guided Discovery** is enabled
   on a sparse topic, automatically pulls open-access target and cross-disciplinary
   bridge papers and builds verified cards on demand) and names what makes it hard.
   Each bottleneck is restated three ways (specific, mid, broad) with the field's
   nouns taken out. A problem that infers something from measurements gets a fourth
   restatement, saying what is inferred from what (while forward simulations are
   guarded against spurious inverse-problem framing).
3. **Transfers.** Each restatement searches the cards — blending dense cosine
   similarity, lexical overlap, a 5-family mathematical operator-signature bonus,
   baseline-echo filtering, and domain-echo discounting so genuinely cross-field
   cards surface above same-domain variants — and the best few per bottleneck
   become proposals:
   - a role-by-role mapping from the source problem to yours;
   - an argument about whether your measurements can determine the unknowns;
   - concrete steps, a baseline, a prediction, and the result that would refute it.

   A critic then tries to reject each proposal, the writer answers each objection
   or concedes it, and the critic checks whether each rebuttal actually holds.
4. **Scoring.** The reward is checked in code, not by asking the model how it
   feels. First come gates that set a proposal aside:
   - evidence that contradicts it;
   - a core assumption that breaks and is conceded;
   - unknowns the measurements cannot determine;
   - a metric that misses the problem;
   - prior art that already did it.

   Then a ten-item depth checklist, and a bonus when decoupled OpenAlex and arXiv
   prior-art checks turn up no prior art. Rebutted objections, partial problem-shape
   matches, imperfect premise support, weak mechanism overlap, and mere tuning of
   the current method cost reward.

```bash
python scripts/build_cards.py                                      # once; resumes (--prune-stale / --repair-links available)
python scripts/transfer.py -q "your problem" --show-cards          # bottlenecks and candidate cards only
python scripts/transfer.py -q "your problem"                       # full run over local cards
python scripts/transfer.py -q "your problem" -s "compressed sensing" --scout   # two-topic bridge + active OA card discovery
```

- **Where the report goes:** the full run (CLI and UI) writes a Markdown report
  and a JSON record to `data/transfer/runs/`.
- **Options:**
  - `--source-topic` (`-s`) bridges techniques specifically from a named source discipline.
  - `--scout` (`--scout-max-papers`) proposes external technique leads and dynamically fetches/builds missing open-access cards.
  - `--exclude` keeps named documents out of the run.
  - `--before-year` counts only prior art published before that year.
  - `--bottlenecks` and `--techniques` tune how many bottlenecks and candidate
    cards are explored; independent seed developments run in parallel
    (`CITATION_TRANSFER_MAX_WORKERS`, default `3`).
- **When it won't run:** while the app has a pipeline running, it refuses to start.

**Treat what he proposes as a lead, not a finding.** Each premise is checked
against its paper. The mapping, the steps and the prediction are his own, and the
report labels them that way.

Whether he finds the right technique is being measured by retrodiction. He is
given problems whose answer is known (neural-network quantum states, the kernel
polynomial method), plus held-out cases kept outside the repository, and checked
for whether he finds it. `scripts/evaluate_transfer.py --retrieval-only` checks
that the right card is retrieved; `--score --runs 3` runs the whole thing.
Results will follow when there are some. He has not been told this is a promise.

## Dumping your own library (`Library` tab)

Sometimes you already have forty PDFs in a folder, a ZIP archive from a colleague, Word/LaTeX/HTML drafts, or a list of DOIs, and you don't want Marvin searching arXiv for papers you're already looking at.

The **Library** tab bypasses discovery and feeds documents straight into serverless LanceDB and the embedded Tantivy/BM25 index via the Universal Extractor (`shared/universal_extractor.py`):
- **12-Format Multi-File & ZIP Upload**: Drag in `.pdf`, `.png`, `.jpg`, `.jpeg`, `.tiff`, `.tif`, `.docx`, `.html`, `.htm`, `.md`, `.txt`, or `.tex` files—or drop a `.zip` archive (guarded against ZIP bombs and path traversal). Marvin sniffs magic headers, deduplicates against `PaperIndex` and GROBID/Docling first-page headers before parsing, preserves inline equations and footnotes, and stages them cleanly.
- **Local Folder Scan**: On local installs, point him at any directory on disk (e.g. `/Users/you/papers/`) with recursive scanning to ingest an entire local library at once (hidden automatically in cloud multi-user mode).
- **Batch DOIs / URLs / arXiv IDs**: Paste a raw list of identifiers (one per line). Marvin checks local `PaperIndex` hits first, then resolves missing items via Unpaywall → Europe PMC → arXiv (with DNS-resolved SSRF protection on direct URLs), downloads the open-access PDFs, and embeds them.
- **Corpus Explorer**: An interactive inspector joined across `PaperIndex`, `downloaded.json`, and `seed_papers.json`, showing resolved titles, authors, venues, timestamps, and direct DOI/arXiv links.

Headless batch ingestion from the terminal:
```bash
python -m research_assistant.agents.agent6_manual_ingestor --dir /path/to/papers/ --workers 2
```

## Reading the unreadable: OCR, equations & multimodal figures

Historical journal reprints, photocopy PDFs, handwritten lab notebooks, and dense multi-panel plots defeat plain text extractors. Marvin handles them without slowing down born-digital PDFs:
- **Per-Page Hybrid OCR & Two-Column Gutter Ordering (`shared/ocr.py`)**: `triage_pdf_pages()` inspects every page for `scanned_image` or `corrupt_legacy_ocr` font damage and re-OCRs only damaged pages, stretching contrast and detecting adaptive two-column gutters plus spanning bands so columns never interleave.
- **Dual-Tier OCR Engine**:
  - **Local EasyOCR** (default): Runs offline on Apple Silicon MPS, CUDA GPU, or CPU using bundled weights (`data/models/ocr/`), de-hyphenating split words and filtering artifact noise.
  - **Vision LLM Mode** (`vlm`): Routes scanned pages to multimodal vision models (`google/gemma-4-26b-a4b-it-maas`, `gemini-3.5-flash-lite`, or Ollama vision) for handwritten notes, complex math, and low-contrast scans.
- **Equations & 2-Pass Agentic Figure Readouts (Index v5)**: `formula_vlm.py` transcribes equation crops on RGB contact-sheet strips and stitches display math atomically onto surrounding *"where..."* variable definitions, while `figure_agent.py` performs 2-pass VLM visual analysis (zooming multi-panel sub-plots on demand) and keeps `[Author Caption]` (`author_verbatim`) explicitly separated from `[VLM Visual Readout]` (`figure_vlm`) during verification.
- **UI & CLI Controls**: Toggle OCR and select the engine in the **Library**, **Audit paper**, or **Explore topic** tabs, or via `--ocr` / `--ocr-engine` on the CLI:

```bash
python -m research_assistant.agents.agent6_manual_ingestor --once data/raw/scanned_notes.pdf --ocr --ocr-engine easyocr
```

## What he's worst at

Depth. Ask him what's been done on an idea and he'll tell you — grouped by
theme, every claim cited — but he still has limits, all of them visible in
the code:

- **He reads one hop.** Automatic discovery walks the seed paper's reference list
  and nothing beyond it. He doesn't crawl references-of-references or forward
  "cited-by" graphs yet, so a field's foundational work is in there only if a
  seed paper cited it or you dropped it into **Library** yourself.
- **Paywalls shrink his view to 150 words.** On full-text Index v5 papers,
  context sufficiency reaches `79.6%` (`0.0%` intro-only trap). When a cited
  reference is locked behind a publisher paywall and only an abstract stub is
  public (`evidence_tier="abstract_only"`), `guard_abstract_only_verdict()`
  rightly refuses to treat silence in the abstract as refutation, returning
  `Unclear / insufficient evidence` (`27.9%` sufficiency) and handing you a DOI
  upload card instead.
- **Local CPU models read through a smaller keyhole.** The default local model
  is `gemma4:e2b` — two billion parameters on a CPU, with a 4,096-token window
  for chat and task planning (the judge gets `24,576` tokens and escalates across
  Pass 1 `top-3` `12,000` chars → Pass 2 `top-6` `24,000` chars → Pass 3
  section-wide `36,000` chars, or `45,000` chars for short full-text papers). Set
  `GEMINI_API_KEY` or `LLM_BACKEND=vertex` (`VERTEX_PROJECT`) and chat (`32,768`
  tokens), synthesis (`12,000` chars/paper, up to 8 parallel map threads), and
  judging move to a hosted model; the keyhole widens, the bill does too.

In **Index v5** (`CITATION_INDEX_VERSION=5`, `bge-m3` 1024-d, `8,192`-token embedding context), chunks carry 4-tier recovered abstracts, footnotes, stitched equations, bidirectional `linked_seqs` across prose and tables/figures, and 2-pass VLM figure readouts (`97.1%` intra-doc `Hit@5`, `90.3%` synthesis faithfulness, `89.3%` multi-turn chat faithfulness — see [SCOPE.md](SCOPE.md) and [ARCHITECTURE.md](ARCHITECTURE.md) §19). Unconfigured local checkouts keep `CITATION_INDEX_VERSION=3` (`embeddinggemma-2` 768-d) as the fallback default so pre-existing local v3 stores open without a dimension mismatch.

## Physics, and everyone else

He grew up in condensed-matter physics — `arXiv` is still tried first in
`CITATION_SEARCH_PROVIDERS`, and his LanceDB tables are still named
`physics_papers_v3` / `physics_papers_v5` so existing corpora never break.
Everything else has been de-physicsed: the system prompts in
[`research_assistant/prompts.py`](research_assistant/prompts.py) are domain-neutral,
`search.py` rescues clinical (`mg/kg`, `IC50`, `HR`, `95% CI`), ML (`tok/s`, `AUROC`,
`TFLOPs`, `GB`), legal (`§`), and chemical tokens alongside physical units,
`claim_text.py` skips routine ML/bioinformatics/stats software boilerplate
(`PyTorch`, `DESeq2`, `SPSS`), and the RAG evaluation suite benchmarks **AI/CS**,
**Materials/Chemistry**, and **Quantum/Condensed-Matter Physics** side by side.
Reorder `CITATION_SEARCH_PROVIDERS` if your field lives on OpenAlex before arXiv.
He'll read anything with claims and references. He'll complain about it either way.

## Running him at home

Free, forever, miserable. Five commands.

```bash
git clone https://github.com/mukims/research_assistant.git && cd research_assistant
pip install -e . && pip install -r requirements.txt          # Python 3.10–3.12
ollama pull gemma4:e2b && ollama pull embeddinggemma-2       # default Index v3 local models (or: ollama pull bge-m3 with CITATION_INDEX_VERSION=5)
docker run --rm -d --name grobid -p 8070:8070 grobid/grobid:0.8.1
streamlit run app.py
```

- **One command instead of the last two.** `make up` (or `deploy/local.sh up`) starts GROBID
  if it is not answering, verifies `lancedb` and `docling` imports, then starts the app listening
  on `127.0.0.1` only (a bare `streamlit run app.py` listens on every network interface).
  `make status`, `make down`, and `make docker-up` (`docker compose up --build -d`) do what
  they say. For multi-user GCE CPU VM or GPU Cloud Run deployments, see [deploy/README.md](deploy/README.md).
- **The vector store runs natively on serverless LanceDB**, storing disk-backed
  columnar Apache Arrow tables under `data/lancedb/` (`physics_papers_v5` / `physics_summaries_v5`
  under `CITATION_INDEX_VERSION=5` with `bge-m3`, or `physics_papers_v3` / `physics_summaries_v3`
  under default `CITATION_INDEX_VERSION=3` with `embeddinggemma-2`) and embedded Tantivy full-text
  search. It requires no background DB daemon, supports safe concurrent readers, verifies embedder
  identity (`db.check_embedder()`), and compacts intermediate MVCC versions (`~1.15 GiB` for `3,316`
  v5 papers / `225,278` chunks).
- **Models & live `.env` reload** run locally through [Ollama](https://ollama.com) by default. Set
  `GEMINI_API_KEY` to use Gemini (`gemini-3.5-flash-lite` via Google's OpenAI-compatible endpoint),
  `LLM_BACKEND=vertex` with `VERTEX_PROJECT` to use Vertex AI **Gemma 4 26B MaaS**
  (`google/gemma-4-26b-a4b-it-maas` with auto-refreshed ADC OAuth tokens), or `LLM_BACKEND=openai`
  (with `OPENAI_BASE_URL` / `OPENAI_API_KEY`) for any OpenAI-compatible endpoint. Embeddings stay on
  local Ollama (`bge-m3` on Index v5 or `embeddinggemma-2` on Index v3). Editing `.env` or
  `data/.env` while the app is running propagates updated keys automatically via `config.refresh_dotenv()`.
- **Access code & multi-user sessions.** Set `APP_PASSWORD` and the app prompts for a researcher
  name + access code, issuing a 7-day HMAC-SHA256 browser cookie (`marvin_auth`) and isolating active
  runs per researcher across a two-lane fair scheduler (`pipeline` and `readonly`). Unset, it is open.
- **GROBID** is how Agent 1 reads reference lists. Without it Marvin still
  runs, but falls back to regex extraction — no DOIs, no authors, and
  noticeably fewer downloads. Setup and troubleshooting:
  [Research_Assistant_GROBID_Guide.md](Research_Assistant_GROBID_Guide.md).
- **Unpaywall** requires a contact address on every request, and Crossref and
  OpenAlex use the same one to put you in their faster "polite" pools. Until you
  set your own (`export UNPAYWALL_EMAIL=you@example.com`), Unpaywall lookups are
  skipped and Crossref and OpenAlex get no contact address.
- **OpenAlex** gives anonymous requests a small shared daily budget; set
  `OPENALEX_API_KEY` (and `S2_API_KEY` for Semantic Scholar) for higher limits.
  In Technique Transfer, OpenAlex and arXiv prior-art lookups are decoupled and
  rate-limited across worker threads, so if one provider throttles, the surviving
  provider still scores prior art and logs a warning rather than collapsing to `unchecked`.

Without the UI, one research idea end to end (`marvin-orchestrate` or `python orchestrate.py`):

```bash
python orchestrate.py --query "topological protection in disordered quantum wires" --ask
```

`--seed-url` or `--seed-file` seeds from a paper you already have instead of
searching, and `--audit-citations` also audits that paper's own citations.

The task planner has its own command line (`marvin-tasks` or `python orchestrate_tasks.py`): `plan` turns a paper (PDF, TEI XML
or text) into a task graph, `show` renders it, `query` searches its reference subgraph, and `run` executes it.

```bash
python orchestrate_tasks.py plan paper.pdf --format json -o plan.json     # add --heuristic to skip the model
python orchestrate_tasks.py show plan.json --format mermaid
python orchestrate_tasks.py query plan.json -q "spectral cutoff wavevector"
python orchestrate_tasks.py run plan.json --mode simulation --report-out report.md
```

`--mode simulation` only validates the graph, runs contract harnesses over stub
deliverables, and emits `DRY_RUN_VALIDATED` (`DRY_RUN_FAILED` if a contract fails).
`--mode autonomous` has the model write each task's deliverables
into the workspace, runs a generated acceptance test over them in a subprocess,
and gives a failing task one reflection retry. Give it a scratch `--workspace`;
the runner refuses to point at the persistent data directory. The generated code
runs with a stripped environment (only `PATH`, `LANG`, `LC_ALL`, `LC_CTYPE`,
`TMPDIR`, `TZ` and `SYSTEMROOT` are kept, `HOME` points at the workspace, and
math-library threads are capped at one). It cannot read API keys from the
environment, but it is **not sandboxed** and can read your files, including
`.env`, so autonomous mode needs `--allow-untrusted-code` on the command line
or the acknowledgement checkbox in the UI.

## Where things are

| Path | What it is |
|------|------------|
| `app.py` | the Streamlit page: sidebar and seven primary tabs (`Audit paper`, `Cite draft`, `Explore topic`, `Research chat`, `Library`, `Performance`, and `Guide & Labs` holding `How to use` + both experimental `Labs` tabs). Each tab's code is in `research_assistant/ui/` |
| `orchestrate.py` | one research idea or manuscript audit end to end, as a LangGraph (`marvin-orchestrate`) |
| `orchestrate_tasks.py` | command line for the Agent task planner: `plan`, `show`, `query`, `run` (`marvin-tasks`) |
| `watch.py` | directory watcher: drop a PDF or a `.txt` draft and the matching stage runs (`marvin-watch`) |
| `Makefile` / `Dockerfile` / `docker-compose*.yml` | developer targets (`make install`, `make test`, `make up`, `make docker-up`, `make dist`) and loopback, GCE VM (`docker-compose.vm.yml`), and GPU (`docker-compose.gpu.yml`) container stacks |
| `research_assistant/agents/` | Agents 0–8 (plus `grobid_controller.py`), one file each |
| `research_assistant/audit/` | modular citation audit helpers: TEI & multi-format (`.tex`/`.bib`/`.docx`/`.md`/`.txt`) claim extraction (`extractor.py`, `manuscript_claims.py`), monotonic DP dual-bibliography alignment (`pdf_refs.py`), Crossref/OpenAlex bibliography & retraction triage (`biblio_check.py`), secondhand primary-source bibliography tracing (`secondhand.py`), reference resolution (`resolver.py`), and Markdown reports (`report.py`) |
| `research_assistant/shared/` | what the agents share: model & Vertex ADC auth (`llm.py`, `vertex_auth.py`), 12-format Universal Extractor (`universal_extractor.py`, `universal_schema.py`, `tex_corpus.py`), VLM figure/formula pipelines (`figure_agent.py`, `formula_vlm.py`), Pure-Python BibTeX parser (`bib_parser.py`), round-trip `.txt`/`.md`/`.tex`/`.docx` draft reconstruction (`draft_input.py`), two-lane job scheduler (`run_jobs.py`, `pipeline_status.py`), telemetry (`metrics.py`), deduplication, reference-leak repair, and `seed_audit.py` |
| `research_assistant/shared/lance_store.py` | LanceDB storage adapter: zero-copy cosine vector search, Tantivy FTS, prefiltering, `linked_seqs` cross-modal neighbour lookups, and MVCC compaction |
| `research_assistant/shared/docling_extract.py` | Docling multi-modal parser (`PyPdfium` backend): layout detection, 4-tier abstract recovery, front-matter quarantine, vector figure cropping, Markdown tables, atomic math stitching, and per-page hybrid OCR routing |
| `research_assistant/shared/ocr.py` | Optical Character Recognition layer: per-page scan/corrupt-font triage, adaptive 2-column gutter ordering, EasyOCR (MPS/GPU/CPU), and Vision LLM (`vlm`) |
| `research_assistant/shared/batch_uploader.py` | 12-format staging, directory scanning, ZIP-bomb/path-traversal guards, and SSRF-guarded URL/DOI/arXiv fetching |
| `research_assistant/ui/` | editorial Streamlit tab modules (`audit_tab.py`, `draft_tab.py`, `idea_tab.py`, `chat_tab.py`, `corpus_tab.py`, `metrics_tab.py`, `transfer_tab.py`, `help_tab.py`), 7-day HMAC cookie auth (`common.py`), side-by-side audit cards (`audit.py`), per-user job views (`jobs.py`, `status.py`), and preflight checks |
| `research_assistant/judgement/` | Rubric V1.6 claim–evidence judge (`[Quantitative Unit Check]`, dual-provenance span verification, multimodal figure crops), bibliometric source assessor, deterministic reliability policy, and held-out evaluation cases |
| `research_assistant/eval/` | 5-surface multi-domain RAG evaluation metrics (`rag_metrics.py`), citer gold evaluation, technique-transfer retrodiction scoring, and multi-domain benchmark JSONLs (`cases/`) |
| `research_assistant/tasks/` | the Agent task planner (Pipeline 2): `models`, `extractor`, `critic`, `iteration`, `retrieval`, `harness`, `roles`, `runner`, `sandbox`, `workspace`, `ui` |
| `research_assistant/transfer/` | borrowing from other fields (Pipeline 3): `cards`, `chunk_store`, `premises`, `prompts`, `replies`, `stages`, `scout` (active OA discovery & two-topic bridge), `engine`, `scoring`, `prior_art`, `render`, `store`, `review` |
| `scripts/` | operator & evaluation CLIs: Index v5/v3 rebuild & hygiene (`rebuild_corpus_v5.py`, `backfill_v5_corpus_hygiene.py`, `extract_figures_batch.py`, `rebuild_corpus_docling.py`), deduplication & reference repair (`dedupe_store.py`, `dedupe_corpus_pdfs.py`, `build_paper_index.py`, `repair_reference_leak.py`), evaluation (`evaluate_rag.py`, `build_rag_eval_cases.py`, `evaluate_auditor.py`, `evaluate_judge.py`, `evaluate_citer.py`, `evaluate_transfer.py`), telemetry (`tool_metrics.py`, `vertex_smoke.py`), and technique transfer (`build_cards.py`, `review_cards.py`, `transfer.py`) |
| `notebooks/` | `pipeline.ipynb`, a test bench that runs Agents 0–8 on one paper |
| `deploy/` | `local.sh` and `migrate_setup.sh` (`127.0.0.1`), plus `gcp_cpu_vm.sh` / `vm-startup.sh` (scheduled Vertex Gemma 4 26B + CPU `bge-m3` VM), `gcp_deploy.sh` (Cloud Run), and `gcp_gpu_vm.sh` (L4 GPU VM) |
| `tests/` | the hermetic unit & regression test suite (`2,909` tests across `176` files) |
| `workspace_runs/` | dedicated root workspaces for deconstructed and executed papers with all Markdown bundles |
| `data/` | everything the pipeline writes: LanceDB tables, PDFs, VLM & Docling caches, manifests, telemetry logs. Gitignored |

The full tree, down to individual files, is in [PIPELINE.md](PIPELINE.md#layout).

## Things he has written down

| Read this | When |
|-----------|------|
| [HOW_TO_USE.md](HOW_TO_USE.md) | you want to drive the app — every tab, every button, what each failure message means |
| [PIPELINE.md](PIPELINE.md) | you want the full technical reference: agents, on-disk state, every environment variable, the repo layout |
| [ARCHITECTURE.md](ARCHITECTURE.md) | you want to know *why* — each design decision, what was rejected, the trade-off accepted |
| [SCOPE.md](SCOPE.md) | you want an honest assessment of maturity, measured accuracy, known gaps, and open roadmap choices |
| [CODING_STANDARDS.md](CODING_STANDARDS.md) | you are modifying the code or adding tests and want the Python 3.10–3.12, import, persistence, and hermeticity rules |
| [Research_Assistant_GROBID_Guide.md](Research_Assistant_GROBID_Guide.md) | GROBID won't start, or you've never installed Docker |
| [deploy/README.md](deploy/README.md) | you want to run him locally (`local.sh`, Docker Compose) or deploy on Google Cloud (scheduled Vertex CPU VM, Cloud Run, L4 GPU VM) |

## Development

He has tests. They pass. He finds this suspicious.

```bash
make install-test   # or: pip install -e . && pip install -r requirements-test.txt
make test           # or: CITATION_LOG_FILE=0 python -m pytest tests/ -v
```

The suite (`2,909` tests across `176` files) covers the pure logic — multi-format manuscript & BibTeX parsing, monotonic DP bibliography alignment, Universal Extractor & VLM figure/formula hygiene, source naming, ingestion bookkeeping, hybrid retrieval & reranking, dual-provenance Rubric V1.6 enforcement, multi-user auth & fair job queues, task-graph construction and dry-run/autonomous execution, and technique transfer. Every test runs with outbound TCP sockets blocked and its own throwaway data
directory, needing no PyTorch, no model backend, and no GROBID. CI runs it on Python 3.10 and 3.12 and import-sweeps every module
in the package to catch a broken import no test happens to cover.
