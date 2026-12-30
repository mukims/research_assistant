# Architecture & Design Decisions

Why the Research Assistant is built the way it is. Each section is a decision:
what was chosen, the reasoning, what was rejected, and the trade-off accepted.

---

## 1. Pipeline structure

### 1.1 Separate agents joined by file contracts

The pipeline is agent scripts under `research_assistant/agents/` (`agent0`…
`agent8`) that communicate through files on disk, not function calls:

```
data/raw/*.pdf ─▶ agent1 ─▶ extracted_citations.json ─▶ agent2 ─▶ downloaded.json ─▶ agent3 ─▶ LanceDB
```

Agents 4–8 (single-sentence assistant, batch citing, manual ingestion, research
chat, and citation verifier) hang off the same `shared/` primitives and the same
two LanceDB tables (`physics_papers_v5` / `physics_summaries_v5` under Index v5, or
`physics_papers_v3` / `physics_summaries_v3` under the local Index v3 fallback) that Agent 3
builds — they read and audit against the corpus rather than extending this file
chain.

**Why.** Each stage is independently runnable and debuggable — you can re-run
Agent 2 against a hand-edited `extracted_citations.json`, or inspect exactly
what Agent 1 produced. A crash in one stage leaves a clean, resumable artifact.
The stages have very different dependency footprints (GROBID client vs. HTTP
scraping vs. the ML/embedding stack), and file boundaries keep those from
bleeding into each other.

**Rejected.** A single in-memory pipeline object. It would be faster and
simpler to wire, but every run would be all-or-nothing and every stage would
carry every dependency.

**Trade-off.** Serialisation overhead and the need to keep the on-disk formats
stable. In practice the formats change rarely and the readers tolerate legacy
shapes (`agent2` still accepts a flat list of citation strings).

### 1.2 Crash-safe incremental state

`agent2` rewrites `downloaded.json` / `failed_downloads.json` after **every**
paper. `ingest_pdfs()` marks every PDF it attempted — excluding any a worker
crashed on — once that batch's chunks are committed, so a crash partway through
re-parses the batch instead of recording work that never landed.

**Why.** Fetching 60 references takes minutes and hits flaky external servers;
ingestion runs GROBID and embedding per paper. A process killed at 80%
must resume at 80%, not 0%. Processing is by far the most expensive step, so a
PDF that is processed but not marked would be re-processed on every subsequent
run forever.

**Every one of those writes is atomic.** They go through `shared/atomic.py` —
temp file in the same directory, `fsync`, then `os.replace` — so a reader sees
either the previous file or the new one, never a half-written one. That matters
more than it sounds: every reader of these files treats unparseable JSON as
"start from scratch", so a single torn write during a power cut would silently
discard a run's entire download history and fetch all of it again. Manifests
(`ingested_v3.json`, `paper_index.json`, `downloaded.json`, seed audit caches)
all go through this same atomic path (as did the legacy v1/v2 `bm25.pkl` index,
where a partial write would have broken every search path at once).

**Resuming skips what is settled, not what merely failed.** A key in
`failed_downloads.json` is excluded from the next run only when its recorded
reason is a definitive one — paywalled, not indexed, 404. A transient reason (a
dropped connection, a rate limit, a 5xx, a truncated body) is retried, because
otherwise a ten-second network blip drops those references from the corpus
permanently, recoverable only by editing JSON by hand.

**Trade-off.** More disk writes, and a temp file alongside each one while it is
being written.

### 1.3 One implementation per capability, in `shared/`

PDF processing, chunking, LanceDB upsert, hybrid search, source-key derivation,
durable file replacement, logging, retry — each lives once under `shared/` and
is imported by every agent that needs it.

**Why.** The check/mark bookkeeping in ingestion has to agree across Agent 3,
the orchestrator's startup sync, and any manual-ingest path. Two copies drift.
The citation-suggestion prompt was once duplicated between Agent 4 and the RAG
evaluator and the two silently diverged — the evaluation ended up scoring a
prompt the agent no longer used.

### 1.4 One ingest at a time

`ingest_pdfs()` holds a lock for the whole of its work: a re-entrant
`threading.RLock` against other threads in the process, and an `flock` on
`data/ingest.lock` against other processes sharing a `DATA_DIR`.

**Why.** Two ingests running at once risk corrupting manifests and duplicating
work rather than merely slowing each other down. In v1/v2 (ChromaDB +
`bm25.pkl`), concurrent writers minted colliding sequential chunk IDs and
clobbered the single BM25 pickle. Even in v3 (`data/lancedb/` with
content-addressed SHA-256 chunk IDs and MVCC Arrow fragments), `ingested_v3.json`
and `paper_index.json` perform read-modify-write updates, Tantivy FTS rebuilds
and zero-day MVCC compaction (`optimize()`) expect a single writer, and
overlapping pre-parse deduplication sweeps can race on the same PDFs.

This is not a hypothetical race. `watch.py` drives the `raw/` pipeline on one
thread while its `pulled_pdfs/` watcher drains on another — and Agent 2 writes
its downloads *into* `pulled_pdfs/`, so fetching a seed's references arms that
second thread on every run. `app.py` and `watch.py` can also be pointed at one
`DATA_DIR` simultaneously.

**Trade-off.** A second ingest waits rather than failing, and parsing a batch
can take minutes. It logs that it is waiting on the lock rather than blocking
silently.

### 1.5 Cooperative cancellation at discrete item boundaries

Long-running pipelines and batch operations support cooperative cancellation via `pipeline_status.cancel_requested` (`is_cancel_requested()`, `request_cancel()`, `clear_cancel_request()`).

**Why.** Hard process termination (`SIGKILL`, thread aborts) during ingestion or vector store writes risks leaving LanceDB fragments, manifests, or file locks in an inconsistent state. Cooperative cancellation polls for an abort signal between discrete item boundaries:
- At every LangGraph graph node boundary
- Between individual PDF downloads during reference fetching (Agent 2)
- Between individual PDF parsings and summarization calls during ingestion (Agent 3)
- Between individual sentence judgments in citation auditing (Agent 8)

Cancellation is never checked inside an in-flight LLM call, ensuring network requests finish cleanly and resources are released. Raising `PipelineCancelledError` unwinds execution gracefully, cleans up temporary files, and leaves persistent data stores intact. Future logging or transcript wrappers (such as `runlog`) must build directly on top of this cooperative protocol rather than establishing competing cancellation channels.

---

## 2. Orchestration

### 2.1 LangGraph, not plain Python or Google ADK

`orchestrate.py` runs agents 0–3 (plus an optional response step) as a
`StateGraph` with typed state and conditional edges.

**Why LangGraph.** The flow is a fixed sequence with two real branch points
("no seed paper found → stop", "neither extraction strategy found a reference
to fetch → stop") and a shared state object threaded through every node. That
is exactly a state machine.
LangGraph gives named nodes, conditional edges, streamed progress
(`stream_mode="updates"` drives the UI's step list), and a checkpointer, for
~150 lines.

**Why not Google ADK.** ADK is built for *LLM-driven* agents that decide their
own next action. Here the control flow is deterministic — an LLM deciding
"should I run Agent 2 now?" adds latency and a failure mode for no benefit.
ADK's dependency tree was also broken in the target environment (an `httpx`
version conflict via `google-genai`).

**Why not plain Python.** It was the first implementation. It works, but the
branch handling was ad-hoc `if` statements and there was no structured way to
stream progress to a UI or to resume from a checkpoint.

**Trade-off.** A dependency (`langgraph`) and a small amount of ceremony
(`TypedDict` state, node functions returning partial-state dicts).

### 2.2 One graph per run, `MemorySaver` checkpointer

The Streamlit app rebuilds the graph on each "Build corpus" click rather than
caching it.

**Why.** The checkpointer keys state by `thread_id` (the query string). Reusing
one graph across runs means a second run of the same query resumes from the
first run's checkpoint and can skip stages. A fresh graph per run starts clean;
cross-run resumption is instead handled by the agents' own on-disk state, which
is durable across process restarts (the in-memory checkpointer is not).

---

## 3. Discovery (Agent 0)

### 3.1 Provider order: arXiv → OpenAlex → Semantic Scholar

**Why arXiv first.** For a physics tool, the preprint is almost always what the
user wants, and the arXiv PDF link *never* 404s. OpenAlex's top-ranked hit is
frequently a publisher landing page that returns an HTML paywall with HTTP 200.

**Why OpenAlex second.** No rate limit, the best structured metadata, and it
surfaces open-access repository copies for published (non-preprint) work.

**Why Semantic Scholar last.** Its relevance ranking and abstracts are good, but
the keyless API pool returns HTTP 429 almost constantly. It is only useful with
a real key (`S2_API_KEY`).

### 3.2 Selection is download-verified, not field-verified

`find_and_fetch_seed()` walks every candidate of every provider and **downloads
until a PDF actually arrives** — a candidate with a `pdf_url` field whose
content is HTML, or 403s, is skipped and the walk continues to the next
candidate and then the next provider.

**Why.** An earlier version picked the first candidate that merely *had* a
`pdf_url` string, then failed the whole run when that URL turned out to be a
paywall. "Has a link" and "the link is a PDF" are different facts.

**Trade-off.** A failed query does several HTTP requests before giving up. The
`shared/fetch.py` downloader guards this: it checks the `%PDF-` magic bytes on
the first chunk and refuses non-PDFs immediately.

### 3.3 Manual-URL fallback

When nothing downloads, `discover_from_url()` / `--seed-url` takes an arXiv or
direct-PDF link. arXiv `/abs/` links are rewritten to `/pdf/`; the key becomes
`arxiv:<id>` or a URL hash.

**Why.** Search relevance is imperfect and some fields are genuinely paywalled.
The user often knows the exact paper. This keeps the pipeline usable instead of
dead-ending.

### 3.4 No-corpus fallback answer

If discovery still finds nothing and the caller wanted an answer (`--ask` / the
UI), a `fallback` node answers the query from the model's own knowledge,
prefaced with a note that it is ungrounded. The "supply a PDF link" prompt is
kept alongside it.

**Why.** A blank screen is a bad response to "I couldn't find a paper". The
model usually knows *something* about the topic, and saying so — clearly flagged
as not retrieved from sources — is more useful than stopping. The run still
exits non-zero and still asks for a link, so the degradation is visible.

### 3.5 `source_key` — deterministic document identity

Every reference and document folds to a prefixed key: `doi:…`, `arxiv:…`,
`pmid:…`, `url:<hash>`, `title:<hash>`, or `raw:<hash>`, in that order of
preference.

**Why.** The same paper is cited by several papers, downloaded once, ingested
once, and must be recognised as the same thing at each stage. The prefix tells a
consumer whether the identity is authoritative (a real DOI) or derived (a title
hash). Same input always produces the same key, so runs are comparable and
de-duplication is free. Title hashing strips stop-words and uses only the first
author's surname, because initials and subtitle wording are what differ between
two parses of one paper.

---

## 4. Ingestion (Agent 3)

### 4.1–4.3 Retired: the v1 ingest (Detectron2 layout, figure VLM, semantic chunking)

Index v1 found figures with Detectron2 layout detection, optionally had a VLM
describe each crop, and split text with LangChain's `SemanticChunker`, batched
per page. All three are gone from the code. v1's data stays on disk, read-only,
under the unsuffixed collection names (`CITATION_INDEX_VERSION=1` with
`CITATION_EMBED_MODEL=nomic-embed-text` reads it).

**Why they went.** Detectron2 is not on PyPI and needs a matching torch build;
GROBID already gives a figure's box and caption (§4.9), so the layout model was a
second, worse source for the same fact. A VLM description of a plot is a model's
paraphrase of something the judge cannot read and that placed peaks at ±0.5
where the axis read ±1.0; the embedder now takes the image directly (§4.9).
`SemanticChunker` embedded every sentence to find breakpoints and produced the
median 242-character chunk that §4.7 describes; the sentence-window chunker
replaced it.

### 4.4 Content-addressed chunk IDs (v3) vs positional IDs (v1/v2)

In legacy ChromaDB (v1/v2), chunk IDs were sequential (`chunk_0`, `chunk_1`, …)
and never deleted so the integer doubled as the row's position in `bm25.pkl`. In
LanceDB (`shared/lance_store.py`, §14 & §19), chunk IDs are content-addressed SHA-256
digests over the 4-tuple `compute_chunk_id(doc_name, stored_form, chunk_idx, text)`,
and lexical search runs directly against LanceDB's embedded Tantivy FTS index over
the same rows.

**Why.** Content-addressed IDs allow targeted per-document deletes and repairs
(`delete_by_document()`, reference-leak re-chunking, deduplication sweeps)
without opening gaps in a global positional array or drifting out of sync with a
separate BM25 pickle.

### 4.5 Per-document summary, written to a separate table

One LLM call per paper produces a 120–180-word summary, stored in
`physics_summaries_v3` (one row per document; `physics_summaries` in legacy v1)
— not in the main chunk table.

**Why.** This is the stage-1 index for two-stage retrieval (§5). It must be
queryable independently of the chunks, and there is exactly one per paper, so a
separate table is the natural shape. Cost is one call per paper, once, at
ingest — not per chunk, not per query.

### 4.6 A chunk's identity is `(document, text)`, not `text`

Re-ingesting a paper must not double its chunks, so `upsert_corpus()` skips text
it has already stored. That check is keyed on the document *and* the text
(reflected in `compute_chunk_id(doc_name, chunk_idx, text)` in v3), and compares
the text in the truncated form (`text[:EMBED_MAX_CHARS]`) that actually reaches
the store.

**Why both halves.** Keyed on text alone, the second of two papers sharing a
sentence loses it — and boilerplate makes that common: shared method
descriptions, standard equations, "the remainder of this paper is organized as
follows". The passage then survives only under the first paper's
`citation_source`, so retrieving it cites the wrong work. For a tool whose
output is citations, silently attributing a passage to the wrong paper is the
worst failure it can have.

**Why the truncated form.** The store persists `text[:EMBED_MAX_CHARS]`.
Comparing the full in-memory text against that stored prefix never matches for a
long chunk, so every chunk over the limit was re-inserted on each run and the
corpus grew a fresh copy of it every time.

### 4.7 Docling AST + GROBID TEI, then sentence windows (index v2 and v3)

Index v2 routed every PDF through GROBID's `processFulltextDocument` (TEI cached
in `raw/grobid_output/`), while index v3 promoted layout-aware Docling AST
extraction (`PyPdfiumDocumentBackend`, cached in `data/docling_cache/`, §17)
ahead of GROBID and PyMuPDF. Across both, the chunker packs `pysbd` sentences
into ~1,200-character windows within a section, with one sentence of overlap.
PyMuPDF remains the final fallback, recorded per chunk as `extraction=pymupdf`.

**Why.** On the v1 corpus the median chunk was 242 characters and 45% were
under 200 — chopped bibliography entries and font-map garbage, which BM25's
length normalisation ranks above real passages. GROBID keeps the
bibliography out (the heading heuristic found it on 1 of 3 papers; GROBID
on 4 of 4), de-hyphenates (`quan- tum`), normalises ligatures (`ﬁeld`, in
31% of v1 chunks and invisible to a query for "field"), and yields sections
and captions PyMuPDF cannot. Windows give the 4k-window generator ~1,800
tokens of evidence from six chunks instead of ~400.

**Trade-off.** 6–11 s of GROBID per paper at ingest; formulas are dropped
from paragraph text (they were glyph soup inline); a broken-font PDF is
garbage under both paths and is dropped by the alphabetic-ratio filter.

### 4.8 What is embedded is not what is stored

The stored chunk is the window verbatim — quoted, cited, verified. The
embedded text is a contextual header (`Title: … Section: …`) plus the window,
and each embedder has its own task prefixes. For embeddinggemma-2 a document is
sent as `title: none | text: …` and a query as `task: search result | query: …`
(without them it retrieves measurably worse: MRR −0.034, 95% CI +0.012 to
+0.059 for the prefixes, on 334 abstract sentences over 2,556 chunks). Index v2
used nomic's `search_document:` / `search_query:` instead.

**Why the embedder is recorded.** A query embedded by one model against vectors
from another returns plausible but wrong neighbours and no error. A new
collection records `embedder` in its metadata, and `db.check_embedder()` refuses
to open one under a different `CITATION_EMBED_MODEL`. A collection that predates
the record (v1, v2) is not checked. Swapping the embedder means a new index
version — never a config change on an existing one.

### 4.9 Figures: GROBID captions, coordinate crops, the image itself embedded

Captions come from GROBID's `<figDesc>` for figures *and* tables. Crops are
PyMuPDF renders of GROBID's `<graphic coords>` box at `CITATION_FIGURE_CROP_DPI`
(90). Each crop with a box becomes two entries: a `caption` chunk (text,
embedded as text) and a `figure_image` chunk whose stored text is `Image of
<label>: <caption>` and whose vector is the **image itself**, embedded by
embeddinggemma-2, which puts text and images in one space. A text query can
therefore find a figure with no model describing it.

On 61 figures from 37 papers, a text query ranked the right figure first
64–80% of the time and in the top 10 for 92–98% (chance 2% and 16%), and picked
the right figure over its sibling in the same paper 73–91% of the time. Caption
text alone already retrieves a figure about as well, so the image vector matters
most where a caption is sparse. The numbers are in
`~/Downloads/marvin-workbench/gemma-spike/FINDINGS.md`; the sample is small and
leaves out vector plots.

**Why figure images are never evidence.** `figure_image` (and `figure_description`,
the old VLM text still present in index v2) are listed in
`config.EXCLUDED_FROM_EVIDENCE`, which every evidence search passes as
`exclude_types`, and `expand_neighbours` skips them as context. A citation verdict
rests on the paper's text.

**Why the crops are now data.** A future embedder re-embeds the image from its
crop, so `data/images/` is no longer a debugging artefact to delete between
runs. Chunk text and metadata are stored in LanceDB, so an embedder swap needs no
new PDF parse.

**Ollama detail.** Images are embedded only through `/api/embed` with
`input=[{"text": "", "image": <base64>}]`. The `images=` field and
`/api/embeddings` answer 200 with a text-only vector and ignore the image; the
embedder checks the prompt-token count and raises if the image did not arrive.

### 4.10 Ingestion v2 historical scope boundaries (and v3 lifts)

During the earlier migration to Ingestion v2 (`CITATION_INDEX_VERSION=2`), five data sources were intentionally excluded under the GROBID-only pipeline (items 1, 3, and 4 were subsequently lifted in Ingestion v3 via Docling, §§16.3 & 17.1):

1. **Table cell contents (lifted in v3)**: v2 omitted GROBID `<tei:table>` cell text; v3 converts both Docling tables and GROBID TEI `<table>/<row>/<cell>` elements into structured Markdown tables.
2. **Appendices**: Back-matter annexes (`<back><div type="annex">`) are skipped to prioritize peer-reviewed core body findings and maintain window coherence.
3. **Display formulas (lifted in v3)**: v2 dropped display formulas to avoid glyph soup; v3 extracts Docling and GROBID `<formula>` equations as LaTeX and retains math-heavy paragraphs (`alpha_ratio` tuning, §16.3).
4. **Vector-figure crops (lifted in v3)**: v2 relied solely on GROBID `<graphic coords>`; v3 crops vector and raster figures directly from Docling visual canvas bounding boxes with subpanel merging (§17.1).
5. **Legacy seed papers missing on-disk PDFs**: 19 seed papers from the early v1 corpus lacked full-text PDFs on disk (only cached summary/TEI records existed). Only confirmed on-disk PDFs (plus explicit Tier-2 abstract-only stubs in `physics_summaries_v3`, §16.5) are indexed.

---

## 5. Retrieval — two-stage

### 5.1 Summary shortlist (+ flat papers) → LLM gate → deep search

```
query ─▶ shortlist_documents()
           rank_documents()   nearest summaries (cheap vector search), top DOC_SELECT_K
         + flat_documents()   papers behind the best whole-corpus hybrid chunks,
                              up to DOC_FLAT_K not already shortlisted
      ─▶ gate_documents()   LLM: "relevant prior work? Y/N" per summary
      ─▶ cap                at most SYNTHESIS_MAX_PAPERS, summary hits first
      ─▶ deep_search()      hybrid chunk search, restricted to survivors
```

**Why.** As the corpus grows, searching every chunk for every query gets slower
and noisier — a 200-paper corpus buries the 3 relevant papers' chunks among
thousands. Matching the *idea* against *paper-level summaries* first is a coarse
filter that costs one vector query plus a handful of tiny yes/no LLM calls, and
it bounds the expensive chunk search to a shortlist. This is the "control over
the database as it grows" the design calls for.

**The gate specifically.** Vector similarity on summaries is fuzzy — it will
rank a magnetohydrodynamics paper near a query about electronic transport
because both are "inverse problems in physics". A one-token LLM judgment
("could this be relevant prior work, even loosely?") removes those. It falls
back to the top-1 summary if it rejects everything, so a query never dead-ends.

**Stage-1 recall, measured (2026-11-10).** If stage 1 drops the paper that
matters, nothing downstream gets it back, so stage 1 was measured against
ground truth: 64 sentences from three seed papers, each with the paper its
authors cited, that paper in the store and the seed itself excluded. Summary
search alone put the cited paper in the top 6 for 22% of bare-sentence queries
and 30% of paragraph queries. The papers behind the best whole-corpus chunks
caught many that the summaries missed: with 6 of them added (`DOC_FLAT_K`),
the shortlist held the cited paper 48% / 45% of the time. The gate kept it
97% of the time it saw it (it had kept 100% from the summary-only shortlist),
so end-to-end recall went from 22% / 30% to 47% / 44%. The cost: the gate
keeps about 9 of the 12, not 5 of 6, so synthesis reads more papers; that is
capped at `SYNTHESIS_MAX_PAPERS` (8, what the reduce context fits). How often
the cap cuts the cited paper was not measured. About half the cited papers are
in neither search's top 50, because many cited sentences are generic background
that many papers fit. The measurement scripts are not in the repo yet.

**Trade-off.** `DOC_SELECT_K` (default 6) summaries plus up to `DOC_FLAT_K` (default 6, `0` = summaries only) flat papers are gated in one batched call (`CITATION_GATE_BATCHED=1`); a reply that cannot be aligned to the summaries falls back to one call per summary. `CITATION_DOC_GATE=0` turns the gate off.

### 5.2 `hybrid_search` gains a `doc_filter`

Stage 2 passes the shortlisted document names. In LanceDB (`shared/lance_store.py`),
both the cosine vector search and the embedded Tantivy FTS search apply a
`document IN (…) ` SQL predicate with `.prefilter(True)` so candidate scoring is
strictly bounded to the shortlisted papers (replacing legacy ChromaDB `where`
plus BM25 post-filtering). When citing or auditing a single paper, intra-document
lexical rescue (`supplement_intra_doc_lexical_hits` in `shared/search.py`) further
scans the paper's chunks for exact technical terms and author/year cues that
dense embeddings or FTS tokenization might miss.

**Why keep hybrid rather than dense-only for stage 2.** Lexical matching still
matters for exact-term matches (a specific method name, Hamiltonian symbol, or
material) that dense retrieval blurs. Filtering both sides keeps that.

### 5.3 Hybrid search = BM25 + dense + Reciprocal Rank Fusion

RRF (`1/(k + rank)`, `k=60`) rather than score averaging.

**Why.** BM25 scores and cosine distances are not on comparable scales and their
distributions shift per query. RRF only uses rank position, so no normalisation
or tuning per query. `k=60` is the value from the original RRF paper and damps
the influence of a single retriever's #1.

### 5.4 Two outputs from one corpus

- **Related-work synthesis** (`research_answer`, the "Research a topic"
  flow): shortlist → read every shortlisted paper → synthesise (§5.5).
- **Citation insertion** (`agent4_assistant.suggest_citation`, the "Cite a
  draft" flow): flat hybrid search → rewrite the sentence with `\cite{key}`.

**Why two.** A literature overview wants breadth across the shortlist; citing
one sentence wants the single best-matching passage. The citation flow stays
flat because narrowing to a summary shortlist first would over-constrain a
single-sentence lookup.

### 5.5 The synthesis reads every paper it shortlists, then argues

Stage 2 used to return the global top-k chunks across the shortlist; on a
six-paper shortlist, six chunks came from two papers and the other four —
one of them the review the query most needed — were never cited. Now each
shortlisted paper (de-duplicated by title, keyed `P1`…`Pn`) gets its own
restricted search, and in `map_reduce` mode (the default) its own model
call producing ≤150-word notes — *Establishes / Method / Limits*, or *Not
relevant* — before one synthesis call over the notes writes **What is
established**, **Where the papers differ**, and **The gap**, citing by key.
`single` mode is one call over the per-paper passages with the same
headings. Both run at temperature 0.2 with an explicit context (4k for
notes, 8k for the synthesis); the model's default was 1.0.

**Why keys.** `[P3]` is what a 5 B model reproduces exactly and what code
can check: `check_citation_keys` lists every key the synthesis used and
flags any not on the shortlist, or belonging to a paper whose notes said
*Not relevant*; the UI shows both. Invented content under a real key is the
judge's job, downstream.

**Cost.** `1 + N + 1` calls; ~6 minutes for six papers on the CPU machine
versus ~3 before. The batched gate (§5.1, now one call) and the per-process
search-resource cache pay for part of it. Progress is shown per paper.


---

## 6. Models & backends

### 6.1 `shared/llm.py` — one abstraction for chat, streaming and embeddings

Everything calls `chat()`, `chat_stream()` and `get_embeddings()`.
`LLM_BACKEND` picks `ollama` | `openai` | `vertex` for chat:
- `ollama` (local default) talks to a local Ollama daemon (`gemma4:e2b`);
- `openai` connects to any OpenAI-compatible chat endpoint, auto-selecting Google's OpenAI-compatible Gemini endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`) with `gemini-3.5-flash-lite` whenever `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is set;
- `vertex` (§19.4) connects to Vertex AI MaaS (`google/gemma-4-26b-a4b-it-maas`) using auto-refreshed Application Default Credentials (`shared/vertex_auth.py`) with a single 401 retry.

`EMBED_BACKEND` picks `ollama` | `openai` | `huggingface` for embeddings (`bge-m3` 1024-d on Index v5, `embeddinggemma-2` 768-d on Index v3, or `gemini-embedding-001` on serverless Cloud Run Index v4) — decoupled from `LLM_BACKEND` so the GCE CPU VM can run chat/judging on Vertex AI while keeping all corpus embeddings local on CPU Ollama.

**Why.** The same code has to run two ways: fully local (Ollama daemon, nothing
leaves the machine) and hosted (no GPU, models behind an API). Without an
abstraction, every call site would branch. Provider SDKs are imported lazily
inside each backend so a local checkout doesn't need the `openai` package and a
hosted deploy doesn't need `langchain-ollama`.

**`chat_stream()` yields content deltas** (`str` chunks) with the same backend
switch as `chat()` — `ollama.chat(..., stream=True)` on one side,
`stream=True` and a `.choices[0].delta.content` read on the other, skipping the
`None` deltas the OpenAI API sends for role-only and terminal frames. Agent 7
(research chat) is built around it, and it is why no module outside
`shared/llm.py` needs to import `ollama` or `openai` directly — a bypass would
otherwise be tempting for a token-streaming UI.

**Embeddings are separately configurable** (`EMBED_BACKEND`) because a provider
that serves chat may not serve embeddings — e.g. the deployment uses the HF
router for chat but `huggingface_hub.InferenceClient` feature-extraction for
embeddings.

**The embeddings object implements the LangChain `Embeddings` interface**
(`embed_documents` / `embed_query`). The embeddinggemma-2 object adds `embed_image`.

### 6.2 Embedding model must stay fixed per corpus

Changing `CITATION_EMBED_MODEL` after a corpus exists breaks search (dimension
mismatch, or silently wrong geometry). As noted in §4.8, v3 collections record
their `embedder` and `db.check_embedder()` refuses to open an index under a
different model. Swapping the embedder means bumping `CITATION_INDEX_VERSION` or
rebuilding the store (`data/lancedb/`).

### 6.3 `config.py` is the only place constants live

Every model name, path, threshold, rate limit, and RRF constant is in
`config.py`, most overridable by environment variable (including
`GEMINI_API_KEY`, `S2_API_KEY`, `OPENALEX_API_KEY`, and `UNPAYWALL_EMAIL`).
Paths anchor to `CITATION_DATA_DIR` (default: `<project>/data`, separate from
the source tree — see §11.2). `config.refresh_dotenv()` watches `.env` and
`data/.env` mtimes and hot-reloads credentials (`app.py` and `shared/llm.py`
invoke it automatically) so adding or rotating an API key takes effect without
restarting the Streamlit server.

**Why.** Changing a model or relocating the data store is a one-file edit, and
the deployment configures everything through env vars without touching code.

---

## 7. GROBID

### 7.1 External service, configurable, no longer a single point of failure

`GROBID_SERVER` defaults to `http://localhost:8070` — a local server is the
expectation, not a convenience fallback. Point it at a hosted instance (a
public Space, say) by setting the
env var instead. Running one locally via Docker is the standard route, and is
walked through step by step in
[Research_Assistant_GROBID_Guide.md](Research_Assistant_GROBID_Guide.md).

**Why not bundle it.** GROBID is a ~700 MB Java server with deep-learning
models, needs 4 GB RAM, and takes 30–60 s to start. Baking it into the app image
would bloat the image and slow every cold start, and running two servers in one
container is awkward on a single-container host.

**Why a dead or unreachable server no longer stops the pipeline.** See §11.1 —
Agent 1 falls back to regex-based extraction per PDF whenever GROBID cannot be
reached or returns nothing usable, so an external Java service being down
degrades reference quality instead of ending the run.

### 7.2 `check_server=False` on the client

The GROBID client no longer pings `/api/isalive` on construction.

**Why.** A containerized GROBID may be initializing when the first
request arrives. A pre-check would fail during that window. Real failures still surface
per-file in the batch result.

---

## 8. Deployment

### 8.1 Local loopback by default; optional private-cloud team VM

Locally, the tool runs where its user sits. `make up` (`deploy/local.sh up`) verifies the
Python environment, starts GROBID if it is not answering, and launches the app on
`127.0.0.1` (or `make docker-up` brings up the two-container `docker-compose.yml`
stack on `127.0.0.1:8501` and `127.0.0.1:8070`); it starts, stops and removes
nothing else. Streamlit's own default is to listen on every network interface, which
would expose the corpus and API keys to the local network, so `local.sh` binds
`127.0.0.1` explicitly.

When a 5-to-50-person research group wants to share one persistent corpus on a
customer-controlled VM without public SaaS exposure, `deploy/gcp_cpu_vm.sh` +
`deploy/vm-startup.sh` (§19.4) layers Caddy automatic HTTPS, mandatory Secret Manager
`APP_PASSWORD` gating with 7-day HMAC-SHA256 researcher cookies, per-owner job
isolation, and a two-lane fair scheduler on top of the same POSIX persistent-disk
architecture (§8.2).

### 8.2 The corpus needs a real filesystem

Should hosting ever be revisited: the corpus is LanceDB Apache Arrow `.lance`
fragments and MVCC manifests (`data/lancedb/`), embedded Tantivy FTS segments,
and `data/ingest.lock` (`flock`) plus atomic JSON manifests beside them.

- **Object-store mounts cannot hold it.** Serverless platforms have no persistent disk;
  the only durable option is a FUSE-mounted bucket, which has no POSIX file locking
  (`flock` on `ingest.lock` or Tantivy lockfiles) and turns small random writes and
  atomic `os.replace` swaps into whole-object rewrites or torn state.
- A machine with a persistent disk is an ordinary POSIX filesystem, and nothing in the
  application changes for persistence.

**Rejected.** A managed NFS share gives real locking but costs far more than a
single-user tool warrants. A managed Postgres with pgvector removes local columnar
storage but rewrites `lance_store.py`, `retrieve.py` and `ingestion.py`, and loses
embedded Tantivy lexical parity.

### 8.3 Streamlit, not Gradio or a custom frontend

**Why.** The app is form-in / structured-result-out with a long-running job that
needs progress streaming. `st.form` submits inputs atomically, `st.status`
renders the LangGraph step stream, and `st.session_state` keeps results across
tab switches. A custom frontend is weeks of work for a tool whose value is the
pipeline, not the UI.

---

## 9. Verification (Agent 8)

### 9.1 The judge is also the citer's gate

Agent 8 still runs after Agent 5, over its output. Since 2026-09-18 the
same judge also sits inside Agent 5's per-sentence seam
(`agent5_batch_citer.cite_sentence`, behind `CITATION_CITER_JUDGE`, on by
default): each retrieved candidate is judged in retrieval order and the
first that the audit would accept — `Supports` with a verbatim span, else
`Partially supports`, flagged — is inserted deterministically by
`_insert_cite`. Nothing is parsed out of a model rewrite any more.

**Why now.** The citer had never been measured. `research_assistant/eval/`
builds a ground truth from the seed papers' own citations and
`scripts/evaluate_citer.py` scores it; on that gate (64 cited sentences,
three seeds, 2 runs) the judge raised target precision 18→21% and moved
end-to-end 13→12%, inside the run-to-run noise floor, while declining four
times as many sentences. The rule was met, not exceeded — the number is in
`config.py` next to the flag.

**The cost.** Up to three judge calls (the full rubric prompt) per sentence
that needs a citation, in place of one rewrite call. Acceptable against a
hosted API; against a local CPU model it is the slow path §9.1 used to warn
about, and `run_batch_citer` now logs that warning once per run when the
backend is Ollama. `CITATION_CITER_JUDGE=0` restores the rewrite path.

**What the audit still adds.** The gate judges the top three retrieved
chunks for one sentence; the audit judges every citation in a finished
draft against re-retrieved evidence, with neighbour expansion and
escalation. A wrong citation the gate lets through is still flagged there.

### 9.2 Evidence is replayed when persisted, otherwise re-retrieved

Agent 5 persists the exact passage it judged for each inserted citation into
`<stem>_citation_evidence.json` keyed bipartitely by `(sentence_idx, cite_key)`
(`f"{sentence_idx}:{cite_key}"`, §16.2), deriving all sidecar filenames via
`shared/draft_input.py:sidecar_path()` (`Path.with_name()`) so `.md` and `.tex`
drafts never collide with or overwrite their source files. When Agent 8 audits an
Agent 5 draft and finds `<stem>_citation_evidence.json`, it replays that exact
persisted passage first; when auditing an externally authored draft, a seed
paper (`seed_audit.py`), or a citation without a persisted entry, Agent 8 runs
`hybrid_search` (plus intra-document lexical rescue) restricted to the cited
source.

**Why both paths run in the safe direction.** Replaying persisted evidence avoids
retrieval drift between Agent 5's gate and Agent 8's audit, while re-retrieval
answers "does this source's strongest evidence for this claim support it?" and
cannot manufacture support the source does not contain. The report quotes the
chunk that was judged under **Evidence judged** on every flagged citation
(truncated to 400 characters), and the JSON record carries it in full for every
citation, so the reader can always see which text the verdict rests on —
including for `Does not support`, where `supporting_span` is legitimately `null`
and the quoted chunk is the only evidence text there is.

The record's `sentence_index`, `claim` and `evidence` are the pipeline's own,
never the model's: only the rubric's six fields are merged out of a reply, so
an echoed key in the model's JSON cannot rewrite what was actually judged.

### 9.3 The prompt is code

`judgement/prompt.md` is a 259-line rubric whose aggregation order and
scope-versus-contradiction distinction are load-bearing, and no unit test
covers them. `judgement/cases/cases.jsonl` is the only guard. Run the live
suite (`RUN_LLM_TESTS=1`) before shipping any prompt edit.

### 9.4 The sentence boundary survives citation

`gemma4:e2b` drops the terminal full stop when it appends `\cite{}`. Agent 5
restores it (`_restore_terminal_punctuation`), because the draft is joined
with spaces and Agent 8 splits on `[.!?]` + whitespace: a lost stop merged
two sentences into one claim, and both citations were judged against it.
Agent 8 still flags any sentence with ≥2 keys and >40 words as
`compound_sentence` — the signature of a merge that got through.

### 9.5 The rubric is enforced in code

The model's reply is evidence, not verdict. `enforce_rubric()` derives the
aggregate from the three slot verdicts by the rubric's own Step-3 rules,
records the model's stated judgement as `model_judgement` and any
disagreement as `rubric_mismatch`, lists slot verdicts outside their
vocabulary in `rubric_violations` (treated as *Insufficient* for
aggregation), and checks `supporting_span` verbatim against the evidence
(`span_verified`). Any of those caps `confidence` at Medium.

**Why derive rather than reject.** A rejected reply is retried at
temperature 0 — the same reply — and the citation ends up unjudged. A derived
verdict with the disagreement on record is more useful, and it is what the
evaluation set (next) will measure.

### 9.6 Evidence: the top hit with its neighbours, then a second look

Agent 8 retrieves `max(JUDGEMENT_TOP_K, JUDGEMENT_ESCALATE_TOP_K)` hits
(default `3` and `6`) from the cited paper once — supplemented by
intra-document lexical rescue (`supplement_intra_doc_lexical_hits`) for exact
technical terms — wraps each in its adjacent chunks (`expand_neighbours`), and
judges the top `JUDGEMENT_TOP_K`. If that verdict reports it saw too little —
`evidence_sufficiency` not *sufficient*, or *Unclear* / *Does not support* — it
judges once more on the top `JUDGEMENT_ESCALATE_TOP_K`, capped at
`JUDGEMENT_EVIDENCE_MAX_CHARS`. The second verdict stands; the first is kept
(`first_judgement`, `first_sufficiency`, `escalated`). At most two calls per
citation. `figure_image` and `figure_description` chunks (`EXCLUDED_FROM_EVIDENCE`)
are never evidence.

**Why.** `hits[0]` alone reported *strength: Insufficient* on a claim whose
supporting paragraph sat one chunk away in the same paper. The rubric's
sufficiency field exists to separate a retrieval gap from a citation
failure; now it drives one.

### 9.7 The rubric as a cacheable prefix

`judgement/prompt.md` puts the rubric and worked examples first and the `## Input` block (`{{CLAIM}}`, `{{CITATION_EVIDENCE}}`) last. On Ollama (`gemma4:e2b`), moving the variable input to the end gives Ollama a 3.7k-token invariant prompt prefix to cache across judgements. Benchmarking the regression suite (`scripts/judge_bench.py`) confirmed accuracy is preserved (6/6 pass) while warm median latency dropped by 35% (68.8s baseline → 44.4s reordered, max 128.5s → 45.9s).

### 9.8 Scientific Source Assessor & Peer-Review Quality Grading

`judgement/source_assessor.py` elevates citation audit from simple factual relation checking into true scientific rigor assessment. Publication venues (`DownloadedPaper.venue`), retraction flags (`is_retracted`), and citation counts (`citation_count`) are persisted during reference fetching (`agent2_fetcher.py` / `academic_apis.py` via Crossref `container-title`, OpenAlex `primary_location.source.display_name`, Semantic Scholar `venue`, and Europe PMC `journalTitle`) and threaded through `audit/resolver.py` and `agent8_verifier.py`. `assess_source()` inspects publication type, DOI prefixes, journal/conference titles (avoiding bare-word `\b(science|cell)\b` substring false positives on titles like *Computer Science* or *Solar Cell*), and citation impact (`is_well_cited` at `citation_count >= 50`, evaluated independently of whether a venue string is present) to classify cited evidence into standardized tiers (`SourceGrade`):
- `RIGOROUS_PRIMARY`: High-impact peer-reviewed primary research journals and flagship conferences across physics, ICT/AI, and biomedicine (e.g. *Physical Review Letters*, *Physical Review X/A–E*, *Nature*, *Science*, *Cell*, *IEEE Transactions*, *NeurIPS*, *ICML*, *ICLR*, *CVPR*, *ACL*, *ACM CCS*, *IEEE S&P*, *USENIX Security*, *NEJM*, *The Lancet*, *JAMA*, *BMJ*). Special care is taken to recognize *Physical Review* publications as premier primary research despite the word "Review" in the publisher title.
- `STANDARD_PRIMARY`: General peer-reviewed journal or conference publications.
- `SECONDARY_REVIEW`: Secondary surveys, reviews, or meta-analyses (*Reviews of Modern Physics*, *Chemical Reviews*, *Annual Reviews*) synthesizing existing primary studies.
- `PREPRINT_UNREVIEWED`: Non-peer-reviewed preprints (identified via arXiv `10.48550`, bioRxiv/medRxiv `10.1101`, SSRN, Research Square, etc.).
- `RETRACTED_OR_FLAWED`: Flagged or retracted literature (`is_retracted=True`) containing corrupted data or withdrawn findings.
- `UNKNOWN`: Insufficient metadata to evaluate publication status.

### 9.9 Deterministic Reliability Policy

`judgement/policy.py` combines the LLM's factual relation verdict (*Supports*, *Partially supports*, *Contradicts*, *Does not support*, *Unclear*) with the objective `SourceGrade`, confidence score, and verbatim span verification into an actionable scientific reliability rating (`ReliabilityRating`):
- `🟢 HIGH`: Requires factual support from peer-reviewed primary literature (`RIGOROUS_PRIMARY` or `STANDARD_PRIMARY`) with verbatim text match (`span_verified=True`) and high evaluation confidence.
- `🟡 MODERATE`: Awarded when a claim is supported, but the evidence is drawn from an unreviewed preprint (`PREPRINT_UNREVIEWED`), a secondary survey (`SECONDARY_REVIEW`), or when the relation is qualified (*Partially supports*).
- `🟠 LOW`: Assigned when the source is retracted/withdrawn, when the quoted evidence span fails verbatim match in the source PDF (hallucination risk), or when severe rubric violations occur.
- `🔴 CONTRADICTED`: Hard refutation where cited peer-reviewed literature directly contradicts the assertion under equivalent experimental/theoretical regimes.
- `⏳ UNRESOLVED`: Insufficient evidence, scope mismatch (*Does not support*), paywalled reference, or ambiguous findings.

This policy is deterministic, fully inspectable, and eliminates opaque heuristic scoring.

### 9.10 Held-Out Evaluation Harness & Systematic Perturbation Transforms

`scripts/evaluate_judge.py`, `evalset.py`, and `transforms.py` establish a rigorous regression and benchmarking discipline:
- **Evaluation Sets**: Partitioned into `human.jsonl` (hand-crafted test cases and negations) and `transforms.jsonl` (programmatic counterfactual perturbations).
- **Perturbation Generators**: Five deterministic transforms stress-test specific error surfaces:
  1. `cross_pair`: Mismatches claim with an unrelated chunk from the same paper.
  2. `scope_swap`: Alters qualifiers, dimensionalities (e.g. 2D vs 3D), temperatures, or doping limits.
  3. `number_swap`: Replaces numerical quantities, percentages, or order-of-magnitude estimates.
  4. `delete_key_sentence`: Drops the essential corroborating statement to verify *sufficiency* drops to *Insufficient*.
  5. `hedge_evidence`: Rewrites firm affirmations into speculative conjectures to verify calibration on *Partially supports*.
- **Held-Out Guard (`split_held_out`)**: Any transform or case derived from prompt few-shot exemplars is held out from headline accuracy scoring to prevent data contamination and guarantee true out-of-distribution generalization.
- **Scientific Metrics (`metrics.py`)**: Computes 5x5 confusion matrix, *Contradicts* vs *Does not support* error boundary counts, stability across repeated runs, and rubric violation frequencies.

### 9.11 Persistent Audit Caching & Fast-Path Cross-Checking

Auditing a paper's full bibliography from scratch takes 10–15 minutes on CPU VMs (GROBID reference extraction, Unpaywall/arXiv queries, PDF downloading, chunking, and 20 LLM claim verifications). Re-uploading an already-audited paper should never incur this cost again.

`seed_audit.py` introduces persistent caching and sub-minute incremental cross-checking:
- **Canonical Key Lookup (`get_cached_seed_audit`)**: Resolves an uploaded PDF to its deterministic key (`arxiv:<id>`, `doi:<doi>`, or `file:<sha1>`) matching `data/raw/seed_audits/{stem}_audit.json`.
- **Sub-Minute Cross-Check Fast Path (`cross_check_seed_audit`)**:
  1. Loads existing claims and verdicts in ~15 milliseconds.
  2. Inspects `downloaded.json` to detect if any previously unresolved or deferred references have since been added to the corpus.
  3. Incremental LLM evaluation: runs `_judge_claim_entry` *only* for the newly available reference claims (capped at 10 per pass).
  4. Real-time in-memory policy refresh: re-evaluates `assess_source` and `evaluate_reliability` across all claims (< 50ms) to ensure badges, source grades, and totals reflect current policy logic.
  5. Atomically writes the updated report to `{stem}_audit.json` and `{stem}_audit.md`.
  6. Total turnaround is **2 to 12 seconds** (well under the 60-second limit).
- **UI Integration**: In the **Citation auditor** tab, single-paper uploads bypass the 5-stage ingestion pipeline when a cache entry exists, instantly displaying the verified audit report with an audit badge (`⚡ Loaded from Persistent Audit Cache in Xs`). Users can still opt for a full scratch rebuild by checking "Force re-run".

---

## 10. Things deliberately not done (and historical deferrals since shipped)

- **No in-place vector dimension migrations.** Swapping embedding models (`nomic-embed-text` → `embeddinggemma-2` → `bge-m3`) bumps `CITATION_INDEX_VERSION` (`v2` → `v3` → `v5`) and builds a clean side-by-side table rather than mutating vectors in place. (Metadata-only backfills that preserve embeddings run via `scripts/backfill_v5_corpus_hygiene.py`.)
- **No public multi-tenant SaaS user database.** Local runs stay open on `127.0.0.1`, while shared lab VMs (§19.4) use a stateless 7-day HMAC-SHA256 researcher cookie (`APP_PASSWORD`) and per-owner file ledgers rather than an external Postgres/OIDC account database.
- **Historical deferrals now shipped (§19):** Server-side background job queues (`shared/run_jobs.py` two-lane fair scheduler) and a 5-surface multi-domain RAG & cross-model faithfulness benchmark harness (`scripts/evaluate_rag.py`, `eval/rag_metrics.py`) — originally deferred during the initial repository merge below — are now live in production.
- **`model_final.pth` is a retired v1 leftover.** It was the v1 Detectron2 layout checkpoint (gitignored, ~830 MB). Nothing reads it any more and it can be deleted.

---

## 11. This merge's decisions

Two decisions made while combining `tech_ireland` (infrastructure) and
`citation_builder` (agents 5–7, tests) that neither source repo documents,
because neither source repo faced the question on its own.

### 11.1 Why Agent 1 keeps both extraction strategies

`tech_ireland` and `citation_builder` extract references two incompatible
ways, and each has the other's weakness. `tech_ireland` posts every PDF to
GROBID and parses the TEI: far richer output — per-reference title, authors,
year, DOI, and a confidence score for each consolidated DOI against the
printed reference — but it depends on a running external Java service, and
the old pipeline had a terminal `GROBID produced nothing → END` edge that
ended the whole run when that service was unreachable. `citation_builder` runs
`pdftotext` and matches numbered reference lines (`[1]`, `1.`, `(1)`): far
weaker output, a raw string per reference with no structured fields, but no
external dependency at all.

**Why keep both instead of picking the better one.** GROBID's structured TEI
is materially better input for Agent 2's DOI resolution — Agent 2 trusts
GROBID's DOI outright when the confidence score is high, and otherwise asks
Crossref using the parsed *title*, which is a far better query than a raw
reference string. Losing GROBID would mean losing that resolution quality
everywhere. But a single external Java service being the one thing standing
between "found a paper" and "produced nothing" is a fragile design for a
pipeline whose whole point is not dead-ending. So GROBID stays primary and the
regex path becomes a **floor, not a competitor**: tried only when GROBID is
down for the whole run, or — per PDF — when GROBID processed that PDF fine but
found no reference list in it. A paper GROBID could not parse is still covered
by the weaker path instead of being silently dropped, and a dead GROBID server
degrades the run's *reference quality* instead of stopping it outright.

**Provenance is recorded, not hidden.** Each `Reference` carries an
`extraction_method` (`"grobid"` or `"regex"`), and a per-run count sits under
`"extraction"` in `extracted_citations.json`. Nothing downstream is forced to
treat a raw-string reference the same as a fully structured one — a consumer
that cares can weigh them differently, and a reader of the JSON can see at a
glance how much of a given run leaned on the weaker path.

### 11.2 Why the ingestion manifest is a JSON file, not a collection scan

Before this merge, "has this PDF already been ingested?" had two sources of
truth, unioned on every call: an append-only, newline-delimited text file
living *inside* the ChromaDB directory (no deduplication, growing without
bound), and a full paginated scan of every metadata record in the collection,
5000 rows at a time.

**Why that was a problem.** Parsing a PDF — GROBID, chunking,
embedding, the per-paper LLM summary — is by a wide margin the most expensive
thing Agent 3 does. The already-ingested check exists specifically to avoid
redoing it. But the check itself ran on *every* ingest, for *every* candidate
PDF, and did so by reading every metadata record already in the corpus before
a single new PDF was processed. The check meant to make re-runs cheap was
making every run pay a cost that grows with the corpus, on top of whatever
actual parsing it went on to do.

**The fix.** `shared/manifest.py` replaces both sources of truth with
`data/ingested_v3.json` (in index v3; `data/ingested.json` in v1), a single JSON
object mapping `pdf_key → ingest timestamp`, written atomically (temp file +
`os.replace`, the same pattern `shared/fetch.py` already uses for downloads so a
crash mid-write can't corrupt it). `load()` / `contains()` / `add()` /
`add_many()` are all plain dict operations — no table round-trip on the common
path. The table scan survives as `rebuild_from_collection()`, a repair function
called on demand when the manifest itself is lost or corrupted, rather than
something every ingest pays for.

This was only free to do *now*, before the corpus exists — a manifest
introduced against an already-populated collection would need a migration
step to seed itself from that collection's metadata first.

### 11.3 Seeding from an uploaded PDF, and why the query stopped being an identity

Agent 0's original job was "turn a research idea into a paper". Uploading
inverts that: you already have the paper, and the idea is optional. That is a
real entry point — you often start from something a colleague sent you, or from
a paper the automatic search cannot reach because it is not open access.

`discover_from_file()` handles it and deliberately joins the *existing* path
rather than paralleling it: it validates the magic bytes (`%PDF-`), reads a
title / DOI / arXiv id out of the file, derives the same kind of `source_key`
the rest of the system uses — `arxiv:` → `doi:` → a `file:<sha1>` content hash
when neither is present — writes the paper into `RAW_DIR` under the key-derived
name, and records a `SeedPaper`. Nothing downstream knows an upload happened;
Agent 1 finds a PDF in `RAW_DIR` exactly as it otherwise would.

**The subtlety this exposed.** `seed_papers.json` is keyed by query, which was
sound while the query was always something the caller typed — `discover()` and
`discover_from_url()` both rely on `seeds[query]` to answer "have I already
seeded this?". But on an upload with no query, the key is *inferred* from the
paper's title or filename stem, and two different papers can infer the same
string. The query then stops being an identity and becomes a label that happens
to collide, so a second upload silently overwrote the first's record — leaving
that paper in `RAW_DIR`, still extracted and ingested, but with no seed record
pointing at it.

Inferred queries are therefore disambiguated with the paper's own key; supplied
ones are left alone, because their stability is what the resume behaviour
depends on. The general lesson is one this codebase keeps relearning: a key
meaning "the request" and a key meaning "the thing" can look identical right up
until they diverge.

### 11.4 Ingestion reports how it extracted, for the same reason Agent 1 does

GROBID is the most fragile external dependency, and `process_pdf()` is
deliberately forgiving of it: if GROBID is down the PDF falls back to PyMuPDF
text. That forgiveness has a cost: the fallback is per-PDF and only logs a
warning, so an entire corpus can come out with no sections, captions or figures
and nothing in the return value says so.

That is the same shape of problem §11.1 solved for Agent 1, and it gets the
same answer. Every entry carries the mode that produced it (`docling`, `grobid`,
`pymupdf`, or `ocr`, with `docling_cached` normalized to `docling` and
`docling_ocr` normalized to `ocr` in `shared/ingestion.py`), and `ingest_pdfs()`
returns `{"extraction": {"docling": n, "grobid": n, "pymupdf": n, "ocr": n}}`
counted per document, mirroring the `"extraction"` block Agent 1 already writes
into `extracted_citations.json`. A fallback also logs one batch-level summary
instead of leaving the evidence scattered across per-PDF warnings. The result
also carries `summaries` (attempted, made, failed) for the same reason: a model
that cannot load must not look like a clean run.

The tag rides on the corpus entries rather than the return type because
`process_pdf()` can run inside a `ProcessPoolExecutor`, where only the return
value crosses back from the worker. `upsert_corpus()` reads named keys, so the
extra one is inert.

---

## 12. Streamlit Application UI Architecture (Editorial Workspace)

The interactive user interface has seven top-level tabs, in the order `research_assistant/ui/layout.py` gives them (`MAIN_TABS`): the auditor leads because it is the flagship product, **Performance** exposes live telemetry, and **Guide & Labs** nests the in-app manual alongside the two experimental R&D engines (`LAB_TABS`). `app.py` applies the Editorial Workspace stylesheet, runs the HMAC cookie auth gate (`ui/common.py`) and preflight checks (`ui/preflight.py`), and delegates each tab to `research_assistant/ui/<name>_tab.py` (and `research_assistant/tasks/ui.py` for the planner):

1. **Audit paper (`ui/audit_tab.py`, `ui/audit.py`)**:
   - Accepts `.pdf`, `.docx`, `.tex`, `.bib`, `.md`, `.txt`, `.zip`, or **Quick check** pasted prose + references (plus UI toggles for `Flag uncited claims` and `Max citations to judge`).
   - Runs Phase-1 (`<10s`) OpenAlex + Crossref retraction/catalog triage, downloads OA references, and renders plain-English takeaways, count-free filter buckets, side-by-side **Manuscript statement vs. Cited passage** cards, dual-provenance VLM figure crops, secondhand primary-source traces, and DOI paywall upload cards.
2. **Cite draft (`ui/draft_tab.py`)**:
   - Non-destructive closed-world authoring assistant (Agent 5 + Agent 8) over `.txt`, `.md`, `.tex`, and `.docx` (+ optional `.bib`), exporting compilable round-trip **`_cited.tex`**, **`_cited.docx`**, and **`_citations.bib`** files alongside side-by-side verification cards.
3. **Explore topic (`ui/idea_tab.py`)**:
   - Runs local corpus literature reviews (`Fast` single-pass or `Deep` Map-Reduce) or 3-iteration adaptive discovery (`Agent 0 → 1 → 2 → 3`) with `[P#]`-checked related-work synthesis and 1-click Research Chat handoff.
4. **Research chat (`ui/chat_tab.py`)**:
   - Multi-turn streaming studio (Agent 7) with 5 analytical lenses (`explore`, `gaps`, `contradictions`, `hypotheses`, `methodology`), pronoun condensation, `focus_documents` retention, `32k` hosted / `4k` local context fitting, and scratchpad export.
5. **Library (`ui/corpus_tab.py`)**:
   - Hybrid corpus search, `PaperIndex` document explorer, 12-format Universal Extractor uploads, SSRF-guarded DOI/arXiv/URL staging, per-page hybrid OCR (`easyocr` / `vlm`), and (in local mode) folder scanning and store maintenance.
6. **Performance (`ui/metrics_tab.py`)**:
   - Live operational telemetry dashboard over `data/tool_metrics.jsonl` (`Calls`, `Success %`, `P50`/`P95` latencies, model & verdict distributions) plus corpus download rates and latest deterministic Auditor & Index-v5 RAG evaluation scorecards.
7. **Guide & Labs (`ui/help_tab.py`, `tasks/ui.py`, `ui/transfer_tab.py`)**:
   - **How to use**: Live in-app rendering of `HOW_TO_USE.md`.
   - **Agent task planner (experimental)**: 6-phase replication DAG synthesis, `MacroCritic` + `MicroCritic` (0–100) rubric, Mermaid flowcharts, Antigravity specs, and `DRY_RUN_VALIDATED` / `autonomous` execution.
   - **Technique transfer (experimental)**: Operator-matched cross-disciplinary method translation across `1,095` cards with active OA scouting, Proposer–Critic–Rebuttal verification, and decoupled OpenAlex + arXiv prior-art checks.

---

## 13. Scientific Paper-to-Agent Task Decomposition & Replication Architecture (Pipeline 2)

### 13.1 Philosophy & Design Rationale
Scientific replication cannot rely on monolithic, unconstrained LLM prompts. A single prompt asking a model to "reproduce this paper" inevitably produces generic scripts, hallucinations, or unexecutable snippets.

Pipeline 2 (`research_assistant/tasks/`) decomposes scientific manuscripts into structured, dependency-ordered **Directed Acyclic Graphs (DAGs)** where:
1. **Every Task Has a Strict Role**: Mapped to specialized agent personas (`devops_agent`, `data_engineer`, `model_architect`, `experiment_runner`, `evaluation_agent`, `audit_agent`).
2. **Every Deliverable Has a Contract**: Formally defined by `ArtifactContract` schemas (tensor shapes, dtypes, tabular columns, metrics JSON keys).
3. **Execution is Scheduled in Parallel Waves**: Independent prerequisites run concurrently, while dependent tasks block until inputs exist and pass checksum validation.
4. **Hardware CPU Limits are Enforced**: Single-threaded execution (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) prevents CPU core oversubscription and thrashing.

### 13.2 The 6 Mandatory Scientific Replication Phases
To eliminate generic or truncated workflows, `MacroCritic` enforces that every scientific replication DAG spans the six canonical phases:
1. **Environment Setup (`environment_setup`)**: Python version, virtualenv, package pinning (`requirements.txt`, lockfiles), CUDA checks, hardware thread limits.
2. **Data Acquisition & Preprocessing (`data_preprocessing`, `data_acquisition`)**: Downloading datasets, train/val/test splits, normalization, or generating physical configurations (e.g. stealthy hyperuniform disorder via Fourier spectral cutoffs).
3. **Model Implementation (`model_implementation`)**: Architecture synthesis, loss formulations, Hamiltonian matrices, variational states, or differential operators.
4. **Sanity Smoke-Test (`sanity_smoke_test`)**: Mini-batch forward/backward pass, tensor dimension assertions, gradient check, and memory verification.
5. **Training or Simulation (`training_or_simulation`, `ablation_study`)**: Full training loop or Monte Carlo / tight-binding simulation with checkpointing.
6. **Metric Evaluation & Audit (`metric_evaluation`, `verification_audit`)**: Test evaluation, replication metric tables, claim verification, and compilation of the formal replication scorecard.

### 13.3 Two-Level Hierarchical Critic & Quantitative Rubric Scorecards
Rather than relying on vague qualitative assessments, the workflow is scored against a quantitative rubric (0–100) by two complementary critics:
* **MacroCritic (Global Topology & Structure)**:
  - Cycle detection using depth-first search (DFS).
  - Identification of dangling or self-referential dependencies.
  - Phase completeness check against the 6 mandatory scientific phases.
  - Wave serialization warnings if independent tasks are unnecessarily sequential.
  - Deliverable collision prevention: flags `macro_duplicate_output_*` as `BLOCKING` if two tasks claim the same file path.
  - Workflow fragmentation warning: flags `macro_graph_complexity_bloat` as `WARNING` if the graph exceeds 12 tasks.
* **MicroCritic (Task-Level Contracts & Operational Rigor)**:
  - Instruction specificity: flags vague descriptions (<60 characters) and requires explicit mathematical algorithm formulation (e.g. reciprocal wavevectors and spectral cutoffs for stealthy hyperuniform disorder).
  - Deliverable completeness: requires concrete file extensions (`.pt`, `.h5`, `.csv`, `.json`).
  - Formal `ArtifactContract` verification: validates tensor shapes, numerical dtypes, tabular columns, and JSON required keys.
  - Intra-task duplicate prevention: flags `micro_contract_duplicate_out_*` as `BLOCKING`.
  - Deliverable bloat cap: flags `micro_contract_bloat_*` as `WARNING` if a task declares >8 deliverables.
  - Tensor dimensionality bloat cap: flags `micro_tensor_dim_bloat_*` as `WARNING` if tensor dimensions exceed 50,000 without complexity caps.
  - Hardware thread bounds: flags `cpu_oversubscription` as `BLOCKING` if compute tasks omit single-threaded CPU bounds.

### 13.4 AUTOMAT Autoresearch Principles (Cobelli & Sanvito 2026)
Incorporating key takeaways from the AUTOMAT autoresearch framework:
1. **Hypothesis Logging Protocol (`idea.md` / `rationale.md`)**:
   Before code execution, `runner.py` materializes an inspectable scientific rationale document `<workspace>/rationales/<task_id>_rationale.md` and updates `<workspace>/rationale.md` with three structured sections:
   - *1. Problem Knowledge*: Task objective, upstream prerequisites, and paper grounding anchors.
   - *2. Scientific Insight*: Theoretical formulation, physical invariants, reality conditions, and symmetries.
   - *3. Implementation Strategy & Complexity Bounds*: Planned deliverables, formal artifact contracts, thread caps, and acceptance criteria.
2. **Complexity and Redundancy Control**:
   Guards against runaway feature proliferation by strictly enforcing single ownership of deliverables, capping task deliverables at 8, and warning against unpruned tensor dimensions (>50,000).

### 13.5 Dedicated Paper Workspaces & Automatic Markdown Bundle Materialization
Paper workflows are completely decoupled from persistent databases (`DATA_DIR` and `VECTORDB_PATH`).
Managed by `research_assistant/tasks/workspace.py`:
- Every uploaded or deconstructed paper receives a dedicated root directory: `workspace_runs/<paper_id>/`.
- The system automatically generates and saves the full Markdown suite:
  - `README.md`: Master directory manifest, metadata, waves summary, and links.
  - `plan.md`: Human-readable and agent-executable replication DAG plan.
  - `dag.md`: Interactive Mermaid flowchart.
  - `scorecard.md`: Two-level critic rubric scorecard and identified flaws.
  - `paper_summary.md`: Extracted abstract, theoretical methodology sections, equations, and tables.
  - `rationale.md`: Master hypothesis and execution rationale.
  - `rationales/<task_id>_rationale.md`: Individual task rationales for each subagent.
  - `plan.json` & `antigravity_specs.json`: Machine-readable specifications for agent dispatch.

### 13.6 Two-Cycle Reflexion Runner, Simulation Dry Runs & Automated Test Harnesses
`runner.py` supports two distinct execution modes so contract validation is never conflated with true empirical replication:
1. **Simulation Dry-Run (`ExecutionMode.SIMULATION`, default)**: Materializes deterministic stub artifacts, runs generated contract test harnesses (`harness_<task_id>.py`), fails any task whose contract harness exits non-zero, and emits honest dry-run badges (`DRY_RUN_VALIDATED` at 99%+, `DRY_RUN_PARTIAL` at 70%+, `DRY_RUN_FAILED`) rather than claiming scientific replication.
2. **Autonomous Execution (`ExecutionMode.AUTONOMOUS`, gated behind `--allow-untrusted-code`)**:
   - **Subprocess Env-Stripping (`sandbox.py`)**: Each task runs in a child Python subprocess (`python -E -s`, stripping API keys/credentials from `os.environ` and pinning `OMP_NUM_THREADS=1`). Note that `sandbox.py` provides environment and user-site isolation, not OS container, namespace, or `seccomp` containment — hence the explicit `--allow-untrusted-code` consent gate.
   - **Test Harness Generation (`harness.py`)**: A deterministic test harness (`harness_<task_id>.py`) verifies exit code 0, artifact presence, minimum file size, and tensor/tabular/JSON schemas.
   - **Structured Failure Diagnostics & Reflexion**: If a harness fails, `parse_execution_error` extracts the exit code, error class (`AssertionError`, `ImportError`, `TimeoutExpired`), failing assertion line, missing files, and traceback, feeding them into a second reflective refinement cycle.
   - **Replication Certification Scorecard**: Upon completion, `runner.py` compiles `execution_scorecard.md` recording task durations, SHA-256 artifact hashes, and empirical certification status (`CERTIFIED_REPLICABLE` at 99%+, `PARTIALLY_REPLICATED` at 70%+, `REPLICATION_FAILED`).

---

## 14. LanceDB Cutover & Columnar Vector Storage Architecture

### 14.1 Motivation & ChromaDB Replacement
Historically, Marvin used ChromaDB as the primary vector store. While adequate for early prototyping, ChromaDB introduced severe concurrency and scalability bottlenecks:
1. **Multi-Process Concurrency Issues**: ChromaDB SQLite backend could not safely handle concurrent readers and writers across background ingestion and interactive UI queries without running a dedicated Chroma server.
2. **Memory Inefficiencies**: ChromaDB lacked true zero-copy disk-backed columnar scans, requiring large batches of vectors and metadata to be loaded into RAM during deduplication and pagination.
3. **Index Drift**: BM25 keyword search lived as a separate, fragile pickle file that had to be reconstructed and reloaded on each query.

### 14.2 The LanceDB Architecture (`shared/lance_store.py`)
In index v3, serverless LanceDB is the sole active vector and lexical store (the legacy ChromaDB path and `CITATION_USE_LANCEDB` toggle have been removed), storing tables directly on disk under `data/lancedb/` (`physics_papers_v3`, `physics_summaries_v3`, and `quarantine_chunks_v3`):
- **Apache Arrow Columnar Format**: Zero-copy disk-backed data representation allows instant reading of large metadata attributes without loading high-dimensional vector embeddings into memory.
- **Embedded Tantivy Full-Text Search**: LanceDB natively integrates Tantivy for lexical search. Scientific punctuation characters (`[`, `]`, `:`, `(`, `)`, `^`, `/`, `-`, `\`, `"`) are automatically escaped in `escape_tantivy_query` before dispatch, preventing parser crashes on scientific formulas.
- **Cosine Metric & Prefiltering**: Vector search explicitly uses `.metric("cosine")` and enables `.prefilter(True)` on document-scoped queries, ensuring that metadata filters are applied before computing vector nearest neighbours.
- **Content-Addressed Chunk Identifiers**: Chunks are minted with deterministic SHA-256 hashes (`compute_chunk_id(doc_name, chunk_idx, text)`) rather than volatile positional counters, preventing overwrite collisions and duplication.
- **Table Compaction & Version Pruning**: `LanceTableAdapter.optimize()` wraps `compact_files()` and `cleanup_old_versions()` to merge small Apache Arrow fragments and prune historical versions, preventing fragmentation.

---

## 15. Cross-Disciplinary Technique Transfer Engine Architecture (Pipeline 3)

### 15.1 Scientific Rationale
Breakthroughs in science frequently occur when a mathematical technique or experimental methodology developed in one discipline is adapted to solve an intractable problem in another (e.g. Monte Carlo methods from statistical mechanics to finance, or diffusion models from nonequilibrium physics to generative AI).

Pipeline 3 (`research_assistant/transfer/`) operationalizes this process through a 4-stage pipeline:
1. **Invariant Technique Cards (`data/transfer/cards/`)**:
   - `cards.py` and `scripts/build_cards.py` scan papers across diverse fields and extract invariant methodology cards (`Card`), while `CardStore.prune()` (`--prune-stale`) drops cards whose source documents are no longer in the corpus and `CardStore.repair_evidence_links()` (`--repair-links`) re-anchors stale chunk IDs after corpus rebuilds or deduplication.
   - Each card strips out field-specific nouns (e.g. specific materials, biological organisms, or particle names) and records the abstract problem solved, operational steps (`mechanism`, 2–5 sequential actions), and verbatim evidence quotes.
   - `chunk_store.py` (`ChunkStore` protocol with `LanceChunkStore` and `SequenceChunkStore`) decouples card evidence, premise verification, and neighbour-window lookups from full-table offset scans.
2. **Three-Tier Bottleneck Abstraction, Operator Matching & Active Scouting**:
   - When given a target problem, `stages.ground()` extracts its computational bottlenecks and formulates three abstraction tiers: *specific*, *mid-level*, and *broad/domain-agnostic*, plus a fourth inverse-problem formulation ("what is inferred from what").
   - Candidate retrieval combines card embedding/lexical similarity with **mathematical operator-signature matching** across 5 canonical operator families (Fourier/spectral, variational/convex, Green's/resolvent, renormalization/coarse-graining, martingale/transport), **baseline-echo filtering** (preventing standard target-field baselines from occupying transfer slots), and **domain-echo discounting** (`_domain_echo_factor`, favouring genuinely cross-disciplinary mechanisms).
   - `scout.py` (`--source-topic`, `--scout` / `enable_scout`) adds two-topic directed bridging (targeting a specific source discipline) and active LLM-guided scouting over arXiv/OpenAlex when the local corpus lacks distant analogies, synthesizing temporary `Card` objects directly from retrieved literature.
3. **Analogical Mapping, Parallel Seed Development & Rebuttal Verification**:
   - `engine.py` develops independent candidate seeds concurrently via `ThreadPoolExecutor` (`TRANSFER_MAX_WORKERS`, default 3) using `develop_isolated()` and merges passages/warnings deterministically with `merge_developed()`.
   - Each proposal maps source roles to the target problem, argues mathematical *identifiability* (whether target measurements suffice to determine unknown parameters), and states concrete steps, a baseline, a directional prediction, and a refuting result.
   - Replies across transfer, critique, revision, and rebuttal-check stages are enforced by `replies.py` (`ReplyValidationError` and stage-specific nested schema validators with a targeted nudge retry).
   - An adversarial critique and revision pass scrutinizes hidden assumptions and scale/gauge/non-convexity failures; when `verify_rebuttals` is enabled, the critic checks whether each rebuttal actually holds (`rebuttal_accepted`) before allowing a broken core row to become `"contested"`.
4. **Calibrated Deterministic Scoring, Resilient Prior Art & Persistence**:
   - `scoring.py` enforces hard set-aside gates (contradicted evidence, conceded core breaks, underdetermined identifiability, metric mismatch, prior art) and evaluates the 10-item `DEPTH_CHECKS` rubric.
   - `prior_art.py` queries OpenAlex (`OPENALEX_API_KEY` polite/authenticated pool) and arXiv **independently** behind a thread-safe rate-limit lock (`ARXIV_RATE_LIMIT`, default 3.1s), HTTP 429/5xx exponential backoff, and per-query caching: if one provider fails or rate-limits, the surviving provider still verifies novelty, warnings are logged, and `PriorArt.error` surfaces partial or unchecked status cleanly in reports and UI badges rather than silently collapsing to `"unchecked"`.
   - `score_transfer()` calibrates the final reward by prior-art status, contested core-row penalties, partial shape-match penalties (`TRANSFER_PARTIAL_SHAPE_PENALTY`), tune-only penalties, `premise_quality`, and `mechanism_overlap`.
   - `store.py` persists every completed run atomically as both JSON and rendered Markdown under `data/transfer/runs/` (from both `scripts/transfer.py` and `ui/transfer_tab.py`).

---

## 16. Verification Accuracy & Algorithmic Remediation Hardening

Across the codebase remediation, several critical algorithmic and architectural flaws were permanently hardened:

1. **Minus-Sign & Scientific Quantity Preservation (`judgement/judge.py`)**:
   - Normalization regexes previously stripped standalone minus signs, rendering `-0.5 eV` identical to `0.5 eV` and `10^-5` identical to `10^5`.
   - Replaced with lookbehind/lookahead hyphen preservation (`_LINE_HYPHEN_RE = re.compile(r"(?<=[a-zA-Z])-\s*(?=[a-zA-Z])")`) and mapped Unicode minus `\u2212` ('−') to standard ASCII `-`, preserving physical polarity.
2. **Multi-Sentence Citation Evidence Keying (`agents/agent5_batch_citer.py`)**:
   - When the same reference was cited across multiple sentences in a draft, evidence dictionaries keyed solely by `cite_key` suffered overwrite collisions.
   - Keying is now strictly bipartite: `(sentence_idx, cite_key)` and `f"{sentence_idx}:{cite_key}"`, preserving independent evidence trails for every cited claim.
3. **Structured TEI Extraction & Math Paragraph Retention (`shared/extract.py`, `shared/chunking.py`)**:
   - Added native parsing for GROBID TEI `<table>/<row>/<cell>` and `<formula>` elements, formatting them as structured Markdown tables and LaTeX math rather than discarding them.
   - Tuned `alpha_ratio` filtering in `chunking.py` so mathematical and quantitative paragraphs (<60% alphabetic characters) are not discarded as noise.
4. **Bidirectional Candidate Matching (`agents/agent2_fetcher.py`, `shared/academic_apis.py`)**:
   - Unidirectional search previously accepted mismatched Crossref or arXiv papers.
   - Enforced bidirectional title similarity (token Jaccard $\ge 0.7$ and Levenshtein $\ge 0.8$), author surname parsing (handling comma inversion like `Novoselov, K. S.`), and publication year bounds ($\le 1$ year).
5. **Tier-2 Abstract Fallback Indexing (`agents/agent3_ingestor.py`, `shared/manifest.py`)**:
   - For paywalled references where full PDFs cannot be retrieved, open-access abstracts are indexed into `physics_summaries_v3` with `summary_source="abstract"`, making the paper discoverable via Stage-1 retrieval while preventing false completion marks.
6. **Bounded Concurrency (`ThreadPoolExecutor`)**:
   - Replaced unconstrained serial loops across `seed_audit`, `resolver`, `agent2_fetcher`, and `agent5` with bounded `ThreadPoolExecutor` pools, preventing socket exhaustion while accelerating batch operations.
7. **LLM Privacy & Structured JSON Schemas (`shared/llm.py`)**:
   - Eliminated unauthorized fallback from local Ollama to cloud endpoints upon errors, strictly maintaining local data privacy.
   - Implemented Pydantic-grounded JSON schema enforcement, client connection pooling (`_CLIENT_CACHE`), and mandatory 60s request timeouts.

---

## 17. Docling Multi-Modal Extraction, Deduplication, and Production Cutover (Phase 5–7 Rebuild)

To resolve systemic extraction limitations inherent in GROBID (e.g., loss of complex vector graphics, dropped mathematical derivations, missed multi-panel subplots, and crude coordinate heuristics), Marvin migrated the primary document parsing pipeline to **Docling** with fallback to PyMuPDF.

### 17.1 Architecture & Capabilities (`shared/docling_extract.py`)
1. **Layout-Aware Multi-Modal Parsing**:
   - Converts digital PDFs into structured document ASTs (`DoclingDocument`), preserving headings, body sections, mathematical formulas, and tabular structures.
   - Converts tabular elements directly into clean Markdown tables (`Figure.table_markdown`), ensuring structured numerical data is queryable via text chunks.
   - Extracts mathematical equations into LaTeX syntax (`entries.append({"type": "formula", ...})`).
2. **High-Precision Figure Cropping**:
   - Eliminates caption-box contamination: crops only the visual canvas coordinates of vector plots and photographic figures into `data/images/`, leaving caption text in structured chunk metadata.
   - Subpanel merging: groups adjacent or touching multi-panel subplots (`Figure 1a`, `Figure 1b`) on the same page into unified figure crops.
   - Decorative artifact and full-page rejection: filters out page border headers, decorative lines, and sub-60px visual artifacts ($W < 60\text{ px}$ or $H < 60\text{ px}$), as well as false-positive full-page crops (>80% page dimensions without captions).
3. **Scanned Document Handling, Dual-Tier OCR & Memory Bounds**:
   - Uses `PyPdfiumDocumentBackend` (`DOCLING_PDF_BACKEND=pypdfium`) with bounded layout/table batch sizes (`page_batch_size=1`, `layout_batch_size=1`, `queue_max_size=4`) and explicit converter teardown (`release_converters()` + glibc `malloc_trim(0)`) to prevent >6 GB C++ heap spikes on dense vector-graphic physics PDFs.
   - `enable_ocr=True` gates `needs_ocr()` (`data/ocr_preflight.json`) rather than forcing `force_ocr=True`, so born-digital PDFs use fast native text extraction while genuinely scanned pages route to either local `easyocr` (`force_full_page_ocr=False`) or `vlm` (page-level Vision-LLM Markdown transcription via `shared.llm.chat()` in `ingest_v2.py` / `docling_extract.py`).
4. **PyMuPDF Fallback & Batch Fetcher Guards (`shared/ingest_v2.py`, `shared/batch_uploader.py`)**:
   - When Docling yields an empty document tree (e.g. single-page synthetic notes or short non-hierarchical abstracts), `process_pdf_v2` automatically falls back to PyMuPDF text extraction, ensuring 100% chunk retention across edge cases.
   - In `batch_uploader.py`, DOI batch resolution unpacks `(ok, reason)` tuples from Unpaywall before cascading to `try_europepmc()`, ensuring open-access Europe PMC full texts download whenever Unpaywall has no PDF link.

### 17.2 Corpus Deduplication & Canonical Manifest (`data/corpus_dedupe.json`)
Before rebuilding the corpus, an automated deduplication analysis scanned all PDFs on disk:
- Grouped duplicate files by SHA-256 content hashes and title canonicalization.
- Established canonical `kept` document identifiers (1,552 unique PDFs) and mapped historical variations to `aliases`.
- Quarantined 140 corrupt, truncated, or unresolvable files in `data/quarantine/`, guaranteeing that only clean, canonical literature enters the vector index.
- Combined 1,552 verified PDFs with 167 abstract-only records to establish the immutable 1,719 canonical document baseline.

### 17.3 Zero-Day MVCC Storage Compaction
LanceDB uses an append-only Multi-Version Concurrency Control (MVCC) architecture. In large batch ingestion runs, frequent commits generate hundreds of intermediate fragment files (previously causing database bloat up to 11+ GB).
- Integrated periodic and post-rebuild zero-day compaction: `tbl.optimize(cleanup_older_than=timedelta(seconds=0))`.
- Merges all Apache Arrow data files and permanently prunes orphaned historical versions, reducing total LanceDB disk usage to **783 MB** for all 125,000+ chunks and 1,719 summaries.

### 17.4 Production Cutover & 1:1:1 Consistency Verification
The cutover from staging (`data/lancedb_docling/`, `data/images_docling/`, `data/ingested_docling.json`) to production (`data/lancedb/`, `data/images/`, `data/ingested_v3.json`) was executed atomically with pre-cutover backups archived to `_archive_20261102/data_pre_docling/`.

The initial cutover baseline satisfied strict 1:1:1 invariant consistency (and subsequent ingestions have grown the live store past `2,155` indexed documents and `1,938` `PaperIndex` records under the same invariants):
- **Cutover Baseline (`data/ingested_v3.json`)**: 1,719 entries at cutover (`2,155`+ in the current workspace).
- **Papers Table (`physics_papers_v3`)**: 1,719 distinct documents across 125,084 chunks at cutover.
- **Summaries Table (`physics_summaries_v3`)**: 1,719 distinct documents at cutover.
- **Figure Images (`data/images/`)**: 14,668+ clean figure crops with 0 small figures ($< 60\text{ px}$).
- **Quarantine / Aliases**: 0 quarantined documents in active tables (`quarantine_chunks_v3` isolates quarantined chunks) and 0 unresolved alias keys.

---

## 18. Post-Cutover Hardening: 7-Step Citation Auditor Remediation, Two-Layer Deduplication & Corpus Metadata Joins

### 18.1 Modular Citation Audit & 7-Step Precision Remediation (`research_assistant/audit/`)
To keep `shared/seed_audit.py` maintainable and eliminate bibliography-shift false negatives, extraction, alignment, contextualization, retrieval rescue, and report rendering live in `research_assistant/audit/` (benchmarked via `scripts/evaluate_auditor.py`):
- `extractor.py` & `pdf_refs.py`: Extracts in-text citation claims and bibliography entries from GROBID TEI XML, then aligns TEI `<biblStruct>` entries against PyMuPDF numbered bibliography blocks via monotonic dynamic programming ($O(N_b \times N_s)$ in `pdf_refs.py`) to detect and repair merged, split, or shifted reference numbers before resolving sources.
- `claim_text.py`: Isolates the sub-clause governed by `[THIS CITATION]` in multi-citation sentences (`... [1, 2] ... and ... [3]`) so the judge evaluates only the proposition attributed to the target reference rather than failing on sibling citations' claims.
- `resolver.py` & `shared/search.py`: Matches references against `downloaded.json` (threading `venue`, `citation_count`, and `is_retracted`), contextualizes search queries from surrounding paragraphs, attaches cited paper summaries, and runs intra-document lexical rescue (`supplement_intra_doc_lexical_hits`) alongside hybrid search (`JUDGEMENT_ESCALATE_TOP_K=6`).
- `report.py`: Formats verdict explanations, badges, disaggregated `reliability_breakdown` counters (`high`, `moderate`, `low`, `contradicted`, `unresolved`), unassessed-item buckets (`paywalled_missing`, `unlinked_reference`, `skipped_budget`), and Markdown scorecards.

### 18.2 Two-Layer Pre-Parse Deduplication (`paper_index.py`, `paper_header.py`, `store_dedupe.py`)
To stop duplicate PDFs and abstract stubs from entering the index across batches:
- **Layer 1 (Pre-Download)**: `PaperIndex` (`data/paper_index.json`, backfilled by `scripts/build_paper_index.py`) checks DOIs, arXiv IDs, and normalized title/first-author matches before downloading or fetching.
- **Layer 2 (Pre-Parse)**: `paper_header.py` extracts title, author surnames, DOI, and arXiv ID from GROBID headers (with a Docling first-pages fallback) before full Docling parsing, dropping duplicate copies (including within the same batch) while keeping seed/uploaded files in `data/raw/` intact.
- **Store Cleanup & Sweep**: `dedupe_sweep.py` writes `data/dedupe_report.json` at the end of runs, and `store_dedupe.py` / `scripts/dedupe_store.py` detect and safely remove redundant PDF/stub chunks from LanceDB.

### 18.3 Reference-Leak Filtering & Cache-Based Repair (`bibliography.py`, `reference_repair.py`)
Unlabelled reference lists that appear inside body sections are filtered during chunking by `shared/bibliography.py` (dropping runs of three or more consecutive citation-marked entries in addition to Docling `reference` items and bibliography headings). Existing papers ingested before that rule are audited and repaired via `shared/reference_repair.py` and `scripts/repair_reference_leak.py`, which re-chunk affected papers directly from their Docling caches without re-running PDF conversion.

### 18.4 Corpus Explorer Multi-Index Metadata Resolution (`ui/corpus_tab.py`)
Because corpus PDFs enter from three distinct channels — reference downloads (`downloaded.json`), seed discoveries/uploads (`seed_papers.json`), and manual/batch drops (`data/pulled_pdfs/` indexed in `paper_index.json`) — keying the Corpus Explorer table solely on bare filenames against `downloaded.json` missed papers keyed by `doi:` / `arxiv:` prefixes or manual ingestions. `build_corpus_explorer_records()` joins `PaperIndex` (`data/paper_index.json`), `downloaded.json`, and `seed_papers.json` across `source_key`, `doi:<id>`, `arxiv:<id>`, normalized paths, and filename stems so titles, publication years, venues, and identifiers populate consistently across the entire corpus.

---

## 19. Index v5 Universal Multimodal Architecture, Multi-User Private-Cloud Runtime & Multi-Domain RAG Metrology

### 19.1 Why Index v5 Replaced Raw Figure Image Vectors (`embeddinggemma-2` → `bge-m3` + 2-Pass Agentic VLM)
Empirical ablation on `physics_papers_v3` exposed two structural limits of Index v3 (`embeddinggemma-2`, 768-d):
1. **Scientific Plot Collapse:** Random unrelated 2D line plots had a mean image-to-image cosine similarity of `0.744` (up to `0.997`), nearly matching the `0.752` mean similarity between a figure and its own caption, while `20,144` `figure_image` rows (`11.3%` of LanceDB) sat completely unused because `EXCLUDED_FROM_EVIDENCE` filtered them out of every active evidence search.
2. **Dense Formula & Long-Window Compression:** Complex derivations, wide Markdown tables, and stitched equation blocks exceeded v3's 4,000-character limit.

**Decision (`CITATION_INDEX_VERSION=5`):** Switch dense text embeddings to `bge-m3` (`1024-d`, `8,192`-token / `8,000`-char window, `EMBED_IMAGES=False`) and replace raw pixel vectors with a **2-Pass Agentic VLM Figure Reader** (`shared/figure_agent.py`):
- Pass 1 analyzes the full figure PNG alongside author captions and citing body sentences; when multi-panel details are dense (`is_sufficient=False`), Pass 2 crops up to `MAX_ZOOM_PANELS = 6` sub-panel bounding boxes (`crop_subpanel_zoom`) and caches SHA-256 analyses in `data/figure_vlm_cache/`.
- **Dual-Provenance Judge Separation (`judgement/evidence.py`, `judgement/judge.py`):** Rather than mixing AI descriptions into author prose (the old v1 bug noted in §4.1), Index v5 keeps `[Author Caption — Figure N]` (`provenance="author_verbatim"`) and `[VLM Visual Readout — Figure N]` (`provenance="figure_vlm"`) strictly separated, attaches up to `JUDGEMENT_MAX_FIGURE_IMAGES = 2` cropped PNGs directly to multimodal `judge()` calls, and badges provenance explicitly on every audit card.

### 19.2 12-Format Universal Extractor, 4-Tier Abstracts, Atomic Math & Bidirectional `linked_seqs`
To generalize beyond born-digital IMRaD physics PDFs without losing scientific precision:
- **Universal Document Ingestion (`shared/universal_extractor.py`, `shared/universal_schema.py`, `shared/tex_corpus.py`):** Magic-byte sniffing ingests `.pdf`, `.png`, `.jpg`, `.jpeg`, `.tiff`, `.tif`, `.docx`, `.html`, `.htm`, `.md`, `.txt`, and `.tex`, mapping arbitrary academic, clinical, legal, or policy headings onto an 8-role `DiscourseRole` taxonomy while `SectionHierarchyTracker` propagates parent `methods`/`results` roles to numbered subsections (`2.1 Patient Cohort` → `methods`).
- **4-Tier Abstract Recovery & Front-Matter Quarantine (`docling_extract.py`):** Page-0 emails, affiliations, and author blocks are quarantined into `doc.front_matter` so Stage-1 summaries are never poisoned, while abstracts are recovered across headed blocks, inline `"Abstract —"` prefixes, Page-0 centered geometric blocks, and cached GROBID TEI `<abstract>` fallbacks.
- **VLM Formula Strips & Atomic Stitching (`shared/formula_vlm.py`):** Packs up to 12 equation crops onto soft-blue-guttered RGB contact-sheet strips (`EQ_01..EQ_12`, avoiding Vertex Gemma 4 grayscale PNG HTTP 400 rejections) and stitches display equations onto surrounding lead-in colons and *"where..."* variable definitions (`Paragraph(..., atomic=True)`).
- **Bidirectional `linked_seqs` (`shared/chunking.py`, `shared/lance_store.py`):** Connects prose chunks and `Figure N` / `Table N` / `Eq. (N)` / `[fnN]` chunks bidirectionally (`85,106` linked rows in `physics_papers_v5`), while `expand_neighbours(window=1)` isolates distinct `figure_id`s so `Figure 1` never bleeds into `Figure 2`.

### 19.3 Multi-Format Auditing, Round-Trip `.tex`/`.docx`/`.bib` Citing & Provenance Forensics
- **Format-Agnostic Auditing & Non-Destructive Authoring:** `audit/manuscript_claims.py` and `shared/bib_parser.py` enable Tab 1 to audit `.tex` (+ `.bib` or `\bibitem`), `.docx` (pure-Python OOXML), `.md`, `.txt`, and Quick-Check pasted prose + references. In Tab 2, `shared/draft_input.py` (`reconstruct_cited_tex`, `reconstruct_cited_docx`) splices Rubric V1.6-gated `\cite{cite_N}` tags back into compilable `_cited.tex` and styled `_cited.docx` manuscripts alongside `_citations.bib`, while Agent 8 resolves pre-existing author `.bib`/`\bibitem` keys against the corpus.
- **Live Retraction Triage, Quantitative Unit Checks & Secondhand Tracing:** `audit/biblio_check.py` runs a `<10s` Phase-1 OpenAlex + Crossref `update-to` catalog/retraction check; `judge.py:build_quantitative_unit_note()` injects a deterministic `[Quantitative Unit Check]` warning whenever shared-unit claim and evidence numbers diverge by ≥ 20% (`number_swap` accuracy `0% → 100%`); and `audit/secondhand.py` resolves outbound citations inside Cited Paper B against Paper B's own bibliography to identify Primary Source Paper C.

### 19.4 Scheduled Multi-User Private-Cloud Runtime (`LLM_BACKEND=vertex` + Local CPU `bge-m3`)
To serve 5-to-50-researcher lab teams without cloud SaaS egress or 24/7 GPU idle burn (`deploy/gcp_cpu_vm.sh`, `deploy/vm-startup.sh`):
- **Split Compute Topology:** A scheduled `e2-highmem-16` CPU VM runs embeddings (`bge-m3`), Docling parsing, GROBID, and LanceDB entirely on an encrypted persistent POSIX disk (`/mnt/disks/data`) while routing chat, synthesis, VLM, and judging calls to project-scoped Vertex AI `google/gemma-4-26b-a4b-it-maas` via auto-refreshed service-account OAuth tokens (`shared/vertex_auth.py`).
- **Stateless 7-Day HMAC Cookie Auth & Fair Two-Lane Queues (`ui/common.py`, `shared/run_jobs.py`):** Researchers sign in with a display name + `APP_PASSWORD` (stored in Google Secret Manager), receiving a 7-day HMAC-SHA256 `marvin_auth` cookie. Jobs hash `f"{owner}:{seed}"` for per-user isolation and dispatch through a fair per-owner round-robin scheduler (`pipeline` lane = 2 concurrent slots on 16-vCPU VMs; `readonly` lane = 5 slots; 3 queued jobs/user/lane) backed by 15s heartbeats, a 30-minute stall watchdog, and automatic crash/timeout resumption.

### 19.5 Five-Surface Multi-Domain RAG Metrology & Cross-Model Faithfulness (`scripts/evaluate_rag.py`)
`scripts/build_rag_eval_cases.py`, `scripts/evaluate_rag.py`, and `research_assistant/eval/rag_metrics.py` establish end-to-end measurement across all five RAG surfaces (**Intra-Doc Passage Retrieval**, **Open-Corpus Discovery**, **Citation Auditor/Judge/Verifier**, **`[P#]` Synthesis**, and **`[S#]` Multi-Turn Chat**) across **AI/LLMs/CS**, **Materials/Chemistry**, and **Quantum/Condensed-Matter Physics** — enforcing NFKC prompt-leakage refusal (`split_held_out`), self-citation exclusion, 1,000-resample 95% bootstrap confidence intervals, `CITATION_METRICS_ENABLED=0` live-telemetry isolation, and **cross-model claim faithfulness auditing** (`gemini-3.5-flash-lite` grading `google/gemma-4-26b-a4b-it-maas` outputs under Rubric V1.6; summary numbers in [SCOPE.md](SCOPE.md)).

