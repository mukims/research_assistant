# Running Marvin

## On this machine (Native Loopback)

```bash
deploy/local.sh up              # start GROBID if it is not answering, then the app (or: make up)
deploy/local.sh up --no-grobid  # app only (see "low memory" below)
deploy/local.sh status          # check app, LanceDB store, GROBID, and Ollama (or: make status)
deploy/local.sh down            # stop the GROBID container (or: make down)
```

* **This machine only.** The app listens on `127.0.0.1`. Streamlit's own default
  is every network interface, which is what a bare `streamlit run app.py` gives you
  without `--server.address=127.0.0.1`.
* **Interpreter preflight.** Before starting, `local.sh` verifies that the chosen
  `PYTHON` interpreter can import `lancedb` and `docling`, refusing early with a
  clear message rather than crashing mid-ingest.
* **GROBID** is started under the container name and image the app's own
  Start/Stop buttons use (`GROBID_CONTAINER_NAME`, default `grobid`;
  `GROBID_DOCKER_IMAGE`, default `grobid/grobid:0.8.1`), so the two never fight.
  An existing container of that name is started, not recreated, whatever image it
  was built from. A `GROBID_SERVER` that is not on this machine is left alone.
  Published on `127.0.0.1:8070` only.
* **Nothing else is touched.** No other container is started, stopped or removed.
* **Degrades, does not block.** No Docker, a container that dies on start, or a
  GROBID that never answers: the app still starts, and the warning says what is
  lost (reference lists fall back to regex extraction: no DOIs, no authors,
  fewer downloads).
* **Ollama** is checked, not managed. It is reported as up with its model count,
  or as not reachable, which is fine if you use a hosted chat backend (note that
  index v3 embeddings still default to `embeddinggemma-2` via Ollama).
* **Live `.env` reload.** Credential and contact updates written to `.env` or
  `data/.env` (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `UNPAYWALL_EMAIL`,
  `OPENALEX_API_KEY`, `S2_API_KEY`) are picked up automatically on subsequent UI
  interactions via `config.refresh_dotenv()` without restarting the server.
* **Settings:** `PYTHON` (the interpreter that has the requirements; default
  `python3`), `PORT` (default `8501`), `GROBID_SERVER`, `GROBID_WAIT` (seconds to
  wait for GROBID, default `120`).
* **Low memory:** GROBID is a Java server. If Docker's memory limit is too small
  the kernel kills it, and `docker ps -a` shows `Exited (137)`. Raise Docker
  Desktop's memory limit (≥ 4 GB), or use `--no-grobid`.

`tests/test_deploy_scripts.py` runs `local.sh` under bash against stubbed `docker`,
`curl` and Python; nothing real is started or removed.

## Containerized Stack (Docker Compose)

To run both Marvin and GROBID in containers bound strictly to `127.0.0.1` while mounting `./data` and `./workspace_runs` from the host (and reaching host Ollama via `host.docker.internal:11434`):

```bash
make docker-up      # docker compose up --build -d  (app on 127.0.0.1:8501, GROBID on 127.0.0.1:8070)
make docker-down    # docker compose down
```

Source tarballs and Python wheels can be built into `dist/` with `make dist`.

## Rebuilding or Refreshing Index v3 (Docling & LanceDB)

> **Note:** Index v3 runs natively on **LanceDB** + **Docling** (`PyPdfiumDocumentBackend` with bounded batch/queue memory) via `scripts/rebuild_corpus_docling.py`. `deploy/migrate_setup.sh` remains available as a machine setup helper (Python 3.10–3.12 virtualenv, `ollama pull embeddinggemma-2`, and Docker GROBID startup; pass `--check-only` to inspect without modifying anything).

To rebuild or refresh the corpus into LanceDB with multi-modal Docling extraction, clean figure crops, and zero-day MVCC table compaction:

```bash
# Optional dry run to check candidate counts and OCR preflight
python scripts/rebuild_corpus_docling.py --dry-run

# Run full extraction and ingestion into LanceDB (pass --no-ocr to skip OCR on scans)
python scripts/rebuild_corpus_docling.py --batch-size 10 --no-ocr
```

- **Resumes automatically**: Uses `data/ingested_v3.json` to skip already-ingested papers.
- **Deduplication**: Reconciles files against `data/paper_index.json` and `data/corpus_dedupe.json`, ignoring quarantined and alias duplicates.
- **Compaction**: Executes zero-day table compaction (`cleanup_older_than=timedelta(seconds=0)`) periodically and upon completion, keeping LanceDB disk usage compact.
- **Tantivy FTS**: Preserves full-text search indexes on `text` and `citation_source` across ingest batches and refreshes them upon completion.
- **Same model build everywhere**: `embeddinggemma-2` embeddings are recorded in table metadata and verified by `db.check_embedder()`; do not override `CITATION_EMBED_MODEL` in `.env` or `data/.env` when opening an existing v3 store.
