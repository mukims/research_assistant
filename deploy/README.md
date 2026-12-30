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
  local embeddings default to `embeddinggemma-2` on Index v3, or `bge-m3` when
  `CITATION_INDEX_VERSION=5` is set).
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

## Google Cloud Deployment (NVIDIA L4 GPU + Ollama Gemma 4, or Hosted Gemini)

Marvin supports two Google Cloud GPU architectures for **Ollama + Gemma 4** (zero external LLM API keys, full multimodal Index v3 with `embeddinggemma-2` so your local `data/` corpus works directly without re-indexing), plus an optional CPU-only Gemini API mode:

### Option A: Cloud Run GPU (Serverless NVIDIA L4 — Scales to \$0 When Idle)

`deploy/gcp_deploy.sh` defaults to `--backend ollama-gpu`, deploying a single Cloud Run Gen2 GPU service with:

- **NVIDIA L4 GPU sidecar (`ollama`):** Built from `deploy/Dockerfile.ollama` (`cloudbuild.ollama.yaml`) with `gemma4:e2b` (or any `--ollama-model`) and `embeddinggemma-2` **pre-baked** into Artifact Registry so Cloud Run image streaming boots the GPU server in seconds with zero cold-start downloads (`OLLAMA_KEEP_ALIVE=-1`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_MAX_LOADED_MODELS=2`, `4` vCPU, `16Gi` RAM, `nvidia.com/gpu: 1`).
- **Persistent Corpus (GCS FUSE):** Mounts a Cloud Storage bucket at `/data` (`CITATION_DATA_DIR=/data`, `--max-instances=1` for single-writer safety on LanceDB and JSON manifests). Sync an existing local corpus with `gcloud storage rsync -r data/ gs://YOUR_BUCKET/`.
- **Optional GROBID Sidecar:** Includes `grobid/grobid:0.8.1` on `127.0.0.1:8070`, or pass `--no-grobid` for faster cold starts using regex fallback.
- **IAM-Protected by Default:** Keeps the URL private unless `--allow-unauthenticated` is passed; optional `APP_PASSWORD`, `OPENALEX_API_KEY`, and `S2_API_KEY` bind from Secret Manager.

```bash
gcloud auth login
gcloud config set project YOUR_PROJECT_ID

# 1. Preview all commands and the rendered GPU Cloud Run YAML (no resources touched)
deploy/gcp_deploy.sh --project YOUR_PROJECT_ID --region us-central1 --dry-run --print-yaml

# 2. Deploy Cloud Run with NVIDIA L4 GPU + Ollama (gemma4:e2b + embeddinggemma-2) + GROBID
deploy/gcp_deploy.sh --project YOUR_PROJECT_ID \
  --region us-central1 \
  --unpaywall-email you@university.edu

# 3. Fast code-only redeploys later (reuses the pre-baked Ollama image)
deploy/gcp_deploy.sh --project YOUR_PROJECT_ID --region us-central1 --skip-ollama-build

# 4. Access the IAM-protected UI locally
gcloud run services proxy marvin --region=us-central1 --project=YOUR_PROJECT_ID
```

> **Supported Cloud Run L4 GPU regions:** `us-central1`, `us-east4`, `europe-west1`, `europe-west4`, `asia-southeast1`. To run a larger Gemma 4 variant in the 24 GB L4 VRAM, pass `--ollama-model <tag>`.

### Option B: Compute Engine NVIDIA L4 GPU VM (`g2-standard-4`, Local SSD)

Prefer a dedicated GPU VM for fast local SSD LanceDB performance, uninterrupted overnight corpus rebuilds, or Spot VM discounts? Use `deploy/gcp_gpu_vm.sh` + `docker-compose.gpu.yml`:

```bash
# Preview VM creation command (add --spot for Spot GPU pricing)
deploy/gcp_gpu_vm.sh --project YOUR_PROJECT_ID --zone us-central1-a --dry-run

# Provision g2-standard-4 (1x NVIDIA L4, 150 GB SSD, Deep Learning Ubuntu image)
deploy/gcp_gpu_vm.sh --project YOUR_PROJECT_ID --zone us-central1-a
```

Then SSH in with local port forwarding (`-L 8501:127.0.0.1:8501`), start `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d`, and run `ollama pull gemma4:e2b` + `ollama pull embeddinggemma-2` inside the `marvin-ollama` container.

### Option C: CPU-Only Cloud Run (Remote GPU Ollama or Hosted Gemini API)

```bash
# Point CPU Cloud Run at an external GPU Ollama endpoint
deploy/gcp_deploy.sh --project YOUR_PROJECT_ID \
  --backend ollama-remote \
  --ollama-url https://your-ollama-gpu-host

# Or run CPU-only with Gemini API + gemini-embedding-001 (Index v4, Secret Manager)
printf '%s' "$GEMINI_API_KEY" | gcloud secrets create marvin-gemini-api-key \
  --data-file=- --replication-policy=automatic --project=YOUR_PROJECT_ID
deploy/gcp_deploy.sh --project YOUR_PROJECT_ID --backend gemini
```

### CPU VM + Vertex Gemma (Scheduled `e2-highmem-16` + Local `bge-m3` Index v5)

Runs Marvin on a single scheduled CPU VM (`e2-highmem-16`, 16 vCPU / 128 GB RAM in `europe-west1-b` by default) with:
- **LLM backend (`LLM_BACKEND=vertex`):** All chat, paper summaries, synthesis, VLM figure/formula enrichment, and citation judgements run on Vertex AI **Gemma 4 26B A4B MaaS** (`google/gemma-4-26b-a4b-it-maas`) using the VM service account's auto-refreshed OAuth token (no `GEMINI_API_KEY`).
- **Embeddings (`bge-m3` on CPU Ollama, Index v5):** `vm-startup.sh` configures `CITATION_INDEX_VERSION=5`, `CITATION_EMBED_MODEL=bge-m3` (`1024-d`, 8,192-token window), `CITATION_FIGURE_VLM_ENABLED=1`, and `CITATION_DOCLING_FORMULA_ENGINE=vlm` on a dedicated persistent balanced disk (`/mnt/disks/data`), pulling `bge-m3` once on first boot (`ollama pull bge-m3`).
- **5-User Multi-Lane Concurrency & 7-Day Cookie Auth:** `vm-startup.sh` auto-scales by vCPU count — on 16+ vCPUs (`e2-highmem-16`) it configures `CITATION_DOCLING_NUM_THREADS=3`, `CITATION_INGEST_WORKERS=2`, `CITATION_MAX_CONCURRENT_PIPELINES=2`, `CITATION_MAX_CONCURRENT_READONLY_JOBS=5`, `CITATION_MAX_QUEUED_JOBS_PER_USER=3`, `CITATION_VERIFY_CONCURRENCY=3`, `CITATION_EMBED_CONCURRENCY=4`, `CITATION_EMBED_NUM_THREADS=3`, and `OLLAMA_NUM_PARALLEL=4` (and on 8–15 vCPUs: `CITATION_DOCLING_NUM_THREADS=4`, `CITATION_INGEST_WORKERS=1`, `CITATION_MAX_CONCURRENT_PIPELINES=1`, `CITATION_MAX_CONCURRENT_READONLY_JOBS=5`, `CITATION_MAX_QUEUED_JOBS_PER_USER=3`, `OLLAMA_NUM_PARALLEL=4`). Researchers sign in with their name + `APP_PASSWORD` (persisted across refreshes via a 7-day HMAC-SHA256 `marvin_auth` cookie) with per-owner job isolation and a 30-minute stage watchdog + auto-resume.
- **HTTPS + Password Gate:** Only Caddy publishes ports `80`/`443` (automatic Let's Encrypt TLS); `vm-startup.sh` fetches `APP_PASSWORD` from Secret Manager into a `0600` root-only env file, prunes superseded Docker images on redeploy, and refuses to start the stack if the secret is missing or empty.

#### 1. Prerequisites
- `gcloud` CLI signed in (`gcloud auth login`) and `openssl` installed locally.
- Billing enabled on your GCP project.
- An existing DuckDNS subdomain (default `marvin-the-citebot.duckdns.org`).

#### 2. Provision Everything in One Command
```bash
# Preview every gcloud command without creating resources
deploy/gcp_cpu_vm.sh --project YOUR_PROJECT_ID --timezone Europe/London --dry-run

# Provision SA, Secret Manager password, Artifact Registry + Cloud Build image,
# static IP, firewall, 50 GB data disk, Mon-Fri 12:00-22:00 schedule, and VM:
deploy/gcp_cpu_vm.sh --project YOUR_PROJECT_ID --timezone Europe/London
```
If `marvin-app-password` does not yet exist in Secret Manager, the script generates a random 24+ character password, stores it via stdin (`--data-file=-`), and prints it **once**. Re-running `deploy/gcp_cpu_vm.sh` is idempotent and reuses existing resources without regenerating the password.

#### 3. Point DuckDNS at the Reserved Static IP
Run the one-liner printed by `gcp_cpu_vm.sh` (supplying your DuckDNS token locally; it is never written to the repo, disk, or VM metadata):
```bash
curl -fsS "https://www.duckdns.org/update?domains=marvin-the-citebot&token=<YOUR_TOKEN>&ip=<STATIC_IP>"
dig +short marvin-the-citebot.duckdns.org
```

#### 4. Copy Your Existing Corpus
```bash
gcloud compute scp --recurse data/ marvin-cpu:/mnt/disks/data/marvin/ \
  --zone europe-west1-b --project YOUR_PROJECT_ID
gcloud compute ssh marvin-cpu --zone europe-west1-b --project YOUR_PROJECT_ID \
  --command="sudo chown -R root:root /mnt/disks/data/marvin"
```
*(If your local corpus only has Index v3 tables, build Index v5 on the VM with `scripts/rebuild_corpus_v5.py` — see below.)*

#### 5. Redeploy Code, Resize for Bulk Ingest, or Adjust the Schedule
- **Redeploy after code changes** (builds `:latest` in Cloud Build, refreshes VM metadata including optional `--unpaywall-email you@university.edu`, and restarts the compose stack over non-interactive SSH):
  ```bash
  deploy/gcp_cpu_vm.sh --project YOUR_PROJECT_ID --unpaywall-email you@university.edu --redeploy
  ```
- **Temporarily resize for faster CPU ingestion** (stops the VM, switches machine type, and starts it; `vm-startup.sh` automatically scales `CITATION_DOCLING_NUM_THREADS`, `CITATION_INGEST_WORKERS`, `CITATION_MAX_CONCURRENT_PIPELINES`, and `OLLAMA_NUM_PARALLEL` from `nproc` while keeping the persistent data disk intact):
  ```bash
  deploy/gcp_cpu_vm.sh --project YOUR_PROJECT_ID --resize e2-standard-32
  # Switch back when finished:
  deploy/gcp_cpu_vm.sh --project YOUR_PROJECT_ID --resize e2-highmem-16
  ```
- **Change the start/stop schedule** (replace the resource policy on `marvin-cpu`):
  ```bash
  gcloud compute instances remove-resource-policies marvin-cpu \
    --resource-policies=marvin-cpu-schedule --zone=europe-west1-b --project=YOUR_PROJECT_ID
  gcloud compute resource-policies delete marvin-cpu-schedule \
    --region=europe-west1 --project=YOUR_PROJECT_ID
  deploy/gcp_cpu_vm.sh --project YOUR_PROJECT_ID --timezone Europe/London \
    --start 09:00 --stop 23:00 --days MON-SAT
  ```
- **What happens at the 22:00 scheduled stop:** GCE sends ACPI shutdown and terminates running containers. Batch PDF ingestion (`ingested_v5.json` / `ingested_v3.json` + LanceDB batch commits) and timed-out/interrupted background pipeline jobs (`CITATION_AUTO_RESUME_TIMED_OUT=1`) reconcile on the next startup and resume from their last persisted checkpoint.
- **Stopping costs completely:**
  - Pause compute billing immediately while keeping your corpus and IP (~few USD/month for disk + static IP):
    `gcloud compute instances stop marvin-cpu --zone=europe-west1-b --project=YOUR_PROJECT_ID` (and detach `marvin-cpu-schedule` if pausing across weekdays).
  - Tear down all billable resources: delete instance `marvin-cpu`, disk `marvin-cpu-data` (after backing up `data/`), static address `marvin-cpu-ip`, and schedule `marvin-cpu-schedule`.

## Rebuilding or Refreshing LanceDB Corpora (Index v5 & Index v3)

> **Note:** Production Index v5 (`CITATION_INDEX_VERSION=5`) embeds chunks with `ollama pull bge-m3` (`1024-d`, 8,192-token window) via the Universal Extractor, 4-tier abstract recovery, bidirectional `linked_seqs`, and 2-pass VLM figure readouts (`scripts/rebuild_corpus_v5.py` and `scripts/backfill_v5_corpus_hygiene.py`). Unconfigured local checkouts default to Index v3 (`CITATION_INDEX_VERSION=3`, `ollama pull embeddinggemma-2`, `scripts/rebuild_corpus_docling.py`). `deploy/migrate_setup.sh` remains available as a local Index v3 setup helper (Python 3.10–3.12 virtualenv, `ollama pull embeddinggemma-2`, and Docker GROBID startup; pass `--check-only` to inspect without modifying anything).

To build or backfill **Index v5** (`physics_papers_v5` + `physics_summaries_v5`):

```bash
# Build Index v5 from cached Docling parses / on-disk PDFs using bge-m3
CITATION_INDEX_VERSION=5 CITATION_EMBED_MODEL=bge-m3 python scripts/rebuild_corpus_v5.py

# Optional: backfill section-hierarchy inheritance & cached VLM figure readouts in place (preserving embeddings)
CITATION_INDEX_VERSION=5 python scripts/backfill_v5_corpus_hygiene.py
```

To rebuild or refresh **Index v3** (`physics_papers_v3` + `physics_summaries_v3`, `embeddinggemma-2`):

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
