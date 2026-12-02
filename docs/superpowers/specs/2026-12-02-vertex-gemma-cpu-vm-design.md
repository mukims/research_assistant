# Design: Marvin on a scheduled CPU VM with hosted Gemma 4 (Vertex AI)

Date: 2026-12-02. Status: draft for approval (revision 2).
Background and prices: `deploy/CLOUD_COST_PLAN.md`, `deploy/cloud_cost_sheet.xlsx`.

## Intent

Deploy Marvin to Google Cloud as cheaply as possible without a GPU, keeping the
current corpus and its figure-image search. All LLM work (paper summaries, research
chat, synthesis, the citation judge) goes to Google's hosted **Gemma 4 26B A4B** on
Vertex AI. Embeddings stay on **`embeddinggemma-2`** (text and figure images) served
by a CPU-only Ollama on the VM, with **LanceDB Index v3** exactly as today. The
Streamlit app, GROBID, Docling, Ollama (embeddings only) and LanceDB run on one small
CPU VM that is switched on 12:00-22:00. Colleagues open
`https://marvin-the-citebot.duckdns.org` (the owner's existing DuckDNS name) in a
browser, protected by the app password.

Target cost: about $90/month on `e2-highmem-8` (8 vCPU / 64 GB, $0.362/h in
us-central1), about 217 VM hours/month on weekdays. The owner asked for 64 GB and
faster ingest; `e2-standard-16` (16 vCPU / 64 GB, $0.536/h) is about $128/month.

## Goals

- One command provisions the VM, its schedule, HTTPS, secrets and permissions.
- Chat, summaries, synthesis and the judge work through Vertex Gemma 4 26B,
  including runs longer than one hour (the auth token expires hourly).
- Embeddings and retrieval are unchanged: `embeddinggemma-2`, Index v3, figure
  search on. The existing corpus is copied to the VM, not re-embedded.
- The app is reachable at an `https://` address in a browser, behind the existing
  `APP_PASSWORD` gate.
- The VM starts and stops on a fixed weekly schedule with no manual steps.
- LanceDB lives on a persistent disk, never on a Cloud Storage FUSE mount.

## Non-goals

- No GPU; no chat model in Ollama (Ollama serves `embeddinggemma-2` only).
- No Gemini API usage at all (no `GEMINI_API_KEY` needed in this mode).
- No change to the Cloud Run modes in `deploy/gcp_deploy.sh`.
- No Azure or AWS path.
- No Google sign-in / IAP / load balancer (considered and not chosen).

## Anti-goals (would make this a failure even if it works)

- The app reachable from the internet without the password gate, even briefly
  (for example during first boot before the password is set).
- Secrets written into the repo, the image, or VM metadata in clear text.
- A long ingest or audit run silently failing an hour in because the Vertex token
  expired, or the existing "unusable key" cache permanently disabling Vertex after a
  single expired-token 401.
- Chat or judge calls silently falling back to a local Ollama chat model (none is
  installed; the fallback must be off).
- Opening the copied corpus with a different embedder (the index records its
  embedder and must refuse a mismatch, as today).

## Constraints and facts (verified 2026-12-02 unless marked)

- Vertex serves only **Gemma 4 26B A4B** as a serverless API; model name
  `gemma-4-26b-a4b-it-maas`, region **global** only; $0.15 in / $0.60 out per 1M
  tokens (Vertex AI pricing page).
- Vertex's OpenAI-compatible endpoint:
  `https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/endpoints/openapi`.
  Auth is an OAuth access token from Application Default Credentials, valid about
  1 hour, which must be refreshed (Vertex "OpenAI compatibility" and "auth and
  credentials" docs). On the VM, ADC comes from the VM's service account.
- **Not verified:** whether the request `model` field must be
  `google/gemma-4-26b-a4b-it-maas` or `gemma-4-26b-a4b-it-maas`; whether Gemma 4 on
  this endpoint honours `response_format` `json_schema` (the judge and other agents
  pass a Pydantic schema through `llm._openai_chat`). Both are checked first (Step 0).
- `embeddinggemma-2`: 740M parameters, 1.3 GB, 768-d, text and images
  (ollama.com/library/embeddinggemma-2). Measured on the owner's i7-13700 CPU:
  4.6 text chunks/s. A 4-vCPU cloud VM will be slower (not measured).
- Existing corpus: `data/` is about 8.5 GB (PDFs 5.8 GB, figure crops 1.9 GB,
  LanceDB 0.64 GB for 2,281 docs), Index v3 built with `embeddinggemma-2`.
- Current code: `config.py` derives `LLM_BACKEND`, `OPENAI_BASE_URL`,
  `OPENAI_API_KEY`, `EMBED_BACKEND`; `EMBED_IMAGES` is on when
  `EMBED_BACKEND == "ollama"` and the model is `embeddinggemma-2`.
  `llm._cloud_endpoint_and_key()` picks endpoint and key per model;
  `_get_openai_client()` caches one `OpenAI` client per `(base_url, api_key)`;
  `_UNUSABLE_CLOUD_KEYS` remembers keys that failed with 401/402/403; `llm.chat()`
  routes model names starting `gemma` (or containing `:`) to Ollama.
- `docker-compose.yml` runs GROBID + the app (both bound to `127.0.0.1`); Ollama is
  reached via `OLLAMA_HOST`. `docker-compose.gpu.yml` shows the Ollama service shape.
- `ui/common.py::_check_auth()` gates the whole UI on `APP_PASSWORD` (plain string
  compare, no rate limiting).
- `google-auth` is not currently a dependency.
- **Prior art:** an earlier hosted deployment served
  `https://marvin-the-citebot.duckdns.org` from one Compute Engine VM. Its scripts
  were removed in commit `882a3ba` (16 Oct 2026) and are readable with
  `git show 882a3ba^:deploy/<file>`: `config.sh`, `00-prereqs.sh`, `10-vm.sh`,
  `vm-control.sh`, `allow-ip.sh`, `entrypoint.sh`, `deploy/README.md`. Patterns worth
  reusing: data on a separate persistent disk at `/mnt/disks/data`, secrets pulled
  from Secret Manager into an env file at boot, network-tag firewall rule.
  `ARCHITECTURE.md` section 8: SQLite and the memory-mapped vector index corrupt on
  an object-store mount.
- **The old VM is gone** (owner): fresh start, no cut-over or teardown. Default
  zone `europe-west1-b`, where the old deployment ran *(builder's call; e2 prices
  there were not checked and may differ slightly from the us-central1 cost sheet)*.

## Approaches considered

**Where it runs**
1. *Cloud Run CPU:* scales to zero, mostly scripted. Rejected: LanceDB would live
   on a GCS FUSE mount, which Google documents as unsuitable for databases.
2. *CPU VM on a schedule (chosen).*
3. *CPU VM 24x7:* about $111/month. Rejected on cost.

**How people reach it**
1. *SSH/IAP tunnel:* rejected; colleagues should only need a link.
2. *Public HTTPS + app password (chosen):* Caddy with automatic Let's Encrypt,
   static IP, ports 80/443 open, `APP_PASSWORD` gate.
3. *Google sign-in via IAP + load balancer:* rejected for now (cost, setup).

**Embeddings**
1. *Hosted `gemini-embedding-001` (Index v4):* cheapest to run, but text-only (no
   figure search) and needs a full re-embed. Rejected by the owner.
2. *`embeddinggemma-2` on CPU Ollama on the VM (chosen):* keeps Index v3 and figure
   search, reuses the existing corpus as-is, no extra credential; new papers embed
   more slowly on 4 vCPUs.
3. *Self-deployed embedding endpoint on Vertex (GPU):* rejected on cost.

## Decided design

### 1. Vertex LLM backend (code)

- New backend value `LLM_BACKEND=vertex` in `config.py` (also handled in
  `refresh_dotenv()`), with `VERTEX_PROJECT` (falls back to
  `GOOGLE_CLOUD_PROJECT`), `VERTEX_LOCATION` (default `global`), and default model =
  the Gemma 4 26B MaaS id confirmed in Step 0. The base URL is built from project
  and location.
- **Gemma everywhere, including the judge** (owner): in vertex mode every LLM role
  (task/summary model, chat model, judge) defaults to the Gemma MaaS id. Gemini chat
  models are not offered in the UI pickers in this mode. The Gemma MaaS id must not
  be caught by `llm.chat()`'s "names starting `gemma` go to Ollama" heuristic.
- In `llm.py`, the Vertex path gets a fresh access token from `google.auth`
  (cached credentials, refreshed when expired or within about 5 minutes of expiry)
  instead of a static key; a refreshed token must produce a client using the new
  token.
- A 401 from Vertex triggers one forced token refresh and one retry before the error
  is treated as permanent. Vertex must not be added to `_UNUSABLE_CLOUD_KEYS`
  because of an expired token.
- Streaming chat (`chat_stream`) and non-streaming `chat()` both use this path.
- Embeddings are independent of the LLM backend: `CITATION_EMBED_BACKEND=ollama`,
  `CITATION_EMBED_MODEL=embeddinggemma-2`, `CITATION_INDEX_VERSION=3`, so
  `EMBED_IMAGES` stays on. Vertex mode must not change embedding defaults.
- Ollama fallback for chat is disabled (`CITATION_DISABLE_OLLAMA_FALLBACK=1`).
- Add `google-auth` to `requirements.txt` and `pyproject.toml` (pinned like the
  other dependencies).

### 2. VM provisioning script (new `deploy/gcp_cpu_vm.sh`)

Flag style, `--dry-run` and `run_cmd` follow `deploy/gcp_gpu_vm.sh`; the
disk/secret/firewall patterns come from the removed `10-vm.sh`. It creates or
updates, idempotently:
- a dedicated service account with `roles/aiplatform.user`,
  `roles/artifactregistry.reader`, and `roles/secretmanager.secretAccessor` on this
  deployment's secrets only;
- an `e2-highmem-8` VM (8 vCPU / 64 GB; the owner asked for 64 GB;
  `--machine-type` to override, e.g. `e2-standard-16` for 16 vCPU / 64 GB) with a
  separate persistent data disk mounted at `/mnt/disks/data`;
- a `--resize MACHINE_TYPE` action that stops the VM, changes its machine type and
  starts it again (data disk untouched), so a big rebuild can run on, say, 16-32
  vCPUs for a day and then go back to the default;
- a reserved static external IP and a firewall rule opening 80/443 to the VM only
  (by network tag);
- a Compute Engine **instance schedule** (start/stop resource policy) attached to
  the VM, with `--start`, `--stop`, `--days` and `--timezone` flags; defaults:
  start 12:00, stop 22:00, Monday-Friday *(weekdays are the builder's assumption;
  the owner gave hours only)*; timezone required on the command line;
- a startup script that installs Docker if missing, mounts the data disk, pulls
  secrets from Secret Manager, pulls images, makes sure `embeddinggemma-2` is present
  in Ollama, and brings up the stack.

**Code delivery** *(builder's call)*: the app image is built by the existing
`cloudbuild.yaml` into Artifact Registry and pulled by the VM at boot; no repo access
on the VM. Redeploy = rebuild the image, then restart the stack (`--redeploy` flag).
Caddy, GROBID and Ollama use their public images; the `embeddinggemma-2` model is
stored on the data disk so it is pulled once, not on every boot.

**Secrets** *(builder's call)*: `APP_PASSWORD` lives in Secret Manager, is read at
boot by the VM's service account, and reaches the app via a root-only env file. If
it does not exist yet, the script creates it from the environment or else generates
a 24+ character random value and prints it once. The startup script never starts
the app without a non-empty `APP_PASSWORD`. Optional `OPENALEX_API_KEY` /
`S2_API_KEY` secrets are supported by flag, as in `gcp_deploy.sh`. No Gemini key.

**Scheduled stop** *(builder's call)*: the 22:00 stop kills whatever is running.
Accepted: ingest is resumable (manifest + batch commits) and continues on the next
start; an interrupted audit must be re-run. Documented in the README, with how to
widen the schedule or start the VM by hand for long runs.

### 3. Containers and HTTPS (compose overlay `docker-compose.vm.yml`)

- Services: Caddy (80/443) proxying to the app on 8501 (WebSockets included);
  the app; GROBID; Ollama on CPU serving `embeddinggemma-2` only. Only Caddy
  publishes ports to the host; the others stay on the compose network.
- Hostname: `--domain` flag, default `marvin-the-citebot.duckdns.org`. With a
  reserved static IP the DuckDNS record is pointed at it once (the script prints the
  IP and the one-line DuckDNS update; the owner supplies the DuckDNS token at run
  time; it is never stored). No dynamic-DNS updater on the VM.
- Caddy's certificate storage and Ollama's model store live on the data disk.
- App env for this mode: `LLM_BACKEND=vertex`, `VERTEX_PROJECT=<project>`,
  `CITATION_EMBED_BACKEND=ollama`, `CITATION_EMBED_MODEL=embeddinggemma-2`,
  `CITATION_INDEX_VERSION=3`, `OLLAMA_HOST=http://ollama:11434`,
  `CITATION_DISABLE_OLLAMA_FALLBACK=1`, `CITATION_DATA_DIR` on the data disk.
- Memory budget on 64 GB (estimate): Ollama + `embeddinggemma-2` about 2-3 GB,
  GROBID 3 GB, app about 4 GB plus Docling peaks, OS about 1 GB, leaving roughly
  50 GB for larger Docling batches and parallel ingest workers.
- **Docling on the VM** (owner): `CITATION_DOCLING_NUM_THREADS=6` on the 8-vCPU
  default, leaving 2 vCPUs for GROBID, Ollama and the app. This is a VM setting
  only; the local default of 2 is unchanged. Batch size stays at 1: the measured run
  with 12 threads and batch 4 was slower than 6 threads and batch 1 (see below).
- **Measured on the owner's i7-13700 (2026-12-02, 10 digital PDFs, 167 pages, no
  OCR, no cache; Docling conversion only):** 2 threads/batch 1: 23.0 s/paper;
  6 threads/batch 1: 14.9 s/paper (1.54x); 12 threads/batch 4: 19.8 s/paper;
  3 papers in parallel x 4 threads: 14.9 s/paper effective. Peak memory 2.7 GB per
  process (about 6 GB for 3 in parallel). Docling stops getting faster at about 6
  threads, and memory is not its limit. The owner's ingest log shows 64 s/paper for
  the whole extraction stage, so about 40 s/paper is spent outside Docling's
  conversion (figure crops embedded one request at a time, GROBID, dedupe; not yet
  measured). That is the larger target for speeding up ingest.
- **CPU sharing:** ingest runs in stages (`ingest_pdfs`: process -> upsert ->
  summaries). Within a paper, Docling converts, then figure crops are embedded by
  Ollama, one after the other; text chunks are embedded after parsing; summaries go
  to Vertex (no local CPU). With one ingest worker, Docling and Ollama therefore take
  turns rather than compete, and the 6-thread setting is a ceiling, not a
  reservation. Overlap happens only with several ingest workers (keep workers x
  Docling threads <= vCPUs) or when someone chats during ingest (one short query
  embedding).
- **Tune threads on the VM after deploy:** `e2-highmem-8`'s 8 vCPUs are 4
  physical cores with hyperthreading, while the 6-thread optimum was measured on a
  desktop with 8 performance cores. Post-deploy step: run the same Docling speed
  test on the VM at 2, 4 and 6 threads and set `CITATION_DOCLING_NUM_THREADS` to the
  fastest (owner's 6 is the starting value). The benchmark script is small and is
  added to `scripts/` as part of the build.
- **Use the cores after a resize:** when the VM has more than 8 vCPUs, extra cores
  go to more ingest workers (`agent3_ingestor --workers`) rather than more threads
  per document, since threads give diminishing returns past the physical core count
  (a cloud vCPU is half a physical core). Ollama's `OLLAMA_NUM_PARALLEL` is raised to
  match the worker count. Exact values are the builder's call. Figure crops are currently embedded
  one request at a time; sending them concurrently is in scope only if it is a
  small change *(builder's call)*. Expected gain from 4 to 8 vCPUs is about
  1.5-1.8x for embedding and Docling (estimate, not measured; GROBID, fetching
  and disk writes do not scale with cores).

### 4. Getting the corpus onto the VM

Copy the existing `data/` (about 8.5 GB, Index v3, `embeddinggemma-2`) from the
owner's workstation to the VM's data disk; no re-embedding and no API fees. Large
future rebuilds are done on the workstation and copied the same way; small ingests
run on the VM.

### 5. Tests and docs

- Unit tests (mocked `google.auth`, no network): vertex config derivation, base URL,
  token refresh near expiry, one retry on 401, no permanent blacklisting, streaming
  path, Gemma MaaS id not routed to Ollama, embedding settings unaffected by vertex
  mode (`EMBED_IMAGES` still on).
- Dry-run tests for `gcp_cpu_vm.sh` in the style of `tests/test_gcp_deploy.py`
  (flags, schedule defaults 12:00-22:00, default machine `e2-highmem-8`, Docling
  threads 6 on the VM, `--resize`
  stops/changes/starts in that order, password generated when missing, app never
  started without it, firewall and IP commands).
- `deploy/README.md` section: provision, point DuckDNS, copy the corpus, open the
  link, change the schedule, redeploy, stop costs.

## Step 0 (before building the rest): live check against Vertex

With the owner's project and `gcloud auth application-default login`, send one plain
request and one `json_schema` request to Gemma 4 26B through the OpenAI client.
Confirms the exact model id, structured-output support and typical latency. If
`json_schema` is not honoured, the Vertex path falls back to `json_object` plus the
existing prompt-level JSON parsing. If the endpoint or model id does not work at
all, or neither structured-output route parses reliably, building stops and the
owner is told before anything else is written. `evaluate_judge.py` is run once on
Gemma and the scores are reported; they do not gate go-live (owner accepts Gemma
for the judge).

**Recorded live check (2026-12-02, `scripts/vertex_smoke.py --project researchassistant-508111`, location `global`):**
- **Confirmed model id:** `google/gemma-4-26b-a4b-it-maas` (unprefixed `gemma-4-26b-a4b-it-maas` returns HTTP 400: `Malformed publisher model ... expected '<publisher>/<model>'`).
- **Structured output:** Both `json_schema` (`0.450 s`, `{"verdict": "Supports"}`) and `json_object` (`2.346 s`, `{"verdict": "Supports"}`) succeeded cleanly (`ok: true`). No `json_object` downgrade is needed.
- **Latency:** `plain` `2.888 s`, `json_schema` `0.450 s`, `json_object` `2.346 s` (median **`2.346 s`**).

## Left to the builder

- Exact names of new config variables beyond those above, file layout of the token
  helper, and how the client cache is keyed.
- Base image for the VM (a current Debian or Ubuntu LTS) and the Docker install
  method.
- Data disk size (start about 50 GB balanced PD) and whether to add a snapshot
  schedule (recommended, small cost).

## Risks

- Public exposure: the password gate has no rate limiting; the generated password is
  long and random for that reason.
- CPU embedding is slow for bulk work even on 8 vCPUs: for a large rebuild, use
  `--resize` to a bigger machine for the run, or rebuild on the workstation and copy.
- DuckDNS is a free third-party DNS service; an outage makes the name unreachable
  (the IP still works) and can delay certificate renewal.
- Instance schedules need the Compute Engine service agent to hold permission to
  start/stop the VM (not verified; the script should grant or report it).
- Gemma 4 26B is a different model from the Gemini the judge was tuned on; judge
  accuracy may drop (accepted by the owner; scores reported, not gated).
- Vertex quotas on the global endpoint were not checked.

## Go-live (recorded 2026-12-02)

- **Project / VM:** `researchassistant-508111`, `marvin-cpu` (`e2-highmem-8`, 8 vCPU AMD EPYC 7B12 / 62 GiB RAM, Debian 12 Bookworm) in `europe-west1-b`.
- **Static IP & HTTPS URL:** `34.77.3.61` (`marvin-cpu-ip`), served at `https://34.77.3.61.sslip.io` via Caddy 2 with Let's Encrypt TLS (`CN=YE1`, HTTP/2 + HTTP/3 `200 OK`, Streamlit `/_stcore/health` = `ok`, `APP_PASSWORD` gate active from Secret Manager `marvin-app-password`).
- **Schedule:** `marvin-cpu-schedule` (`0 12 * * MON-FRI` start, `0 22 * * MON-FRI` stop, `Europe/London`).
- **Storage:** 80 GB `pd-balanced` boot disk (`/dev/sda1`, holds Docker/containerd images for `marvin`, `grobid:0.8.1`, `ollama/ollama`, `caddy:2`) + 50 GB `pd-balanced` data disk (`/mnt/disks/data`: 8.5 GB corpus + 1.2 GB `embeddinggemma-2`, 40 GB free).
- **Corpus & live end-to-end checks inside `marvin-app`:**
  - `physics_papers_v3`: `168,873` chunks; `physics_summaries_v3` & `ingested_v3.json`: `2,281` papers.
  - `embeddinggemma-2` digest `f4981a15b998` matches stored corpus `embedder_build` `f4981a15b998` (`768`-d, `embed_images=True`).
  - Live `llm.chat` via GCE service account `marvin-cpu-sa` -> Vertex `google/gemma-4-26b-a4b-it-maas`: `ok`.
  - All blocking preflight checks (`Model backend`, `Embedding model`, `Vector store`, `Data folder`, `GROBID`) report `ok: true`.
