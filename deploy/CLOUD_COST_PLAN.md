# Marvin cloud deployment: Azure vs Google Cloud, and is a dedicated GPU worth it?

Researched 2026-12-02. All prices USD, US region class (GCP `us-central1`, Azure `eastus`) unless stated. Every number carries its source; "not verified" means no primary source was found. Cost-model formulas are in [Scenario cost model](#scenario-cost-model) so you can re-run with your own inputs.

> **Implementation Update (mid-December 2026):** Following this cost analysis, the recommended scheduled GCE CPU VM path was implemented and deployed via [`deploy/gcp_cpu_vm.sh`](gcp_cpu_vm.sh) + [`deploy/vm-startup.sh`](vm-startup.sh) (`e2-highmem-16` on a weekday start/stop schedule, Vertex AI `google/gemma-4-26b-a4b-it-maas` for inference, and local CPU Ollama `bge-m3` on LanceDB Index v5 behind Caddy HTTPS). See [`deploy/README.md`](README.md) for current provisioning instructions; the `2026-12-02` pricing models below are preserved as historical decision records.

## TL;DR verdict

- **Do not buy a dedicated (24x7) GPU.** For the usage in scenarios A/B a hosted API on a CPU-only host costs about **$4 / $38-62 per month**; the cheapest GPU setups cost **$23-180 per month** (scheduled VMs; serverless GPU up to $290) and **$150-650 per month** (always-on). The scenario-B workload is about 16M tokens/month; a scheduled GPU only beats the Gemini API above roughly **230-360M tokens/month** (about 15-23x more).
- **GCP wins** (all three scenarios) for this repo: same-vendor Gemini (Azure offers no Gemini), existing scaffolding (`deploy/gcp_deploy.sh`, `deploy/gcp_gpu_vm.sh`), and near-identical CPU-host prices. **Azure wins only on raw T4 GPU-hours** ($0.526/h on-demand vs $0.854/h for GCP L4 `g2-standard-8`; spot $0.18/h) and would need new deploy scripts.
- **GPU speedup is modest:** 1.7-3.0x end-to-end ingest (central 2.2x) because the dominant stage (Docling extraction, figure crops, OCR, GROBID, dedupe) is CPU/IO-bound. A hosted API removes the same summary+embedding time (about 43% of ingest) with no GPU (1.7x).
- **Biggest hidden cost is not money:** `--backend gemini` switches to Index v4 (text-only `gemini-embedding-001`, no figure-image search) and needs a full corpus re-embed (about $15-35 in API fees for 2.3k-5k papers). Keeping Index v3 (`embeddinggemma-2`, figure images) means either a GPU/Ollama host or a CPU Ollama embedding sidecar (not scaffolded).
- **CPU-only Ollama is a live option, pending a cloud test:** a 4-thread cap on the owner's desktop still decoded `gemma4:e2b` at about 22 tok/s (decode is memory-bound), so a scheduled CPU VM could keep Index v3 with no GPU and no API fees. Verify on the real VM shape first (see [GPU-or-not analysis](#gpu-or-not-analysis)).
- **Do not run LanceDB on GCS FUSE long-term:** Google documents FUSE as unsuitable for databases and without file locking. A VM with a persistent disk is the safe stateful host on either cloud.

| Scenario | Recommended | Cloud | GPU? | Est. $/month |
|---|---|---|---|---|
| A demo, 20 h | `gcp_deploy.sh --backend gemini` (Cloud Run CPU) | GCP | No | about 4 |
| B team, 180 h, 75 papers | Same; (cheaper but unscaffolded: scheduled `e2-standard-4` VM about 38) | GCP | No | 38-62 |
| C 1k/5k bulk + daily use | Bulk on owner's workstation or spot CPU/GPU box; serve as B | GCP | Optional for bulk only | 47-133 (CPU+API); 130-180 (scheduled spot GPU) |
| If privacy/Index v3 forces local LLM | `gcp_gpu_vm.sh` on a start/stop schedule | GCP (Azure T4 if you accept writing `az` scripts: about 50% cheaper/h) | Yes, scheduled | 117-179 (GCP L4); 52-114 (Azure T4) |

## Workload assumptions

### What the repo actually runs (read from the files)

| Component | Where | Notes |
|---|---|---|
| Streamlit UI | `app.py`, container port 8080 on Cloud Run | `containerConcurrency: 20`, `sessionAffinity`, `maxScale: 1`, `timeoutSeconds: 3600` (`deploy/cloudrun-service.yaml`). An open tab is an open WebSocket request, so request-based Cloud Run bills the whole time a tab is open. |
| GROBID | sidecar `grobid/grobid:0.8.1`, 1 vCPU / 3 GiB (`gcp_deploy.sh`) | Java; reference extraction; falls back to regex if absent. CPU-only. |
| Docling PDF extraction | `shared/docling_extract.py` | `PyPdfiumDocumentBackend`, `DOCLING_BATCH_SIZE=1`, `DOCLING_NUM_THREADS=2`, `layout/table/ocr batch = 1`, queue 4 (memory-bounded defaults in `config.py`); OCR is EasyOCR (or `vlm`). `AcceleratorOptions` only sets `num_threads` (device = Docling default). |
| Ollama (`gemma4:e2b`) | chat, summaries, judge | `num_ctx` 8192 (chat/task, deploy default), 12288 (judge), 8192 (synthesis/transfer). `OLLAMA_NUM_PARALLEL=2`, `KEEP_ALIVE=-1`, flash-attention on. |
| `embeddinggemma-2` via Ollama | text chunks and every figure crop | 740M params (270M text + 170M vision + 300M audio), 1.3 GB, 768-d (https://ollama.com/library/embeddinggemma-2, retrieved 2026-12-02). Figures embedded one HTTP call at a time (`ingest_v2.py` -> `embed_image`). |
| LanceDB + Tantivy FTS | `data/lancedb` (644 MB for 2,281 docs; 168,873 chunk rows) | Single writer; `data/ingested_v3.json`, `paper_index.json` read-modify-write; `flock` on `data/ingest.lock` (degrades gracefully if unsupported, `ingestion.py:31`). |
| Persisted state | local corpus: `data/` 8.5 GB (PDFs 5.8 GB, figure crops 1.9 GB / 19,214 files, LanceDB 0.64 GB, Docling cache 93 MB / only 109 files) | Docling cache is far from complete, so a rebuild re-converts most PDFs. |

**Existing GCP modes** (`deploy/gcp_deploy.sh`, `docker-compose.gpu.yml`, `deploy/gcp_gpu_vm.sh`):

- `--backend ollama-gpu` (default): one Cloud Run Gen2 instance holding Marvin (2 vCPU/4 GiB) + GROBID (1/3) + Ollama sidecar (4 vCPU/16 GiB + `nvidia.com/gpu: 1`) = 7 vCPU / 23 GiB / 1 L4, min 0 / max 1, GCS FUSE at `/data`. Models pre-baked into the image (`cloudbuild.ollama.yaml`).
- `--backend ollama-remote --ollama-url ...`: CPU Cloud Run to an external Ollama.
- `--backend gemini`: CPU Cloud Run, `LLM_BACKEND=openai`, `CITATION_EMBED_MODEL=gemini-embedding-001`, **`CITATION_INDEX_VERSION=4`**.
- `deploy/gcp_gpu_vm.sh`: `g2-standard-4` (default) + 1x L4, 150 GB `pd-ssd`, `--spot` -> `--provisioning-model=SPOT --instance-termination-action=STOP`; Marvin/Ollama/GROBID via `docker compose -f docker-compose.yml -f docker-compose.gpu.yml`; only the `ollama` container gets the GPU.
- Not scaffolded: a CPU-only VM, any schedule/auto-stop, any Azure path, a v3-compatible hosted-LLM mode (Gemini chat + CPU `embeddinggemma-2`; `config.py` lines 160-166 suggest it works when `GEMINI_API_KEY` is set and `OLLAMA_HOST` points at an Ollama, untested).

### Where LLM calls happen and approximate tokens

| Call | Frequency | Tokens in / out (assumption, from prompts/config) |
|---|---|---|
| Paper summary (`prompts.DOCUMENT_SUMMARY`, `SUMMARY_MAX_CHARS=8000`) | 1 per ingested paper | 2,100 in (measured 2,039 for 8,000 chars) / 250 out (120-180 words); 400 out used for hosted models to allow for thinking tokens |
| Research chat turn (Agent 7) | per user turn | condense call + answer: 4,800 in / 780 out (7,000-char context cap, 700-token answer reserve, 8k ctx) |
| Related-work synthesis (`map_reduce`, up to 8 papers) | per idea | about 14,000 in / 2,000 out over `1+N+1` calls |
| Citation judge (Agent 8 / seed audit) | up to `CITATION_AUDIT_MAX_CLAIMS=100` claims; selective extra votes and escalation | rubric about 5,400 tokens + evidence about 1,500 = 7,000 in / 400 out per call; assume 160 calls per full audit |
| Discoverer / batch citer / transfer | small (batched 20 sentences per call; 3 workers) | not modelled separately (small vs the above) |
| Embeddings | per chunk and per figure | about 81 chunks/paper (1,533 chunks / 19 papers in the owner's 2026-12-02 log) x about 300 tokens = 24k tokens/paper; about 10 figure crops/paper (187 / 19) |

### Owner's machine, measured (first-party, not a cloud number)

Hardware: Intel i7-13700 (24 threads), 30 GB RAM, **no NVIDIA GPU** (`ollama ps` shows `100% CPU`). Sources: `data/logs/research_assistant.log`, `data/tool_metrics.jsonl`, and a direct `ollama /api/generate` run on 2026-12-02.

- `gemma4:e2b` on CPU: **prefill 263 tok/s, decode 28.7 tok/s** (2,039-token summary prompt + 300 output tokens: 18.2 s warm, 4.1 s model load); resident 6.9 GB at `num_ctx` 8192.
- 19-paper ingest (2026-12-02 12:04-12:40, sequential, local `gemma4:e2b`): **2,239 s = 118 s/paper**:
  - extraction (Docling + figure crops + image embeds + one EasyOCR doc): 1,224 s = **64 s/paper (55%)**
  - text embedding of 1,533 chunks on CPU: 335 s = 17.6 s/paper (**15%**, 4.6 chunks/s)
  - 19 summaries: 627 s = 33 s/paper (**28%**)
- 85-paper ingest earlier: 26,798 s = 315 s/paper (slower, includes OCR/dupe checks; wide variance).
- Hosted `gemini-3.5-flash-lite` calls in the same metrics: 112 successes with median 112.8 s (P10 97.7 s), uniform in bursts, followed by 39 HTTP 402 "prepayment credits are depleted" errors. The latency is unexplained (retry/backoff or thinking?); do not assume hosted is automatically fast until this is investigated.

### The three scenarios

| | A: light/demo | B: steady small team | C: heavy |
|---|---|---|---|
| Connected hours/month | 20 (8 sessions) | 180 (20 days x 9 h; 20 sessions) | 180 + bulk |
| Chat turns | 100 | 900 (3 users x 15/day x 20) | 900 |
| Syntheses / full audits | 10 / 2 | 60 / 8 | 60 / 8 |
| Papers ingested | 20 | 75 | 75 + **1,000 (C1) or 5,000 (C2)** one-off rebuild |
| Tokens in / out / embed | 2.9M / 0.23M / 0.5M | 14.3M / 1.36M / 1.8M | C1 16.4M / 1.76M / 26M; C2 24.8M / 3.4M / 123M |

Per-paper ingest time assumptions used in the cost model: **GPU host = 85 s/paper**, **CPU host + hosted API = 100 s/paper** (derivation in [Document-processing speedup](#document-processing-speedup-analysis); cloud vCPUs assumed 1.5x slower than the owner's i7 on extraction/embedding).

## Pricing tables

### GCP: Compute Engine GPU VMs, `us-central1` (Iowa; default region rendered on the page)

| Machine | On-demand $/h | Flex CUD 1y / 3y | Resource CUD 1y / 3y | Spot $/h |
|---|---|---|---|---|
| `g2-standard-4` (1x L4 24 GB, 4 vCPU, **16 GiB**) | 0.7068 | 0.5584 / 0.4029 | 0.4453 / 0.3181 | 0.4230 |
| `g2-standard-8` (1x L4, 8 vCPU, 32 GiB) | 0.8536 | 0.6744 / 0.4866 | 0.5378 / 0.3841 | 0.5108 |
| T4 attach (16 GB), add to an N1 VM | 0.35 | n/a | 0.22 / 0.16 | 0.21 |
| `a2-highgpu-1g` (A100 40 GB) / `a2-ultragpu-1g` (A100 80 GB) | 3.673 / 5.069 | not parsed | not parsed | not parsed |
| CPU hosts: `e2-standard-4` / `e2-standard-8` / `n1-standard-4` | 0.1340 / 0.2680 / 0.1900 | 0.0965 / n.p. / 0.1368 (1y) | | |

Source: https://cloud.google.com/products/compute/pricing/accelerator-optimized and `.../general-purpose` (these are the server-rendered tables behind https://cloud.google.com/compute/gpus-pricing); Spot: https://cloud.google.com/spot-vms/pricing. Retrieved 2026-12-02. Spot prices "are variable and can change up to once every day". Billing granularity for Compute Engine: not verified here. EU price delta for GCE GPU: not verified (region selector is client-side).

### GCP: Cloud Run (Tier 1 incl. `us-central1`, `europe-west1`, `europe-west4`)

| Item | Price |
|---|---|
| GPU NVIDIA L4, no zonal redundancy | $0.0001867/s = **$0.672/h** (zonal redundancy: $0.0002909/s = $1.047/h); RTX PRO 6000 non-ZR $0.00036522/s = $1.315/h; no CUD on GPU |
| Instance-based CPU / memory (required for GPU) | $0.000018 per vCPU-s ($0.0648/h) / $0.000002 per GiB-s ($0.0072/h); free 240,000 vCPU-s + 450,000 GiB-s per month; min 1 min per instance |
| Request-based active CPU / memory / idle(min-instance) CPU | $0.000024 ($0.0864/h) / $0.0000025 ($0.009/GiB-h) / $0.0000025; $0.40 per 1M requests; free 180,000 vCPU-s, 360,000 GiB-s, 2M requests |
| Rounding | nearest 100 ms |
| Google's own L4 + Ollama example | europe-west1, 4 vCPU/16 GiB/L4, peak 2 instances: **$822.40/month** |

Source: https://cloud.google.com/run/pricing, retrieved 2026-12-02. GPU docs (https://docs.cloud.google.com/run/docs/configuring/services/gpu, retrieved 2026-12-02): L4 in `asia-southeast1`, `asia-south1` (invite-only), `europe-west1`, `europe-west4`, `us-central1`, `us-east4`; L4 needs at least 4 vCPU / 16 GiB (8/32 recommended); **instance-based billing required and GPU is billed for the whole instance lifetime**; scale-to-zero allowed; drivers start in about 5 s; **one GPU per instance and only one container can use it**; default quota on first use 3 L4 GPUs (no approval; more needs a request); driver 580 / CUDA 13.0. Model-loading guidance: https://docs.cloud.google.com/run/docs/configuring/services/gpu-best-practices (images with models under about 10 GB suit the image path; Ollama can open its port before the model is loaded, so preload).

### GCP: storage, registry, egress

| Item | Price | Monthly equivalent |
|---|---|---|
| Cloud Storage Standard (regional, us-central1) | $0.000027397/GiB-h | $0.020/GiB |
| Persistent Disk SSD / Balanced / Standard | $0.000232877 / 0.000136986 / 0.000054795 per GiB-h (Standard: first 30 GiB free) | $0.17 / $0.10 / $0.04 per GiB |
| Artifact Registry | free to 0.5 GiB, then $0.000136986/GiB-h | $0.10/GiB |
| Internet egress to North America (Premium tier) | first 1 GiB free, then $0.12/GiB to 1 TiB | |

Sources: https://cloud.google.com/storage/pricing, https://cloud.google.com/compute/disks-image-pricing, https://cloud.google.com/artifact-registry/pricing, https://cloud.google.com/vpc/network-pricing; retrieved 2026-12-02. Egress is negligible for this workload (UI text + downloads).

### Azure: GPU VMs, `eastus` (Retail Prices API, Linux, Consumption/Reservation/Spot)

| Size (GPU) | On-demand $/h | Spot $/h (snapshot 2026-12-01) | 1-yr RI total ($/h equiv.) | 3-yr RI total ($/h equiv.) |
|---|---|---|---|---|
| `Standard_NC4as_T4_v3` (1x T4 16 GB, 4 vCPU, **28 GiB**) | **0.526** | 0.1804 | $2,709 (0.309) | $5,198 (0.198) |
| `NC8as_T4_v3` (8 vCPU, 56 GiB) / `NC16as_T4_v3` | 0.752 / 1.204 | 0.2579 / 0.4130 | $3,873 / $6,202 | $7,431 / $11,897 |
| `NV36ads_A10_v5` (full A10 24 GB, 36 vCPU, 440 GiB) | 3.200 | 0.5914 | $17,940 | $37,002 |
| `NV12ads_A10_v5` (1/3 A10 = **8 GB**) / `NV6ads` (1/6 = **4 GB**) | 0.908 / 0.454 | 0.168 / 0.084 | $5,091 / $2,545 | $10,499 / $5,250 |
| `NC24ads_A100_v4` (A100 80 GB) | 3.673 | 0.6788 | $21,033 | $35,821 |
| `NC40ads_H100_v5` | 6.98 | 1.560 | $45,859 | $100,889 |
| CPU: `D4as_v5` (4 vCPU/16 GiB) / `D4s_v5` / `B4ms` | 0.172 / 0.192 / 0.166 | 0.0363 / 0.0405 / n.a. | $930 / $1,038 | $1,785 / $1,993 |

Other regions for `NC4as_T4_v3` on-demand: westeurope 0.658 (+25%), northeurope 0.587 (+12%), swedencentral 0.558 (+6%), westus2/eastus2 0.526; spot varies 0.158-0.354 by region (eastus2 0.333, westus2 0.194, swedencentral 0.158). Sources: https://prices.azure.com/api/retail/prices (queried with `$filter` on `serviceName eq 'Virtual Machines'` and `armSkuName`), retrieved 2026-12-02; sizes/VRAM from https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/ncast4v3-series and `.../nvadsa10v5-series`. RI "Reservation" unit price in the API is the total for the term. Azure per-second VM billing: not verified here.

### Azure: Container Apps (serverless GPU), `eastus`

| Item | Price |
|---|---|
| GPU T4 / A100 (Consumption GPU profile) | $0.000073/s = **$0.263/h** / $0.000529/s = $1.904/h (Sweden Central T4 $0.342/h, A100 $2.477/h; West Europe T4 $0.342/h) |
| vCPU active / idle; memory | $0.000024/s ($0.0864/h) / $0.000003/s; $0.000003 per GiB-s ($0.0108/h) |
| Free grants | 180,000 vCPU-s, 360,000 GiB-s, 2M requests per subscription per month (vCPU/memory only; none for GPU) |
| Notes | GPU price is "in addition to the active usage vCPU and RAM prices"; per-second billing; scale to zero. |

Sources: Retail Prices API `serviceName eq 'Azure Container Apps'`, retrieved 2026-12-02; https://azure.microsoft.com/en-us/pricing/details/container-apps/ (retrieved 2026-12-02); https://learn.microsoft.com/en-us/azure/container-apps/gpu-serverless-overview (updated 2026-09-24): serverless GPU only on Consumption GPU profiles, T4 in 15+ regions incl. East US, West US 2/3, South Central US, Sweden Central, West Europe (new env required); **only the first container gets the GPU, no fractional GPUs**; **PAYG and EA subscriptions have T4/A100 quota by default**; artifact streaming needs a Premium ACR. Replica sizing (https://learn.microsoft.com/en-us/azure/container-apps/workload-profiles-overview): Consumption profile 0.25-4 vCPU / 0.5-8 GiB; Consumption GPU profiles **8-24 vCPU / 56-220 GiB** per replica. **Inference (not verified):** a T4 replica is therefore billed at least GPU + 8 vCPU + 56 GiB = 0.263 + 0.691 + 0.605 = **$1.56/h**, more than Cloud Run L4 ($1.29/h incl. the 7 vCPU/23 GiB layout). Confirm in the Azure pricing calculator.

### Azure: storage and egress

Managed disk (eastus): Premium SSD P10 128 GiB **$19.71/mo**, P15 256 GiB $38.01/mo; Standard SSD E10 128 GiB **$9.60/mo**. Blob Hot LRS $0.0208/GB-mo. Azure Files Hot LRS $0.0287/GB-mo, Premium Files $0.16/GB-mo provisioned (Retail Prices API, retrieved 2026-12-02). Egress: first 100 GB/month free, then $0.087/GB (https://azure.microsoft.com/en-us/pricing/details/bandwidth/, retrieved 2026-12-02). Container Apps mounts only Azure Files (SMB/NFS); Blob mounts and NetApp are unsupported; NFS needs a custom VNet (https://learn.microsoft.com/en-us/azure/container-apps/storage-mounts, updated 2026-10-26).

### Hosted LLM and embeddings

| Provider / model | Input $/1M | Output $/1M | Notes |
|---|---|---|---|
| Gemini `gemini-3.5-flash-lite` (repo default) | **0.30** | **2.50** (incl. thinking) | Batch API: 0.15 / 1.25; cached input 0.03 |
| Gemini `gemini-3.1-flash-lite` | 0.25 | 1.50 | cheaper alternative on the same page |
| Gemini `gemini-embedding-001` (text-only; repo's `--backend gemini`) | **0.15** | n/a | batch 0.075 |
| Gemini `gemini-embedding-2` (text+image+PDF, unified space) | 0.20 text; images 0.45 ($0.00012/image) | n/a | not used by the repo; could keep figure search in hosted mode with code changes (unverified) |
| Azure OpenAI (Foundry Models) global `gpt-5.4-nano` | 0.20 | 1.25 | Retail Prices API, `Foundry Models`, eastus2 |
| Azure OpenAI global `gpt-5.4-mini` / `gpt-4.1-nano` | 0.75 / 0.10 | 4.50 / 0.40 | |
| Azure OpenAI `text-embedding-3-small` global | 0.02 | n/a | |

Sources: https://ai.google.dev/gemini-api/docs/pricing (now served at https://aistudio.google.com/docs/pricing), retrieved 2026-12-02; Azure Retail Prices API `serviceName eq 'Foundry Models'`, retrieved 2026-12-02. **Data handling (from the Gemini pricing page itself):** Free tier "Used to improve our products: Yes"; Paid tier: No. Use a paid-tier key for paper text. Not on the pricing page: `gemini-3.5-pro`, which `config.py` lists in `GEMINI_CHAT_MODELS` (not verified to exist). **Gemini and Gemma on Azure:** the "models sold directly by Azure" page lists no Gemini or Gemma models (https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure, retrieved 2026-12-02; wider catalog not exhaustively checked). Gemma 4 is available through Foundry's Hugging Face collection on managed compute (pay per GPU, needs VM quota) and via Container Apps serverless GPU with Ollama (https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/gemma-4-now-available-in-microsoft-foundry/4510984; https://techcommunity.microsoft.com/blog/appsonazureblog/gemma-4-on-azure-container-apps-serverless-gpu/4511671).

### Free credits and programs (official pages only)

- GCP: $300 credit for new customers (https://cloud.google.com/free, retrieved 2026-12-02; duration not read from the retrieved text). Always-free includes 2M Cloud Run requests/month, 5 GB-months Standard Storage, 0.5 GB Artifact Registry. Google for Startups Cloud Program: up to $200,000 (up to $350,000 for AI startups). **A Free Trial billing account cannot request quota changes** (https://docs.cloud.google.com/compute/resource-usage), so GPU VMs on trial credit are effectively out.
- Azure: $200 credit for 30 days; credit "can't be applied to Marketplace offers or Spot VMs"; 750 h/month of B1s/B2pts v2/B2ats v2 for 12 months; ACA free grants always (https://azure.microsoft.com/en-us/free/, retrieved 2026-12-02). GPU VM eligibility on the credit: not stated.
- Effect: A is inside free tiers; B's CPU-hosted cost (about $40-60) is covered 5+ months by a $300 credit; any always-on GPU burns $300 in 3-7 weeks. Credits do not change the architecture choice.

### Model sizes (Gemma 4) and GPUs

Gemma 4 weights memory (static weights + 20% overhead, excludes KV cache), https://gemma.ai/models/gemma-4/ (copyright Google DeepMind; `ai.google.dev/gemma` 301-redirects there), retrieved 2026-12-02:

| Model | BF16 | 8-bit | Q4_0 | Ollama download (`ollama.com/library/gemma4`) | Min sensible GPU |
|---|---|---|---|---|---|
| E2B (2.3B effective / 5.1B w/ embeddings; Apache 2.0, https://huggingface.co/google/gemma-4-E2B-it) | 11.4 GB | 5.7 GB | **2.9 GB** | `gemma4:e2b` 4.6-7.5 GB, 128K ctx | T4 16 GB (or CPU) |
| E4B | 17.9 | 8.9 | 4.5 | `gemma4:e4b` 6.6-9.5 GB | T4 16 GB (Microsoft measured about 51 tok/s) |
| 12B | 26.7 | 13.4 | 6.7 | `gemma4:12b` 7.7-8.0 GB, 256K | T4/L4 |
| 26B A4B (MoE, 4B active) | 57.7 | 28.8 | 14.4 | `gemma4:26b` 16-19 GB | **L4 24 GB** (tight) / A100 |
| 31B dense | 69.9 | 34.9 | 17.5 | `gemma4:31b` 19-20 GB | L4 24 GB very tight; A100 80 GB (Microsoft: about 40 tok/s) |

Tags `e2b`, `e4b`, `12b`, `26b`, `31b` exist as the repo assumes (https://ollama.com/library/gemma4, retrieved 2026-12-02). NVIDIA specs (nvidia.com data-center pages, retrieved 2026-12-02): T4 16 GB GDDR6, 320+ GB/s; L4 24 GB, 300 GB/s, 72 W; A10 24 GB, 600 GB/s; A100 80 GB 1,935 GB/s (PCIe).

## Scenario cost model

### Formulas (all inputs above; reproduce with your numbers)

```
Gemini $/mo  = in_tokens/1e6 * 0.30 + out_tokens/1e6 * 2.50 + embed_tokens/1e6 * 0.15
AOAI   $/mo  = in_tokens/1e6 * 0.20 + out_tokens/1e6 * 1.25 + embed_tokens/1e6 * 0.02       (gpt-5.4-nano, text-embedding-3-small)
Cloud Run CPU (request-based, 3 vCPU/7 GiB, repo gemini mode)
             = max(0, hours*(3*0.0864 + 7*0.009) - (50*0.0864 + 100*0.009))   # = 0.3222/h minus free tier $5.22
Cloud Run GPU (instance-based, 7 vCPU/23 GiB/L4, repo default)
             = max(0, hours*(0.672 + 7*0.0648 + 23*0.0072) - (66.7*0.0648 + 125*0.0072))  # = 1.291/h minus $5.22
             hours = connected_h + 0.25*sessions (idle tail, UNVERIFIED) + bulk_papers*85/3600
ACA CPU      = max(0, hours*(3*0.0864 + 7*0.0108) - (50*0.0864 + 100*0.0108))             # = 0.335/h minus $5.40
ACA GPU T4   = max(0, hours*(0.263 + 8*0.0864 + 56*0.0108) - 5.40)                        # = 1.559/h (inferred replica size)
GPU VM       = hours_on * $/h + disk      # GCP disk: 150 GB pd-ssd = $25.5; Azure: P10 = $19.71
bulk hours   = papers * sec_per_paper / 3600    # sec_per_paper = 85 (GPU) or 100 (CPU+API), see speedup section
Break-even tokens/month = GPU_monthly_$ / (Gemini blended $ per 1M tokens)   # blended = $0.49/M for the scenario-B mix (91% input)
Contract rule: commit (CUD/RI) only if on-hours/month > commit_$/mo / on-demand_$/h
```

Script used for the tables: `/tmp/claude-1000/-home-shardul-marvin/76b99041-e126-435c-9117-842b1ca04fb7/scratchpad/model/cost.py` (scratch, not part of the repo; formulas above reproduce it).

### Monthly cost (USD)

| Architecture | A | B | C1 (1k papers) | C2 (5k papers) | Repo scaffolding |
|---|---|---|---|---|---|
| **GCP (i)** Cloud Run CPU + Gemini (`--backend gemini`) | **4** | **62** | 76 | 133 | `gcp_deploy.sh --backend gemini` |
| GCP (i-VM) `e2-standard-4` scheduled + Gemini, 50 GB balanced disk | 10 | 38 | 47 | 83 | none (new script) |
| GCP (i-VM) same, 24x7 | 104 | 111 | 116 | 137 | none |
| GCP (ii) Cloud Run L4 + Ollama (`--backend ollama-gpu`, scale-to-zero) | 32 | 242 | 273 | 395 | `gcp_deploy.sh` (default) |
| GCP (iii) `g2-standard-8` 24x7 on-demand | 649 | 649 | 649 | 649 | `gcp_gpu_vm.sh --machine-type g2-standard-8` |
| GCP (iii) 24x7 Spot | 398 | 398 | 398 | 398 | `... --spot` |
| GCP (iii) 24x7 1-yr / 3-yr resource CUD | 418 / 306 | 418 / 306 | 418 / 306 | 418 / 306 | CUD purchased separately |
| GCP (iv) scheduled on-demand (hours = connected + bulk) | 43 | 179 | 199 | 280 | `gcp_gpu_vm.sh` + `gcloud compute instances start/stop` |
| GCP (iv) scheduled Spot | 36 | 117 | 130 | 178 | `... --spot` |
| GCP (v) hybrid: CPU Cloud Run + Gemini, GPU spot VM only for ingest | 9 | 68 | 94 | 199 | `--backend ollama-remote` (needs a reachable VM) |
| **Azure (i)** ACA CPU + Azure OpenAI nano | 4 | 61 | 72 | 115 | none |
| Azure (i-VM) `D4as_v5` scheduled + AOAI | 15 | 46 | 52 | 77 | none |
| Azure (ii) ACA serverless T4 (inferred 8 vCPU/56 GiB replica) | 34 | 289 | 325 | 473 | none |
| Azure (iii) `NC4as_T4_v3` 24x7 on-demand / Spot | 404 / 151 | 404 / 151 | same | same | none |
| Azure (iii) 24x7 1-yr RI / 3-yr RI | 245 / 164 | 245 / 164 | same | same | none |
| Azure (iv) scheduled T4 on-demand | 30 | 114 | 127 | 176 | none |
| Azure (iv) scheduled T4 Spot | **23** | **52** | **56** | **73** | none |
| Azure (v) hybrid: ACA CPU + AOAI, T4 spot ingest-only | 9 | 67 | 82 | 141 | none |

Hosted-API fees inside the CPU rows (Gemini / Azure nano): A $1.5 / $0.9; B $8.0 / $4.6; C1 $13.2 / $6.0; C2 $34.3 / $11.6 (Gemini Batch API halves this). `g2-standard-4` (the script's default, 16 GiB RAM) is about $107/mo cheaper at 24x7 on-demand ($0.7068/h) but is tight for Marvin + GROBID + Ollama + Docling in one box. Cloud Run rows exclude the GCS FUSE/DB risk (see Risks). Scheduled rows assume you really stop the VM; disk charges continue while stopped (included).

**Reading the table:** CPU + hosted API is cheapest in A and (on a scheduled VM) in B; in C a scheduled Azure T4 Spot ($56-73) undercuts the Cloud Run CPU + Gemini row ($76-133) but is spot-evictable, has a volatile price and no scaffolding. Cloud Run L4 is the worst scheduled-GPU value: it bills the entire 7 vCPU/23 GiB/L4 instance for every connected hour, about 1.5x a scheduled `g2-standard-8` on-demand.

### Break-even: when does a dedicated GPU beat the hosted API?

Blended Gemini price for this workload (scenario-B mix): **$0.49 per 1M tokens**.

| GPU option | $/month | Break-even tokens/month | vs scenario B (15.7M tokens) |
|---|---|---|---|
| Azure T4 scheduled 180 h, Spot | 52 | 106M | 7x |
| Azure T4 scheduled 180 h, on-demand | 114 | 233M | 15x |
| GCP `g2-standard-8` scheduled 180 h, on-demand | 179 | 364M | 23x |
| Azure T4 24x7, 3-yr RI | 164 | 334M | 21x |
| GCP `g2-standard-8` 24x7 Spot / 3-yr CUD | 398 / 306 | 810M / 622M | 52x / 40x |

Throughput check (assumption): a single L4/T4 running `gemma4:e2b` decodes roughly 50-100 tok/s (Microsoft measured about 51 tok/s for the larger `gemma4:e4b` on a T4, Ollama v0.20, Q4_K_M, 32K ctx, Sweden Central; no first-party number for e2b on L4). At $0.854/h and 80 tok/s the L4 costs about **$3.0 per 1M output tokens at 100% utilisation, vs $2.50 for Gemini**; only prefill-heavy work (the judge: 7k in / 400 out) is competitive, and only if the GPU is kept busy. The GPU is not a cost play; it buys data locality, no per-token meter, no quota/prepay outages (the 402 events above), and Index v3 compatibility.

Commit rules from the same formula: 3-yr CUD on `g2-standard-8` beats on-demand only above 280/0.8536 = **328 h/month** (1-yr: 392/0.8536 = 460 h); Azure T4 3-yr RI above 144/0.526 = **275 h/month** (1-yr 429 h). Business-hours use (180 h) never clears these.

## GPU-or-not analysis

**Is a GPU needed for `gemma4:e2b`? Functionally no, practically for the cloud yes-or-hosted.**

- Footprint: Q4 weights 2.9 GB (Google DeepMind table); Ollama download 4.6-7.5 GB; **6.9 GB resident on the owner's machine at 8k context**. It fits any 16 GB T4 with room for `embeddinggemma-2` (1.3 GB).
- CPU speed (measured on a 24-thread desktop i7): 263 tok/s prefill, 28.7 tok/s decode. A 700-token chat answer is about 25 s decode + about 15 s prefill of a 4k prompt; one judge call (7k in/400 out) is about 41 s; a full 160-call audit about 1.8 h; a 6-paper synthesis about 6 min (matches the "about 6 minutes for six papers on the CPU machine" note in `ARCHITECTURE.md` and the owner's 375 s `research_answer` metric). Usable for one patient user.
- **Capped to 4 threads on the owner's desktop (measured 2026-12-02, same i7-13700, `num_thread=4`, `/api/generate`, `num_ctx` 8192, machine under ~20 GB RAM load so treat as rough):**

  | Test | Threads | Prompt tok | Prefill tok/s | Decode tok/s | Total |
  |---|---|---|---|---|---|
  | Chat turn (300 out) | 24 (auto) | 2,252 | 260 | 27.0 | 19.8 s |
  | Summary (300 out) | 24 (auto) | 1,997 | 212 | 21.9 | 23.1 s |
  | Chat turn (300 out) | 4 | 2,252 | 134 | 22.0 | 35.1 s |
  | Summary (300 out) | 4 | 1,997 | 121 | 21.9 | 30.3 s |

  Decode did **not** fall with fewer threads (memory-bandwidth-bound); prefill roughly halved (prompt-heavy calls such as the judge, 7k in, suffer most: about 55 s prefill at 125 tok/s). This replaces the earlier "a few tok/s on 4 vCPU" guess. **Caveat:** 4 threads on a fast desktop is optimistic for a 4-vCPU cloud slice (shared hyperthreads, slower cores, lower memory bandwidth); re-run the benchmark on the real VM shape before relying on it. If it holds there, **CPU-only Ollama (`gemma4:e2b` + `embeddinggemma-2`) on a scheduled `e2-standard-4`/`D4as_v5` VM is a viable, unscaffolded option** that keeps Index v3 (figure search) with no GPU and no API fees (about $38/month for scenario B per the cost table, plus about 4.6 chunks/s CPU embedding during ingest). It is no longer a dominated architecture; it is untested on cloud hardware.
- GPU: T4 and L4 have near-identical memory bandwidth (320 vs 300 GB/s), so decode is similar; L4 has about 1.9x the FP16 tensor throughput (65 for T4 vs about 121 dense, i.e. half of NVIDIA's 242 sparse figure, for L4) plus FP8, so it prefills faster and has 24 GB for `26b`/`12b`. **Minimum sensible GPU: T4 16 GB for e2b/e4b; L4 24 GB only if you want `gemma4:26b` (MoE, 4B active) quality.** A10 partial-GPU Azure SKUs (4 GB/8 GB) are too small; full A10 is $3.20/h (not worth it).
- Quality caveat: the judge/rubric is tuned against hosted Gemini (`config.py` comments; `evaluate_judge.py`), not necessarily `gemma4:e2b`; switching judge models needs re-evaluation either way.

**30-minute benchmark (owner can run; no cloud needed for step 1):**

```bash
# 1. Decode/prefill speed of the repo's model on any host (tok/s for chat/summary/judge-sized prompts)
ollama run gemma4:e2b --verbose "Summarise the transformer architecture in 180 words." 2>&1 | tail -12
python3 - <<'EOF'
import json,urllib.request
text=open("ARCHITECTURE.md",encoding="utf8").read()[:8000]
body=json.dumps({"model":"gemma4:e2b","stream":False,"prompt":"Summarise this research paper in 120-180 words.\n\n"+text,
 "options":{"num_ctx":8192,"temperature":0.1,"num_predict":300}}).encode()
r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate",data=body,headers={"Content-Type":"application/json"}),timeout=600))
print("prefill tok/s",r["prompt_eval_count"]/(r["prompt_eval_duration"]/1e9),"decode tok/s",r["eval_count"]/(r["eval_duration"]/1e9))
EOF
# 2. Extraction-only timing, no writes (isolates Docling+figures from LLM/embedding):
CITATION_DOCLING_NUM_THREADS=8 python scripts/rebuild_corpus_docling.py --limit 10 --dry-run --no-ocr
# 3. What the app has actually spent per call/stage so far:
python scripts/tool_metrics.py --category llm ; python scripts/tool_metrics.py --category ingestion
# 4. Same steps 1-2 on a rented Spot L4 (about $0.25 for 30 min):
deploy/gcp_gpu_vm.sh --project P --zone us-central1-a --machine-type g2-standard-8 --spot
```

Run step 1 on the target 4-vCPU cloud shape too. If decode is below about 10 tok/s there, the CPU-local option is dead and the choice is hosted vs GPU. (Reference, measured 2026-12-02 on the owner's desktop with `num_thread=4`: about 22 tok/s decode, 121-134 tok/s prefill; a ready-to-copy script with these exact prompts was used for that run, stored in the session scratchpad, not in the repo.)

## Document-processing speedup analysis

**Stage map** (owner's measured shares of 118 s/paper in brackets):

| Stage | Where it runs | GPU-accelerable? | Notes |
|---|---|---|---|
| PDF fetch (Agent 2), Unpaywall/Crossref/arXiv | network, `ARXIV_RATE_LIMIT=3 s`, 4 workers | No | rate-limit/network-bound; irrelevant to GPU |
| GROBID header/refs (dedupe, Agent 1) | Java sidecar | No | CPU; about 6-11 s/paper per `ARCHITECTURE.md` |
| Docling layout + TableFormer | `docling_extract.py` | **Yes** (Torch), but Marvin runs batch 1, 2 threads; TableFormer "does not currently use GPU batching" per Docling docs | part of extraction [55%] |
| EasyOCR / VLM OCR | only scanned PDFs (1 of 19 here) | Yes (EasyOCR on CUDA; VLM via Ollama) | rare |
| Figure crops (PyMuPDF), bibliography filter, chunking | CPU | No | part of extraction |
| Figure-image embedding (`embeddinggemma-2`, about 10/paper, serial HTTP) | Ollama | Yes | inside extraction stage |
| Text embedding [15%] | Ollama, 4.6 chunks/s CPU | **Yes** | |
| Summary [28%] | Ollama `gemma4:e2b`, one worker | **Yes** (or hosted: 4 workers) | |
| LanceDB write, Tantivy FTS, compaction | CPU/disk | No | seconds |

**Docling's published speedups** (https://docling-project.github.io/docling/usage/gpu/, retrieved 2026-12-02; standard pipeline, no OCR, "PDF doc" dataset): RTX 5090 **7.9 pages/s vs 1.5 CPU-only (5.3x)**, RTX 5070 4.2 vs 1.2 (3.5x), L40S on AWS g6e.2xlarge (8 vCPU) 3.1 pages/s. Settings used there: `layout_batch_size`/`ocr_batch_size` 64 (default 4). **No T4/L4 figure is published (not verified).** The L40S result (higher-end GPU, weaker 8-vCPU host, 3.1 pages/s) shows the host CPU matters as much as the GPU.

**Honest end-to-end estimate** (per paper, from the owner's 64 / 17.6 / 33 s split; Amdahl):

| Case | Extraction GPU-able share / speedup | Embedding speedup | Summary speedup | s/paper | Speedup |
|---|---|---|---|---|---|
| Conservative | 25% at 2x | 5x | 4x | 68 | **1.7x** |
| Central | 40% at 4x | 10x | 6x | 52 | **2.2x** |
| Optimistic | 60% at 5x | 15x | 8x | 39 | **3.0x** |
| Hosted API, no GPU (extraction stays CPU, API wait about 3 s) | none | via API | via API | 67 | **1.7x** |

All GPU factors except the Docling 5.3x are assumptions (flagged: the unknown split inside the 64 s extraction stage, and L4/T4 vs RTX 5090). Relative to a *slower cloud vCPU* baseline (assumed 1.5x slower than the i7) the GPU ratio improves because the CPU-bound extraction dominates both. The cost model uses 85 s/paper for a GPU host (cloud vCPU x1.5 on extraction) and 100 s/paper for CPU + hosted API.

**Where a GPU is wasted:** (1) anything network-bound (Agent 2 fetching: 966 downloads, 223 failures in the metrics snapshot, rate-limited); (2) GROBID; (3) the extraction stage unless you also raise `CITATION_DOCLING_NUM_THREADS`/batch sizes and give the Marvin container the GPU. **Repo gaps:** in `docker-compose.gpu.yml` only `ollama` has the GPU reservation, so Docling/EasyOCR/torch in the `marvin` container stay on CPU; on Cloud Run only one container can use the GPU (the Ollama sidecar), so Docling can never be GPU-accelerated in `--backend ollama-gpu`. `scripts/rebuild_corpus_docling.py` is sequential (no `--workers`); `agent3_ingestor --workers N` (ProcessPool) is the parallel path (memory per worker not measured).

**Cheaper levers than a GPU for bulk:** (a) parallelise CPU extraction: a 8-vCPU `e2-standard-8` ($0.268/h) at about 6 effective workers does 5,000 papers in about 23 h for about $6 of compute (+ about $30 Gemini) vs 118 h on one GPU; (b) use Gemini Batch (-50%); (c) do the rebuild on the owner's existing 24-thread workstation (free) and `gcloud storage rsync` the result.

## Risks

1. **GCS FUSE + LanceDB (the repo's Cloud Run design).** Google's docs: FUSE "does not support file locking", is "not POSIX compliant", has "much higher latency", writes whole objects, directory renames are not atomic, and it "shouldn't be used as the backend for storing a database" (https://docs.cloud.google.com/storage/docs/cloud-storage-fuse/overview, retrieved 2026-12-02). `maxScale: 1` avoids concurrent writers but not torn writes on a crash or a preempted instance. `ingestion.py` tolerates missing `flock`, so the lock silently disappears. Use a VM with a persistent disk for the writer; keep bucket sync as backup. Azure Files (Container Apps' only persistent mount) has the same class of risk (not measured).
2. **Spot preemption.** GCE: no dedicated notice by default, "best effort and up to 30 seconds" shutdown, no SLA, GPU Spot VMs are preempted at maintenance and "cannot be automatically restarted" (https://docs.cloud.google.com/compute/docs/instances/spot). `gcp_gpu_vm.sh --spot` uses `STOP` (disk survives). Azure: 30 s eviction notice, no SLA, deallocate/delete policy (https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms, updated 2026-11-20). Mitigation: ingest is resumable (`ingested_v3.json`, batch commit of 10 PDFs), so Spot suits bulk but not interactive hosting; lock/manifest writes can still be torn mid-batch, so run `data/lancedb` backups first.
3. **GPU quota.** Cloud Run L4: default 3 GPUs per region on first use, no approval (scaling in `us-central1`/`us-east4` may need an increase). Compute Engine GPUs: quota request required, Free Trial accounts cannot change quota, **review time not stated (not verified)**: request on day 0. Azure VM family quota (NCasT4_v3): request from the Quotas page, "usually within a few minutes", else a support ticket; ACA serverless T4/A100: enabled by default on PAYG/EA. Spot vCPU quota is a separate pool on both.
4. **Cloud Run GPU region availability.** L4: `us-central1`, `us-east4`, `europe-west1`, `europe-west4`, `asia-southeast1` (+ `asia-south1` invite-only). The repo's deploy script note matches.
5. **Cold starts.** Cloud Run GPU drivers start in about 5 s, but the image carries about 8-10 GB of models; Ollama opens its port before the model is loaded (Google's guidance: preload); GROBID's JVM adds its own start (not measured). Azure ACA needs a Premium ACR for artifact streaming to cut cold start. Measure; no first-party cold-start number was found for either.
6. **Idle-cost traps.** A GPU VM left running = `g2-standard-8` $623/mo on-demand or Azure T4 $384/mo; `gcp_gpu_vm.sh` prints a stop command but has no auto-stop. Cloud Run GPU: instance-based billing; an open Streamlit tab keeps a request open (up to the 3,600 s timeout) and keeps the whole GPU instance billing; the post-request idle tail before scale-in is not verified. A min-instances=1 GPU service costs about $942/mo (1.291 x 730). Set budget alerts.
7. **Hosted-API failure modes.** The owner's metrics already show 39 HTTP 402 "prepayment credits are depleted" failures; locally the repo then silently falls back to Ollama (log: "routing directly to local Ollama"); on Cloud Run the fallback is disabled (`CITATION_DISABLE_OLLAMA_FALLBACK=1` in `cloudrun-service.yaml`), so calls simply fail until credits are topped up. Free-tier keys send content for product improvement (see pricing page). Unexplained 100+ s Gemini latencies need investigation. `gemini-3.5-flash-lite` lifecycle/deprecation date: not verified.
8. **Index/embedding lock-in.** `--backend gemini` = Index v4 (text-only). A v3 corpus (168,873 rows, 19,214 figure crops) does not carry over; re-embedding about 50M text tokens is about $8 (batch $4) plus re-extraction of PDFs without Docling cache (only 109 of 2,281 cached). Azure OpenAI embeddings would need yet another index version and an OpenAI-compatible endpoint check (not verified).
9. **Egress/storage** are noise: 8.5 GB of data is about $0.20/month in GCS, $1-3/month on a balanced disk; egress first 1 GiB (GCP) / 100 GB (Azure) free.

## Phased plan

**Phase 0 (this week, $0-1): measure and de-risk.**
1. Run the benchmark above on the workstation and on the target cloud shape. Request GPU quota now (Compute Engine L4, regular and preemptible, in `us-central1`; check the exact quota names on the Quotas page) in case phase 2 triggers.
2. Rebuild a 20-paper sample into Index v4 with a **paid-tier** Gemini key to confirm quality and cost: `CITATION_INDEX_VERSION=4 LLM_BACKEND=openai CITATION_EMBED_BACKEND=openai CITATION_EMBED_MODEL=gemini-embedding-001 python scripts/rebuild_corpus_docling.py --limit 20 --no-ocr`. Compare retrieval with `scripts/evaluate_auditor.py` / `evaluate_judge.py`. Decide whether you can live without figure-image search.
3. Investigate the 100+ s Gemini latencies and the 402 prepay failures before relying on hosted.

**Phase 1 (cheapest launch; scenarios A and B): GCP, CPU-only + Gemini.**
```bash
printf '%s' "$GEMINI_API_KEY" | gcloud secrets create marvin-gemini-api-key --data-file=- --replication-policy=automatic --project=P
deploy/gcp_deploy.sh --project P --region us-central1 --backend gemini \
  --unpaywall-email you@univ.edu --app-password-secret marvin-app-password   # min 0 / max 1, IAM-private
gcloud storage rsync -r data/ gs://P-marvin-data/       # after rebuilding the corpus into Index v4 locally (free workstation CPU)
```
Expected: about $4 (A) to about $62 (B)/month. Accept FUSE risk for a demo; for B, back up the bucket nightly and plan the VM move if you see LanceDB errors. Optional ($38/mo): a small `e2-standard-4` VM + disk running `docker compose` (needs a new script; the repo's VM script is GPU-only). **Keeping Index v3/figure search instead:** run `deploy/gcp_gpu_vm.sh --project P --zone us-central1-a --machine-type g2-standard-8` on a start/stop schedule (about $117-179/month for 180 h; add `--spot` for the lower end) and stop it with `gcloud compute instances stop marvin-gpu --zone us-central1-a`.

**Phase 2 (scale-up triggers, numeric):**

| Trigger | Action |
|---|---|
| Gemini spend > **$150/month for 2 consecutive months** (about 300M tokens), or sustained GPU-needed utilisation > 45% of scheduled hours | scheduled GPU VM: `gcp_gpu_vm.sh --machine-type g2-standard-8` (on-demand) |
| Bulk rebuild/re-embed > **1,000 papers** and CPU wall-clock > 48 h | one-off Spot box: parallel CPU workers (`agent3_ingestor --workers N`, `CITATION_DOCLING_NUM_THREADS=8`) first; use `gcp_gpu_vm.sh --spot` (about $60 for 5k papers/118 h at $0.51/h) only if you need local `gemma4` summaries and Index v3 |
| Privacy/data-residency requirement (corpus text must not leave your project) | GPU VM (GCP L4, or Azure T4 with the `az` script below), not Cloud Run GPU |
| GPU on-hours > **328 h/month (GCP 3-yr CUD) / 460 h (1-yr)**, or Azure T4 > **275 h (3-yr RI) / 429 h (1-yr)** | buy the commitment; below that stay on-demand/Spot |
| Quality needs `gemma4:26b` | L4 24 GB (`--ollama-model gemma4:26b` on `gcp_deploy.sh`, or pull on the VM); `31b` needs A100 |
| Spot T4 on Azure holds below **$0.25/h** for a month, or an Azure credit/grant arrives | consider Azure (needs the new scripts below) |

Never use the default `--backend ollama-gpu` Cloud Run for steady use (about $242/month at B; DB-on-FUSE risk; Docling cannot use the GPU).

**Azure: what is missing if it wins any scenario (about 1-2 days of work; my sizing, not measured):**
- VM path (about 150 lines, mirrors the 137-line `gcp_gpu_vm.sh`): `az group create`, `az vm create --size Standard_NC4as_T4_v3 [--priority Spot --eviction-policy Deallocate --max-price -1]`, NVIDIA driver extension, cloud-init for Docker + NVIDIA container toolkit, then reuse `docker-compose.yml` + `docker-compose.gpu.yml` unchanged. Plus VM-family quota request.
- Container Apps path (about 400-600 lines to mirror the 637-line `gcp_deploy.sh`, 86-line `cloudrun-service.yaml`, `cloudbuild*.yaml`, plus tests like the 376-line `tests/test_gcp_deploy.py`): ACR build (`az acr build`, Premium ACR for artifact streaming), workload-profiles environment with a Consumption GPU profile, Azure Files share and `AzureFile`/`NfsAzureFile` volume, YAML with Marvin/GROBID/Ollama containers (only the first gets the GPU), Key Vault secrets in place of Secret Manager.
- Hosted-LLM path: point `OPENAI_BASE_URL`/`OPENAI_API_KEY` at Azure OpenAI (OpenAI-compatible v1 endpoint: not verified against the repo's client), choose `text-embedding-3-small`, add a new `CITATION_INDEX_VERSION` (existing ones are bound to `embeddinggemma-2`/`gemini-embedding-001`), and re-run the judge evaluation (rubric was tuned on Gemini).
- No code change needed for the Ollama/T4 VM path itself (`CITATION_LLM_MODEL`, `OLLAMA_HOST` are already env-driven).

## Open questions / unverified items

- Compute Engine and Azure VM billing granularity (per second): not verified in this session.
- GCE GPU quota approval lead time: not stated by Google's docs. Azure ACA serverless GPU replica billing (8 vCPU/56 GiB minimum) is an inference.
- EU deltas: Azure T4 on-demand +6% to +25%; GCP GPU/G2 EU prices not verified (Cloud Run CPU/memory prices are identical in Tier 1 EU regions `europe-west1`/`europe-west4`; GPU price in EU not verified, though Google's own europe-west1 L4 example is $822.40/month for 2 peak instances).
- `gemma4:e2b` on a real cloud 4-vCPU VM: still unmeasured (a 4-thread cap on the owner's desktop gave about 22 tok/s decode, 121-134 tok/s prefill; optimistic for cloud cores). First-party tok/s for `gemma4:e2b` on L4/T4: none found (only Microsoft's T4 `e4b` 51 tok/s, A100 `26b` 113, `31b` 40). Docling speedups for T4/L4: not published.
- Split of the 64 s/paper extraction stage between Docling layout/TableFormer, figure embeds, EasyOCR, GROBID, and PyMuPDF: not measured; it drives the real GPU benefit (profile with the dry-run command above, then raise `CITATION_DOCLING_NUM_THREADS`).
- Real Cloud Run GPU cold-start (image with about 8-10 GB models) and idle-tail duration; GROBID JVM start time.
- Whether LanceDB 0.41 on GCS FUSE misbehaves in practice (Google says do not; untested here).
- `gemma4:e2b` judge quality vs Gemini rubric tuning; `gemini-3.5-pro` existence; flash-lite deprecation date; Azure OpenAI OpenAI-compatible endpoint with the repo's client; whether `gemini-embedding-2` (images) can restore figure search in hosted mode.
- Spot prices (both clouds) are daily snapshots (Azure effective 2026-12-01); GCP Spot `g2-standard-4` is only 40% off on-demand today.
- GCP $300 trial duration, Azure startup credits: not read from the retrieved text.
- Cost-model inputs that are assumptions, not measurements: tokens per chat/synthesis/audit call, 85/100 s/paper for cloud ingest, 1.5x cloud-CPU slowdown, 0.25 h serverless idle tail, 160 judge calls per audit.

## Sources (all retrieved 2026-12-02 unless noted)

Repo: `PIPELINE.md`, `ARCHITECTURE.md`, `HOW_TO_USE.md`, `deploy/README.md`, `deploy/gcp_deploy.sh`, `deploy/gcp_gpu_vm.sh`, `deploy/cloudrun-service.yaml`, `docker-compose.yml`, `docker-compose.gpu.yml`, `Dockerfile`, `cloudbuild.yaml`, `cloudbuild.ollama.yaml`, `research_assistant/config.py`, `shared/llm.py`, `shared/ingestion.py`, `shared/docling_extract.py`, `data/logs/research_assistant.log`, `data/tool_metrics.jsonl`.

GCP: https://cloud.google.com/products/compute/pricing/accelerator-optimized ; https://cloud.google.com/products/compute/pricing/general-purpose ; https://cloud.google.com/compute/gpus-pricing ; https://cloud.google.com/spot-vms/pricing ; https://cloud.google.com/run/pricing ; https://docs.cloud.google.com/run/docs/configuring/services/gpu ; https://docs.cloud.google.com/run/docs/configuring/services/gpu-best-practices ; https://cloud.google.com/storage/pricing ; https://cloud.google.com/compute/disks-image-pricing ; https://cloud.google.com/artifact-registry/pricing ; https://cloud.google.com/vpc/network-pricing ; https://docs.cloud.google.com/storage/docs/cloud-storage-fuse/overview ; https://docs.cloud.google.com/compute/docs/instances/spot ; https://docs.cloud.google.com/compute/resource-usage ; https://cloud.google.com/free

Azure: https://prices.azure.com/api/retail/prices (queried 2026-12-02: Virtual Machines, Azure Container Apps, Storage, Bandwidth, Foundry Models) ; https://azure.microsoft.com/en-us/pricing/details/container-apps/ ; https://azure.microsoft.com/en-us/pricing/details/bandwidth/ ; https://azure.microsoft.com/en-us/free/ ; https://learn.microsoft.com/en-us/azure/container-apps/gpu-serverless-overview ; https://learn.microsoft.com/en-us/azure/container-apps/workload-profiles-overview ; https://learn.microsoft.com/en-us/azure/container-apps/storage-mounts ; https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/ncast4v3-series ; https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nvadsa10v5-series ; https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms ; https://learn.microsoft.com/en-us/azure/quotas/per-vm-quota-requests ; https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure ; https://techcommunity.microsoft.com/blog/appsonazureblog/gemma-4-on-azure-container-apps-serverless-gpu/4511671 ; https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/gemma-4-now-available-in-microsoft-foundry/4510984 (via search result only)

Models/hardware: https://gemma.ai/models/gemma-4/ ; https://huggingface.co/google/gemma-4-E2B-it ; https://ollama.com/library/gemma4 ; https://ollama.com/library/embeddinggemma-2 ; https://ai.google.dev/gemini-api/docs/pricing (-> https://aistudio.google.com/docs/pricing) ; https://docling-project.github.io/docling/usage/gpu/ ; https://www.nvidia.com/en-us/data-center/l4/ ; https://www.nvidia.com/en-us/data-center/tesla-t4/ ; https://www.nvidia.com/en-us/data-center/products/a10-gpu/ ; https://www.nvidia.com/en-us/data-center/a100/
