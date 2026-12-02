#!/usr/bin/env bash
# Deploy Marvin the Citebot to Google Cloud Run (Gen2 + GCS FUSE + optional NVIDIA L4 GPU Ollama).
#
# Default mode (--backend ollama-gpu):
#   Attaches an NVIDIA L4 GPU (24 GB VRAM) sidecar running Ollama with pre-baked
#   Gemma 4 + embeddinggemma-2 (Index v3 multimodal, zero Gemini API key required,
#   scales to zero when idle).
#
# Other modes:
#   --backend ollama-remote --ollama-url https://...  (CPU Cloud Run + external GPU VM/service)
#   --backend gemini                                  (CPU Cloud Run + Gemini API via Secret Manager)
#
# Usage:
#   deploy/gcp_deploy.sh --project MY_PROJECT [options]
#   deploy/gcp_deploy.sh --project MY_PROJECT --dry-run --print-yaml
#
# Run with --help for all options.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TEMPLATE_YAML="${SCRIPT_DIR}/cloudrun-service.yaml"

# ─── Defaults ────────────────────────────────────────────────────────────────
PROJECT_ID="${GCP_PROJECT:-}"
REGION="${GCP_REGION:-us-central1}"
SERVICE_NAME="${GCP_SERVICE:-marvin}"
AR_REPO="${GCP_AR_REPO:-marvin}"
IMAGE_NAME="${GCP_IMAGE_NAME:-marvin}"
OLLAMA_IMAGE_NAME="${GCP_OLLAMA_IMAGE_NAME:-marvin-ollama}"
GCS_BUCKET="${GCP_BUCKET:-}"

# Backend mode: ollama-gpu | ollama-remote | gemini
BACKEND_MODE="${GCP_BACKEND:-ollama-gpu}"

# Ollama GPU / remote settings
OLLAMA_MODEL="${CITATION_LLM_MODEL:-gemma4:e2b}"
OLLAMA_EMBED_MODEL="${CITATION_EMBED_MODEL:-embeddinggemma-2}"
OLLAMA_URL="${GCP_OLLAMA_URL:-}"
OLLAMA_NUM_CTX="${CITATION_CHAT_NUM_CTX:-8192}"
GPU_TYPE="${GCP_GPU_TYPE:-nvidia-l4}"
GPU_ZONAL_REDUNDANCY=0
OLLAMA_CPU="4"
OLLAMA_MEMORY="16Gi"
SKIP_OLLAMA_BUILD=0

# Gemini / optional secrets
GEMINI_SECRET="${GCP_GEMINI_SECRET:-marvin-gemini-api-key}"
APP_PASSWORD_SECRET="${GCP_APP_PASSWORD_SECRET:-}"
OPENALEX_SECRET="${GCP_OPENALEX_SECRET:-}"
S2_SECRET="${GCP_S2_SECRET:-}"
UNPAYWALL_EMAIL_VAL="${UNPAYWALL_EMAIL:-}"

# GROBID & Marvin container sizing
GROBID_IMAGE="${GROBID_DOCKER_IMAGE:-grobid/grobid:0.8.1}"
GROBID_SERVER_URL="http://127.0.0.1:8070"
MARVIN_CPU="2"
MARVIN_MEMORY="4Gi"
GROBID_CPU="1"
GROBID_MEMORY="3Gi"
MIN_INSTANCES="0"
MAX_INSTANCES="1"
WITH_GROBID=1
ALLOW_UNAUTHENTICATED=0
SKIP_BUILD=0
DRY_RUN=0
PRINT_YAML=0
OUTPUT_YAML=""

usage() {
  cat <<'EOF'
Deploy Marvin the Citebot to Google Cloud Run.

Usage:
  deploy/gcp_deploy.sh --project PROJECT_ID [options]

Backend Modes:
  --backend MODE               Inference backend:
                                 ollama-gpu    (default) NVIDIA L4 GPU sidecar running Ollama + Gemma 4
                                 ollama-remote CPU Cloud Run talking to an external Ollama GPU (--ollama-url)
                                 gemini        CPU Cloud Run using hosted Gemini API (Secret Manager)

Ollama / GPU Options:
  --ollama-model MODEL         Gemma 4 / Ollama chat model to bake & serve (default: gemma4:e2b)
  --ollama-embed-model MODEL   Ollama embedding model (default: embeddinggemma-2; Index v3 multimodal)
  --ollama-url URL             External Ollama URL for --backend ollama-remote
  --ollama-num-ctx N           Ollama context window on GPU (default: 8192)
  --gpu-type TYPE              Cloud Run GPU accelerator (default: nvidia-l4)
  --gpu-zonal-redundancy       Require zonal GPU redundancy (default: disabled for standard single-GPU quota)
  --ollama-cpu N               Ollama GPU container vCPUs (default: 4, L4 minimum)
  --ollama-memory SIZE         Ollama GPU container memory (default: 16Gi, L4 minimum)
  --skip-ollama-build          Reuse existing marvin-ollama:latest image (fast code-only redeploys)

General Options:
  --project ID                 GCP project ID (default: $GCP_PROJECT or gcloud config)
  --region REGION              Cloud Run & GCS region (default: us-central1; L4 GPU regions:
                               us-central1, us-east4, europe-west1, europe-west4, asia-southeast1)
  --service NAME               Cloud Run service name (default: marvin)
  --bucket NAME                GCS bucket for persistent /data mount (default: <project>-<service>-data)
  --repo NAME                  Artifact Registry Docker repository name (default: marvin)
  --gemini-secret NAME         Secret Manager secret name for GEMINI_API_KEY (used in --backend gemini)
  --app-password-secret NAME   Optional Secret Manager secret name for APP_PASSWORD
  --openalex-secret NAME       Optional Secret Manager secret name for OPENALEX_API_KEY
  --s2-secret NAME             Optional Secret Manager secret name for S2_API_KEY
  --unpaywall-email EMAIL      Optional contact email for Unpaywall/OpenAlex/Crossref polite pools
  --no-grobid                  Omit GROBID sidecar (faster cold start, regex reference fallback)
  --grobid-image IMAGE         GROBID container image (default: grobid/grobid:0.8.1)
  --grobid-url URL             External GROBID URL (implies --no-grobid)
  --cpu N                      Marvin container vCPUs (default: 2)
  --memory SIZE                Marvin container memory (default: 4Gi)
  --min-instances N            Cloud Run min instances (default: 0; scales to $0 GPU when idle)
  --max-instances N            Cloud Run max instances (default: 1 for GCS FUSE single-writer safety)
  --allow-unauthenticated      Grant roles/run.invoker to allUsers (default: IAM-protected)
  --skip-build                 Skip Cloud Build for both Marvin & Ollama images (use :latest)
  --dry-run                    Print commands without creating or modifying GCP resources
  --print-yaml                 Print the rendered Cloud Run service YAML to stdout
  --output-yaml PATH           Write the rendered Cloud Run service YAML to PATH
  -h, --help                   Show this help message

Examples:
  # Default: Cloud Run NVIDIA L4 GPU + Ollama (gemma4:e2b + embeddinggemma-2) + GROBID
  deploy/gcp_deploy.sh --project PROJECT_ID --region us-central1

  # Cloud Run NVIDIA L4 GPU with a larger Gemma 4 checkpoint, skipping Ollama rebuild on later deploys
  deploy/gcp_deploy.sh --project PROJECT_ID --ollama-model gemma4:e4b --skip-ollama-build

  # Hosted Gemini API (CPU-only, no GPU needed)
  deploy/gcp_deploy.sh --project PROJECT_ID --backend gemini
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND_MODE="$2"; shift 2 ;;
    --ollama-model) OLLAMA_MODEL="$2"; shift 2 ;;
    --ollama-embed-model) OLLAMA_EMBED_MODEL="$2"; shift 2 ;;
    --ollama-url) OLLAMA_URL="$2"; shift 2 ;;
    --ollama-num-ctx) OLLAMA_NUM_CTX="$2"; shift 2 ;;
    --gpu-type) GPU_TYPE="$2"; shift 2 ;;
    --gpu-zonal-redundancy) GPU_ZONAL_REDUNDANCY=1; shift ;;
    --ollama-cpu) OLLAMA_CPU="$2"; shift 2 ;;
    --ollama-memory) OLLAMA_MEMORY="$2"; shift 2 ;;
    --skip-ollama-build) SKIP_OLLAMA_BUILD=1; shift ;;
    --project) PROJECT_ID="$2"; shift 2 ;;
    --region) REGION="$2"; shift 2 ;;
    --service) SERVICE_NAME="$2"; shift 2 ;;
    --bucket) GCS_BUCKET="$2"; shift 2 ;;
    --repo) AR_REPO="$2"; shift 2 ;;
    --gemini-secret) GEMINI_SECRET="$2"; shift 2 ;;
    --app-password-secret) APP_PASSWORD_SECRET="$2"; shift 2 ;;
    --openalex-secret) OPENALEX_SECRET="$2"; shift 2 ;;
    --s2-secret) S2_SECRET="$2"; shift 2 ;;
    --unpaywall-email) UNPAYWALL_EMAIL_VAL="$2"; shift 2 ;;
    --no-grobid) WITH_GROBID=0; shift ;;
    --grobid-image) GROBID_IMAGE="$2"; shift 2 ;;
    --grobid-url) GROBID_SERVER_URL="$2"; WITH_GROBID=0; shift 2 ;;
    --cpu) MARVIN_CPU="$2"; shift 2 ;;
    --memory) MARVIN_MEMORY="$2"; shift 2 ;;
    --min-instances) MIN_INSTANCES="$2"; shift 2 ;;
    --max-instances) MAX_INSTANCES="$2"; shift 2 ;;
    --allow-unauthenticated) ALLOW_UNAUTHENTICATED=1; shift ;;
    --skip-build) SKIP_BUILD=1; SKIP_OLLAMA_BUILD=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --print-yaml) PRINT_YAML=1; shift ;;
    --output-yaml) OUTPUT_YAML="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# ─── Preflight validation ────────────────────────────────────────────────────
case "${BACKEND_MODE}" in
  ollama-gpu|ollama-remote|gemini) ;;
  *)
    echo "Error: invalid --backend '${BACKEND_MODE}' (expected ollama-gpu, ollama-remote, or gemini)." >&2
    exit 2
    ;;
esac

if ! command -v gcloud >/dev/null 2>&1; then
  echo "Error: gcloud CLI is not installed or not on PATH." >&2
  echo "Install it from: https://cloud.google.com/sdk/docs/install" >&2
  exit 1
fi

if [[ -z "${PROJECT_ID}" ]]; then
  PROJECT_ID="$(gcloud config get-value project 2>/dev/null || true)"
  if [[ "${PROJECT_ID}" == "(unset)" ]]; then
    PROJECT_ID=""
  fi
fi

if [[ -z "${PROJECT_ID}" ]]; then
  echo "Error: GCP project ID not specified. Pass --project PROJECT_ID or run 'gcloud config set project PROJECT_ID'." >&2
  exit 1
fi

if [[ "${BACKEND_MODE}" == "ollama-remote" ]]; then
  if [[ -z "${OLLAMA_URL}" || "${OLLAMA_URL}" =~ ^https?://(127\.0\.0\.1|localhost)(:|/|$) ]]; then
    echo "Error: --backend ollama-remote requires a non-loopback --ollama-url pointing to your GPU Ollama endpoint." >&2
    exit 2
  fi
fi

if [[ "${BACKEND_MODE}" == "ollama-gpu" ]]; then
  case "${REGION}" in
    us-central1|us-east4|europe-west1|europe-west4|asia-southeast1) ;;
    *)
      echo "Note: verify that Cloud Run GPU (${GPU_TYPE}) is available in region '${REGION}' (common L4 regions: us-central1, us-east4, europe-west1, europe-west4, asia-southeast1)." >&2
      ;;
  esac
fi

if ! [[ "${MIN_INSTANCES}" =~ ^[0-9]+$ && "${MAX_INSTANCES}" =~ ^[0-9]+$ ]] || (( MAX_INSTANCES < 1 )) || (( MIN_INSTANCES > MAX_INSTANCES )); then
  echo "Error: invalid instance bounds (--min-instances=${MIN_INSTANCES}, --max-instances=${MAX_INSTANCES})." >&2
  exit 1
fi

if (( MAX_INSTANCES > 1 )); then
  echo "Warning: --max-instances=${MAX_INSTANCES} with GCS FUSE may allow concurrent writes to LanceDB/JSON manifests. Use --max-instances=1 unless using a remote object-store LanceDB URI." >&2
fi

if [[ -z "${GCS_BUCKET}" ]]; then
  GCS_BUCKET="$(printf '%s-%s-data' "${PROJECT_ID}" "${SERVICE_NAME}" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-')"
fi

if [[ ! -f "${TEMPLATE_YAML}" ]]; then
  echo "Error: Cloud Run service template not found at ${TEMPLATE_YAML}" >&2
  exit 1
fi

SA_NAME="${SERVICE_NAME}-runner"
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

if [[ "${SKIP_BUILD}" -eq 1 ]]; then
  IMAGE_TAG="latest"
else
  if command -v git >/dev/null 2>&1 && git -C "${REPO_ROOT}" rev-parse --short HEAD >/dev/null 2>&1; then
    IMAGE_TAG="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"
  else
    IMAGE_TAG="$(date -u +%Y%m%d%H%M%S)"
  fi
fi
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/${IMAGE_NAME}:${IMAGE_TAG}"

if [[ "${SKIP_OLLAMA_BUILD}" -eq 1 ]]; then
  OLLAMA_IMAGE_TAG="latest"
else
  # Tag the Ollama image by model slug so model switches are immediately visible in Artifact Registry.
  OLLAMA_IMAGE_TAG="$(printf '%s' "${OLLAMA_MODEL}" | tr '[:upper:]:/' '[:lower:]--' | tr -cd 'a-z0-9._-')"
  [[ -z "${OLLAMA_IMAGE_TAG}" ]] && OLLAMA_IMAGE_TAG="latest"
fi
OLLAMA_IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/${OLLAMA_IMAGE_NAME}:${OLLAMA_IMAGE_TAG}"

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

# ─── Step 1: Enable required GCP APIs ────────────────────────────────────────
echo "==> [1/7] Enabling required Google Cloud APIs in project ${PROJECT_ID} (backend=${BACKEND_MODE})"
run_cmd gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com \
  storage.googleapis.com \
  --project="${PROJECT_ID}"

# ─── Step 2: Artifact Registry repository ────────────────────────────────────
echo "==> [2/7] Ensuring Artifact Registry repository ${AR_REPO} (${REGION})"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  run_cmd gcloud artifacts repositories create "${AR_REPO}" \
    --repository-format=docker \
    --location="${REGION}" \
    --description="Marvin the Citebot container images" \
    --project="${PROJECT_ID}"
elif ! gcloud artifacts repositories describe "${AR_REPO}" --location="${REGION}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${AR_REPO}" \
    --repository-format=docker \
    --location="${REGION}" \
    --description="Marvin the Citebot container images" \
    --project="${PROJECT_ID}"
else
  echo "    Artifact Registry repository '${AR_REPO}' already exists."
fi

# ─── Step 3: Dedicated least-privilege Service Account ───────────────────────
echo "==> [3/7] Ensuring service account ${SA_EMAIL}"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  run_cmd gcloud iam service-accounts create "${SA_NAME}" \
    --display-name="Marvin Cloud Run Runtime (${SERVICE_NAME})" \
    --project="${PROJECT_ID}"
elif ! gcloud iam service-accounts describe "${SA_EMAIL}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud iam service-accounts create "${SA_NAME}" \
    --display-name="Marvin Cloud Run Runtime (${SERVICE_NAME})" \
    --project="${PROJECT_ID}"
else
  echo "    Service account '${SA_EMAIL}' already exists."
fi

# ─── Step 4: Persistent GCS bucket for /data (GCS FUSE) ──────────────────────
echo "==> [4/7] Ensuring GCS data bucket gs://${GCS_BUCKET} (${REGION})"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  run_cmd gcloud storage buckets create "gs://${GCS_BUCKET}" \
    --location="${REGION}" \
    --uniform-bucket-level-access \
    --project="${PROJECT_ID}"
elif ! gcloud storage buckets describe "gs://${GCS_BUCKET}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${GCS_BUCKET}" \
    --location="${REGION}" \
    --uniform-bucket-level-access \
    --project="${PROJECT_ID}"
else
  echo "    Bucket 'gs://${GCS_BUCKET}' already exists."
fi

run_cmd gcloud storage buckets add-iam-policy-binding "gs://${GCS_BUCKET}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.objectAdmin" \
  --project="${PROJECT_ID}"

# ─── Step 5: Secret Manager validation & scoped IAM bindings ─────────────────
echo "==> [5/7] Checking Secret Manager bindings"
SECRETS_TO_BIND=()
if [[ "${BACKEND_MODE}" == "gemini" ]]; then
  SECRETS_TO_BIND+=("${GEMINI_SECRET}")
fi
[[ -n "${APP_PASSWORD_SECRET}" ]] && SECRETS_TO_BIND+=("${APP_PASSWORD_SECRET}")
[[ -n "${OPENALEX_SECRET}" ]] && SECRETS_TO_BIND+=("${OPENALEX_SECRET}")
[[ -n "${S2_SECRET}" ]] && SECRETS_TO_BIND+=("${S2_SECRET}")

if [[ "${#SECRETS_TO_BIND[@]}" -eq 0 ]]; then
  echo "    No Secret Manager secrets required for backend '${BACKEND_MODE}'."
else
  for sec in "${SECRETS_TO_BIND[@]}"; do
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      if ! gcloud secrets describe "${sec}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
        echo "Error: Secret Manager secret '${sec}' does not exist in project '${PROJECT_ID}'." >&2
        echo "Create it securely (without putting the value on the command line) with:" >&2
        echo "  printf '%s' \"\$SECRET_VALUE\" | gcloud secrets create ${sec} --data-file=- --replication-policy=automatic --project=${PROJECT_ID}" >&2
        exit 1
      fi
    fi
    run_cmd gcloud secrets add-iam-policy-binding "${sec}" \
      --member="serviceAccount:${SA_EMAIL}" \
      --role="roles/secretmanager.secretAccessor" \
      --project="${PROJECT_ID}"
  done
fi

# ─── Step 6: Build & push container image(s) via Cloud Build ─────────────────
if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  echo "==> [6/7] Building Marvin container image ${IMAGE_URI} via Cloud Build"
  run_cmd gcloud builds submit "${REPO_ROOT}" \
    --config="${REPO_ROOT}/cloudbuild.yaml" \
    --region="${REGION}" \
    --substitutions="_REGION=${REGION},_AR_REPO=${AR_REPO},_IMAGE_NAME=${IMAGE_NAME},_TAG=${IMAGE_TAG}" \
    --project="${PROJECT_ID}"
else
  echo "==> [6/7] Skipping Marvin Cloud Build (--skip-build); using ${IMAGE_URI}"
fi

if [[ "${BACKEND_MODE}" == "ollama-gpu" ]]; then
  if [[ "${SKIP_OLLAMA_BUILD}" -eq 0 ]]; then
    echo "==> [6b/7] Building pre-baked Ollama GPU image ${OLLAMA_IMAGE_URI} (${OLLAMA_MODEL} + ${OLLAMA_EMBED_MODEL})"
    run_cmd gcloud builds submit "${REPO_ROOT}" \
      --config="${REPO_ROOT}/cloudbuild.ollama.yaml" \
      --region="${REGION}" \
      --substitutions="_REGION=${REGION},_AR_REPO=${AR_REPO},_OLLAMA_IMAGE_NAME=${OLLAMA_IMAGE_NAME},_OLLAMA_MODEL=${OLLAMA_MODEL},_OLLAMA_EMBED_MODEL=${OLLAMA_EMBED_MODEL},_TAG=${OLLAMA_IMAGE_TAG}" \
      --project="${PROJECT_ID}"
  else
    echo "==> [6b/7] Skipping Ollama GPU image build (--skip-ollama-build); using ${OLLAMA_IMAGE_URI}"
  fi
fi

# ─── Step 7: Render Cloud Run YAML & deploy ──────────────────────────────────
echo "==> [7/7] Rendering Cloud Run service spec and deploying ${SERVICE_NAME}"

GPU_ANNOTATIONS_BLOCK=""
NODE_SELECTOR_BLOCK=""
BACKEND_ENV_BLOCK=""
OLLAMA_SIDECAR_BLOCK=""

if [[ "${BACKEND_MODE}" == "ollama-gpu" ]]; then
  ZONAL_DISABLED="true"
  [[ "${GPU_ZONAL_REDUNDANCY}" -eq 1 ]] && ZONAL_DISABLED="false"
  GPU_ANNOTATIONS_BLOCK="$(cat <<EOF
        run.googleapis.com/cpu-throttling: "false"
        run.googleapis.com/gpu-zonal-redundancy-disabled: "${ZONAL_DISABLED}"
EOF
)"
  NODE_SELECTOR_BLOCK="$(cat <<EOF
      nodeSelector:
        run.googleapis.com/accelerator: ${GPU_TYPE}
EOF
)"
  BACKEND_ENV_BLOCK="$(cat <<EOF
            - name: LLM_BACKEND
              value: "ollama"
            - name: CITATION_EMBED_BACKEND
              value: "ollama"
            - name: CITATION_LLM_MODEL
              value: "${OLLAMA_MODEL}"
            - name: CITATION_CHAT_MODEL
              value: "${OLLAMA_MODEL}"
            - name: CITATION_EMBED_MODEL
              value: "${OLLAMA_EMBED_MODEL}"
            - name: CITATION_INDEX_VERSION
              value: "3"
            - name: CITATION_CHAT_NUM_CTX
              value: "${OLLAMA_NUM_CTX}"
            - name: CITATION_TASK_NUM_CTX
              value: "${OLLAMA_NUM_CTX}"
            - name: OLLAMA_HOST
              value: "http://127.0.0.1:11434"
EOF
)"
  OLLAMA_SIDECAR_BLOCK="$(cat <<EOF
        - name: ollama
          image: ${OLLAMA_IMAGE_URI}
          resources:
            limits:
              cpu: "${OLLAMA_CPU}"
              memory: "${OLLAMA_MEMORY}"
              nvidia.com/gpu: "1"
          env:
            - name: OLLAMA_HOST
              value: "0.0.0.0:11434"
            - name: OLLAMA_KEEP_ALIVE
              value: "-1"
            - name: OLLAMA_FLASH_ATTENTION
              value: "1"
            - name: OLLAMA_NUM_PARALLEL
              value: "2"
            - name: OLLAMA_MAX_LOADED_MODELS
              value: "2"
          startupProbe:
            httpGet:
              path: /api/tags
              port: 11434
            initialDelaySeconds: 5
            periodSeconds: 5
            timeoutSeconds: 3
            failureThreshold: 36
          livenessProbe:
            httpGet:
              path: /api/tags
              port: 11434
            periodSeconds: 30
            timeoutSeconds: 5
            failureThreshold: 3
EOF
)"
elif [[ "${BACKEND_MODE}" == "ollama-remote" ]]; then
  BACKEND_ENV_BLOCK="$(cat <<EOF
            - name: LLM_BACKEND
              value: "ollama"
            - name: CITATION_EMBED_BACKEND
              value: "ollama"
            - name: CITATION_LLM_MODEL
              value: "${OLLAMA_MODEL}"
            - name: CITATION_CHAT_MODEL
              value: "${OLLAMA_MODEL}"
            - name: CITATION_EMBED_MODEL
              value: "${OLLAMA_EMBED_MODEL}"
            - name: CITATION_INDEX_VERSION
              value: "3"
            - name: CITATION_CHAT_NUM_CTX
              value: "${OLLAMA_NUM_CTX}"
            - name: CITATION_TASK_NUM_CTX
              value: "${OLLAMA_NUM_CTX}"
            - name: OLLAMA_HOST
              value: "${OLLAMA_URL}"
EOF
)"
else
  BACKEND_ENV_BLOCK="$(cat <<EOF
            - name: LLM_BACKEND
              value: "openai"
            - name: CITATION_EMBED_BACKEND
              value: "openai"
            - name: CITATION_EMBED_MODEL
              value: "gemini-embedding-001"
            - name: CITATION_INDEX_VERSION
              value: "4"
            - name: GEMINI_API_KEY
              valueFrom:
                secretKeyRef:
                  name: ${GEMINI_SECRET}
                  key: latest
EOF
)"
fi

OPTIONAL_ENV_BLOCK=""
if [[ -n "${UNPAYWALL_EMAIL_VAL}" ]]; then
  OPTIONAL_ENV_BLOCK+="            - name: UNPAYWALL_EMAIL"$'\n'
  OPTIONAL_ENV_BLOCK+="              value: \"${UNPAYWALL_EMAIL_VAL}\""$'\n'
fi
if [[ -n "${APP_PASSWORD_SECRET}" ]]; then
  OPTIONAL_ENV_BLOCK+="            - name: APP_PASSWORD"$'\n'
  OPTIONAL_ENV_BLOCK+="              valueFrom:"$'\n'
  OPTIONAL_ENV_BLOCK+="                secretKeyRef:"$'\n'
  OPTIONAL_ENV_BLOCK+="                  name: ${APP_PASSWORD_SECRET}"$'\n'
  OPTIONAL_ENV_BLOCK+="                  key: latest"$'\n'
fi
if [[ -n "${OPENALEX_SECRET}" ]]; then
  OPTIONAL_ENV_BLOCK+="            - name: OPENALEX_API_KEY"$'\n'
  OPTIONAL_ENV_BLOCK+="              valueFrom:"$'\n'
  OPTIONAL_ENV_BLOCK+="                secretKeyRef:"$'\n'
  OPTIONAL_ENV_BLOCK+="                  name: ${OPENALEX_SECRET}"$'\n'
  OPTIONAL_ENV_BLOCK+="                  key: latest"$'\n'
fi
if [[ -n "${S2_SECRET}" ]]; then
  OPTIONAL_ENV_BLOCK+="            - name: S2_API_KEY"$'\n'
  OPTIONAL_ENV_BLOCK+="              valueFrom:"$'\n'
  OPTIONAL_ENV_BLOCK+="                secretKeyRef:"$'\n'
  OPTIONAL_ENV_BLOCK+="                  name: ${S2_SECRET}"$'\n'
  OPTIONAL_ENV_BLOCK+="                  key: latest"$'\n'
fi

GROBID_SIDECAR_BLOCK=""
if [[ "${WITH_GROBID}" -eq 1 ]]; then
  GROBID_SIDECAR_BLOCK="$(cat <<EOF
        - name: grobid
          image: ${GROBID_IMAGE}
          resources:
            limits:
              cpu: "${GROBID_CPU}"
              memory: "${GROBID_MEMORY}"
          startupProbe:
            httpGet:
              path: /api/isalive
              port: 8070
            initialDelaySeconds: 15
            periodSeconds: 10
            timeoutSeconds: 5
            failureThreshold: 18
EOF
)"
fi

if [[ -n "${OUTPUT_YAML}" ]]; then
  RENDERED_YAML="${OUTPUT_YAML}"
  mkdir -p "$(dirname "${RENDERED_YAML}")"
else
  RENDERED_YAML="$(mktemp "${TMPDIR:-/tmp}/marvin-cloudrun-XXXXXX.yaml")"
  trap 'rm -f "${RENDERED_YAML}"' EXIT
fi

{
  while IFS= read -r line || [[ -n "${line}" ]]; do
    case "${line}" in
      "__GPU_ANNOTATIONS_BLOCK__")
        [[ -n "${GPU_ANNOTATIONS_BLOCK}" ]] && printf '%s\n' "${GPU_ANNOTATIONS_BLOCK}"
        continue
        ;;
      "__NODE_SELECTOR_BLOCK__")
        [[ -n "${NODE_SELECTOR_BLOCK}" ]] && printf '%s\n' "${NODE_SELECTOR_BLOCK}"
        continue
        ;;
      "__BACKEND_ENV_BLOCK__")
        [[ -n "${BACKEND_ENV_BLOCK}" ]] && printf '%s\n' "${BACKEND_ENV_BLOCK}"
        continue
        ;;
      "__OPTIONAL_ENV_BLOCK__")
        [[ -n "${OPTIONAL_ENV_BLOCK}" ]] && printf '%s' "${OPTIONAL_ENV_BLOCK}"
        continue
        ;;
      "__OLLAMA_SIDECAR_BLOCK__")
        [[ -n "${OLLAMA_SIDECAR_BLOCK}" ]] && printf '%s\n' "${OLLAMA_SIDECAR_BLOCK}"
        continue
        ;;
      "__GROBID_SIDECAR_BLOCK__")
        [[ -n "${GROBID_SIDECAR_BLOCK}" ]] && printf '%s\n' "${GROBID_SIDECAR_BLOCK}"
        continue
        ;;
    esac
    line="${line//__SERVICE_NAME__/${SERVICE_NAME}}"
    line="${line//__BACKEND_MODE__/${BACKEND_MODE}}"
    line="${line//__REGION__/${REGION}}"
    line="${line//__MIN_INSTANCES__/${MIN_INSTANCES}}"
    line="${line//__MAX_INSTANCES__/${MAX_INSTANCES}}"
    line="${line//__SERVICE_ACCOUNT__/${SA_EMAIL}}"
    line="${line//__IMAGE_URI__/${IMAGE_URI}}"
    line="${line//__MARVIN_CPU__/${MARVIN_CPU}}"
    line="${line//__MARVIN_MEMORY__/${MARVIN_MEMORY}}"
    line="${line//__GROBID_SERVER__/${GROBID_SERVER_URL}}"
    line="${line//__GCS_BUCKET__/${GCS_BUCKET}}"
    printf '%s\n' "${line}"
  done < "${TEMPLATE_YAML}"
} > "${RENDERED_YAML}"

if [[ "${PRINT_YAML}" -eq 1 ]]; then
  echo "--- Rendered Cloud Run Service YAML ---"
  cat "${RENDERED_YAML}"
  echo "--- End Rendered YAML ---"
fi

run_cmd gcloud run services replace "${RENDERED_YAML}" \
  --region="${REGION}" \
  --project="${PROJECT_ID}"

if [[ "${ALLOW_UNAUTHENTICATED}" -eq 1 ]]; then
  echo "==> Granting public invoker access (--allow-unauthenticated)"
  run_cmd gcloud run services add-iam-policy-binding "${SERVICE_NAME}" \
    --region="${REGION}" \
    --member="allUsers" \
    --role="roles/run.invoker" \
    --project="${PROJECT_ID}"
else
  echo "==> Service kept IAM-authenticated (pass --allow-unauthenticated for public access, or use 'gcloud run services proxy')."
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" --region="${REGION}" --project="${PROJECT_ID}" --format='value(status.url)')"
  echo ""
  echo "Deployment complete!"
  echo "  Backend:     ${BACKEND_MODE}"
  echo "  Service URL: ${SERVICE_URL}"
  if [[ "${BACKEND_MODE}" == "ollama-gpu" ]]; then
    echo "  GPU Models:  ${OLLAMA_MODEL} + ${OLLAMA_EMBED_MODEL} (${GPU_TYPE})"
  fi
  if [[ "${ALLOW_UNAUTHENTICATED}" -eq 0 ]]; then
    echo "  Local IAM proxy: gcloud run services proxy ${SERVICE_NAME} --region=${REGION} --project=${PROJECT_ID}"
  fi
else
  echo ""
  echo "Dry run complete (no GCP resources were created or modified)."
fi
