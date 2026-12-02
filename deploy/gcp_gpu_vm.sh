#!/usr/bin/env bash
# Provision a Compute Engine NVIDIA L4 GPU VM (g2-standard-4) for Marvin + Ollama (Gemma 4).
#
# Use this when you prefer a persistent GPU VM (fast local SSD for LanceDB,
# uninterrupted overnight corpus rebuilds, optional Spot VM discount) instead of
# serverless Cloud Run GPU (deploy/gcp_deploy.sh --backend ollama-gpu).
#
# Usage:
#   deploy/gcp_gpu_vm.sh --project MY_PROJECT [options]
#   deploy/gcp_gpu_vm.sh --project MY_PROJECT --dry-run

set -euo pipefail

PROJECT_ID="${GCP_PROJECT:-}"
ZONE="${GCP_ZONE:-us-central1-a}"
VM_NAME="${GCP_VM_NAME:-marvin-gpu}"
MACHINE_TYPE="${GCP_MACHINE_TYPE:-g2-standard-4}"
DISK_SIZE="${GCP_DISK_SIZE:-150GB}"
DISK_TYPE="${GCP_DISK_TYPE:-pd-ssd}"
IMAGE_FAMILY="${GCP_VM_IMAGE_FAMILY:-common-cu124-ubuntu-2204-py310}"
IMAGE_PROJECT="${GCP_VM_IMAGE_PROJECT:-deeplearning-platform-release}"
OLLAMA_MODEL="gemma4:e2b"
OLLAMA_EMBED_MODEL="embeddinggemma-2"
SPOT=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Provision a Google Compute Engine NVIDIA L4 GPU VM for Marvin + Ollama (Gemma 4).

Usage:
  deploy/gcp_gpu_vm.sh --project PROJECT_ID [options]

Options:
  --project ID            GCP project ID (default: $GCP_PROJECT or gcloud config)
  --zone ZONE             GCE zone with L4 GPU capacity (default: us-central1-a)
  --name NAME             VM instance name (default: marvin-gpu)
  --machine-type TYPE     GCE GPU machine type (default: g2-standard-4 = 1x NVIDIA L4 24GB)
  --disk-size SIZE        Boot/data SSD size (default: 150GB)
  --ollama-model MODEL    Ollama chat model to pull (default: gemma4:e2b)
  --spot                  Use Spot/preemptible provisioning for lower GPU cost
  --dry-run               Print gcloud commands without creating the VM
  -h, --help              Show this help message

Security:
  Marvin, Ollama, and GROBID bind to 127.0.0.1 only on the VM (no public ports).
  Access the UI securely over an SSH/IAP tunnel:
    gcloud compute ssh marvin-gpu --zone=us-central1-a --project=PROJECT_ID -- -L 8501:127.0.0.1:8501
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project) PROJECT_ID="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --name) VM_NAME="$2"; shift 2 ;;
    --machine-type) MACHINE_TYPE="$2"; shift 2 ;;
    --disk-size) DISK_SIZE="$2"; shift 2 ;;
    --ollama-model) OLLAMA_MODEL="$2"; shift 2 ;;
    --spot) SPOT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! command -v gcloud >/dev/null 2>&1; then
  echo "Error: gcloud CLI is not installed or not on PATH." >&2
  exit 1
fi

if [[ -z "${PROJECT_ID}" ]]; then
  PROJECT_ID="$(gcloud config get-value project 2>/dev/null || true)"
  [[ "${PROJECT_ID}" == "(unset)" ]] && PROJECT_ID=""
fi

if [[ -z "${PROJECT_ID}" ]]; then
  echo "Error: GCP project ID not specified. Pass --project PROJECT_ID." >&2
  exit 1
fi

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

echo "==> [1/2] Enabling Compute Engine API in project ${PROJECT_ID}"
run_cmd gcloud services enable compute.googleapis.com --project="${PROJECT_ID}"

CREATE_ARGS=(
  gcloud compute instances create "${VM_NAME}"
  --project="${PROJECT_ID}"
  --zone="${ZONE}"
  --machine-type="${MACHINE_TYPE}"
  --maintenance-policy=TERMINATE
  --accelerator=count=1,type=nvidia-l4
  --image-family="${IMAGE_FAMILY}"
  --image-project="${IMAGE_PROJECT}"
  --boot-disk-size="${DISK_SIZE}"
  --boot-disk-type="${DISK_TYPE}"
  --metadata=install-nvidia-driver=True
  --labels=app=marvin,runtime=ollama-gpu
  --scopes=cloud-platform
)

if [[ "${SPOT}" -eq 1 ]]; then
  CREATE_ARGS+=(--provisioning-model=SPOT --instance-termination-action=STOP)
fi

echo "==> [2/2] Creating GPU VM ${VM_NAME} (${MACHINE_TYPE}, 1x nvidia-l4) in ${ZONE}"
run_cmd "${CREATE_ARGS[@]}"

cat <<EOF

Next steps once ${VM_NAME} finishes booting (1-2 min for NVIDIA driver init):

  1. Copy your repo (or git clone it) onto the VM:
       gcloud compute scp --recurse . ${VM_NAME}:~/marvin --zone=${ZONE} --project=${PROJECT_ID}

  2. SSH in, start Marvin + Ollama GPU + GROBID, and pull the models:
       gcloud compute ssh ${VM_NAME} --zone=${ZONE} --project=${PROJECT_ID} -- -L 8501:127.0.0.1:8501
       # Inside the VM:
       cd ~/marvin
       CITATION_LLM_MODEL=${OLLAMA_MODEL} CITATION_CHAT_MODEL=${OLLAMA_MODEL} \\
         docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
       docker exec marvin-ollama ollama pull "$OLLAMA_MODEL"
       docker exec marvin-ollama ollama pull "$OLLAMA_EMBED_MODEL"

  3. Open http://127.0.0.1:8501 in your local browser (tunneled securely over SSH).
  4. Stop the VM when idle to pause GPU billing:
       gcloud compute instances stop ${VM_NAME} --zone=${ZONE} --project=${PROJECT_ID}
EOF
