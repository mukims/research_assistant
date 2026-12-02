#!/usr/bin/env bash
# Provision and manage a scheduled GCE CPU VM running Marvin with Vertex AI Gemma 4 26B MaaS
# and local CPU embeddinggemma-2 (LanceDB Index v3), behind Caddy automatic HTTPS.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

PROJECT_ID=""
TIMEZONE=""
ZONE="europe-west1-b"
VM_NAME="marvin-cpu"
MACHINE_TYPE="e2-highmem-16"
DATA_DISK_SIZE="50GB"
DOMAIN="marvin-the-citebot.duckdns.org"
START_TIME="12:00"
STOP_TIME="22:00"
DAYS="MON-FRI"
APP_PASSWORD_SECRET="marvin-app-password"
OPENALEX_SECRET=""
S2_SECRET=""
UNPAYWALL_EMAIL="${UNPAYWALL_EMAIL:-}"
AR_REPO="marvin"
DRY_RUN=0
REDEPLOY=0
RESIZE_TYPE=""

usage() {
  cat <<'EOF'
Provision or manage the scheduled GCE CPU VM for Marvin + Vertex AI Gemma 4 26B MaaS.

Usage:
  deploy/gcp_cpu_vm.sh --project PROJECT_ID --timezone TZ [options]
  deploy/gcp_cpu_vm.sh --project PROJECT_ID --redeploy [--zone ZONE] [--name NAME]
  deploy/gcp_cpu_vm.sh --project PROJECT_ID --resize MACHINE_TYPE [--zone ZONE] [--name NAME]

Required (provisioning):
  --project ID                  GCP project ID
  --timezone TZ                 IANA timezone for start/stop schedule (e.g. Europe/London)

Options:
  --zone ZONE                   GCE zone (default: europe-west1-b)
  --name NAME                   VM name prefix (default: marvin-cpu)
  --machine-type TYPE           GCE machine type (default: e2-highmem-16)
  --data-disk-size SIZE         Persistent data disk size (default: 50GB)
  --domain HOST                 Public HTTPS hostname (default: marvin-the-citebot.duckdns.org)
  --start HH:MM                 Daily schedule start time (default: 12:00)
  --stop HH:MM                  Daily schedule stop time (default: 22:00)
  --days DAYS                   Cron day-of-week spec (default: MON-FRI)
  --app-password-secret NAME    Secret Manager name for APP_PASSWORD (default: marvin-app-password)
  --openalex-secret NAME        Optional Secret Manager name for OPENALEX_API_KEY
  --s2-secret NAME              Optional Secret Manager name for S2_API_KEY
  --unpaywall-email EMAIL       Optional contact email for scholarly API polite pools
  --redeploy                    Rebuild container via Cloud Build and restart stack on VM
  --resize TYPE                 Stop VM, change machine type to TYPE, and start VM
  --dry-run                     Print gcloud commands without executing them
  -h, --help                    Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project) PROJECT_ID="${2:-}"; shift 2 ;;
    --timezone) TIMEZONE="${2:-}"; shift 2 ;;
    --zone) ZONE="${2:-}"; shift 2 ;;
    --name) VM_NAME="${2:-}"; shift 2 ;;
    --machine-type) MACHINE_TYPE="${2:-}"; shift 2 ;;
    --data-disk-size) DATA_DISK_SIZE="${2:-}"; shift 2 ;;
    --domain) DOMAIN="${2:-}"; shift 2 ;;
    --start) START_TIME="${2:-}"; shift 2 ;;
    --stop) STOP_TIME="${2:-}"; shift 2 ;;
    --days) DAYS="${2:-}"; shift 2 ;;
    --app-password-secret) APP_PASSWORD_SECRET="${2:-}"; shift 2 ;;
    --openalex-secret) OPENALEX_SECRET="${2:-}"; shift 2 ;;
    --s2-secret) S2_SECRET="${2:-}"; shift 2 ;;
    --unpaywall-email) UNPAYWALL_EMAIL="${2:-}"; shift 2 ;;
    --redeploy) REDEPLOY=1; shift ;;
    --resize) RESIZE_TYPE="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Error: Unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${PROJECT_ID}" ]]; then
  echo "Error: --project is required." >&2
  exit 2
fi

if [[ "${REDEPLOY}" -eq 0 && -z "${RESIZE_TYPE}" && -z "${TIMEZONE}" ]]; then
  echo "Error: --timezone is required (e.g. --timezone Europe/London)." >&2
  exit 2
fi

if ! command -v gcloud >/dev/null 2>&1; then
  echo "Error: gcloud CLI is not installed or not on PATH." >&2
  exit 1
fi

REGION="${ZONE%-*}"
SA_NAME="${VM_NAME}-sa"
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
DISK_NAME="${VM_NAME}-data"
ADDRESS_NAME="${VM_NAME}-ip"
FIREWALL_RULE="allow-${VM_NAME}-https"
NETWORK_TAG="${VM_NAME}-https"
SCHEDULE_NAME="${VM_NAME}-schedule"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/marvin:latest"

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

resource_exists() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    return 1
  fi
  "$@" >/dev/null 2>&1
}

to_cron() {
  local hhmm="$1" days_spec="$2"
  local hh="${hhmm%%:*}" mm="${hhmm##*:}"
  if [[ "${hh}" == "${hhmm}" || ! "${hh}" =~ ^[0-9]{1,2}$ || ! "${mm}" =~ ^[0-9]{1,2}$ ]]; then
    echo "Error: Invalid HH:MM time '${hhmm}'." >&2
    exit 2
  fi
  printf '%d %d * * %s' "$((10#${mm}))" "$((10#${hh}))" "${days_spec}"
}

build_metadata_kv() {
  local kv="marvin-image=${IMAGE_URI},marvin-domain=${DOMAIN},vertex-project=${PROJECT_ID},app-password-secret=${APP_PASSWORD_SECRET}"
  [[ -n "${OPENALEX_SECRET}" ]] && kv="${kv},openalex-secret=${OPENALEX_SECRET}"
  [[ -n "${S2_SECRET}" ]] && kv="${kv},s2-secret=${S2_SECRET}"
  [[ -n "${UNPAYWALL_EMAIL}" ]] && kv="${kv},unpaywall-email=${UNPAYWALL_EMAIL}"
  printf '%s' "${kv}"
}

# ─── Action: --resize ────────────────────────────────────────────────────────
if [[ -n "${RESIZE_TYPE}" ]]; then
  echo "==> Resizing ${VM_NAME} in ${ZONE} to ${RESIZE_TYPE}"
  run_cmd gcloud compute instances stop "${VM_NAME}" --zone="${ZONE}" --project="${PROJECT_ID}"
  run_cmd gcloud compute instances set-machine-type "${VM_NAME}" \
    --machine-type="${RESIZE_TYPE}" --zone="${ZONE}" --project="${PROJECT_ID}"
  run_cmd gcloud compute instances start "${VM_NAME}" --zone="${ZONE}" --project="${PROJECT_ID}"
  exit 0
fi

# ─── Action: --redeploy ──────────────────────────────────────────────────────
if [[ "${REDEPLOY}" -eq 1 ]]; then
  echo "==> Building latest Marvin image into ${IMAGE_URI}"
  run_cmd gcloud builds submit "${REPO_ROOT}" \
    --config="${REPO_ROOT}/cloudbuild.yaml" \
    --project="${PROJECT_ID}" \
    --substitutions="_REGION=${REGION},_AR_REPO=${AR_REPO},_IMAGE_NAME=marvin,_TAG=latest"
  run_cmd gcloud compute instances add-metadata "${VM_NAME}" \
    --zone="${ZONE}" \
    --project="${PROJECT_ID}" \
    --metadata-from-file="startup-script=${REPO_ROOT}/deploy/vm-startup.sh,marvin-compose=${REPO_ROOT}/docker-compose.vm.yml,marvin-caddyfile=${REPO_ROOT}/deploy/Caddyfile" \
    --metadata="$(build_metadata_kv)"
  echo "==> Restarting container stack on ${VM_NAME}"
  run_cmd gcloud compute ssh "${VM_NAME}" --zone="${ZONE}" --project="${PROJECT_ID}" \
    --quiet \
    --ssh-flag="-o BatchMode=yes" \
    --ssh-flag="-o ConnectTimeout=15" \
    --ssh-flag="-o ServerAliveInterval=30" \
    --ssh-flag="-o ServerAliveCountMax=10" \
    --command="curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/startup-script | sudo bash"
  exit 0
fi

# ─── Full idempotent provisioning ────────────────────────────────────────────
START_CRON="$(to_cron "${START_TIME}" "${DAYS}")"
STOP_CRON="$(to_cron "${STOP_TIME}" "${DAYS}")"

echo "==> [1/8] Enabling required Google Cloud APIs"
run_cmd gcloud services enable \
  compute.googleapis.com \
  aiplatform.googleapis.com \
  secretmanager.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  --project="${PROJECT_ID}"

echo "==> [2/8] Ensuring dedicated VM service account (${SA_EMAIL})"
if ! resource_exists gcloud iam service-accounts describe "${SA_EMAIL}" --project="${PROJECT_ID}"; then
  run_cmd gcloud iam service-accounts create "${SA_NAME}" \
    --display-name="Marvin CPU VM Service Account" \
    --project="${PROJECT_ID}"
fi

for role in roles/aiplatform.user roles/artifactregistry.reader roles/logging.logWriter; do
  run_cmd gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="${role}" \
    --condition=None \
    --quiet
done

echo "==> [3/8] Ensuring APP_PASSWORD secret (${APP_PASSWORD_SECRET}) and secret-scoped IAM"
GENERATED_PW=""
if ! resource_exists gcloud secrets describe "${APP_PASSWORD_SECRET}" --project="${PROJECT_ID}"; then
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    run_cmd gcloud secrets create "${APP_PASSWORD_SECRET}" \
      --replication-policy=automatic \
      --data-file=- \
      --project="${PROJECT_ID}"
  else
    if [[ -n "${APP_PASSWORD:-}" ]]; then
      pw_to_store="${APP_PASSWORD}"
    else
      pw_to_store="$(openssl rand -base64 24 | tr -d '\n')"
      GENERATED_PW="${pw_to_store}"
    fi
    printf '%s' "${pw_to_store}" | gcloud secrets create "${APP_PASSWORD_SECRET}" \
      --replication-policy=automatic \
      --data-file=- \
      --project="${PROJECT_ID}"
  fi
fi

run_cmd gcloud secrets add-iam-policy-binding "${APP_PASSWORD_SECRET}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/secretmanager.secretAccessor" \
  --project="${PROJECT_ID}" \
  --quiet

for opt_secret in "${OPENALEX_SECRET}" "${S2_SECRET}"; do
  if [[ -n "${opt_secret}" ]]; then
    run_cmd gcloud secrets add-iam-policy-binding "${opt_secret}" \
      --member="serviceAccount:${SA_EMAIL}" \
      --role="roles/secretmanager.secretAccessor" \
      --project="${PROJECT_ID}" \
      --quiet
  fi
done

echo "==> [4/8] Ensuring Artifact Registry (${REGION}/${AR_REPO}) and building Marvin image"
if ! resource_exists gcloud artifacts repositories describe "${AR_REPO}" --location="${REGION}" --project="${PROJECT_ID}"; then
  run_cmd gcloud artifacts repositories create "${AR_REPO}" \
    --repository-format=docker \
    --location="${REGION}" \
    --description="Marvin container images" \
    --project="${PROJECT_ID}"
fi

run_cmd gcloud builds submit "${REPO_ROOT}" \
  --config="${REPO_ROOT}/cloudbuild.yaml" \
  --project="${PROJECT_ID}" \
  --substitutions="_REGION=${REGION},_AR_REPO=${AR_REPO},_IMAGE_NAME=marvin,_TAG=latest"

echo "==> [5/8] Ensuring static IP (${ADDRESS_NAME}) and HTTPS firewall (${FIREWALL_RULE})"
if ! resource_exists gcloud compute addresses describe "${ADDRESS_NAME}" --region="${REGION}" --project="${PROJECT_ID}"; then
  run_cmd gcloud compute addresses create "${ADDRESS_NAME}" \
    --region="${REGION}" \
    --project="${PROJECT_ID}"
fi

if ! resource_exists gcloud compute firewall-rules describe "${FIREWALL_RULE}" --project="${PROJECT_ID}"; then
  run_cmd gcloud compute firewall-rules create "${FIREWALL_RULE}" \
    --allow=tcp:80,tcp:443 \
    --target-tags="${NETWORK_TAG}" \
    --description="Allow HTTP/HTTPS to Marvin Caddy proxy" \
    --project="${PROJECT_ID}"
fi

echo "==> [6/8] Ensuring persistent data disk (${DISK_NAME}, ${DATA_DISK_SIZE})"
if ! resource_exists gcloud compute disks describe "${DISK_NAME}" --zone="${ZONE}" --project="${PROJECT_ID}"; then
  run_cmd gcloud compute disks create "${DISK_NAME}" \
    --size="${DATA_DISK_SIZE}" \
    --type=pd-balanced \
    --zone="${ZONE}" \
    --project="${PROJECT_ID}"
fi

echo "==> [7/8] Ensuring instance schedule (${SCHEDULE_NAME}: ${START_TIME}-${STOP_TIME} ${DAYS} ${TIMEZONE})"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  PROJECT_NUM="<PROJECT_NUMBER>"
else
  PROJECT_NUM="$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)' 2>/dev/null || true)"
fi

if [[ -n "${PROJECT_NUM}" ]]; then
  CE_AGENT="service-${PROJECT_NUM}@compute-system.iam.gserviceaccount.com"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    run_cmd gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
      --member="serviceAccount:${CE_AGENT}" \
      --role="roles/compute.instanceAdmin.v1" \
      --condition=None \
      --quiet
  else
    if ! gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
      --member="serviceAccount:${CE_AGENT}" \
      --role="roles/compute.instanceAdmin.v1" \
      --condition=None \
      --quiet >/dev/null 2>&1; then
      echo "WARNING: Could not grant Compute Engine service agent start/stop permission automatically. Run:" >&2
      echo "  gcloud projects add-iam-policy-binding ${PROJECT_ID} --member=serviceAccount:${CE_AGENT} --role=roles/compute.instanceAdmin.v1" >&2
    fi
  fi
fi

if ! resource_exists gcloud compute resource-policies describe "${SCHEDULE_NAME}" --region="${REGION}" --project="${PROJECT_ID}"; then
  run_cmd gcloud compute resource-policies create instance-schedule "${SCHEDULE_NAME}" \
    --region="${REGION}" \
    --vm-start-schedule="${START_CRON}" \
    --vm-stop-schedule="${STOP_CRON}" \
    --timezone="${TIMEZONE}" \
    --project="${PROJECT_ID}"
fi

echo "==> [8/8] Ensuring VM instance (${VM_NAME}, ${MACHINE_TYPE} in ${ZONE})"
if ! resource_exists gcloud compute instances describe "${VM_NAME}" --zone="${ZONE}" --project="${PROJECT_ID}"; then
  run_cmd gcloud compute instances create "${VM_NAME}" \
    --project="${PROJECT_ID}" \
    --zone="${ZONE}" \
    --machine-type="${MACHINE_TYPE}" \
    --image-family=debian-12 \
    --image-project=debian-cloud \
    --boot-disk-size=80GB \
    --boot-disk-type=pd-balanced \
    --disk="name=${DISK_NAME},device-name=marvin-data,mode=rw,auto-delete=no" \
    --address="${ADDRESS_NAME}" \
    --service-account="${SA_EMAIL}" \
    --scopes=https://www.googleapis.com/auth/cloud-platform \
    --tags="${NETWORK_TAG}" \
    --resource-policies="${SCHEDULE_NAME}" \
    --metadata-from-file="startup-script=${REPO_ROOT}/deploy/vm-startup.sh,marvin-compose=${REPO_ROOT}/docker-compose.vm.yml,marvin-caddyfile=${REPO_ROOT}/deploy/Caddyfile" \
    --metadata="$(build_metadata_kv)"
else
  echo "    VM ${VM_NAME} already exists; refreshing metadata without recreating resources."
  run_cmd gcloud compute instances add-metadata "${VM_NAME}" \
    --zone="${ZONE}" \
    --project="${PROJECT_ID}" \
    --metadata-from-file="startup-script=${REPO_ROOT}/deploy/vm-startup.sh,marvin-compose=${REPO_ROOT}/docker-compose.vm.yml,marvin-caddyfile=${REPO_ROOT}/deploy/Caddyfile" \
    --metadata="$(build_metadata_kv)"
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  EXT_IP="<RESERVED_IP>"
else
  EXT_IP="$(gcloud compute addresses describe "${ADDRESS_NAME}" --region="${REGION}" --project="${PROJECT_ID}" --format='value(address)' 2>/dev/null || echo "<IP-pending>")"
fi

DUCKDNS_SUB="${DOMAIN%.duckdns.org}"

echo ""
echo "=================================================================="
echo "Marvin Scheduled CPU VM Ready"
echo "  Instance : ${VM_NAME} (${MACHINE_TYPE}, ${ZONE})"
echo "  Schedule : ${START_TIME} -> ${STOP_TIME} (${DAYS}, ${TIMEZONE})"
echo "  Static IP: ${EXT_IP}"
echo "  URL      : https://${DOMAIN}"
if [[ -n "${GENERATED_PW}" ]]; then
  echo "  Generated APP_PASSWORD: ${GENERATED_PW}"
  echo "  (Save this password now — it is stored in Secret Manager '${APP_PASSWORD_SECRET}' and printed only once.)"
fi
echo ""
if [[ "${DUCKDNS_SUB}" != "${DOMAIN}" ]]; then
  echo "Point DuckDNS at the static IP once (your token is never stored in GCP):"
  echo "  curl -fsS \"https://www.duckdns.org/update?domains=${DUCKDNS_SUB}&token=<YOUR_TOKEN>&ip=${EXT_IP}\""
  echo ""
fi
echo "Copy your local Index v3 corpus to the persistent disk:"
echo "  gcloud compute scp --recurse data/ ${VM_NAME}:/mnt/disks/data/marvin/ --zone=${ZONE} --project=${PROJECT_ID}"
echo "=================================================================="
