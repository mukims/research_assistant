#!/usr/bin/env bash
# GCE CPU VM startup script for Marvin (Vertex Gemma 4 26B MaaS + CPU bge-m3, LanceDB Index v5).
# Never starts Caddy or Marvin unless APP_PASSWORD is retrieved non-empty from Secret Manager.

set -euo pipefail

META_BASE="http://metadata.google.internal/computeMetadata/v1/instance/attributes"

meta_attr() {
  curl -fsS --connect-timeout 2 -H "Metadata-Flavor: Google" "${META_BASE}/$1" 2>/dev/null || true
}

MARVIN_IMAGE="${MARVIN_IMAGE:-$(meta_attr marvin-image)}"
MARVIN_DOMAIN="${MARVIN_DOMAIN:-$(meta_attr marvin-domain)}"
VERTEX_PROJECT="${VERTEX_PROJECT:-$(meta_attr vertex-project)}"
APP_PASSWORD_SECRET="${APP_PASSWORD_SECRET:-$(meta_attr app-password-secret)}"
OPENALEX_SECRET="${OPENALEX_SECRET:-$(meta_attr openalex-secret)}"
S2_SECRET="${S2_SECRET:-$(meta_attr s2-secret)}"
UNPAYWALL_EMAIL="${UNPAYWALL_EMAIL:-$(meta_attr unpaywall-email)}"
CITATION_DOCLING_NUM_THREADS="${CITATION_DOCLING_NUM_THREADS:-$(meta_attr docling-num-threads)}"
CITATION_INGEST_WORKERS="${CITATION_INGEST_WORKERS:-$(meta_attr ingest-workers)}"
CITATION_MAX_CONCURRENT_PIPELINES="${CITATION_MAX_CONCURRENT_PIPELINES:-$(meta_attr max-concurrent-pipelines)}"
CITATION_MAX_CONCURRENT_READONLY_JOBS="${CITATION_MAX_CONCURRENT_READONLY_JOBS:-$(meta_attr max-concurrent-readonly-jobs)}"
CITATION_MAX_QUEUED_JOBS_PER_USER="${CITATION_MAX_QUEUED_JOBS_PER_USER:-$(meta_attr max-queued-jobs-per-user)}"
CITATION_AUTO_RESUME_TIMED_OUT="${CITATION_AUTO_RESUME_TIMED_OUT:-$(meta_attr auto-resume-timed-out)}"
CITATION_STAGE_WATCHDOG_SECONDS="${CITATION_STAGE_WATCHDOG_SECONDS:-$(meta_attr stage-watchdog-seconds)}"
CITATION_DOCLING_FORMULA_ENGINE="${CITATION_DOCLING_FORMULA_ENGINE:-$(meta_attr docling-formula-engine)}"
CITATION_FORMULA_VLM_CONCURRENCY="${CITATION_FORMULA_VLM_CONCURRENCY:-$(meta_attr formula-vlm-concurrency)}"
CITATION_FIGURE_VLM_CONCURRENCY="${CITATION_FIGURE_VLM_CONCURRENCY:-$(meta_attr figure-vlm-concurrency)}"
CITATION_VERIFY_CONCURRENCY="${CITATION_VERIFY_CONCURRENCY:-$(meta_attr verify-concurrency)}"
CITATION_EMBED_CONCURRENCY="${CITATION_EMBED_CONCURRENCY:-$(meta_attr embed-concurrency)}"
CITATION_EMBED_NUM_THREADS="${CITATION_EMBED_NUM_THREADS:-$(meta_attr embed-num-threads)}"
OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-$(meta_attr ollama-num-parallel)}"

DATA_MOUNT="${DATA_MOUNT:-/mnt/disks/data}"
RUNTIME_DIR="${RUNTIME_DIR:-/etc/marvin}"
ENV_FILE="${ENV_FILE:-${RUNTIME_DIR}/app.env}"
SKIP_MOUNT="${SKIP_MOUNT:-0}"

for req_var in MARVIN_IMAGE MARVIN_DOMAIN VERTEX_PROJECT APP_PASSWORD_SECRET; do
  if [[ -z "${!req_var:-}" ]]; then
    echo "ERROR: Required boot configuration ${req_var} is missing; aborting startup." >&2
    exit 1
  fi
done

# 1. Fetch required APP_PASSWORD from Secret Manager BEFORE touching containers or env files.
APP_PASSWORD="$(gcloud secrets versions access latest --secret="${APP_PASSWORD_SECRET}" --project="${VERTEX_PROJECT}")"
if [[ -z "${APP_PASSWORD}" ]]; then
  echo "ERROR: Secret ${APP_PASSWORD_SECRET} returned an empty password; refusing to start." >&2
  exit 1
fi

OPENALEX_API_KEY=""
if [[ -n "${OPENALEX_SECRET}" ]]; then
  OPENALEX_API_KEY="$(gcloud secrets versions access latest --secret="${OPENALEX_SECRET}" --project="${VERTEX_PROJECT}")"
fi

S2_API_KEY=""
if [[ -n "${S2_SECRET}" ]]; then
  S2_API_KEY="$(gcloud secrets versions access latest --secret="${S2_SECRET}" --project="${VERTEX_PROJECT}")"
fi

# 2. Mount persistent data disk unless SKIP_MOUNT=1 (tests).
if [[ "${SKIP_MOUNT}" != "1" ]]; then
  DISK_DEV="/dev/disk/by-id/google-marvin-data"
  for _ in $(seq 1 30); do
    [[ -b "${DISK_DEV}" ]] && break
    sleep 1
  done
  if [[ ! -b "${DISK_DEV}" ]]; then
    echo "ERROR: Data disk ${DISK_DEV} did not appear." >&2
    exit 1
  fi
  if ! blkid "${DISK_DEV}" >/dev/null 2>&1; then
    mkfs.ext4 -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard "${DISK_DEV}"
  fi
  mkdir -p "${DATA_MOUNT}"
  if ! mountpoint -q "${DATA_MOUNT}"; then
    mount -o discard,defaults "${DISK_DEV}" "${DATA_MOUNT}"
  fi
  if ! grep -qs "${DISK_DEV}" /etc/fstab; then
    echo "${DISK_DEV} ${DATA_MOUNT} ext4 discard,defaults,nofail 0 2" >> /etc/fstab
  fi
fi

mkdir -p \
  "${DATA_MOUNT}/caddy" \
  "${DATA_MOUNT}/caddy_config" \
  "${DATA_MOUNT}/marvin" \
  "${DATA_MOUNT}/workspace_runs" \
  "${DATA_MOUNT}/ollama" \
  "${RUNTIME_DIR}" \
  "$(dirname "${ENV_FILE}")"

# 3. Install Docker Engine + Compose v2 plugin from Docker's official Debian/Ubuntu repo on first boot.
if ! command -v docker >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -y
  apt-get install -y ca-certificates curl gnupg
  install -m 0755 -d /etc/apt/keyrings
  # shellcheck disable=SC1091
  . /etc/os-release
  curl -fsSL "https://download.docker.com/linux/${ID}/gpg" | gpg --dearmor --yes -o /etc/apt/keyrings/docker.gpg
  chmod a+r /etc/apt/keyrings/docker.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/${ID} ${VERSION_CODENAME} stable" > /etc/apt/sources.list.d/docker.list
  apt-get update -y
  apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  systemctl enable --now docker
fi

# 4. Materialize docker-compose.vm.yml and Caddyfile.
COMPOSE_FILE="${RUNTIME_DIR}/docker-compose.vm.yml"
CADDYFILE_PATH="${RUNTIME_DIR}/Caddyfile"

if [[ -n "${COMPOSE_SRC:-}" ]]; then
  cp "${COMPOSE_SRC}" "${COMPOSE_FILE}"
else
  meta_attr marvin-compose > "${COMPOSE_FILE}"
fi

if [[ -n "${CADDYFILE_SRC:-}" ]]; then
  cp "${CADDYFILE_SRC}" "${CADDYFILE_PATH}"
else
  meta_attr marvin-caddyfile > "${CADDYFILE_PATH}"
fi

# 5. Compute Docling threads, ingest workers, concurrency limits, and Ollama parallelism from vCPU count.
n="$(nproc)"
if (( n >= 16 )); then
  default_docling_threads=3
  default_workers=2
  default_max_pipelines=2
  default_ollama_parallel=4
  default_embed_concurrency=4
  default_embed_threads=3
elif (( n >= 8 )); then
  default_docling_threads=4
  default_workers=1
  default_max_pipelines=1
  default_ollama_parallel=4
  default_embed_concurrency=2
  default_embed_threads=2
else
  default_docling_threads=$(( n - 2 ))
  if (( default_docling_threads < 1 )); then
    default_docling_threads=1
  fi
  default_workers=1
  default_max_pipelines=1
  default_ollama_parallel=2
  default_embed_concurrency=1
  default_embed_threads=1
fi

docling_threads="${CITATION_DOCLING_NUM_THREADS:-${default_docling_threads}}"
workers="${CITATION_INGEST_WORKERS:-${default_workers}}"
max_concurrent_pipelines="${CITATION_MAX_CONCURRENT_PIPELINES:-${default_max_pipelines}}"
max_concurrent_readonly_jobs="${CITATION_MAX_CONCURRENT_READONLY_JOBS:-5}"
max_queued_jobs_per_user="${CITATION_MAX_QUEUED_JOBS_PER_USER:-3}"
auto_resume_timed_out="${CITATION_AUTO_RESUME_TIMED_OUT:-1}"
stage_watchdog_seconds="${CITATION_STAGE_WATCHDOG_SECONDS:-1800}"
formula_engine="${CITATION_DOCLING_FORMULA_ENGINE:-vlm}"
formula_vlm_concurrency="${CITATION_FORMULA_VLM_CONCURRENCY:-2}"
figure_vlm_concurrency="${CITATION_FIGURE_VLM_CONCURRENCY:-3}"
verify_concurrency="${CITATION_VERIFY_CONCURRENCY:-3}"
embed_concurrency="${CITATION_EMBED_CONCURRENCY:-${default_embed_concurrency}}"
embed_num_threads="${CITATION_EMBED_NUM_THREADS:-${default_embed_threads}}"

export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-${default_ollama_parallel}}"
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:--1}"

# 6. Write root-only (0600) container env file (never contains GEMINI_API_KEY).
(
  umask 077
  {
    printf 'LLM_BACKEND=vertex\n'
    printf 'VERTEX_PROJECT=%s\n' "${VERTEX_PROJECT}"
    printf 'CITATION_EMBED_BACKEND=ollama\n'
    printf 'CITATION_EMBED_MODEL=bge-m3\n'
    printf 'CITATION_INDEX_VERSION=5\n'
    printf 'CITATION_FIGURE_VLM_ENABLED=1\n'
    printf 'OLLAMA_HOST=http://ollama:11434\n'
    printf 'GROBID_SERVER=http://grobid:8070\n'
    printf 'CITATION_DISABLE_OLLAMA_FALLBACK=1\n'
    printf 'CITATION_DATA_DIR=/app/data\n'
    printf 'CITATION_DOCLING_NUM_THREADS=%s\n' "${docling_threads}"
    printf 'CITATION_DOCLING_BATCH_SIZE=1\n'
    printf 'CITATION_DOCLING_FORMULA_ENGINE=%s\n' "${formula_engine}"
    printf 'CITATION_FORMULA_VLM_CONCURRENCY=%s\n' "${formula_vlm_concurrency}"
    printf 'CITATION_FIGURE_VLM_CONCURRENCY=%s\n' "${figure_vlm_concurrency}"
    printf 'CITATION_VERIFY_CONCURRENCY=%s\n' "${verify_concurrency}"
    printf 'CITATION_EMBED_CONCURRENCY=%s\n' "${embed_concurrency}"
    printf 'CITATION_EMBED_NUM_THREADS=%s\n' "${embed_num_threads}"
    printf 'CITATION_INGEST_WORKERS=%s\n' "${workers}"
    printf 'CITATION_MAX_CONCURRENT_PIPELINES=%s\n' "${max_concurrent_pipelines}"
    printf 'CITATION_MAX_CONCURRENT_READONLY_JOBS=%s\n' "${max_concurrent_readonly_jobs}"
    printf 'CITATION_MAX_QUEUED_JOBS_PER_USER=%s\n' "${max_queued_jobs_per_user}"
    printf 'CITATION_AUTO_RESUME_TIMED_OUT=%s\n' "${auto_resume_timed_out}"
    printf 'CITATION_STAGE_WATCHDOG_SECONDS=%s\n' "${stage_watchdog_seconds}"
    printf 'APP_PASSWORD=%s\n' "${APP_PASSWORD}"
    [[ -n "${OPENALEX_API_KEY}" ]] && printf 'OPENALEX_API_KEY=%s\n' "${OPENALEX_API_KEY}"
    [[ -n "${S2_API_KEY}" ]] && printf 'S2_API_KEY=%s\n' "${S2_API_KEY}"
    [[ -n "${UNPAYWALL_EMAIL}" ]] && printf 'UNPAYWALL_EMAIL=%s\n' "${UNPAYWALL_EMAIL}"
    true
  } > "${ENV_FILE}"
)
chmod 600 "${ENV_FILE}"

# 7. Authenticate Docker to Artifact Registry and start the stack.
reg_host="${MARVIN_IMAGE%%/*}"
if [[ "${reg_host}" == *.pkg.dev || "${reg_host}" == *gcr.io ]]; then
  gcloud auth configure-docker "${reg_host}" --quiet
fi

export MARVIN_IMAGE MARVIN_DOMAIN DATA_MOUNT ENV_FILE CADDYFILE_PATH
docker compose -f "${COMPOSE_FILE}" pull
docker compose -f "${COMPOSE_FILE}" up -d
# Reclaim superseded :latest image layers so the boot disk does not fill across redeploys.
docker image prune -f >/dev/null 2>&1 || true

# 8. Ensure bge-m3 is pulled once on the persistent data disk.
ollama_list=""
for _ in $(seq 1 30); do
  if ollama_list="$(docker exec marvin-ollama ollama list 2>/dev/null)"; then
    break
  fi
  sleep 1
done

if ! grep -Eq '(^|[[:space:]])bge-m3(:|[[:space:]]|$)' <<<"${ollama_list}"; then
  docker exec marvin-ollama ollama pull bge-m3
fi
