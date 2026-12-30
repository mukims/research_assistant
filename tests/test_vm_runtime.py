"""Tests for docker-compose.vm.yml, deploy/Caddyfile, and deploy/vm-startup.sh."""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE_VM = ROOT / "docker-compose.vm.yml"
CADDYFILE = ROOT / "deploy" / "Caddyfile"
STARTUP_SH = ROOT / "deploy" / "vm-startup.sh"


def _write_stub(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\nset -e\n" + body + "\n", encoding="utf-8")
    path.chmod(0o755)


def _run_startup(
    tmp_path: Path,
    *,
    nproc_val: int = 8,
    secret_ok: bool = True,
    secret_val: str = "super-secret-password-value-123456",
    ollama_list_out: str = "NAME ID SIZE MODIFIED",
    extra_env: dict[str, str] | None = None,
    meta_attrs: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    calls_log = tmp_path / "calls.log"
    calls_log.write_text("", encoding="utf-8")
    compose_env_file = tmp_path / "compose_env.txt"

    _write_stub(bin_dir / "nproc", f'echo "{nproc_val}"')

    curl_cases = []
    for key, val in (meta_attrs or {}).items():
        curl_cases.append(
            f"  {shlex.quote(key)})\n"
            f"    printf '%s' {shlex.quote(val)}\n"
            "    exit 0\n"
            "    ;;"
        )
    curl_cases_block = "\n".join(curl_cases)
    curl_body = (
        'url=""\n'
        'for arg in "$@"; do\n'
        '  url="$arg"\n'
        "done\n"
        'attr="${url##*/}"\n'
        'case "$attr" in\n'
        f"{curl_cases_block}\n"
        "  *)\n"
        "    exit 22\n"
        "    ;;\n"
        "esac"
    )
    _write_stub(bin_dir / "curl", curl_body)

    if secret_ok:
        gcloud_body = (
            f'echo "gcloud $*" >> "{calls_log}"\n'
            'if [ "$1" = "secrets" ] && [ "$2" = "versions" ] && [ "$3" = "access" ]; then\n'
            f'  printf "%s" "{secret_val}"\n'
            "  exit 0\n"
            "fi\n"
            "exit 0"
        )
    else:
        gcloud_body = (
            f'echo "gcloud $*" >> "{calls_log}"\n'
            'if [ "$1" = "secrets" ] && [ "$2" = "versions" ] && [ "$3" = "access" ]; then\n'
            '  echo "ERROR: secret not found" >&2\n'
            "  exit 1\n"
            "fi\n"
            "exit 0"
        )
    _write_stub(bin_dir / "gcloud", gcloud_body)

    docker_body = (
        f'echo "docker $*" >> "{calls_log}"\n'
        'if [ "$1" = "compose" ]; then\n'
        '  printf "OLLAMA_NUM_PARALLEL=%s\\nOLLAMA_KEEP_ALIVE=%s\\n" '
        '"${OLLAMA_NUM_PARALLEL:-}" "${OLLAMA_KEEP_ALIVE:-}" '
        f'> "{compose_env_file}"\n'
        "fi\n"
        'if [[ "$*" == *"ollama list"* ]]; then\n'
        f'  echo "{ollama_list_out}"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0"
    )
    _write_stub(bin_dir / "docker", docker_body)

    data_mount = tmp_path / "mnt_data"
    env_file = tmp_path / "etc_marvin" / "app.env"
    runtime_dir = tmp_path / "etc_marvin"

    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "SKIP_MOUNT": "1",
        "DATA_MOUNT": str(data_mount),
        "ENV_FILE": str(env_file),
        "RUNTIME_DIR": str(runtime_dir),
        "COMPOSE_SRC": str(COMPOSE_VM),
        "CADDYFILE_SRC": str(CADDYFILE),
        "MARVIN_IMAGE": "europe-west1-docker.pkg.dev/proj-1/marvin/marvin:latest",
        "MARVIN_DOMAIN": "marvin-the-citebot.duckdns.org",
        "VERTEX_PROJECT": "proj-1",
        "APP_PASSWORD_SECRET": "marvin-app-password",
    }
    if extra_env:
        env.update(extra_env)

    res = subprocess.run(
        ["bash", str(STARTUP_SH)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return res, env_file, calls_log


@unittest.skipIf(os.name == "nt" or not shutil.which("bash"), "needs bash")
class TestVmRuntime(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_path = Path(self._tmp.name)

    def test_compose_only_caddy_publishes_ports(self):
        svcs = yaml.safe_load(COMPOSE_VM.read_text(encoding="utf-8"))["services"]
        self.assertEqual(set(svcs.keys()), {"caddy", "marvin", "grobid", "ollama"})
        self.assertEqual(svcs["caddy"]["ports"], ["80:80", "443:443"])
        self.assertTrue(all("ports" not in svcs[s] for s in ("marvin", "grobid", "ollama")))

    def test_caddyfile_proxies_domain_to_app(self):
        text = CADDYFILE.read_text(encoding="utf-8")
        self.assertIn("{$MARVIN_DOMAIN}", text)
        self.assertIn("reverse_proxy marvin:8501", text)

    def test_env_file_is_root_only_and_has_vertex_settings(self):
        res, env_file, calls_log = _run_startup(self.tmp_path, nproc_val=8)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(oct(env_file.stat().st_mode & 0o777), "0o600")
        raw_env = env_file.read_text(encoding="utf-8")
        lines = set(raw_env.splitlines())
        self.assertTrue(
            {
                "LLM_BACKEND=vertex",
                "VERTEX_PROJECT=proj-1",
                "CITATION_EMBED_BACKEND=ollama",
                "CITATION_EMBED_MODEL=bge-m3",
                "CITATION_INDEX_VERSION=5",
                "CITATION_FIGURE_VLM_ENABLED=1",
                "OLLAMA_HOST=http://ollama:11434",
                "GROBID_SERVER=http://grobid:8070",
                "CITATION_DOCLING_NUM_THREADS=4",
                "CITATION_DOCLING_BATCH_SIZE=1",
                "CITATION_DOCLING_FORMULA_ENGINE=vlm",
                "CITATION_FORMULA_VLM_CONCURRENCY=2",
                "CITATION_FIGURE_VLM_CONCURRENCY=3",
                "CITATION_VERIFY_CONCURRENCY=3",
                "CITATION_EMBED_CONCURRENCY=2",
                "CITATION_EMBED_NUM_THREADS=2",
                "CITATION_INGEST_WORKERS=1",
                "CITATION_MAX_CONCURRENT_PIPELINES=1",
                "CITATION_MAX_CONCURRENT_READONLY_JOBS=5",
                "CITATION_MAX_QUEUED_JOBS_PER_USER=3",
                "CITATION_DISABLE_OLLAMA_FALLBACK=1",
                "CITATION_DATA_DIR=/app/data",
                "APP_PASSWORD=super-secret-password-value-123456",
            }
            <= lines
        )
        self.assertNotIn("UNPAYWALL_EMAIL", raw_env)
        compose_env = set((self.tmp_path / "compose_env.txt").read_text(encoding="utf-8").splitlines())
        self.assertIn("OLLAMA_NUM_PARALLEL=4", compose_env)
        self.assertIn("OLLAMA_KEEP_ALIVE=-1", compose_env)
        self.assertIn(
            "gcloud auth configure-docker europe-west1-docker.pkg.dev --quiet",
            calls_log.read_text(encoding="utf-8"),
        )

    def test_threads_and_workers_follow_nproc(self):
        res16, env16, _ = _run_startup(self.tmp_path / "n16", nproc_val=16)
        self.assertEqual(res16.returncode, 0, res16.stderr)
        lines16 = set(env16.read_text(encoding="utf-8").splitlines())
        self.assertIn("CITATION_DOCLING_NUM_THREADS=3", lines16)
        self.assertIn("CITATION_INGEST_WORKERS=2", lines16)
        self.assertIn("CITATION_EMBED_CONCURRENCY=4", lines16)
        self.assertIn("CITATION_EMBED_NUM_THREADS=3", lines16)
        self.assertIn("CITATION_VERIFY_CONCURRENCY=3", lines16)
        self.assertIn("CITATION_MAX_CONCURRENT_PIPELINES=2", lines16)
        self.assertIn("CITATION_MAX_CONCURRENT_READONLY_JOBS=5", lines16)
        self.assertIn("CITATION_MAX_QUEUED_JOBS_PER_USER=3", lines16)
        compose16 = set((self.tmp_path / "n16" / "compose_env.txt").read_text(encoding="utf-8").splitlines())
        self.assertIn("OLLAMA_NUM_PARALLEL=4", compose16)

        res8, env8, _ = _run_startup(self.tmp_path / "n8", nproc_val=8)
        self.assertEqual(res8.returncode, 0, res8.stderr)
        lines8 = set(env8.read_text(encoding="utf-8").splitlines())
        self.assertIn("CITATION_DOCLING_NUM_THREADS=4", lines8)
        self.assertIn("CITATION_INGEST_WORKERS=1", lines8)
        self.assertIn("CITATION_MAX_CONCURRENT_PIPELINES=1", lines8)
        self.assertIn("CITATION_MAX_CONCURRENT_READONLY_JOBS=5", lines8)
        self.assertIn("CITATION_MAX_QUEUED_JOBS_PER_USER=3", lines8)
        compose8 = set((self.tmp_path / "n8" / "compose_env.txt").read_text(encoding="utf-8").splitlines())
        self.assertIn("OLLAMA_NUM_PARALLEL=4", compose8)

        res4, env4, _ = _run_startup(self.tmp_path / "n4", nproc_val=4)
        self.assertEqual(res4.returncode, 0, res4.stderr)
        lines4 = set(env4.read_text(encoding="utf-8").splitlines())
        self.assertIn("CITATION_DOCLING_NUM_THREADS=2", lines4)
        self.assertIn("CITATION_INGEST_WORKERS=1", lines4)
        self.assertIn("CITATION_MAX_CONCURRENT_PIPELINES=1", lines4)
        self.assertIn("CITATION_MAX_CONCURRENT_READONLY_JOBS=5", lines4)
        self.assertIn("CITATION_MAX_QUEUED_JOBS_PER_USER=3", lines4)
        compose4 = set((self.tmp_path / "n4" / "compose_env.txt").read_text(encoding="utf-8").splitlines())
        self.assertIn("OLLAMA_NUM_PARALLEL=2", compose4)

        res2, env2, _ = _run_startup(self.tmp_path / "n2", nproc_val=2)
        self.assertEqual(res2.returncode, 0, res2.stderr)
        lines2 = set(env2.read_text(encoding="utf-8").splitlines())
        self.assertIn("CITATION_DOCLING_NUM_THREADS=1", lines2)
        self.assertIn("CITATION_INGEST_WORKERS=1", lines2)
        self.assertIn("CITATION_MAX_CONCURRENT_PIPELINES=1", lines2)
        compose2 = set((self.tmp_path / "n2" / "compose_env.txt").read_text(encoding="utf-8").splitlines())
        self.assertIn("OLLAMA_NUM_PARALLEL=2", compose2)

    def test_no_password_starts_nothing(self):
        res, env_file, calls_log = _run_startup(self.tmp_path, secret_ok=False)
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("docker compose", calls_log.read_text(encoding="utf-8"))
        self.assertFalse(env_file.exists())

        res_empty, env_empty, calls_empty = _run_startup(
            self.tmp_path / "empty", secret_ok=True, secret_val=""
        )
        self.assertNotEqual(res_empty.returncode, 0)
        self.assertNotIn("docker compose", calls_empty.read_text(encoding="utf-8"))
        self.assertFalse(env_empty.exists())

    def test_pulls_bge_m3_once(self):
        res1, _, calls1 = _run_startup(
            self.tmp_path / "absent", ollama_list_out="NAME ID SIZE MODIFIED"
        )
        self.assertEqual(res1.returncode, 0, res1.stderr)
        pull_lines_1 = [
            l
            for l in calls1.read_text(encoding="utf-8").splitlines()
            if "ollama pull bge-m3" in l
        ]
        self.assertEqual(len(pull_lines_1), 1)

        res2, _, calls2 = _run_startup(
            self.tmp_path / "present",
            ollama_list_out="NAME ID SIZE MODIFIED\nbge-m3:latest abc123 1.2 GB",
        )
        self.assertEqual(res2.returncode, 0, res2.stderr)
        pull_lines_2 = [
            l for l in calls2.read_text(encoding="utf-8").splitlines() if "ollama pull" in l
        ]
        self.assertEqual(len(pull_lines_2), 0)

    def test_no_gemini_key_written(self):
        res, env_file, _ = _run_startup(
            self.tmp_path, extra_env={"GEMINI_API_KEY": "should-never-enter-vm-env"}
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertNotIn("GEMINI_API_KEY", env_file.read_text(encoding="utf-8"))

    def test_metadata_and_env_overrides(self):
        meta_attrs = {
            "docling-num-threads": "2",
            "ingest-workers": "4",
            "max-concurrent-pipelines": "3",
            "max-concurrent-readonly-jobs": "7",
            "max-queued-jobs-per-user": "6",
            "ollama-num-parallel": "6",
        }
        res_meta, env_meta, _ = _run_startup(
            self.tmp_path / "meta",
            nproc_val=16,
            meta_attrs=meta_attrs,
        )
        self.assertEqual(res_meta.returncode, 0, res_meta.stderr)
        meta_lines = set(env_meta.read_text(encoding="utf-8").splitlines())
        self.assertTrue(
            {
                "CITATION_DOCLING_NUM_THREADS=2",
                "CITATION_INGEST_WORKERS=4",
                "CITATION_MAX_CONCURRENT_PIPELINES=3",
                "CITATION_MAX_CONCURRENT_READONLY_JOBS=7",
                "CITATION_MAX_QUEUED_JOBS_PER_USER=6",
            }
            <= meta_lines
        )
        compose_meta = set(
            (self.tmp_path / "meta" / "compose_env.txt").read_text(encoding="utf-8").splitlines()
        )
        self.assertIn("OLLAMA_NUM_PARALLEL=6", compose_meta)

        res_env, env_override, _ = _run_startup(
            self.tmp_path / "env_over_meta",
            nproc_val=16,
            meta_attrs=meta_attrs,
            extra_env={
                "CITATION_DOCLING_NUM_THREADS": "5",
                "CITATION_INGEST_WORKERS": "3",
                "CITATION_MAX_CONCURRENT_PIPELINES": "4",
                "CITATION_MAX_CONCURRENT_READONLY_JOBS": "8",
                "CITATION_MAX_QUEUED_JOBS_PER_USER": "2",
                "OLLAMA_NUM_PARALLEL": "8",
            },
        )
        self.assertEqual(res_env.returncode, 0, res_env.stderr)
        override_lines = set(env_override.read_text(encoding="utf-8").splitlines())
        self.assertTrue(
            {
                "CITATION_DOCLING_NUM_THREADS=5",
                "CITATION_INGEST_WORKERS=3",
                "CITATION_MAX_CONCURRENT_PIPELINES=4",
                "CITATION_MAX_CONCURRENT_READONLY_JOBS=8",
                "CITATION_MAX_QUEUED_JOBS_PER_USER=2",
            }
            <= override_lines
        )
        compose_override = set(
            (self.tmp_path / "env_over_meta" / "compose_env.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        self.assertIn("OLLAMA_NUM_PARALLEL=8", compose_override)

    def test_unpaywall_email_metadata_only(self):
        res_absent, env_absent, _ = _run_startup(self.tmp_path / "no_email", nproc_val=16)
        self.assertEqual(res_absent.returncode, 0, res_absent.stderr)
        self.assertNotIn("UNPAYWALL_EMAIL", env_absent.read_text(encoding="utf-8"))

        res_set, env_set, _ = _run_startup(
            self.tmp_path / "with_email",
            nproc_val=16,
            meta_attrs={"unpaywall-email": "researcher@example.org"},
        )
        self.assertEqual(res_set.returncode, 0, res_set.stderr)
        self.assertIn(
            "UNPAYWALL_EMAIL=researcher@example.org",
            env_set.read_text(encoding="utf-8").splitlines(),
        )


if __name__ == "__main__":
    unittest.main()
