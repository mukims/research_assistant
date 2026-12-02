"""Tests for docker-compose.vm.yml, deploy/Caddyfile, and deploy/vm-startup.sh."""
from __future__ import annotations

import os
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
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    calls_log = tmp_path / "calls.log"
    calls_log.write_text("", encoding="utf-8")

    _write_stub(bin_dir / "nproc", f'echo "{nproc_val}"')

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
        lines = set(env_file.read_text(encoding="utf-8").splitlines())
        self.assertTrue(
            {
                "LLM_BACKEND=vertex",
                "VERTEX_PROJECT=proj-1",
                "CITATION_EMBED_BACKEND=ollama",
                "CITATION_EMBED_MODEL=embeddinggemma-2",
                "CITATION_INDEX_VERSION=3",
                "OLLAMA_HOST=http://ollama:11434",
                "GROBID_SERVER=http://grobid:8070",
                "CITATION_DOCLING_NUM_THREADS=6",
                "CITATION_DOCLING_BATCH_SIZE=1",
                "CITATION_INGEST_WORKERS=1",
                "CITATION_DISABLE_OLLAMA_FALLBACK=1",
                "CITATION_DATA_DIR=/app/data",
                "APP_PASSWORD=super-secret-password-value-123456",
            }
            <= lines
        )
        self.assertIn(
            "gcloud auth configure-docker europe-west1-docker.pkg.dev --quiet",
            calls_log.read_text(encoding="utf-8"),
        )

    def test_threads_and_workers_follow_nproc(self):
        res16, env16, _ = _run_startup(self.tmp_path / "n16", nproc_val=16)
        self.assertEqual(res16.returncode, 0, res16.stderr)
        lines16 = set(env16.read_text(encoding="utf-8").splitlines())
        self.assertIn("CITATION_DOCLING_NUM_THREADS=6", lines16)
        self.assertIn("CITATION_INGEST_WORKERS=2", lines16)

        res4, env4, _ = _run_startup(self.tmp_path / "n4", nproc_val=4)
        self.assertEqual(res4.returncode, 0, res4.stderr)
        lines4 = set(env4.read_text(encoding="utf-8").splitlines())
        self.assertIn("CITATION_DOCLING_NUM_THREADS=2", lines4)
        self.assertIn("CITATION_INGEST_WORKERS=1", lines4)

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

    def test_pulls_embeddinggemma_once(self):
        res1, _, calls1 = _run_startup(
            self.tmp_path / "absent", ollama_list_out="NAME ID SIZE MODIFIED"
        )
        self.assertEqual(res1.returncode, 0, res1.stderr)
        pull_lines_1 = [
            l
            for l in calls1.read_text(encoding="utf-8").splitlines()
            if "ollama pull embeddinggemma-2" in l
        ]
        self.assertEqual(len(pull_lines_1), 1)

        res2, _, calls2 = _run_startup(
            self.tmp_path / "present",
            ollama_list_out="NAME ID SIZE MODIFIED\nembeddinggemma-2:latest abc123 1.3 GB",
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


if __name__ == "__main__":
    unittest.main()
