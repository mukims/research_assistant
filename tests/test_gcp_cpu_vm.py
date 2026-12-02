"""Tests for deploy/gcp_cpu_vm.sh provisioning, idempotency, resize, and secret safety."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CPU_VM_SCRIPT = ROOT / "deploy" / "gcp_cpu_vm.sh"


def _make_gcloud_stub(bin_dir: Path, calls_log: Path, *, existing: bool = False) -> None:
    stub = bin_dir / "gcloud"
    describe_rc = "0" if existing else "1"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "gcloud $*" >> "{calls_log}"\n'
        'if [ "$1" = "projects" ] && [ "$2" = "describe" ]; then\n'
        '  echo "123456789"\n'
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "compute" ] && [ "$2" = "addresses" ] && [ "$3" = "describe" ]; then\n'
        '  if [[ "$*" == *"--format"* ]]; then\n'
        '    echo "34.77.10.20"\n'
        "    exit 0\n"
        "  fi\n"
        f"  exit {describe_rc}\n"
        "fi\n"
        'for arg in "$@"; do\n'
        '  if [ "$arg" = "describe" ]; then\n'
        f"    exit {describe_rc}\n"
        "  fi\n"
        "done\n"
        'if [ "$1" = "secrets" ] && [ "$2" = "create" ]; then\n'
        "  cat >/dev/null\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)


def _run_script(tmp_path: Path, *args: str, existing: bool = False) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    calls_log = tmp_path / "gcloud_calls.log"
    calls_log.write_text("", encoding="utf-8")
    _make_gcloud_stub(bin_dir, calls_log, existing=existing)

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("GCP_PROJECT", "APP_PASSWORD", "GEMINI_API_KEY")
    }
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"

    res = subprocess.run(
        ["bash", str(CPU_VM_SCRIPT), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    calls = [l for l in calls_log.read_text(encoding="utf-8").splitlines() if l.strip()]
    return res, calls


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_requires_project_and_timezone(tmp_path):
    res_no_tz, _ = _run_script(tmp_path / "notz", "--project", "proj-cpu")
    assert res_no_tz.returncode == 2
    assert "--timezone" in res_no_tz.stderr

    res_no_proj, _ = _run_script(tmp_path / "noproj", "--timezone", "Europe/London")
    assert res_no_proj.returncode == 2
    assert "--project" in res_no_proj.stderr


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_fresh_deploy_creates_everything(tmp_path):
    res, calls = _run_script(
        tmp_path,
        "--project",
        "proj-cpu",
        "--timezone",
        "Europe/London",
    )
    assert res.returncode == 0, res.stderr
    joined = "\n".join(calls)

    assert "iam service-accounts create" in joined
    assert "roles/aiplatform.user" in joined
    assert "roles/artifactregistry.reader" in joined
    assert any(
        "secrets add-iam-policy-binding marvin-app-password" in c
        and "roles/secretmanager.secretAccessor" in c
        for c in calls
    )
    assert not any(
        "projects add-iam-policy-binding" in c and "secretAccessor" in c for c in calls
    )
    assert any("compute addresses create" in c and "europe-west1" in c for c in calls)
    assert any(
        "compute firewall-rules create" in c and "tcp:80" in c and "443" in c for c in calls
    )
    assert any("artifacts repositories create marvin" in c and "europe-west1" in c for c in calls)

    build_idx = next(i for i, c in enumerate(calls) if "builds submit" in c and "cloudbuild.yaml" in c)
    vm_idx = next(i for i, c in enumerate(calls) if "compute instances create marvin-cpu" in c)
    assert build_idx < vm_idx
    assert "_REGION=europe-west1" in calls[build_idx]

    assert any("compute disks create" in c and "50GB" in c for c in calls)

    vm_cmd = calls[vm_idx]
    assert "e2-highmem-8" in vm_cmd
    assert "europe-west1-b" in vm_cmd
    assert "startup-script=" in vm_cmd and "vm-startup.sh" in vm_cmd
    assert "marvin-compose=" in vm_cmd and "docker-compose.vm.yml" in vm_cmd
    assert "marvin-caddyfile=" in vm_cmd and "Caddyfile" in vm_cmd
    assert "marvin-image=europe-west1-docker.pkg.dev/proj-cpu/marvin/marvin:latest" in vm_cmd
    assert "marvin-domain=marvin-the-citebot.duckdns.org" in vm_cmd
    assert "vertex-project=proj-cpu" in vm_cmd
    assert "app-password-secret=marvin-app-password" in vm_cmd

    sched_cmd = next(c for c in calls if "resource-policies create instance-schedule" in c)
    assert "0 12 * * MON-FRI" in sched_cmd
    assert "0 22 * * MON-FRI" in sched_cmd
    assert "Europe/London" in sched_cmd


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_missing_password_secret_is_generated_and_printed_once(tmp_path):
    res, calls = _run_script(
        tmp_path,
        "--project",
        "proj-cpu",
        "--timezone",
        "Europe/London",
    )
    assert res.returncode == 0, res.stderr
    secret_creates = [c for c in calls if "secrets create marvin-app-password" in c]
    assert len(secret_creates) == 1
    assert "--data-file=-" in secret_creates[0]

    m = re.search(r"Generated APP_PASSWORD:\s*(\S+)", res.stdout)
    assert m is not None, res.stdout
    pw = m.group(1)
    assert len(pw) >= 24


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_rerun_reuses_existing_resources(tmp_path):
    res, calls = _run_script(
        tmp_path,
        "--project",
        "proj-cpu",
        "--timezone",
        "Europe/London",
        existing=True,
    )
    assert res.returncode == 0, res.stderr
    assert not any(
        " create" in l
        for l in calls
        if ("instances" in l or "disks" in l or "addresses" in l)
    )
    assert not any("secrets create" in l for l in calls)
    assert "Generated APP_PASSWORD:" not in res.stdout


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_metadata_carries_secret_names_not_values(tmp_path):
    res, calls = _run_script(
        tmp_path,
        "--project",
        "proj-cpu",
        "--timezone",
        "Europe/London",
    )
    assert res.returncode == 0, res.stderr
    m = re.search(r"Generated APP_PASSWORD:\s*(\S+)", res.stdout)
    assert m is not None
    pw = m.group(1)
    assert all(pw not in c for c in calls)


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_resize_stops_sets_type_then_starts_in_order(tmp_path):
    res, calls = _run_script(
        tmp_path,
        "--project",
        "proj-cpu",
        "--resize",
        "e2-standard-16",
    )
    assert res.returncode == 0, res.stderr
    stop_idx = next(i for i, c in enumerate(calls) if "compute instances stop marvin-cpu" in c)
    type_idx = next(
        i
        for i, c in enumerate(calls)
        if "compute instances set-machine-type marvin-cpu" in c and "e2-standard-16" in c
    )
    start_idx = next(i for i, c in enumerate(calls) if "compute instances start marvin-cpu" in c)
    assert stop_idx < type_idx < start_idx


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_dry_run_makes_no_calls(tmp_path):
    res, calls = _run_script(
        tmp_path,
        "--project",
        "proj-cpu",
        "--timezone",
        "Europe/London",
        "--dry-run",
    )
    assert res.returncode == 0, res.stderr
    assert calls == []
    assert "[dry-run]" in res.stdout


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_prints_ip_and_duckdns_hint_without_token(tmp_path):
    res, _ = _run_script(
        tmp_path,
        "--project",
        "proj-cpu",
        "--timezone",
        "Europe/London",
    )
    assert res.returncode == 0, res.stderr
    assert "34.77.10.20" in res.stdout
    assert "duckdns.org/update?domains=marvin-the-citebot&token=<YOUR_TOKEN>" in res.stdout
