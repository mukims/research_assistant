"""Tests for deploy/gcp_cpu_vm.sh provisioning, idempotency, resize, and secret safety."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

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


def _run_script(
    tmp_path: Path, *args: str, existing: bool = False
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    calls_log = tmp_path / "gcloud_calls.log"
    calls_log.write_text("", encoding="utf-8")
    _make_gcloud_stub(bin_dir, calls_log, existing=existing)

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("GCP_PROJECT", "APP_PASSWORD", "GEMINI_API_KEY", "UNPAYWALL_EMAIL")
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


@unittest.skipIf(os.name == "nt" or not shutil.which("bash"), "needs bash")
class TestGcpCpuVm(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_path = Path(self._tmp.name)

    def test_requires_project_and_timezone(self):
        res_no_tz, _ = _run_script(self.tmp_path / "notz", "--project", "proj-cpu")
        self.assertEqual(res_no_tz.returncode, 2)
        self.assertIn("--timezone", res_no_tz.stderr)

        res_no_proj, _ = _run_script(self.tmp_path / "noproj", "--timezone", "Europe/London")
        self.assertEqual(res_no_proj.returncode, 2)
        self.assertIn("--project", res_no_proj.stderr)

    def test_fresh_deploy_creates_everything(self):
        res, calls = _run_script(
            self.tmp_path,
            "--project",
            "proj-cpu",
            "--timezone",
            "Europe/London",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        joined = "\n".join(calls)

        self.assertIn("iam service-accounts create", joined)
        self.assertIn("roles/aiplatform.user", joined)
        self.assertIn("roles/artifactregistry.reader", joined)
        self.assertTrue(
            any(
                "secrets add-iam-policy-binding marvin-app-password" in c
                and "roles/secretmanager.secretAccessor" in c
                for c in calls
            )
        )
        self.assertFalse(
            any("projects add-iam-policy-binding" in c and "secretAccessor" in c for c in calls)
        )
        self.assertTrue(
            any("compute addresses create" in c and "europe-west1" in c for c in calls)
        )
        self.assertTrue(
            any(
                "compute firewall-rules create" in c and "tcp:80" in c and "443" in c
                for c in calls
            )
        )
        self.assertTrue(
            any("artifacts repositories create marvin" in c and "europe-west1" in c for c in calls)
        )

        build_idx = next(
            i for i, c in enumerate(calls) if "builds submit" in c and "cloudbuild.yaml" in c
        )
        vm_idx = next(
            i for i, c in enumerate(calls) if "compute instances create marvin-cpu" in c
        )
        self.assertLess(build_idx, vm_idx)
        self.assertIn("_REGION=europe-west1", calls[build_idx])

        self.assertTrue(any("compute disks create" in c and "50GB" in c for c in calls))

        vm_cmd = calls[vm_idx]
        self.assertIn("e2-highmem-16", vm_cmd)
        self.assertNotIn("unpaywall-email=", vm_cmd)
        self.assertIn("europe-west1-b", vm_cmd)
        self.assertIn("startup-script=", vm_cmd)
        self.assertIn("vm-startup.sh", vm_cmd)
        self.assertIn("marvin-compose=", vm_cmd)
        self.assertIn("docker-compose.vm.yml", vm_cmd)
        self.assertIn("marvin-caddyfile=", vm_cmd)
        self.assertIn("Caddyfile", vm_cmd)
        self.assertIn("marvin-image=europe-west1-docker.pkg.dev/proj-cpu/marvin/marvin:latest", vm_cmd)
        self.assertIn("marvin-domain=marvin-the-citebot.duckdns.org", vm_cmd)
        self.assertIn("vertex-project=proj-cpu", vm_cmd)
        self.assertIn("app-password-secret=marvin-app-password", vm_cmd)

        sched_cmd = next(c for c in calls if "resource-policies create instance-schedule" in c)
        self.assertIn("0 12 * * MON-FRI", sched_cmd)
        self.assertIn("0 22 * * MON-FRI", sched_cmd)
        self.assertIn("Europe/London", sched_cmd)

    def test_missing_password_secret_is_generated_and_printed_once(self):
        res, calls = _run_script(
            self.tmp_path,
            "--project",
            "proj-cpu",
            "--timezone",
            "Europe/London",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        secret_creates = [c for c in calls if "secrets create marvin-app-password" in c]
        self.assertEqual(len(secret_creates), 1)
        self.assertIn("--data-file=-", secret_creates[0])

        m = re.search(r"Generated APP_PASSWORD:\s*(\S+)", res.stdout)
        self.assertIsNotNone(m, res.stdout)
        pw = m.group(1)
        self.assertGreaterEqual(len(pw), 24)

    def test_rerun_reuses_existing_resources(self):
        res, calls = _run_script(
            self.tmp_path,
            "--project",
            "proj-cpu",
            "--timezone",
            "Europe/London",
            existing=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertFalse(
            any(
                " create" in l
                for l in calls
                if ("instances" in l or "disks" in l or "addresses" in l)
            )
        )
        self.assertFalse(any("secrets create" in l for l in calls))
        self.assertNotIn("Generated APP_PASSWORD:", res.stdout)

    def test_metadata_carries_secret_names_not_values(self):
        res, calls = _run_script(
            self.tmp_path,
            "--project",
            "proj-cpu",
            "--timezone",
            "Europe/London",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        m = re.search(r"Generated APP_PASSWORD:\s*(\S+)", res.stdout)
        self.assertIsNotNone(m)
        pw = m.group(1)
        self.assertTrue(all(pw not in c for c in calls))

    def test_resize_stops_sets_type_then_starts_in_order(self):
        res, calls = _run_script(
            self.tmp_path,
            "--project",
            "proj-cpu",
            "--resize",
            "e2-standard-16",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        stop_idx = next(
            i for i, c in enumerate(calls) if "compute instances stop marvin-cpu" in c
        )
        type_idx = next(
            i
            for i, c in enumerate(calls)
            if "compute instances set-machine-type marvin-cpu" in c and "e2-standard-16" in c
        )
        start_idx = next(
            i for i, c in enumerate(calls) if "compute instances start marvin-cpu" in c
        )
        self.assertTrue(stop_idx < type_idx < start_idx)

    def test_dry_run_makes_no_calls(self):
        res, calls = _run_script(
            self.tmp_path,
            "--project",
            "proj-cpu",
            "--timezone",
            "Europe/London",
            "--dry-run",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(calls, [])
        self.assertIn("[dry-run]", res.stdout)

    def test_prints_ip_and_duckdns_hint_without_token(self):
        res, _ = _run_script(
            self.tmp_path,
            "--project",
            "proj-cpu",
            "--timezone",
            "Europe/London",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("34.77.10.20", res.stdout)
        self.assertIn(
            "duckdns.org/update?domains=marvin-the-citebot&token=<YOUR_TOKEN>", res.stdout
        )

    def test_redeploy_updates_metadata_and_uses_noninteractive_ssh(self):
        res, calls = _run_script(
            self.tmp_path / "redeploy",
            "--project",
            "proj-cpu",
            "--unpaywall-email",
            "researcher@example.org",
            "--redeploy",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        build_idx = next(
            i for i, c in enumerate(calls) if "builds submit" in c and "cloudbuild.yaml" in c
        )
        meta_idx = next(
            i for i, c in enumerate(calls) if "compute instances add-metadata marvin-cpu" in c
        )
        ssh_idx = next(
            i for i, c in enumerate(calls) if "compute ssh marvin-cpu" in c
        )
        self.assertTrue(build_idx < meta_idx < ssh_idx)
        self.assertIn("unpaywall-email=researcher@example.org", calls[meta_idx])
        ssh_cmd = calls[ssh_idx]
        self.assertIn("--quiet", ssh_cmd)
        self.assertIn("BatchMode=yes", ssh_cmd)
        self.assertIn("ConnectTimeout=15", ssh_cmd)
        self.assertIn("ServerAliveInterval=30", ssh_cmd)
        self.assertIn("ServerAliveCountMax=10", ssh_cmd)
        self.assertIn("startup-script | sudo bash", ssh_cmd)

    def test_redeploy_omits_unpaywall_email_when_unset(self):
        res, calls = _run_script(
            self.tmp_path / "redeploy_no_email",
            "--project",
            "proj-cpu",
            "--redeploy",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        meta_cmd = next(
            c for c in calls if "compute instances add-metadata marvin-cpu" in c
        )
        self.assertNotIn("unpaywall-email=", meta_cmd)

    def test_help_reports_e2_highmem_16_default(self):
        res, calls = _run_script(self.tmp_path / "help", "--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(calls, [])
        self.assertIn("default: e2-highmem-16", res.stdout)
        self.assertNotIn("e2-highmem-8", res.stdout)


if __name__ == "__main__":
    unittest.main()
