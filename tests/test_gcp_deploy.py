"""Tests for Google Cloud Run (GPU Ollama + Gemini) & GCE GPU VM deployment assets and runtime hardening."""

import errno
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_SCRIPT = ROOT / "deploy" / "gcp_deploy.sh"
GPU_VM_SCRIPT = ROOT / "deploy" / "gcp_gpu_vm.sh"
TEMPLATE_YAML = ROOT / "deploy" / "cloudrun-service.yaml"
DOCKERFILE = ROOT / "Dockerfile"
DOCKERFILE_OLLAMA = ROOT / "deploy" / "Dockerfile.ollama"
CLOUDBUILD = ROOT / "cloudbuild.yaml"
CLOUDBUILD_OLLAMA = ROOT / "cloudbuild.ollama.yaml"
COMPOSE_GPU = ROOT / "docker-compose.gpu.yml"


def _make_gcloud_stub(bin_dir: Path, calls_log: Path, missing_secret: bool = False) -> None:
    stub = bin_dir / "gcloud"
    missing_flag = "1" if missing_secret else "0"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "gcloud $*" >> "{calls_log}"\n'
        'if [ "$1" = "config" ] && [ "$2" = "get-value" ]; then echo ""; exit 0; fi\n'
        f'if [ "$1" = "secrets" ] && [ "$2" = "describe" ] && [ "{missing_flag}" = "1" ]; then exit 1; fi\n'
        'if [ "$1" = "run" ] && [ "$2" = "services" ] && [ "$3" = "describe" ]; then echo "https://marvin-xyz.a.run.app"; exit 0; fi\n'
        "exit 0\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)


class TestContainerAndBuildSpecs(unittest.TestCase):
    def test_dockerfile_honors_dynamic_cloud_run_port(self):
        text = DOCKERFILE.read_text(encoding="utf-8")
        self.assertIn("${PORT:-8501}", text)
        self.assertIn("/_stcore/health", text)
        self.assertIn("exec python -m streamlit run app.py", text)
        self.assertIn("/data", text)

    def test_dockerfile_ollama_bakes_gemma4_and_embedding_models(self):
        text = DOCKERFILE_OLLAMA.read_text(encoding="utf-8")
        self.assertIn("ARG OLLAMA_MODEL=gemma4:e2b", text)
        self.assertIn("ARG OLLAMA_EMBED_MODEL=embeddinggemma-2", text)
        self.assertIn("OLLAMA_KEEP_ALIVE=-1", text)
        self.assertIn("OLLAMA_MAX_LOADED_MODELS=2", text)
        self.assertIn('ENTRYPOINT ["ollama", "serve"]', text)

    def test_cloudbuild_yamls_valid_and_target_artifact_registry(self):
        cb = yaml.safe_load(CLOUDBUILD.read_text(encoding="utf-8"))
        self.assertEqual(cb["options"]["logging"], "CLOUD_LOGGING_ONLY")
        self.assertIn("_TAG", cb["substitutions"])

        cb_ollama = yaml.safe_load(CLOUDBUILD_OLLAMA.read_text(encoding="utf-8"))
        self.assertEqual(cb_ollama["options"]["logging"], "CLOUD_LOGGING_ONLY")
        self.assertEqual(cb_ollama["substitutions"]["_OLLAMA_MODEL"], "gemma4:e2b")
        self.assertEqual(cb_ollama["substitutions"]["_OLLAMA_EMBED_MODEL"], "embeddinggemma-2")

    def test_compose_gpu_overlay_valid_with_nvidia_device(self):
        doc = yaml.safe_load(COMPOSE_GPU.read_text(encoding="utf-8"))
        ollama_svc = doc["services"]["ollama"]
        devices = ollama_svc["deploy"]["resources"]["reservations"]["devices"]
        self.assertEqual(devices[0]["driver"], "nvidia")
        self.assertIn("gpu", devices[0]["capabilities"])
        self.assertIn("OLLAMA_HOST=http://ollama:11434", doc["services"]["marvin"]["environment"])


@unittest.skipIf(os.name == "nt" or not shutil.which("bash"), "needs bash")
class TestGcpDeployScript(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.bin_dir = self.tmp / "bin"
        self.bin_dir.mkdir()
        self.calls = self.tmp / "gcloud_calls.log"
        self.calls.touch()

    def _run(self, script: Path, *args, missing_secret: bool = False):
        _make_gcloud_stub(self.bin_dir, self.calls, missing_secret=missing_secret)
        env = {
            **os.environ,
            "PATH": f"{self.bin_dir}{os.pathsep}{os.environ['PATH']}",
        }
        return subprocess.run(
            ["bash", str(script), *args],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )

    def test_default_ollama_gpu_mode_renders_nvidia_l4_sidecar_without_gemini_secret(self):
        out_yaml = self.tmp / "gpu.yaml"
        res = self._run(
            DEPLOY_SCRIPT,
            "--project", "demo-proj-123",
            "--region", "us-central1",
            "--unpaywall-email", "lab@example.org",
            "--dry-run",
            "--output-yaml", str(out_yaml),
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.calls.read_text().strip(), "")
        self.assertIn("cloudbuild.yaml", res.stdout)
        self.assertIn("cloudbuild.ollama.yaml", res.stdout)
        self.assertNotIn("secrets add-iam-policy-binding", res.stdout)
        self.assertNotIn("allUsers", res.stdout)

        doc = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
        tpl = doc["spec"]["template"]
        ann = tpl["metadata"]["annotations"]
        self.assertEqual(ann["run.googleapis.com/execution-environment"], "gen2")
        self.assertEqual(ann["run.googleapis.com/sessionAffinity"], "true")
        self.assertEqual(ann["run.googleapis.com/cpu-throttling"], "false")
        self.assertEqual(ann["run.googleapis.com/gpu-zonal-redundancy-disabled"], "true")
        self.assertEqual(tpl["spec"]["nodeSelector"]["run.googleapis.com/accelerator"], "nvidia-l4")

        containers = {c["name"]: c for c in tpl["spec"]["containers"]}
        self.assertEqual(set(containers.keys()), {"marvin", "ollama", "grobid"})

        marvin_env = {e["name"]: e.get("value") for e in containers["marvin"]["env"]}
        self.assertEqual(marvin_env["LLM_BACKEND"], "ollama")
        self.assertEqual(marvin_env["CITATION_EMBED_BACKEND"], "ollama")
        self.assertEqual(marvin_env["CITATION_LLM_MODEL"], "gemma4:e2b")
        self.assertEqual(marvin_env["CITATION_EMBED_MODEL"], "embeddinggemma-2")
        self.assertEqual(marvin_env["CITATION_INDEX_VERSION"], "3")
        self.assertEqual(marvin_env["OLLAMA_HOST"], "http://127.0.0.1:11434")
        self.assertNotIn("GEMINI_API_KEY", marvin_env)

        ollama_limits = containers["ollama"]["resources"]["limits"]
        self.assertEqual(ollama_limits["nvidia.com/gpu"], "1")
        self.assertEqual(ollama_limits["cpu"], "4")
        self.assertEqual(ollama_limits["memory"], "16Gi")
        self.assertEqual(containers["ollama"]["startupProbe"]["httpGet"]["path"], "/api/tags")
        self.assertEqual(tpl["spec"]["volumes"][0]["csi"]["driver"], "gcsfuse.run.googleapis.com")

    def test_ollama_gpu_custom_model_skip_ollama_build_and_no_grobid(self):
        out_yaml = self.tmp / "gpu-custom.yaml"
        res = self._run(
            DEPLOY_SCRIPT,
            "--project", "demo-proj-123",
            "--ollama-model", "gemma4:e4b",
            "--gpu-zonal-redundancy",
            "--skip-ollama-build",
            "--no-grobid",
            "--dry-run",
            "--output-yaml", str(out_yaml),
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("cloudbuild.yaml", res.stdout)
        self.assertNotIn("cloudbuild.ollama.yaml", res.stdout)

        doc = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
        tpl = doc["spec"]["template"]
        self.assertEqual(tpl["metadata"]["annotations"]["run.googleapis.com/gpu-zonal-redundancy-disabled"], "false")
        containers = {c["name"]: c for c in tpl["spec"]["containers"]}
        self.assertEqual(set(containers.keys()), {"marvin", "ollama"})
        self.assertTrue(containers["ollama"]["image"].endswith("/marvin-ollama:latest"))
        marvin_env = {e["name"]: e.get("value") for e in containers["marvin"]["env"]}
        self.assertEqual(marvin_env["CITATION_LLM_MODEL"], "gemma4:e4b")

    def test_ollama_remote_mode_requires_url_and_deploys_without_gpu_sidecar(self):
        bad = self._run(DEPLOY_SCRIPT, "--project", "demo-proj-123", "--backend", "ollama-remote", "--dry-run")
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("--ollama-url", bad.stderr)

        out_yaml = self.tmp / "remote.yaml"
        res = self._run(
            DEPLOY_SCRIPT,
            "--project", "demo-proj-123",
            "--backend", "ollama-remote",
            "--ollama-url", "https://ollama-gpu.internal:11434",
            "--no-grobid",
            "--dry-run",
            "--output-yaml", str(out_yaml),
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        doc = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
        tpl = doc["spec"]["template"]
        self.assertNotIn("nodeSelector", tpl["spec"])
        containers = {c["name"]: c for c in tpl["spec"]["containers"]}
        self.assertEqual(set(containers.keys()), {"marvin"})
        marvin_env = {e["name"]: e.get("value") for e in containers["marvin"]["env"]}
        self.assertEqual(marvin_env["OLLAMA_HOST"], "https://ollama-gpu.internal:11434")

    def test_gemini_backend_wires_secret_manager_and_no_gpu(self):
        out_yaml = self.tmp / "gemini.yaml"
        res = self._run(
            DEPLOY_SCRIPT,
            "--project", "demo-proj-123",
            "--backend", "gemini",
            "--app-password-secret", "marvin-app-pw",
            "--allow-unauthenticated",
            "--skip-build",
            "--dry-run",
            "--output-yaml", str(out_yaml),
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--member=allUsers", res.stdout)
        doc = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
        tpl = doc["spec"]["template"]
        self.assertNotIn("nodeSelector", tpl["spec"])
        containers = {c["name"]: c for c in tpl["spec"]["containers"]}
        self.assertEqual(set(containers.keys()), {"marvin", "grobid"})
        env_by_name = {e["name"]: e for e in containers["marvin"]["env"]}
        self.assertEqual(env_by_name["CITATION_INDEX_VERSION"]["value"], "4")
        self.assertEqual(env_by_name["GEMINI_API_KEY"]["valueFrom"]["secretKeyRef"]["name"], "marvin-gemini-api-key")
        self.assertEqual(env_by_name["APP_PASSWORD"]["valueFrom"]["secretKeyRef"]["name"], "marvin-app-pw")

    def test_gemini_missing_secret_fails_fast_with_safe_creation_hint(self):
        res = self._run(
            DEPLOY_SCRIPT,
            "--project", "demo-proj-123",
            "--backend", "gemini",
            "--gemini-secret", "custom-gemini-secret",
            missing_secret=True,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("custom-gemini-secret", res.stderr)
        self.assertIn("gcloud secrets create custom-gemini-secret --data-file=-", res.stderr)

    def test_invalid_instance_bounds_rejected(self):
        res = self._run(
            DEPLOY_SCRIPT,
            "--project", "demo-proj-123",
            "--min-instances", "3",
            "--max-instances", "1",
            "--dry-run",
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("invalid instance bounds", res.stderr)

    def test_gcp_gpu_vm_script_dry_run_and_spot(self):
        res = self._run(
            GPU_VM_SCRIPT,
            "--project", "demo-proj-123",
            "--zone", "us-central1-a",
            "--spot",
            "--dry-run",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.calls.read_text().strip(), "")
        self.assertIn("g2-standard-4", res.stdout)
        self.assertIn("type=nvidia-l4", res.stdout)
        self.assertIn("--provisioning-model=SPOT", res.stdout)


class TestCloudRunRuntimeHardening(unittest.TestCase):
    def test_ingest_lock_survives_gcs_fuse_enotsup(self):
        from research_assistant.shared import ingestion

        with tempfile.TemporaryDirectory() as tmp:
            lock_path = os.path.join(tmp, "ingest.lock")
            enotsup = OSError(errno.ENOTSUP, "Operation not supported")
            with patch.object(ingestion, "INGEST_LOCK_PATH", lock_path), \
                 patch.object(ingestion.fcntl, "flock", side_effect=enotsup) as mock_flock:
                entered = False
                with ingestion._ingest_lock():
                    entered = True
                self.assertTrue(entered)
                self.assertEqual(mock_flock.call_count, 1)

    def test_status_lock_and_is_ingest_locked_survive_gcs_fuse_enotsup(self):
        from research_assistant.shared import pipeline_status

        with tempfile.TemporaryDirectory() as tmp:
            status_path = os.path.join(tmp, "status.json")
            lock_path = os.path.join(tmp, "ingest.lock")
            Path(lock_path).touch()
            enotsup = OSError(errno.ENOTSUP, "Operation not supported")

            with patch.object(pipeline_status.fcntl, "flock", side_effect=enotsup):
                entered = False
                with pipeline_status._status_lock(custom_path=status_path + ".lock"):
                    entered = True
                self.assertTrue(entered)

                with patch("research_assistant.config.DATA_DIR", tmp), \
                     patch("research_assistant.config.INGEST_LOCK_PATH", lock_path):
                    self.assertFalse(pipeline_status._is_ingest_locked())

    def test_openai_embeddings_routes_gemini_models_and_handles_empty_input(self):
        from research_assistant.shared import llm

        fake_client = MagicMock()
        fake_client.embeddings.create.return_value = SimpleNamespace(
            data=[
                SimpleNamespace(index=1, embedding=[0.2, 0.3]),
                SimpleNamespace(index=0, embedding=[0.0, 0.1]),
            ]
        )
        with patch.object(llm, "GEMINI_API_KEY", "test-gemini-key"), \
             patch.object(llm, "OPENAI_BASE_URL", "https://router.huggingface.co/v1"), \
             patch.object(llm, "OPENAI_API_KEY", "other-key"), \
             patch.object(llm, "_get_openai_client", return_value=fake_client) as mock_get:
            emb = llm._OpenAIEmbeddings("gemini-embedding-001")
            mock_get.assert_called_once()
            self.assertEqual(
                mock_get.call_args.kwargs["base_url"],
                "https://generativelanguage.googleapis.com/v1beta/openai/",
            )
            self.assertEqual(mock_get.call_args.kwargs["api_key"], "test-gemini-key")

            self.assertEqual(emb.embed_documents([]), [])
            fake_client.embeddings.create.assert_not_called()

            vecs = emb.embed_documents(["a", "b"])
            self.assertEqual(vecs, [[0.0, 0.1], [0.2, 0.3]])

    def test_ollama_fallback_disabled_on_cloud_run_unless_ollama_host_set(self):
        from research_assistant.shared import llm

        with patch.dict(os.environ, {"K_SERVICE": "marvin"}, clear=False):
            os.environ.pop("OLLAMA_HOST", None)
            os.environ.pop("CITATION_DISABLE_OLLAMA_FALLBACK", None)
            self.assertFalse(llm._ollama_fallback_allowed(None))

        with patch.dict(os.environ, {"K_SERVICE": "marvin", "OLLAMA_HOST": "http://127.0.0.1:11434"}, clear=False):
            os.environ.pop("CITATION_DISABLE_OLLAMA_FALLBACK", None)
            self.assertTrue(llm._ollama_fallback_allowed(None))

    def test_grobid_fallback_notice_silent_when_sidecar_is_alive_without_docker(self):
        from research_assistant.ui import grobid as ui_grobid

        with patch.object(ui_grobid, "_check_docker_and_grobid", return_value=(False, True)), \
             patch.object(ui_grobid.st, "warning") as warn, \
             patch.object(ui_grobid.st, "info") as info:
            ui_grobid._render_docker_fallback_notice()
            warn.assert_not_called()
            info.assert_not_called()

        with patch.dict(os.environ, {"K_SERVICE": "marvin"}, clear=False), \
             patch.object(ui_grobid, "_check_docker_and_grobid", return_value=(False, False)), \
             patch.object(ui_grobid.st, "warning") as warn, \
             patch.object(ui_grobid.st, "info") as info:
            ui_grobid._render_docker_fallback_notice()
            warn.assert_not_called()
            info.assert_called_once()

    def test_model_choices_uses_ollama_on_cloud_run_gpu_and_skips_when_unset(self):
        from research_assistant.ui import common

        with patch.dict(os.environ, {"K_SERVICE": "marvin"}, clear=False), \
             patch("research_assistant.shared.llm.list_ollama_models", side_effect=AssertionError("should not probe Ollama")):
            os.environ.pop("OLLAMA_HOST", None)
            choices = common._get_model_choices()
            self.assertTrue(choices)
            self.assertTrue(all(c["backend"] == "openai" for c in choices))

        with patch.dict(os.environ, {"K_SERVICE": "marvin", "OLLAMA_HOST": "http://127.0.0.1:11434"}, clear=False), \
             patch("research_assistant.shared.llm.list_ollama_models", return_value=["gemma4:e2b"]):
            choices = common._get_model_choices()
            self.assertEqual(choices[0]["model"], "gemma4:e2b")
            self.assertEqual(choices[0]["backend"], "ollama")

    def test_lance_connection_does_not_makedirs_on_gcs_uri(self):
        from research_assistant.shared import lance_store

        fake_lancedb = MagicMock()
        with patch.object(lance_store, "lancedb", fake_lancedb), \
             patch.object(lance_store.os, "makedirs") as mock_makedirs:
            lance_store.get_lance_connection("gs://marvin-bucket/lancedb")
            mock_makedirs.assert_not_called()
            fake_lancedb.connect.assert_called_once_with("gs://marvin-bucket/lancedb")


if __name__ == "__main__":
    unittest.main()
