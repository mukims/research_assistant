PYTHON ?= python3
PORT ?= 8501
GCP_REGION ?= us-central1
GCP_ZONE ?= us-central1-a
GCP_SERVICE ?= marvin
GCP_BACKEND ?= ollama-gpu

.PHONY: help install install-test test up down status docker-up docker-down gcp-dry-run gcp-deploy gcp-gpu-vm-dry-run gcp-gpu-vm dist clean

help:
	@echo "Marvin the Citebot — Developer & Distribution Targets"
	@echo ""
	@echo "  make install            Install full runtime dependencies + editable package"
	@echo "  make install-test       Install lightweight CI/test dependencies + editable package"
	@echo "  make test               Run the offline test suite"
	@echo "  make up                 Start GROBID + Streamlit UI on 127.0.0.1 (via deploy/local.sh)"
	@echo "  make down               Stop the local GROBID container"
	@echo "  make status             Check status of app, LanceDB store, GROBID, and Ollama"
	@echo "  make docker-up          Build and start the containerized stack (Marvin + GROBID)"
	@echo "  make docker-down        Stop the containerized stack"
	@echo "  make gcp-dry-run        Preview Cloud Run deploy & YAML (GCP_PROJECT=... GCP_BACKEND=ollama-gpu|gemini)"
	@echo "  make gcp-deploy         Build and deploy Marvin to Google Cloud Run (GCP_PROJECT=...)"
	@echo "  make gcp-gpu-vm-dry-run Preview GCE NVIDIA L4 GPU VM creation (GCP_PROJECT=...)"
	@echo "  make gcp-gpu-vm         Provision GCE NVIDIA L4 GPU VM for Marvin + Ollama (GCP_PROJECT=...)"
	@echo "  make dist               Build shareable source tarball and Python wheel in dist/"
	@echo "  make clean              Remove Python bytecode and test/build caches"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps -e .

install-test:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements-test.txt
	$(PYTHON) -m pip install --no-deps -e .

test:
	CITATION_LOG_FILE=0 $(PYTHON) -m pytest tests/ -v

up:
	PYTHON="$(PYTHON)" PORT="$(PORT)" deploy/local.sh up

down:
	deploy/local.sh down

status:
	PORT="$(PORT)" deploy/local.sh status

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

gcp-dry-run:
	deploy/gcp_deploy.sh --project "$(GCP_PROJECT)" --region "$(GCP_REGION)" --service "$(GCP_SERVICE)" --backend "$(GCP_BACKEND)" --dry-run --print-yaml

gcp-deploy:
	deploy/gcp_deploy.sh --project "$(GCP_PROJECT)" --region "$(GCP_REGION)" --service "$(GCP_SERVICE)" --backend "$(GCP_BACKEND)"

gcp-gpu-vm-dry-run:
	deploy/gcp_gpu_vm.sh --project "$(GCP_PROJECT)" --zone "$(GCP_ZONE)" --dry-run

gcp-gpu-vm:
	deploy/gcp_gpu_vm.sh --project "$(GCP_PROJECT)" --zone "$(GCP_ZONE)"

dist: clean
	@mkdir -p dist
	git archive --format=tar.gz --prefix=research_assistant-0.1.0/ HEAD > dist/research_assistant-0.1.0-src.tar.gz
	$(PYTHON) -m pip wheel --no-deps --no-build-isolation -w dist .
	@ls -lh dist/

clean:
	find . -maxdepth 4 \( -name "__pycache__" -o -name ".pytest_cache" -o -name "*.egg-info" -o -name "build" \) -exec rm -rf {} +
	find . -maxdepth 4 -name "*.py[cod]" -delete
