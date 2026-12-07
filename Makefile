# Policy Q&A assistant - local deployment (no Docker).
#
#   make deploy                -> check the machine, set up venvs + models, start vLLM + API in the background.
#                                 The index starts empty: upload your documents in the UI (or `make ingest`).
#   make deploy LLM_URL=http://gpu-host:8001
#                              -> machine without a GPU: run only the API, using a vLLM server elsewhere
#   make ingest DIR=/path      -> upload every PDF/DOCX/TXT/MD in a folder of YOUR documents
#   make down / status / logs  -> stop / show / tail the services
#   make eval                  -> evaluation on the synthetic eval corpus, in a separate temporary instance
#
# Everything is idempotent: re-running `make deploy` only does what is missing.

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.ONESHELL:
.DEFAULT_GOAL := help
.SILENT:   # show only the >> progress messages, not every shell line

PY          ?= python3
APP_VENV    := .venv
VLLM_VENV   := .venv-vllm
RUN_DIR     := storage/run
LOG_DIR     := storage/logs

# API_HOST=0.0.0.0 makes the UI/API reachable from other devices (NO sign-in: trusted networks only)
# VLLM_HOST=0.0.0.0 lets other machines use this GPU's LLM server (make deploy LLM_URL=http://<this-host>:8001)
API_PORT    ?= 8000
API_HOST    ?= 127.0.0.1
VLLM_PORT   ?= 8001
VLLM_HOST   ?= 127.0.0.1
API_URL     := http://127.0.0.1:$(API_PORT)
LLM_URL     ?= http://127.0.0.1:$(VLLM_PORT)
VLLM_MODEL  ?= Qwen/Qwen3-4B-AWQ
EMBED_MODEL ?= Qwen/Qwen3-Embedding-0.6B
LLM_MODEL   ?= qwen3-4b
VLLM_START_TIMEOUT ?= 900
API_START_TIMEOUT  ?= 300

# vLLM runs on this machine unless LLM_URL points somewhere else
LOCAL_VLLM := $(if $(filter http://127.0.0.1:% http://localhost:%,$(strip $(LLM_URL))),yes,)

# consumed by scripts/run_vllm.sh, scripts/run.sh and the app
export VLLM_PORT VLLM_HOST VLLM_MODEL EMBED_MODEL LLM_MODEL LLM_URL
export PORT := $(API_PORT)
export HOST := $(strip $(API_HOST))

.PHONY: help deploy preflight setup models secrets up up-vllm warmup check-llm up-api ingest down status logs test eval calibrate eval-d3m-offline eval-d3m reset distclean

help: ## list targets
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-10s %s\n", $$1, $$2}'

deploy: preflight setup models secrets up ## one command: check machine, install, download models, start vLLM + API
	docs=$$(curl -sf $(API_URL)/health | $(APP_VENV)/bin/python -c "import json,sys; print(json.load(sys.stdin)['documents'])")
	echo
	echo "Deployed. UI + API: http://$(HOST):$(API_PORT)   (LLM server: $(LLM_URL))"
	echo "Documents indexed: $$docs. Upload documents in the UI, or: make ingest DIR=/path/to/your/policies"
	[ "$(HOST)" = "127.0.0.1" ] || echo "!! The API listens on $(HOST): anyone who can reach this machine can read, upload and delete documents (no sign-in)."
	echo "Stop with 'make down'; logs with 'make logs'."

# ----------------------------------------------------------------------------- checks
preflight: ## check OS, Python, tools and GPU before installing anything
	fail=0
	[ "$$(uname -s)" = Linux ] || { echo "!! Linux is required (vLLM and the service scripts are Linux-only); found $$(uname -s)"; fail=1; }
	for t in $(PY) curl setsid nohup; do command -v $$t >/dev/null || { echo "!! '$$t' not found"; fail=1; }; done
	if command -v $(PY) >/dev/null; then
	  v=$$($(PY) -c 'import sys; print("%d.%d" % sys.version_info[:2])')
	  $(PY) -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)' \
	    && echo ">> python $$v ($(PY))" || { echo "!! Python 3.10-3.13 required, $(PY) is $$v (use: make deploy PY=python3.12)"; fail=1; }
	  $(PY) -c 'import venv, ensurepip' 2>/dev/null || { echo "!! $(PY) cannot create virtualenvs (Debian/Ubuntu: sudo apt install python3-venv)"; fail=1; }
	fi
	if [ -n "$(LOCAL_VLLM)" ]; then
	  if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
	    nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv,noheader | sed 's/^/>> GPU: /'
	  else
	    echo "!! No working NVIDIA GPU/driver (nvidia-smi). Either install one, or run only the API here and use"
	    echo "   a vLLM server on another machine:  make deploy LLM_URL=http://<gpu-host>:8001"; fail=1
	  fi
	else
	  echo ">> using remote LLM server $(LLM_URL) (no local vLLM)"
	fi
	free_gb=$$(df -Pk . | awk 'NR==2 {print int($$4/1048576)}')
	[ "$$free_gb" -ge 15 ] || echo "!! only $${free_gb} GB free disk here; first install needs ~15 GB (venvs + models)"
	[ $$fail -eq 0 ] || exit 1

# ----------------------------------------------------------------------------- setup
setup: $(APP_VENV)/.installed $(if $(LOCAL_VLLM),$(VLLM_VENV)/.installed) ## create the virtualenvs and install dependencies

$(APP_VENV)/.installed: requirements.txt
	@echo ">> app environment ($(APP_VENV))"
	[ -x $(APP_VENV)/bin/python ] || $(PY) -m venv $(APP_VENV)
	$(APP_VENV)/bin/pip install -q --upgrade pip
	# CPU-only torch for the embedder (the GPU is reserved for vLLM)
	$(APP_VENV)/bin/python -c "import torch" 2>/dev/null || \
	  $(APP_VENV)/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
	$(APP_VENV)/bin/pip install -q -r requirements.txt
	touch $@

$(VLLM_VENV)/.installed: requirements-vllm.txt
	@echo ">> vLLM environment ($(VLLM_VENV)) - large download on first run"
	[ -x $(VLLM_VENV)/bin/python ] || $(PY) -m venv $(VLLM_VENV)
	$(VLLM_VENV)/bin/pip install -q --upgrade pip
	$(VLLM_VENV)/bin/pip install -q -r requirements-vllm.txt
	touch $@

models: $(APP_VENV)/.installed ## download model weights into the Hugging Face cache (no-op if cached)
	@echo ">> models: $(strip $(if $(LOCAL_VLLM),$(VLLM_MODEL)) $(EMBED_MODEL))"
	$(APP_VENV)/bin/python scripts/download_models.py $(if $(LOCAL_VLLM),$(VLLM_MODEL)) $(EMBED_MODEL)

# ----------------------------------------------------------------------------- services
# start_service <name> <url-to-probe> <timeout-s> <command...>
define start_service
	mkdir -p $(RUN_DIR) $(LOG_DIR)
	pidf=$(RUN_DIR)/$(1).pid; logf=$(LOG_DIR)/$(1).log
	if [ -f $$pidf ] && kill -0 $$(cat $$pidf) 2>/dev/null; then
	  echo ">> $(1) already running (pid $$(cat $$pidf))"; exit 0
	fi
	if curl -sf $(2) >/dev/null; then
	  echo ">> $(1): something is already serving $(2) - not starting another"; exit 0
	fi
	echo ">> starting $(1) (log: $$logf)"
	setsid nohup $(4) > $$logf 2>&1 < /dev/null &
	echo $$! > $$pidf
	for i in $$(seq 1 $(3)); do
	  if curl -sf $(2) >/dev/null; then echo ">> $(1) ready after $${i}s"; exit 0; fi
	  if ! kill -0 $$(cat $$pidf) 2>/dev/null; then
	    echo "!! $(1) exited during startup - last log lines:"; tail -n 30 $$logf; rm -f $$pidf; exit 1
	  fi
	  sleep 1
	done
	echo "!! $(1) not ready after $(3)s - see $$logf"; exit 1
endef

# The service key travels as a curl header FILE (process substitution), never as a command-line argument.
AUTH_HEADER := -H @<(printf 'Authorization: Bearer %s\n' "$$(scripts/service_key.sh)")

secrets: ## create the service-to-service key (.secrets/service_api_key, mode 0600) if missing
	scripts/service_key.sh >/dev/null
	echo ">> service authentication key: .secrets/service_api_key (API <-> LLM/embedding/Qdrant servers)"

up: $(if $(LOCAL_VLLM),up-vllm warmup,check-llm) up-api ## start vLLM (if local) and the API, wait until healthy

up-vllm: $(VLLM_VENV)/.installed secrets
	$(call start_service,vllm,$(LLM_URL)/health,$(VLLM_START_TIMEOUT),scripts/run_vllm.sh)

warmup: # first generation loads GPU kernels (~10 s): do it now, outside the audit log
	code=$$(curl -s -o /dev/null -w '%{http_code}' $(LLM_URL)/v1/chat/completions $(AUTH_HEADER) -H 'Content-Type: application/json' \
	  -d '{"model":"$(LLM_MODEL)","messages":[{"role":"user","content":"ok"}],"max_tokens":4,"chat_template_kwargs":{"enable_thinking":false}}')
	case $$code in
	  200) echo ">> vllm warmed up (service authentication ok)" ;;
	  401) echo "!! vLLM rejected the service key (401): restart it with 'make down && make deploy'"; exit 1 ;;
	  *)   echo "!! vllm warm-up failed (HTTP $$code); the first question will be slower" ;;
	esac

check-llm: secrets # remote LLM server must be reachable, accept our service key and serve LLM_MODEL
	curl -sf --max-time 10 $(LLM_URL)/health >/dev/null || { echo "!! LLM server $(LLM_URL) not reachable"; exit 1; }
	models=$$(curl -s --max-time 10 $(AUTH_HEADER) $(LLM_URL)/v1/models)
	echo "$$models" | grep -q '"$(LLM_MODEL)"' && echo ">> remote LLM $(LLM_URL) serves $(LLM_MODEL) (authenticated)" \
	  || { echo "!! $(LLM_URL) rejected the service key or does not serve '$(LLM_MODEL)': use the GPU host's key (SERVICE_API_KEY / .secrets/service_api_key)"; exit 1; }

up-api: $(APP_VENV)/.installed
	$(call start_service,api,$(API_URL)/health,$(API_START_TIMEOUT),scripts/run.sh)

ingest: ## upload all PDF/DOCX/TXT/MD files in DIR to the running API: make ingest DIR=/path
	[ -n "$(DIR)" ] || { echo "usage: make ingest DIR=/path/to/your/policies"; exit 2; }
	$(APP_VENV)/bin/python scripts/ingest_dir.py "$(DIR)" --api $(API_URL)

down: ## stop the API and vLLM
	for svc in api vllm; do
	  pidf=$(RUN_DIR)/$$svc.pid
	  [ -f $$pidf ] || { echo ">> $$svc not running (no pid file)"; continue; }
	  pid=$$(cat $$pidf)
	  if kill -0 $$pid 2>/dev/null; then
	    echo ">> stopping $$svc (pid $$pid)"
	    kill -TERM -- -$$pid 2>/dev/null || kill -TERM $$pid
	    for i in $$(seq 1 30); do kill -0 $$pid 2>/dev/null || break; sleep 1; done
	    kill -0 $$pid 2>/dev/null && { echo "   forcing"; kill -KILL -- -$$pid 2>/dev/null || kill -KILL $$pid; }
	  fi
	  rm -f $$pidf
	done

status: ## show running services and API health
	for svc in vllm api; do
	  pidf=$(RUN_DIR)/$$svc.pid
	  if [ "$$svc" = vllm ] && [ -z "$(LOCAL_VLLM)" ]; then echo "vllm: remote ($(LLM_URL))"; continue; fi
	  if [ -f $$pidf ] && kill -0 $$(cat $$pidf) 2>/dev/null; then echo "$$svc: running (pid $$(cat $$pidf))"; else echo "$$svc: stopped"; fi
	done
	curl -sf $(API_URL)/health | $(APP_VENV)/bin/python -m json.tool || echo "API not reachable at $(API_URL)"

logs: ## tail the last lines of both service logs
	for f in $(LOG_DIR)/vllm.log $(LOG_DIR)/api.log; do echo "==> $$f"; tail -n 25 $$f 2>/dev/null || true; done

# ----------------------------------------------------------------------------- quality
test: $(APP_VENV)/.installed ## offline tests (no GPU / models needed)
	$(APP_VENV)/bin/python -m pytest -q tests/

eval: $(if $(LOCAL_VLLM),up-vllm,check-llm) ## eval on eval/corpus in a temporary separate instance -> eval/report.md (your index untouched)
	$(APP_VENV)/bin/python eval/run_eval.py

calibrate: $(if $(LOCAL_VLLM),up-vllm,check-llm) ## print retrieval scores on the eval corpus to calibrate MIN_RELEVANCE
	$(APP_VENV)/bin/python eval/calibrate.py

eval-d3m-offline: $(APP_VENV)/.installed ## D3M CAR eval, stages 1-4 (parsing, chunking, retrieval, gate); no vLLM needed
	$(APP_VENV)/bin/python eval/d3m/eval_ingestion.py --sweep 180,120,250
	$(APP_VENV)/bin/python eval/d3m/eval_retrieval.py --chunk-sizes 180,120,250

eval-d3m: $(if $(LOCAL_VLLM),up-vllm,check-llm) ## D3M CAR eval, end to end in a temporary instance -> eval/d3m/reports/e2e.md
	$(APP_VENV)/bin/python eval/d3m/eval_e2e.py

# ----------------------------------------------------------------------------- cleanup
reset: down ## stop services and delete index, registry, audit log and uploads
	scripts/reset_index.sh

distclean: reset ## reset + remove both virtualenvs (model weights stay in the HF cache)
	rm -rf $(APP_VENV) $(VLLM_VENV) storage
