.DEFAULT_GOAL := help
.PHONY: help test lint check fetch export quantize verify manifest publish clean ensure-dev-venv

# 默认使用本地隔离虚拟环境，避免污染系统 Python
VENV_DIR     ?= .venv
PYTHON       ?= $(VENV_DIR)/bin/python
RUFF         ?= $(VENV_DIR)/bin/ruff
PYTEST       ?= $(VENV_DIR)/bin/pytest
SHELL_SCRIPTS := scripts/prepare_runner.sh scripts/publish_hf.sh scripts/test.sh

# 导出流水线参数（所有大文件只落入已忽略的 /local/ 目录）
CONFIG       ?= configs/qwen3-asr-1.7b-int8.yaml
LOCAL_DIR    ?= local
UPSTREAM_DIR ?= $(LOCAL_DIR)/upstream
OUT_DIR      ?= $(LOCAL_DIR)/out
VERSION      ?=
DRY_RUN      ?= 1
REPLACE_TAG  ?= 0

help: ## Show help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-13s - %s\n", $$1, $$2}'

ensure-dev-venv:
	@if [ ! -x "$(PYTEST)" ] || [ ! -x "$(RUFF)" ]; then \
		if command -v uv >/dev/null 2>&1; then \
			py_ver=$$(cat .python-version); \
			uv venv --python "$$py_ver" "$(VENV_DIR)" >/dev/null 2>&1 || uv venv "$(VENV_DIR)"; \
			uv pip install --python "$(PYTHON)" --group dev; \
		elif command -v python3 >/dev/null 2>&1; then \
			python3 -m venv "$(VENV_DIR)"; \
			"$(PYTHON)" -m pip install --group dev; \
		else \
			echo "Error: uv or python3 is required to create $(VENV_DIR)" >&2; \
			exit 2; \
		fi; \
	fi

test: ensure-dev-venv ## Run offline unit tests and shell self-tests
	@"$(PYTEST)" -q tests
	@bash scripts/test.sh

lint: ensure-dev-venv ## Run ruff and shellcheck static checks
	@"$(RUFF)" check scripts tests
	@"$(RUFF)" format --check scripts tests
	@command -v shellcheck >/dev/null 2>&1 || { echo "Error: shellcheck is required (install via brew install shellcheck or apt-get install shellcheck)" >&2; exit 2; }
	@shellcheck $(SHELL_SCRIPTS)
	@if LC_ALL=C grep -nE '\$$[A-Za-z_][A-Za-z0-9_]*[^ -~]' $(SHELL_SCRIPTS); then \
		echo "Error: bare \$$VAR followed by a non-ASCII byte above; use \$${VAR}" >&2; \
		exit 1; \
	fi

check: test lint ## Full local check (run before commit)

fetch: ## Download pinned upstream safetensors and tokenizer from Hugging Face
	@"$(PYTHON)" scripts/fetch_upstream.py --config "$(CONFIG)" --upstream-root "$(UPSTREAM_DIR)"

export: ## Export conv_frontend, encoder, decoder, and tokenizer in isolated processes
	@"$(PYTHON)" scripts/export_qwen3_asr.py --config "$(CONFIG)" --upstream-root "$(UPSTREAM_DIR)" --out-root "$(OUT_DIR)" --component tokenizer
	@"$(PYTHON)" scripts/export_qwen3_asr.py --config "$(CONFIG)" --upstream-root "$(UPSTREAM_DIR)" --out-root "$(OUT_DIR)" --component conv_frontend
	@"$(PYTHON)" scripts/export_qwen3_asr.py --config "$(CONFIG)" --upstream-root "$(UPSTREAM_DIR)" --out-root "$(OUT_DIR)" --component encoder
	@"$(PYTHON)" scripts/export_qwen3_asr.py --config "$(CONFIG)" --upstream-root "$(UPSTREAM_DIR)" --out-root "$(OUT_DIR)" --component decoder
	@"$(PYTHON)" scripts/verify_contract.py --config "$(CONFIG)" --out-root "$(OUT_DIR)" --stage fp32

quantize: ## Quantize encoder and decoder to INT8 in a pure-ORT process (no torch)
	@"$(PYTHON)" scripts/quantize_onnx.py --config "$(CONFIG)" --out-root "$(OUT_DIR)"
	@"$(PYTHON)" scripts/verify_contract.py --config "$(CONFIG)" --out-root "$(OUT_DIR)" --stage final

verify: ## Run sherpa-onnx runtime gate checks on the exported model
	@if [ -n "$(VERIFY_WAV)" ]; then \
		"$(PYTHON)" scripts/verify_runtime.py --config "$(CONFIG)" --out-root "$(OUT_DIR)" --wav "$(VERIFY_WAV)" --expect-substring "$(EXPECT_SUBSTRING)"; \
	else \
		"$(PYTHON)" scripts/verify_runtime.py --config "$(CONFIG)" --out-root "$(OUT_DIR)"; \
	fi

manifest: ## Generate meta.json, checksums.sha256, and HF Model Card README.md
	@"$(PYTHON)" scripts/build_manifest.py --config "$(CONFIG)" --out-root "$(OUT_DIR)" --version "$(VERSION)"

publish: ## Publish exported model to Hugging Face (DRY_RUN=1 by default)
	@extra_args=""; \
	if [ "$(REPLACE_TAG)" = "1" ]; then extra_args="--replace-tag"; fi; \
	if [ "$(DRY_RUN)" = "0" ]; then \
		bash scripts/publish_hf.sh --config "$(CONFIG)" --out-root "$(OUT_DIR)" --version "$(VERSION)" --confirm $$extra_args; \
	else \
		bash scripts/publish_hf.sh --config "$(CONFIG)" --out-root "$(OUT_DIR)" --version "$(VERSION)" --dry-run $$extra_args; \
	fi

clean: ## Remove local build artifacts under local/out
	@rm -rf "$(OUT_DIR)"
