#!/usr/bin/env bash
# 将已校验的导出模型目录发布至 Hugging Face 仓库，并按需创建不可变发布标签。
set -euo pipefail

CONFIG=""
OUT_ROOT="local/out"
VERSION=""
DRY_RUN=1
CONFIRM=0
REPLACE_TAG=0
VERBOSE=0

die() {
  echo "Error: $*" >&2
  exit 1
}

vlog() {
  if [ "${VERBOSE}" -eq 1 ]; then
    echo "verbose: $*" >&2
  fi
}

usage() {
  cat <<'EOF'
Usage: publish_hf.sh --config PATH [OPTIONS]

Publish a verified ONNX model directory to Hugging Face via the `hf` CLI.
Refuses to push by default; pass --confirm to perform the upload.

Options:
  --config PATH     Model YAML config file (required)
  --out-root PATH   Root directory containing exported models (default: local/out)
  --version TAG     CalVer tag (e.g. v26.12.5 or v26.12.5-rc1 on an isolated branch)
  --check-version TAG  Validate a version and exit without publishing
  --dry-run         Print the upload plan without pushing (default)
  --confirm         Actually upload to Hugging Face (requires HF_TOKEN)
  --replace-tag     Delete an existing remote HF tag of the same name before recreating it
  -v, --verbose     Print diagnostic details to stderr
  -h, --help        Show this help message

Exit codes:
  0  Success
  1  Usage or runtime error
  2  Precondition not met (missing tool, artifact, or HF_TOKEN)
EOF
}

validate_version() {
  # 正式版保留原有日期及序号格式，候选版使用独立分支。
  if [ -n "$1" ] && ! [[ "$1" =~ ^v[1-9][0-9]*\.([1-9]|1[0-2])\.([1-9]|[12][0-9]|3[01])(-(rc)?[1-9][0-9]*)?$ ]]; then
    die "invalid version (expected vYY.M.D, vYY.M.D-N or vYY.M.D-rcN)"
  fi
}

if [ "${1:-}" = "--check-version" ]; then
  [ "$#" -eq 2 ] || die "--check-version requires a value"
  validate_version "$2"
  exit 0
fi

while [ $# -gt 0 ]; do
  case "$1" in
    --config)
      [ $# -ge 2 ] || die "--config requires a value"
      CONFIG="$2"
      shift 2
      ;;
    --out-root)
      [ $# -ge 2 ] || die "--out-root requires a value"
      OUT_ROOT="$2"
      shift 2
      ;;
    --version)
      [ $# -ge 2 ] || die "--version requires a value"
      VERSION="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      CONFIRM=0
      shift
      ;;
    --confirm)
      DRY_RUN=0
      CONFIRM=1
      shift
      ;;
    --replace-tag)
      REPLACE_TAG=1
      shift
      ;;
    -v|--verbose)
      VERBOSE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    -*)
      usage >&2
      die "unknown option: ${1}"
      ;;
    *)
      usage >&2
      die "unexpected argument: ${1}"
      ;;
  esac
done

[ -n "${CONFIG}" ] || { usage >&2; die "--config is required"; }
[ -f "${CONFIG}" ] || { echo "Error: config file not found: ${CONFIG}" >&2; exit 2; }

validate_version "${VERSION}"
REVISION_ARGS=()
if [[ "${VERSION}" == *-rc* ]]; then
  [ "${REPLACE_TAG}" -eq 0 ] || die "Cannot replace a release candidate tag"
  REVISION_ARGS=(--revision "candidate-${VERSION}")
fi

# 优先使用本地 venv 或系统 python3 读取 YAML 字段
PYTHON_BIN=""
if [ -x ".venv/bin/python" ]; then
  PYTHON_BIN=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  echo "Error: python3 is required to parse ${CONFIG}" >&2
  exit 2
fi

mapfile -t CFG_FIELDS < <("${PYTHON_BIN}" - "${CONFIG}" <<'PY'
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh)
print(cfg["model_id"])
print(cfg["publish"]["hf_repo"])
print("1" if cfg["publish"].get("private", False) else "0")
print(cfg["upstream"]["repo"])
print(cfg["upstream"]["revision"])
PY
)

MODEL_ID="${CFG_FIELDS[0]}"
HF_REPO="${CFG_FIELDS[1]}"
IS_PRIVATE="${CFG_FIELDS[2]}"
UPSTREAM_REPO="${CFG_FIELDS[3]}"
UPSTREAM_REV="${CFG_FIELDS[4]}"
MODEL_DIR="${OUT_ROOT}/${MODEL_ID}"

[ -d "${MODEL_DIR}" ] || { echo "Error: model directory not found: ${MODEL_DIR}" >&2; exit 2; }
[ -s "${MODEL_DIR}/meta.json" ] || { echo "Error: missing meta.json in ${MODEL_DIR} (run make manifest first)" >&2; exit 2; }
[ -s "${MODEL_DIR}/checksums.sha256" ] || { echo "Error: missing checksums.sha256 in ${MODEL_DIR}" >&2; exit 2; }
[ -s "${MODEL_DIR}/README.md" ] || { echo "Error: missing README.md in ${MODEL_DIR}" >&2; exit 2; }

COMMIT_MSG="export ${MODEL_ID} from ${UPSTREAM_REPO}@${UPSTREAM_REV:0:7}"
if [ -n "${VERSION}" ]; then
  COMMIT_MSG="${COMMIT_MSG} (${VERSION})"
fi

if [ "${DRY_RUN}" -eq 1 ] || [ "${CONFIRM}" -eq 0 ]; then
  echo "dry-run: model_dir=${MODEL_DIR}" >&2
  echo "dry-run: target=https://huggingface.co/${HF_REPO} (private=${IS_PRIVATE})" >&2
  if [ "${#REVISION_ARGS[@]}" -gt 0 ]; then
    echo "dry-run: would create isolated HF branch ${REVISION_ARGS[1]}" >&2
  fi
  echo "dry-run: commit_message=${COMMIT_MSG}" >&2
  if [ -n "${VERSION}" ]; then
    echo "dry-run: would create HF tag ${VERSION}" >&2
  fi
  echo "dry-run: pass --confirm to execute upload" >&2
  exit 0
fi

[ -n "${HF_TOKEN:-}" ] || { echo "Error: HF_TOKEN environment variable is required for --confirm" >&2; exit 2; }

HF_BIN=""
if command -v hf >/dev/null 2>&1; then
  HF_BIN="hf"
elif [ -x ".venv/bin/hf" ]; then
  HF_BIN=".venv/bin/hf"
else
  echo "Error: hf CLI not found (install via brew install huggingface-cli or pip install huggingface-hub)" >&2
  exit 2
fi

vlog "using hf binary: ${HF_BIN}"

# 先确保目标模型仓存在（幂等）
CREATE_ARGS=("repos" "create" "${HF_REPO}" "--repo-type" "model" "--exist-ok")
if [ "${IS_PRIVATE}" -eq 1 ]; then
  CREATE_ARGS+=("--private")
fi
"${HF_BIN}" "${CREATE_ARGS[@]}" >&2

if [ "${#REVISION_ARGS[@]}" -gt 0 ]; then
  "${HF_BIN}" repos branch create "${HF_REPO}" "${REVISION_ARGS[1]}" --repo-type model --exist-ok >&2
fi

echo "Uploading ${MODEL_DIR} -> ${HF_REPO}..." >&2
"${HF_BIN}" upload "${HF_REPO}" "${MODEL_DIR}" . \
  --repo-type model \
  "${REVISION_ARGS[@]}" --commit-message "${COMMIT_MSG}" >&2

if [ -n "${VERSION}" ]; then
  if [ "${REPLACE_TAG}" -eq 1 ]; then
    echo "Deleting existing HF tag ${VERSION} on ${HF_REPO} (if present)..." >&2
    "${HF_BIN}" repos tag delete "${HF_REPO}" "${VERSION}" --repo-type model -y >&2 || true
  fi
  echo "Creating HF tag ${VERSION} on ${HF_REPO}..." >&2
  "${HF_BIN}" repos tag create "${HF_REPO}" "${VERSION}" \
    --repo-type model \
    "${REVISION_ARGS[@]}" --message "Release ${VERSION} (${UPSTREAM_REPO}@${UPSTREAM_REV:0:7})" >&2
fi

echo "https://huggingface.co/${HF_REPO}"
