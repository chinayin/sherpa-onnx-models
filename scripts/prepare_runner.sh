#!/usr/bin/env bash
# 清理 GitHub Actions ubuntu-latest 预装大体积工具并按需挂载 swap，避免 1.7B 导出磁盘爆满或 OOM。
set -euo pipefail

SWAP_GB=16
SWAP_FILE="/mnt/swapfile"
DRY_RUN=0
VERBOSE=0

die() {
  echo "Error: $*" >&2
  exit 1
}

warn() {
  echo "Warning: $*" >&2
}

vlog() {
  if [ "${VERBOSE}" -eq 1 ]; then
    echo "verbose: $*" >&2
  fi
}

usage() {
  cat <<'EOF'
Usage: prepare_runner.sh [OPTIONS]

Free disk space and optionally allocate swap on a Linux CI runner.

Options:
  --swap-gb N     Swap size in GiB (0 to skip, default: 16)
  --swap-file P   Swap file path (default: /mnt/swapfile)
  --dry-run       Print planned actions without changing the system
  -v, --verbose   Print diagnostic details to stderr
  -h, --help      Show this help message

Exit codes:
  0  Success
  1  Usage or runtime error
  2  Precondition not met (unsupported OS or missing sudo)
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --swap-gb)
      [ $# -ge 2 ] || die "--swap-gb requires a value"
      SWAP_GB="$2"
      shift 2
      ;;
    --swap-file)
      [ $# -ge 2 ] || die "--swap-file requires a value"
      SWAP_FILE="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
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

case "${SWAP_GB}" in
  ''|*[!0-9]*)
    die "--swap-gb must be a non-negative integer, got: ${SWAP_GB}"
    ;;
esac

CLEANUP_PATHS=(
  /usr/share/dotnet
  /usr/local/lib/android
  /opt/ghc
  /usr/local/.ghcup
  /usr/local/share/boost
  /opt/hostedtoolcache/CodeQL
)

if [ "${DRY_RUN}" -eq 1 ]; then
  echo "dry-run: would remove ${CLEANUP_PATHS[*]}" >&2
  if [ "${SWAP_GB}" -gt 0 ]; then
    echo "dry-run: would allocate ${SWAP_GB}G swap at ${SWAP_FILE}" >&2
  else
    echo "dry-run: would skip swap allocation (--swap-gb 0)" >&2
  fi
  exit 0
fi

if [ "$(uname -s)" != "Linux" ]; then
  echo "Error: prepare_runner.sh only supports Linux runners" >&2
  exit 2
fi

if ! command -v sudo >/dev/null 2>&1; then
  echo "Error: sudo is required on Linux runners" >&2
  exit 2
fi

echo "Disk before cleanup:" >&2
df -h / /mnt >&2 || true

for p in "${CLEANUP_PATHS[@]}"; do
  if [ -e "${p}" ]; then
    vlog "removing ${p}"
    sudo rm -rf "${p}"
  fi
done

if [ "${SWAP_GB}" -gt 0 ]; then
  swap_dir="$(dirname "${SWAP_FILE}")"
  if [ ! -d "${swap_dir}" ]; then
    warn "swap parent directory ${swap_dir} missing; falling back to /swapfile"
    SWAP_FILE="/swapfile"
  fi
  if [ ! -f "${SWAP_FILE}" ]; then
    echo "Allocating ${SWAP_GB}G swap at ${SWAP_FILE}..." >&2
    sudo fallocate -l "${SWAP_GB}G" "${SWAP_FILE}" || sudo dd if=/dev/zero of="${SWAP_FILE}" bs=1M count="$((SWAP_GB * 1024))" status=none
    sudo chmod 600 "${SWAP_FILE}"
    sudo mkswap "${SWAP_FILE}" >/dev/null
    sudo swapon "${SWAP_FILE}"
  else
    vlog "swap file ${SWAP_FILE} already exists"
  fi
fi

echo "Disk and memory after cleanup:" >&2
df -h / /mnt >&2 || true
free -h >&2 || true
