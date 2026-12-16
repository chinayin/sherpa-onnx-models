#!/usr/bin/env bash
# Shell 脚本离线自测套件（遵循 gox-code-rules:shell 规范）。
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

PASS=0
FAIL=0

ok() {
  echo "  [PASS] ${1}"
  PASS=$((PASS + 1))
}

bad() {
  echo "  [FAIL] ${1}"
  FAIL=$((FAIL + 1))
}

# 1. bare $VAR 后紧跟非 ASCII 字节门禁
if LC_ALL=C grep -nE '\$[A-Za-z_][A-Za-z0-9_]*[^ -~]' "${SCRIPT_DIR}"/*.sh >/dev/null 2>&1; then
  bad "bare \$VAR followed by non-ASCII byte detected"
else
  ok "no bare \$VAR before non-ASCII byte"
fi

# 2. prepare_runner.sh --help 与 --dry-run
if bash "${SCRIPT_DIR}/prepare_runner.sh" --help >/dev/null 2>&1; then
  ok "prepare_runner.sh --help exits 0"
else
  bad "prepare_runner.sh --help failed"
fi

if bash "${SCRIPT_DIR}/prepare_runner.sh" --dry-run --swap-gb 8 >/dev/null 2>&1; then
  ok "prepare_runner.sh --dry-run exits 0"
else
  bad "prepare_runner.sh --dry-run failed"
fi

if bash "${SCRIPT_DIR}/prepare_runner.sh" --swap-gb abc >/dev/null 2>&1; then
  bad "prepare_runner.sh should reject non-numeric --swap-gb"
else
  ok "prepare_runner.sh rejects invalid --swap-gb"
fi

# 3. publish_hf.sh 参数与安全防护检查
if bash "${SCRIPT_DIR}/publish_hf.sh" --help >/dev/null 2>&1; then
  ok "publish_hf.sh --help exits 0"
else
  bad "publish_hf.sh --help failed"
fi

if bash "${SCRIPT_DIR}/publish_hf.sh" >/dev/null 2>&1; then
  bad "publish_hf.sh should fail without --config"
else
  ok "publish_hf.sh rejects missing --config"
fi

# 构造临时导出目录测试 dry-run、非法 tag 拦截与缺少 HF_TOKEN 返回 2
MOCK_OUT="${TMP}/out/sherpa-onnx-qwen3-asr-1.7B-int8"
mkdir -p "${MOCK_OUT}"
printf '{}\n' > "${MOCK_OUT}/meta.json"
printf 'deadbeef  conv_frontend.onnx\n' > "${MOCK_OUT}/checksums.sha256"
printf '# card\n' > "${MOCK_OUT}/README.md"

if (cd "${REPO_ROOT}" && bash "${SCRIPT_DIR}/publish_hf.sh" \
  --config configs/qwen3-asr-1.7b-int8.yaml \
  --out-root "${TMP}/out" \
  --version v26.12.5 \
  --dry-run >/dev/null 2>&1); then
  ok "publish_hf.sh --dry-run succeeds with valid CalVer tag"
else
  bad "publish_hf.sh --dry-run failed"
fi

if (cd "${REPO_ROOT}" && bash "${SCRIPT_DIR}/publish_hf.sh" \
  --config configs/qwen3-asr-1.7b-int8.yaml \
  --out-root "${TMP}/out" \
  --version v26.01.05 \
  --dry-run >/dev/null 2>&1); then
  bad "publish_hf.sh should reject zero-padded CalVer tag v26.01.05"
else
  ok "publish_hf.sh rejects zero-padded CalVer tag"
fi

(cd "${REPO_ROOT}" && env -u HF_TOKEN bash "${SCRIPT_DIR}/publish_hf.sh" \
  --config configs/qwen3-asr-1.7b-int8.yaml \
  --out-root "${TMP}/out" \
  --confirm >/dev/null 2>&1)
RC=$?
if [ "${RC}" -eq 2 ]; then
  ok "publish_hf.sh --confirm without HF_TOKEN exits 2"
else
  bad "publish_hf.sh --confirm without HF_TOKEN exited ${RC}, expected 2"
fi

# 4. 用本地替身验证候选发布不会向默认分支上传文件
mkdir -p "${TMP}/bin"
cat > "${TMP}/bin/hf" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "${HF_CALLS}"
MOCK
chmod +x "${TMP}/bin/hf"

mock_publish() {
  (cd "${REPO_ROOT}" && PATH="${TMP}/bin:${PATH}" HF_TOKEN=mock-hf-token HF_CALLS="${TMP}/calls" \
    bash "${SCRIPT_DIR}/publish_hf.sh" --config configs/qwen3-asr-1.7b-int8.yaml \
    --out-root "${TMP}/out" --confirm "$@") >/dev/null 2>&1
}

if mock_publish --version v26.12.17-rc1 &&
  grep -q '^repos branch create .* candidate-v26.12.17-rc1 ' "${TMP}/calls" &&
  grep -q '^upload .* --revision candidate-v26.12.17-rc1 ' "${TMP}/calls" &&
  grep -q '^repos tag create .* v26.12.17-rc1 .* --revision candidate-v26.12.17-rc1 ' "${TMP}/calls"; then
  ok "candidate upload and tag use the same isolated branch"
else
  bad "candidate branch isolation failed"
fi
: > "${TMP}/calls"
if mock_publish --version v26.12.17-rc0 || mock_publish --version v26.12.17-rc1 --replace-tag || [ -s "${TMP}/calls" ]; then
  bad "invalid candidate or tag replacement was accepted"
else
  ok "invalid candidate and tag replacement rejected before upload"
fi
if mock_publish --version v26.12.17-1 && grep -q '^upload ' "${TMP}/calls" &&
  ! grep -Eq 'branch create|--revision' "${TMP}/calls"; then
  ok "stable upload still uses the default branch"
else
  bad "stable upload changed unexpectedly"
fi

echo "result: PASS=${PASS} FAIL=${FAIL}"
[ "${FAIL}" -eq 0 ]
