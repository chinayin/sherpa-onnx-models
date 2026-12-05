# sherpa-onnx-models

[English](README.md)

面向 `sherpa-onnx` 的可复现、可审计 ONNX 模型导出与量化构建工厂，制品发布至 Hugging Face [`chinayin`](https://huggingface.co/chinayin) 组织。

## 概述

本仓库**只存构建配方、锁定的上游权重引用、校验门禁与 CI 工作流**，绝不提交大模型权重。每次发布到 Hugging Face 的模型制品均具备完整溯源链：

1. 锁死 40 位 commit SHA 的官方原始权重（如 `Qwen/Qwen3-ASR-1.7B@7278e1e70fe206f11671096ffdd38061171dd6e5`）；
2. 本仓库内经过审计的导出与量化脚本（基于 `k2-fsa/sherpa-onnx` 官方导出逻辑增强，补齐 `thinker_config` 解析、分进程低内存加载及 >2 GiB 外部权重支持）；
3. 公开的 GitHub Actions 构建日志、自动生成的 `meta.json` 与 `checksums.sha256`。

## 支持模型

| 配置文件 | 官方上游权重 | 目标 HF 仓库 | 量化策略 |
| :--- | :--- | :--- | :--- |
| `configs/qwen3-asr-0.6b-int8.yaml` | `Qwen/Qwen3-ASR-0.6B` | `chinayin/sherpa-onnx-qwen3-asr-0.6B-int8` | INT8 动态量化（`MatMul`/`Gemm`/`Gather`） |
| `configs/qwen3-asr-1.7b-int8.yaml` | `Qwen/Qwen3-ASR-1.7B` | `chinayin/sherpa-onnx-qwen3-asr-1.7B-int8` | INT8 动态量化（`MatMul`/`Gemm`/`Gather`） |

## 快速开始

```bash
# 查看所有命令
make help

# 运行离线单测与静态检查（与 CI 一致）
make check
```

## 通过 GitHub Actions 导出与发布

导出与发布工作流仅支持手动触发（`Actions -> Publish Model -> Run workflow`）：

1. 先用 `config=qwen3-asr-0.6b-int8`、`publish=false` 跑通整条流水线；
2. 再跑 `config=qwen3-asr-1.7b-int8`（先 `publish=false` 干跑验收，再设 `publish=true` 并指定 CalVer 标签如 `v26.12.5` 正式发布）；
3. Runner 支持默认 `ubuntu-latest`（Public 仓 16 GiB RAM + 自动清盘 + 16 GiB Swap + 分进程导出）以及 `self-hosted`（临时按量 ECS 一次性 Runner）。

请在 GitHub 仓库的 `hf-publish` Environment 中配置细粒度 `HF_TOKEN` Secret（仅授予 `chinayin` 下目标模型仓写权限）。

## 本机拉取与校验（`hf` CLI）

```bash
hf download chinayin/sherpa-onnx-qwen3-asr-1.7B-int8 \
  --revision v26.12.5 \
  --local-dir ./local/sherpa-onnx-qwen3-asr-1.7B-int8

(cd ./local/sherpa-onnx-qwen3-asr-1.7B-int8 && shasum -a 256 -c checksums.sha256)
```

## 文档

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 整体系统架构图、导出量化与门禁流程图、16 GiB Runner 内存/2 GiB 外置权重设计决策与数值等价验证结论。
- [docs/EXPORT_CONTRACT.md](docs/EXPORT_CONTRACT.md) — `sherpa-onnx` Qwen3-ASR 三段图契约、2 GiB 外部权重处理与审计记录。

## 许可证

Apache-2.0（见 [LICENSE](LICENSE)）。导出的模型权重沿用上游 `Qwen/Qwen3-ASR-*` 的 Apache-2.0 协议。
