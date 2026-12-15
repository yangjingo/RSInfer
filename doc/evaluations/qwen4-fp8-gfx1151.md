# Qwen4 FP8 在 AMD 495 上的实测与验收

2026-12-15 · `feat/amd-mx495-qwen4-fp8` · [优化 RFC](../2026-12-15-qwen4-fp8-amd-max-pro-495-rfc.md)

## 可复现环境

| 项目 | 已验证配置 |
| --- | --- |
| 硬件 | Ryzen AI Max+ PRO 495，Radeon 8065S `gfx1151`，PyTorch 设备/GTT 约 91.8 GiB |
| 权重 | `Qwen/Qwen4-35B-A3B-FP8`，官方 revision `4d35041fcd017a5608bd83bb65388757919d029c`，33 个原始分片，只读挂载 |
| RSInfer 原镜像 | `vllm/vllm-openai-rocm:v0.33.0-rocm72`。已启动 CPU 小 checkpoint 与 GPU 参考服务，内含 Transformers 5.20.2，vLLM 启动官方 Qwen4 时在架构解析阶段失败。 |
| RSInfer ROCm 优化 | `ghcr.io/asf0/strix-vllm:0.3.4@sha256:a41ab508ebe960f6c542b29c2cfab0f685711a6c3b6e3fff64b2901b61cec3cb`，torch `2.14.0+rocm10.1.0`，HIP `7.16.26385`。RSInfer 直接调用独立 `strix` HIP 扩展和 ROCm Triton。 |
| 通用包快照 | `rsinfer-packages` `71a35abd8eebbad4bac7c87556046989c4d6a3f6` |
| 上游 vLLM 对照 | `nightly-rocm101@sha256:e114ba7582b967a613721e42898697969a44dd0c0ad502a2a9e0b80f8e2e2d26`，vLLM `0.35.0rc1.dev597+g2ef14f90f`，Transformers `5.26.0`，`VLLM_ROCM_USE_AITER=0`，TP1，文本服务，图已录制。 |

## 开发门禁

- G0。上游 nightly 已加载 33 个分片并完成单请求和 4 并发对测。libstrix 的 GPU 驻留 PLE 配方在权重后处理中触发设备余量保护，已记录其启动参数和 78–84 GiB 占用。CPU 驻留 PLE 表、NPU 关闭、W8 decode 副本上限 2 GiB 的配置已在本机跑通，完成无投机和 MTP=2 对测。33 个分片、权重 index 与实际 tokenizer 的 SHA-256 收录在 `.runs/amd-qwen4/checkpoint.sha256`。公开的 50.4 tok/s 与 MTP=2 的 73.1 tok/s 保留为外部参照。
- G1。模型包可安装。CPU 小模型完成分块 prefill、重复前缀和并发请求，真实四层和完整 40 层均已启动。`pkg verify --pyright --pytest` 的四道门禁通过。
- G2。生产方案选择启用 FP8 MoE、BF16 paged QSA、GDN sigmoid 输出门、一体化解码卷积、packed recurrence、支持前缀检查点的 HIP GDN prefill，以及原 BF16 权重的低行数投影和融合 HC。完整模型以 `--cuda-graph required` 录制 `[1, 2, 4, 8, 16]`，占约 206 MiB，`reason` 为空。热改后重新录图并回放成功。
- G3。对照均开启图时，英文、中文和 3072-token 稀疏输入的 8 个生成 token 一致。代码提示在 `n <= 1` 与 `n == 0` 处分歧，完整数值门禁待验证。3072-token 样本首次请求 3.90 s，同一输入复测 0.69 s，两次输出一致。原先的 GDN 故障源于第 0 层使用了错误的输出门，已修正为官方模型的 sigmoid。
- G4。第一轮四步解码时间线中 `hipBLASLt` / Tensile GEMM 共 261.4 ms，Torch 逐元素算子约 74.1 ms，FP8 MoE 约 26.4 ms。低行数投影将 512/64 单请求从 10.78 提升至 15.08 tok/s。仍需完成等配置的完整负载矩阵及 MTP=2。

## 同机筛查

两边使用同一组实际 512-token 文本、贪心采样和三轮请求。RSInfer 的上下文上限为 4096、序列上限为 4、prefill token budget 为 256。上游 nightly 的上下文上限为 34816、序列上限为 16，沿用镜像的 chunk 调度。图执行已核实。此表用于确认开发收益和差距，RFC 正式验收还需统一调度和状态容量。

| 样本 | RSInfer | 上游 vLLM | RSInfer / vLLM |
| --- | ---: | ---: | ---: |
| 512/64，单请求输出吞吐，4K 配置早期轮次 | 15.08 tok/s | 13.03 tok/s | 1.16× |
| 512/64，4 并发总输出吞吐，4K 配置早期轮次 | 24.40 tok/s | 22.75 tok/s | 1.07× |
| 512/64，单请求 TPOT p50 / p95 | 54.06 / 55.63 ms | 61.64 / 62.14 ms | 0.88× / 0.90× |
| 512/1，单请求 TTFT p50 / p95，采用 HIP GDN prefill | 0.5665 / 0.5816 s | 1.0213 / 1.0721 s | 0.55× / 0.54× |

较新 RSInfer 配置把上下文上限设为 33024，序列上限设为 16，chunk token budget 设为 2048，保持 BF16 KV。libstrix CPU 驻留 PLE 的配置用 FP8 KV，支持 4 并发，`--max-model-len=4096`。两套配置使用同一组 512-token 提示做三轮筛查。

| 512/64 输出吞吐 | RSInfer BF16 KV | libstrix 主机 PLE，MTP 关闭 | libstrix 主机 PLE，MTP=2 |
| --- | ---: | ---: | ---: |
| 单请求 | 20.38 tok/s | 38.27 tok/s | 46.99 tok/s |
| 并发 4 总吞吐 | 51.30 tok/s | 80.64 tok/s | 80.93 tok/s |
| 并发 8 总吞吐 | 59.73 tok/s | — | — |
| 并发 16 总吞吐 | 97.45 tok/s | — | — |

新配置在 32768 输入、1 输出的冷样本上完成一次约 12.26 s 的 TTFT 测量，对应的对照组和多轮结果待补。独立试验使用 `--kv-dtype fp8` 和 3 GiB 的 `model.qwen4_dense_w8_bytes`，以运行时重打包方式新增低行数投影的 INT8 副本，原始官方权重和 BF16 张量供默认配置及 prefill 继续使用。该试验在 512/64 的 C1、C4、C8 下分别达到 24.57、55.69、79.85 tok/s。与上游对拍时这组设置仍有生成差异，默认的 BF16 KV 和原精度投影适合作为验收起点。

## MTP=2 复验

从同一官方 checkpoint 读取 `mtp.layers.0` 和草稿投影。草稿使用最终 HC mixer 前的多流隐状态，复用目标模型的 embedding 与输出头。验证步为目标输入和两枚草稿，GDN 的卷积窗口及递归状态按实际接受位置提交。QSA 原始索引历史随页写入，位置上界由验证接受结果决定。PLE 的检查点由每个验证 token 的独立历史恢复。

CPU 随机 checkpoint 的六组提示与三路并发结果和无投机输出一致。官方全权重在 `gfx1151` 录制并执行了 1、2、4 行 verify/draft 图，`reason` 为空。实机探针观察到提交 1、2、3 个 token 及跨越前缀跟踪边界的提交。启用 `--overlap` 后，270 输出的请求在设备端准备并重放了 159 个验证步。探针已经撤除。

以下各轮使用相同的 512 输入、64 输出和三轮样本，属于 4K 环境下的筛查。

| MTP 配置 | C1 输出 tok/s | C4 总输出 tok/s |
| --- | ---: | ---: |
| RSInfer BF16 KV、原精度投影、完整草稿词表 | 21.82 | 61.46 |
| RSInfer FP8 KV、3 GiB W8 副本、完整草稿词表、重叠 | 36.74 | 67.78 |
| libstrix CPU 驻留 PLE、完整草稿词表、NPU 关闭 | 46.99 | 80.93 |

RSInfer 的草稿词表裁至 65536 后，同组 C1/C4 为 28.70/59.48 tok/s。完整草稿词表的取舍由实测接受率决定，当前启动配方保持完整词表。

ROCm Triton 的 GDN 解码、卷积及状态追踪裁自 SGLang `e838360`，保留上游许可证和来源。FP8 MoE、部分注意力及 GDN prefill 调用 libstrix `v0.3.4`。 [SGLang 许可证](https://github.com/sgl-project/sglang/blob/main/LICENSE) · [Flash Linear Attention 许可证](https://github.com/fla-org/flash-linear-attention/blob/e093346fe41fc498fbbbb8480f48023f98af151e/LICENSE) · [libstrix](https://github.com/asf0/libstrix/tree/v0.3.4)

## 手动启动

以下命令在固定的 RSInfer ROCm 优化镜像内执行。将仓库、固定版本的通用包仓库和官方权重目录挂进容器，并传入 `/dev/kfd`、`/dev/dri` 与 `--ipc=host`。环境变量 `RSINFER_PACKAGE_REGISTRY` 指向通用包仓库的 `packages/`，`QWEN4_FP8_DIR` 指向容器内的权重目录。工程测试使用本机回环绑定的宿主机端口转发。

```bash
python deploy/rsinfer.py pkg install \
  ./deploy/packages/qwen4 ./deploy/packages/kernels-qwen4 ./deploy/packages/kernels-qwen4-rocm \
  --workspace .runs/qwen4-amd/ws --mode copy --offline \
  --registry "$RSINFER_PACKAGE_REGISTRY" --device cuda --arch gfx1151 \
  --with-runtime strix --with-runtime triton

python deploy/rsinfer.py serve "$QWEN4_FP8_DIR" \
  --workspace .runs/qwen4-amd/ws --run .runs/qwen4-amd/run \
  --host 0.0.0.0 --port 18147 --device cuda --max-context 4096 \
  --max-rows 4 --max-slots 32 --token-budget 256 --mem-fraction 0.73 \
  --cuda-graph required --graph-buckets 1 2 4 --graph-memory-bytes 2147483648
```

验收 MTP=2 时在同一命令追加 `--speculative-algorithm NEXTN --speculative-num-steps 2 --speculative-num-draft-tokens 3`。图日志应包含 `verify: true`、`draft: true`。使用运行时投影副本的复测再追加 `--kv-dtype fp8 --set model.qwen4_dense_w8_bytes=3221225472 --overlap`。

启动后检查 `host-a/snapshots/.run/worker-*/log` 最后一条 `core.plan:`，`cuda_graph.buckets` 应为 `[1, 2, 4]` 且 `reason` 为空。以下使用固定 prompt 样本检查实际请求后再测并发。

```bash
curl -fsS http://127.0.0.1:18147/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-FP8","prompt":"The capital of France is","temperature":0,"ignore_eos":true,"max_tokens":8}'

python deploy/packages/qwen4/benchmark.py --url http://127.0.0.1:18147 \
  --model Qwen4-35B-A3B-FP8 --prompts .runs/amd-qwen4/bench-512.json \
  --concurrency 1 --rounds 3 --output-tokens 64
```

本机开发日志和测量数据在 `.runs/amd-qwen4/`。`bench-*.json` 是固定输入，`bench-*.tokens.json` 保存输入 token IDs，`wide-plan.log` 与 `fast-plan.log` 保存图及算子选择，`upstream-parity-4.json` 和 `fast-parity.json` 保存多语种与长序列的响应。`wide-*.json` 和 `fast-*.json` 分别对应上述两种 RSInfer 配置，`strix-host-ple-*.json` 对应 libstrix 的两种投机设置。运行日志随工作区保留。
