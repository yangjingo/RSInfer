# Qwen4 FP8 在 AMD 495 上的实测与验收

2026-12-15 至 16 日实测 · 2026-12-25 复核 · [优化 RFC](../2026-12-15-qwen4-fp8-amd-max-pro-495-rfc.md) · [手动部署](../2026-12-16-amd-495-qwen4-fp8-deploy.md) · [博客素材与证据索引](qwen4-fp8-gfx1151-blog-notes.md)

## 验收摘要

**完整矩阵与手动部署使用两套配置。** 完整矩阵在 `6835ab8` 上完成，W8 副本上限 2 GiB，关闭跨层 HC 解码融合。手动部署采用 `68e3680` 的推理代码、3 GiB W8 配额和跨层 HC 融合，只有两项冷启动结果。两组均使用只读官方 FP8 权重，W8 为部分 BF16 投影的运行时副本。

本次复核重新计算了五组共 125 份 JSON 的三轮吞吐和延迟分位数，合计 375 个计时轮、2,040 条计时请求。提示哈希、请求顺序及输入输出 token 数与冻结语料一致。未重新运行 GPU 压测。

| RSInfer 模式与同机对照 | 吞吐达线 | TTFT 达线 | TPOT 达线 | 冷 prefill 全达线 | 解码全达线 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 无投机 / 上游 vLLM ROCm | 25/25 | 25/25 | 14/14 | 11/11 | 14/14 | **25/25** |
| 无投机 / vLLM + libstrix | 7/25 | 10/25 | 1/14 | 3/11 | 1/14 | **4/25** |
| MTP=2 / vLLM + libstrix | 7/25 | 10/25 | 3/14 | 2/11 | 2/14 | **4/25** |

吞吐须达到对照的 97%，TTFT 和 TPOT 的 p50、p95 均须小于等于对照的 1.05 倍。各指标独立计数，生成 1 个 token 的 prefill 不计 TPOT。对 libstrix 的两种模式各有 18 项吞吐不足，另有 3 项仅延迟超限。按未舍入数据判定。

## 可复现环境

| 项目 | 已验证配置 |
| --- | --- |
| 硬件 | Ryzen AI Max+ PRO 495，Radeon 8065S `gfx1151`，PyTorch 设备/GTT 约 91.8 GiB |
| 权重 | `Qwen/Qwen4-35B-A3B-FP8`，官方 revision `4d35041fcd017a5608bd83bb65388757919d029c`，33 个原始分片，只读挂载 |
| 初始镜像 | `vllm/vllm-openai-rocm:v0.33.0-rocm72` 的 vLLM 无法解析 Qwen4 架构，未作为性能对照。 |
| RSInfer ROCm 优化 | `ghcr.io/asf0/strix-vllm:0.3.4@sha256:a41ab508ebe960f6c542b29c2cfab0f685711a6c3b6e3fff64b2901b61cec3cb`，torch `2.14.0+rocm10.1.0`，HIP `7.16.26385`。RSInfer 直接调用独立 `strix` HIP 扩展和 ROCm Triton。 |
| 通用包快照 | `rsinfer-packages` `71a35abd8eebbad4bac7c87556046989c4d6a3f6` |
| 上游 vLLM 对照 | `vllm/vllm-openai-rocm:nightly-rocm101@sha256:e114ba7582b967a613721e42898697969a44dd0c0ad502a2a9e0b80f8e2e2d26`，vLLM `0.35.0rc1.dev597+g2ef14f90f`，Transformers `5.26.0`，`VLLM_ROCM_USE_AITER=0`，TP1，文本服务，图已录制。 |

## 对齐主机 PLE 和 KV 容量后的完整矩阵

三方均用主机 PLE、FP8 KV、33,792 总上下文、16 并发上限、2,048 token 分块预算及前缀缓存。RSInfer 用 BF16 索引、88 个 GDN 槽与 64-token 页。libstrix 关闭 NPU，W8 副本上限为 2 GiB。按 RSInfer 和 libstrix 的顺序，无投机的逻辑 KV 容量为 1,343,488 对 1,343,523 token，MTP=2 为 932,608 对 932,659 token，差异均在一页以内。

上游 vLLM ROCm nightly 报告 2,155,929 个 KV token。无投机时，RSInfer 的输入吞吐为其 **3.16–6.07 倍**，输出吞吐为其 **2.18–4.84 倍**。上游容量更大，G4 的同容量对照采用 libstrix。

- **无投机通过 4 项**，包括 8K 冷 prefill 的 C1、C4、C8 和 8K/256 C16。
- **MTP=2 通过 4 项**，包括 32K 冷 prefill 的 C1、C4，以及 8K/256 C16 和 32K/256 C1。
- 本轮**按引擎分批运行**。无投机和 MTP=2 分别有 18 和 20 项观测到额外的 KFD 内存分配，GPU 温度峰值为 96°C 和 97°C，系统 GTT 峰值为 75.81 和 78.73 GiB。独立补测的 MTP=2 512/256 C16 为 183.81 tok/s，TTFT p50 仍为对照的 1.061 倍。补测不替换主矩阵。

<details>
<summary>展开 25 个场景的吞吐和未达指标</summary>

每格吞吐依次为 RSInfer / libstrix，单位 tok/s。输出长度为 1 时列输入吞吐，256 时列整批端到端输出吞吐。C 为并发。延迟任一分位数超限即标出对应指标。

| 输入/输出、并发 | 无投机吞吐 | 未达指标 | MTP=2 吞吐 | 未达指标 |
| --- | ---: | --- | ---: | --- |
| 512/1 C1 | 1,379.92 / 2,189.12 | 吞吐、TTFT | 1,576.07 / 2,157.49 | 吞吐、TTFT |
| 512/1 C4 | 2,620.74 / 2,790.80 | 吞吐、TTFT | 2,213.91 / 2,731.69 | 吞吐、TTFT |
| 512/1 C8 | 2,374.04 / 2,938.32 | 吞吐、TTFT | 2,222.96 / 2,846.00 | 吞吐、TTFT |
| 2048/1 C1 | 2,610.04 / 3,184.90 | 吞吐、TTFT | 2,616.43 / 3,154.64 | 吞吐、TTFT |
| 2048/1 C4 | 2,637.99 / 3,246.55 | 吞吐、TTFT | 2,505.78 / 3,135.74 | 吞吐、TTFT |
| 2048/1 C8 | 2,650.90 / 3,252.64 | 吞吐、TTFT | 2,693.44 / 3,126.70 | 吞吐、TTFT |
| 8192/1 C1 | 2,796.75 / 2,128.94 | **通过** | 2,575.51 / 2,697.19 | 吞吐、TTFT |
| 8192/1 C4 | 2,800.40 / 2,383.62 | **通过** | 2,585.68 / 2,702.42 | 吞吐、TTFT |
| 8192/1 C8 | 2,811.72 / 2,816.07 | **通过** | 2,486.39 / 2,706.85 | 吞吐 |
| 32768/1 C1 | 2,623.87 / 2,648.37 | TTFT | 2,501.15 / 2,478.37 | **通过** |
| 32768/1 C4 | 2,385.25 / 2,648.43 | 吞吐、TTFT | 2,470.38 / 2,391.31 | **通过** |
| 512/256 C1 | 32.70 / 40.07 | 吞吐、TTFT、TPOT | 47.48 / 51.24 | 吞吐、TTFT、TPOT |
| 512/256 C4 | 74.29 / 92.03 | 吞吐、TTFT、TPOT | 98.21 / 104.60 | 吞吐、TTFT、TPOT |
| 512/256 C8 | 111.16 / 125.96 | 吞吐、TTFT、TPOT | 124.03 / 138.22 | 吞吐、TTFT、TPOT |
| 512/256 C16 | 145.23 / 172.65 | 吞吐、TTFT、TPOT | 162.07 / 168.68 | 吞吐、TTFT |
| 2048/256 C1 | 30.91 / 39.29 | 吞吐、TTFT、TPOT | 34.37 / 51.24 | 吞吐、TTFT、TPOT |
| 2048/256 C4 | 47.68 / 77.52 | 吞吐、TTFT、TPOT | 73.41 / 71.06 | TPOT |
| 2048/256 C8 | 90.89 / 100.24 | 吞吐、TPOT | 92.96 / 115.50 | 吞吐、TPOT |
| 2048/256 C16 | 115.18 / 127.56 | 吞吐、TPOT | 110.63 / 139.10 | 吞吐、TTFT、TPOT |
| 8192/256 C1 | 24.28 / 28.35 | 吞吐、TPOT | 27.90 / 35.90 | 吞吐、TTFT、TPOT |
| 8192/256 C4 | 42.07 / 43.60 | 吞吐、TPOT | 46.16 / 48.35 | 吞吐、TPOT |
| 8192/256 C8 | 49.10 / 47.29 | TPOT | 54.37 / 50.37 | TPOT |
| 8192/256 C16 | 52.37 / 50.82 | **通过** | 57.00 / 51.27 | **通过** |
| 32768/256 C1 | 11.36 / 13.97 | 吞吐、TTFT、TPOT | 13.08 / 11.74 | **通过** |
| 32768/256 C4 | 16.03 / 16.49 | TPOT | 16.55 / 16.21 | TPOT |

</details>

## 小批量解码的跨层 HC 融合

固定 3 GiB W8 配额，只切换跨层 HC。MTP=2、512/256 C1 在同一引擎中依次测得 47.34、50.75、47.31 tok/s（关闭、开启、关闭）。首次开启相对首组提高 **7.2%**。对应 512/256 C4 从 94.04 提至 102.15 tok/s，8192/256 C1 从 32.51 提至 34.57 tok/s。每次热切换均核查五档 verify 和 draft 图。

下表为独立工作区**冷启动**复验。对照沿用 libstrix 的 MTP=2 主矩阵，W8 配额有差异。当前两个场景均有指标未达线。

| 输入/输出、并发 | RSInfer / libstrix 输出 tok/s | 未达指标 | RSInfer 实测 | RFC 门槛 |
| --- | ---: | --- | ---: | ---: |
| 512/256 C1 | 50.75 / 51.24 | TTFT p50 | 335.99 ms | ≤296.63 ms |
| 512/256 C1 | 同上 | TPOT p95 | 22.92 ms | ≤19.94 ms |
| 8192/256 C1 | 34.64 / 35.90 | 输出吞吐 | 34.64 tok/s | ≥34.82 tok/s |
| 8192/256 C1 | 同上 | TPOT p50 | 17.20 ms | ≤16.59 ms |

原始数据见 `matrix/amd-hc-decode-mtp2-{control,candidate,control-replay}/`、`amd-hc-decode-mtp2-pair.log` 和 `matrix/amd-hc-final-mtp2/`。下一轮在相同配额下复验完整矩阵，并单列跨层 HC 开关的影响。

## 固定前缀精度和设备时间线

四层模型和完整 40 层均已启动。分块 prefill、并发、取消和重试使用独立小模型验证。官方模型的 GDN 输出门按配置使用 sigmoid。上游与 RSInfer 的精度对比使用 9 条多语种、代码和长文本提示组成的 45 个固定前缀，长度为 5 至 8,199 token。

| 优化项 | 观测 | 结论边界 |
| --- | --- | --- |
| 低行数投影 | 早期四步解码的 hipBLASLt / Tensile GEMM 累计 261.4 ms。512/64 单请求从 10.78 提升至 15.08 tok/s | 早期筛查提升 39.9%，输出长度与主矩阵不同 |
| QSA 压缩页索引评分 | 48 行解码从 4.44 降至 0.16 ms，1,068 行混合 prefill 从 88.78 降至 0.92 ms，五档 MTP 图从 394 降至 154 MiB | 算子耗时和图内存各自计量。部分热切换期间温度与其他 GPU 负载变化较大 |
| 分页 QSA prefill | 8K 单请求 TTFT p50 从 4.60 降至 3.31 s，512 输入从 342 增至 367 ms | 同一改动在长短输入上的收益不同 |
| 短输入 prefill | 512-token 设备算子总计 315.48 ms，其中 MoE 152.93 ms，GDN 84.21 ms。2K 总计 734.08 ms，其中 MoE 282.93 ms，GDN 193.28 ms | 来自早期无投机时间线，需在手动 HC 配置上复核 |

算子原始记录见 `qsa-score-gpu-check.log`、`qsa-prefill-select-gpu-check.log`、`hc-prefill-trace-summary.log`。阶段实验的代码、配置与额外开销见[博客素材中的代码讨论线索](qwen4-fp8-gfx1151-blog-notes.md#代码讨论线索)。

### 上游参考的重复漂移

固定上游 digest、FP8 KV、33792/16/2048 并关闭前缀缓存。对同一组 45 个前缀，第二轮串行有 45/45 条下一 token 与第一轮一致，16 并发混合请求有 43/45 条一致。混合组的分歧发生在 514 和 512 个 token 的两个前缀。514-token 前缀的冒号候选在串行组落后 0.5 logit，混合组领先 0.125。512-token 前缀中，候选对的分差从 0.1875 反向变为 0.125。最终复拍以第一轮串行为基准，按同一前缀的同一对 token 比较分数差，并检查替代候选是否在参考复测中成为首选。原始记录见 `upstream-fp8-repeat-reference-drift.json`。

主矩阵无投机与 MTP=2 配置各覆盖 45 条固定前缀，各有 44 条与参考串行首选完全相同。两组唯一的替代首选都出现在同一个 512-token 前缀，候选领先 0.125 logit，与上游混合并发复测的候选及分差一致。两组的这一差异均落在冻结的候选对漂移界内。原始比较和逐候选评分见 `amd-capacity-parity-{nospec,mtp2}-parity-report.json`、`amd-capacity-parity-{nospec,mtp2}-grade.json`。

在独立的 MTP=2 诊断请求中，512/256 C1 的 424 个验证步里，推进 1、2、3 枚 token 的次数分别为 84、72、268，平均推进 2.434 枚。C4 的 1,713 个验证步平均推进 2.407 枚。两组草稿接受率分别为 71.7% 和 70.3%。诊断探针已经撤回，前缀缓存和五档 verify、draft 图已恢复。原始数据见 `amd-capacity-parity-mtp2-i512-o256-c{1,4}-hist.log` 及 `amd-capacity-parity-mtp2-rollback-plan.log`。

为触发逐出，MTP=2 前缀实验将 KV 页数临时减至 2,800。两条共享 8193 个 token 的提示均从位置 8192 续算，施加 28 条独立的 8K 请求后，第一条重试回到位置 0，第二条复用重新建立的 8192 检查点。第一条的第 8 个输出 token 在两轮生成中出现分歧，第二条的 16 个输出 token 相同。将分歧前的实际历史固定为 8207 个 token 后，缓存命中和关闭缓存的下一 token、前八名及分数逐值相同。探针撤回后核实了前缀缓存和五档 verify、draft 图。原始数据见 `amd-final-prefix-mtp2-{requests,positions}.log`、`amd-final-prefix-margin-{hit,cold}-topk.json` 和 `amd-final-prefix-margin-rollback-plan.log`。

这组结果说明固定历史的候选分数一致。完整生成仍观察到分歧，手动部署的 3 GiB 跨层 HC 配置也需要单独复验。

## XDNA 与 GPU prefill 预算复测

单请求、MTP=2、主机 PLE、FP8 KV，输出 1 token。下表均为输入 tok/s。RSInfer 只调整分块预算。libstrix 两组均使用 4 序列上限和 4,096 预算，只切换 NPU 开关。

| 输入 token | RSInfer 2,048 | RSInfer 4,096 | libstrix 4,096 GPU-only | libstrix 4,096 开 NPU |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1,576.07 | 1,692.16 | 2,172.64 | 2,152.11 |
| 2,048 | 2,616.43 | 2,849.63 | 3,237.68 | 3,323.70 |
| 8,192 | 2,575.51 | 3,010.97 | 3,169.42 | 3,195.81 |
| 32,768 | 2,501.15 | 2,695.29 | 2,895.64 | 2,904.02 |

提高分块预算后，RSInfer 的 8K、32K 吞吐分别提升 16.9% 和 7.8%，达到同预算 libstrix GPU-only 的约 95% 和 93%。libstrix 在这两组启用 NPU 后分别提升约 0.8% 和 0.3%。本实验只覆盖单请求。数据见 `matrix/amd-capacity-budget4096-mtp2/`、`matrix/strix-npu-screen{,-gpu-control}/`。

## 验证与来源

- 12 月 16 日从独立工作区安装，Pyright 无错误，610 项框架测试和 10 套包测试通过。并行冷启动期间一次 TCP 测试超时，单项及全量复跑均通过。见 `amd-hc-final-verification.log`。
- 两套主矩阵与 HC 冷启动均已确认五档必需图。热切换与回退后核对 worker 最后一条 `core.plan`，确认 `reason` 为空，MTP=2 的 verify、draft 和 greedy verify 均启用。计划见 `amd-capacity-acceptance-{nospec,mtp2}-plan.log` 和 `amd-hc-final-mtp2-plan.log`。
- 12 月 25 日根据 `checkpoint.sha256` 重新核对 33 个分片、配置、索引及分词器与模板，38 项均与原归档一致。语料和原始测量保存在测试机 `.runs/amd-qwen4/`，Git 仓库提供脚本和汇总。文中测量文件路径均相对该目录。

ROCm Triton 的 GDN 解码、卷积及状态追踪裁自 SGLang `e838360`，保留上游许可证和来源。FP8 MoE、部分注意力及 GDN prefill 调用 libstrix `v0.3.4`。 [SGLang 许可证](https://github.com/sgl-project/sglang/blob/main/LICENSE) · [Flash Linear Attention 许可证](https://github.com/fla-org/flash-linear-attention/blob/e093346fe41fc498fbbbb8480f48023f98af151e/LICENSE) · [libstrix](https://github.com/asf0/libstrix/tree/v0.3.4)

## 开发与验证耗时

时间为新加坡时间（UTC+8）。从 12 月 15 日 19:06:46 建立 AMD 分支到 12 月 16 日 05:08:26 提交 `68e3680`，跨度为 **10 小时 1 分 40 秒**。该时段涵盖分支和环境准备、实现、调试、竞品对照及验证。开发与测量交叉进行，提交时间无法单独计量编码工时。

| 阶段 | 时间 | 墙钟耗时 | 依据 |
| --- | --- | ---: | --- |
| 建分支到官方 FP8 首次跑通后的提交 | 12 月 15 日 19:06:46–20:36:41 | 1 小时 29 分 55 秒 | 分支 reflog、`72968e2` |
| 首次跑通后的优化、对照、复测与回归 | 12 月 15 日 20:36:41 至 16 日 05:08:26 | 8 小时 31 分 45 秒 | `72968e2` 至 `68e3680` |
| 无投机 25 场景矩阵，含服务启动 | 12 月 16 日 03:05:11–03:43:00 | 37 分 49 秒 | `amd-capacity-acceptance.log` |
| MTP=2 的 25 场景矩阵，含服务启动 | 12 月 16 日 03:43:04–04:18:17 | 35 分 13 秒 | `amd-capacity-acceptance.log` |
| 最终框架与包验证 | 12 月 16 日 05:02:56–05:06:33 | 约 3 分 37 秒 | `amd-hc-final-verification.log` 的创建和末次写入时间 |

两套 RSInfer 主矩阵从第一套开始到第二套完成共 1 小时 13 分 6 秒，属于上述 8 小时 31 分 45 秒的一部分。同一阶段还包括上游和 libstrix 的对照矩阵、算子微基准以及热切换与冷启动复验。

## 32K 主矩阵启动脚本

在宿主机的仓库根目录运行。初次装机先按[手动部署指南](../2026-12-16-amd-495-qwen4-fp8-deploy.md)获取代码和通用包。`QWEN4_FP8_DIR` 是官方 checkpoint 的宿主机绝对路径，容器内只读挂载为 `/model`。通用包注册表默认使用本机 `.runs/amd-qwen4/packages/packages`，也可通过 `RSINFER_PACKAGE_REGISTRY` 指定文首快照的 `packages/` 目录。端口默认绑定宿主机回环地址 `127.0.0.1:18156`。

| 脚本参数 | 用途 | KV 页 | Prefill token budget | W8 副本上限 | 跨层 HC |
| --- | --- | ---: | ---: | ---: | --- |
| `nospec` | 无投机主矩阵 | 20,992 | 2,048 | 2 GiB | 关 |
| `mtp2` | MTP=2 主矩阵 | 14,572 | 2,048 | 2 GiB | 关 |
| `mtp2-control` | 下一轮 HC 同配额对照 | 14,572 | 2,048 | 3 GiB | 关 |
| `mtp2-hc` | 手动部署配置的性能复验 | 14,572 | 2,048 | 3 GiB | 开 |
| `mtp2-prefill4096` | 512、2K、8K、32K 单请求冷 prefill 复测 | 14,572 | 4,096 | 2 GiB | 关 |

各档均用 FP8 KV、BF16 索引、主机 PLE、BF16 转置副本和重叠调度。33,792 总上下文为 32,768 输入和 256 输出留有余量。每页 64 token，无投机和 MTP=2 分别与 libstrix 的 1,343,523 和 932,659 个估算 KV token 对齐到一页内。如需复现历史基线，使用 `6835ab8` 的 `nospec` 和 `mtp2`。跨层 HC 对照和候选使用同一份包含 `68e3680` 的代码。

将下面代码保存为 `start-qwen4-amd.sh`，用 `QWEN4_FP8_DIR=/绝对路径 bash start-qwen4-amd.sh mtp2` 启动。每次创建独立的装包工作区和运行目录。脚本会等待引擎和 HTTP 就绪，再核查五档图。

```bash
#!/usr/bin/env bash
set -euo pipefail

profile=${1:-mtp2}
port=${RSINFER_PORT:-18156}
bench=.runs/amd-qwen4
registry=${RSINFER_PACKAGE_REGISTRY:-$PWD/$bench/packages/packages}
weights=${QWEN4_FP8_DIR:?Set QWEN4_FP8_DIR to the absolute checkpoint path}
image=ghcr.io/asf0/strix-vllm:0.3.4@sha256:a41ab508ebe960f6c542b29c2cfab0f685711a6c3b6e3fff64b2901b61cec3cb
run_id="$profile-$(date -u +%Y%m%dT%H%M%SZ)-$$"
workspace="$bench/ws-repro-$run_id"
run="$bench/run-repro-$run_id"
container="rsinfer-qwen4-repro-$run_id"

pages=14572
budget=2048
w8_bytes=2147483648
hc=()
spec=(--speculative-algorithm NEXTN --speculative-num-steps 2 --speculative-num-draft-tokens 3)
case "$profile" in
  nospec) pages=20992; spec=() ;;
  mtp2) ;;
  mtp2-control) w8_bytes=3221225472 ;;
  mtp2-hc) w8_bytes=3221225472; hc=(--set model.qwen4_decode_hc_w8=true) ;;
  mtp2-prefill4096) budget=4096 ;;
  *) printf 'Unknown profile: %s\n' "$profile" >&2; exit 2 ;;
esac

test -f "$weights/config.json"
registry=$(cd -- "$registry" && pwd -P)
mkdir -p "$bench"
docker run --rm --entrypoint python -v "$PWD:$PWD" -w "$PWD" \
  -v "$registry:/package-registry:ro" "$image" deploy/rsinfer.py pkg install \
  ./deploy/packages/qwen4 ./deploy/packages/kernels-qwen4 ./deploy/packages/kernels-qwen4-rocm \
  --workspace "$workspace" --mode copy --offline --registry /package-registry \
  --device cuda --arch gfx1151 --with-runtime strix --with-runtime triton

docker run -d --name "$container" --device /dev/kfd --device /dev/dri \
  --security-opt label=disable --ipc host -e OMP_NUM_THREADS=2 \
  -p "127.0.0.1:$port:$port" --entrypoint python -v "$PWD:$PWD" -w "$PWD" \
  -v "$weights:/model:ro" "$image" deploy/rsinfer.py serve /model \
  --workspace "$workspace" --run "$run" --host 0.0.0.0 --port "$port" --device cuda \
  --max-context 33792 --max-rows 16 --max-slots 88 --token-budget "$budget" \
  --kv-dtype fp8 --set "state.kv.pages=$pages" --mem-fraction 0.70 --overlap \
  --set model.qwen4_ple_host=true --set model.qwen4_prefill_kmajor=true \
  --set "model.qwen4_dense_w8_bytes=$w8_bytes" "${hc[@]}" \
  --cuda-graph required --graph-buckets 1 2 4 8 16 --graph-memory-bytes 2147483648 \
  "${spec[@]}"

api="http://127.0.0.1:$port"
ready=false
for ((attempt=0; attempt<180; attempt++)); do
  [[ $(docker inspect --format '{{.State.Running}}' "$container") == true ]] || break
  if docker logs "$container" 2>&1 | grep -F "Engine ready!" >/dev/null &&
      curl -fsS --max-time 3 "$api/v1/models" >/dev/null 2>&1; then
    ready=true
    break
  fi
  sleep 5
done
if [[ $ready != true ]]; then
  docker logs "$container" >&2
  exit 1
fi

docker exec "$container" bash -o pipefail -c \
  'grep -h "^core.plan: " "$1"/host-a/snapshots/.run/worker-*/log | tail -n 1' _ "$run" \
  | tee "$bench/$run_id-plan.log" \
  | python3 -c '
import json
import sys

graph = json.loads(sys.stdin.read().split("core.plan: ", 1)[1])["cuda_graph"]
assert graph["mode"] == "required" and graph["buckets"] == [1, 2, 4, 8, 16] and not graph["reason"], graph
if sys.argv[1] != "nospec":
    assert graph["verify"] and graph["draft"] and graph["greedy_verify"], graph
print(graph)
' "$profile"
printf 'API=%s\nContainer=%s\nRun=%s\n' "$api" "$container" "$run"
```

启动日志用 `docker logs <Container>` 查看。每档压测完成后保存容器日志和对应工作区的 `rsinfer.lock.toml`，再用 `docker stop --time 60 <Container>` 停服务。RSInfer、libstrix 和上游 vLLM 依次独占同一台 495 运行，避免两组服务同时占用 GPU。测试机已有的对照脚本不随 Git 分发。确认同名容器和端口空闲后，可分别运行 `bash .runs/amd-qwen4/bench_engine.sh strix-matrix-mtp2 --start-only` 和 `bash .runs/amd-qwen4/bench_engine.sh upstream-matrix --start-only`。libstrix 无投机使用 `strix-matrix`。libstrix 使用主机 PLE、FP8 KV 和 GPU-only，端口为 `18155`。上游 vLLM 端口为 `18154`。两者的模型名均为 `qwen4`。

## 压测方法与原始结果

下方矩阵脚本调用[压测客户端](../../deploy/packages/qwen4/benchmark.py)，按冻结语料清单 `acceptance/manifest.json` 的顺序运行 25 项。512、2K、8K 的冷 prefill 测 C1、C4、C8，32K 测 C1、C4，共 11 项，每请求生成 1 token。512、2K、8K 的解码测 C1、C4、C8、C16，32K 测 C1、C4，共 14 项，每请求生成 256 token。每场景先按同样并发预热一轮，然后用独立提示计时三轮。压测客户端使用流式 `/v1/completions`、`temperature=0`、`seed=0`、`ignore_eos=true`，根据服务端 `usage` 核对实际输入和输出 token 数。计时轮次逐个执行，每轮内并发发出请求。

单场景命令可用于先复测 512/256、C1。检查 8K/256、C16 时，使用 `i8192-o256-c16.json`，并将 `--input-tokens` 和 `--concurrency` 分别设为 `8192` 和 `16`。

```bash
bench=.runs/amd-qwen4
python3 deploy/packages/qwen4/benchmark.py --url http://127.0.0.1:18156 \
  --model Qwen4-35B-A3B-FP8 --prompts "$bench/acceptance/i512-o256-c1.json" \
  --input-tokens 512 --output-tokens 256 --concurrency 1 \
  --warmup-rounds 1 --rounds 3 --timeout 900
```

将下面代码保存为 `bench-qwen4-matrix.py`。运行 `python3 bench-qwen4-matrix.py http://127.0.0.1:18156 Qwen4-35B-A3B-FP8 .runs/amd-qwen4/matrix/repro-mtp2` 可重放完整矩阵。可在末尾追加场景 ID，仅复测指定负载。手动部署配置的完整验收使用 `mtp2-hc` 并重放全部 25 项。只做小批量 HC 筛查时用 `i512-o256-c1 i512-o256-c4 i8192-o256-c1`，4,096 预算用 `i512-o1-c1 i2048-o1-c1 i8192-o1-c1 i32768-o1-c1`。对照组只需换 URL、模型名和独立的结果目录。

```python
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

url, model, output, *selected = sys.argv[1:]
corpus = Path(os.environ.get("QWEN4_CORPUS_DIR", ".runs/amd-qwen4/acceptance"))
manifest = (corpus / "manifest.json").read_bytes()
if hashlib.sha256(manifest).hexdigest() != "0c434281134fdb793dfadf40660974a04a269d8b2e055352b05c1bcd6e244503":
    raise SystemExit("Unexpected acceptance manifest SHA-256")
cases = {case["case"]: case for case in json.loads(manifest)}
unknown = set(selected) - cases.keys()
if unknown:
    raise SystemExit(f"Unknown cases: {sorted(unknown)}")
cases = {name: case for name, case in cases.items() if not selected or name in selected}
for name, case in cases.items():
    prompts = corpus / f"{name}.json"
    if hashlib.sha256(prompts.read_bytes()).hexdigest() != case["sha256"]:
        raise SystemExit(f"Prompt SHA-256 mismatch: {prompts}")

results = Path(output)
results.mkdir(parents=True, exist_ok=False)
for name, case in cases.items():
    print(name, flush=True)
    command = [
        sys.executable, "deploy/packages/qwen4/benchmark.py", "--url", url, "--model", model,
        "--prompts", str(corpus / f"{name}.json"), "--input-tokens", str(case["input"]),
        "--output-tokens", str(case["output"]), "--concurrency", str(case["concurrency"]),
        "--warmup-rounds", "1", "--rounds", "3", "--timeout", "900",
    ]
    pending = results / f"{name}.pending"
    with pending.open("w") as stdout, (results / f"{name}.stderr").open("w") as stderr:
        subprocess.run(command, stdout=stdout, stderr=stderr, check=True)
    pending.replace(results / f"{name}.json")
print(f"Completed {len(cases)} cases in {results}")
```

冻结语料在本机 `.runs/amd-qwen4/acceptance/`，随工作区保留。新机器复测时复制目录或把 `QWEN4_CORPUS_DIR` 指向同一份语料。每场景 JSON 保存三轮吞吐和逐请求 TTFT、TPOT。用 `median_prompt_tokens_per_second` 比较冷 prefill，用 `median_output_tokens_per_second` 比较解码，延迟看 `ttft_seconds` 和 `tpot_seconds` 的 p50/p95。端到端吞吐用整轮实际 token 数除以该轮墙钟时间。延迟合并三轮的请求，p50 取中位数，p95 取升序第 `ceil(0.95 × 请求数)` 个样本。C1 仅有三条计时请求，p95 就是这三条中的最大值。

原始数据在 `matrix/amd-capacity-acceptance-{nospec,mtp2}/`、`matrix/amd-hc-final-mtp2/` 和 `matrix/amd-capacity-budget4096-mtp2/`。对照汇总保存在 `amd-capacity-acceptance-{nospec,mtp2}-vs-strix.md` 和 `amd-capacity-acceptance-nospec-vs-upstream.md`。
