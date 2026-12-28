# Qwen4 FP8 在 AMD 495 上的优化博客素材

2026-12-16 整理 · 2026-12-25 复核 · `feat/amd-gfx1151-qwen4-fp8` · [优化 RFC](../2026-12-15-qwen4-fp8-amd-max-pro-495-rfc.md) · [完整实测与复现命令](qwen4-fp8-gfx1151.md)

## 可改写的开篇

我们在一台 AMD Ryzen AI Max+ PRO 495 上运行官方 `Qwen4-35B-A3B-FP8`，从加载原始权重、跑通 ROCm 图执行，到用同一批提示对测上游 vLLM 和 libstrix。首轮解码 profile 中，四步累计的 `hipBLASLt` / Tensile GEMM 为 261.4 ms，PyTorch 逐元素算子约为 74.1 ms，FP8 MoE 约为 26.4 ms。这个样本把第一批优化指向了低行数投影和算子融合。后续测量显示，512-token prefill 的设备内瓶颈转向 MoE 与 GDN，长输入又需要处理稀疏注意力和分页索引。 [实测时间线](qwen4-fp8-gfx1151.md#固定前缀精度和设备时间线)

在已经启用 MTP=2 的短请求上，同一服务的跨层 HC 开关实验把输出吞吐从 47.34 提到 50.75 tok/s，切回原路径后回到 47.31 tok/s。8K 单请求冷 prefill 将批次预算从 2,048 提到 4,096 token 后，输入吞吐提升 16.9%。这两项分别回答了小批量解码和长输入 prefill 的优化问题。完整的竞品矩阵仍保留了短输入与尾延迟的差距。 [预算复测](qwen4-fp8-gfx1151.md#xdna-与-gpu-prefill-预算复测) · [HC 回切实验](qwen4-fp8-gfx1151.md#小批量解码的跨层-hc-融合)

## 代码讨论线索

| 工程问题 | 实现变化与代码入口 | 实验依据 |
| --- | --- | --- |
| 小批量解码的通用 GEMM 开销偏高 | 低行数走 ROCm 投影，选择性生成运行时 W8 副本。较大的 prefill GEMM 使用独立布局，可为 GDN 输入、QSA 查询和共享专家 down 投影生成连续 `[K, N]` BF16 副本。`72968e2`、`18e9ea3`、`963f41c`。[投影分派](../../deploy/packages/kernels-qwen4-rocm/units/kernels/qwen4_rocm/dense.py#L49) · [权重布局](../../deploy/packages/qwen4/units/models/qwen4_weights.py#L28) | 早期 512/64 C1 从 10.78 到 15.08 tok/s，提升 39.9%。独立转置布局筛查的 2K C1 prefill 提升 20.0%，布局额外占用约 1.79 GiB。8K 筛查出现外部 GPU 活动。 |
| QSA 长上下文需要重建索引、评分和选块 | 解码按可见压缩页直接评分，按可见块数缩小稳定 top-k 的搜索范围。长 prefill 的相邻查询复用选块，稀疏 prefill 选块扩展到 2,048 行。`05d03da`、`77e25b9`、`6835ab8`。[索引评分与选块](../../deploy/packages/kernels-qwen4-rocm/units/kernels/qwen4_rocm/qsa.py#L74) · [分页注意力](../../deploy/packages/kernels-qwen4-rocm/units/kernels/qwen4_rocm/ops.py#L66) | 48 行索引评分的算子用时从 4.44 到 0.16 ms，1068 行混合 prefill 从 88.78 到 0.92 ms。全模型 8K/256、C16 的阶段对照从 48.69 到 54.78 tok/s，提升 12.5%。这两组速度用各自的单位和基线。 |
| 投机解码接受长度可变，混合状态需要正确提交 | 复用通用 NEXTN 链式投机接口，读取官方草稿层。verify 保存 GDN 卷积和递归步状态，按实际接受步提交，QSA 与 PLE 同步恢复相应历史。`b6e6b6f`。[目标与草稿实现](../../deploy/packages/qwen4/units/models/qwen4/unit.py#L143) · [状态提交](../../deploy/packages/qwen4/units/layers/qwen4/unit.py#L402) | 512/256 诊断中，C1、C4 每验证步平均推进 2.434、2.407 个 token，草稿接受率为 71.7%、70.3%。两种模式的完整矩阵分别使用 20,992 和 14,572 页。 |
| 多流残差注入、归一化和混合有重复的中间结果读写 | 融合 HC 残差注入和下一次归一化，小批量路径允许跨层复用同一 W8 配额内的混合投影副本。最多八个执行行时进入该路径，启动选项为 `model.qwen4_decode_hc_w8`。`db4c52f`、`68e3680`。[层间分派](../../deploy/packages/qwen4/units/layers/qwen4/unit.py#L158) · [融合算子](../../deploy/packages/kernels-qwen4-rocm/units/kernels/qwen4_rocm/ops.py#L131) | 512/256 C1 原路径、融合、回切为 47.34、50.75、47.31 tok/s。融合版本从空工作区冷启动复现了 50.75 tok/s。 |
| PLE 常驻设备挤压 KV 容量 | 将约 19.1 GiB 的 PLE FP8 表放入主机锁页内存。大批 prefill 在主机先聚集当次索引，解码图读取映射的主机内存。`963f41c`。[PLE 查表](../../deploy/packages/kernels-qwen4-rocm/units/kernels/qwen4_rocm/ple.py#L18) · [模型装配](../../deploy/packages/qwen4/units/models/qwen4/unit.py#L115) | 早期矩阵设为 2,800 页，主机 PLE 无投机配方启动 20,992 个 64-token 页，对应 1,343,488 个逻辑 KV token。两阶段的内存配置各自留档，页数是容量指标。 |

模型 checkpoint 保持官方 FP8，W8 是从部分 BF16 投影派生的运行时副本。正文沿用这一权重口径，并单独标注 FP8 KV 与 BF16 索引。GDN 解码、卷积及状态追踪保留 SGLang `e838360` 和 FLA 的来源及许可证，FP8 MoE、部分注意力和 GDN prefill 调用 libstrix `v0.3.4`。 [代码来源与许可](qwen4-fp8-gfx1151.md#验证与来源)

## 图表可用数据

### 图一 · 小批量 HC 开关实验

AMD 495，官方 FP8，512 输入 / 256 输出，单请求，MTP=2，同一引擎和 3 GiB W8 配额。三阶段都核实了 `[1, 2, 4, 8, 16]` 的 verify 和 draft 图。阶段顺序按实际实验时间排布。

| 阶段 | 输出 tok/s | TTFT p50，ms | TPOT p50，ms |
| --- | ---: | ---: | ---: |
| 原路径 | 47.34 | 332.81 | 19.88 |
| 跨层 HC 融合 | 50.75 | 335.61 | 18.45 |
| 切回原路径 | 47.31 | 333.84 | 19.89 |

适合主图展示的是吞吐 **+7.2%** 与 TPOT p50 **下降约 7.2%**。同样本的首 token 中位数变化约 2.8 ms。原始数据为 `matrix/amd-hc-decode-mtp2-{control,candidate,control-replay}/i512-o256-c1.json`，冷启动复验在 `matrix/amd-hc-final-mtp2/`，热切换计划与温度在 `amd-hc-decode-mtp2-pair.log`。

### 图二 · 冷 prefill 批次预算

RSInfer MTP=2 单请求，输出 1 token。保留 2,048 budget 的主矩阵，单独复测 4,096 budget。libstrix 参照使用同预算、主机 PLE、GPU-only。

| 输入 token | RSInfer 2,048，输入 tok/s | RSInfer 4,096，输入 tok/s | RSInfer 变化 | libstrix 4,096，输入 tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2,575.51 | 3,010.97 | +16.9% | 3,169.42 |
| 32,768 | 2,501.15 | 2,695.29 | +7.8% | 2,895.64 |

同预算下，RSInfer 为该 libstrix 参照的 95% 和 93%。libstrix 在同预算仅切换 NPU 开关时，8K、32K 吞吐增加约 0.8% 和 0.3%。两组长输入结果支持讨论本机的预算效应，NPU 数据来自 libstrix。原始数据为 `matrix/amd-capacity-acceptance-mtp2/`、`matrix/amd-capacity-budget4096-mtp2/`、`matrix/strix-npu-screen-gpu-control/` 和 `matrix/strix-npu-screen/`。

### 图三 · 与 libstrix 的同机吞吐和尾延迟

| MTP=2 场景 | RSInfer / libstrix，输出 tok/s | RSInfer / libstrix，TPOT p95 | 范围 |
| --- | ---: | ---: | --- |
| 512/256，C1 | 50.75 / 51.24 | 22.92 / 18.99 ms | RSInfer 跨层 HC 冷启动复验，约为 libstrix 吞吐的 99%，TPOT p95 高约 21% |
| 8K/256，C16 | 57.00 / 51.27 | 263.31 / 257.64 ms | 主矩阵，RSInfer 吞吐高 11.2%，该场景的吞吐和延迟均达线 |
| 32K/256，C4 | 16.55 / 16.21 | 186.61 / 150.52 ms | 主矩阵，RSInfer 吞吐高 2.1%，TPOT p95 高约 24% |

libstrix 主矩阵中，无投机和 MTP=2 各有 **4/25** 项同时达到 97% 竞品吞吐和 1.05 倍延迟门槛。上游 vLLM nightly 是另一组无投机参照，RSInfer 在该矩阵中达到其 3.16–6.07 倍输入吞吐和 2.18–4.84 倍输出吞吐。上游与 RSInfer 的估算 KV 容量、状态实现和算子配置各自记录。本文的上游吞吐区间与 libstrix 的达线数应在各自的对照图中标明。 [容量对照和验收矩阵](qwen4-fp8-gfx1151.md#对齐主机-ple-和-kv-容量后的完整矩阵)

## 方法、归因与待复测项

- 写明 Ryzen AI Max+ PRO 495、Radeon 8065S `gfx1151`、TP1、ROCm 镜像 digest、官方权重 revision、FP8 KV、BF16 索引、主机 PLE、上下文和并发上限。最终主矩阵基线为 `6835ab8a273953990ebcd9b0affb4678aba8d276`，HC 冷启动代码为 `68e3680d9f8d7ef86642ec17d1af5f0bcf0cf2bc`。两组 W8 配额依次为 2 GiB 和 3 GiB。跨层 HC 的冷启动复验只覆盖 512/256 C1 与 8192/256 C1。 [环境和运行配置](qwen4-fp8-gfx1151.md#可复现环境)
- 25 场景包含 11 个冷 prefill 和 14 个解码场景。每场景同并发预热一轮，用独立提示计时三轮，按整批真实 token 数和墙钟计算吞吐。峰值内存和温度使用系统级采样，按场景保留其他 KFD 分配的记录。无投机和 MTP=2 主矩阵分别有 18 和 20 个场景观测到额外 KFD 分配，GPU 峰值温度分别为 96°C 和 97°C。 [压测方法](qwen4-fp8-gfx1151.md#压测方法与原始结果) · [系统采样](qwen4-fp8-gfx1151.md#对齐主机-ple-和-kv-容量后的完整矩阵)
- QSA 选块的算子结果可以放在独立耗时图。早期全模型热切换遇到升温和其他 GPU 进程，单请求吞吐波动大于首轮收益。若要给出该单项的全模型增益，需在 GPU 独占且温度相近时重新做配对热切换。短输入也应留在复测范围内，分页注意力阶段的 512-token C1 首 token 中位数从 342 增至 367 ms。 [算子与热切换记录](qwen4-fp8-gfx1151.md#固定前缀精度和设备时间线)
- 精度段落可报告最终无投机和 MTP=2 各有 44/45 条固定前缀与上游串行下一 token 相同。唯一差异在两种模式下都是同一个 512-token 前缀，分差为 0.125 logit，替代候选也在上游混合并发复测中成为首选。8K 前缀逐出探针另检查了固定历史上的 next-token、前八名及分数。其中一次重试在第 8 个输出 token 分歧，固定此前的生成历史后两组前八名及分数才逐值相同。手动 HC 配置的精度仍待复验。 [精度与缓存复验](qwen4-fp8-gfx1151.md#上游参考的重复漂移)
- 后续代码讨论可以围绕两项尚未解决的结果展开。512-token 冷 prefill 的 GPU profile 中，MoE、GDN 分别占 152.93 和 84.21 ms，设备算子总计 315.48 ms，适合沿时间线继续拆分瓶颈。32K、C4 的 MTP=2 输出吞吐略领先，但 TPOT p95 仍有差距，需要用独占 GPU 的逐请求时间线核对。 [短输入 profile](qwen4-fp8-gfx1151.md#固定前缀精度和设备时间线) · [长输入尾延迟](qwen4-fp8-gfx1151.md#对齐主机-ple-和-kv-容量后的完整矩阵)

## 复现资料索引

原始数据当前保存在工作机 `.runs/amd-qwen4/`。该目录由 Git 忽略。以下相对路径以这个目录为起点。博客正文可以引用本文的汇总数值，复现附件可以从对应原始目录抽取逐场景结果、语料清单和启动参数。

| 资料 | 路径 |
| --- | --- |
| 固定语料与权重身份 | `acceptance/manifest.json`、同目录的 `i*.json` 与 `i*.tokens.json`、`checkpoint.sha256`。manifest SHA-256 为 `0c434281134fdb793dfadf40660974a04a269d8b2e055352b05c1bcd6e244503` |
| 主矩阵与三个同机对照目录 | `matrix/amd-capacity-acceptance-{nospec,mtp2}/`、`matrix/upstream-matrix/`、`matrix/strix-matrix/`、`matrix/strix-matrix-mtp2/` |
| 各场景门槛、温度与其他 GPU 占用 | `amd-capacity-acceptance-{nospec,mtp2}-vs-strix.md`、`amd-capacity-acceptance-nospec-vs-upstream.md`、`amd-capacity-acceptance-{nospec,mtp2}-{sensors.jsonl,contention.json}` |
| 早期热点和算子微基准 | `hc-prefill-trace-summary.log`、`hc-nospec-decode-trace.json`、`qsa-score-gpu-check.log`、`qsa-prefill-select-gpu-check.log`、`qsa-rope-gpu-check.log` |
| 包锁、录图和最终验证 | `amd-capacity-acceptance-package-lock.toml`、`amd-capacity-acceptance-{nospec,mtp2}-plan.log`、`amd-hc-final-mtp2-plan.log`、`amd-hc-final-verification.log` |
| 分支与矩阵耗时、服务启停和压测脚本 | [开发与验证耗时](qwen4-fp8-gfx1151.md#开发与验证耗时) · [32K 启动](qwen4-fp8-gfx1151.md#32k-主矩阵启动脚本) · [压测与结果](qwen4-fp8-gfx1151.md#压测方法与原始结果) |
