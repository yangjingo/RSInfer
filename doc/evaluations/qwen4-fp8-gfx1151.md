# Qwen4 FP8 在 AMD 495 上的实测与验收

2026-12-16 · `feat/amd-mx495-qwen4-fp8` · [优化 RFC](../2026-12-15-qwen4-fp8-amd-max-pro-495-rfc.md)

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
- G1。模型包可安装。CPU 小模型完成分块 prefill、重复前缀和并发请求。MTP 流式连接收到三段文本后主动断开，对同一 145-token 输入再次请求，14 个生成 token 与取消前对照一致。真实四层和完整 40 层均已启动。`pkg verify --pyright --pytest` 的四道门禁通过。
- G2。生产方案选择启用 FP8 MoE、BF16 paged QSA、GDN sigmoid 输出门、一体化解码卷积、packed recurrence、支持前缀检查点的 HIP GDN prefill，以及原 BF16 权重的低行数投影和融合 HC。完整模型以 `--cuda-graph required` 录制 `[1, 2, 4, 8, 16]`，占约 206 MiB，`reason` 为空。热改后重新录图并回放成功。
- G3。逐层对拍定位了第 0 层 GDN 输出门差异，已按官方配置使用 sigmoid。早期图配置的英文、中文和 3072-token 稀疏输入各 8 个生成 token 与上游一致，代码提示在 `n <= 1` 与 `n == 0` 处分歧。后续启用 FP8 KV 和 W8 投影副本时，部分样本出现候选近似并列。例如英文提示首次分歧发生在 `France` 与 `Germany`，RSInfer 的前两名相差 0.125 logit。3072-token 样本首次请求 3.90 s，同一输入复测 0.69 s，两次输出一致。完整数值门禁待验证。
- G4。第一轮四步解码时间线中 `hipBLASLt` / Tensile GEMM 共 261.4 ms，Torch 逐元素算子约 74.1 ms，FP8 MoE 约 26.4 ms。低行数投影将 512/64 单请求从 10.78 提升至 15.08 tok/s。各配置分开留存原始数据，追平以冻结负载的同口径测量为准。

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

## 冻结负载矩阵

矩阵使用 `.runs/amd-qwen4/acceptance/manifest.json`，SHA-256 为 `0c434281134fdb793dfadf40660974a04a269d8b2e055352b05c1bcd6e244503`。每个场景固定文本、实际 token 数和样本顺序。冷前缀的一次同并发预热和三轮计时各使用独立提示，输入长度由服务端返回的 token 数验证。原始样本、逐请求 TTFT、TPOT 和逐轮吞吐在 `.runs/amd-qwen4/matrix/`。

冻结语料的上游 vLLM 配置使用 33792 上下文、16 序列、2048 prefill token budget、FP8 KV 和前缀缓存。启动日志确认 PLE 表为主机 pinned 内存，已录制五档完整图及七档分段图。vLLM 显示 2,155,929 个 KV token 的估算容量，RSInfer 矩阵设置为 2800 个 64-token 页。两边的前缀缓存实现及容量口径各自记录。

上游 FP8 KV 无投机配置完成 25/25 个场景，均返回约定的输入和输出 token 数。相同语料下，RSInfer MTP=2 基线 `b6e6b6f` 在 11 个冷 prefill 场景中获得上游的 3.42–5.08 倍输入吞吐，在 14 个解码场景中获得 2.32–4.09 倍输出吞吐。两组的投机与 PLE 驻留配置各异，等投机模式的验收另用对应矩阵。上下文布局和内存口径也随各自引擎单独记录。

| 场景 | vLLM 无投机 | RSInfer MTP=2 |
| --- | ---: | ---: |
| 32768/1，C4 冷前缀输入吞吐与 TTFT p95 | 467.49 tok/s，280.62 s | 2,125.20 tok/s，72.16 s，`b6e6b6f` |
| 512/256，C1 输出吞吐 | 14.97 tok/s | 41.18 tok/s，HC 优化 |
| 512/256，C16 总输出吞吐 | 57.95 tok/s | 171.58 tok/s，HC 优化 |
| 32768/256，C4 总输出吞吐 | 3.31 tok/s | 12.46 tok/s，`b6e6b6f` |

基线提交 `b6e6b6f` 的 MTP=2 使用 33792 上下文、16 行、2048 token budget、FP8 KV、BF16 索引、88 GDN 槽、2800 KV 页、3 GiB W8 投影副本上限及 `--overlap`。`matrix-mtp-plan.log` 记录 1、2、4、8、16 行 verify/draft 图，以及 greedy verify，`reason` 为空。512 输入 / 256 输出的第一组中位数如下。

| 并发 | 输出 tok/s | TTFT p50 / p95 | TPOT p50 / p95 |
| ---: | ---: | ---: | ---: |
| 1 | 41.30 | 0.385 / 0.391 s | 22.8 / 23.5 ms |
| 4 | 80.05 | 0.817 / 1.087 s | 43.5 / 59.8 ms |
| 8 | 102.61 | 1.840 / 1.870 s | 65.8 / 72.2 ms |
| 16 | 134.53 | 3.264 / 4.009 s | 97.1 / 111.1 ms |

基线 25 项均成功返回约定 token 数。8192 输入 / 256 输出的 C1、C4、C8、C16 总输出吞吐分别为 29.02、37.18、42.35、48.69 tok/s。32768 输入 / 256 输出的 C1 与 C4 分别为 11.55、12.46 tok/s。32K、C4 的首 token p95 为 70.41 秒。采样阶段系统级 GTT 与 VRAM 峰值合计约 80 GiB，包含驱动和同机进程占用。

长 prefill 的 QSA 使用相邻查询共享选块的 HIP kernel。原 BF16 KV 直接读页，FP8 KV 在调用内展开当前请求的可见页。GPU 核对覆盖 BF16、FP8、多个不同长度请求、0 行及 32K 位置，和逐行注意力的最大绝对差为 0.0078125。热切换保留五档必需图并重新录制。冷前缀 8192 输入 C1 的 TTFT p50 从 4.60 秒降至 3.31 秒，32768 输入 C1 从 16.39 秒降至 15.28 秒。512 输入 C1 从 342 ms 变为 367 ms。原始数据见 `qsa-prefill-gpu-check.log` 和 `matrix/qsa-mtp2-check/`。

QSA 索引评分在大行数解码图直接访问可见压缩页，在多请求 prefill 按请求调用 HIP kernel。对照 GPU PyTorch 参照，48 行解码的最大绝对分数差为 `1.43e-6`，1068 行混合长度 prefill 为 `2.86e-6`。算子计时分别从 4.44 ms 和 88.78 ms 降至 0.16 ms 和 0.92 ms。相同的五档 MTP 图从 394 MiB 降至 154 MiB。512/256 的 C1、C4、C16 分别为 40.44、82.33、146.28 tok/s，C16 比同语料基线高 8.7%。8192/256 的 C16 从 48.69 提升至 54.78 tok/s，TTFT p95 从 58.78 降至 53.66 秒。原始数据见 `qsa-score-gpu-check.log`、`qsa-score-live-plan.log` 和 `matrix/qsa-score-mtp2-check/`。

HC 融合 attention 残差注入和下一次归一化。低行数解码可复用 W8 配额内为 MLP 混合生成的运行时副本。BF16 算子对照的混合输出逐值一致，W8 的该组最大绝对差为 0.0078125。启用 3 GiB 配额的全模型 MTP 配置实际声明约 2.17 GiB W8 副本。热切换后的 512/256 C1、C4、C16 为 41.18、84.28、171.58 tok/s，8192/256 C4 为 42.89 tok/s。同一组 512/256 C1 的 TTFT p95 从 413 ms 变为 528 ms，C4 的 TPOT p95 从 47.31 ms 变为 53.20 ms。原始数据见 `hc-mix-gpu-check.log` 和 `matrix/hc-qsa-mtp2-check/`。

### libstrix 的 MTP=2 同机对照

libstrix 使用固定 ROCm 优化镜像，33792 上下文、16 序列、2048 chunk budget、FP8 KV、CPU pinned PLE、2 GiB W8 副本上限及 0.70 设备内存配额。关闭 NPU，启动日志确认 prefill 分段图与完整图、decode 完整图，以及 932,659 个估算 KV token。25/25 个场景返回约定 token 数。服务累计验证 76,986 枚草稿，接受 55,686 枚，每个验证步平均推进 2.45 枚 token。系统级 GTT 与 VRAM 同时采样的合计峰值约 77.05 GiB。全量日志和指标见 `strix-matrix-mtp2-container.log`、`strix-matrix-mtp2-metrics.txt` 和 `matrix/strix-matrix-mtp2/`。

| 场景 | RSInfer | libstrix | RSInfer 版本 |
| --- | ---: | ---: | --- |
| 512/1，C1 输入吞吐 | 1,494.86 tok/s | 2,157.49 tok/s | `b6e6b6f` |
| 8192/1，C1 输入吞吐 | 2,476.27 tok/s | 2,697.19 tok/s | QSA 共享选块 |
| 32768/1，C1 输入吞吐 | 2,093.87 tok/s | 2,478.37 tok/s | QSA 索引评分 |
| 512/256，C1 输出吞吐 | 41.18 tok/s | 51.24 tok/s | HC 融合 |
| 512/256，C4 输出吞吐 | 84.28 tok/s | 104.60 tok/s | HC 融合 |
| 512/256，C16 输出吞吐 | 171.58 tok/s | 168.68 tok/s | HC 融合 |
| 8192/256，C16 输出吞吐 | 54.78 tok/s | 51.27 tok/s | QSA 索引评分 |
| 32768/256，C1 输出吞吐 | 11.55 tok/s | 11.74 tok/s | `b6e6b6f` |
| 32768/256，C4 输出吞吐 | 12.46 tok/s | 16.21 tok/s | `b6e6b6f` |

`b6e6b6f` 的完整矩阵中，32768/256 C1 达到 RFC 的吞吐、TTFT 和 TPOT 数值线，共 1/25 项。表中的后续优化来自分项复测，分别对应原始目录中的独立运行。512/256 C16 的 HC 配置虽达到输出吞吐线，TTFT p50 为 libstrix 的 1.22 倍。8192/256 C16 的 QSA 配置，TPOT p50 和 p95 分别为 libstrix 的 1.10 和 1.06 倍。两侧的 PLE 放置、W8 配额、KV 容量和图覆盖仍有差异，G4 待同配置复验。

### libstrix 的无投机同机对照

同一镜像关闭 MTP，保留 33792/16/2048、FP8 KV、主机 PLE、前缀缓存及 0.70 设备内存配额，完成 25/25 个场景。日志记录估算 KV 容量 1,343,523 token，以及最高约 76.54 GiB 系统级 GTT 与 VRAM 合计占用。完整数据见 `matrix/strix-matrix/`、`strix-matrix-container.log` 和 `strix-matrix-memory.jsonl`。

| 场景 | RSInfer 无投机 | libstrix 无投机 | RSInfer / libstrix |
| --- | ---: | ---: | ---: |
| 512/1，C1 输入吞吐 | 1,473.68 tok/s | 2,189.12 tok/s | 0.67× |
| 2048/1，C1 输入吞吐 | 2,635.82 tok/s | 3,184.90 tok/s | 0.83× |
| 8192/1，C1 输入吞吐 | 2,446.82 tok/s | 2,128.94 tok/s | 1.15× |
| 512/256，C1 输出吞吐，稳定选块 | 32.15 tok/s | 40.07 tok/s | 0.80× |
| 512/256，C4 输出吞吐，稳定选块 | 75.08 tok/s | 92.03 tok/s | 0.82× |
| 8192/256，C1 输出吞吐，稳定选块 | 18.70 tok/s | 28.35 tok/s | 0.66× |

8192/1 C1 的 TTFT p50 和 p95 分别为 libstrix 的 0.87 和 0.90 倍，达到该场景的数值门槛。8192/256 C1 的 TPOT p50 为 41.42 ms，对照为 23.93 ms。两侧仍有 PLE 放置及 KV 容量差异，RSInfer 的完整无投机矩阵待复测。

### 8K 前缀命中和逐出

两条不同后缀共享 8193 个输入 token。探针观察到两条命中均从位置 8192 执行剩余的 8 或 7 个 token。随后用 28 条独立的 8192-token 输入施加逐出压力，第一条重试从位置 0 开始并生成相同的 16 个 token，第二条从新建的 8192 检查点继续。第二条在并发命中和串行重试间的首个分歧是半角与全角逗号。把该分歧前的 token 固定后，带缓存与关闭缓存的同形 prefill 前八个候选和分数逐值相同，半角和全角逗号的分数为 21.625 和 21.500。两种调度的完整生成仍有差异。原始数据见 `prefix-hc-gpu.log`、`prefix-hc-positions.log` 和 `prefix-margin-topk.log`。探针已撤回，前缀缓存及五档 MTP 图已恢复。

### 固定前缀精度和设备时间线

RSInfer 和上游 nightly 关闭投机、采用 FP8 KV。对 9 条多语种、代码和长文本提示，以相同 token IDs 构造 45 个固定前缀，长度覆盖 5 至 8199。RSInfer 探针在冷前缀上记录 logits 前八名及 argmax，45 条均有记录，43 条与上游下一 token 完全相同。两条分歧的上游第一、二名相差 0 和 0.375 logit，RSInfer 的两组分差均为 0.125，且互换了前两名。对同一批前缀，libstrix 无投机有 42/45 条下一 token 与 RSInfer 完全相同，另一个分歧为 libstrix 的前两名并列。原始输出见 `parity-upstream-fp8-matched.json`、`parity-strix-nospec.json` 和 `hc-nospec-topk.log`，逐条比对见 `hc-nospec-parity-report.json` 和 `hc-nospec-vs-strix-parity-report.json`。这组比较尚需按 RFC 的同后端重复误差口径确认 G3。

RSInfer 无投机冷启动使用相同 33792/16/2048 配额，记录五档完整 decode 图，保留约 106 MiB。单请求 39 个解码步的 CUDA event 中位数为 30.50 ms 设备时间，步间空隙为 0.054 ms。512-token prefill 的 GPU kernel 时间合计 315.48 ms，MoE 和 GDN 分别为 152.93 ms 和 84.21 ms。2048-token prefill 的 GPU kernel 时间合计 734.08 ms，MoE 和 GDN 分别为 282.93 ms 和 193.28 ms。两次 prefill 的 MoE 中，大头是原 FP8 专家矩阵乘法。探针数据见 `hc-nospec-timing.json`、`hc-nospec-decode-trace.json` 和 `hc-prefill-trace-summary.log`。

解码 QSA 按可见压缩块做稳定选择，短序列的分数全为零时直接生成顺序 block ID。相同分数按较小 block ID 优先。GPU 测试在 1 行短输入、48 行短输入、混合长度、32K 长输入和含并列分数的输入上逐值对齐 PyTorch，图回放结果也一致。48 行短输入的选择算子从 477 µs 降到 4.65 µs，48 行长输入从 566 µs 降到 313 µs。原始数据见 `qsa-picker-gpu-check.log`。

全模型进行了新实现、原实现、新实现的三轮同进程热切换。512/256 C1 的输出吞吐依次为 32.11、31.20、22.25 tok/s，C4 为 74.68、73.00、73.14 tok/s。8192/256 C1 分别为 22.60、17.77、20.46 tok/s。三轮 512/256 C1 的 GPU 温度中位数从 62°C 升到 69°C 和 78°C。每次切换均重录并核实了五档完整图。单请求的波动超过首轮差值，目前可以确认算子收益，全模型的收益需要温度接近的复测。原始数据见 `qsa-recheck-clocks.jsonl` 和 `matrix/qsa-recheck-*/`。

将各场景起始 GPU 温度控制在 61–62°C 后，512/256 C1 的三组为 29.49、23.91、32.18 tok/s，C4 为 72.50、59.23、74.97 tok/s。原实现组运行期间另有容器在同一 GPU 上申请约 5.1 GiB，三组仍存在资源竞争差异。原始记录见 `qsa-temperature.log`、`qsa-temperature-clocks.jsonl` 和 `matrix/qsa-temperature-*/`。

独立候选工作区合并了解码投影，在 prefill 保留原 GEMM 形状，融合 Q/K 归一化与 RoPE，并在至少 512 行的 prefill 合并相邻层的 HC 残差与归一化。无投机实测 512、2048、8192 输入的 C1 冷 prefill 吞吐分别为 1,594.60、2,833.79、2,657.49 tok/s。512/256 的 C1、C4 为 21.94、76.27 tok/s，8192/256 C1 为 23.73 tok/s。45 个固定前缀有 44 个与上游下一 token 一致，43 个与 libstrix 一致。分歧均为前两名互换，上游参考分差最大为 0.375 logit。探针确认使用 `rocm.attn.qk_norm_rope_gate@1`，撤回探针后恢复前缀缓存及五档必需图。原始数据见 `matrix/phased-qsa-nospec/`、`phased-qsa-nospec-parity-report.json` 和 `phased-qsa-nospec-vs-strix-parity-report.json`。

同一候选的 MTP=2 在 512/256 的 C1、C4、C16 分别达到 49.47、92.72、180.62 tok/s。libstrix 的对应结果为 51.24、104.60、168.68 tok/s。C1 的 TTFT p50 和 TPOT p95 分别为对照的 1.30 和 1.07 倍，C16 的 TTFT p50 为 1.27 倍。8192/256 C1 为 31.67 tok/s，对照为 35.90 tok/s。六项筛查的输出长度均符合约定，五档 verify、draft 图和 greedy verify 已核实。原始数据见 `matrix/phased-qsa-mtp2/` 和 `phased-qsa-mtp2-plan.log`。

QSA 解码选择按可见块数选用 1024、4096 或完整容量的 tile，在其中做稳定 top-k。GPU 单算子测试与原实现逐值一致，覆盖短序列、8K、32K、混合长度、并列分数和图回放。8K 单行用时从 111.58 µs 降到 18.49 µs，48 行混合长度从 305.08 µs 降到 103.09 µs。全模型 8192/256 C1 的新实现、原实现及恢复后的新实现分别为 24.72、23.02、22.85 tok/s，TPOT p50 分别为 28.80、31.36、29.93 ms。第三组采样有同机 GPU 进程加入，首轮吞吐差值受环境影响。每次热切换均重录并核实了五档必需图。原始数据见 `qsa-active-explicit-gpu-check.log`、`adaptive-qsa-nospec-clocks.jsonl` 和 `matrix/adaptive-qsa-{first,stable,restored}/`。

稳定 top-k 也覆盖最多 2048 行的稀疏 prefill。十组 512 或 2048 行的 GPU 测试覆盖 4K 至 33,792 上下文，选块 ID 与参照结果逐值相同，图回放一致。2048 行、8192 上下文的选块约从 1.37 ms 降到 0.40 ms，32768 上下文从 6.83 ms 降到 2.63 ms，33,792 上下文约为 7.07 和 7.00 ms。原始数据见 `qsa-prefill-select-gpu-check.log`。

另一个候选为 GDN 大输入投影、QSA 查询投影和共享专家 down 投影生成连续 `[K, N]` 的 BF16 转置副本，额外占用约 1.79 GiB。512、2048、8192、32768 输入的单请求冷 prefill 分别测得 1,760.93、2,954.69、2,382.85、2,559.93 tok/s。原布局对照为 1,540.88、2,462.00、2,593.96、2,412.02 tok/s。8K 候选组观测到同机 GPU 活动，需配对复测。固定前缀仍有 44/45 条与上游下一 token 一致，差异出现在一个 512-token 输入，双方前两名互换，分差分别为 0.125 和 0.1875 logit。原始数据见 `matrix/kmajor-qsa-nospec/`、`kmajor-qsa-nospec-clocks.jsonl` 和 `kmajor-qsa-nospec-parity-report.json`。

将约 19.1 GiB 的 PLE FP8 表放入主机 pinned 内存后，无投机成功启动 20,992 个 64-token 页，得到 1,343,488 个可用逻辑 token。libstrix 同档为 1,343,523 个估算 KV token。至少 8192 个行索引的 prefill lookup 先在主机聚集，再传回设备。解码图直接读取映射的主机内存。该候选在 512、2048、8192、32768 输入的无投机 C1 冷 prefill 分别测得 1,567.56、2,708.54、2,571.00、2,354.38 tok/s。512/256 无投机 C1、C4 测得 31.54、73.05 tok/s。原始数据见 `matrix/host-ple-staged-nospec/` 和 `host-ple-staged-nospec-plan.log`。

合入上述布局后，从空工作区安装的 ROCm 模型包通过四道包门禁和 10 套测试，框架 Pyright 无错误，610 项测试通过。独立 CPU 四层 checkpoint 的无投机与 MTP=2 各完成三条串行、三条并发请求和流式取消后重试。两种模式返回相同的贪心文本。实测日志为 `amd-capacity-final-verification.log` 和 `amd-capacity-cpu-smoke.log`。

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

32K 输入、16 并发的矩阵复测使用 `--max-context 33792 --max-rows 16 --max-slots 88 --token-budget 2048 --set state.kv.pages=2800 --mem-fraction 0.78`，图桶改为 `--graph-buckets 1 2 4 8 16`，并使用上一段的 FP8 KV 和运行时投影配置。请求上限按总上下文计算，33792 为 32768 输入和 256 输出留有余量。

同容量的 GPU-only 对照在 32K 矩阵配置上设置 `--set model.qwen4_ple_host=true`，内存配额设为 `--mem-fraction 0.70`，W8 投影副本上限设为 `--set model.qwen4_dense_w8_bytes=2147483648`。无投机使用 `--set state.kv.pages=20992`，MTP=2 使用 `--set state.kv.pages=14572`，分别与 libstrix 的 1,343,523 和 932,659 个估算 KV token 对齐到一个 64-token 页内。`model.qwen4_ple_host` 与 `model.qwen4_prefill_kmajor` 均是默认关闭的启动配置。启用可选 BF16 转置副本时追加 `--set model.qwen4_prefill_kmajor=true`。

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
