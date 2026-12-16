# Qwen4 FP8 在 AMD 495 上的实测与验收

2026-12-16 · `feat/amd-mx495-qwen4-fp8` · [从 GitHub 手动部署](../2026-12-16-amd-495-qwen4-fp8-deploy.md) · [优化 RFC](../2026-12-15-qwen4-fp8-amd-max-pro-495-rfc.md) · [技术博客素材与证据索引](qwen4-fp8-gfx1151-blog-notes.md)

## 可复现环境

| 项目 | 已验证配置 |
| --- | --- |
| 硬件 | Ryzen AI Max+ PRO 495，Radeon 8065S `gfx1151`，PyTorch 设备/GTT 约 91.8 GiB |
| 权重 | `Qwen/Qwen4-35B-A3B-FP8`，官方 revision `4d35041fcd017a5608bd83bb65388757919d029c`，33 个原始分片，只读挂载 |
| RSInfer 原镜像 | `vllm/vllm-openai-rocm:v0.33.0-rocm72`。已启动 CPU 小 checkpoint 与 GPU 参考服务，内含 Transformers 5.20.2，vLLM 启动官方 Qwen4 时在架构解析阶段失败。 |
| RSInfer ROCm 优化 | `ghcr.io/asf0/strix-vllm:0.3.4@sha256:a41ab508ebe960f6c542b29c2cfab0f685711a6c3b6e3fff64b2901b61cec3cb`，torch `2.14.0+rocm10.1.0`，HIP `7.16.26385`。RSInfer 直接调用独立 `strix` HIP 扩展和 ROCm Triton。 |
| 通用包快照 | `rsinfer-packages` `71a35abd8eebbad4bac7c87556046989c4d6a3f6` |
| 上游 vLLM 对照 | `nightly-rocm101@sha256:e114ba7582b967a613721e42898697969a44dd0c0ad502a2a9e0b80f8e2e2d26`，vLLM `0.35.0rc1.dev597+g2ef14f90f`，Transformers `5.26.0`，`VLLM_ROCM_USE_AITER=0`，TP1，文本服务，图已录制。 |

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

RSInfer 和上游 nightly 关闭投机、采用 FP8 KV。对 9 条多语种、代码和长文本提示，以相同 token IDs 构造 45 个固定前缀，长度覆盖 5 至 8199。RSInfer 探针在冷前缀上记录 logits 前八名及 argmax，45 条均有记录，43 条与上游下一 token 完全相同。13-token 前缀的上游前两名并列。514-token 前缀上，RSInfer 选中的候选在上游排名第三，落后 0.5 logit，在 libstrix 排名第二，落后 0.375。RSInfer 在这两个分歧位置的前两名分差均为 0.125。对同一批前缀，libstrix 无投机有 42/45 条下一 token 与 RSInfer 完全相同，另一个分歧为 libstrix 的前两名并列。原始输出见 `parity-upstream-fp8-matched.json`、`parity-strix-nospec.json` 和 `hc-nospec-topk.log`，逐条比对见 `hc-nospec-parity-report.json` 和 `hc-nospec-vs-strix-parity-report.json`。这组比较尚需按 RFC 的同后端重复误差口径确认 G3。

RSInfer 无投机冷启动使用相同 33792/16/2048 配额，记录五档完整 decode 图，保留约 106 MiB。单请求 39 个解码步的 CUDA event 中位数为 30.50 ms 设备时间，步间空隙为 0.054 ms。512-token prefill 的 GPU kernel 时间合计 315.48 ms，MoE 和 GDN 分别为 152.93 ms 和 84.21 ms。2048-token prefill 的 GPU kernel 时间合计 734.08 ms，MoE 和 GDN 分别为 282.93 ms 和 193.28 ms。两次 prefill 的 MoE 中，大头是原 FP8 专家矩阵乘法。探针数据见 `hc-nospec-timing.json`、`hc-nospec-decode-trace.json` 和 `hc-prefill-trace-summary.log`。

解码 QSA 按可见压缩块做稳定选择，短序列的分数全为零时直接生成顺序 block ID。相同分数按较小 block ID 优先。GPU 测试在 1 行短输入、48 行短输入、混合长度、32K 长输入和含并列分数的输入上逐值对齐 PyTorch，图回放结果也一致。48 行短输入的选择算子从 477 µs 降到 4.65 µs，48 行长输入从 566 µs 降到 313 µs。原始数据见 `qsa-picker-gpu-check.log`。

全模型进行了新实现、原实现、新实现的三轮同进程热切换。512/256 C1 的输出吞吐依次为 32.11、31.20、22.25 tok/s，C4 为 74.68、73.00、73.14 tok/s。8192/256 C1 分别为 22.60、17.77、20.46 tok/s。三轮 512/256 C1 的 GPU 温度中位数从 62°C 升到 69°C 和 78°C。每次切换均重录并核实了五档完整图。单请求的波动超过首轮差值，目前可以确认算子收益，全模型的收益需要温度接近的复测。原始数据见 `qsa-recheck-clocks.jsonl` 和 `matrix/qsa-recheck-*/`。

将各场景起始 GPU 温度控制在 61–62°C 后，512/256 C1 的三组为 29.49、23.91、32.18 tok/s，C4 为 72.50、59.23、74.97 tok/s。原实现组运行期间另有容器在同一 GPU 上申请约 5.1 GiB，三组仍存在资源竞争差异。原始记录见 `qsa-temperature.log`、`qsa-temperature-clocks.jsonl` 和 `matrix/qsa-temperature-*/`。

独立候选工作区合并了解码投影，在 prefill 保留原 GEMM 形状，融合 Q/K 归一化与 RoPE，并在至少 512 行的 prefill 合并相邻层的 HC 残差与归一化。无投机实测 512、2048、8192 输入的 C1 冷 prefill 吞吐分别为 1,594.60、2,833.79、2,657.49 tok/s。512/256 的 C1、C4 为 21.94、76.27 tok/s，8192/256 C1 为 23.73 tok/s。45 个固定前缀有 44 个与上游下一 token 一致，43 个与 libstrix 一致。514-token 前缀的分歧与早期布局相同，libstrix 另有一个并列候选分歧。探针确认使用 `rocm.attn.qk_norm_rope_gate@1`，撤回探针后恢复前缀缓存及五档必需图。原始数据见 `matrix/phased-qsa-nospec/`、`phased-qsa-nospec-parity-report.json` 和 `phased-qsa-nospec-vs-strix-parity-report.json`。

同一候选的 MTP=2 在 512/256 的 C1、C4、C16 分别达到 49.47、92.72、180.62 tok/s。libstrix 的对应结果为 51.24、104.60、168.68 tok/s。C1 的 TTFT p50 和 TPOT p95 分别为对照的 1.30 和 1.07 倍，C16 的 TTFT p50 为 1.27 倍。8192/256 C1 为 31.67 tok/s，对照为 35.90 tok/s。六项筛查的输出长度均符合约定，五档 verify、draft 图和 greedy verify 已核实。原始数据见 `matrix/phased-qsa-mtp2/` 和 `phased-qsa-mtp2-plan.log`。

QSA 解码选择按可见块数选用 1024、4096 或完整容量的 tile，在其中做稳定 top-k。GPU 单算子测试与原实现逐值一致，覆盖短序列、8K、32K、混合长度、并列分数和图回放。8K 单行用时从 111.58 µs 降到 18.49 µs，48 行混合长度从 305.08 µs 降到 103.09 µs。全模型 8192/256 C1 的新实现、原实现及恢复后的新实现分别为 24.72、23.02、22.85 tok/s，TPOT p50 分别为 28.80、31.36、29.93 ms。第三组采样有同机 GPU 进程加入，首轮吞吐差值受环境影响。每次热切换均重录并核实了五档必需图。原始数据见 `qsa-active-explicit-gpu-check.log`、`adaptive-qsa-nospec-clocks.jsonl` 和 `matrix/adaptive-qsa-{first,stable,restored}/`。

稳定 top-k 也覆盖最多 2048 行的稀疏 prefill。十组 512 或 2048 行的 GPU 测试覆盖 4K 至 33,792 上下文，选块 ID 与参照结果逐值相同，图回放一致。2048 行、8192 上下文的选块约从 1.37 ms 降到 0.40 ms，32768 上下文从 6.83 ms 降到 2.63 ms，33,792 上下文约为 7.07 和 7.00 ms。原始数据见 `qsa-prefill-select-gpu-check.log`。

另一个候选为 GDN 大输入投影、QSA 查询投影和共享专家 down 投影生成连续 `[K, N]` 的 BF16 转置副本，额外占用约 1.79 GiB。512、2048、8192、32768 输入的单请求冷 prefill 分别测得 1,760.93、2,954.69、2,382.85、2,559.93 tok/s。原布局对照为 1,540.88、2,462.00、2,593.96、2,412.02 tok/s。8K 候选组观测到同机 GPU 活动，需配对复测。固定前缀仍有 44/45 条与上游下一 token 一致，差异出现在一个 512-token 输入，双方前两名互换，分差分别为 0.125 和 0.1875 logit。原始数据见 `matrix/kmajor-qsa-nospec/`、`kmajor-qsa-nospec-clocks.jsonl` 和 `kmajor-qsa-nospec-parity-report.json`。

将约 19.1 GiB 的 PLE FP8 表放入主机 pinned 内存后，无投机成功启动 20,992 个 64-token 页，得到 1,343,488 个可用逻辑 token。libstrix 同档为 1,343,523 个估算 KV token。至少 8192 个行索引的 prefill lookup 先在主机聚集，再传回设备。解码图直接读取映射的主机内存。该候选在 512、2048、8192、32768 输入的无投机 C1 冷 prefill 分别测得 1,567.56、2,708.54、2,571.00、2,354.38 tok/s。512/256 无投机 C1、C4 测得 31.54、73.05 tok/s。原始数据见 `matrix/host-ple-staged-nospec/` 和 `host-ple-staged-nospec-plan.log`。

合入上述布局后，从空工作区安装的 ROCm 模型包通过四道包门禁和 10 套测试，框架 Pyright 无错误，610 项测试通过。独立 CPU 四层 checkpoint 的无投机与 MTP=2 各完成三条串行、三条并发请求和流式取消后重试。两种模式返回相同的贪心文本。实测日志为 `amd-capacity-final-verification.log` 和 `amd-capacity-cpu-smoke.log`。

### 对齐主机 PLE 和 KV 容量后的完整矩阵

提交 `6835ab8` 在最终安装工作区使用主机 pinned PLE、BF16 转置副本、2 GiB W8 投影配额、FP8 KV 和 BF16 索引。无投机分配 20,992 页，MTP=2 分配 14,572 页，均为 64-token 页。上限为 33792 上下文、16 并发、2048 chunk budget。`core.state.holder` 打印预算估算，实际逻辑容量由启动时的 `state.kv.pages` 决定。

无投机的 25 项均成功返回约定 token 数，五档必需图已核实。与同为无投机的上游 vLLM ROCm 相比，输入吞吐为 3.16–6.07 倍，输出吞吐为 2.19–4.84 倍，25 项的吞吐、TTFT 和 TPOT 数值均达线。上游估算 KV 容量为 2,155,929 token，实际 G4 的等容量对测采用 libstrix。

对 libstrix 的 25 项中，有 4 项同时通过吞吐、TTFT 和 TPOT 数值线，分别为 8K 冷 prefill 的 C1、C4、C8，以及 8192/256 C16。采样中有 18 项观测到基准服务以外的 KFD 内存分配。系统 GTT 峰值为 75.81 GiB，GPU 温度峰值为 96°C。原始数据见 `matrix/amd-capacity-acceptance-nospec/`、`amd-capacity-acceptance-nospec-sensors.jsonl` 和 `amd-capacity-acceptance-nospec-contention.json`。

| 无投机场景 | RSInfer tok/s | libstrix tok/s | TTFT p95 比值 | TPOT p95 比值 |
| --- | ---: | ---: | ---: | ---: |
| 512/256 C1 输出 | 32.70 | 40.07 | 1.17× | 1.07× |
| 512/256 C16 输出 | 145.23 | 172.65 | 1.25× | 1.20× |
| 8192/1 C1 输入 | 2,796.75 | 2,128.94 | 0.76× | — |
| 8192/256 C16 输出 | 52.37 | 50.82 | 0.91× | 1.03× |
| 32768/1 C4 输入 | 2,385.25 | 2,648.43 | 1.17× | — |
| 32768/256 C4 输出 | 16.03 | 16.49 | 1.03× | 1.58× |

MTP=2 的 25 项也均成功返回约定 token 数，五档 verify、draft 图和 greedy verify 已核实。与 libstrix MTP=2 相比，有 4 项同时通过吞吐和延迟数值线，分别是 32K 冷 prefill 的 C1、C4，8192/256 C16，以及 32768/256 C1。20 项采样中观测到基准服务以外的 KFD 内存分配。系统 GTT 峰值为 78.73 GiB，GPU 温度峰值为 97°C。原始数据见 `matrix/amd-capacity-acceptance-mtp2/`、`amd-capacity-acceptance-mtp2-plan.log` 和 `amd-capacity-acceptance-mtp2-contention.json`。

| MTP=2 场景 | RSInfer tok/s | libstrix tok/s | TTFT p95 比值 | TPOT p95 比值 |
| --- | ---: | ---: | ---: | ---: |
| 512/256 C1 输出 | 47.48 | 51.24 | 0.76× | 1.19× |
| 512/256 C4 输出 | 98.21 | 104.60 | 1.14× | 1.22× |
| 512/256 C16 输出 | 162.07 | 168.68 | 0.89× | 0.97× |
| 8192/256 C16 输出 | 57.00 | 51.27 | 0.80× | 1.02× |
| 32768/1 C4 输入 | 2,470.38 | 2,391.31 | 1.01× | — |
| 32768/256 C1 输出 | 13.08 | 11.74 | 0.80× | 0.71× |
| 32768/256 C4 输出 | 16.55 | 16.21 | 0.90× | 1.24× |

两套对测各完成 25 项，G4 整体仍有差距。短输入 prefill 与请求级尾延迟是主要差距，32K 四并发的输出吞吐达到数值线，逐 token 延迟仍高。逐场景结果见 `amd-capacity-acceptance-{nospec,mtp2}-vs-strix.md`，无投机上游对照见 `amd-capacity-acceptance-nospec-vs-upstream.md`。

同配置补测了 MTP=2 的两项短解码，两组采样均未观测到其他 KFD 分配达到 64 MiB。2048/256 C1 为 42.81 tok/s，对照为 51.24 tok/s，首轮矩阵为 34.37 tok/s。512/256 C16 为 183.81 tok/s，对照为 168.68 tok/s，TTFT p50 约为对照的 1.06 倍。补测原始数据见 `matrix/amd-capacity-repeat-mtp2/` 和 `amd-capacity-repeat-mtp2-contention.json`。

### 上游参考的重复漂移

固定上游 digest、FP8 KV、33792/16/2048 并关闭前缀缓存。对同一组 45 个前缀，第二轮串行有 45/45 条下一 token 与第一轮一致，16 并发混合请求有 43/45 条一致。混合组的分歧发生在 514 和 512 个 token 的两个前缀。514-token 前缀的冒号候选在串行组落后 0.5 logit，混合组领先 0.125。512-token 前缀中，候选对的分差从 0.1875 反向变为 0.125。最终复拍以第一轮串行为基准，按同一前缀的同一对 token 比较分数差，并检查替代候选是否在参考复测中成为首选。原始记录见 `upstream-fp8-repeat-reference-drift.json`。

最终无投机与 MTP=2 配置各覆盖 45 条固定前缀，各有 44 条与参考串行首选完全相同。两组唯一的替代首选都出现在同一个 512-token 前缀，候选领先 0.125 logit，与上游混合并发复测的候选及分差一致。两组的这一差异均落在冻结的候选对漂移界内。原始比较和逐候选评分见 `amd-capacity-parity-{nospec,mtp2}-parity-report.json`、`amd-capacity-parity-{nospec,mtp2}-grade.json`。

在独立的 MTP=2 诊断请求中，512/256 C1 的 424 个验证步里，推进 1、2、3 枚 token 的次数分别为 84、72、268，平均推进 2.434 枚。C4 的 1,713 个验证步平均推进 2.407 枚。两组草稿接受率分别为 71.7% 和 70.3%。诊断探针已经撤回，前缀缓存和五档 verify、draft 图已恢复。原始数据见 `amd-capacity-parity-mtp2-i512-o256-c{1,4}-hist.log` 及 `amd-capacity-parity-mtp2-rollback-plan.log`。

最终 MTP=2 配置复验逐出时将 KV 页数设为 2800。两条共享 8193 个 token 的提示均从位置 8192 续算，施加 28 条独立的 8K 请求后，第一条重试回到位置 0，第二条复用重新建立的 8192 检查点。第一条的第 8 个输出 token 在两轮生成中出现分歧，第二条的 16 个输出 token 相同。将分歧前的实际历史固定为 8207 个 token 后，缓存命中和关闭缓存的下一 token、前八名及分数逐值相同。探针撤回后核实了前缀缓存和五档 verify、draft 图。原始数据见 `amd-final-prefix-mtp2-{requests,positions}.log`、`amd-final-prefix-margin-{hit,cold}-topk.json` 和 `amd-final-prefix-margin-rollback-plan.log`。

### XDNA 与 GPU prefill 预算复测

本机内核 `7.0.0-48-generic` 的 `/dev/accel/accel0` 可在 libstrix 镜像内打开。自动配置启动日志选择了 `banks3`，使用约 2.24 GiB pinned 内存。两组均用同一镜像、官方 FP8、MTP=2、主机 PLE、FP8 KV，33792 上下文、4 序列和 4096 prefill token budget，只切换 libstrix 的 NPU 开关。以下为 C1 冷 prefill 的中位数。

| 输入 | 启用 NPU，tok/s | 关闭 NPU，tok/s |
| --- | ---: | ---: |
| 512 | 2,152.11 | 2,172.64 |
| 2,048 | 3,323.70 | 3,237.68 |
| 8,192 | 3,195.81 | 3,169.42 |
| 32,768 | 2,904.02 | 2,895.64 |

8K 和 32K 的同预算结果相差约 0.8% 和 0.3%。GPU-only 组把预算从主矩阵的 2048 提到 4096 后，8K C1 从 2,697.19 增到 3,169.42 tok/s，32K C1 从 2,478.37 增到 2,895.64 tok/s。主矩阵保留 2048 同口径对照，可复现的 4096 配方另作端到端目标。原始数据见 `matrix/strix-npu-screen/`、`matrix/strix-npu-screen-gpu-control/` 和两次容器日志。

RSInfer 在主矩阵配置上单独把 prefill 预算提高到 4096。512、2K、8K、32K 的 MTP=2 单请求冷 prefill 分别为 1,692.16、2,849.63、3,010.97、2,695.29 tok/s。8K、32K 为 libstrix 同预算 GPU-only 吞吐的 95% 和 93%。该筛查覆盖四条单请求负载，16 路完整矩阵仍用 2048 预算。原始数据见 `matrix/amd-capacity-budget4096-mtp2/` 和 `amd-capacity-budget4096-mtp2-vs-strix.md`。

### 小批量解码的跨层 HC 融合

同一引擎、同一 3 GiB W8 配额内，先运行原路径，再热切换到跨层 HC W8 融合，最后切回原路径。512/256 MTP=2 C1 的输出吞吐为 47.34、50.75、47.31 tok/s。候选 512/256 C4 和 8192/256 C1 为 102.15、34.57 tok/s，对照为 94.04、32.51 tok/s。候选的 C1 吞吐接近 libstrix，部分 TTFT 和 TPOT 仍有差距。每次切换均确认五档必需 verify 和 draft 图。原始数据见 `matrix/amd-hc-decode-mtp2-{control,candidate,control-replay}/` 和 `amd-hc-decode-mtp2-pair.log`。

合入默认关闭的启动选项后，从干净工作区冷启动的 MTP=2 配方复现了 512/256 C1 的 50.75 tok/s，8192/256 C1 为 34.64 tok/s，均录制五档 verify 和 draft 图。关闭新选项时，2 GiB 和 3 GiB 的投影副本声明均与主矩阵版本逐项一致。最终 Pyright 无错误，610 项框架测试和 10 套包测试通过。GPU 冷启动与首轮全量测试并行时有一项 TCP 测试超时，单项及全量复跑均通过。原始记录见 `matrix/amd-hc-final-mtp2/` 和 `amd-hc-final-verification.log`。

ROCm Triton 的 GDN 解码、卷积及状态追踪裁自 SGLang `e838360`，保留上游许可证和来源。FP8 MoE、部分注意力及 GDN prefill 调用 libstrix `v0.3.4`。 [SGLang 许可证](https://github.com/sgl-project/sglang/blob/main/LICENSE) · [Flash Linear Attention 许可证](https://github.com/fla-org/flash-linear-attention/blob/e093346fe41fc498fbbbb8480f48023f98af151e/LICENSE) · [libstrix](https://github.com/asf0/libstrix/tree/v0.3.4)

## 4K 冒烟启动

从干净工作区按本节的 4K、4 序列、256 token budget 配方冷启动，无投机和 MTP=2 均完成四条串行、四条并发请求，各返回 16 个 token。两次均核实 BF16 KV、必需图 `[1, 2, 4]` 与空 `reason`，MTP=2 的 verify 和 draft 图均启用。四条串行请求中，MTP=2 与无投机有三条文本完全一致，中文提示首次分歧是第 12 个输出 token 的句号与逗号。英中文提示在不同并发形状下也有分歧，需结合固定前缀候选分数判断 G3。原始数据见 `amd-manual-bf16-smoke.log`、`amd-manual-bf16-*-plan.log` 和 `amd-manual-bf16-*-requests.json`。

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

## 32K 主矩阵启动脚本

在宿主机的仓库根目录运行。`QWEN4_FP8_DIR` 是官方 checkpoint 的宿主机绝对路径，容器内只读挂载为 `/model`。通用包注册表默认使用本机 `.runs/amd-qwen4/packages/packages`，也可通过 `RSINFER_PACKAGE_REGISTRY` 指定文首快照的 `packages/` 目录。端口默认绑定宿主机回环地址 `127.0.0.1:18156`。

| 脚本参数 | 用途 | KV 页 | Prefill token budget | W8 副本上限 | 跨层 HC |
| --- | --- | ---: | ---: | ---: | --- |
| `nospec` | 无投机主矩阵 | 20,992 | 2,048 | 2 GiB | 关 |
| `mtp2` | MTP=2 主矩阵 | 14,572 | 2,048 | 2 GiB | 关 |
| `mtp2-hc` | 小批量 HC 冷启动复验 | 14,572 | 2,048 | 3 GiB | 开 |
| `mtp2-prefill4096` | 512、2K、8K、32K 单请求冷 prefill 复测 | 14,572 | 4,096 | 2 GiB | 关 |

各档均用 FP8 KV、BF16 索引、主机 PLE、BF16 转置副本和重叠调度。33,792 总上下文为 32,768 输入和 256 输出留有余量。每页 64 token，无投机和 MTP=2 分别与 libstrix 的 1,343,523 和 932,659 个估算 KV token 对齐到一页内。早期 QSA 和 HC 算子筛查另用 2,800 页、`--mem-fraction 0.78`、3 GiB W8 配额。

将下面代码保存为 `start-qwen4-amd.sh`，用 `QWEN4_FP8_DIR=/绝对路径 bash start-qwen4-amd.sh mtp2` 启动。每次创建独立的装包工作区和运行目录。脚本退出成功时，HTTP 已就绪且五档图已核实。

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
hc=false
spec=(--speculative-algorithm NEXTN --speculative-num-steps 2 --speculative-num-draft-tokens 3)
case "$profile" in
  nospec) pages=20992; spec=() ;;
  mtp2) ;;
  mtp2-hc) w8_bytes=3221225472; hc=true ;;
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
  --set "model.qwen4_dense_w8_bytes=$w8_bytes" --set "model.qwen4_decode_hc_w8=$hc" \
  --cuda-graph required --graph-buckets 1 2 4 8 16 --graph-memory-bytes 2147483648 \
  "${spec[@]}"

api="http://127.0.0.1:$port"
ready=false
for ((attempt=0; attempt<180; attempt++)); do
  [[ $(docker inspect --format '{{.State.Running}}' "$container") == true ]] || break
  if curl -fsS --max-time 3 "$api/v1/models" >/dev/null 2>&1; then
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

启动日志用 `docker logs <Container>` 查看。每档压测完成后保存容器日志和对应工作区的 `rsinfer.lock.toml`，再用 `docker stop --time 60 <Container>` 停服务。RSInfer、libstrix 和上游 vLLM 依次独占同一台 495 运行，避免两组服务同时占用 GPU。昨晚本机的两个对照启动入口是 `bash .runs/amd-qwen4/bench_engine.sh strix-matrix-mtp2 --start-only` 和 `bash .runs/amd-qwen4/bench_engine.sh upstream-matrix --start-only`。libstrix 无投机使用 `strix-matrix`。这三个入口已固定镜像及配置，libstrix 走主机 PLE、FP8 KV 和 GPU-only，分别使用宿主端口 `18155` 和 `18154`，对照服务的模型名均为 `qwen4`。

## 压测方法与原始结果

25 项按冻结 manifest 的顺序执行。512、2K、8K 的冷 prefill 测 C1、C4、C8，32K 测 C1、C4，共 11 项，每请求生成 1 token。512、2K、8K 的解码测 C1、C4、C8、C16，32K 测 C1、C4，共 14 项，每请求生成 256 token。每场景先按同样并发预热一轮，然后用独立提示计时三轮。压测客户端使用流式 `/v1/completions`、`temperature=0`、`seed=0`、`ignore_eos=true`，根据服务端 `usage` 核对实际输入和输出 token 数。计时轮次逐个执行，每轮内并发发出请求。

单场景命令可用于先复测 512/256、C1。检查 8K/256、C16 时，使用 `i8192-o256-c16.json`，并将 `--input-tokens` 和 `--concurrency` 分别设为 `8192` 和 `16`。

```bash
bench=.runs/amd-qwen4
python3 deploy/packages/qwen4/benchmark.py --url http://127.0.0.1:18156 \
  --model Qwen4-35B-A3B-FP8 --prompts "$bench/acceptance/i512-o256-c1.json" \
  --input-tokens 512 --output-tokens 256 --concurrency 1 \
  --warmup-rounds 1 --rounds 3 --timeout 900
```

将下面代码保存为 `bench-qwen4-matrix.py`。运行 `python3 bench-qwen4-matrix.py http://127.0.0.1:18156 Qwen4-35B-A3B-FP8 .runs/amd-qwen4/matrix/repro-mtp2` 可重放完整矩阵。可在末尾追加场景 ID，仅复测指定负载。小批量 HC 用 `i512-o256-c1 i512-o256-c4 i8192-o256-c1`，4,096 预算用 `i512-o1-c1 i2048-o1-c1 i8192-o1-c1 i32768-o1-c1`。对照组只需换 URL、模型名和独立的结果目录。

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

冻结语料在本机 `.runs/amd-qwen4/acceptance/`，随工作区保留。新机器复测时复制目录或把 `QWEN4_CORPUS_DIR` 指向同一份语料。每场景 JSON 保存三轮吞吐和逐请求 TTFT、TPOT。用 `median_prompt_tokens_per_second` 比较冷 prefill，用 `median_output_tokens_per_second` 比较解码，延迟看 `ttft_seconds` 和 `tpot_seconds` 的 p50/p95。端到端吞吐用整轮实际 token 数除以该轮墙钟时间。原始夜间数据在 `matrix/amd-capacity-acceptance-{nospec,mtp2}/`、`matrix/amd-hc-final-mtp2/` 和 `matrix/amd-capacity-budget4096-mtp2/`。对照汇总保存在 `amd-capacity-acceptance-{nospec,mtp2}-vs-strix.md` 和 `amd-capacity-acceptance-nospec-vs-upstream.md`，门槛为吞吐至少达到对照的 97%，TTFT、TPOT 的 p50/p95 至多为对照的 1.05 倍。
