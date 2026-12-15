# RFC · Ryzen AI Max+ PRO 495 上的 Qwen4 FP8 移植与性能追平

2026-12-15 · 草案 · `feat/amd-mx495-qwen4-fp8`

实现进展、同机测量和手动启动命令见 [AMD 495 实测与验收](evaluations/qwen4-fp8-gfx1151.md)。

在本机 Radeon 8065S（`gfx1151`）上，用现有 ROCm 镜像启动 RSInfer 的移植验证，部署原样的 `Qwen/Qwen4-35B-A3B-FP8`，再用同机、同权重的 vLLM ROCm 实测确定追平目标。首期覆盖单 GPU、TP1、纯文本、最长 32K 输入，先对齐无投机解码，再对齐模型自带的 MTP。输入 checkpoint 和模型权重格式均固定为官方 FP8 发布版，KV 与 index cache 精度随每组对测配置单独记录。视觉、1M 上下文和其他权重量化留给后续 RFC。 [官方 FP8 权重](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)

## 当前机器与镜像

| 项目 | 2026-12-15 本机检查 |
| --- | --- |
| 主机 | Ryzen AI Max+ PRO 495、Radeon 8065S、`gfx1151`、40 CU。Ubuntu 26.04.1，内核 `7.0.0-48-generic`。系统报告约 183.6 GiB 内存，当前容器内 `torch.cuda.mem_get_info()` 报告约 91.8 GiB 设备容量。 |
| 现有 Docker 镜像 | `vllm/vllm-openai-rocm:v0.33.0-rocm72`，本地 `RepoDigest` 为 `sha256:90e3a9edf45ad86adcceef9ea2efe8632954f9eaef8392555fd999f543b00ade`。Python `3.12.15`、torch `2.13.0+git733fca1`、Triton `3.8.0+git669b31ac`、HIP `7.2.53211`、Transformers `5.20.2`、vLLM `0.33.0+rocm72`。 |
| 已验证 | 在该镜像中，PyTorch 识别 `gfx1151`，RSInfer `CudaGraphPlatform` 可以录制、回放并释放一个 GPU 逐元素计算图。RSInfer 的 `HFTokenizer` 可以用随权重附带的 `tokenizer-compat/` 处理普通文本和单轮 chat。 |
| vLLM 启动记录 | 已退出的 `qwen4-35b-a3b-fp8` 容器挂载了本地权重，配置为 eager、2048 上下文、单请求。Transformers 解析 `qwen4_moe` 时失败，日志未到权重加载或 kernel 选择阶段。 |
| RSInfer 起点 | `f9fa945` 已有配置解析、状态布局计划和 11 个 CPU 参照 definition。完整 `model@1`、模型 recipe、状态存储和生产 kernel 尚待实现。 [Qwen4 包现状](../deploy/packages/qwen4/DESIGN.md) |

现有镜像用作第一阶段的 RSInfer 运行环境。使用容器自带的 ROCm Python，`RSINFER_PYTHON` 指向该解释器，安装核心缺少的依赖时保留 torch/Triton 版本。仓库的 `--extra gpu` 绑定 NVIDIA CUDA wheel。服务继续使用 PyTorch 兼容的 `--device cuda` 和 `--cuda-graph` 参数。包管理器在此镜像里把 `(11, 5)` 探测成 `sm115`，已验证可用 `--device cuda --arch gfx1151` 显式覆盖，ROCm 包的兼容性据此声明。 [PyTorch HIP 接口](https://docs.pytorch.org/docs/2.15/notes/hip.html) · [包环境探测实现](../deploy/pkg/env.py)

竞品端单独使用支持 Qwen4 和 `gfx1151` 的 vLLM ROCm 镜像。先复现 Radeon Arena 的 ROCm 10.1 nightly 配方取得上游对照，再跑 `asf0/libstrix` 的 `qwen4-35b-a3b-fp8` 配方取得优化对照。两个镜像都以实际拉取的 digest 固定，记录 vLLM commit、torch、Triton、HIP、Transformers、后端选择与编译参数。若较新运行库也是 RSInfer 生产 kernel 的依赖，用同版本 ROCm 运行库重跑 RSInfer 与对应竞品的测试矩阵。 [Radeon Arena 配方及原始数据](https://github.com/radeon-arena/radeonrun/blob/main/results/strix/qwen4-35b-a3b-fp8-vllm.json) · [libstrix 镜像配方](https://github.com/asf0/libstrix/blob/main/docs/docker.md)

本机首次上游对照按已公布的镜像 digest 和启动参数复现，模型目录设为本地官方 FP8 权重。该命令待 G0 在本机运行。正式验收采用下文约定的文本服务配置和负载。

```bash
baseline_image=vllm/vllm-openai-rocm:nightly-rocm101@sha256:e114ba7582b967a613721e42898697969a44dd0c0ad502a2a9e0b80f8e2e2d26
docker run --rm --device /dev/kfd --device /dev/dri --ipc=host \
  -p 127.0.0.1:8000:8000 -e HIP_VISIBLE_DEVICES=0 -e VLLM_ROCM_USE_AITER=0 \
  --mount "type=bind,src=${QWEN4_FP8_DIR:?set the local checkpoint directory},dst=/model,readonly" \
  "$baseline_image" /model --trust-remote-code --served-model-name qwen4 \
  --max-model-len 32768 --max-num-seqs 32 --gpu-memory-utilization 0.80
```

## 权重与正确性参照

- 本机 checkpoint 挂为只读 `/model`。33 个 Safetensors 分片共 60.17 GB（约 56.0 GiB），index 含 64,361 项。逐分片已核对 header 数据区末尾与文件长度一致。配置、权重 index 和 tokenizer config 的 SHA-256 与 Radeon Arena 所用的官方 HF revision `4d35041fcd017a5608bd83bb65388757919d029c` 一致。G0 归档该 revision、完整分片 SHA-256、实际使用的 tokenizer 与模板哈希及模型挂载标识。 [固定版本的 HF 权重目录](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c)
- 模型有 40 层，每组 3 层 GDN、1 层 QSA，MoE 为 256 专家、每 token 路由 8 个并带共享专家。专家保存原始 `F8_E4M3` 和 128×128 `weight_scale_inv`。实际 checkpoint 的 GDN、HC、共享专家与输出头保留 BF16。PLE n-gram 表的 128 个 FP8 shard 共约 19.1 GiB，独立验证表级 scale、哈希分片布局、EOS 边界和 short-conv 历史。 [官方配置](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/config.json)
- 本机 `config.json` 的 SHA-256 为 `fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f`，`model.safetensors.index.json` 为 `2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28`。用这些指纹复查首次基准测试的输入。
- 服务使用同一版 tokenizer 和已渲染的 prompt 文本，逐条核对实际 token IDs、BOS/EOS 和 reasoning 模板。当前 RSInfer 的 `/v1/completions` 接收文本，定量测量走该入口。用引擎侧探针比对 token IDs，通过后撤掉探针再跑性能。 [RSInfer HTTP 请求定义](../engine/frontend/http/api.py)
- 截取前四层覆盖 PLE、三层 GDN、一层 QSA、HC 和 MoE。用同一 checkpoint、层切分和固定 token 历史对拍，再扩到 40 层及完整输出头。依次比对 tensor 解包、路由输入与 top-k、QSA 选块和物理页、GDN 与 PLE 状态、最终 logits 和 top-1。用参考端自身重复运行确定 BF16/FP8 数值漂移的限值并在对拍前冻结。贪心 token 差异逐一定位，只有近似并列且落在已冻结误差界内的差异可以单独记录。

内存测算起点为当前约 91.8 GiB 设备容量。需要实测 PLE 驻留、模型权重、预打包副本、KV、索引、GDN slot、运行时 scratch 和 graph pool 的独立开销。按 BF16 K/V 粗估，10 个 QSA 层保存每 token 约 20 KiB 的 K/V payload，32K × 8 路约 5 GiB。30 层 GDN 的 FP32 递归状态约 60 MiB/请求。两个估算均未计页对齐、额外状态和投机缓冲。先测竞争配方实际使用的 PLE 放置，随后同机比较需要的 GPU 驻留与 host staged 方案，测完整请求的延迟和内存峰值。

## 组件迁移与优化顺序

沿用 `models.qwen4` → `layers.qwen4` → `kernels.catalog@1` → `kernels.qwen4_rocm`。`models.qwen4` 负责配方、装配和权重声明，`layers.qwen4` 负责一次性批处理 prepare 与 definition 调用，生产 kernel 放独立 ROCm 包。已有 CPU 参照用于对拍。先在冻结的 vLLM 镜像里抓到 prefill、decode、verify 实际分派的调用，再复用通用包或裁剪上游实现。记录 commit 和许可证，RSInfer 的运行时依赖限定在实际使用的底层库。 [模型移植技能](../.claude/skills/port-model-to-rsinfer/SKILL.md)

| 组件 | RSInfer 落点 | `gfx1151` 验证重点 |
| --- | --- | --- |
| FP8 linear、MoE 与输出头 | 用现有参照校验动态量化和 scale。为路由、共享专家、低行数 decode 和高行数 prefill 注册实际可用的 GPU solution。权重加载和预打包走模型包及 kernel 格式层。 | 核对 `F8_E4M3` 与 ROCm 目标格式，按实际 shape 验证底层后端。若基线在 kernel 内读取 FP8 并转换到 BF16/FP16 计算，复用其布局和累加语义。按 profiler 区分专家权重流量、launch 开销和 GEMM 本体。 |
| GDN | 复用 `layers.gdn`、`state.gdn_slots` 与经验证的 Triton/ROCm 通用 kernel。 | 核对融合投影、卷积布局、FP32 递归状态、chunk prefill 与 decode 更新。 |
| QSA indexer 与 sparse attention | `layers.qwen4` 生成 batched 元数据，复用 paged KV store 的布局能力，补齐压缩 index 和 pending tail 所需的 store/definition。 | 对拍 4-token 压缩组、512 个选块及当前尾块。测低于和超过约 2K 稀疏阈值、跨页以及混合长度 batch，核实竞品实际使用的短序列分支。 |
| HyperConnection | 复用 `hc_mix`、`hc_inject` 的参照语义，按 profile 移植 `gfx1151` 可用的融合实现。 | 分开测低行数 launch 与 prefill 带宽，核对残差和归一化边界。 |
| PLE | 只读 table 经 weights store 加载，token/conv 历史由状态池持有，需要预读时走 `FetchBackend`。 | 测 GPU 驻留、共享内存流量及 host gather 同步成本。按请求复制、恢复和前缀命中后对拍历史。 |
| Embedding、RoPE、Norm、采样 | 复用通用层，由模型包补齐 partial mRoPE 等几何适配。 | 核对位置编码、模板 token 和固定 sampling 的端到端一致性。 |
| MTP | 核对现有链式投机是否满足真实模型语义。需要专属状态提交和索引共享时使用 `SpecPlugin` / `CommitBackend`。 | 先关闭 MTP 追平，再对齐两枚 draft token。覆盖 reject、部分 accept、前缀恢复及 verify/draft graph，记录每步实际提交 token 数。 |

性能差距先从无探针的 `StepStats.host_us`、`device_us`、`idle_before_us` 判断，再用 `torch.profiler` 和镜像可用的 ROCm profiler 核对 kernel 与同步时间线。如果 host/idle 高，优先检查图覆盖和调度空隙。如果设备时间高，按 prefill/decode 分别复用最耗时的 MoE、QSA、GDN、HC 或 PLE 路径。用冷 L2 的真实 shape A/B 检查单 kernel 收益，再回到无 profiler 的服务压测确认。libstrix 的 NPU prefill 有单独的可开关路径，只有本机拆分实验显示它对目标 TTFT 有贡献时，才评估对应后端的接入。 [libstrix 性能与 NPU 实验](https://github.com/asf0/libstrix/blob/main/docs/performance.md)

## 性能协议与验收

| 竞品 | 公开参照 | 本机用途 |
| --- | --- | --- |
| vLLM ROCm nightly，官方 FP8 | Strix Halo 上关闭投机，512 输入 / 128 输出，单请求 14.8 tok/s，32 并发总计 78 tok/s，单请求 TTFT 928 ms。 [Radeon Arena 实测](https://radeon-arena.com/blog/model-qwen4-35b-a3b/#measured-results) | 复现一组公开负载，确认镜像与后端可用。使用本机固定语料建立上游对照。 |
| vLLM + libstrix，官方 FP8 | Strix Halo 上单请求关闭投机 50.4 tok/s、MTP=2 时 73.1 tok/s。8 并发总计分别 134.9 和 185.9 tok/s。 [libstrix 实测](https://github.com/asf0/libstrix/blob/main/docs/performance.md#speculative-decoding) | 同机复测后作为优化竞品目标。分别记录 GPU-only 和发布配方（包括实际启用的 NPU 路径）结果，便于归因。 |

上表为公开参照，495 上的验收线以本机实际数据为准。若任一候选镜像在本机因架构、驱动或容量无法运行，记录失败条件并继续验证另一个候选。冻结最终竞品基准前，须确认其实际入选的 kernel、cache 精度、graph 与投机状态，并保留各后端的原始复现日志。

| 工作负载 | 输入／输出与并发 | 指标 |
| --- | --- | --- |
| 冷前缀 prefill | 512、2K、8K、32K 输入，1 输出，并发 1、4、8，32K 先跑 1 和 4 | prompt tok/s、TTFT p50/p95、峰值内存 |
| Decode 与混合负载 | 512、2K、8K 输入，256 输出，并发 1、4、8、16。另测 32K 输入并发 1 和 4 | 单请求 TPOT p50/p95、各并发档总输出 tok/s、TTFT、错误与排队 |
| 前缀与投机复验 | 共享 8K 前缀混合不同后缀，覆盖命中、逐出与恢复。另按相同并发重跑 MTP=2 | 核对实际 cache 命中长度、输出一致性、接受长度和总吞吐 |

语料从开源仓库代码、中英文文档及短问答抽样，固定文本、token IDs、样本顺序和 seed。主测固定 greedy、`ignore_eos=true`、输出长度和思考模板，留出输入与输出的总 context 余量。每个场景固定两边的并发上限、KV/index dtype、前缀缓存、chunk budget、实际状态容量与 PLE 放置。可比档位用同一电源配置，同一时段串行交替运行，warm-up 后至少三轮，报告逐轮原始值与中位数。TTFT 从请求发出到首 token，TPOT 排除首 token，端到端聚合输出吞吐按整组完成的真实输出 tokens 除以墙钟时间。服务端分别记录符合同一口径的 prefill 吞吐以及实际 graph/replay 状态。

G4 先完成同配置 GPU-only 对测，再对齐可在本机复现的最快同权重发布配方。每个约定场景的 prefill 和输出吞吐均达到竞品 **97%**，p50/p95 TTFT 与 TPOT 至多为竞品 **1.05 倍**，同时保有对齐的输出、并发容量及无请求错误。单独记录内存不足、未覆盖的功能和仍有的差距，所有相关档位都保留在验收矩阵中。竞品发布配方如启用了 NPU，保留其端到端 TTFT 目标和 GPU-only 对照，并用分项结果决定 RSInfer 的追平路径。

## 实施里程碑

| 门禁 | 交付与通过条件 |
| --- | --- |
| G0 冻结环境 | 从本机现有镜像的运行时检查起步，锁定权重指纹、可工作的竞品 digest、实际 kernel 路径和两套同机基准配置。先写一份全模型启动与单请求日志，再归档性能矩阵。当前已完成硬件、现有镜像、权重布局和基础运行时核查。 |
| G1 四层骨架 | `qwen4` 模型包、recipe、真实 `model@1` 和状态装配。随机小 checkpoint 通过分块 prefill、多请求、0 行中间 chunk、取消和 prefix 恢复。`pkg verify --pyright --pytest` 在可写的独立工作区通过。 |
| G2 生产算子 | 固定 `gfx1151` 的 ROCm kernel 包。独立运行环境可完成编译、加载和前向，`core.plan` 按阶段显示实际选中的 solution。只使用预测定的底层运行时依赖，CPU 参照继续提供差分对拍。 |
| G3 全权重对拍 | 前四层到 40 层，通过短输入、超过稀疏阈值的长输入及前缀命中恢复的正确性口径，验证原始 FP8 张量和内部 scale 布局。 |
| G4 性能追平 | 按上述协议提交无投机和 MTP=2 两套原始数据、profile 差距解释与通过情况。 |
| G5 交接 | Linux 上从干净工作区重装，复跑 package verify、冷启动及热切换回归，归档命令、镜像、权重指纹与基准 JSON。框架改动如果确有必要，单独说明并按仓库要求验证。 |

小模型可用 eager 验证数值。进入性能测试后，用 `--cuda-graph required` 和覆盖 `--max-rows` 的 `--graph-buckets`，按本机实测设 `--graph-memory-bytes`。每次启动或 `control apply` 后读最后一条 worker `core.plan:`，确认所需 buckets 存在且 `reason` 为空，MTP 再确认 verify/draft。先在独立工作区 dry-run，后 apply，可临时插入逐层探针采样。撤掉探针并切回基线工作区后再跑性能。 [RSInfer 热改开发技能](../.claude/skills/rsinfer/SKILL.md) · [包校验技能](../.claude/skills/rsinfer-packages/SKILL.md)
