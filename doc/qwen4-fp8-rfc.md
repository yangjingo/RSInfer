# RFC: Qwen4-35B-A3B-FP8 原生移植到 RSInfer（2026-12-15）

状态：**S1 主体完成、S3 精度对齐进行中（2026-12-27）**。本 RFC 是 `port-model-to-rsinfer` skill 的
**G0 交付物**（组件映射表 + 参照环境锁定）。§8 的六项决策已由负责人拍板，见该节。
**最新进展与已验证结果见 §9。**

分支：`feat/nvidia-5090-qwen4-fp8`（已 rebase 到最新 `master`）。
硬件：4×RTX 5090（sm_120，32 GiB/卡）。
关联文档：[`doc/qwen4-fp8-goal.md`](qwen4-fp8-goal.md)、[`doc/qwen4-fp8-bringup.md`](qwen4-fp8-bringup.md)（均早于本 RFC，部分结论已被本 RFC 修正）。

---

## 1. 背景与目标

在 RTX 5090 上用 RSInfer 原生部署 `Qwen/Qwen4-35B-A3B-FP8`（40 层混合 GDN+QSA MoE，FP8 权重），
最终在真实语料上**追平 vLLM 基线**（同 GPU、同配置，Prefill/Decode ≥ 97%）。之后再交接给 RSI
做超越基线的优化。

### 非目标（本 RFC 范围外）

- 超越 vLLM 基线的自定义优化（skill 铁律 4）。
- 在裸核 `engine/` 里硬编码任何 Qwen4 专属逻辑（skill 铁律 5）。

> **范围更新（2026-12-16）**：视觉塔（`model.visual.*`，27 层 ViT，333 个 tensor，
> `language_model_only: false`）**进范围**，不再跳过。文本塔仍需先跑通，VIT 随后接。

---

## 2. 参照环境锁定（G0 第一项）

| 项 | vLLM 基线（正在跑） | RSInfer 侧 | 一致性 |
|---|---|---|---|
| 镜像 | `vllm/vllm-openai:qwen4`（`35f69816aef3`） | `rsinfer-5090:v0.34.0`（基于 `vllm/vllm-openai:v0.34.0`） | ⚠️ **不一致，见 §2.1** |
| vLLM 版本 | `0.1.dev26393+gf247de72b` | 不依赖 vLLM 运行时 | — |
| Python | 3.14 | 3.12.3 | ⚠️ 不同 |
| torch / CUDA | 2.14.0+**cu132** | 2.14.0+**cu130** | ⚠️ **build 不同** |
| triton | 3.8.0 | 3.8.0 | ✅ |
| flashinfer | **0.7.6** | **0.7.3** | ⚠️ **不同** |
| GPU | 5090 ×4（TP=4） | 5090 ×4 | ✅ |
| 权重 | `…/Qwen/Qwen4-35B-A3B-FP8` | 同 | ✅ |
| 上游源码 | `vllm/models/qwen4_exp/`，`qwen4` 镜像含 49 个 `.py` | — | 见 §2.1 |

### 2.1 已定的决策与遗留差异

**决策（2026-12-16）：参照真源 = 正在跑的 `qwen4` 镜像**（vLLM `0.1.dev26393+gf247de72b`，
`qwen4_exp/` 49 个 `.py`），不是 v0.34.0 的 42 个。已冻结存档：

- 目录：`RSInfer-NV/tmp/rsinfer-qwen4-ref/`（工作产物，git 忽略；见其中 `REFERENCE.md`）
- 内容：`qwen4_exp/`（49 文件）+ parser / reasoning / tool / renderer
- 镜像 digest：`sha256:35f69816aef3…` / `@sha256:63a160daa7b2…`

**遗留差异（Stage 3 精度对齐前必须处理）**：

| 项 | 基线 `qwen4` | 我们的 v0.34.0 | 影响 |
|---|---|---|---|
| torch CUDA build | cu132 | cu130 | kernel 编译/数值可能不同 |
| flashinfer | 0.7.6 | 0.7.3 | attention kernel 行为可能不同 |
| Python | 3.14 | 3.12 | 不直接改数值，排除问题时优先查 |

→ **行动项**：G3 之前，要么把 RSInfer 容器升到与基线一致的 torch/flashinfer，要么在对照
结论里显式承认这三处差异并单独验证。skill 要求"运行库版本一致"。

---

## 3. 模型结构盘点（G0 第二项）

### 3.1 几何（来自官方 `config.json`）

| 项 | 值 |
|---|---|
| 层数 / 全注意力周期 | 40 层，每 4 层 1 个 `full_attention`，其余 `linear_attention`（GDN） |
| hidden | 2048 |
| QSA 全注意力 | heads 16，kv_heads 2，head_dim 256，`partial_rotary_factor` 0.25，mrope_section `[11,11,10]`，theta 1e7 |
| GDN（linear_attention） | k_heads 16，v_heads 32，k_dim 128，v_dim 128，conv_kernel 4，`mamba_ssm_dtype=float32` |
| QSA Indexer | n_heads 4，kv_heads 1，head_dim 128，compress_ratio 4，budget 2048 |
| MoE | 256 专家，top-8，`moe_intermediate_size` 512，共享专家 512，`shared_expert_gate` |
| HyperConnection（HC） | count 4，lowrank 256，每层 attn 与 mlp 各一组（mix/inject + norm） |
| PLE（Per-Layer Embedding） | 仅 `ple_layer_ids=[2]`（1-based → zero-based 1），embed_dim 2048，ngram_size 3，split_ngram_parts 128，heads_per_ngram 8 |
| MTP | 1 层 `full_attention`，`hybrid: true`，专用 `fc_embedding`/`fc_hidden` |
| vocab | 248320 |
| 量化 | `fp8`，块 128×128，`activation_scheme=dynamic`，`modules_to_not_convert` 列了一批层 0/1 的 MLP/attn 投影 |

### 3.2 权重（来自 `model.safetensors.index.json`）

- **64361 个 tensor**，33 个分片，约 56 GiB。
- 关键张量族：`language_model.layers.N.{linear_attn, self_attn(+indexer), mlp(+experts/shared), *_hyper_connection}`、
  `ple.*`（含 128 个 `ngram_embedding.shard_*`）、`hyper_connection_mixer.*`、`mtp.*`、`lm_head`、
  `model.visual.*`（跳过）。
- FP8 权重带 `weight_scale_inv`（块级），`modules_to_not_convert` 里的张量是 BF16。

---

## 4. 组件映射表（G0 核心交付物）

对齐 skill 的 `01-four-layer-architecture` / `02-upstream-extraction-and-reuse`。范本：`qwen38`（共享层）、
`ds1017`（专属复合层）。

| # | 组件 | RSInfer 方案 | 上游来源 | 劳动量 |
|---|---|---|---|---|
| 1 | GDN（30 层线性注意力） | **复用** `layers.gdn` + `state.gdn_slots`（形状对齐后） | vLLM `qwen4_exp/*/model.py` 的 linear_attn | 中（形状核对） |
| 2 | QSA 稀疏注意力 | **新增** `layers.qwen4` + indexer state | vLLM `nvidia/qsa.py`、`qsa_indexer.py`、`qsa_hisparse.py` | **大** |
| 3 | QSA Indexer（压缩 KV + 选块） | **新增** `qwen4.qsa_*` definitions + page 映射 | vLLM `nvidia/qsa_indexer.py`、`common/qsa_indexer.py` | **大** |
| 4 | HyperConnection（mix/inject） | **新增** `qwen4.hc_mix@1` / `hc_inject@1` | vLLM `nvidia/hyperconnection.py`、`common/hyperconnection.py`、`ops/cute_dsl/hc_*` | 中 |
| 5 | PLE（ngram embedding + conv） | **新增** `layers.qwen4` 子路径 + 独立 PLE state + `FetchBackend` | vLLM `nvidia/ngram_embedding.py`、`nvidia/host_staged_embedding.py`、`common/ple.py`、`nvidia/ple_layer.py` | **大** |
| 6 | MoE（256 专家 top-8 + 共享） | **新增** `qwen4.moe_*` definitions（可参考 `kernels-ds1017` 的 EP 结构） | vLLM `nvidia/mega_moe.py`、`low_latency_gemm.py` | **大** |
| 7 | FP8 块量化 linear | **新增** `qwen4.fp8_*`（参照已有） + 生产走 cuBLAS/FlashInfer FP8 | vLLM FP8 路径 | 中 |
| 8 | MTP（1 层） | **SpecPlugin** + `CommitBackend` | vLLM `nvidia/mtp.py` | 中 |
| 9 | RoPE（mrope partial 0.25） | 复用/扩展 `layers.rope`（mrope 交错） | — | 小 |
| 10 | RMSNorm / 激活 / 采样 / embedding | **复用** `layers.norm` / `layers.activation` / `layers.sampler` / `layers.embedding` | — | 小 |
| 11 | 权重加载（FP8 块 scale） | **新增** `SelectiveWeightLoader` 支持 | — | 中 |
| 12 | 视觉塔 | **跳过**（非目标） | — | — |

### 4.1 已有可复用资产（本分支已存在）

`deploy/packages/kernels-qwen4`：11 个 **CPU 参照** definition（纯 PyTorch，非生产 kernel）：
`fp8_dynamic_linear`、`fp8_weight_linear`、`qsa_index_score`、`qsa_select`、`qsa_expand`、
`sparse_gqa`、`hc_mix`、`hc_inject`、`ngram_hash`、`ple_gate`、`ple_conv`。
→ 作为**单测对拍基准**保留；**绝不能进生产路径**（skill 铁律 1）。

`deploy/packages/qwen4/units/models/qwen4_config.py`：config 解析 + 状态几何（已通过 8 项测试）。
→ 作为 `models.qwen4` 的 config 基础。

---

## 5. 四层包设计（Stage 1 目标形态）

```
deploy/packages/qwen4/                     # 模型包
  package.toml                             # [provides] model@1, model.qwen4@1
  recipe.py                                # NAME/SERVED_NAME/PAGE_SIZE/matches/WORKER_ONLY/config/checkpoint
  units/models/qwen4/{unit.toml,unit.py,config.py}
  units/layers/qwen4/{unit.toml,unit.py}   # QSA+PLE+HC 组合层
  tests/                                   # CPU 单测
deploy/packages/kernels-qwen4/             # 参照算子包（已存在）
deploy/packages/kernels-qwen4-gpu/         # 生产 GPU 算子（Stage 2 新建）
```

**四层边界**（不可违反）：
- `models.qwen4`：薄装配 + 权重声明，复用 `layers.embedding`/`state.*`，不写算子。
- `layers.qwen4`：一次性 batched `prepare()`，经 `layers.solutions.Kernels` 解析全部 definition。
- `kernels.catalog@1`：definition 注册与按 shape/平台选 solution。
- `kernels.qwen4_*`：纯 PyTorch 参照（CPU 测）+ 搬运的 GPU 生产算子（Stage 2）。

### 5.1 状态模型（StateDecl）

| 状态 | kind | 说明 |
|---|---|---|
| `kv.paged` | paged | QSA 全注意力 KV（10 层） |
| `gdn.slots` | slot | GDN 卷积 + 时序状态（30 层） |
| `qsa.index` | slot | 压缩 indexer KV（页与逻辑 token 边界对齐） |
| `qsa.pending` | slot | pending raw key ring（尾块） |
| `ple.slots` | slot | PLE 历史（ngram_size-1 token）+ short-conv 历史 |

> 混合 slot 模型**必须配足状态槽**，否则并发归零，前缀缓存会失效（skill G3 提醒）。

---

## 6. 里程碑与门禁（对应 skill 六阶段）

> **G0 已关闭（2026-12-16）**。当前状态：**S1 主体完成、S3 进行中**（详见 §9）。

### 6.1 阶段总览

| 阶段 | 名称 | 交付 | 门禁 | 状态 |
|---|---|---|---|---|
| **S0** | 摸底与参照环境锁定 | 组件映射表 + 参照冻结 + 基线性能 | ✅ **已完成** | ✅ |
| **S1** | 四层包骨架 + 批处理 + 纯 PyTorch 参照（CPU 可测） | 包边界、config、随机 checkpoint、`model@1` | `pkg verify`；`core.plan` 无黑盒 | 🟡 主体完成（缺 PLE） |
| **S2** | 独立搬运上游 GPU 生产算子 | `kernels.qwen4_*` GPU 实现（零 `import vllm`） | 独立环境编译/加载/前向；verify 零错误 | ❌ 未开始 |
| **S3** | 最小层集起跑 → 热扩全层 → 真实权重精度对齐 | 4 层→40 层，logits/top-1 对齐 | 短/长输入一致；prefix cache 开关等价 | 🟡 进行中（真权重能跑，logits 未对齐） |
| **S4** | 冻结基线 + 剖析驱动性能追平（**含 MTP**） | Prefill/Decode ≥ 基线 97% | 真实语料，Graph required | ❌ 未开始 |
| **S5** | 全量回归、打包导出、坑点归档、RSI 交接 | 干净工作区 verify + 交接文档 | 独立冷启动复验通过 | ❌ 未开始 |

### 6.2 逐阶段详细计划

#### S0 — 摸底与参照环境锁定 ✅ 已完成（2026-12-16）

交付：
- 组件映射表（§4，12 类组件）——本文档。
- 参照真源冻结：`RSInfer-NV/tmp/rsinfer-qwen4-ref/`（`qwen4_exp/` 49 文件 + parser + `REFERENCE.md`）。
- **基线性能冻结**：`RSInfer-NV/tmp/qwen4-baseline/`（`loadgen.py` + 6 个 JSON + `BASELINE.md`）。
  vLLM Qwen4 TP=4：c=1 → 342.7 tok/s；c=32 → 1303 tok/s（开 MTP）。
- 六项决策（§8）。

门禁：已关闭。

#### S1 — 四层包骨架 + 批处理层 + 纯 PyTorch 参照（CPU 可测）

工作项：
1. `deploy/packages/qwen4/package.toml`：`[provides] model@1, model.qwen4@1`；`[requires]`
   状态/层包；`[recommends]` GPU 算子包；`[entry].recipe`；`[verify].pytest`。
2. `recipe.py`：`NAME`/`SERVED_NAME`/`PAGE_SIZE`/`matches`（`qwen4_moe` / `Qwen4MoeForConditionalGeneration`）/
   `WORKER_ONLY`/`add_arguments`/`config`/`checkpoint`（随机权重）。
3. `units/models/qwen4/`：薄装配 + 权重声明（FP8 块 scale）+ `model@1`；复用
   `layers.embedding` / `layers.sampler` / `state.*`。
4. `units/layers/qwen4/`：QSA + PLE + HC 组合层，一次性 batched `prepare()`，经
   `layers.solutions.Kernels` 解析全部 definition。
5. `StateDecl`：`kv.paged` / `gdn.slots` / `qsa.index` / `qsa.pending` / `ple.slots`（§5.1）。
6. 纯 PyTorch 参照复用到 `kernels-qwen4`（已有 11 个 definition）。
7. CPU 单测：多行并发、分块 prefill、0 行中间 chunk、前缀缓存恢复。

门禁 G1：
- `./deploy/bin/rsinfer pkg install ./deploy/packages/qwen4 -w ./ws --mode copy` +
  `pkg verify -w ./ws --pyright --pytest` 通过 Gate 0–3。
- worker 日志 `core.plan: {json}` 逐 phase（prefill/decode/graph）列出真实 definition，**无黑盒**。
- 小配置 CPU 单测通过。
- **首个可见成果**：`serve --dummy --layers 4` 让引擎加载 Qwen4 结构并起来。

#### S2 — 独立搬运上游 GPU 生产算子

按 §4 映射表，逐类搬运（真源 = `rsinfer-qwen4-ref/qwen4_exp/`）：
- QSA 稀疏注意力（`nvidia/qsa.py` 1162 行 + `qsa_hisparse.py` 307 行）
- QSA Indexer（`nvidia/qsa_indexer.py` 444 行 + `common/qsa_indexer.py` 954 行）
- PLE（`nvidia/ngram_embedding.py` 936 行 + `host_staged_embedding.py`）
- MoE（`nvidia/mega_moe.py` 417 行 + `low_latency_gemm.py` 550 行）
- HC（`*/hyperconnection.py` + `ops/cute_dsl/hc_*`）
- FP8 块 GEMM、GDN（复用 `kernels-triton`/`kernels-flashinfer` 或搬运）

包结构：`kernels-qwen4-gpu`（单元 `kernels.qwen4_gpu`），C++/CUDA 走 `[unit] build` 异步编译。

门禁 G2：
- 在确认无法 `import vllm` / `import sglang` 的独立环境完成编译、加载、前向。
- `pkg verify -w ./ws --pyright --pytest` 零错误。

#### S3 — 最小层集起跑 → 热扩全层 → 真实权重精度对齐

工作项：
1. 截最小异构层集（覆盖 GDN + QSA + PLE 层 + MoE），`serve --layers 4` 冷启动走通。
2. 热扩到 40 层（全模型 56 GiB → 跨卡分片/量化，TP1 先单卡小层集）。
3. 在跑着的引擎上用临时探针二分对拍（`cp -rL ./ws /tmp/qwen4-probe`，`# PROBE` 标记）。
4. 真实权重对齐：对 vLLM 8088 取同 prompt 的 logits/top-1/logprob。
5. 覆盖长输入（触发 QSA 稀疏阈值、PLE 历史、分块）。

门禁 G3：
- 短/长输入 top-1 / logprob 与 vLLM 一致。
- `alloc.radix_cache=true` 多轮前缀命中正确。
- 清理所有临时探针。

#### S4 — 冻结基线 + 剖析驱动性能追平（**含 MTP**）

工作项：
1. 基线已冻结（S0）。**公平对比需补一组"MTP 关闭"的基线**，并单独测 MTP 开启。
2. 确认 CUDA Graph 真开启（`--cuda-graph required`；注意 `plan.graph_memory_bytes` 默认 1 GiB
   在开 MTP 时极易超限静默回退 eager，需调大）。
3. 无探针 `StepStats` 看 `device_ms`/`host_ms`/`idle_before_ms`，分瓶颈。
4. `torch.profiler` 拆 GPU kernel，逐项与 vLLM 源码比对"是否少接了机制"。
5. **MTP**：`SpecPlugin` + `CommitBackend`，对齐 `index_share_for_mtp_iteration`，
   num_speculative_tokens=3。
6. 逐轮热改，任何"更快"的算子都 L2-cold 实测。

门禁 G4：
- 真实语料下 Prefill / Decode **≥ 基线 97%**，分 **MTP 关 / 开**两组。
- 精度对照无退化。

#### S5 — 全量回归、打包导出、坑点归档、RSI 交接

工作项：
1. `pkg export` 导出干净源码包；干净工作区 `pkg verify --pyright --pytest`。
2. 改到裸核仓库的跑 `uv run pyright` + `uv run pytest -n 8`。
3. 热改机制 bug 写进 `doc/framework-bugs/`。
4. 按 `handoff-report-template.md` 写交接文档 + RSI 开发记录。

门禁 G5：独立冷启动复验通过。

### 6.3 依赖关系

```
S0 ✅ → S1 → S2 → S3 → S4 → S5
        └──────┘    │    │
     (S1 骨架可先用    │    └─ S4 的 MTP 依赖 S3 的非投机精度已对齐
      参照算子跑通)    └─ S3 依赖 S2 的生产算子（或先用参照算子验证）

VIT（视觉塔）：文本塔 S3 跑通后并行接入，不阻塞主线。
```

---

## 7. 关键风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| QSA 稀疏注意力语义复杂（选块/页映射/尾块） | 精度难对齐 | 先 BF16 诊断 KV，再 NVFP4/FP8；用已有参照算子对拍 |
| PLE 128 shard + pinned host + 异步预取 | 显存/带宽 | Stage 3 先 pinned host 同步，Stage 4 再加异步 |
| FP8 块 scale 约定（`weight_scale_inv` 布局） | 加载错→数值全错 | G0 冻结真实 tensor，写差分测试 |
| 56 GiB 权重 vs 4×32 GiB | 显存 | 需跨卡分片或 EP；先单卡小层集 |
| 上游两版本差异（§2.1） | 对错基线 | 以 `qwen4` 镜像为准 |
| MoE 路由非确定性 | 对拍假阳 | 固定路由顺序/seed，用真实语料 |
| MTP 图显存超默认 1 GiB 静默回退 eager | 性能假象 | `--cuda-graph required` + 调大 `plan.graph_memory_bytes`；查 `core.plan` 的 `verify`/`draft` |
| 基线开着 MTP，RSInfer 尚未上 | 对比不公平 | S0 已存基线；S4 必补一组"关 MTP"基线 + 单独测"MTP 开" |

---

## 8. 决策（2026-12-16 已拍板）

| # | 问题 | 决策 |
|---|---|---|
| 1 | 参照真源 | **`qwen4` 镜像**（vLLM `0.1.dev26393`，49 文件）。已冻结到 `RSInfer-NV/tmp/rsinfer-qwen4-ref/`（工作产物，git 忽略） |
| 2 | 并行形态 | **先 TP1 单卡对齐精度**；先追平基线，再做后续优化 |
| 3 | KV 量化 | **先 BF16 诊断**（基线用 nvfp4 + FP8 indexer，Stage 4 再切） |
| 4 | MTP | **RSInfer 也要上 MTP**（基线开着 MTP）；S3 先对齐非投机精度，**S4 内必须把 MTP 追平**，与基线同参（`num_speculative_tokens=3`、`index_share_for_mtp_iteration`） |
| 5 | VIT（视觉塔） | **进范围，不跳过**（文本塔先跑通，VIT 随后接） |
| 6 | 交付方式 | 本 PR 只含 G0 产物；**模型包暂不另开 PR**（等 G0 落地后在同一分支继续） |

**G0 关闭**：参照环境已冻结、组件映射表已产出、基线性能已冻结、六项决策已定。下一步进入
**Stage 1**（四层包骨架 + config + 随机 checkpoint + `model@1`）。

---

## 9. 进展与已验证结果（2026-12-27）

### 9.1 阶段状态

| 阶段 | 状态 | 证据 |
|---|---|---|
| **S0** | ✅ 完成 | 参照镜像/环境冻结；vLLM 基线性能（c=1→342.7 tok/s，c=32→1303 tok/s，TP=4，MTP 开） |
| **S1** | 🟡 主体完成，**缺 PLE** | 包骨架 + 声明层 + 15 个测试通过；Gate0/1 干净；`core.plan` 列出真实 definition 无黑盒；`serve --dummy/真权重 --layers 4` 能起 |
| **S2** | ❌ 未开始 | 目前全用参照算子（fallback），无 GPU 生产算子包 |
| **S3** | 🟡 进行中 | 真权重 4 层能加载并产出 logits；**logits 尚未与 HF/vLLM 对齐**（见 §9.4） |
| **S4** | ❌ 未开始 | — |
| **S5** | ❌ 未开始 | — |

### 9.2 已验证通过的产物

**声明层（对真实 checkpoint 逐张量校验）**
- `deploy/packages/qwen4/units/models/qwen4/unit.py` 的 `params()`/`states()`：
  `tests/test_shapes.py` 对官方 `Qwen/Qwen4-35B-A3B-FP8` 的 `model.safetensors.index.json`
  逐张量比对名字与 shape（含 HC 多流宽度、QSA q_proj 输出门、indexer 宽度、PLE 132 张量、
  fp8 expert / weight_scale_inv）。**15 个测试全过**。
- `qwen4_config.py`：接受官方 `full_attention` 与 HF `indexed_attention` 两种 layer 类型名。

**包结构与 Gate**
- `deploy/packages/qwen4/`：`package.toml`、`recipe.py`（`matches`/`config`/`checkpoint`）、
  `units/models/qwen4/`、`units/layers/qwen4/`。
- `pkg install` Gate0/1 **PASS（0 warning）**；`serve --dummy --layers 4` 起引擎。

**真实 QSA 稀疏注意力**
- `units/layers/qwen4/qsa.py`：`select_blocks`（indexer 打分 + 因果稳定 top-k）、
  `blocks_to_positions`（块→token 位置 + 开组 tail）、`sparse_attend`（稀疏 GQA）。
- `tests/test_qsa_align.py` 4 项对拍 `kernels-qwen4` 参照算子（`qsa_index_score+select`、
  `qsa_expand`、`sparse_gqa`、>budget 丢弃块）**全过**。
- `units/layers/qwen4/unit.py` 实现 `Qwen4Layer`（QSA 的 `Backend` 协议 + HC/MoE 算术）；
  QSA 层在 assembly 里挂 `layers.qwen4@1`，GDN 层挂 `layers.gdn@1`。
- 真机（5090）长输入稀疏生效：3200 token → 800 块，`block_topk=512` → PROBE 记 `kept=512`
  （丢弃 288 块）。

**ngram offload**
- `models.qwen4` 的 `start()` 用 `WeightStore.declare(allocate=...)` 把 128 个 PLE ngram shard
  （19 GiB）放 host 内存，并从 `holder.size` 的 GPU 预算中排除（对应 vLLM 的
  `host_staged_embedding.py`）。4 层在单卡 5090 上可起。

**FP8 反量化加载**
- `load_weights` 支持 FP8（`float8_e4m3fn`）权重 + block-128 `weight_scale_inv` 反量化；
  ngram shard 共享 per-tensor `weight_scale`（raw bytes）。真权重 4 层能加载、能起服。

**引擎端到端**
- `--dummy --layers 1`（GDN）与 `--layers 4`（3×GDN + 1×QSA）真机 5090 端到端返回 200
  （dummy 权重输出为乱码，符合预期）。
- 真权重 4 层（FP8 反量化）：能起、`/health` ok、`/v1/completions` 返回 200。

### 9.3 已修真实 bug（累计 19+）

声明层 6：HC `input_mix_weight_down` 宽度 `(hc_rank, hc*hidden)`、QSA `q_proj` 输出门 ×2、
`index_qk_proj` 宽度 `(index_heads+1)*index_dim`、`A_log/dt_bias` dtype bf16、
PLE 张量命名、`ngram_heads_offsets` 长度 `(ngram-1)*ngram_heads`。

manifest 5：`layers.qwen4` 误读 `model.path/hf_config`、缺 `qwen4.{prefill,decode}_backend`
（Kernels 需要）、缺 `state.gdn.slots@1` 到 `requires.services`、`state.qsa.index_dtype` 归属、
recipe 的 `alloc.states` 必须与 model 的 `states()` 一致（recipe 改 import `models.qwen4.unit.states`）。

forward 3：GDN 漏 `rms_gated` + reshape 错、`stores` 要与 `assembly.states` 的 kind 一致、
model `start()` 漏 `store.declare()`、final mixer 前缀（`bind("")` 保留全名）。

其它 5：平台无 `f8` dtype（用 `u8`）、`qsa.index` 声明为 paged 违反"至多一个 paged kind"、
`sparse_attend` 缺 `positions`（未屏蔽非因果）、`hc_combine_mix` 签名、`--layers N` 需裁
`ple_layer_ids`、`indexed_attention` 命名。

### 9.4 当前阻塞：logits 级精度未对齐（S3 门禁未过）

**现象**（tiny2 参照，无 PLE，同权重同输入 `"Hello world"`）：
- HF oracle：top-1 = `189481`（`"ГА"`）
- RSInfer：top-1 = `153864`（`"лик"`）= HF 的 **第 2 名** → 接近但未对齐。
- 真权重 4 层对 `"The capital of France is"`：RSInfer 输出乱码，vLLM 正确 `" Paris..."`。

**逐层探针**（hidden norm）显示**分歧从 layer 0 就开始**（RSInfer 0.43633 vs HF 0.44060）。

**已排除**：RMSNorm（`1+w` + group norm）、MoE 路由（softmax→topk→normalize）、
HC `GatedResidual` mix/combine 公式（HF 是"立即 combine"，与现实现一致）、GDN GVA
`repeat_interleave`、GDN 门控 `g=-A_log.exp()*softplus(a+dt_bias)` / `beta=sigmoid(b)`。

**最大嫌疑（待修）**：HF 的 GDN `RMSNormGated` 用 `ACT2FN[output_gate_type]`，而 Qwen4 的
`output_gate_type = sigmoid`；RSInfer 的 `norm.rms_gated@1` 参照**写死 silu** → GDN 输出偏差。
另需核对权重是 `1+w` 还是 `w`（HF `Qwen4ExpTextRMSNormGated` 的 weight 初始化为 ones 并直接乘）。

**对齐方法（已搭好）**：
- transformer `5.22.2` 的 `Qwen4ExpForCausalLM` 可截断到 N 层（把 `layer_types` 截 prefix，
  `ple_layer_ids` 过滤）→ 作为 HF oracle。
- tiny2 无 PLE 参照 checkpoint（199→189 tensors）与 `hf_text_expect.json` 已生成。
- 逐层 hidden norm 探针已用于 bisect 分歧点（探针已从源码移除）。

### 9.5 下一步（按序）

1. **修 GDN gated-norm 激活**（sigmoid 而非 silu）+ 核对权重 `1+w`/`w` → 重跑 tiny2 逐层 norm。
2. 若仍偏，逐层 bisect 剩余差异（HC mix/combine 数值、GDN conv+delta、QSA rope/indexer）。
3. tiny2 对齐后，对齐真权重 4 层 vs vLLM（8088）logits/top-1。
4. 补 PLE（n-gram hash + 128 分片查表 + short conv + gate），用含 PLE 的 tiny 复验。
5. 扩层数（4→8→…）；40 层单卡放不下（FP8 文本塔 ~31 GiB + KV > 32 GiB），需先做 TP/EP，
   属 S4 前置。
