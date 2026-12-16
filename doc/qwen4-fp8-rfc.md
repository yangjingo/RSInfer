# RFC: Qwen4-35B-A3B-FP8 原生移植到 RSInfer（2026-12-15）

状态：**G0 决策已定（2026-12-16），待进入 Stage 1**。本 RFC 是 `port-model-to-rsinfer` skill 的
**G0 交付物**（组件映射表 + 参照环境锁定）。§8 的四项决策已由负责人拍板，见该节。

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

- 目录：`/mnt2/y00842095/rsinfer-qwen4-ref/`（**仓库外**，不进 git；见其中 `REFERENCE.md`）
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

| 阶段 | 交付 | 门禁 |
|---|---|---|
| **G0**（本 RFC） | 组件映射表 + 参照环境冻结 | 评审通过 |
| **G1** | 四层包骨架 + config + 随机 checkpoint + `model@1` 跑通 | `pkg verify --pyright --pytest`；`core.plan` 列出真实 definition，无黑盒 |
| **G2** | 搬运 GPU 生产算子（零 `import vllm`） | 独立环境编译/加载/前向；verify 零错误 |
| **G3** | 最小层集（4 层）→ 全 40 层；真实权重对齐 logits/top-1 | 短/长输入一致；prefix cache 开关等价 |
| **G4** | 冻结真实语料基线，剖析驱动追平 | Prefill/Decode ≥ 97% |
| **G5** | 全量回归、打包导出、交接 | 干净工作区 verify；交接文档 |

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

---

## 8. 决策（2026-12-16 已拍板）

| # | 问题 | 决策 |
|---|---|---|
| 1 | 参照真源 | **`qwen4` 镜像**（vLLM `0.1.dev26393`，49 文件）。已冻结到 `/mnt2/y00842095/rsinfer-qwen4-ref/` |
| 2 | 并行形态 | **先 TP1 单卡对齐精度**；先追平基线，再做后续优化 |
| 3 | KV 量化 | **先 BF16 诊断**（基线用 nvfp4 + FP8 indexer，Stage 4 再切） |
| 4 | MTP 优先级 | **G4 再加**（先追平非投机基线） |
| 5 | VIT（视觉塔） | **进范围，不跳过**（文本塔先跑通，VIT 随后接） |
| 6 | 交付方式 | 本 PR 只含 G0 产物；**模型包暂不另开 PR**（等 G0 落地后在同一分支继续） |

**G0 关闭**：参照环境已冻结、组件映射表已产出、六项决策已定。下一步进入 **Stage 1**
（四层包骨架 + config + 随机 checkpoint + `model@1`）。
