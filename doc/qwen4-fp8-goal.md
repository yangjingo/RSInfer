# Goal: Qwen4 FP8 原生移植与性能追平（2026-12-11）

分支：gpu-qwen4-fp8。遵循 .claude/skills/port-model-to-rsinfer/SKILL.md。
目标设备 SM100/SM103，TP1，先纯文本 eager 再 Graph/MTP。不得引入 vllm/sglang 运行时依赖，不得更改裸核来绕过模型契约。CPU 先行不代表完整 GPU 验收。

## G0：来源与映射

- 官方配置：https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/config.json
- vLLM Day 0：https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html
- SGLang Day 0：https://github.com/sgl-project/sglang/pull/55182 （本次读取时 head a790f5cd1cd386e7e5297197d3b1366f32b56762，未合入）
- SGLang 默认分支读取的文件 blob（不是同一个冻结运行环境）：qwen4_exp.py 4f245b3a35c676d66370b58710c0828b10d002fe；qsa_indexer.py 8913208b9e3b46f99f1794701db26183d79ca74a；qsa/kernel.py 82c63d495d30bf7b96e9ff73ed559f39c67d1f2f；qsa/sparse_attn.py ec6e4f6c06acdc5904b140cf7a012aa1f93b2b53。
- 真实硬件、镜像、checkpoint revision 和实际基线 commit 仍待冻结。G0 未关闭。

| 模块 | RSInfer 方案 | CPU 工作 | GPU 工作 |
|---|---|---|---|
| GDN | 复用 layers.gdn / state.gdn_slots | 投影布局与状态对拍 | 原生 GDN kernel |
| QSA | 新增 layers.qwen4 / indexer state | 压缩键、选择与物理页映射、尾块 | FP8 indexer / CAKE / PrimTS |
| HC | 独立 qwen4.* definitions | mix/inject 与归一化 | 上游融合 gate/mix |
| PLE | 独立历史状态与 FetchBackend | EOS-aware hash、table scale、short conv | pinned host table、异步预取 |
| MoE | 独立路由和专家 kernel | 真实 FP8 layout、动态量化、共享专家 | FP8 grouped GEMM |
| MTP | SpecPlugin / CommitBackend | accept/reject/state commit | index share、图内 verify |
| 模型 | 独立 models.qwen4 + recipe | 随机 checkpoint、model@1、HTTP | 原生服务 |

## Gates

- [ ] G0 冻结官方权重 index、scale 布局、上游基线 commit 和环境版本。
- [ ] G1 完整四层包与 CPU 原生服务：install/verify，随机权重，真实模型前向，无黑盒/假 logits。
  - [x] 独立 reference kernel package：11 个 definition，纯 PyTorch correctness。
  - [x] 本地 20 个差分/边界测试通过（Python 3.13.5, torch 2.10.0+cpu, pytest 9.0.2）。
  - [x] 第一批 14 项在远端固定 CPU 环境通过： https://github.com/yangjingo/RSInfer/actions/runs/48597258797
  - [x] 动态 activation FP8 和 causal MQA score/topk 追加本地测试（6 项）。
  - [x] 独立 kernel package 在 RSInfer 固定 CPU 环境 install 与 verify --pyright --pytest 通过（CI 48598222760）。注意此项不包括尚未实现的 model package。
  - [ ] 权重 loader、model recipe、layers backend、QSA index/cache、PLE state、完整 GDN/MoE。
  - [ ] 原生 serve、curl、stream、chunked prefill、多请求、取消、prefix-cache、MTP state。
- [ ] G2 迁移生产 kernel；检查真实 kernel 选择、无 sglang/vllm runtime。
- [ ] G3 使用真实 checkpoint 对齐上游 logits/top1/logprob，覆盖长输入与 cache/rollback。
- [ ] G4 同一 GPU 与配置，真实语料 Prefill/Decode 达上游 >=97%；分别测 MTP 关闭/开启，Graph required。
- [ ] G5 独立冷启动复验、热 apply/rollback、完整测试、交接 benchmark 与性能瓶颈。

## 本次可复现检查

```sh
OMP_NUM_THREADS=1 python -m pytest -o addopts='' deploy/packages/kernels-qwen4/tests -q
```

本轮测试只验证 reference ops 的数学/状态语义，不验证 Kernel Catalog 实际加载、完整模型、GPU 性能、上游全层精度。FP8 weight linear 仅反量化参考，不是动态 activation FP8 GEMM；QSA 输入为已选逻辑块，不含 Indexer 投影或 paged cache；PLE conv 只返回 pre-activation 卷积和显式 history。所有 reference solution 标为 capturable=false。不得以该包替代生产 GPU kernel。

## CI

优先运行针对上述独立算子的 CPU 回归，再接入原生 package verify 和 E2E。未通过任何 Gate 不得声明后续 Gate 完成。

2026-12-11：追加动态 FP8 activation quantization（CPU oracle，非原生 GEMM），QSA MQA score/causal block topk，零行 chunk；仍缺真实 checkpoint index/scale tensor 对齐及模型装配。QSA score 依据 SGLang qsa/mqa.py blob 9a92c1bf3a26ff7e12f8cc348868859de155bf43，TopK tie policy 为 reference 自定义稳定顺序。CI 增加独立 kernel package 安装和 verify，结果以对应 GitHub Actions 为准。

常规 PR CI 48597452211 曾因原有 importlib 可空类型及本地包静态路径失败；修复为 Pyright scoped execution environment 与显式 loader guard，不降低严格检查。最终状态以新 CI 为准。

追加 8 项配置与状态几何测试：deploy/packages/qwen4/units/models/qwen4_config.py，支持官方 40 层配置字段及四层异构前缀。明确 PLE layer IDs 1-based 与 QSA 页对齐约束；StateSpec 仍只是布局计划，未注册真实 StateDecl 或 StateStore。CPU 专用 CI 48598459652 已成功，常规 CI 48598474227 的 Pyright 已通过（截至读取时 pytest 仍运行）。
