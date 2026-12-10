# Qwen4 model package 开发中

本目录尚不能安装。这里仅有共享配置解析与 CPU 参考状态几何，并未提供 model@1、recipe 或 StateStore。

## 已验证的配置关系

- 40 层，3 GDN + 1 QSA 循环；QSA block top-k = 2048/4 = 512。
- PLE layer IDs 为 1-based；配置 [2] 实际在 zero-based layer 1（SGLang qwen4_exp.py blob 4f245b3a）。
- GDN conv channels = 8192，temporal [32,128,128] FP32。
- QSA CPU reference：KV 页与压缩 index 页的逻辑 token 边界对齐。pending raw key ring 与 PLE history 必须由 State Unit 管理，不可存在可热换 Logic Unit 中。
- PLE history：ngram_size-1 个 token；short-conv dilation=ngram_size，历史长度 (kernel_size-1)*dilation=9。

## 待实现

1. 将 StateSpec 转成真实 StateDecl，编写 qsa.index / qsa.pending / ple.slots StateStore，核验 slot 初始化、copy、track、prefix commit；EOS padding 不能用全零替代。
2. 冻结真实 FP8 tensor index 与 PLE shard 布局，按 weight store 的 format/placement 声明加载，区分 BF16、block FP8、PLE scalar FP8。
3. layers.qwen4 组合 kernel catalog、批处理元数据、QSA key pool、GDN、HC、PLE、共享与路由专家；models.qwen4 做 Assembly 和权重声明，不能绕过 core.plan。
4. 随机小模型 checkpoint、实际 serve/curl 以及真实引擎的分块、并发、取消、prefix/rollback。

本目录的 state_layout 是计划布局，不代表已经有可用 store、allocator 或 MTP commit。
