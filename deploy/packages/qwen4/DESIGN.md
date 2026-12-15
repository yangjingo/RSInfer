# Qwen4 模型包

`qwen4` 提供 `model@1`、启动配方和随机 checkpoint 生成器。`kernels-qwen4` 提供 Torch 参考实现，`kernels-qwen4-rocm` 提供 `gfx1151` 的 HIP 和 ROCm Triton 实现。当前服务覆盖 Qwen4-35B-A3B 的文本推理，使用官方 FP8 checkpoint、TP1 和无投机解码。

## 已验证的配置关系

- 40 层，3 GDN + 1 QSA 循环；QSA block top-k = 2048/4 = 512。
- PLE layer IDs 为 1-based；配置 [2] 实际在 zero-based layer 1（SGLang qwen4_exp.py blob 4f245b3a）。
- GDN conv channels = 8192，temporal [32,128,128] FP32。
- 每个 QSA 层的压缩索引随 KV 页分配、复制及恢复。QSA 尚未压缩的 key 和 PLE 历史放进同一请求的 `gdn.slots` 检查点，由 `state.qwen4_aux` 持有。分块 prefill 中间的状态与解码步结束的状态使用同一套前缀账本。
- PLE 保存 `ngram_size-1` 个历史 token，哈希按 EOS 截断。short-conv 的 dilation 为 `ngram_size`，历史长度为 `(kernel_size-1)*dilation=9`。
- MoE 专家与 PLE 表按 E4M3 字节装载。专家 block scale 独立保存并由 MoE 算子读取。PLE 合并 128 个 shard 后按 n-gram 哈希查表。
- 解码图按行数桶录制。QSA 页表、写入位置和历史槽位在重放前原地更新，额外行写入状态池保留的 padding 项。GDN 后端按 `-1` 槽位屏蔽额外行。

`state_layout` 保留移植前的逻辑状态几何。实际装配从 `units/models/qwen4_states.py` 生成 `StateDecl`。启动、硬件实测和 RFC 门禁状态见 [AMD 495 实测与验收](../../../doc/evaluations/qwen4-fp8-gfx1151.md)。
