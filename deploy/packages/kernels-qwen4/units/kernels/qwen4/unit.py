"""Register isolated reference definitions in the RSInfer kernel catalog."""
from typing import Any
from core.contracts.kernels import Definition, Implementation, KernelFn, Solution, Tolerance
from kernels.qwen4 import ops, index_quant

DEFINITIONS: tuple[tuple[str, str, KernelFn, Tolerance, bool], ...] = (
    ("qwen4.fp8_dynamic_linear@1", "Dynamic row-group FP8 activation and block weight linear reference", index_quant.fp8_dynamic_linear, Tolerance(atol=1e-5, rtol=1e-5), False),
    ("qwen4.qsa_index_score@1", "QSA MQA score over prepared compressed keys", index_quant.qsa_index_score, Tolerance(atol=1e-5, rtol=1e-5), False),
    ("qwen4.qsa_select@1", "Causal stable block top-k reference", index_quant.qsa_select, Tolerance(), True),
    ("qwen4.fp8_weight_linear@1", "Weight-only block FP8 reference linear", ops.fp8_linear, Tolerance(atol=1e-5, rtol=1e-5), False),
    ("qwen4.hc_mix@1", "Gated residual input mix", ops.hc_mix, Tolerance(atol=1e-5, rtol=1e-5), False),
    ("qwen4.hc_inject@1", "Gated residual injection", ops.hc_inject, Tolerance(atol=1e-5, rtol=1e-5), False),
    ("qwen4.ngram_hash@1", "EOS-aware n-gram IDs from checkpoint buffers", ops.ngram_hash, Tolerance(), True),
    ("qwen4.ple_gate@1", "PLE signed square-root gate", ops.ple_gate, Tolerance(atol=1e-5, rtol=1e-5), False),
    ("qwen4.ple_conv@1", "Causal depthwise convolution with explicit history", ops.ple_conv, Tolerance(atol=1e-5, rtol=1e-5), False),
    ("qwen4.qsa_expand@1", "Causal selected-block expansion and compact partial tail", ops.qsa_expand, Tolerance(), True),
    ("qwen4.sparse_gqa@1", "Batched logical sparse GQA reference", ops.sparse_gqa, Tolerance(atol=1e-5, rtol=1e-5), False),
)

class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        for name, doc, fn, tol, invariant in DEFINITIONS:
            ref = f"reference.{name}"
            ctx.register("kernels.catalog@1", Definition(name, doc, ref, tol, invariant), label=f"definition {name}")
            ctx.register("kernels.catalog@1", Implementation(Solution(ref, name, f"{fn.__module__}:{fn.__name__}", library="torch", capturable=False), fn), label=f"solution {ref}")
