"""Register independent gfx1151 HIP extensions in the kernel catalog."""

from functools import partial
from importlib import import_module
from typing import Any

import torch

from core.contracts.kernels import Implementation, KernelFn, Solution


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        if not torch.version.hip or not torch.cuda.is_available():
            return
        properties = torch.cuda.get_device_properties(0)
        architecture = str(getattr(properties, "gcnArchName", ""))
        if architecture.split(":", 1)[0] != "gfx1151":
            return
        strix = import_module("strix")
        from .dense import pack_w8, project
        from .gdn_verify import verify_conv
        from .ops import (StrixMoe, gdn_commit, gdn_decode_conv, gdn_output_gate, gdn_packed_decode, gdn_prefill,
                          gdn_prefill_conv, gdn_track_states, gdn_verify_recurrent, hc_inject, hc_inject_mix, hc_mix, hc_norm,
                          moe_gated_add, paged_sparse_gqa)
        from .ple import lookup_ple
        from .qsa import expand, paged_index_score, qk_norm_rope, select

        catalog = ctx.use("kernels.catalog@1")
        solutions: tuple[tuple[str, KernelFn, str, dict[str, list[int]], str, bool], ...] = (
            ("attn.qk_norm_rope_gate@1", partial(qk_norm_rope, catalog), "qsa:qk_norm_rope",
             {"head_dim": [256], "rotary_dim": [64], "fp32": [0]}, "Triton ROCm", True),
            ("qwen4.moe_fp8@1", StrixMoe(strix._C).forward, "ops:StrixMoe.forward",
             {"bf16": [1], "hidden": [2048], "intermediate": [512], "experts": [256]}, "libstrix ABI 12", True),
            ("qwen4.moe_gated_add@1", moe_gated_add, "ops:moe_gated_add", {"bf16": [1]}, "libstrix ABI 12", True),
            ("qwen4.gdn_output_gate@1", gdn_output_gate, "ops:gdn_output_gate", {"bf16": [1], "gdn_v_dim": [128]},
             "libstrix ABI 12", True),
            ("qwen4.gdn_prefill@1", gdn_prefill, "ops:gdn_prefill", {"bf16": [1], "gdn_v_dim": [128]}, "libstrix ABI 12", False),
            ("qwen4.linear@1", partial(project, properties.multi_processor_count), "dense:project",
             {"bf16": [1]}, "Triton ROCm and libstrix ABI 12", True),
            ("qwen4.ple_lookup@1", lookup_ple, "ple:lookup_ple", {}, "Triton ROCm", True),
            ("qwen4.pack_dense_w8@1", pack_w8, "dense:pack_w8", {"bf16": [1]}, "libstrix ABI 12", False),
            ("qwen4.hc_norm@1", hc_norm, "ops:hc_norm", {"bf16": [1], "hidden": [2048]}, "libstrix ABI 12", True),
            ("qwen4.hc_mix@1", hc_mix, "ops:hc_mix", {"bf16": [1], "hidden": [2048], "streams": [4]},
             "libstrix ABI 12 and Triton ROCm", True),
            ("qwen4.hc_inject@1", hc_inject, "ops:hc_inject", {"bf16": [1], "hidden": [2048], "streams": [4]},
             "libstrix ABI 12 and Triton ROCm", True),
            ("qwen4.hc_inject_mix@1", hc_inject_mix, "ops:hc_inject_mix",
             {"bf16": [1], "hidden": [2048], "streams": [4], "hc_rank": [256]}, "libstrix ABI 12 and Triton ROCm", True),
            ("qwen4.paged_index_score@1", paged_index_score, "qsa:paged_index_score",
             {"bf16": [1], "index_dim": [128], "index_heads": [4]}, "Triton ROCm and libstrix ABI 12", True),
            ("qwen4.qsa_select@1", partial(select, catalog), "qsa:select", {"ordered_topk": [1]}, "Triton ROCm", True),
            ("qwen4.qsa_expand@1", expand, "qsa:expand", {"ordered_topk": [1]}, "libstrix ABI 12", True),
            ("qwen4.paged_sparse_gqa@1", paged_sparse_gqa, "ops:paged_sparse_gqa",
             {"bf16": [1], "kv_native": [1], "head_dim": [256], "heads": [16], "kv_heads": [2]}, "libstrix ABI 12", True),
            ("gdn.conv1d_fn@1", partial(gdn_prefill_conv, catalog), "ops:gdn_prefill_conv",
             {"conv_as_x": [1], "fp32": [0]},
             "libstrix ABI 12", False),
            ("gdn.qkvzba_conv1d_update@1", gdn_decode_conv, "ops:gdn_decode_conv", {"conv_as_x": [1]}, "Triton ROCm", True),
            ("gdn.packed_decode@1", gdn_packed_decode, "ops:gdn_packed_decode", {"head_k_dim": [128], "head_v_dim": [128]},
             "Triton ROCm", True),
            ("gdn.track_states@1", gdn_track_states, "ops:gdn_track_states", {}, "Triton ROCm", True),
            ("gdn.verify_conv1d_update@1", verify_conv, "gdn_verify:verify_conv", {"conv_as_x": [1]}, "Triton ROCm", True),
            ("gdn.verify_recurrent@1", gdn_verify_recurrent, "ops:gdn_verify_recurrent", {}, "Triton ROCm", True),
            ("gdn.commit_states@1", gdn_commit, "ops:gdn_commit", {}, "Triton ROCm", True),
        )
        for definition, function, entry, shapes, library, capturable in solutions:
            name = f"rocm.{definition}"
            info = Solution(name, definition, f"kernels.qwen4_rocm.{entry}", library=library,
                            shapes=shapes, requires=["cuda"], capturable=capturable)
            ctx.register("kernels.catalog@1", Implementation(info, function), label=f"solution {name}")
