# Qwen4-35B-A3B-FP8 GPU bring-up

Status: initial correctness oracles only; native model package and GPU integration are not implemented.
Target: single SM100/SM103, text-only, TP1, eager, no MTP first.
Reference: https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html and https://github.com/sgl-project/sglang/pull/55182 (inspect exact upstream revision before porting).

## Package boundary

Follow the existing rsinfer-packages models/qwen38 package layout: recipe.py, package.toml, models.qwen4 Unit providing model@1. Do not alias Qwen4 to qwen38. Keep framework.toml unchanged unless a generic contract limitation is demonstrated.
- Reuse state.gdn_slots and GDN kernels after shape parity (16 K heads, 32 V heads, dim 128).
- Declare QSA paged KV plus indexer cache and partial-block state; verify causal block selection, logical-to-physical mapping, eviction and prefix boundaries. Start BF16 KV only as a diagnostic, then NVFP4 KV + FP8 indexer.
- Implement four-stream gated residual, hashed PLE embedding with pinned host storage, FP8 scale-aware weight loader, routed top-8 MoE plus shared expert. The checkpoint has 128x128 block scales; verify actual tensor names and scale convention before loading.
- Reference tests in tests/gpu/qwen4_fp8 are not native kernels. Add differential tests against exact vLLM/SGLang source and real checkpoint slices.
- Native FP8 grouped GEMM, QSA sparse kernels and GDN; then graph capture, asynchronous PLE prefetch, MTP-3 with index reuse, sampling and PDL. Never advertise dequantized BF16 oracle as FP8 acceleration.

## Gates

1. CPU reference tests; real config and tensor manifest validation.
2. GPU operator parity, one-layer parity, full text-only eager, greedy token/logit comparison with baseline.
3. Prefix cache off/on equivalence, interleaved requests, chunk boundaries, cancellation and slot reuse.
4. CUDA graph, MTP verification/rollback, native FP8 profiling.
5. Cold-start benchmark and live Unit apply/rollback: stable state identity, graph invalidation, output parity.

Run initial tests with `uv run pytest tests/gpu/qwen4_fp8/test_reference.py -q` (CPU or GPU environment with torch). No serving command exists until native integration is complete.
