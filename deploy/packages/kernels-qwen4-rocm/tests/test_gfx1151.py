"""Run the gfx1151 solutions against independent references on the target GPU."""

from importlib import import_module

import pytest
import torch

pytestmark = pytest.mark.covers(edges=("call", "data"), kinds=("logic",))
ops = import_module("kernels.qwen4_rocm.ops")


@pytest.mark.parametrize("steps", [1, 3])
def test_gdn_decode_and_verify_states(steps: int) -> None:
    """A verify must write every temporary state and leave the live slots intact."""
    torch.manual_seed(27)
    rows, heads, width = 2, 2, 128
    length = rows * steps
    scale = width ** -0.5
    qkv = torch.randn(length, 4 * width, dtype=torch.bfloat16, device="cuda")
    b, a = torch.randn(length, 2 * heads, dtype=torch.bfloat16, device="cuda").chunk(2, dim=1)
    log = torch.randn(heads, device="cuda") * 0.1
    bias = torch.randn(heads, dtype=torch.bfloat16, device="cuda")
    state = torch.randn(4, heads, width, width, device="cuda")
    initial = state.clone()
    slots = torch.tensor([3, 1], dtype=torch.int32, device="cuda")
    lanes = torch.tensor([1, 0], device="cuda")
    tape = state.new_full((rows, steps + 1, heads, width, width), torch.nan)
    q, k, v = qkv.split((width, width, width * heads), dim=-1)
    if steps == 1:
        out = ops.gdn_packed_decode(qkv, a, b, log, bias, scale, state, slots, heads, width)
        assert torch.equal(state[::2], initial[::2])
    else:
        out = ops.gdn_verify_recurrent(log, bias, q.view(1, length, 1, width), k.view(1, length, 1, width),
                                       v.view(1, length, heads, width), a, b, state, slots, tape, lanes, steps)
        assert torch.equal(state, initial)
        assert tape[:, steps].isnan().all()

    def normalized(x: torch.Tensor) -> torch.Tensor:
        values = x.float().reshape(rows, steps, 1, width)
        return values * torch.rsqrt(values.square().sum(-1, keepdim=True) + 1e-6)

    queries, keys = normalized(q) * scale, normalized(k)
    beta = b.float().sigmoid()
    if steps == 1:
        beta = beta.to(b.dtype).float()  # The packed decode rounds the update gate to BF16.
    decay = (-log.exp() * torch.nn.functional.softplus(a.float() + bias.float())).exp()
    values = v.float().reshape(rows, steps, heads, width)
    expected = initial[slots]
    for step in range(steps):
        key = keys[:, step, :, None, :]
        expected = expected * decay[step::steps, :, None, None]
        delta = values[:, step] - (expected * key).sum(-1)
        expected = expected + (delta * beta[step::steps, :, None])[..., None] * key
        written = state[slots] if steps == 1 else tape[lanes, step]
        torch.testing.assert_close(written, expected, atol=5e-6, rtol=2e-5)
        result = (expected * queries[:, step, :, None, :]).sum(-1)
        torch.testing.assert_close(out[0, step::steps].float(), result, atol=1e-5, rtol=0.004)


def test_qsa_partial_and_tied_scores() -> None:
    select = import_module("kernels.qwen4_rocm.qsa").select
    reference = import_module("kernels.qwen4.index_quant").qsa_select
    torch.manual_seed(18)
    scores = torch.randint(-4, 4, (4096, 1024), device="cuda").float()
    positions = torch.arange(4096, device="cuda")
    scores[1023] = 0
    scores[-1, :4] = scores.new_tensor([float("nan"), float("-inf"), -0.0, 0.0])
    assert torch.equal(select(None, scores, positions, 4, 512), reference(scores, positions, 4, 512))


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_long_qsa_exact_cutoff(index_dtype: torch.dtype) -> None:
    """The cutoff bin must retain every tie and exclude unfinished or future groups."""
    select = import_module("kernels.qwen4_rocm.qsa").select
    reference = import_module("kernels.qwen4.index_quant").qsa_select
    torch.manual_seed(19)
    groups = 8448
    scores = torch.rand(12, groups + 3, device="cuda")[:, :groups]
    positions = torch.tensor([-1, 2047, 2051, 4095, 4099, 8191, 8192] + [4 * groups - 1] * 5,
                             dtype=index_dtype, device="cuda")
    scores[6, 2048:] = 100.0  # The next group is incomplete.
    scores[7, :640] = 3.0
    scores[7, 0] = 4.0
    scores[7, 128:256] = 3.0001  # In the same coarse bin but ahead of the exact ties.
    scores[8] = 1  # Too many ties to compact.
    scores[9, :6] = scores.new_tensor([float("nan"), float("inf"), float("-inf"), -1.0, 0.0, -0.0])
    scores[10].zero_()
    scores[10, 1::2] = -0.0
    actual = select(None, scores, positions, 4, 512)
    assert torch.equal(actual, reference(scores, positions, 4, 512))
    assert torch.equal(actual[7, 1:129], torch.arange(128, 256, dtype=torch.int32, device="cuda"))


@pytest.mark.parametrize("block", [16, 32, 64, 128])
def test_route_segments(block: int) -> None:
    """Owner IDs, token slots and padding are observable. Order within an expert is not."""
    torch.manual_seed(375)
    ids = torch.randint(0, 240, (513, 8), dtype=torch.int32)
    ids[::2, 0] = 255  # A skewed last segment after several empty experts.
    order, owners, end = ops.align_routes(ids.cuda(), block, 256)
    slots = ids.numel()
    lengths = torch.bincount(ids.flatten(), minlength=256)
    blocks = (lengths + block - 1) // block
    expected = torch.repeat_interleave(torch.arange(256), blocks)
    live = int(end.item())
    assert live == expected.numel() * block
    assert torch.equal(owners.cpu()[:live // block], expected)
    order = order.cpu()
    assert (order[live:] == slots).all()
    valid = order[:live] != slots
    original = order[:live][valid]
    assert torch.equal(original.sort().values, torch.arange(slots))
    assert torch.equal(ids.flatten()[original], expected.repeat_interleave(block)[valid])


def test_route_graph_rebuilds_counts_and_padding() -> None:
    """A replay can select a completely different set of experts in the same bucket."""
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        ids = torch.arange(48 * 8, device="cuda", dtype=torch.int32).view(48, 8) % 256
        ops.align_routes(ids, 32, 256)
        with torch.cuda.graph(graph, stream=stream):
            order, owners, end = ops.align_routes(ids, 32, 256)
        for first in (0, 248, 64):
            ids.copy_(torch.arange(first, first + 8, device="cuda", dtype=torch.int32))
            graph.replay()
            assert end.item() == 8 * 64
            expected = torch.arange(first, first + 8).repeat_interleave(2)
            assert torch.equal(owners[:16].cpu(), expected)
            slots = order.cpu().view(-1, 64)
            assert (slots[8:] == ids.numel()).all()
            assert (slots[:8, 48:] == ids.numel()).all()
            expected_slots = torch.arange(ids.numel()).view(48, 8).T
            assert torch.equal(slots[:8, :48].sort(dim=1).values, expected_slots)


def test_hc_injection_independent_outputs() -> None:
    """Exact FP32 integer sums isolate the HC row/column mapping from reduction rounding."""
    torch.manual_seed(47)
    weight = torch.randint(-3, 4, (4, 8256), device="cuda").bfloat16()[:, :8192]
    rows = torch.randint(-3, 4, (4, 8192), device="cuda").bfloat16()
    expected = (rows.float() @ weight.float().T).bfloat16()
    for n in (1, 2, 3, 4):
        assert torch.equal(ops.dense.linear(rows[:n], weight), expected[:n])


def test_shared_expert_gate_rounding() -> None:
    import_module("strix")
    torch.manual_seed(19)
    routed = torch.randn(512, 2048, dtype=torch.bfloat16, device="cuda")
    shared = torch.randn_like(routed)
    logits = torch.randn(512, 1, dtype=routed.dtype, device=routed.device) * 5
    expected = routed + shared * logits.sigmoid()
    assert torch.equal(ops.moe_gated_add(routed, shared, logits), expected)
