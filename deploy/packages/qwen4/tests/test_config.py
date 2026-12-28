"""Official scalar geometry fixture, not downloaded checkpoint parity."""
import copy
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
import msgspec
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'units'))
from core.contracts.plan import PersistentBatch
from core.contracts.model import WeightDecl
from core.contracts.records import BatchPlan, Column
from layers.qwen4.metadata import Metadata
from models.qwen4_config import Qwen4Config, state_layout
from models.qwen4_states import PAGED, SLOTS, declarations as state_declarations
from models.qwen4_weights import (PREFILL_KMAJOR, CheckpointLoader, PLELayout,
                                 declarations as weight_declarations, dense_w8_declarations,
                                 prefill_kmajor_declarations, prefill_output_pitch, vocabulary_layout)


def config() -> dict[str, Any]:
    return {'model_type':'qwen4_moe','quantization_config':{'quant_method':'fp8','activation_scheme':'dynamic','weight_block_size':[128,128]},'text_config':{'model_type':'qwen4_moe_text','num_hidden_layers':40,'layer_types':['linear_attention','linear_attention','linear_attention','full_attention']*10,'hidden_size':2048,'num_attention_heads':16,'num_key_value_heads':2,'head_dim':256,'linear_num_key_heads':16,'linear_num_value_heads':32,'linear_key_head_dim':128,'linear_value_head_dim':128,'linear_conv_kernel_dim':4,'indexer_n_heads':4,'indexer_kv_heads':1,'indexer_head_dim':128,'indexer_compress_ratio':4,'indexer_budget':2048,'hc_count':4,'hc_lowrank':256,'num_experts':256,'num_experts_per_tok':8,'moe_intermediate_size':512,'shared_expert_intermediate_size':512,'ple_layer_ids':[2],'ngram_size':3,'heads_per_ngram':8,'ple_embed_dim':2048,'ple_conv_kernel_size':4,'vocab_size':248320,'eos_token_id':248044}}


def test_official_geometry():
    c=Qwen4Config.from_hf(config()); c.validate_35b()
    assert c.block_topk==512 and c.ple_layers==(1,)
    assert c.conv_channels==8192
    states=state_layout(c,16)
    for kind,count in [('gdn.slots',30),('kv.paged',10),('qsa.index',10),('qsa.pending',10),('ple.slots',1)]:
        assert sum(s.kind==kind for s in states)==count
    ple=next(s for s in states if s.kind=='ple.slots')
    assert ple.layer==1 and ple.tensors['conv']==((8192,9),'bf16')
    idx=next(s for s in states if s.kind=='qsa.index')
    assert idx.tensors['key']==((4,1,128),'bf16') and idx.tokens_per_item==16
    gdn=next(s for s in states if s.kind=='gdn.slots')
    assert gdn.tensors['temporal']==((32,128,128),'f32')


@pytest.mark.parametrize('key,value',[('indexer_budget',2047),('num_experts_per_tok',257),('ple_layer_ids',[0]),('num_key_value_heads',3),('ple_embed_dim',2049)])
def test_invalid_shape(key,value):
    cfg=config(); cfg['text_config'][key]=value
    with pytest.raises(ValueError): Qwen4Config.from_hf(cfg)


def test_fp8_and_page_guard():
    cfg=config(); cfg['quantization_config']['weight_block_size']=[64,128]
    with pytest.raises(ValueError): Qwen4Config.from_hf(cfg)
    with pytest.raises(ValueError): state_layout(Qwen4Config.from_hf(config()),15)


def test_minimal_heterogeneous_prefix():
    cfg=copy.deepcopy(config()); cfg['text_config']['num_hidden_layers']=4; cfg['text_config']['layer_types']=cfg['text_config']['layer_types'][:4]
    c=Qwen4Config.from_hf(cfg)
    assert len(state_layout(c,16))==7
    with pytest.raises(ValueError): c.validate_35b()


def test_checkpoint_slices_use_bit_preserving_fp8() -> None:
    cfg = replace(Qwen4Config.from_hf(config()), layers=("linear_attention", "full_attention"),
                  hidden=8, hc_rank=4, heads=2, kv_heads=1, head_dim=4, experts=2, topk=1,
                  intermediate=4, shared_intermediate=4, ple_dim=16, vocab=32,
                  gdn_k_heads=1, gdn_v_heads=2, gdn_k_dim=4, gdn_v_dim=4, index_dim=4)
    ple = {1: PLELayout((2,) * 16, 32, 3, 1)}
    decls = weight_declarations(cfg, ple, "bf16")
    prefill_slices, layouts = prefill_kmajor_declarations(decls, cfg)
    loader = CheckpointLoader(cfg, decls, ple, prefill_kmajor=prefill_slices)
    dtypes = {"bf16": torch.bfloat16, "f32": torch.float32, "i64": torch.int64, "u8": torch.uint8}
    buffers = {d.name: torch.zeros(d.shape, dtype=dtypes[d.format]) for d in [*decls, *layouts]}
    inputs = []
    marker = {"in_proj_b": 2, "in_proj_a": 3, "q_proj": 4, "k_proj": 5, "v_proj": 6, "index_qk_proj": 7}
    for source, destination in loader.sources.items():
        target = destination.view(buffers)
        if target.dtype == torch.uint8:
            value = torch.full(target.shape, float((destination.start or 0) + 1)).to(torch.float8_e4m3fn)
        else:
            value = torch.full_like(target, marker.get(source.split(".")[-2], 1))
        inputs.append((source, value))
    assert loader.load_weights(inputs, buffers) == buffers.keys()
    fused = buffers["layers.0.mlp.experts.gate_up_proj.weight"].view(torch.float8_e4m3fn).float()
    torch.testing.assert_close(fused[:, 0, 0], torch.tensor([1.0, 2.0]))
    ba = buffers["layers.0.linear_attn.in_proj_qkvzba.weight"][-2 * cfg.gdn_v_heads:]
    torch.testing.assert_close(ba[:, 0].float(), torch.tensor([2.0, 2.0, 3.0, 3.0]))
    qkv_index = buffers["layers.1.self_attn.qkv_index_proj.weight"]
    torch.testing.assert_close(qkv_index[:, 0].float(), torch.tensor([4.] * 16 + [5.] * 4 + [6.] * 4 + [7.] * 20))
    assert {name.split(".")[-2] for name in prefill_slices} == {"qkv_index_proj", "in_proj_qkvzba", "down_proj"}
    for name, rows in prefill_slices.items():
        copy = buffers[name + PREFILL_KMAJOR]
        assert copy.is_contiguous()
        torch.testing.assert_close(copy, buffers[name][:rows].T, atol=0, rtol=0)
    table = buffers["layers.1.ple.ple_embedding.ngram_embedding.weight"].view(torch.float8_e4m3fn).float()
    expected = torch.tensor([1.0, 12.0, 23.0, 23.0]).to(torch.float8_e4m3fn).float()
    torch.testing.assert_close(table[[0, 11, 22, 31], 0], expected)
    with pytest.raises(ValueError, match="checkpoint is missing"):
        loader.load_weights(inputs[:-1], buffers)


def test_official_ple_rows_and_joint_checkpoint_layout() -> None:
    geometry = Qwen4Config.from_hf(config())
    layout = vocabulary_layout(geometry, {"split_ngram_parts": 128, "ngram_vocab_size_base": 10_000_000,
                                         "make_ngram_vocab_size_divisible_by": 512})[1]
    assert (layout.parts, layout.shard_rows, layout.width) == (128, 1_250_028, 128)
    states = state_declarations(geometry, 64, "bf16", "bf16")
    assert {s.kind for s in states} == {SLOTS, PAGED}
    ple = next(s for s in states if s.layer == 1)
    assert set(ple.tensors) == {"conv", "temporal", "token_history", "ple_history"}
    qsa = next(s for s in states if s.layer == 3 and s.kind == PAGED)
    assert qsa.tensors["index"] == ((16, 128), "bf16")
    assert all(s.checkpoint_align == 64 for s in states if s.kind == SLOTS)
    fp8 = next(s for s in state_declarations(geometry, 64, "bf16", "fp8") if s.kind == PAGED)
    assert fp8.tensors["k"] == ((64, 2, 256), "u8")
    assert fp8.tensors["index"] == qsa.tensors["index"]


@pytest.mark.covers(edges=("decl", "data"), kinds=("logic",))
def test_prefill_padding_preserves_logical_rows() -> None:
    for suffix in ("linear_attn.out_proj.weight", "self_attn.o_proj.weight"):
        decl = WeightDecl("layers.3." + suffix, (8, 4096))
        pitch = prefill_output_pitch(decl)
        assert pitch == 4160
        weight = torch.empty_strided(decl.shape, (pitch, 1), dtype=torch.bfloat16)
        source = torch.randn_like(weight).contiguous()
        weight.copy_(source)
        assert torch.equal(weight, source)
        assert weight.untyped_storage().nbytes() == source.numel() * 2 + 7 * 128
        assert prefill_output_pitch(WeightDecl(decl.name, (8, 512))) is None
        assert prefill_output_pitch(WeightDecl(decl.name, decl.shape, "u8")) is None
    assert prefill_output_pitch(WeightDecl("layers.0.mlp.gate.weight", (256, 2048))) is None


def test_dense_w8_copies_are_refilled_in_place() -> None:
    cfg = Qwen4Config.from_hf(config())
    index = [WeightDecl("lm_head.weight", (16, 1024), "bf16")]
    names, copies = dense_w8_declarations(index, 20_000)
    assert names == ["lm_head.weight"]
    assert [decl.shape for decl in copies] == [(16, 1152), (16, 8)]
    attention_pair = [WeightDecl(f"layers.2.attn_hyper_connection.input_mix_weight_{side}.weight", (16, 128), "bf16")
                      for side in ("down", "up")]
    assert dense_w8_declarations([*index, *attention_pair], 24_000)[0] == names
    assert dense_w8_declarations([*index, *attention_pair], 21_000, (2,))[0] == names
    assert dense_w8_declarations([*index, *attention_pair], 24_000, (2,))[0] == [
        *names, *(decl.name for decl in attention_pair)
    ]

    def pack(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (weight.to(torch.uint8), weight[:, ::128].clone())

    loader = CheckpointLoader(cfg, index, {}, names, pack)
    buffers = {d.name: torch.empty(d.shape, dtype=torch.uint8 if d.format == "u8" else torch.bfloat16)
               for d in [*index, *copies]}
    original = buffers["lm_head.weight"]
    codes = buffers["lm_head.weight.w8_codes"]
    for value in (5, 7):
        assert loader.load_weights([("lm_head.weight", torch.full_like(original, value))], buffers) == buffers.keys()
        assert torch.all(original == value)
        assert torch.all(codes[:, :1024] == value)
        assert torch.all(buffers["lm_head.weight.w8_scales"] == value)


def test_decode_bucket_reuses_storage_and_tracks_the_correct_rows() -> None:
    buffers = {"req_to_token": torch.tensor([[0] * 8, list(range(4, 12)), [0] * 8, list(range(48, 56))]),
               f"slots.{SLOTS}": torch.tensor([0, 3, 0, 7])}
    batch = cast(PersistentBatch, SimpleNamespace(binding=SimpleNamespace(buffers=lambda: buffers),
                                                 track=lambda _: ([0, 2], [8, 9], [3, 6])))
    plan = BatchPlan(Column.of("i32", [2, 0]), Column.of("i32", [1, 1]), Column.of("i32", [5, 2]),
                     Column.of("i64", [17, 19]), Column.of("u8", [0, 0]), "decode", 4)
    graph = Metadata.decode_bucket(4, 8, 4, torch.device("cpu"))
    pointers = [value.data_ptr() for value in vars(graph).values() if isinstance(value, torch.Tensor)]
    graph.update_decode(batch, plan, 4)
    assert graph.pages.tolist() == [[12, 13], [1, 2], [0, 0], [0, 0]]
    assert graph.write_slots.tolist() == [53, 6, 0, 0]
    assert graph.save_slots.tolist() == [7, 3, 0, 0, 10, 9, 0, 0]

    history = torch.zeros((11, 2), dtype=torch.long)
    history[7] = torch.tensor([12, 13])
    history[3] = torch.tensor([14, 15])
    graph.save_history(torch.tensor([17, 19, 0, 0]), history)
    assert history[7].tolist() == history[10].tolist() == [13, 17]
    assert history[3].tolist() == history[9].tolist() == [15, 19]

    next_plan = msgspec.structs.replace(plan, positions=Column.of("i32", [6, 3]))
    graph.update_decode(batch, next_plan, 4)
    assert graph.save_slots.tolist() == [7, 3, 0, 0, 0, 0, 0, 0]
    assert pointers == [value.data_ptr() for value in vars(graph).values() if isinstance(value, torch.Tensor)]


def test_prefill_maps_a_checkpoint_inside_the_chunk_and_a_final_checkpoint() -> None:
    buffers = {"req_to_token": torch.arange(384).reshape(3, 128), f"slots.{SLOTS}": torch.tensor([0, 1, 2])}
    batch = cast(PersistentBatch, SimpleNamespace(binding=SimpleNamespace(buffers=lambda: buffers),
                                                 track=lambda _: ([0, 1], [3, 4], [64, 65])))
    plan = BatchPlan(Column.of("i32", [1, 0]), Column.of("i32", [1, 128]), Column.of("i32", [64, 0]),
                     Column.of("i64", [0] * 129), Column.of("u8", [0, 0]), "prefill", 0, draft_tokens=3)
    metadata = Metadata.from_batch(batch, plan, 64)
    assert metadata.verify_steps == 0
    meta = metadata.prefill
    assert meta is not None
    assert meta.offsets.tolist() == [0, 1, 129]
    assert meta.chunk_offsets.tolist() == [0, 1, 3]
    assert meta.seeded.tolist() == [True, False]
    assert meta.cutoffs.tolist() == [0, 64]
    assert meta.checkpoints.tolist() == [1]
    assert meta.checkpoint_tokens.tolist() == [65]
    assert meta.checkpoint_slots.tolist() == [4]
    assert meta.finished.tolist() == [0]
    assert meta.finished_slots.tolist() == [5]


@pytest.mark.covers(edges=("data", "state"), kinds=("logic",))
def test_qsa_groups_follow_request_positions_and_nonconsecutive_pages() -> None:
    pages = torch.tensor([[0, 0], [10, 3], [2, 8], [1, 6]])
    table = (pages[:, :, None] * 8 + torch.arange(8)).flatten(1)
    buffers = {"req_to_token": table, f"slots.{SLOTS}": torch.arange(4)}
    batch = cast(PersistentBatch, SimpleNamespace(binding=SimpleNamespace(buffers=lambda: buffers),
                                                 track=lambda _: ([], [], [])))
    plan = BatchPlan(Column.of("i32", [1, 0, 2]), Column.of("i32", [6, 0, 5]), Column.of("i32", [6, 3, 1]),
                     Column.of("i64", [17] * 11), Column.of("u8", [0, 0, 0]), "prefill", 0)
    meta = Metadata.from_batch(batch, plan, 8)
    groups = meta.qsa_rows(4, 12)
    assert groups.complete.tolist() == [1, 5, 8]
    assert groups.anchors.tolist() == [4, 8, 0]
    assert groups.slots.tolist() == [5, 16, 2]
    assert torch.arange(88).view(-1, 4)[groups.slots].tolist() == [
        [20, 21, 22, 23], [64, 65, 66, 67], [8, 9, 10, 11]]
    assert groups.dense is not None
    assert groups.dense.shape == (11, 12)
    assert groups.dense[6].tolist() == [0, 1] + [-1] * 10
    assert meta.qsa_rows(4, 8).dense is None
    partial = msgspec.structs.replace(plan, num_tokens=Column.of("i32", [1, 0, 2]),
                                     tokens=Column.of("i64", [17] * 3))
    assert Metadata.from_batch(batch, partial, 8).qsa_rows(4, 8).slots.numel() == 0


def test_verify_bucket_has_distinct_token_positions_and_row_track_slots() -> None:
    buffers = {"req_to_token": torch.tensor([[0] * 8, list(range(4, 12)), [0] * 8, list(range(48, 56))]),
               f"slots.{SLOTS}": torch.tensor([0, 3, 0, 7])}
    batch = cast(PersistentBatch, SimpleNamespace(binding=SimpleNamespace(buffers=lambda: buffers),
                                                 track=lambda _: ([0, 2], [8, 9], [-64, -64])))
    plan = BatchPlan(Column.of("i32", [2, 0]), Column.of("i32", [3, 3]), Column.of("i32", [5, 2]),
                     Column.of("i64", [17] * 6), Column.of("u8", [0, 0]), "decode", 4, draft_tokens=3)
    meta = Metadata.decode_bucket(4, 8, 4, torch.device("cpu"), verify_steps=3)
    meta.update_decode(batch, plan, 4)
    assert meta.write_slots.tolist() == [53, 54, 55, 6, 7, 8, 0, 0, 0, 0, 0, 0]
    assert meta.lanes.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert meta.track_slots is not None
    assert meta.track_slots.tolist() == [10, 9, 0, 0]
    groups = meta.qsa_rows(4, 4)
    assert groups.complete.tolist() == list(range(12))
    assert groups.slots.tolist() == [0, 0, 13, 0, 1, 0] + [0] * 6
    assert groups.anchors[[2, 4]].tolist() == [4, 0]
    assert groups.dense is None
    assert meta.pages.dtype == meta.lanes.dtype == torch.int32
    replay = meta.qsa_rows(4, 4, graph=True)
    assert replay.dense is not None and replay.dense.shape == (12, 7)
    assert replay.dense[3].tolist() == [0, 1, 2, -1, -1, -1, -1]
    assert torch.equal(replay.slots, groups.slots)


def test_mtp_uses_the_official_draft_tensors_and_paged_index_history() -> None:
    config_data = config()
    target = Qwen4Config.from_hf(config_data)
    draft = target.with_mtp_layer({"mtp_num_hidden_layers": 1})
    slots_and_pages = state_declarations(draft, 64, "bf16", "bf16", speculative=True)
    page = next(state for state in slots_and_pages if state.layer == len(target.layers))
    assert page.kind == PAGED
    assert page.tensors["index_raw"] == ((64, target.index_dim), "bf16")
    assert all("index_history" not in state.tensors for state in slots_and_pages)
    layouts = {target.ple_layers[0]: PLELayout((2,) * 16, 32, 3, 128)}
    weights = weight_declarations(draft, layouts, "bf16", speculative=True)
    loader = CheckpointLoader(draft, weights, layouts, speculative=True)
    assert loader.wants_weight("mtp.fc_embedding.weight")
    v_proj = loader.sources["mtp.layers.0.self_attn.v_proj.weight"]
    assert v_proj.name == "layers.40.self_attn.qkv_index_proj.weight"
    q_width, kv_width = 2 * target.heads * target.head_dim, target.kv_heads * target.head_dim
    assert v_proj.rows == (q_width + kv_width, q_width + 2 * kv_width)
    assert loader.sources["mtp.layers.0.mlp.experts.0.gate_proj.weight"].start == 0
