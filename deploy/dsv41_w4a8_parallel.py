"""Exercise DS1017 rank-local ModelSlim reads and RSInfer TP/EP on CPU or Ascend."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from importlib import import_module
from pathlib import Path

import torch
import torch.distributed as dist

from deploy.dsv41_w4a8_check import checkpoint, kernel
from worker.comm.unit import join, leave

modelslim = import_module("kernels.ds1017_w4a8.modelslim")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tp-size", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    parser.add_argument("--plan-only", action="store_true", help="inspect a rank without starting collectives")
    parser.add_argument("--rank", type=int, default=0, help="global rank for --plan-only")
    parser.add_argument("--world-size", type=int, default=1, help="EP world size for --plan-only")
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()
    world, rank = (
        (args.world_size, args.rank) if args.plan_only
        else (int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"]))
    )
    conf = json.loads((args.model / "config.json").read_text())
    conf = conf.get("text_config", conf)
    placement = modelslim.Placement(rank, args.tp_size, world)
    loader = modelslim.ModelSlimCheckpoint(args.model, placement, int(conf["n_routed_experts"]))

    if args.plan_only:
        inventory = checkpoint.inspect_checkpoint(args.model)
        reads = loader.plan(loader.keys)
        print(json.dumps({
            "rank": rank, "dp_rank": placement.dp_rank, "tp_rank": placement.tp_rank,
            "ep_size": world, "tp_size": args.tp_size, "selected_tensors": len(reads),
            "sliced_tensors": sum(read.axis is not None for read in reads),
            "selected_shards": len({read.shard for read in reads}),
            "tensor_schemes": Counter(read.scheme or "unlisted" for read in reads),
            "missing_shards": inventory["missing_shards"],
        }, indent=2))
        if inventory["missing_shards"]:
            raise SystemExit(1)
        return

    local = int(os.environ["LOCAL_RANK"])
    npu = None
    device = torch.device("cpu")
    # torchrun exposes all local devices. Set the local device before constructing HCCL.
    if args.device == "npu":
        npu = import_module("torch_npu")
        npu.npu.config.allow_internal_format = True
        npu.npu.set_device(local)
        device = torch.device("npu", local)
    group = join(world, rank, "env://", "hccl" if npu else "gloo", 120, args.tp_size,
                 device_index=local)
    try:
        # Reconstruct an actual column-parallel Q projection exactly from its rank-local reads.
        q = f"layers.{args.layer}.attn.wq_b.weight"
        local_q = dict(loader.iter_tensors(loader.plan([q])))[q]
        rebuilt_q = group.tp_gather(local_q.to(device), dim=0).cpu()
        if placement.tp_rank == 0:
            reference_loader = modelslim.ModelSlimCheckpoint(args.model, modelslim.Placement(0, 1, 1),
                                                            int(conf["n_routed_experts"]))
            full_q = dict(reference_loader.iter_tensors(reference_loader.plan([q])))[q]
            torch.testing.assert_close(rebuilt_q, full_q, rtol=0, atol=0)

        expert = rank * (int(conf["n_routed_experts"]) // world)
        prefix = f"layers.{args.layer}.ffn.experts.{expert}"
        _, bases = checkpoint.find_expert(
            loader.weights, loader.description,
            loader.keys[f"{prefix}.w1.weight"].rsplit(".", 2)[0],
        )
        requested = [modelslim.canonical(f"{base}.{field}") for base in bases for field in checkpoint.TENSORS]
        loaded = dict(loader.iter_tensors(loader.plan(requested)))
        if loaded.keys() != set(requested):
            raise ValueError(f"rank {rank} failed to read its routed expert {expert}")
        if npu is not None:
            _, projections = checkpoint.load_expert(args.model, bases[0].rsplit(".", 1)[0])
            packed = kernel.prepare_expert(projections, device, npu.npu_format_cast)
            sample = torch.ones((1, projections[0].weight.shape[1]), dtype=torch.bfloat16, device=device)
            _, _, local_out = kernel.candidate(npu, packed, sample, float(conf.get("swiglu_limit") or 0))
            reduced = group.reduce(local_out.float())
            if not torch.isfinite(reduced).all().item():
                raise ValueError(f"rank {rank}: non-finite EP output")
        ids, counts = group.gather([torch.tensor([expert], dtype=torch.int64, device=device)])
        if ids[0].tolist() != list(range(0, int(conf["n_routed_experts"]), int(conf["n_routed_experts"]) // world)):
            raise ValueError(f"wrong EP ownership on rank {rank}")
        if counts != [1] * world:
            raise ValueError(f"wrong EP gather counts on rank {rank}")
        print(json.dumps({"status": "ok", "rank": rank, "tp_rank": group.tp_rank, "ep_size": world,
                          "expert": expert, "q_local_shape": list(local_q.shape), "device": args.device}), flush=True)
    finally:
        leave(group)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
