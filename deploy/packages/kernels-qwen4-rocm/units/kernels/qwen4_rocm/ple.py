# type: ignore
"""Read a mapped pinned-host PLE table on the ROCm inference stream."""

import torch
import triton
import triton.language as tl


@triton.jit
def _lookup(table, ids, output, width: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, tile)
    index = tl.load(ids + row).to(tl.int64)
    codes = tl.load(table + index * width + columns, columns < width, 0)
    tl.store(output + row * width + columns, codes, columns < width)


def lookup_ple(table: torch.Tensor, ids: torch.Tensor, stage_host: bool = False) -> torch.Tensor:
    """Stage large prefill gathers on the CPU; mapped reads are safe during graph capture."""
    if table.device.type != "cpu":
        return table[ids]
    if stage_host and ids.numel() >= 8192 and not torch.cuda.is_current_stream_capturing():
        return table[ids.cpu()].pin_memory().to(ids.device, non_blocking=True)
    width = table.shape[1]
    output = torch.empty((*ids.shape, width), dtype=table.dtype, device=ids.device)
    if ids.numel():
        _lookup[(ids.numel(),)](table, ids.contiguous(), output, width, triton.next_power_of_2(width), num_warps=2)
    return output
