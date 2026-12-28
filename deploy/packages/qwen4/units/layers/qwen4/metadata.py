"""Device indices for QSA pages and request-local token histories."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch

from core.contracts.plan import PersistentBatch
from core.contracts.records import BatchPlan
from models.qwen4_states import SLOTS


def device_index(values: list[int], device: torch.device) -> torch.Tensor:
    host = torch.tensor(values, dtype=torch.long)
    return host.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else host


@dataclass(frozen=True)
class Prefill:
    offsets: torch.Tensor
    chunk_offsets: torch.Tensor
    chunks: int
    seeded: torch.Tensor
    cutoffs: torch.Tensor
    checkpoints: torch.Tensor
    checkpoint_tokens: torch.Tensor
    checkpoint_slots: torch.Tensor
    finished: torch.Tensor
    finished_slots: torch.Tensor
    row_lengths: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class QsaRows:
    """Row indices for pooling, physical index slots and RoPE positions shared by the stack."""

    complete: torch.Tensor
    slots: torch.Tensor
    anchors: torch.Tensor
    dense: torch.Tensor | None


@dataclass(frozen=True)
class Metadata:
    lanes: torch.Tensor
    starts: torch.Tensor
    positions: torch.Tensor
    pages: torch.Tensor
    write_slots: torch.Tensor
    history_slots: torch.Tensor
    save_inputs: torch.Tensor
    save_slots: torch.Tensor
    longest: int
    prefill: Prefill | None = None
    verify_steps: int = 0
    track_slots: torch.Tensor | None = None

    @classmethod
    def decode_bucket(cls, size: int, context: int, page: int, device: torch.device, verify_steps: int = 0) -> Metadata:
        row = torch.arange(size, device=device)
        steps = verify_steps or 1
        lanes = row.repeat_interleave(steps).int()
        slots = torch.zeros_like(row)
        tokens = torch.zeros_like(lanes)
        pages = slots.new_zeros((size, (context + page - 1) // page), dtype=torch.int32)
        tracks = slots.clone() if verify_steps else None
        return cls(lanes, row * steps, tokens, pages, tokens.clone(), slots,
                   row.repeat(2), slots.new_zeros(2 * size), context, None, verify_steps, tracks)

    def update_decode(self, batch: PersistentBatch, plan: BatchPlan, page: int) -> None:
        device = self.positions.device
        size = self.history_slots.numel()
        rows = [int(row) for row in plan.rows.values()]
        positions = [int(position) for position in plan.positions.values()]
        padding = size - len(rows)
        row_ids = device_index([row + 1 for row in rows] + [0] * padding, device)
        starts = positions + [0] * padding
        actual = device_index([start + step for start in starts for step in range(self.verify_steps or 1)], device)
        self._update_tables(batch, row_ids, actual, page)
        tracked, destinations, cutoffs = batch.track(SLOTS)
        by_row = {row: lane for lane, row in enumerate(rows)}
        saves = [0] * size
        for row, destination, cutoff in zip(tracked, destinations, cutoffs, strict=True):
            lane = by_row.get(row)
            if lane is not None and (self.verify_steps or positions[lane] + 1 == cutoff):
                saves[lane] = destination + 1
        saved = device_index(saves, device)
        if self.track_slots is not None:
            self.track_slots.copy_(saved)
        else:
            self.save_slots[size:].copy_(saved)

    def _update_tables(self, batch: PersistentBatch, row_ids: torch.Tensor, positions: torch.Tensor, page: int) -> None:
        buffers = batch.binding.buffers()
        table = buffers["req_to_token"]
        self.positions.copy_(positions)
        self.pages.copy_(table[row_ids, :self.longest:page] // page)
        self.write_slots.copy_(table[row_ids[self.lanes], positions])
        self.history_slots.copy_(buffers[f"slots.{SLOTS}"][row_ids])
        self.save_slots[:row_ids.numel()].copy_(self.history_slots)

    def update_decode_device(self, batch: PersistentBatch, idx: torch.Tensor, start: torch.Tensor, page: int) -> None:
        rows = self.history_slots.numel()
        steps = self.verify_steps or 1
        row_ids = self.history_slots.new_zeros(rows)
        row_ids[:idx.numel()].copy_(idx)
        positions = self.positions.new_zeros((rows, steps))
        offsets = torch.arange(steps, device=start.device)
        positions[:idx.numel()].copy_(start[:, None] + offsets[None, :])
        self._update_tables(batch, row_ids, positions.flatten(), page)

    @classmethod
    def from_batch(cls, batch: PersistentBatch, plan: BatchPlan, page: int) -> Metadata:
        buffers = batch.binding.buffers()
        table = buffers["req_to_token"]
        slot_map = buffers[f"slots.{SLOTS}"]
        rows = [int(i) for i in plan.rows.values()]
        counts = [int(i) for i in plan.num_tokens.values()]
        before = [int(i) for i in plan.positions.values()]
        ends = list(accumulate(counts))
        starts = [0, *ends[:-1]]
        longest = max((begin + length for begin, length in zip(before, counts, strict=True)), default=0)
        device = table.device
        row_index = device_index([i + 1 for i in rows], device)
        lanes = device_index([i for i, length in enumerate(counts) for _ in range(length)], device)
        positions = device_index([p for begin, length in zip(before, counts, strict=True)
                                  for p in range(begin, begin + length)], device)
        pages = (table[row_index, :longest:page] // page).int()
        slots = slot_map[row_index].long()
        tracked, destinations, cutoffs = batch.track(SLOTS)
        by_row = {row: lane for lane, row in enumerate(rows)}
        verify_steps = plan.draft_tokens if plan.phase == "decode" else 0
        save_tokens: list[int] = []
        save_slots: list[int] = []
        cuts = [0] * len(rows)
        checkpoints: list[int] = []
        checkpoint_tokens: list[int] = []
        checkpoint_slots: list[int] = []
        finished: list[int] = []
        finished_slots: list[int] = []
        verify_tracks = [0] * len(rows)
        for row, dst, upto in zip(tracked, destinations, cutoffs, strict=True):
            lane = by_row.get(row)
            if lane is not None and verify_steps:
                verify_tracks[lane] = dst + 1
            if lane is not None and before[lane] < upto <= before[lane] + counts[lane]:
                keep = upto - before[lane]
                token = starts[lane] + keep
                save_tokens.append(token - 1)
                save_slots.append(dst + 1)
                if keep == counts[lane]:
                    finished.append(lane)
                    finished_slots.append(dst + 1)
                else:
                    cuts[lane] = keep
                    checkpoints.append(lane)
                    checkpoint_tokens.append(token)
                    checkpoint_slots.append(dst + 1)
        active = device_index([i for i, length in enumerate(counts) if length], device)
        final = device_index([end - 1 for end, length in zip(ends, counts, strict=True) if length], device)
        saves = torch.cat((final, device_index(save_tokens, device)))
        targets = torch.cat((slots[active], device_index(save_slots, device)))
        prefill = None
        if plan.phase != "decode":
            chunks = [0, *accumulate((n + 63) // 64 for n in counts)]
            prefill = Prefill(device_index([0, *ends], device).int(), device_index(chunks, device).int(), chunks[-1],
                              device_index(before, device) > 0, device_index(cuts, device).int(),
                              device_index(checkpoints, device), device_index(checkpoint_tokens, device),
                              device_index(checkpoint_slots, device), device_index(finished, device),
                              device_index(finished_slots, device),
                              tuple((count, start + count) for start, count in zip(before, counts, strict=True)))
        return cls(lanes.int(), device_index(starts[:len(rows)], device), positions, pages,
                   table[row_index[lanes], positions].long(), slots, saves, targets, longest, prefill,
                   verify_steps, device_index(verify_tracks, device) if verify_steps else None)

    def qsa_rows(self, ratio: int, budget: int, graph: bool = False) -> QsaRows:
        """Share group boundaries and causal rows across all QSA layers in this forward."""
        if self.prefill is not None:
            # Compute the ragged group ends on the host. Device boolean indexing
            # would synchronize the stream to discover the output size.
            ends: list[int] = []
            base = 0
            for count, end in self.prefill.row_lengths:
                start = end - count
                first = ratio - 1 - start % ratio
                ends.extend(range(base + first, base + count, ratio))
                base += count
            complete = device_index(ends, self.positions.device)
            anchors = self.positions[complete] - (ratio - 1)
            slots = self.write_slots[complete] // ratio
        else:
            # Decode and verify graphs have fixed shapes. Incomplete groups
            # may only write the reserved padding page.
            complete = torch.arange(self.positions.numel(), device=self.positions.device)
            anchors = (self.positions - (ratio - 1)).clamp_min(0)
            boundary = (self.positions + 1).remainder(ratio) == 0
            slots = torch.where(boundary, self.write_slots // ratio, 0)
        dense = None
        if self.longest <= budget or graph:
            # A sparse graph also covers short rows. Match the expansion's
            # fixed width (completed groups followed by the partial tail).
            width = self.longest if self.longest <= budget else budget + ratio - 1
            ids = torch.arange(width, device=self.positions.device, dtype=torch.int32)
            dense = torch.where(ids <= self.positions[:, None], ids, -1)
        return QsaRows(complete, slots, anchors, dense)

    def read_history(self, values: torch.Tensor, history: torch.Tensor, tokens: torch.Tensor, offsets: torch.Tensor,
                     padding: int = 0) -> torch.Tensor:
        """Read each predecessor from this step or the request slot, never from another row."""
        lanes = self.lanes[tokens]
        relative = tokens[:, None] - self.starts[lanes, None] + offsets[None, :]
        absolute = self.positions[tokens, None] + offsets[None, :]
        safe_tokens = (tokens[:, None] + offsets[None, :]).clamp(0, max(values.shape[0] - 1, 0))
        old = history[self.history_slots[lanes, None], (relative + history.shape[1]).clamp(0, history.shape[1] - 1)]
        suffix = (None,) * (values.ndim - 1)
        recent = torch.where((relative >= 0)[(..., *suffix)], values[safe_tokens], old)
        return torch.where((absolute >= 0)[(..., *suffix)], recent, padding)

    def save_history(self, values: torch.Tensor, history: torch.Tensor, padding: int = 0) -> None:
        offsets = torch.arange(1 - history.shape[1], 1, device=history.device)
        saved = self.read_history(values, history, self.save_inputs, offsets, padding)
        history[self.save_slots] = saved
