# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Experimental branch-aware layouts for DSv4 shared-prefix training.

The host builds one plan per packed bin. A physical row is computed once, while
each trajectory retains its own loss edges. Each completed compression group is
identified by its final physical row, which also determines its CP owner.

This is a separate layout from flat THD. It requires deterministic, causal model
execution with identical weights, replayed expert choices and no token dropping.
The caller must establish these conditions before opting in.
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from operator import index
from typing import TypeVar

import torch
from torch import Tensor

_Plan = TypeVar("_Plan", "SharedPrefixPlan", "SharedPrefixShard")
_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _to(plan: _Plan, device: torch.device | str) -> _Plan:
    """Move just the tensor metadata, keeping lengths available on the host."""
    values = {f.name: getattr(plan, f.name) for f in fields(plan)}
    return replace(plan, **{k: v.to(device) for k, v in values.items() if isinstance(v, Tensor)})


def _unique_rows(*indices: Tensor) -> Tensor:
    ids = torch.cat([x.reshape(-1) for x in indices])
    return ids[ids >= 0].unique(sorted=True)


@dataclass(frozen=True)
class SharedPrefixShard:
    """One contiguous CP partition, with global physical indices and -1 for absent rows.

    ``entries`` are owned locally. ``needed_entries`` includes all local and remote
    candidates, before any sparse selection. Windows and groups are oldest first.
    ``compressor_rows`` adds predecessor groups at discontinuities for DSv4's
    adjacent-group overlap transform. Select ``entry_slots`` from its output.
    """

    rows: Tensor
    depths: Tensor
    positions: Tensor
    window: Tensor
    entries: Tensor
    groups: Tensor
    previous: Tensor
    compressor_rows: Tensor
    compressor_group_ids: Tensor
    compressor_positions: Tensor
    entry_slots: Tensor
    needed_window: Tensor
    needed_hidden: Tensor
    needed_entries: Tensor
    max_visible: int
    _path_starts: Tensor
    _logical_to_physical: Tensor

    def to(self, device: torch.device | str) -> "SharedPrefixShard":
        """Copy the shard metadata to the execution device."""
        return _to(self, device)

    def visible_chunk(self, start: int, stop: int) -> Tensor:
        """Return candidate group-ending rows for local queries [start, stop).

        The result has shape [stop - start, max_visible]. Use bounded chunks
        to keep a long prompt from materializing a quadratic candidate matrix.
        """
        if not 0 <= start <= stop <= self.rows.numel():
            raise ValueError("The query interval must lie inside this CP shard.")
        ratio = self.groups.size(1)
        ends = (torch.arange(self.max_visible, device=self.rows.device) + 1) * ratio - 1
        valid = ends <= self.depths[start:stop, None]
        address = self._path_starts[start:stop, None] + ends
        rows = self._logical_to_physical[address.masked_fill(~valid, 0)]
        return rows.masked_fill(~valid, -1)

    @property
    def visible(self) -> Tensor:
        """Materialize all candidates for small packs. Prefer visible_chunk for long packs."""
        return self.visible_chunk(0, self.rows.numel())


@dataclass(frozen=True)
class SharedPrefixPlan:
    """Logical trajectories and their shared physical rows, in first occurrence order.

    ``representatives`` selects one logical occurrence per real physical row.
    ``parents``, ``positions`` and ``depths`` have padded_rows elements. Only
    ``positions`` reflects caller-supplied RoPE positions, whereas ``depths``
    counts tokens along a path starting at zero.
    """

    shared_length: int
    num_rows: int
    padded_rows: int
    cp_size: int
    logical_to_physical: Tensor
    representatives: Tensor
    parents: Tensor
    depths: Tensor
    positions: Tensor

    @property
    def local_rows(self) -> int:
        """Number of physical slots per rank, including padding."""
        return self.padded_rows // self.cp_size

    def to(self, device: torch.device | str) -> "SharedPrefixPlan":
        """Copy the global row maps to a device."""
        return _to(self, device)

    def pack(self, x: Tensor) -> Tensor:
        """Pack concatenated model inputs before applying any trainable layers.

        Never pack labels, advantages or loss masks. A shared final prompt row
        can predict different first response tokens on different trajectories.
        """
        if x.ndim == 0 or x.size(0) != self.logical_to_physical.numel():
            raise ValueError("Expected one model input per logical token.")
        pad = x.new_zeros((self.padded_rows - self.num_rows, *x.shape[1:]))
        return torch.cat((x.index_select(0, self.representatives.to(x.device)), pad))

    def restore(self, x: Tensor) -> Tensor:
        """Restore all logical rows, summing the branches' prefix gradients in backward."""
        if x.ndim == 0 or x.size(0) != self.padded_rows:
            raise ValueError("Expected all physical rows including CP padding.")
        return x.index_select(0, self.logical_to_physical.to(x.device))

    def local(self, rank: int, *, window_size: int, ratio: int) -> SharedPrefixShard:
        """Plan one rank's sliding windows, compression groups and fan-in on the host."""
        if self.parents.device.type != "cpu":
            raise ValueError("Construct CP shards on the host before moving metadata to a device.")
        if not 0 <= rank < self.cp_size or window_size < 1 or ratio not in (0, 4, 128):
            raise ValueError(
                "Expected a valid CP rank, positive window and DSv4 ratio 0, 4 or 128."
            )

        start = rank * self.local_rows
        stop = start + self.local_rows
        depths = self.depths[start:stop]
        rows = torch.arange(start, stop, device="cpu").masked_fill(depths < 0, -1)
        # The representative gives each query an address in its own unshared
        # path. Translating after slicing that path skips all sibling branches.
        logical = self.representatives[start:stop]
        path_starts = torch.zeros_like(rows)
        path_starts[: logical.numel()] = logical - depths[: logical.numel()]
        offsets = (depths + 1 - window_size).clamp_min(0)[:, None] + torch.arange(
            window_size, device="cpu"
        )
        valid = offsets <= depths[:, None]
        window = self.logical_to_physical[(path_starts[:, None] + offsets).masked_fill(~valid, 0)]
        window = window.masked_fill(~valid, -1)

        if ratio:
            owned = (depths >= 0) & ((depths + 1) % ratio == 0)
            max_visible = (int(depths.max()) + 1) // ratio
        else:
            owned = torch.zeros_like(rows, dtype=torch.bool)
            max_visible = 0
        entries = rows[owned]
        group_offsets = self.representatives[entries, None] + torch.arange(
            -ratio + 1, 1, device="cpu"
        )
        groups = self.logical_to_physical[group_offsets]
        previous = torch.full_like(groups, -1)
        needs_halo = torch.zeros_like(entries, dtype=torch.bool)
        if ratio == 4:
            has_previous = depths[owned] + 1 >= 2 * ratio
            previous[has_previous] = self.logical_to_physical[group_offsets[has_previous] - ratio]
            # A local predecessor is usable directly only when adjacent in the
            # compressor input. This also handles a fork inside a partial group.
            needs_halo = has_previous.clone()
            needs_halo[1:] &= previous[1:, -1] != entries[:-1]

        # Predecessors introduced here are used only for their projections.
        # Their own pooled outputs are discarded and must not cross a branch.
        slots = torch.arange(entries.numel(), device="cpu") + needs_halo.cumsum(0)
        count = entries.numel() + int(needs_halo.sum())
        compressor_rows = groups.new_empty((count, ratio))
        compressor_rows[slots] = groups
        compressor_rows[slots[needs_halo] - 1] = previous[needs_halo]
        group_ids = entries.new_zeros(count)
        if ratio:
            group_ids[slots] = depths[owned] // ratio
        positions = self.positions[compressor_rows[:, 0]] if ratio else entries

        # On each local run, later windows add only local rows to the first
        # window. The last query sees all compression candidates for the run.
        # Both unions are linear in the path lengths, even for large windows.
        starts, counts = path_starts[: logical.numel()].unique_consecutive(return_counts=True)
        limits = counts.cumsum(0)
        needed_window = _unique_rows(rows, window[limits - counts])
        needed = []
        if max_visible:
            ends = logical[limits - 1]
            for begin, end in zip(starts.tolist(), ends.tolist()):
                needed.append(self.logical_to_physical[begin + ratio - 1 : end + 1 : ratio])
        return SharedPrefixShard(
            rows=rows,
            depths=depths,
            positions=self.positions[start:stop],
            window=window,
            entries=entries,
            groups=groups,
            previous=previous,
            compressor_rows=compressor_rows,
            compressor_group_ids=group_ids,
            compressor_positions=positions,
            entry_slots=slots,
            needed_window=needed_window,
            needed_hidden=_unique_rows(needed_window, compressor_rows),
            needed_entries=_unique_rows(*needed) if needed else entries.new_empty(0),
            max_visible=max_visible,
            _path_starts=path_starts,
            _logical_to_physical=self.logical_to_physical,
        )


def _checked_columns(name: str, columns: Sequence[Tensor], lengths: tuple[int, ...]) -> None:
    if len(columns) != len(lengths):
        raise ValueError(f"{name} must have one tensor per trajectory.")
    for column, length in zip(columns, lengths):
        if (
            column.device.type != "cpu"
            or column.dtype not in _INTEGER_DTYPES
            or column.numel() == 0
            or column.shape != (length, *columns[0].shape[1:])
            or (name in ("tokens", "positions") and column.ndim != 1)
        ):
            raise ValueError(f"{name} requires matching integer CPU records for every token.")
        if name in ("positions", "routes") and (column < 0).any():
            raise ValueError(f"{name} cannot contain negative or missing values.")


def build_shared_prefix_plan(
    tokens: Sequence[Tensor],
    positions: Sequence[Tensor],
    prompt_lengths: Sequence[int],
    *,
    routes: Sequence[Tensor] | None,
    media: Sequence[Tensor] | None,
    cp_size: int = 1,
    alignment: int = 1,
) -> SharedPrefixPlan:
    """Build a plan from the exact execution records of a packed rollout bin.

    Each input has one CPU integer tensor per trajectory, including its response.
    Supply [T] token and position IDs. Routes must describe all replayed layers
    and experts in order. Media records must identify both the immutable media
    object and its row, including a separate sentinel for text. Pass None only
    for dense execution or text-only input, respectively.

    Share the common trunk until the first mismatch. Beyond the trunk share
    only complete, identical prompts, even if packing interleaves their samples.
    Responses stay distinct. Pad once to a multiple of alignment per CP rank.
    """
    cp_size, alignment = index(cp_size), index(alignment)
    if cp_size < 1 or alignment < 1:
        raise ValueError("CP size and alignment must be positive.")
    if not len(tokens) or len(tokens) != len(prompt_lengths):
        raise ValueError("Supply a nonempty group with one prompt length per trajectory.")
    lengths = tuple(t.numel() for t in tokens)
    prompts = tuple(index(n) for n in prompt_lengths)
    if any(not 0 <= n <= length for n, length in zip(prompts, lengths)):
        raise ValueError("Prompt lengths must be within their trajectories.")

    shared = min(prompts) if len(tokens) > 1 else 0
    equal = torch.ones(shared, dtype=torch.bool, device="cpu")
    for name, columns in (
        ("tokens", tokens),
        ("positions", positions),
        ("routes", routes),
        ("media", media),
    ):
        if columns is None:
            if name in ("routes", "media"):
                continue
            raise ValueError(f"Missing {name} for shared-prefix planning.")
        _checked_columns(name, columns, lengths)
        for column in columns[1:]:
            if shared:
                matches = column[:shared] == columns[0][:shared]
                equal &= matches.reshape(shared, -1).all(dim=1)
    different = (~equal).nonzero()
    if different.numel():
        shared = int(different[0, 0])

    logical, physical = 0, shared
    prefix = torch.arange(shared, device="cpu")
    representatives = [prefix]
    depths = [prefix]
    mapping = []
    # Length sorting may interleave multiple rollout groups. Compare the
    # entire prompt suffix, including its execution records. Byte keys use
    # exact equality, never a digest or a potentially stale group ID.
    seen: dict[tuple[bytes, ...], Tensor] = {}
    for i, (length, prompt) in enumerate(zip(lengths, prompts)):
        start = shared
        mapping.append(prefix)
        if prompt > shared:
            key = tuple(
                column[i][shared:prompt].long().numpy().tobytes()
                for column in (tokens, positions, routes, media)
                if column is not None
            )
            if key in seen:
                mapping.append(seen[key])
                start = prompt
            else:
                seen[key] = torch.arange(physical, physical + prompt - shared, device="cpu")
        tail = torch.arange(start, length, device="cpu")
        representatives.append(logical + tail)
        depths.append(tail)
        mapping.append(physical + tail - start)
        logical += length
        physical += length - start

    multiple = cp_size * alignment
    padding = -physical % multiple
    pad = prefix.new_full((padding,), -1)
    logical_to_physical = torch.cat(mapping)
    selected = torch.cat(representatives)
    depth = torch.cat(depths)
    parent = logical_to_physical[(selected - 1).clamp_min(0)].masked_fill(depth == 0, -1)
    return SharedPrefixPlan(
        shared_length=shared,
        num_rows=physical,
        padded_rows=physical + padding,
        cp_size=cp_size,
        logical_to_physical=logical_to_physical,
        representatives=selected,
        parents=torch.cat((parent, pad)),
        depths=torch.cat((depth, pad)),
        positions=torch.cat((torch.cat(tuple(positions)).long()[selected], pad)),
    )
