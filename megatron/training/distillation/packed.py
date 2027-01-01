# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Map cached token rows through the canonical packed batch producer's indices."""

from dataclasses import dataclass, field

import torch


def unflatten_logit_samples(tensor: torch.Tensor, sample_length: int) -> torch.Tensor:
    """Recover sample columns in historical flattened packed microbatches."""
    if tensor.ndim != 3 or sample_length <= 0 or tensor.size(0) % sample_length:
        raise ValueError("Cached logits do not match the original dataset sample length")
    if tensor.size(0) == sample_length:
        return tensor
    samples_per_column = tensor.size(0) // sample_length
    return (
        tensor.reshape(samples_per_column, sample_length, tensor.size(1), tensor.size(2))
        .permute(1, 2, 0, 3)
        .reshape(sample_length, -1, tensor.size(2))
        .contiguous()
    )


@dataclass
class PackedLogitsLayout:
    """An IO view of a producer mapping, preserving original input storage slots.

    IDM source slots are logical tokens. SFT source slots include its original
    physical padding; only new producer padding marked -1 is discarded. Source
    boundaries must describe that original storage, not a CP-padded target view.
    """

    source_indices: torch.Tensor
    cu_seqlens: torch.Tensor
    sample_length: int
    batch_size: int
    local_cpu_indices: torch.Tensor | None = None
    _cp_rank: int = field(default=0, init=False, repr=False)

    @classmethod
    def from_batch(cls, cp_batch, pg_collection, *, batch_size: int, for_student: bool):
        """Bind the boundary view's source map without reconstructing a CP policy."""
        params = cp_batch.get_packed_seq_params()
        maps = cp_batch.source_token_indices
        if params is None or maps is None or params.tokens_per_sample is None:
            raise ValueError(
                "Packed cached logits require producer source indices and sample width"
            )
        indices = maps[cp_batch.boundary_layout]
        group = (
            params.cp_group if params.cp_group is not None else getattr(pg_collection, "cp", None)
        )
        size, rank = (1, 0) if group is None else (group.size(), group.rank())
        if indices.ndim != 2 or indices.size(0) != size:
            raise ValueError("Packed cached logits producer topology does not match its CP group")
        boundaries = getattr(cp_batch, "source_cu_seqlens", None)
        if boundaries is None:
            boundaries = params.cu_seqlens_q
        if params.tokens_per_sample <= 0 or batch_size <= 0:
            raise ValueError("Packed cached logits require positive sample width and batch size")
        source_count = getattr(cp_batch, "source_token_count", None)
        if source_count is None and boundaries.device.type == "cpu":
            source_count = int(boundaries[-1])
        if source_count is not None and source_count != params.tokens_per_sample * batch_size:
            raise ValueError("Packed producer source length does not match its dataset sample rows")
        result = cls(
            indices,
            boundaries.squeeze(),
            params.tokens_per_sample,
            batch_size,
            indices[rank].detach().cpu() if for_student else None,
        )
        result._cp_rank = rank
        return result

    @property
    def local_indices(self) -> torch.Tensor:
        """Current CP rank's CPU mapping, shared by target values, IDs and tails."""
        if self.local_cpu_indices is None:
            self.local_cpu_indices = self.source_indices[self._cp_rank].detach().cpu()
        return self.local_cpu_indices

    def select(self, tensor: torch.Tensor, fill_value=0) -> torch.Tensor:
        """Select producer-local rows, retaining pinned host staging when present."""
        pinned = tensor.device.type == "cpu" and tensor.is_pinned()
        tensor = unflatten_logit_samples(tensor, self.sample_length)
        if tensor.size(1) != self.batch_size:
            raise ValueError("Cached packed samples do not match this producer batch")
        full = tensor.reshape(-1, 1, tensor.size(-1))
        indices = self.local_indices.to(device=full.device, dtype=torch.int64)
        # The producer numbers source tokens sample-major; cached [L, B, K]
        # storage is sequence-major. Translate indices instead of copying all rows.
        selected = indices.clamp_min(0)
        selected = selected.remainder(self.sample_length) * self.batch_size + selected.div(
            self.sample_length, rounding_mode="floor"
        )
        shape = (indices.numel(), 1, full.size(-1))
        if pinned:
            result = torch.empty(shape, dtype=tensor.dtype, pin_memory=True)
            torch.index_select(full, 0, selected, out=result)
        else:
            result = full.index_select(0, selected)
        return result.masked_fill_((indices < 0).view(-1, 1, 1), fill_value)

    def restore(self, shards: list[torch.Tensor]) -> torch.Tensor:
        """Restore original sample columns, retaining pre-existing SFT padding slots."""
        received = torch.cat(shards, dim=0)
        indices = self.source_indices.flatten().to(device=received.device, dtype=torch.int64)
        if received.size(0) != indices.numel() or received.size(1) != 1:
            raise ValueError("Cached packed output shape disagrees with its producer indices")
        valid = indices >= 0
        full = received.new_zeros((self.sample_length * self.batch_size, 1, received.size(-1)))
        full.index_copy_(0, indices[valid], received[valid])
        return unflatten_logit_samples(full, self.sample_length)

    def sample_boundaries(self) -> torch.Tensor:
        """Return original source-storage document boundaries per dataset sample."""
        boundaries = self.cu_seqlens.detach().cpu()
        rows = []
        for sample in range(self.batch_size):
            start, end = sample * self.sample_length, (sample + 1) * self.sample_length
            row = boundaries[(boundaries >= start) & (boundaries <= end)] - start
            if row.numel() < 2 or row[0] != 0 or row[-1] != self.sample_length:
                raise ValueError("Packed boundaries must preserve dataset sample boundaries")
            rows.append(row)
        width = max(row.numel() for row in rows)
        return torch.stack(
            [
                torch.cat((row, row.new_full((width - row.numel(),), self.sample_length)))
                for row in rows
            ]
        )
