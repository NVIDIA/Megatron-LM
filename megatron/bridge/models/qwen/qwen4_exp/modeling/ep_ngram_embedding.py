# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/models/qwen/modeling_qwen4_exp/ep_ngram_embedding.py
# Source license: Apache-2.0.

"""Frozen EP-sharded lookup for Qwen3.8's concatenated padded n-gram table.

The owner/request/return all-to-all protocol and forked shard initialization are
adapted from Megatron-LM PR #7553, commit 1ce7e86a073c18bcb6ea2ca5542c91e270d06a12,
``megatron/core/models/engram/distributed_embedding.py``:
https://github.com/NVIDIA/Megatron-LM/pull/7553
https://github.com/NVIDIA/Megatron-LM/blob/1ce7e86a073c18bcb6ea2ca5542c91e270d06a12/megatron/core/models/engram/distributed_embedding.py. Unlike that trainable,
multitable implementation, this module preserves one logical ``weight`` and has
no embedding backward or tensor-parallel reduction.
"""

from __future__ import annotations

import atexit
import logging
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor, nn

if TYPE_CHECKING:
    from megatron.core.dist_checkpointing.mapping import ShardedStateDict
    from megatron.core.transformer.transformer_config import TransformerConfig

logger = logging.getLogger(__name__)

_ENGRAM_CPU_POOL: ThreadPoolExecutor | None = None
_ENGRAM_CPU_POOL_PID: int | None = None
_ENGRAM_CPU_POOL_LOCK = threading.Lock()
_ENGRAM_OFFLOAD_THREADS = 8


def _shutdown_engram_cpu_pool() -> None:
    global _ENGRAM_CPU_POOL, _ENGRAM_CPU_POOL_PID
    pool = _ENGRAM_CPU_POOL
    _ENGRAM_CPU_POOL = None
    _ENGRAM_CPU_POOL_PID = None
    if pool is not None:
        pool.shutdown(wait=False)


def _get_engram_cpu_pool(num_workers: int) -> ThreadPoolExecutor:
    global _ENGRAM_CPU_POOL, _ENGRAM_CPU_POOL_PID
    pid = os.getpid()
    if _ENGRAM_CPU_POOL is not None and _ENGRAM_CPU_POOL_PID == pid:
        return _ENGRAM_CPU_POOL
    with _ENGRAM_CPU_POOL_LOCK:
        if _ENGRAM_CPU_POOL is None or _ENGRAM_CPU_POOL_PID != pid:
            _ENGRAM_CPU_POOL = ThreadPoolExecutor(
                max_workers=num_workers, thread_name_prefix="engram_lookup"
            )
            _ENGRAM_CPU_POOL_PID = pid
            atexit.register(_shutdown_engram_cpu_pool)
        return _ENGRAM_CPU_POOL


def _empty_host(shape: tuple[int, ...], dtype: torch.dtype, pin: bool) -> Tensor:
    if pin and torch.cuda.is_available():
        try:
            return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        except RuntimeError as exc:
            logger.warning(
                "FrozenEPNgramEmbedding pin_memory failed (%s); falling back to pageable RAM.", exc
            )
    return torch.empty(shape, dtype=dtype, device="cpu")


def _to_host(weight_data: Tensor, pin: bool, dtype: torch.dtype | None = None) -> Tensor:
    target_dtype = weight_data.dtype if dtype is None else dtype
    want_pin = bool(pin) and torch.cuda.is_available()
    already_host = weight_data.device.type == "cpu" and weight_data.dtype == target_dtype
    if already_host and (not want_pin or weight_data.is_pinned()):
        return weight_data
    if already_host and want_pin:
        try:
            pinned = torch.empty(
                weight_data.shape, dtype=target_dtype, device="cpu", pin_memory=True
            )
            pinned.copy_(weight_data)
            return pinned
        except RuntimeError as exc:
            logger.warning(
                "FrozenEPNgramEmbedding pin_memory failed (%s); falling back to pageable RAM.", exc
            )
            return weight_data
    host = _empty_host(tuple(weight_data.shape), target_dtype, pin=want_pin)
    host.copy_(weight_data)
    return host


def _parallel_cpu_index_select(weight: Tensor, req_view: Tensor, val_view: Tensor) -> None:
    n_recv = int(req_view.numel())
    if n_recv == 0:
        return
    effective_workers = max(1, _ENGRAM_OFFLOAD_THREADS // max(1, torch.get_num_threads()))
    if effective_workers <= 1 or n_recv < 2048:
        torch.index_select(weight, 0, req_view, out=val_view)
        return
    pool = _get_engram_cpu_pool(effective_workers)
    chunk = (n_recv + effective_workers - 1) // effective_workers
    futs = []
    for start in range(0, n_recv, chunk):
        end = min(start + chunk, n_recv)
        futs.append(
            pool.submit(torch.index_select, weight, 0, req_view[start:end], out=val_view[start:end])
        )
    for fut in futs:
        fut.result()


class FrozenEPNgramEmbedding(nn.Module):
    """Shard one frozen padded table by rows over an explicit expert group.

    The caller computes hashes on full sequences, then slices sequence-parallel
    token positions before lookup. Every EP member must call forward in the same
    order, including members with no local requests. Expert-DP groups replicate
    a row shard; dense TP ranks are not additional checkpoint replicas.
    """

    def __init__(
        self,
        config: TransformerConfig,
        num_embeddings: int,
        embedding_dim: int,
        *,
        init_method: Callable[[Tensor], None],
        ep_group: dist.ProcessGroup,
        expt_dp_group: dist.ProcessGroup,
        offload_to_cpu: bool = False,
        pin_memory: bool = True,
    ) -> None:
        super().__init__()
        if not dist.is_initialized() or ep_group is None or expt_dp_group is None:
            raise ValueError(
                "Frozen EP embedding requires explicit initialized EP and expert-DP groups"
            )
        if config.expert_tensor_parallel_size != 1:
            raise ValueError("Frozen EP embedding requires expert_tensor_parallel_size=1")
        self.config = config
        self.ep_group = self.sharding_group = ep_group
        self.expt_dp_group = expt_dp_group
        self.ep_rank = dist.get_rank(ep_group)
        self.ep_size = dist.get_world_size(ep_group)
        if self.ep_rank < 0 or dist.get_rank(expt_dp_group) < 0:
            raise ValueError("This rank must belong to both embedding process groups")
        if type(num_embeddings) is not int or num_embeddings <= 0 or num_embeddings % self.ep_size:
            raise ValueError("Padded n-gram table rows must be positive and divisible by EP size")
        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError("Embedding dimension must be positive")
        self.num_embeddings = self.global_num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.local_num_embeddings = num_embeddings // self.ep_size
        self.row_start = self.ep_rank * self.local_num_embeddings
        self.row_end = self.row_start + self.local_num_embeddings
        self.offload_to_cpu = bool(offload_to_cpu)
        self.pin_memory = bool(pin_memory)
        self._compute_device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        device = (
            torch.device("cpu")
            if (config.use_cpu_initialization or self.offload_to_cpu)
            else self._compute_device
        )
        self.weight = nn.Parameter(
            torch.empty(
                (self.local_num_embeddings, embedding_dim), dtype=config.params_dtype, device=device
            ),
            requires_grad=False,
        )
        # DDP broadcasts frozen parameters too: only expert-DP peers share this shard.
        self.weight.allreduce = False
        self.weight.is_embedding_or_output_parameter = True
        if config.perform_initialization and not self.weight.is_meta:
            self._initialize_weight(init_method)
        if self.offload_to_cpu and not self.weight.is_meta:
            self.weight.data = _to_host(self.weight.data, self.pin_memory)

    def _clear_offload_cache(self, *, clear_req: bool = False) -> None:
        prev_event = getattr(self, "_engram_val_h2d_event", None)
        if prev_event is not None:
            prev_event.synchronize()
            self._engram_val_h2d_event = None
        self._engram_val_cpu = None
        if clear_req:
            self._engram_req_cpu = None
            self._engram_pin_failed = False

    def _set_weight_tensor(self, tensor: Tensor) -> None:
        if self.weight.is_meta != tensor.is_meta:
            param = nn.Parameter(tensor, requires_grad=False)
            param.allreduce = False
            param.is_embedding_or_output_parameter = True
            self.weight = param
        else:
            self.weight.data = tensor

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True):
        if not getattr(self, "offload_to_cpu", False):
            return super()._apply(fn, recurse=recurse)
        if recurse:
            for module in self.children():
                module._apply(fn)
        # Probe fn on a 0-element tensor so model.cuda() / model.to() never stages the full
        # offloaded n-gram shard on GPU VRAM before moving it back to host memory.
        probe_device = (
            self.weight.device
            if self.weight.is_meta
            else getattr(self, "_compute_device", self.weight.device)
        )
        probe = fn(torch.empty(0, dtype=self.weight.dtype, device=probe_device))
        target_dtype = probe.dtype
        pin = getattr(self, "pin_memory", True)
        if probe.is_meta:
            if not self.weight.is_meta or self.weight.dtype != target_dtype:
                self._clear_offload_cache(clear_req=True)
                self._set_weight_tensor(
                    torch.empty(self.weight.shape, dtype=target_dtype, device="meta")
                )
        else:
            prev_compute_dev = getattr(self, "_compute_device", None)
            self._compute_device = probe.device
            dtype_changed = self.weight.dtype != target_dtype
            dev_changed = prev_compute_dev != probe.device
            if dtype_changed or dev_changed:
                self._clear_offload_cache(clear_req=dev_changed)
            if self.weight.is_meta:
                self._set_weight_tensor(_empty_host(tuple(self.weight.shape), target_dtype, pin))
            elif (
                self.weight.device.type != "cpu"
                or dtype_changed
                or (pin and torch.cuda.is_available() and not self.weight.is_pinned())
            ):
                self._set_weight_tensor(_to_host(self.weight.data, pin, dtype=target_dtype))
        for key, buf in self._buffers.items():
            if buf is not None:
                self._buffers[key] = fn(buf)
        return self

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        prev_dtype = self.weight.dtype
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if getattr(self, "offload_to_cpu", False):
            if self.weight.dtype != prev_dtype or self.weight.is_meta:
                self._clear_offload_cache()
            if not self.weight.is_meta:
                pin = getattr(self, "pin_memory", True)
                if self.weight.device.type != "cpu" or (
                    pin and torch.cuda.is_available() and not self.weight.is_pinned()
                ):
                    self.weight.data = _to_host(self.weight.data, pin)
            self.weight.requires_grad_(False)
            self.weight.allreduce = False
            self.weight.is_embedding_or_output_parameter = True

    def _initialize_weight(self, init_method: Callable[[Tensor], None]) -> None:
        """Initialize without advancing the caller's CPU or local CUDA RNG stream."""
        seed = (torch.initial_seed() + 100003 * self.global_num_embeddings + self.ep_rank) % (2**63)
        devices = [self.weight.device.index] if self.weight.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(self.weight.device):
                    torch.cuda.manual_seed(seed)
            init_method(self.weight)

    @torch.no_grad()
    def forward(self, row_ids: Tensor) -> Tensor:
        """Return exact table rows in the input order, with shape ``[*ids.shape, D]``.

        A validation bit travels with each peer's request count, so an invalid
        rank fails the whole EP group before any request/value exchange. This
        shares the existing count exchange rather than adding an all-reduce.
        Duplicate IDs and zero counts are retained; no reduction changes values.
        """
        offload = getattr(self, "offload_to_cpu", False)
        compute_dev = (
            getattr(self, "_compute_device", self.weight.device) if offload else self.weight.device
        )
        valid_metadata = (
            row_ids.dtype == torch.int64
            and row_ids.device == compute_dev
            and not self.weight.requires_grad
        )
        rows = (
            row_ids.reshape(-1)
            if valid_metadata
            else torch.empty(0, dtype=torch.int64, device=compute_dev)
        )
        invalid = ((rows < 0) | (rows >= self.global_num_embeddings)).any()
        invalid = invalid | (not valid_metadata)
        owners = torch.div(rows, self.local_num_embeddings, rounding_mode="floor").clamp(
            0, self.ep_size - 1
        )
        counts = torch.bincount(owners, minlength=self.ep_size)
        sent_counts = torch.stack((counts, invalid.to(torch.int64).expand_as(counts)), dim=1)
        received_counts = torch.empty_like(sent_counts)
        if self.ep_size > 1:
            dist.all_to_all_single(received_counts, sent_counts, group=self.ep_group)
        else:
            received_counts.copy_(sent_counts)
        sent, received = torch.stack((sent_counts, received_counts)).tolist()
        if any(row[1] for row in received):
            raise ValueError(
                "Frozen EP lookup requires frozen weight and device-local int64 IDs in the global row range"
            )
        send_splits = [row[0] for row in sent]
        recv_splits = [row[0] for row in received]
        order = torch.argsort(owners, stable=True)
        requests = (
            rows.index_select(0, order) - owners.index_select(0, order) * self.local_num_embeddings
        )
        n_recv = sum(recv_splits)
        received_requests = requests.new_empty(n_recv)
        if self.ep_size > 1:
            dist.all_to_all_single(
                received_requests,
                requests.contiguous(),
                output_split_sizes=recv_splits,
                input_split_sizes=send_splits,
                group=self.ep_group,
            )
        else:
            received_requests.copy_(requests)
        if offload:
            pin = (
                bool(getattr(self, "pin_memory", True))
                and compute_dev.type == "cuda"
                and torch.cuda.is_available()
            )
            pin_failed = getattr(self, "_engram_pin_failed", False) if pin else False
            if not pin:
                self._engram_pin_failed = False
            req_cpu = getattr(self, "_engram_req_cpu", None)
            if (
                req_cpu is None
                or req_cpu.numel() < n_recv
                or (req_cpu.is_pinned() != pin and not pin_failed)
            ):
                cap = max(int(n_recv * 1.25), 1024)
                req_cpu = _empty_host((cap,), torch.int64, pin)
                if pin and not req_cpu.is_pinned():
                    self._engram_pin_failed = True
                    pin_failed = True
                self._engram_req_cpu = req_cpu
            req_view = req_cpu[:n_recv]
            req_view.copy_(received_requests, non_blocking=False)

            prev_event = getattr(self, "_engram_val_h2d_event", None)
            if prev_event is not None:
                prev_event.synchronize()
                self._engram_val_h2d_event = None

            val_cpu = getattr(self, "_engram_val_cpu", None)
            if (
                val_cpu is None
                or val_cpu.shape[0] < n_recv
                or val_cpu.dtype != self.weight.dtype
                or (val_cpu.is_pinned() != pin and not pin_failed)
            ):
                cap = max(int(n_recv * 1.25), 1024)
                val_cpu = _empty_host((cap, self.embedding_dim), self.weight.dtype, pin)
                if pin and not val_cpu.is_pinned():
                    self._engram_pin_failed = True
                self._engram_val_cpu = val_cpu
            val_view = val_cpu[:n_recv]
            _parallel_cpu_index_select(self.weight, req_view, val_view)
            local_values = val_view.to(compute_dev, non_blocking=True)
            if compute_dev.type == "cuda":
                h2d_event = torch.cuda.Event()
                h2d_event.record(torch.cuda.current_stream(compute_dev))
                self._engram_val_h2d_event = h2d_event
            returned = torch.empty(
                (rows.numel(), self.embedding_dim), dtype=self.weight.dtype, device=compute_dev
            )
        else:
            local_values = self.weight.index_select(0, received_requests)
            returned = self.weight.new_empty((rows.numel(), self.embedding_dim))
        if self.ep_size > 1:
            dist.all_to_all_single(
                returned,
                local_values.contiguous(),
                output_split_sizes=send_splits,
                input_split_sizes=recv_splits,
                group=self.ep_group,
            )
        else:
            returned.copy_(local_values)
        output = torch.empty_like(returned)
        output.index_copy_(0, order, returned)
        return output.view(*row_ids.shape, self.embedding_dim)

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None
    ) -> ShardedStateDict:
        """Keep the original single-table logical key with EP rows and EDP replicas."""
        from megatron.core.dist_checkpointing.mapping import ShardedTensor

        del metadata
        if sorted(axis for axis, _, _ in sharded_offsets) != list(range(len(sharded_offsets))):
            raise ValueError("Only prepended sharded offsets are supported for the n-gram table")
        key = f"{prefix}weight"
        return {
            key: ShardedTensor.from_rank_offsets(
                key,
                self.weight,
                *sharded_offsets,
                (len(sharded_offsets), self.ep_rank, self.ep_size),
                replica_id=(0, 0, dist.get_rank(self.expt_dp_group)),
                prepend_axis_num=len(sharded_offsets),
            )
        }
