# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MCore optimizer wrapper for experimental Megatron-FSDP v2."""

from functools import partial
from typing import Any, Callable, List, Optional, override

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from ..config_logger import has_config_logger_enabled, log_config_to_disk
from ..dist_checkpointing.mapping import ShardedStateDict
from ..distributed.fsdp.src.megatron_fsdp.experimental import init_optimizer_state
from ..distributed.fsdp.src.megatron_fsdp.experimental.optimizer import OptimizerStateHostOffload
from ..distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import (
    get_containing_parameter_group,
    sync_model_weights_from_main_weights,
)
from ..transformer.fsdp_dtensor_checkpoint import get_global_unique_param_name
from ..transformer.module import MegatronModule, param_is_not_shared
from ..utils import is_te_min_version
from .grad_scaler import MegatronGradScaler
from .optimizer import ChainedOptimizer, MixedPrecisionOptimizer
from .optimizer_config import OptimizerConfig
from .param_norm_constraints import get_param_norm_recipe

try:
    from transformer_engine.pytorch.optimizers import multi_tensor_applier, multi_tensor_l2norm
except ImportError:
    _te_l2_norm = None
else:
    _te_l2_norm = partial(multi_tensor_applier, multi_tensor_l2norm)


def count_replication(parameter: torch.nn.Parameter) -> int:
    """Return how many ranks hold an identical copy of ``parameter``'s local gradient shard.

    A sharded mesh axis holds disjoint pieces that must all be counted; a replicated
    axis holds identical copies that must be counted once, so a gradient statistic
    summed over the grad-stats group has to divide by this. The layout comes from the
    buffer that owns the finalized gradient.
    """
    parameter_group = get_containing_parameter_group(parameter)
    if not parameter_group.has_finalized_gradients():
        raise RuntimeError(
            "MFSDP v2 gradient is not finalized when gradient statistics are taken; "
            "its outer reduction must run first."
        )
    buffer = parameter_group.pre_optimizer_main_grad
    replication = 1
    for axis, placement in enumerate(buffer.placements):
        if placement.is_replicate():
            replication *= buffer.mesh.size(axis)
    return replication


class FullyShardedOptimizer(MixedPrecisionOptimizer):
    """MCore optimizer wrapper for MFSDP-owned sharded parameters and gradients.

    MFSDP v2 owns the optimizer-facing parameter and gradient shards directly.
    Unlike :class:`DistributedOptimizer`, this wrapper does not build DDP
    param-and-grad-buffer range maps or allocate separate main-parameter shards.
    It preserves MCore's mixed-precision optimizer step contract while making
    MFSDP-specific storage operations explicit.
    """

    # Gradient replication must be counted by this wrapper even when chained
    # optimizers share the same final reduction group.
    requires_individual_grad_stats = True

    @override
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        config: OptimizerConfig,
        grad_scaler: Optional[MegatronGradScaler],
        init_state_fn: Callable,
        model_chunks: List[MegatronModule],
    ) -> None:
        """Initialize the MFSDP optimizer wrapper.

        Args:
            optimizer: Base optimizer such as Adam or SGD.
            config: Optimizer configuration.
            grad_scaler: Optional loss scaler. Currently unsupported for MFSDP v2,
                but accepted to match the MCore optimizer construction contract.
            init_state_fn: Function used to initialize optimizer state.
            model_chunks: MFSDP v2 model chunks optimized by this wrapper.
        """
        FullyShardedOptimizer._validate_config(config, model_chunks)
        if has_config_logger_enabled(config):
            log_config_to_disk(config, locals(), prefix=type(self).__name__)
        if grad_scaler is not None:
            raise ValueError("MFSDP v2 does not currently support loss scaling.")

        super().__init__(optimizer, config, grad_scaler, init_state_fn)
        self.model_chunks = model_chunks
        self.ddp_config = self.model_chunks[0].ddp_config
        for model_chunk in self.model_chunks:
            if self.ddp_config != model_chunk.ddp_config:
                raise ValueError("All MFSDP v2 model chunks must share the same ddp_config.")
        self.is_stub_optimizer = optimizer is None
        self._casted_grads = []
        # Main weights and optimizer state live on the host from zero_grad() (the start of a
        # training step, after any checkpoint load) until the end of the step's backward. The
        # first update waits for the copies back, so they overlap the gradient norm and clipping.
        self._host_offload = (
            OptimizerStateHostOffload(optimizer)
            if self.ddp_config.megatron_fsdp_offload_optimizer_state and optimizer is not None
            else None
        )
        if self._host_offload is not None:
            # Start the reload when the step's backward work has been enqueued, so the copies
            # overlap the last gradient reductions instead of delaying the optimizer step.
            for model_chunk in self.model_chunks:
                if hasattr(model_chunk, "register_pre_grad_sync_hook"):
                    model_chunk.register_pre_grad_sync_hook(self._host_offload.prefetch)
        # Offloads (one per training step) after which to release the cached memory: through
        # the CUDA graph capture step.
        graph_config = self.model_chunks[0].config
        self._offloads_releasing_cache = 1 + (
            graph_config.cuda_graph_warmup_steps + 1
            if graph_config.cuda_graph_impl != "none"
            else 0
        )
        # Each parameter's globally unique checkpoint name, mirroring
        # :class:`DistributedOptimizer`'s ``param_to_name``. Keyed by parameter because that
        # is the direction the checkpoint path resolves, and because the optimizer names each
        # parameter once: a tied parameter is one ``nn.Parameter`` with one state entry, and
        # its several FQNs are the model state dict's business, not this map's.
        parameters = self.get_parameters()
        if not is_te_min_version("2.18.0"):
            # Include the empty local shards filtered out of older TE optimizers.
            parameters = []
            for model_chunk in self.model_chunks:
                for param in model_chunk.parameters():
                    if param.requires_grad:
                        parameters.append(param)
        self._param_to_fqn: dict[torch.nn.Parameter, str] = {
            param: get_global_unique_param_name(self.model_chunks, param) for param in parameters
        }

    @staticmethod
    def _validate_config(config: OptimizerConfig, model_chunks: List[MegatronModule]) -> None:
        """Validate the MFSDP v2 optimizer support contract."""
        # Multiple model chunks are allowed: VPP shares a single FsdpContext across
        # chunks, and FullyShardedOptimizer optimizes every chunk's parameters together.
        if not model_chunks:
            raise ValueError("MFSDP v2 requires at least one model chunk.")
        if config.use_distributed_optimizer:
            raise ValueError("MFSDP v2 currently requires use_distributed_optimizer=False.")
        if config.loss_scale is not None:
            raise ValueError("MFSDP v2 does not currently support loss scaling.")
        if config.fp16:
            raise ValueError(
                "MFSDP v2 does not currently support FP16 training because FP16 triggers "
                "loss unscale."
            )
        if config.overlap_param_gather_with_optimizer_step:
            raise ValueError("MFSDP v2 does not support optimizer-step parameter-gather overlap.")
        if config.optimizer_cpu_offload:
            raise ValueError("MFSDP v2 does not currently support optimizer CPU offload.")
        if config.use_layer_wise_distributed_optimizer:
            raise ValueError(
                "MFSDP v2 does not currently support layer-wise distributed optimizer."
            )
        # MFSDP v2 rebinds parameters without the word-embedding marker, as v1 does.
        if get_param_norm_recipe(config) is not None:
            raise ValueError("embedding_min_norm is not supported with Megatron FSDP")

    @override
    def state_dict(self):
        """Return optimizer state.

        Deliberately unsupported: MFSDP v2 checkpoints through :meth:`sharded_state_dict`,
        and Megatron-FSDP always runs with ``--ckpt-format fsdp_dtensor`` (see
        ``validate_args``), so nothing reaches this accessor. Forwarding the wrapped
        optimizer's state here would only produce a checkpoint that silently drops the
        cross-rank resharding metadata.
        """
        raise NotImplementedError(
            "MFSDP v2 optimizer checkpointing goes through sharded_state_dict "
            "(--ckpt-format fsdp_dtensor)."
        )

    def _param_to_group_meta(self) -> dict[str, Any]:
        """Map each locally-owned parameter's FQN to its param-group hyperparameters.

        Only the parameters this rank's optimizer owns appear, which is exactly what both
        ends need: on save DCP unions the (non-tensor) entries written by all ranks, and on
        load each rank reads back the entries of the parameters it owns. The base optimizer
        (TE FusedAdam) tracks ``step`` per group rather than per parameter, so ``step``
        round-trips here rather than in the per-parameter state.
        """
        return {
            self._param_to_fqn[param]: {
                key: value for key, value in group.items() if key != "params"
            }
            for group in self.optimizer.param_groups
            for param in group["params"]
        }

    def _add_empty_shard_state(self, state_by_fqn: dict[str, Any]) -> None:
        """Add checkpoint placeholders for empty shards omitted by TE < 2.18.

        Uneven-DTensor preprocessing needs matching state keys on every rank of
        a parameter's mesh. Gather the keys within each dense or expert-DP mesh.
        """
        local_keys = {
            fqn: sorted(key for key, value in state.items() if isinstance(value, DTensor))
            for fqn, state in state_by_fqn.items()
        }
        parameters_by_mesh: dict[DeviceMesh, list[DTensor]] = {}
        for param in self._param_to_fqn:
            if isinstance(param, DTensor):
                parameters_by_mesh.setdefault(param.device_mesh, []).append(param)

        # Keep collectives on overlapping dense and expert-DP meshes in a common order.
        for mesh in sorted(
            parameters_by_mesh, key=lambda mesh: (tuple(mesh.mesh.flatten().tolist()), mesh.shape)
        ):
            parameters = parameters_by_mesh[mesh]
            fqns = {self._param_to_fqn[param] for param in parameters}
            mesh_keys = {fqn: local_keys[fqn] for fqn in fqns if fqn in local_keys}
            sharded_dims = sorted(
                {
                    axis
                    for param in parameters
                    for axis, placement in enumerate(param.placements)
                    if isinstance(placement, Shard) and mesh.size(axis) > 1
                }
            )
            for axis in sharded_dims:
                group = mesh.get_group(axis)
                gathered: list[Any] = [None] * torch.distributed.get_world_size(group)
                torch.distributed.all_gather_object(gathered, mesh_keys, group=group)
                mesh_keys = {fqn: keys for rank in gathered for fqn, keys in rank.items()}
            for param in parameters:
                fqn = self._param_to_fqn[param]
                if fqn not in state_by_fqn and fqn in mesh_keys:
                    state_by_fqn[fqn] = {key: torch.zeros_like(param) for key in mesh_keys[fqn]}

    def _param_groups_from_group_meta(
        self, param_to_group_meta: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Rebuild FQN-keyed torch param groups matching this rank's current optimizer.

        Iterating ``self.optimizer.param_groups`` preserves the current parameter order
        within each group, which is what :meth:`torch.optim.Optimizer.load_state_dict` uses
        to map the checkpoint's FQN-keyed state onto parameter tensors.
        """
        param_groups = []
        for group in self.optimizer.param_groups:
            fqns = [self._param_to_fqn[param] for param in group["params"]]
            missing = [fqn for fqn in fqns if fqn not in param_to_group_meta]
            if missing:
                raise ValueError(
                    f"Parameters {missing} are missing from the checkpoint's "
                    "param_to_group_meta; the checkpoint's optimizer param groups do not "
                    "match this model."
                )
            # Every parameter of a group carries that group's hyperparameters, so read them
            # from the first one.
            hyperparameters = param_to_group_meta[fqns[0]] if fqns else {}
            # The rest of the group must agree. They will not if the checkpoint grouped the
            # parameters differently -- say a weight-decay or decoupled-lr rule changed and a
            # parameter moved between groups -- in which case applying the first parameter's
            # hyperparameters to the whole group would silently restore the wrong lr, weight
            # decay and step. :class:`DistributedOptimizer` raises on the same mismatch.
            disagreeing = [fqn for fqn in fqns if param_to_group_meta[fqn] != hyperparameters]
            if disagreeing:
                raise ValueError(
                    f"Parameters {disagreeing} carry different param-group hyperparameters "
                    f"than {fqns[0]} does, but are in one group in this optimizer; the "
                    "checkpoint's optimizer param groups do not match this model."
                )
            param_groups.append({"params": fqns, **hyperparameters})
        return param_groups

    @override
    def load_state_dict(self, state_dict: ShardedStateDict) -> None:
        """Load optimizer state produced by :meth:`sharded_state_dict`.

        By the time this runs DCP has already written the checkpoint's tensors into the
        resting optimizer-state DTensors in place, since ``sharded_state_dict(is_loading=True)``
        exposed them as the load destinations. What is left is to restore the param-group
        hyperparameters (including the group-level ``step``) and re-bind the FQN-keyed state
        to the current parameters, mirroring the Megatron-FSDP branch of
        :meth:`DistributedOptimizer.load_state_dict`.
        """
        self.reload_offloaded_state()
        param_groups = self._param_groups_from_group_meta(state_dict["param_to_group_meta"])
        # A chain shares one FQN-keyed checkpoint, so take only this optimizer's parameters.
        state = {}
        for group in param_groups:
            for fqn in group["params"]:
                if fqn in state_dict["state"]:
                    state[fqn] = state_dict["state"][fqn]
        self.optimizer.load_state_dict({"state": state, "param_groups": param_groups})

    @override
    def sharded_state_dict(
        self,
        model_sharded_state_dict: ShardedStateDict,
        is_loading: bool = False,
        metadata: Optional[dict] = None,
    ) -> ShardedStateDict:
        """Build the ``fsdp_dtensor`` sharded optimizer state dict.

        The layout mirrors :meth:`DistributedOptimizer.sharded_param_state_fsdp_dtensor`, so
        v1 and v2 write the same on-disk format::

            {"state": {fqn: {"exp_avg": DTensor, "exp_avg_sq": DTensor}},
             "param_to_group_meta": {fqn: {...group hyperparameters...}}}

        That is also why the FQNs come from ``get_global_unique_param_name`` instead of
        torch's :func:`~torch.distributed.checkpoint.state_dict.get_optimizer_state_dict`,
        whose names are the plain ``named_parameters`` ones rather than MCore's PP/EP-unique
        checkpoint names.

        Args:
            model_sharded_state_dict: Accepted for interface parity; the optimizer state is
                read from the wrapped optimizer directly.
            is_loading: Whether the state dict will be filled by a load. If so, the optimizer
                state is materialized first so the load has DTensors to write into.
            metadata: Accepted for interface parity; the ``fsdp_dtensor`` format takes no
                sharding options.

        Returns:
            The optimizer state dict, in the ``fsdp_dtensor`` format described above.
        """
        # The returned DTensors are read (save) or written (load) in place later.
        self.reload_offloaded_state()
        if is_loading:
            init_optimizer_state(self.optimizer)

        state_by_fqn = {
            self._param_to_fqn[param]: param_state
            for param, param_state in self.optimizer.state.items()
        }
        if not is_te_min_version("2.18.0"):
            self._add_empty_shard_state(state_by_fqn)
        return {"state": state_by_fqn, "param_to_group_meta": self._param_to_group_meta()}

    @override
    def get_grad_norm(self):
        """Compute the global gradient L2 norm from each owning buffer's layout.

        MFSDP v2 buffers record how gradients are distributed, and the
        dense and expert gradients do not share a device mesh: with EP=2 over eight
        ranks the dense gradients live on all eight while the expert gradients live on
        the four-rank expert-DP stripe. Reading each owning buffer's layout keeps the
        norm correct without assuming a single mesh for all of them.

        Each rank contributes ``||local||^2`` divided by the product of its replicated
        mesh-axis sizes. A sharded axis holds disjoint pieces that must all be added; a
        replicated axis holds identical copies that must be counted once. Summing that
        over the grad-stats group is then exact, because every shard is held by exactly
        one rank in that group.

        ``get_grad_norm_fp32`` cannot do this: ``get_main_grads_for_grad_norm``
        replaces each DTensor with ``grad._local_tensor`` before it runs, so
        ``get_data_parallel_group_if_dtensor`` always sees plain tensors, returns None,
        and the layout is gone by the time the norm is taken.
        """
        return self._get_grad_norm(self.get_parameters())

    @override
    def get_dsa_split_grad_norms(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the DSA indexer and non-indexer gradient norms like ``get_grad_norm``.

        The base implementation goes through ``get_grad_norm_fp32``, which requires every
        DTensor gradient to share one mesh; the non-indexer half mixes dense and expert
        gradients.
        """
        indexer_params, non_indexer_params = self.get_dsa_split_parameters()
        return self._get_grad_norm(indexer_params), self._get_grad_norm(non_indexer_params)

    def _get_grad_norm(self, parameters: List[torch.nn.Parameter]) -> torch.Tensor:
        """Global gradient L2 norm of ``parameters``; see ``get_grad_norm``."""
        total_norm_squared = torch.zeros(
            (), dtype=torch.float32, device=torch.cuda.current_device()
        )
        # One batch per dtype: the kernel dispatches on the first tensor and returns one FP32 norm.
        fused_grads_by_dtype: dict[torch.dtype, list[torch.Tensor]] = {
            torch.float32: [],
            torch.bfloat16: [],
            torch.float16: [],
        }
        for parameter in parameters:
            # Match MegatronOptimizer's shared-parameter filtering so pipeline-shared
            # weights are not counted more than once.
            if not param_is_not_shared(parameter):
                continue
            # MFSDP v2 reduces into parameter.grad; it never populates decoupled_grad,
            # which is a v1 param-and-grad-buffer concept.
            grad = parameter.grad
            if grad is None:
                continue
            replication = count_replication(parameter)
            local_grad = grad.to_local()
            numel = local_grad.numel()
            if not numel:
                continue
            fused_batch = fused_grads_by_dtype.get(local_grad.dtype)
            # A replicated shard needs its own divisor; the fused kernel returns one unweighted
            # norm for the batch. TE before 2.17 also indexes elements with a signed 32-bit int:
            # https://github.com/NVIDIA/TransformerEngine/commit/5d1dddfe23971a776d8cde9c1e942040b9171cb2
            if (
                _te_l2_norm is not None
                and replication == 1
                and fused_batch is not None
                and local_grad.device == total_norm_squared.device
                and local_grad.is_contiguous()
                and numel < 2**31
            ):
                fused_batch.append(local_grad)
            else:
                total_norm_squared += local_grad.float().pow(2).sum() / replication

        if _te_l2_norm is not None:
            for fused_batch in fused_grads_by_dtype.values():
                if not fused_batch:
                    continue
                unused_overflow_flag = torch.zeros(
                    1, dtype=torch.int32, device=total_norm_squared.device
                )
                local_norm, _ = _te_l2_norm(unused_overflow_flag, [fused_batch], False)
                total_norm_squared += local_norm.reshape(()).square()

        torch.distributed.all_reduce(
            total_norm_squared,
            op=torch.distributed.ReduceOp.SUM,
            group=self.get_grad_stats_parallel_group(),
        )
        return total_norm_squared.sqrt()

    @override
    def count_zeros(self) -> float:
        """Count zero gradient entries using each owning buffer's layout.

        ``count_zeros_fp32`` has the same single-mesh assumption as the grad-norm path,
        and additionally rejects the combination of a Megatron-FSDP parameter with a
        DTensor-derived data-parallel group. Counting here keeps MFSDP v2 off that path,
        and matches how ``get_grad_norm`` reduces: each rank contributes its own shard,
        divided by the size of any replicated mesh axis, summed over the grad-stats group.
        """
        total_zeros = torch.zeros((), dtype=torch.float32, device=torch.cuda.current_device())
        for parameter in self.get_parameters():
            grad = parameter.grad
            if grad is None:
                continue
            replication = count_replication(parameter)
            local_grad = grad.to_local()
            if local_grad.numel() > 0:
                zeros = local_grad.numel() - torch.count_nonzero(local_grad)
                total_zeros += zeros.float() / replication

        torch.distributed.all_reduce(
            total_zeros,
            op=torch.distributed.ReduceOp.SUM,
            group=self.get_grad_stats_parallel_group(),
        )
        return total_zeros.item()

    @override
    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear optimizer-visible sharded grads."""
        # install_sharded_grads() binds .grad to a persistent main_grad view from
        # Python during backward, and graph replay re-executes only GPU kernels. So
        # unbinding here is never undone on a replayed step: .grad stays None, the
        # optimizer skips every parameter, and the run silently stops training with
        # a 0.0 grad norm. Zero in place to keep the binding alive.
        #
        # Overriding rather than asserting: ChainedOptimizer forwards its own True
        # default positionally, so set_to_none is always True here regardless of
        # caller intent, and an assert would fire on every graphed step.
        if any(model_chunk.config.cuda_graph_impl != "none" for model_chunk in self.model_chunks):
            set_to_none = False

        # A skipped update never reaches step_with_ready_grads(), so restore the casts here too.
        self._restore_model_grads()
        if not self.is_stub_optimizer:
            self.optimizer.zero_grad(set_to_none=set_to_none)
        if self._host_offload is not None:
            # Every chained optimizer has stepped and the compute weights are refreshed.
            self._host_offload.offload()
            # The freed storages return to the caching allocator's default pool, where CUDA
            # graph private pools and NCCL (lazily created communicators) cannot use them.
            # Those allocate during the first steps (graph warmup and capture, first use of
            # each communicator); afterwards the default pool reuses the freed memory, so
            # stop emptying the cache, which would unmap and remap it every step.
            if self._offloads_releasing_cache > 0:
                self._offloads_releasing_cache -= 1
                torch.cuda.empty_cache()

        if not is_te_min_version("2.18.0"):
            # Older TE omits empty local shards, so clear their gradients through the model.
            for model_chunk in self.model_chunks:
                model_chunk.zero_grad(set_to_none=set_to_none)

    def _copy_model_grads_to_main_grads(self) -> None:
        """Install optimizer-compatible gradients for non-precision-aware optimizers."""
        if self.config.use_precision_aware_optimizer:
            return

        assert not self._casted_grads
        for parameter in self.get_parameters():
            if parameter.grad is None:
                continue
            if parameter.grad.dtype == parameter.data.dtype:
                continue

            original_grad = parameter.grad
            parameter.grad = None
            parameter.grad_dtype = parameter.data.dtype
            parameter.grad = original_grad.to(dtype=parameter.data.dtype)
            self._casted_grads.append((parameter, original_grad))

    @override
    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Step the optimizer and restore MFSDP gradient dtypes."""
        self.reload_offloaded_state()
        success = super().step_with_ready_grads()
        self._restore_model_grads()
        return success

    @override
    def prepare_grads(self) -> bool:
        """Start reloading offloaded state, then prepare gradients as usual.

        The gradient norm and clipping that follow read only gradients, so they do not wait
        for the copies; ``step_with_ready_grads()`` does. Parameters of one FSDP parameter
        group can belong to different chained optimizers (for example Muon for matrices and
        Adam for the rest), which share that group's main weights, so the first update waits
        for every optimizer's reload (see ``OptimizerStateHostOffload.reload``).
        """
        if self._host_offload is not None:
            self._host_offload.prefetch()
        return super().prepare_grads()

    def reload_offloaded_state(self) -> None:
        """Bring host-offloaded main weights and optimizer state back to the GPU.

        Updates and checkpointing call this; the next zero_grad() offloads them again.
        """
        if self._host_offload is not None:
            self._host_offload.reload()

    def _restore_model_grads(self) -> None:
        """Undo _copy_model_grads_to_main_grads() and restore the MFSDP gradient dtypes."""
        for parameter, original_grad in self._casted_grads:
            parameter.grad = None
            parameter.grad_dtype = original_grad.dtype
            parameter.grad = original_grad
        self._casted_grads.clear()

    def _copy_main_params_to_model_params(self) -> None:
        """Refresh MFSDP V2 compute weights after updating optimizer weights."""
        sync_model_weights_from_main_weights(self.get_parameters())

    def _copy_model_params_to_main_params(self, state_dict=None) -> None:
        """No-op: model loads already write into MFSDP v2's main weights."""


class FullyShardedChainedOptimizer(ChainedOptimizer):
    """Chains FullyShardedOptimizers, whose states share one FQN-keyed checkpoint.

    Each member owns disjoint parameters, so their ``fsdp_dtensor`` states merge into one mapping,
    and on load each member selects its own FQNs from it.
    """

    @override
    def sharded_state_dict(
        self, model_sharded_state_dict: ShardedStateDict, is_loading: bool = False, **kwargs
    ) -> ShardedStateDict:
        self._synchronize_steps()
        sharded_state_dict = {"state": {}, "param_to_group_meta": {}}
        for optimizer in self.chained_optimizers:
            optim_state_dict = optimizer.sharded_state_dict(
                model_sharded_state_dict, is_loading, **kwargs
            )
            for key, value in optim_state_dict.items():
                sharded_state_dict[key].update(value)
        return sharded_state_dict

    @override
    def load_state_dict(self, state_dict):
        for optimizer in self.chained_optimizers:
            optimizer.load_state_dict(state_dict)
        self._synchronize_steps()
