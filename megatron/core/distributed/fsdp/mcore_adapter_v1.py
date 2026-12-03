# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""MCore adapter for the Megatron-FSDP v1 implementation."""

import logging
import random
from typing import Dict, List, Optional, Tuple, Type

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed import DeviceMesh

from megatron.core import parallel_state, tensor_parallel
from megatron.core.config_logger import has_config_logger_enabled, log_config_to_disk
from megatron.core.distributed.data_parallel_base import _BaseDataParallel
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.mamba_layer import MambaLayer
from megatron.core.transformer.experimental_attention_variant.dsa import DSAttention
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import MoETransformerLayer, TransformerLayer
from megatron.core.utils import is_te_min_version, log_single_rank

__all__ = ["FullyShardedDataParallelV1"]

try:
    import einops

    HAVE_EINOPS = True
except ImportError:
    HAVE_EINOPS = False

try:
    from megatron.core.distributed.fsdp.src.megatron_fsdp import (
        FSDPDistributedIndex,
        MegatronFSDP,
        MixedPrecisionPolicy,
    )
    from megatron.core.distributed.fsdp.src.megatron_fsdp.utils import (
        all_sharding_strategies_in,
        any_sharding_strategy_in,
    )

    HAVE_MEGATRON_FSDP = True
except ImportError as import_megatron_fsdp_error:
    IMPORT_MEGATRON_FSDP_ERROR = import_megatron_fsdp_error
    HAVE_MEGATRON_FSDP = False

logger = logging.getLogger(__name__)


def _get_default_fsdp_unit_modules(overlap_moe_expert_parallel_comm: bool) -> List[torch.nn.Module]:
    fsdp_unit_modules = [TransformerLayer, MoETransformerLayer, MambaLayer]

    if overlap_moe_expert_parallel_comm:
        return fsdp_unit_modules

    from megatron.core.models.bagel.transformer_mot_layer import MoTTransformerLayer
    from megatron.core.models.hybrid.layers.hybrid_hyper_connection import (
        HyperConnectionHybridLayer,
    )

    # The mHC hybrid wrapper runs its inner TransformerLayer's sublayer methods directly, not
    # through the inner layer's __call__, so unit hooks on the inner layer would never fire
    # (its weights would not be gathered under optim_grads_params, nor overwrite_main_grad
    # set). The wrapper is the module the stack calls: hook registration visits it before its
    # inner layer, makes it the unit and skips the inner layer as a submodule of a unit.
    return [*fsdp_unit_modules, MoTTransformerLayer, HyperConnectionHybridLayer]


class FullyShardedDataParallelV1(_BaseDataParallel):
    """
    Fully Sharded Data Parallel (FSDP) wrapper for the Megatron model.
    """

    # Module type registry (forked from Megatron-Bridge param_mapping utilities).
    _MODULE_TYPE_REGISTRY: Dict[str, set] = {
        "column": {
            "ColumnParallelLinear",
            "LinearCrossEntropyModule",
            "TEColumnParallelLinear",
            "TELayerNormColumnParallelLinear",
            "TEColumnParallelGroupedLinear",
            "VocabParallelEmbedding",
            "DotProductAttention",  # for attention sink only
            "TEDotProductAttention",  # for attention sink only
        },
        "row": {"RowParallelLinear", "TERowParallelLinear", "TERowParallelGroupedLinear"},
        "replicated": {
            # Normalization layers
            "TENorm",
            "FusedLayerNorm",
            "WrappedTorchNorm",
            "LayerNorm",
            "RMSNorm",
            "L2Norm",
            # Other non-parallel modules
            "IdentityOp",
            "TopKRouter",
        },
    }

    @staticmethod
    def _fine_grained_recurse_module_types(
        config: TransformerConfig, ddp_config: DistributedDataParallelConfig
    ) -> Tuple[Type[nn.Module], ...]:
        """Module classes needing ``parameters(recurse=True)`` for fine-grained hooks."""
        recurse_types: List[Type[nn.Module]] = []

        if config.dsa_indexer_weights_proj_output_dtype == "fp32":
            # BF16 calls linear_weights_proj as a module and uses its leaf FSDP hooks. FP32 invokes
            # custom autograd with the weight directly, and its forward readiness check cannot
            # provide a pre-backward unshard hook. Since DSAttention also calls the indexer method
            # directly, recurse from the enclosing DSAttention boundary for both passes.
            recurse_types.append(DSAttention)

        if config.overlap_moe_expert_parallel_comm and any_sharding_strategy_in(
            ddp_config, ["optim_grads_params"]
        ):
            # Lazy import to avoid circular chain.
            from megatron.core.transformer.moe.experts import TEGroupedMLP
            from megatron.core.transformer.moe.shared_experts import SharedExpertMLP

            recurse_types.extend((TEGroupedMLP, SharedExpertMLP))
        return tuple(recurse_types)

    def __init__(
        self,
        config: TransformerConfig,
        ddp_config: DistributedDataParallelConfig,
        module: torch.nn.Module,
        # This should be named fsdp_unit_module_types; the v1 name is retained for API
        # compatibility.
        fsdp_unit_modules: Optional[List[Type[torch.nn.Module]]] = None,
        disable_bucketing: bool = False,
        device: Optional[torch.device] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        if not HAVE_MEGATRON_FSDP:
            raise IMPORT_MEGATRON_FSDP_ERROR

        ddp_config.finalize()
        if (
            config.moe_virtual_expert_load_balance
            and getattr(config, "moe_megakernel_backend", None) != "mok"
        ):
            raise ValueError(
                "Megatron-FSDP v1 supports MoonEP only with the native MoK fixed-depth "
                "RSBF ZeRO-2 gradient and replica transport."
            )

        if getattr(config, "loop_architecture", "none") != "none":
            # A loop runs its core weights several times per microbatch: accumulate mode, fp32
            # gradient buckets and the other loop rules. Imported lazily: the guards module
            # imports model code.
            from megatron.core.transformer.loop.guards import validate_loop_fsdp_config

            validate_loop_fsdp_config(config, ddp_config)

        standard_mok_zero3 = False
        if getattr(config, "moe_megakernel_backend", None) == "mok":
            from megatron.core.transformer.loop.guards import (
                fixed_glm_mok_zero3,
                lockstep_rsbf_mok_zero2,
            )
            from megatron.core.transformer.moe.moe_layer import MoELayer

            standard_mok_zero3 = fixed_glm_mok_zero3(config, ddp_config)
            if not (standard_mok_zero3 or lockstep_rsbf_mok_zero2(config, ddp_config)):
                raise ValueError(
                    "MoK requires fixed-depth BF16 RSBF ZeRO-2 or fixed two-pass "
                    "standard GLM owner-only MXFP8 ZeRO-3"
                )
            for layer in module.modules():
                if isinstance(layer, MoELayer):
                    layer.megakernel_experts.bind_fsdp_weight_owners(
                        layer.experts, layer.shared_experts, sharded_weights=standard_mok_zero3
                    )

        if has_config_logger_enabled(config):
            log_config_to_disk(config, locals(), prefix=type(self).__name__)

        self.num_moe_experts = getattr(config, "num_moe_experts", None)

        self.ddp_config = ddp_config
        log_single_rank(
            logger,
            logging.INFO,
            f'Setting up DistributedDataParallel with config {self.ddp_config}',
        )
        self.mp_policy = MixedPrecisionPolicy(
            main_params_dtype=ddp_config.megatron_fsdp_main_params_dtype,
            main_grads_dtype=ddp_config.megatron_fsdp_main_grads_dtype,
            grad_comm_dtype=ddp_config.megatron_fsdp_grad_comm_dtype,
        )
        log_single_rank(
            logger,
            logging.INFO,
            f'Setting up Megatron-FSDP MixedPrecisionPolicy with config {self.mp_policy}',
        )

        self.megatron_fsdp_dist_index = self._init_dist_index(pg_collection)

        if config.gradient_accumulation_fusion:
            assert is_te_min_version("2.10"), (
                "Megatron-FSDP with gradient_accumulation_fusion requires "
                "Transformer Engine version 2.10 or higher."
            )

        self.bucket_size = self.ddp_config.bucket_size
        if disable_bucketing:
            self.bucket_size = None
        self.device = device if device else torch.device(f'cuda:{torch.cuda.current_device()}')

        if fsdp_unit_modules is not None:
            self.fsdp_unit_modules = fsdp_unit_modules
        else:
            # FSDP unit modules control the granularity of FSDP communications.
            # "optim": Reduce-scatter communication groups on the final microbatch.
            # "optim_grads": Additionally, RS communication groups on all microbatches.
            # "optim_grads_params": RS & AG communication groups on all microbatches.
            # Units are worth forming if either parameter class shards anything, so both
            # strategies have to be consulted.
            if not all_sharding_strategies_in(self.ddp_config, ["no_shard"]):
                self.fsdp_unit_modules = _get_default_fsdp_unit_modules(
                    config.overlap_moe_expert_parallel_comm
                )
            else:
                self.fsdp_unit_modules = []

        self._annotate_tensor_parallelism(module)

        if config.overlap_moe_expert_parallel_comm:
            if ddp_config.fsdp_double_buffer:
                assert ddp_config.fsdp_buffer_count >= 3, (
                    "1F1B overlap with persistent Megatron-FSDP communication buffers "
                    "requires fsdp_buffer_count >= 3. A backward/recompute unit, the "
                    "current forward unit, and its forward-prefetched successor can be "
                    "live concurrently."
                )
            assert config.cuda_graph_impl in ("none", "full_iteration"), (
                "1F1B overlap with FSDP does not support per-layer CUDA graphs "
                f"(cuda_graph_impl={config.cuda_graph_impl!r}). "
                "Use cuda_graph_impl='full_iteration' or disable CUDA graphs "
                "(cuda_graph_impl='none')."
            )

        if config.overlap_moe_expert_parallel_comm and any_sharding_strategy_in(
            ddp_config, ["optim_grads_params"]
        ):
            supported_fsdp_unit_modules = [TransformerLayer, MoETransformerLayer, MambaLayer]
            assert self.fsdp_unit_modules and all(
                module in supported_fsdp_unit_modules for module in self.fsdp_unit_modules
            ), (
                "EP overlap with FSDP currently requires fsdp_unit_modules "
                "to contain only supported MCore modules "
                f"{supported_fsdp_unit_modules}, "
                f"got {self.fsdp_unit_modules}."
            )
        super().__init__(
            config=config,
            module=MegatronFSDP(
                ddp_config=ddp_config,
                mixed_precision_policy=self.mp_policy,
                module=module,
                fsdp_unit_modules=self.fsdp_unit_modules,
                disable_bucketing=disable_bucketing,
                device=self.device,
                dist_index=self.megatron_fsdp_dist_index,
                calculate_per_token_loss=config.calculate_per_token_loss,
                init_model_with_meta_device=config.init_model_with_meta_device,
                # EP overlap schedule calls sub-modules directly instead of
                # TransformerLayer.forward(), so fine-grained hooks are needed
                # to manage _training_state and all-gather each sub-module's
                # parameters individually.  This applies to all sharding
                # strategies (not only optim_grads_params) because the hooks
                # also maintain per-module training-state bookkeeping that the
                # gradient-reduction pipeline relies on.
                enable_fine_grained_param_gather_hook=(
                    (
                        config.fp8_recipe == "mxfp8"
                        and ddp_config.fp8_param_gather
                        and not standard_mok_zero3
                    )
                    or config.overlap_moe_expert_parallel_comm
                    or self.ddp_config.megatron_fsdp_enable_fine_grained_param_gather
                ),
                enable_fine_grained_param_gather_backward_hook=(
                    config.overlap_moe_expert_parallel_comm
                    and any_sharding_strategy_in(ddp_config, ["optim_grads_params"])
                ),
                fine_grained_recurse_module_types=self._fine_grained_recurse_module_types(
                    config, ddp_config
                ),
            ),
        )
        self.param_and_grad_buffer = self.module.param_and_grad_buffer
        self.no_sync = self.module.no_sync
        self.start_param_sync = self.module.start_param_sync
        self.start_grad_sync = self.module.start_grad_sync
        self.finish_grad_sync = self.module.finish_grad_sync
        self.scale_gradients = self.module.scale_gradients
        self.zero_grad_buffer = self.module.zero_grad_buffer
        self.broadcast_params = self.module.broadcast_params
        self.synchronize_param_gather = self.module.synchronize_param_gather
        self.module.state_dict_for_save_checkpoint = self.module.state_dict
        self.state_dict_for_save_checkpoint = self.state_dict
        self.module.config = config

        self.sync_rng_states_across_tp_group()

    def load_state_dict(self, state_dict, strict=True):
        """
        Load the state dictionary into the module.
        """
        custom_state_dict = {}
        for key, value in state_dict.items():
            if self.config.fp8 and key.endswith('._extra_state'):
                # Skip extra state keys
                continue
            custom_state_dict[f"module.{key}"] = value

        if self.config.fp8 or self.config.gated_linear_unit:
            strict = False
            log_single_rank(
                logger,
                logging.WARNING,
                "Loading state_dict with strict=False due to fp8 configuration. "
                "This is expected as some keys may not match exactly.",
            )

        self.module.load_state_dict(custom_state_dict, strict=strict)

    def _detect_parallelism_type(self, param_name: str, module: nn.Module) -> Optional[str]:
        """
        Infer tensor-parallelism type for a parameter under a given module
        (forked from Megatron-Bridge).

        Returns:
            "column", "row", or "replicated" if a type can be inferred, else None.
        """
        module_type = type(module).__name__

        # Handle fused modules like TELayerNormColumnParallelLinear
        # These modules have both column-parallel weights (weight, bias)
        # and replicated layer norm weights (layer_norm_weight, layer_norm_bias)
        if module_type == "TELayerNormColumnParallelLinear":
            # Check the actual parameter name to determine the correct parallelism type
            if param_name.endswith("layer_norm_weight") or param_name.endswith("layer_norm_bias"):
                return "replicated"
            # All other parameters (weight, bias) are column-parallel
            return "column"

        # Check registry first
        for parallelism, types in self._MODULE_TYPE_REGISTRY.items():
            if module_type in types:
                if parallelism == "row" and "bias" in param_name:
                    return "replicated"
                return parallelism

        # Fallback to inspecting module attributes
        if hasattr(module, "tensor_model_parallel"):
            if not module.tensor_model_parallel:
                return "replicated"

            # Check partition dimension
            partition_dim = getattr(module, "partition_dim", None)
            if partition_dim == 0:
                return "column"
            elif partition_dim == 1:
                if "bias" in param_name:
                    return "replicated"
                return "row"

        # Fallback for normalization layers
        if any(norm in module_type for norm in ["Norm", "Normalization"]):
            return "replicated"

        # Check parallel_mode for TELinear
        if module_type == "TELinear":
            if module.parallel_mode == "column":
                return "column"
            elif module.parallel_mode == "row":
                if "bias" in param_name:
                    return "replicated"
                return "row"
            else:
                return "replicated"

        return None

    def _annotate_tensor_parallelism(self, root_module: nn.Module) -> None:
        """Annotate parameters under root_module with inferred tensor-parallel metadata.

        Each parameter that can be classified will get a `_tensor_parallel_mode` attribute
        set to one of: "column", "row", or "replicated".
        """
        for submodule in root_module.modules():
            for name, param in submodule.named_parameters(recurse=False):
                detected_type = self._detect_parallelism_type(name, submodule)
                if detected_type is not None:
                    setattr(param, "_tensor_parallel_mode", detected_type)

    def _init_dist_index(self, pg_collection):
        """
        Initialize the distributed index for the module.
        """
        enable_hsdp = self.ddp_config.num_distributed_optimizer_instances > 1
        if pg_collection is None:
            tp_group = parallel_state.get_tensor_model_parallel_group()
            expt_tp_group = parallel_state.get_expert_tensor_parallel_group()
            if enable_hsdp:
                dp_cp_group = parallel_state.get_data_parallel_group(
                    with_context_parallel=True, partial_data_parallel=True
                )
                outer_fsdp_group = parallel_state.get_inter_distributed_optimizer_instance_group()
                hybrid_fsdp_group = parallel_state.get_data_parallel_group(
                    with_context_parallel=True, partial_data_parallel=False
                )
                expt_dp_group = parallel_state.get_expert_data_parallel_group(
                    partial_expert_data_parallel=True
                )
                hybrid_fsdp_expt_group = parallel_state.get_expert_data_parallel_group(
                    partial_expert_data_parallel=False
                )
                ep_group = parallel_state.get_expert_model_parallel_group()
            else:
                dp_cp_group = parallel_state.get_data_parallel_group(
                    with_context_parallel=True, partial_data_parallel=False
                )
                outer_fsdp_group = None
                hybrid_fsdp_group = None
                expt_dp_group = parallel_state.get_expert_data_parallel_group()
                ep_group = parallel_state.get_expert_model_parallel_group()
        else:
            tp_group = getattr(pg_collection, 'tp', None)
            expt_tp_group = getattr(pg_collection, 'expt_tp', None)
            if enable_hsdp:
                dp_cp_group = pg_collection.intra_dp_cp
                outer_fsdp_group = pg_collection.inter_dist_opt
                hybrid_fsdp_group = pg_collection.dp_cp
                # This has not been tested yet.
                expt_dp_group = getattr(pg_collection, 'intra_expt_dp', None)
                hybrid_fsdp_expt_group = getattr(pg_collection, 'expt_dp', None)
                ep_group = getattr(pg_collection, 'ep', None)
            else:
                dp_cp_group = pg_collection.dp_cp
                outer_fsdp_group = None
                hybrid_fsdp_group = None
                expt_dp_group = getattr(pg_collection, 'expt_dp', None)
                ep_group = getattr(pg_collection, 'ep', None)

        if tp_group is None:
            single_rank_group = dist.new_group(ranks=[dist.get_rank()])
            tp_group = single_rank_group

        if expt_tp_group is None:
            single_rank_group = dist.new_group(ranks=[dist.get_rank()])
            expt_tp_group = single_rank_group

        # Extract AG groups from pg_collection for explicit passing
        dp_cp_ag = getattr(pg_collection, 'dp_cp_ag', None) if pg_collection is not None else None
        expt_dp_ag = (
            getattr(pg_collection, 'expt_dp_ag', None) if pg_collection is not None else None
        )

        if enable_hsdp:
            if self.num_moe_experts is not None:
                expt_mesh = _get_hsdp_tp_mesh(
                    outer_fsdp_group, expt_dp_group, expt_tp_group, ep_size=ep_group.size()
                )
                expt_device_mesh = DeviceMesh.from_group(
                    [outer_fsdp_group, expt_dp_group, expt_tp_group],
                    device_type="cuda",
                    mesh=expt_mesh.tolist(),
                    mesh_dim_names=["outer_fsdp_dp", "dp_cp", "tp"],
                )
            else:
                expt_device_mesh = None
            mesh = _get_hsdp_tp_mesh(outer_fsdp_group, dp_cp_group, tp_group)
            dist_index = FSDPDistributedIndex(
                hsdp_outer_dp_shard=self.ddp_config.outer_dp_sharding_strategy != "no_shard",
                device_mesh=DeviceMesh.from_group(
                    [outer_fsdp_group, dp_cp_group, tp_group],
                    device_type="cuda",
                    mesh=mesh.tolist(),
                    mesh_dim_names=["outer_fsdp_dp", "dp_cp", "tp"],
                ),
                dp_outer_dim="outer_fsdp_dp",  # Use Hybrid FSDP!
                dp_shard_dim="dp_cp",
                tp_dim="tp",
                hybrid_fsdp_group=hybrid_fsdp_group,
                hybrid_fsdp_expt_group=hybrid_fsdp_expt_group,
                expt_device_mesh=expt_device_mesh,
                fsdp_group_ag=dp_cp_ag,
                expt_fsdp_group_ag=expt_dp_ag,
            )
        else:
            if self.num_moe_experts is not None:
                expt_mesh = _get_dp_tp_mesh(expt_dp_group, expt_tp_group, ep_size=ep_group.size())
                expt_device_mesh = DeviceMesh.from_group(
                    [expt_dp_group, expt_tp_group],
                    device_type="cuda",
                    mesh=expt_mesh.tolist(),
                    mesh_dim_names=["dp_cp", "tp"],
                )
            else:
                expt_device_mesh = None

            mesh = _get_dp_tp_mesh(dp_cp_group, tp_group)
            dist_index = FSDPDistributedIndex(
                device_mesh=DeviceMesh.from_group(
                    [dp_cp_group, tp_group],
                    device_type="cuda",
                    mesh=mesh.tolist(),
                    mesh_dim_names=["dp_cp", "tp"],
                ),
                dp_shard_dim="dp_cp",
                tp_dim="tp",
                expt_device_mesh=expt_device_mesh,
                fsdp_group_ag=dp_cp_ag,
                expt_fsdp_group_ag=expt_dp_ag,
            )

        self.tp_group = tp_group

        return dist_index

    def stop_communication(self):
        """
        Stop communication for the module.
        """
        self.module.synchronize_gradient_reduce()
        self.module.synchronize_param_gather()

    def sync_rng_states_across_tp_group(self):
        """
        Synchronize the tensor parallel random number generator states.
        """
        if self.tp_group.size() <= 1:
            return

        if self.tp_group.rank() == 0:
            broadcast_list = [_get_rng_state_dict()]
        else:
            broadcast_list = [None]
        torch.distributed.broadcast_object_list(broadcast_list, group=self.tp_group, group_src=0)
        _load_rng_state_dict(broadcast_list[0])


def _get_hsdp_tp_mesh(outer_fsdp_dp_group, dp_cp_group, tp_group, ep_size=1):
    assert HAVE_EINOPS, "einops is not installed. Please install it with `pip install einops`."
    world_size = dist.get_world_size()

    mesh = einops.rearrange(
        torch.arange(world_size),
        "(outer_fsdp_dp fsdp ep tp) -> ep outer_fsdp_dp fsdp tp",
        outer_fsdp_dp=outer_fsdp_dp_group.size(),
        tp=tp_group.size(),
        ep=ep_size,
    )

    mesh_fsdp_ranks = einops.rearrange(
        mesh,
        'ep outer_fsdp_dp fsdp tp -> (outer_fsdp_dp ep tp) fsdp',
        tp=tp_group.size(),
        fsdp=dp_cp_group.size(),
        ep=ep_size,
    )
    fsdp_group_ranks = dist.get_process_group_ranks(dp_cp_group)
    assert _check_mesh_ranks_and_group_ranks_are_consistent(mesh_fsdp_ranks, fsdp_group_ranks), (
        f"[Megatron-FSDP] FSDP ranks in the mesh {mesh_fsdp_ranks} "
        f"do not match the ranks in the FSDP group {fsdp_group_ranks}."
    )

    mesh_tp_ranks = einops.rearrange(
        mesh,
        'ep outer_fsdp_dp fsdp tp -> (outer_fsdp_dp fsdp ep) tp',
        tp=tp_group.size(),
        fsdp=dp_cp_group.size(),
    )
    tp_group_ranks = dist.get_process_group_ranks(tp_group)
    assert _check_mesh_ranks_and_group_ranks_are_consistent(mesh_tp_ranks, tp_group_ranks), (
        f"[Megatron-FSDP] Tensor Parallel ranks in the mesh {mesh_tp_ranks} "
        f"do not match the ranks in the TP group {tp_group_ranks}."
    )

    mesh_outer_fsdp_dp_ranks = einops.rearrange(
        mesh,
        'ep outer_fsdp_dp fsdp tp -> (fsdp ep tp) outer_fsdp_dp',
        tp=tp_group.size(),
        fsdp=dp_cp_group.size(),
        ep=ep_size,
    )
    outer_fsdp_dp_group_ranks = dist.get_process_group_ranks(outer_fsdp_dp_group)
    assert _check_mesh_ranks_and_group_ranks_are_consistent(
        mesh_outer_fsdp_dp_ranks, outer_fsdp_dp_group_ranks
    ), (
        f"[Megatron-FSDP] Outer FSDP Data Parallel ranks in the mesh {mesh_outer_fsdp_dp_ranks} "
        f"do not match the ranks in the Outer FSDP DP group {outer_fsdp_dp_group_ranks}."
    )

    # Exclude the expert parallel dimension
    rank = dist.get_rank()
    dp_tp_meshes = [per_ep_mesh for per_ep_mesh in mesh if rank in per_ep_mesh.reshape(-1).tolist()]
    assert (
        len(dp_tp_meshes) == 1
    ), f"[Megatron-FSDP] Current rank {rank} is not unique in the mesh ranks {mesh.tolist()}."
    assert (
        len(dp_tp_meshes[0].reshape(-1).tolist())
        == outer_fsdp_dp_group.size() * dp_cp_group.size() * tp_group.size()
    ), (
        f"[Megatron-FSDP] DP-TP mesh size {len(dp_tp_meshes[0].reshape(-1).tolist())} "
        f"does not match the expected size"
        f"{outer_fsdp_dp_group.size() * dp_cp_group.size() * tp_group.size()}."
    )
    return dp_tp_meshes[0]


def _get_dp_tp_mesh(dp_cp_group, tp_group, ep_size=1):
    assert HAVE_EINOPS, "einops is not installed. Please install it with `pip install einops`."
    world_size = dist.get_world_size()

    tp_size = dist.get_world_size(tp_group) if tp_group is not None else 1
    # TODO: Supports configurable (dp, cp, ep, tp) order.
    mesh = einops.rearrange(
        torch.arange(world_size),
        "(dp_cp ep tp) -> ep dp_cp tp",
        dp_cp=dp_cp_group.size(),
        tp=tp_size,
        ep=ep_size,
    )

    mesh_dp_ranks = einops.rearrange(mesh, 'ep dp_cp tp -> (ep tp) dp_cp', dp_cp=dp_cp_group.size())
    dp_cp_group_ranks = dist.get_process_group_ranks(dp_cp_group)
    assert _check_mesh_ranks_and_group_ranks_are_consistent(mesh_dp_ranks, dp_cp_group_ranks), (
        f"[Megatron-FSDP] Data Parallel ranks in the mesh {mesh_dp_ranks} "
        f"do not match the ranks in the DP group {dp_cp_group_ranks}."
    )

    mesh_tp_ranks = einops.rearrange(mesh, 'ep dp_cp tp -> (dp_cp ep) tp', tp=tp_size)
    tp_group_ranks = dist.get_process_group_ranks(tp_group)
    assert _check_mesh_ranks_and_group_ranks_are_consistent(mesh_tp_ranks, tp_group_ranks), (
        f"[Megatron-FSDP] Tensor Parallel ranks in the mesh {mesh_tp_ranks} "
        f"do not match the ranks in the TP group {tp_group_ranks}."
    )

    # Exclude the expert parallel dimension
    rank = dist.get_rank()
    dp_tp_meshes = [per_ep_mesh for per_ep_mesh in mesh if rank in per_ep_mesh.reshape(-1).tolist()]
    assert (
        len(dp_tp_meshes) == 1
    ), f"[Megatron-FSDP] Current rank {rank} is not unique in the mesh ranks {mesh.tolist()}."
    assert len(dp_tp_meshes[0].reshape(-1).tolist()) == dp_cp_group.size() * tp_group.size(), (
        f"[Megatron-FSDP] DP-TP mesh size {len(dp_tp_meshes[0].reshape(-1).tolist())} "
        f"does not match expected size {dp_cp_group.size() * tp_group.size()}."
    )

    return dp_tp_meshes[0]


def _check_mesh_ranks_and_group_ranks_are_consistent(mesh_ranks, group_ranks):
    current_rank = dist.get_rank()
    current_ranks = list(filter(lambda ranks: current_rank in ranks, mesh_ranks.tolist()))
    assert len(current_ranks) == 1, (
        f"[Megatron-FSDP] Current rank {current_rank} is not unique in "
        f"the mesh ranks {mesh_ranks.tolist()}."
    )
    assert sorted(current_ranks[0]) == sorted(group_ranks), (
        f"[Megatron-FSDP] Current rank {current_rank} in the mesh ranks "
        f"{mesh_ranks.tolist()} does not match the group ranks {group_ranks}."
    )
    return sorted(current_ranks[0]) == sorted(group_ranks)


def _get_rng_state_dict():
    rng_state_dict = {
        'random_rng_state': random.getstate(),
        'np_rng_state': np.random.get_state(),
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state': torch.cuda.get_rng_state(),
        'rng_tracker_states': tensor_parallel.get_cuda_rng_tracker().get_states(),
    }
    return rng_state_dict


def _load_rng_state_dict(rng_state_dict):
    random.setstate(rng_state_dict['random_rng_state'])
    np.random.set_state(rng_state_dict['np_rng_state'])
    torch.set_rng_state(rng_state_dict['torch_rng_state'])
    torch.cuda.set_rng_state(rng_state_dict['cuda_rng_state'])
    tensor_parallel.get_cuda_rng_tracker().set_states(rng_state_dict['rng_tracker_states'])
