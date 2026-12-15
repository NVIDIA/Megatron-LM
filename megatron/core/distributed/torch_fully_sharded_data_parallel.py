# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

from typing import Optional, Set, Union

import torch

try:
    from torch.distributed import DeviceMesh
    from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard

    HAVE_FSDP = True
except ImportError:
    HAVE_FSDP = False

from torch.distributed import ProcessGroup

from megatron.core.fp8_utils import is_float8tensor

from .. import parallel_state, tensor_parallel
from ..models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from ..models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from ..transformer.transformer_config import TransformerConfig
from ..transformer.transformer_layer import TransformerLayer
from ..utils import to_local_if_dtensor
from .data_parallel_base import _BaseDataParallel
from .distributed_data_parallel_config import DistributedDataParallelConfig


class TorchFullyShardedDataParallel(_BaseDataParallel):
    """
    Enables fully sharded data parallelism by wrapping the given model with
    the PyTorch FSDP2 API:
    https://github.com/pytorch/torchtitan/blob/main/docs/fsdp.md
    To utilize this class, PyTorch version >= 2.4.0 is required.

    Args:
        config: Transformer config object.
        ddp_config: TorchDistributedDataParallel config object.
        module: Underlying model.
        sub_modules_to_wrap: Set of sub_modules to shard with FSDP.
            Parameters within each sub_module will be all-gathered just-in-time.
            The default set includes the following submodules derived from the
            GPT model architecture:
                TransformerLayer (all Transformer layers)
                LanguageModelEmbedding (initial embedding layer)
                RotaryEmbedding  (initial RoPE layer)
                tensor_parallel.ColumnParallelLinear (final output layer)

            User can set _fsdp_modules attribute on submodules to set additional
            submodules to shard with FSDP.
        process_group: Optional ProcessGroup to use for distributed operations.
            If None (default), the data parallel process group will be obtained from
            parallel_state.get_data_parallel_group(with_context_parallel=True).
    """

    def __init__(
        self,
        config: TransformerConfig,
        ddp_config: DistributedDataParallelConfig,
        module: torch.nn.Module,
        sub_modules_to_wrap: Set[torch.nn.Module] = {
            TransformerLayer,
            LanguageModelEmbedding,
            RotaryEmbedding,
            tensor_parallel.ColumnParallelLinear,
        },
        disable_bucketing: bool = False,
        process_group: Optional[ProcessGroup] = None,
    ):

        assert (
            HAVE_FSDP
        ), 'TorchFullyShardedDataParallel requires PyTorch >= 2.4.0 with FSDP 2 support.'

        ddp_config.finalize()
        super().__init__(config=config, module=module)

        if process_group is None:
            self.process_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
        else:
            self.process_group = process_group

        self.device_mesh = DeviceMesh.from_group(self.process_group, "cuda")
        kwargs = {
            "mesh": self.device_mesh,
            "reshard_after_forward": getattr(ddp_config, "reshard_after_forward", True),
        }
        divide_factor_setter = None
        force_sum = False
        if config.calculate_per_token_loss and self.process_group.size() > 1:
            if hasattr(FSDPModule, "set_gradient_divide_factor"):
                divide_factor_setter = "set_gradient_divide_factor"
            elif hasattr(FSDPModule, "set_reduce_scatter_divide_factor"):
                divide_factor_setter = "set_reduce_scatter_divide_factor"
            else:
                raise RuntimeError(
                    "Per-token loss requires a PyTorch FSDP2 version that supports setting "
                    "the gradient divide factor to 1.0."
                )
            force_sum = hasattr(FSDPModule, "set_force_sum_reduction_for_comms")
            if not force_sum:
                # In PyTorch 2.6/2.7, NCCL PreMulSum rejects BF16 and FSDP still
                # divides FP16 gradients by the group size despite the custom divisor.
                kwargs["mp_policy"] = MixedPrecisionPolicy(reduce_dtype=torch.float32)

        self.ddp_config = ddp_config

        def save_custom_attrs(module):
            custom_attrs = {}
            for name, param in module.named_parameters():
                attrs = vars(param)
                if is_float8tensor(param):
                    # disable fp8 transpose cache and perform transposing fp8 weights
                    # at each micro-batch because torch-FSDP doesn't recognize the
                    # micro-batch id, thus removing unnecessary memory stores
                    attrs['_fp8_attrs']['transpose_invalid'] = False
                    del attrs['_fp8_attrs']['transpose']
                # Mark this parameter as an FSDP2 parameter.
                attrs["is_torch_fsdp2_param"] = True
                custom_attrs[name] = {k: v for k, v in attrs.items()}
            return custom_attrs

        def restore_custom_attrs(module, custom_attrs):
            for name, param in module.named_parameters():
                if name in custom_attrs:
                    for attr_name, attr_value in custom_attrs[name].items():
                        setattr(param, attr_name, attr_value)

        # Save the custom attributes on Parameters before FSDP overwrites them.
        # See https://github.com/pytorch/pytorch/issues/136929.
        attrs = save_custom_attrs(self.module)

        # Local transformer implementation does not support ColumnParallelLinear.
        if config.transformer_impl == "local":
            sub_modules_to_wrap = [
                sub_module
                for sub_module in sub_modules_to_wrap
                if sub_module != tensor_parallel.ColumnParallelLinear
            ]
        sub_modules_to_wrap = set(sub_modules_to_wrap)
        for sub_module in self.module.modules():
            fsdp_modules = getattr(sub_module, "_fsdp_modules", [])
            for f in fsdp_modules:
                sub_modules_to_wrap.add(f)

        def shard_module(module):
            fully_shard(module, **kwargs)
            if divide_factor_setter is not None:
                # Sum each FSDP group's gradients; finalize_model_grads divides by global tokens.
                getattr(module, divide_factor_setter)(1.0)
                if force_sum:
                    module.set_force_sum_reduction_for_comms(True)

        prev_module = None
        for sub_module in self.module.modules():
            # Wrap individual submodules to fetch parameters just-in-time rather than
            # conservatively fetching all parameters at the start of each iteration.
            # See https://github.com/pytorch/pytorch/issues/114299.
            if any(
                isinstance(sub_module, sub_module_to_wrap)
                for sub_module_to_wrap in sub_modules_to_wrap
            ):
                shard_module(sub_module)

                # Explicitly set the FSDP backward prefetch schedule to prevent activation
                # recomputation from disrupting the automatically generated default schedule.
                if config.recompute_granularity is not None:
                    sub_module.set_modules_to_backward_prefetch(
                        [prev_module] if prev_module else []
                    )
                prev_module = sub_module

        # Wrap the root module as required by the FSDP API.
        # See https://github.com/pytorch/pytorch/issues/114299.
        shard_module(self.module)

        restore_custom_attrs(self.module, attrs)

    @torch.no_grad()
    def scale_gradients(self, scaling_factor: Union[float, torch.Tensor]) -> None:
        """Scale local gradient shards in place without changing DTensor placements."""
        if (
            isinstance(scaling_factor, torch.Tensor)
            and scaling_factor.is_cuda
            and scaling_factor.ndim == 0
        ):
            # A dimensioned factor preserves FP32 precision for FP16/BF16 gradients.
            scaling_factor = scaling_factor.reshape(1)

        for param in self.module.parameters():
            if param.grad is None:
                continue
            local_grad = to_local_if_dtensor(param.grad)
            if local_grad.ndim == 0:
                local_grad = local_grad.view(1)
            local_grad.mul_(scaling_factor)

    def finish_grad_sync(self, force_all_reduce=False):
        """
        Finishes grad sync (all-reduce or reduce-scatter) communication operations
        for all model gradients.

        When overlap_grad_reduce is set to True, waits for asynchronous communication
        calls to complete. When overlap_grad_reduce is set to False, calls synchronous
        communication ops.
        """
        super().finish_grad_sync()

    def load_state_dict(self, state_dict, strict=True):
        """
        No-op because tensors are already loaded in-place by
        `_load_base_checkpoint` with FSDP2."""
        pass
