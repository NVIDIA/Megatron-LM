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

# Ported from NVIDIA-NeMo/Megatron-Bridge (Apache-2.0):
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/
# 1087066bf78ebd0e771f9ec7031f35a0a296b9e0/src/megatron/bridge/peft/lora_layers.py

"""Optional Transformer Engine operation-fused LoRA branches (TP=1)."""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import nn

from megatron.core.dist_checkpointing.mapping import LocalNonpersistentObject
from megatron.core.transformer.utils import make_sharded_object_for_checkpoint
from megatron.core.utils import get_pg_rank

from .adapters import ParallelLinearAdapter
from .lora import LoRALinear

try:
    import transformer_engine.pytorch as te

    HAVE_TE = True
except ImportError:
    HAVE_TE = False


class TEFusedLoRALinear(LoRALinear):
    """LoRA adapter wrapper using Transformer Engine operation fuser"""

    def __init__(self, to_wrap: nn.Module, adapter: nn.Module, *, pg_collection=None):
        if not HAVE_TE:
            raise ImportError("Fused LoRA requires Transformer Engine")
        super().__init__(to_wrap, adapter, pg_collection=pg_collection)
        self._fused_branches: Optional[tuple[te.ops.Sequential, te.ops.Sequential]] = None
        self._pending_fused_state = {}

    def _apply(self, fn, recurse=True):
        self._fused_branches = None
        self._fused_lora_branches = None
        return super()._apply(fn, recurse=recurse)

    def _restore_fused_state(self, name, branch):
        state = self._pending_fused_state.pop(name, {})
        for module_name, module in branch.named_modules():
            key = f"{module_name}._extra_state" if module_name else "_extra_state"
            if key in state:
                module.set_extra_state(state[key])

    def _get_fused_state(self):
        state = dict(self._pending_fused_state)
        for name, branch in zip(("main", "lora"), self._fused_branches or ()):
            state[name] = {
                key: value
                for key, value in branch.state_dict().items()
                if key.endswith("_extra_state")
            }
        for branch in getattr(self, "_fused_lora_branches", None) or ():
            state["merge"] = {
                key: value
                for key, value in branch.state_dict().items()
                if key.endswith("_extra_state")
            }
        return state

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        """Keep quantizer history but never a second copy of the aliased weights."""
        result = super().state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)
        result[f"{prefix}adapter._fused_extra_state"] = self._get_fused_state()
        return result

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Checkpoint fused runtime history with the containing layer's offsets."""
        result = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        key = f"{prefix}adapter._fused_extra_state"
        config = getattr(self.to_wrap, "config", None)
        if hasattr(config, "fp8") and (
            config.fp8 is None or config.fp8_recipe in ("tensorwise", "mxfp8", "blockwise")
        ):
            result[key] = LocalNonpersistentObject(self._get_fused_state())
            return result
        result[key] = make_sharded_object_for_checkpoint(
            self._get_fused_state(),
            key,
            sharded_offsets,
            replica_id=(
                0,
                get_pg_rank(self.pg_collection.tp),
                get_pg_rank(self.pg_collection.dp_cp),
            ),
        )
        return result

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        self._pending_fused_state = state_dict.pop(f"{prefix}adapter._fused_extra_state", {})
        self._fused_branches = None
        self._fused_lora_branches = None
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def train(self, mode=True):
        """Propagate mode changes to cached views without resetting FP8 history."""
        # Fused views are intentionally outside the registered module tree.
        super().train(mode)
        for branch in self._fused_branches or ():
            branch.train(mode)
        for branch in getattr(self, "_fused_lora_branches", None) or ():
            branch.train(mode)
        return self

    def _make_fused_branches(self) -> tuple[te.ops.Sequential, te.ops.Sequential]:
        """Construct fused modules for main and LoRA branches"""

        # Extract layer size and tensor parallel config
        kwargs = {
            "in_features": self.to_wrap.weight.size(1),
            "out_features": self.to_wrap.weight.size(0),
            "tensor_parallel_mode": None,
            "tensor_parallel_group": None,
            "sequence_parallel": False,
        }
        # TP > 1 uses the ordinary parallel adapter path.

        # wgrad accumulation fusion
        accumulate_into_main_grad = False
        if isinstance(self.to_wrap, (te.Linear, te.LayerNormLinear)):
            accumulate_into_main_grad = self.to_wrap.fuse_wgrad_accumulation
        kwargs["accumulate_into_main_grad"] = accumulate_into_main_grad

        # Construct fused branches
        main_branch = self._make_main_branch(**kwargs)
        lora_branch = self._make_lora_branch(**kwargs)

        # Hooks on the wrapper itself run through nn.Module.__call__.
        skipped_submodules = tuple(module for module in self.modules() if module is not self)
        forward_post_hooks = []
        for submodule in skipped_submodules:
            for hook in submodule._forward_hooks.values():
                forward_post_hooks.append((submodule, hook))

        # Attempt to emulate submodule forward hooks if needed
        # Note: Assume hooks do not interact with submodule inputs
        # or outputs since they are internal to the op fuser.
        def forward_pre_hook(module, *_) -> None:
            # DDP can replace these hooks after the fused branches are cached.
            for submodule in skipped_submodules:
                for hook in submodule._forward_pre_hooks.values():
                    hook(submodule, None)

        main_branch.register_forward_pre_hook(forward_pre_hook)
        if forward_post_hooks:

            def forward_post_hook(module, *_) -> None:
                for submodule, hook in forward_post_hooks:
                    # Assume that hook does not interact with
                    # input or output
                    hook(submodule, None, None)

            lora_branch.register_forward_hook(forward_post_hook)

        return main_branch, lora_branch

    def _make_main_branch(
        self,
        *,
        in_features: int,
        out_features: int,
        tensor_parallel_mode: Optional[str],
        tensor_parallel_group: Optional[torch.distributed.ProcessGroup],
        sequence_parallel: bool,
        accumulate_into_main_grad: bool,
    ) -> te.ops.Sequential:
        """Construct fused module for main branch (norm + fork + linear)"""

        # Check wrapped linear class
        if not isinstance(self.to_wrap, (te.Linear, te.LayerNormLinear, torch.nn.Linear)):
            raise ValueError(
                f"Unsupported class for wrapped linear ({self.to_wrap.__class__.__name__})"
            )

        # Ops in main branch
        main_branch = te.ops.Sequential()

        # Norm op
        if isinstance(self.to_wrap, te.LayerNormLinear):
            norm_type = self.to_wrap.normalization
            kwargs = {
                "eps": self.to_wrap.eps,
                "device": "meta",
                "dtype": self.to_wrap.layer_norm_weight.dtype,
                "zero_centered_gamma": self.to_wrap.zero_centered_gamma,
            }
            op = None
            if norm_type == "LayerNorm":
                op = te.ops.LayerNorm(in_features, **kwargs)
                op.weight = self.to_wrap.layer_norm_weight
                op.bias = self.to_wrap.layer_norm_bias
            elif norm_type == "RMSNorm":
                op = te.ops.RMSNorm(in_features, **kwargs)
                op.weight = self.to_wrap.layer_norm_weight
            else:
                raise ValueError(f"Unsupported normalization ({norm_type})")
            main_branch.append(op)

        # Fork to LoRA branch
        # Note: GEMM with beta=1 in backward pass
        main_branch.append(te.ops.MakeExtraOutput(in_place=True))

        # Linear op
        weight = self.to_wrap.weight
        bias = self.to_wrap.bias
        if isinstance(bias, torch.Tensor) and bias.numel() == 0:
            bias = None
        op = te.ops.Linear(
            in_features,
            out_features,
            bias=bias is not None,
            device="meta",
            dtype=weight.dtype,
            tensor_parallel_mode=tensor_parallel_mode,
            tensor_parallel_group=tensor_parallel_group,
            sequence_parallel=sequence_parallel,
            accumulate_into_main_grad=accumulate_into_main_grad,
        )
        op.weight = weight
        op.bias = bias
        main_branch.append(op)

        return main_branch

    def _make_lora_branch(
        self,
        *,
        in_features: int,
        out_features: int,
        tensor_parallel_mode: Optional[str],
        tensor_parallel_group: Optional[torch.distributed.ProcessGroup],
        sequence_parallel: bool,
        accumulate_into_main_grad: bool,
    ) -> te.ops.Sequential:
        """Construct fused module for LoRA branch (linear_in + linear_out + add)"""

        if not isinstance(self.adapter, ParallelLinearAdapter):
            raise ValueError(
                f"Unsupported class for LoRA adapter ({self.adapter.__class__.__name__})"
            )
        if not isinstance(self.adapter.activation, nn.Identity):
            raise ValueError("Fused LoRA requires an identity adapter activation")

        linear_in_weight = self.adapter.linear_in.weight
        linear_out_weight = self.adapter.linear_out.weight
        lora_dim = linear_out_weight.size(1)
        dropout = getattr(self.adapter.dropout, "p", 0.0)
        dropout_position = self.adapter.dropout_position
        scale = self.adapter.alpha / self.adapter.dim

        # Ops in LoRA branch
        lora_branch = te.ops.Sequential()

        # LoRA pre-processing
        if dropout > 0 and dropout_position == "pre":
            lora_branch.append(te.ops.Dropout(dropout))

        # LoRA A linear op
        op = te.ops.Linear(
            in_features,
            lora_dim,
            bias=False,
            device="meta",
            dtype=linear_in_weight.dtype,
            tensor_parallel_mode=tensor_parallel_mode,
            tensor_parallel_group=tensor_parallel_group,
            sequence_parallel=sequence_parallel,
            accumulate_into_main_grad=accumulate_into_main_grad,
        )
        op.weight = linear_in_weight
        lora_branch.append(op)

        # LoRA B linear op
        if tensor_parallel_mode == "column":
            # All-gather along dim -1
            raise NotImplementedError("Column tensor parallelism is not yet supported")
        op = te.ops.Linear(
            lora_dim,
            out_features,
            bias=False,
            device="meta",
            dtype=linear_out_weight.dtype,
            tensor_parallel_mode=None if tensor_parallel_mode is None else "column",
            tensor_parallel_group=tensor_parallel_group,
            sequence_parallel=False,
            accumulate_into_main_grad=accumulate_into_main_grad,
        )
        op.weight = linear_out_weight
        lora_branch.append(op)

        # LoRA post-processing
        if scale != 1:
            lora_branch.append(te.ops.ConstantScale(scale))
        if dropout > 0 and dropout_position == "post":
            lora_branch.append(te.ops.Dropout(dropout))
        if tensor_parallel_mode == "row":
            # All-gather along dim -1
            raise NotImplementedError("Row tensor parallelism is not yet supported")

        # Add with main branch
        # Note: GEMM with beta=1 in forward pass
        lora_branch.append(te.ops.AddExtraInput(in_place=True))

        return lora_branch

    def forward(self, x: torch.Tensor, *args, **kwargs):
        # pylint: disable=C0115,C0116

        # If adapter is disabled, fall back to base forward
        if (
            not self._adapter_enabled
            or args
            or kwargs
            or x.dtype != self.adapter.linear_in.weight.dtype
            # Rebuilding the base projection as TE ops would bypass these
            # contracts. Keep its ordinary forward for deferred bias/precision.
            or getattr(self.to_wrap, "skip_bias_add", False)
            or getattr(self.to_wrap, "return_bias", False)
            or getattr(self.to_wrap, "te_quant_params", None) is not None
        ):
            return super().forward(x, *args, **kwargs)

        # Construct fused impl if needed
        # Note: We initialize during the first forward pass in
        # case the params are modified after the constructor.
        # Note: The fused impl is stored in a tuple to avoid
        # registering submodules.
        if self._fused_branches is None:
            self._fused_branches = self._make_fused_branches()
            for name, branch in zip(("main", "lora"), self._fused_branches):
                self._restore_fused_state(name, branch)

        # Apply fused impl
        main_branch, lora_branch = self._fused_branches
        main_branch.train(self.training)
        lora_branch.train(self.training)
        linear_output, linear_input = main_branch(x)
        with te.fp8_autocast(enabled=False):
            out = lora_branch(linear_input, linear_output)
        return out if isinstance(self.to_wrap, nn.Linear) else (out, None)


class TEFusedLoRAMergeLinear(TEFusedLoRALinear):
    """Fuse the LoRA output projection into an existing base-linear output."""

    def __init__(self, to_wrap: nn.Module, adapter: nn.Module, *, pg_collection=None):
        super().__init__(to_wrap, adapter, pg_collection=pg_collection)
        self._fused_lora_branches: Optional[tuple[te.ops.Sequential]] = None

    def _make_fused_lora_branch(self) -> te.ops.Sequential:
        """Construct the LoRA branch without rebuilding the base linear."""
        return self._make_lora_branch(
            in_features=self.adapter.linear_in.weight.size(1),
            out_features=self.adapter.linear_out.weight.size(0),
            tensor_parallel_mode=None,
            tensor_parallel_group=None,
            sequence_parallel=False,
            accumulate_into_main_grad=False,
        )

    def forward(
        self, x: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Run the base linear, then fuse the LoRA B GEMM into its output."""
        if not self._adapter_enabled or x.dtype != self.adapter.linear_in.weight.dtype:
            return LoRALinear.forward(self, x, *args, **kwargs)

        linear_output, bias, layernorm_output = self.base_linear_forward(x, *args, **kwargs)
        if self._fused_lora_branches is None:
            # A tuple avoids registering the fused view of the adapter weights as another submodule.
            self._fused_lora_branches = (self._make_fused_lora_branch(),)
            self._restore_fused_state("merge", self._fused_lora_branches[0])

        # DDP hooks may change after construction (e.g. after evaluation).
        for module in self.adapter.modules():
            for hook in module._forward_pre_hooks.values():
                hook(module, None)
        self._fused_lora_branches[0].train(self.training)
        with te.fp8_autocast(enabled=False):
            combined = self._fused_lora_branches[0](layernorm_output.contiguous(), linear_output)
        for module in self.adapter.modules():
            for hook in module._forward_hooks.values():
                hook(module, None, None)
        if not self._base_returns_tuple:
            return combined
        return combined, bias
