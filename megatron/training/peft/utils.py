# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Target matching, recompute, initialization, and checkpoint utilities for PEFT."""

import os
from fnmatch import fnmatchcase

import torch

from megatron.core.transformer.peft.expert_adapters import GroupedExpertLinearAdapter
from megatron.core.transformer.peft.wrappers import AdapterWrapper
from megatron.core.utils import unwrap_model

from .config import LoRAConfig


def matches(pattern: str, path: str) -> bool:
    """Match a full module path or an unqualified leaf name."""
    return fnmatchcase(path, pattern) or (
        "." not in pattern and fnmatchcase(path.rsplit(".", 1)[-1], pattern)
    )


def selected_components(config: LoRAConfig, path: str) -> tuple[set[str], set[str]]:
    """Return selected logical projections and the user patterns that selected them."""
    if any(matches(pattern, path) for pattern in config.exclude_modules):
        return set(), set()
    parent, _, leaf = path.rpartition(".")
    if leaf == "linear_qkv" and config.canonical_qkv_projections:
        components = ("linear_q", "linear_k", "linear_v")
    elif leaf == "linear_fc1" and config.canonical_mlp_projections:
        components = ("linear_fc1_gate", "linear_fc1_up")
    else:
        components = (leaf,)
    selected, matched = set(), set()
    for component in components:
        component_path = f"{parent}.{component}" if parent else component
        if any(matches(pattern, component_path) for pattern in config.exclude_modules):
            continue
        for pattern in config.target_modules:
            if matches(pattern, path) or matches(pattern, component_path):
                selected.add(component)
                matched.add(pattern)
    return selected, matched


# ================= recompute utilities =================


def _require_input_grad(module, args, kwargs):
    if not module.training or not torch.is_grad_enabled():
        return args, kwargs
    hidden = args[0] if args else kwargs.get("hidden_states")
    if torch.is_tensor(hidden) and hidden.is_floating_point() and not hidden.requires_grad:
        hidden = hidden.detach().requires_grad_(True)
        if args:
            args = (hidden, *args[1:])
        else:
            kwargs = {**kwargs, "hidden_states": hidden}
    return args, kwargs


def enable_recompute_input_grad(chunks):
    """Enable gradients on checkpointed block inputs without unfreezing base parameters."""
    from megatron.core.models.hybrid.hybrid_block import HybridStack
    from megatron.core.transformer.transformer_block import TransformerBlock

    for chunk in chunks:
        for module in chunk.modules():
            if isinstance(module, (TransformerBlock, HybridStack)):
                config = module.config
                policies = getattr(module, "layer_recompute_policies", None)
                has_active_policy = config.recompute_policy is not None and (
                    any(p.mode != "none" for p in policies) if policies is not None else True
                )
                if config.recompute_granularity is not None or has_active_policy:
                    module.register_forward_pre_hook(_require_input_grad, with_kwargs=True)


# ================= initialization utilities =================


def prepare_lora_model(model, *, config):
    """Restore the base, then attach adapters before DDP/FSDP and optimizer creation."""
    from .transform import apply_lora

    chunks = unwrap_model(model)
    if not isinstance(chunks, list):
        chunks = [chunks]
    pg_collection = chunks[0].pg_collection
    load_base_weights(chunks, config.checkpoint.pretrained_checkpoint, pg_collection)
    apply_lora(chunks, config.model.peft, pg_collection=pg_collection)
    optimizer = getattr(config, "optimizer", None)
    if optimizer is not None and optimizer.optimizer in ("muon_h", "muon_ht"):
        # LoRA owns both projections' initialization. In particular, the zero-initialized
        # output must be free to grow, not constrained to a sphere of radius zero.
        for chunk in chunks:
            for module in chunk.modules():
                if isinstance(module, AdapterWrapper):
                    for param in module.adapter.parameters():
                        param.use_muon = False
    return model


# ================= checkpoint utilities =================


def adapter_checkpoint_exists(checkpoint, checkpointing_context):
    """Check persistent and non-persistent resume sources, never the pretrained base."""
    from megatron.training.checkpointing import (
        _NON_PERSISTENT_CKPT_SUBDIR,
        _get_non_persistent_iteration,
        checkpoint_exists,
    )

    # The normal loader can select an explicit iteration without a latest tracker.
    if checkpoint.ckpt_step or checkpoint_exists(checkpoint.load):
        return True
    directory = checkpoint.non_persistent_global_ckpt_dir
    if directory is None and checkpoint.load is not None:
        directory = os.path.join(checkpoint.load, _NON_PERSISTENT_CKPT_SUBDIR)
    if checkpoint.non_persistent_ckpt_type == "global" and directory is None:
        return False
    return _get_non_persistent_iteration(directory, checkpoint, checkpointing_context) != -1


def checkpoint_kwargs(model, config):
    """Select trainable state without retaining a second configuration object.

    The checkpoint layer also retains persistent router balancing buffers. Base keys
    are unchanged by Core's adapter wrappers, so remove only their runtime wrapper
    components when selecting any additional trainable base parameters.
    """
    if getattr(config.model, "peft", None) is None:
        return {}
    chunks = unwrap_model(model)
    if not isinstance(chunks, list):
        chunks = [chunks]
    names = {
        name.replace("to_wrap.", "")
        for chunk in chunks
        for name, parameter in chunk.named_parameters()
        if parameter.requires_grad
    }
    fp8_modules = {
        ".".join(part for part in name.split(".") if part != "to_wrap")
        for chunk in chunks
        for name, module in chunk.named_modules()
        if hasattr(module, "fp8_meta") or isinstance(module, GroupedExpertLinearAdapter)
    }

    def select(key):
        # Frozen FP8 layers still update delayed-scaling history during the
        # adapter run. Reloading that history from the base would reset it.
        if "_extra_state" in key:
            if config.model.transformer.fp8 is None:
                return False
            parent, _, leaf = key.rpartition(".")
            # TE grouped linears use _extra_state, _extra_state1, ... . Do not
            # include dummy Core-linear entries: their expert replicas can collide.
            return (
                parent in fp8_modules and leaf.startswith("_extra_state")
            ) or leaf == "_fused_extra_state"
        return key in names or ".adapter." in key or key.startswith("adapter.")

    return {"adapter_key_filter": select}


def load_base_weights(model, path, pg_collection):
    """Load frozen base weights before adapters exist, without changing run policy."""
    from megatron.training.checkpointing import checkpoint_exists, load_checkpoint

    if not checkpoint_exists(path):
        raise FileNotFoundError(f"PEFT base checkpoint was not found: {path}")
    load_checkpoint(
        model,
        None,
        None,
        load_dir=path,
        pretrained_checkpoint=None,
        finetune=True,
        load_optim=False,
        load_rng=False,
        restore_training_state=False,
        record_finetune=False,
        ckpt_step=None,
        non_persistent_ckpt_type=None,
        tp_group=pg_collection.tp,
        pp_group=pg_collection.pp,
        dp_cp_group=pg_collection.dp_cp,
        dp_group=pg_collection.dp,
        expt_dp_group=pg_collection.expt_dp,
    )
