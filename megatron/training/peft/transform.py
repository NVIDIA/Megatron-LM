# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Attach Core adapters to a model before data-parallel wrapping."""

from functools import partial

import torch
from torch import nn

from megatron.core.distributed import finalize_model_grads
from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.peft.adapters import LinearAdapter, ParallelLinearAdapter
from megatron.core.transformer.peft.expert_adapters import GroupedExpertLinearAdapter
from megatron.core.transformer.peft.lora import (
    LoRALinear,
    LoRALinearSplitFC1UpGate,
    LoRALinearSplitQKV,
    ModuleDict,
)
from megatron.core.transformer.peft.shared_outer import SharedOuterGroupedExpertAdapter
from megatron.core.transformer.peft.utils import (
    align_expert_dim_for_tp,
    enable_expert_parallel_grad_sync_in_finalize,
    finalize_model_grads_with_expert_adapter_sync,
    get_adapter_attributes_from_linear,
    get_effective_lora_dim,
    is_expert_linear,
    is_grouped_expert_linear,
)
from megatron.core.transformer.peft.wrappers import AdapterWrapper

from .config import LoRAConfig, MultiLoRAConfig
from .utils import matches, selected_components


def _wrap(module, path, components, config, pg_collection):
    if isinstance(module, TopKRouter):
        raise NotImplementedError("Router LoRA is not yet supported")
    if isinstance(module, nn.Linear):
        if isinstance(config, MultiLoRAConfig):
            raise NotImplementedError("MultiLoRA targets Megatron parallel linears")
        adapter = LinearAdapter(
            module,
            dim=config.dim,
            alpha=config.alpha,
            dropout=config.dropout,
            dropout_position=config.dropout_position,
            lora_A_init_method=config.lora_A_init_method,
            lora_dtype=config.lora_dtype,
        )
        ParallelLinearAdapter._get_init_fn(
            adapter, config.lora_A_init_method, module.in_features, config.dim
        )(adapter.linear_in.weight)
        ParallelLinearAdapter._get_init_fn(
            adapter, config.lora_B_init_method, config.dim, module.out_features
        )(adapter.linear_out.weight)
        return LoRALinear(module, adapter, pg_collection=pg_collection)
    if getattr(module.config, "transformer_impl", None) == "inference_optimized":
        raise NotImplementedError(
            "LoRA does not support transformer_impl='inference_optimized'; "
            "use transformer_engine so adapters receive the normalized input"
        )
    expert = is_expert_linear(path)
    if expert and module.config.moe_megakernel_backend is not None:
        raise NotImplementedError(
            "Routed expert LoRA does not support moe_megakernel_backend; "
            "disable it or exclude routed expert projections"
        )
    if ".shared_experts." in f".{path}" and module.config.use_grouped_gemm_for_shared_expert:
        raise NotImplementedError(
            "Shared expert LoRA does not support use_grouped_gemm_for_shared_expert; "
            "disable it or exclude shared expert projections"
        )
    if path.rsplit(".", 1)[-1] == "linear_q_up_proj" and getattr(
        module.config, "use_fused_mla_q_uproj", False
    ):
        raise NotImplementedError(
            "LoRA on linear_q_up_proj requires use_fused_mla_q_uproj=False; "
            "the fused kernel bypasses the adapter"
        )
    use_fuser = getattr(module.config, "use_transformer_engine_op_fuser", False)
    if is_grouped_expert_linear(path):
        if use_fuser:
            raise NotImplementedError(
                "Grouped expert LoRA does not support Transformer Engine MLP fusion; "
                "disable transformer.use_transformer_engine_op_fuser"
            )
        if module.config.moe_expert_rank_capacity_factor is not None and (
            not config.share_expert_adapters or config.experts_shared_outer_loras
        ):
            raise NotImplementedError(
                "Per-expert and shared-outer LoRA do not support static expert rank capacity; "
                "unset moe_expert_rank_capacity_factor"
            )
    if isinstance(config, MultiLoRAConfig):
        from megatron.core.transformer.peft.multi_lora import (
            MultiLoRAGroupedExpertLinear,
            MultiLoRALinear,
        )

        if (
            use_fuser
            or module.config.moe_shared_expert_overlap
            or module.config.pipeline_model_parallel_size != 1
            or module.config.fp8
            or module.config.fp4
            or module.config.init_model_with_meta_device
            or path.rsplit(".", 1)[-1] == "output_layer"
        ):
            raise NotImplementedError(
                "MultiLoRA requires PP=1, materialized native-precision "
                "linears, and unfused MLPs; output heads are unsupported"
            )
        if expert and not is_grouped_expert_linear(path):
            raise NotImplementedError("MultiLoRA on routed experts requires grouped expert linears")
        wrapper = MultiLoRAGroupedExpertLinear if expert else MultiLoRALinear
        layer = wrapper(
            module,
            config.n_adapters,
            config.dim,
            config.alpha,
            path,
            pg_collection,
            column_init_method=config.lora_A_init_method,
            row_init_method=config.lora_B_init_method,
            **({"num_local_experts": module.num_gemms} if expert else {}),
        )
        with torch.no_grad():
            for idx in range(config.n_adapters):
                if config.slot_ranks is not None:
                    rank = config.slot_ranks[idx]
                    layer.rank_values[idx] = rank
                    layer._apply_rank_mask(idx, rank)
                if config.slot_alphas is not None:
                    layer.alpha_values[idx] = config.slot_alphas[idx]
        return layer
    attrs = get_adapter_attributes_from_linear(
        module, is_expert=expert, pg_collection=pg_collection
    )
    if (
        not expert
        and not attrs.replicate_adapter
        and attrs.disable_tensor_parallel_comm
        and pg_collection.tp.size() > 1
    ):
        raise NotImplementedError(
            "LoRA on shared experts with overlapped TP communication is not supported; "
            "disable moe_shared_expert_overlap or exclude these projections"
        )
    if (
        path.rsplit(".", 1)[-1] == "output_layer"
        and module.config.mtp_num_layers
        and module.config.mtp_detach_heads
    ):
        raise NotImplementedError("Output-head LoRA does not support mtp_detach_heads=True")
    dim = get_effective_lora_dim(
        module, dim=config.dim, normalize_moe_lora=config.normalize_moe_lora, is_expert=expert
    )
    dim = align_expert_dim_for_tp(
        module,
        dim,
        normalize_moe_lora=config.normalize_moe_lora,
        is_expert=expert,
        input_is_parallel=attrs.input_is_parallel,
        pg_collection=pg_collection,
    )
    shared_outer = is_grouped_expert_linear(path) and config.experts_shared_outer_loras
    per_expert = is_grouped_expert_linear(path) and not config.share_expert_adapters
    if shared_outer:
        adapter_type = SharedOuterGroupedExpertAdapter
    elif per_expert:
        adapter_type = GroupedExpertLinearAdapter
    else:
        adapter_type = ParallelLinearAdapter
    kwargs = dict(
        dim=dim,
        base_linear_name=path,
        activation="identity",
        alpha=config.alpha,
        column_init_method=config.lora_A_init_method,
        row_init_method=config.lora_B_init_method,
        input_is_parallel=attrs.input_is_parallel,
        dropout=config.dropout,
        dropout_position=config.dropout_position,
        model_parallel_config=module.config,
        base_linear_is_parallel=attrs.base_linear_is_parallel,
        pg_collection=pg_collection,
    )
    if shared_outer or per_expert:
        param = next(module.parameters())
        kwargs.update(
            num_local_experts=module.num_gemms,
            params_device=param.device,
            params_dtype=config.lora_dtype or param.dtype,
        )
    else:
        kwargs.update(
            is_expert=expert,
            a2a_experimental=config.a2a_experimental,
            sequence_parallel_input_regather=config.sequence_parallel_input_regather,
            disable_tensor_parallel_comm=attrs.disable_tensor_parallel_comm,
            disable_sequence_parallel_comm=attrs.disable_sequence_parallel_comm,
            replicate_adapter=attrs.replicate_adapter,
        )

    def make(out_features, name=path):
        adapter = adapter_type(
            attrs.in_features, out_features, **{**kwargs, "base_linear_name": name}
        )
        return adapter.to(dtype=config.lora_dtype) if config.lora_dtype is not None else adapter

    leaf = path.rsplit(".", 1)[-1]
    if leaf == "linear_qkv" and config.canonical_qkv_projections:
        groups = module.config.num_query_groups
        if groups < pg_collection.tp.size():
            raise NotImplementedError(
                "Canonical QKV adapters require at least one query group per TP rank"
            )
        kv_size = module.config.kv_channels * groups
        q_size = module.config.kv_channels * module.config.num_attention_heads
        adapters = ModuleDict(
            {
                "adapter_q": make(q_size) if "linear_q" in components else None,
                "adapter_k": make(kv_size) if "linear_k" in components else None,
                "adapter_v": make(kv_size) if "linear_v" in components else None,
            }
        )
        return LoRALinearSplitQKV(module, adapters)
    if leaf == "linear_fc1" and config.canonical_mlp_projections:
        if expert or not module.config.gated_linear_unit:
            raise NotImplementedError(
                "Canonical gate/up adapters currently require a dense gated MLP"
            )
        # Each adapter already represents one half; do not split its checkpoint tensor again.
        adapters = ModuleDict(
            {
                "adapter_gate": (
                    make(attrs.out_features // 2, path + ".gate")
                    if "linear_fc1_gate" in components
                    else None
                ),
                "adapter_up": (
                    make(attrs.out_features // 2, path + ".up")
                    if "linear_fc1_up" in components
                    else None
                ),
            }
        )
        for adapter in adapters.values():
            if adapter is not None:
                adapter.split_output_for_checkpoint = False
        return LoRALinearSplitFC1UpGate(module, adapters)
    adapter = make(attrs.out_features)
    if use_fuser and not (shared_outer or per_expert) and pg_collection.tp.size() == 1:
        from megatron.core.transformer.peft.fused_lora import (
            TEFusedLoRALinear,
            TEFusedLoRAMergeLinear,
        )

        wrapper_type = (
            TEFusedLoRAMergeLinear
            if expert or isinstance(module, (ColumnParallelLinear, RowParallelLinear))
            else TEFusedLoRALinear
        )
        return wrapper_type(module, adapter, pg_collection=pg_collection)
    return LoRALinear(module, adapter, pg_collection=pg_collection)


def _set_in_proj_splits(chunk):
    """Give each Mamba/GDN in_proj adapter its owning layer's output sections.

    GatedDeltaNet, GatedDeltaNet2 and KimiDeltaAttention list their in_proj output sections
    (sizes on this TP rank) and names. ``ParallelLinearAdapter.sharded_state_dict`` uses them
    to save ``linear_out.weight`` per section, like the base ``in_proj.weight``.
    """
    for module in chunk.modules():
        sections = getattr(module, "in_proj_split_sections", None)
        names = getattr(module, "in_proj_split_names", None)
        adapter = getattr(getattr(module, "in_proj", None), "adapter", None)
        if sections is None and all(
            hasattr(module, name)
            for name in ("d_inner_local_tp", "ngroups_local_tp", "d_state", "nheads_local_tp")
        ):
            sections = (
                module.d_inner_local_tp,
                module.d_inner_local_tp,
                module.ngroups_local_tp * module.d_state,
                module.ngroups_local_tp * module.d_state,
                module.nheads_local_tp,
            )
            names = ("z", "x", "B", "C", "dt")
        if (
            sections is not None
            and names is not None
            and isinstance(adapter, ParallelLinearAdapter)
        ):
            adapter.in_proj_split = (tuple(sections), tuple(names))
        elif sections is not None and names is not None and isinstance(adapter, ModuleDict):
            for slot_name, slot in adapter.items():
                if slot_name.isdigit() and isinstance(slot, ParallelLinearAdapter):
                    slot.in_proj_split = (tuple(sections), tuple(names))


def apply_lora(model, config: LoRAConfig, *, pg_collection, training=True):
    """Freeze a built model and attach fresh adapters, respecting current recipe settings."""
    config.validate()
    chunks = model if isinstance(model, list) else [model]
    matched = set()
    for chunk in chunks:
        if any(isinstance(module, AdapterWrapper) for module in chunk.modules()):
            raise ValueError("LoRA has already been applied to this model")
        declared = getattr(chunk, "peft_excluded_module_paths", lambda: ())()
        if isinstance(declared, str):
            raise TypeError("peft_excluded_module_paths must return a collection of paths")
        excluded = tuple(declared)
        chunk.requires_grad_(False)

        def visit(parent, prefix=""):
            for name, module in list(parent.named_children()):
                path = f"{prefix}.{name}" if prefix else name
                if any(path == item or path.startswith(item + ".") for item in excluded):
                    continue
                if any(matches(pattern, path) for pattern in config.exclude_modules):
                    continue
                components, patterns = selected_components(config, path)
                if components:
                    wrapper = _wrap(module, path, components, config, pg_collection)
                    if config.lora_dtype == torch.float32:
                        for parameter in wrapper.adapter.parameters():
                            mark_keep_in_fp32(parameter)
                    setattr(parent, name, wrapper)
                    matched.update(patterns)
                else:
                    visit(module, path)

        visit(chunk)
        _set_in_proj_splits(chunk)
        chunk.train(training)
        if not training:
            chunk.requires_grad_(False)
    # A valid pipeline stage may have no local adapters, but the whole model must match.
    has_match = bool(matched)
    pp_group = getattr(pg_collection, "pp", None)
    if pp_group is not None and pp_group.size() > 1:
        device = "cuda" if torch.distributed.get_backend(pp_group) == "nccl" else "cpu"
        found = torch.tensor(int(has_match), device=device)
        torch.distributed.all_reduce(found, op=torch.distributed.ReduceOp.MAX, group=pp_group)
        has_match = bool(found.item())
    if not has_match:
        raise ValueError(f"No modules matched LoRA targets {config.target_modules}")
    if enable_expert_parallel_grad_sync_in_finalize(chunks):
        transformers = {id(chunk.config): chunk.config for chunk in chunks}
        for transformer in transformers.values():
            finalizer = transformer.finalize_model_grads_func
            peft_finalizer = (
                isinstance(finalizer, partial)
                and finalizer.func is finalize_model_grads_with_expert_adapter_sync
            )
            if finalizer not in (None, finalize_model_grads) and not peft_finalizer:
                raise ValueError("Shared expert LoRA cannot replace a custom gradient finalizer")
            # A reused recipe may retain our finalizer from a previous model build.
            # Always bind the current model's groups, not the previous build's groups.
            transformer.finalize_model_grads_func = partial(
                finalize_model_grads_with_expert_adapter_sync,
                pg_collection=pg_collection,
                ep_group=pg_collection.ep,
            )
    if isinstance(config, MultiLoRAConfig):
        from megatron.core.transformer.peft.multi_lora_routing import install_moe_slot_routing

        install_moe_slot_routing(chunks)
    if training:
        from .utils import enable_recompute_input_grad

        enable_recompute_input_grad(chunks)
    return model
