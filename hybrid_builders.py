# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.

from megatron.core.models.engram import apply_engram_to_hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_layer_specs import (
    hybrid_inference_stack_spec,
    with_norm_backend,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.spec_utils import ModuleSpec, import_module
from megatron.training import print_rank_0
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.engram import build_engram_config
from megatron.training.global_vars import get_run_config
from model_provider import count_parameters_in_layer


def hybrid_builder(args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None):
    print_rank_0('building Hybrid model ...')
    if getattr(args, 'dynamic_context_parallel', False):
        raise NotImplementedError(
            "Dynamic context parallelism is not yet supported for HybridModel"
        )
    if getattr(args, 'engram_parallel_size', None) is not None:
        # The sharded tables need their groups created by a collective over every rank before
        # the model is built, on the process groups DDP then wraps it with. Only
        # HybridModelBuilder.build_distributed_models does that; the callers of this provider
        # (get_model, RL, tools) do not.
        raise NotImplementedError(
            "--engram-parallel-size is supported only by the HybridModelBuilder path "
            "(pretrain_hybrid.py), which creates the Engram table groups on every rank before "
            "building the model; the hybrid_builder model provider does not."
        )
    if config is None:
        config = core_transformer_config_from_args(args, TransformerConfig)

    if config.transformer_impl == "inference_optimized":
        hybrid_stack_spec = hybrid_inference_stack_spec
        assert (
            not config.inference_fuse_tp_communication
        ), "inference_fuse_tp_communication is not supported for HybridModel"
    elif args.spec is not None:
        hybrid_stack_spec = import_module(args.spec)
        if not isinstance(hybrid_stack_spec, ModuleSpec):
            raise TypeError("--spec must refer to a static ModuleSpec for HybridModel.")
        hybrid_stack_spec = with_norm_backend(hybrid_stack_spec, config.rmsnorm_impl)
    else:
        raise ValueError("You must provide a valid hybrid layer spec via --spec")

    cfg_container = get_run_config()
    engram_config = build_engram_config(args, config)
    if engram_config is not None:
        # The padded vocabulary is resolved by the time this runs, and lives in the run config.
        engram_config.validate_vocabulary(cfg_container.tokenizer.padded_vocab_size)
        hybrid_stack_spec = apply_engram_to_hybrid_stack_spec(
            hybrid_stack_spec, engram_config, args.hybrid_layer_pattern, config
        )

    model = HybridModel(
        config=config,
        hybrid_stack_spec=hybrid_stack_spec,
        vocab_size=cfg_container.tokenizer.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        hybrid_layer_pattern=args.hybrid_layer_pattern,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        logit_dtype=getattr(args, 'logit_dtype', None),
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        rotary_base=args.rotary_base,
        pg_collection=pg_collection,
        vp_stage=vp_stage,
    )

    for l in range(model.decoder.num_layers_per_pipeline_rank):
        layer_params = count_parameters_in_layer(model, f'decoder.layers.{l}.')
        print_rank_0(f" == params layer {l}: {layer_params}")

    return model


# Backward-compatible alias
mamba_builder = hybrid_builder
