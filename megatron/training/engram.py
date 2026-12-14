# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Build and validate the Engram configuration for Megatron training."""

from __future__ import annotations

from typing import Any

from megatron.core.models.engram.config import _DYNAMIC_CONTEXT_PARALLEL_UNSUPPORTED, EngramConfig
from megatron.core.models.engram.cp_layout import (
    ZIGZAG_CP_LAYOUT,
    cp_layout_of_layer_type,
    stack_mixes_cp_layouts,
)
from megatron.core.models.engram.layer_specs import hybrid_layer_types
from megatron.core.models.engram.variants import (
    DEEPSEEK_VARIANT_NAME,
    EngramVariant,
    resolve_variant,
)
from megatron.core.models.hybrid.layers.utils import Symbols
from megatron.core.transformer.cuda_graph_config import normalize_cuda_graph_modules
from megatron.core.transformer.enums import CudaGraphModule

_MOE_CAPTURE_MODULES = frozenset(
    (CudaGraphModule.moe, CudaGraphModule.moe_router, CudaGraphModule.moe_preprocess)
)


def _resolve_boundary_token_id(args: Any, variant: EngramVariant) -> int:
    """Return the boundary token for ``variant``, rejecting the other variant's flags.

    Each variant owns exclusive CLI flags; a mis-paired flag set means the operator expected
    different semantics, so it fails loudly instead of being silently ignored.
    """
    if variant.uses_tokenizer_artifact:
        if args.engram_eos_token_id is not None or args.engram_unigram_vocab_size is not None:
            raise ValueError(
                "--engram-eos-token-id and --engram-unigram-vocab-size do not apply to "
                f"--engram-variant {variant.name}."
            )
        return 0 if args.engram_pad_token_id is None else args.engram_pad_token_id
    if args.engram_tokenizer_map is not None:
        raise ValueError(
            f"--engram-tokenizer-map does not apply to --engram-variant {variant.name}, which "
            "hashes raw token IDs without an artifact."
        )
    if args.engram_pad_token_id is not None:
        raise ValueError(
            f"--engram-pad-token-id does not apply to --engram-variant {variant.name}, which "
            "resets n-gram windows at --engram-eos-token-id instead of padding."
        )
    if args.engram_eos_token_id is None:
        raise ValueError(f"--engram-eos-token-id is required for --engram-variant {variant.name}.")
    return args.engram_eos_token_id


def _dataset_row_length(args: Any) -> int | None:
    """Return the width of the rows the dataset emits, as ``validate_args`` resolves it.

    The --sft dataset packs its rows to --max-seq-length-per-sample when that is set; every
    other row holds --seq-length tokens.
    """
    row_length = None
    if getattr(args, "sft", False):
        row_length = getattr(args, "max_seq_length_per_sample", None)
    return row_length if row_length is not None else getattr(args, "seq_length", None)


def _validate_packed_sequence_args(args: Any) -> bool:
    """Return whether rows are packed sequences, rejecting packing setups Engram cannot follow.

    Packed sequences are the rows that the --sft and varlen datasets pack and pad to a fixed
    capacity, as the dataset builder's ``is_packed_sequence`` defines them. Rows read with
    --dataloader-inter-document-masking also carry document boundaries (cu_seqlens), but keep
    seq_length tokens without capacity padding: they are checked here and are not packed
    sequences.
    """
    sft = bool(getattr(args, "sft", False))
    # SBHD validation reads the varlen dataset but keeps the dense layout, so it is not packed.
    # Without it, --use-varlen-dataset always selects a sequence-packing scheduler, which is
    # rejected below, so --sft is the packed path that reaches training.
    packed_sequences = sft or bool(
        getattr(args, "use_varlen_dataset", False)
        and not getattr(args, "varlen_sbhd_validation", False)
    )
    if getattr(args, "dynamic_context_parallel", False):
        raise ValueError(_DYNAMIC_CONTEXT_PARALLEL_UNSUPPORTED)
    if getattr(args, "sequence_packing_scheduler", None) is not None:
        # Scheduler microbatches are variable-length and bypass the token prefetch entirely.
        raise ValueError(
            "Engram does not support sequence-packing schedulers (including the one "
            "--use-varlen-dataset auto-selects); use the --sft packed path instead."
        )
    if (
        getattr(args, "dataloader_inter_document_masking", False)
        and not sft
        and getattr(args, "context_parallel_size", 1) > 1
    ):
        # pretrain_hybrid gives a zigzag layer these rows in a padded per-sequence zigzag
        # (use_per_sequence_balancing), while Engram restores and re-selects the tokens of a
        # zigzag row with the per-document partition whenever cu_seqlens exist, so the n-gram
        # hashes would land on the wrong positions. A stack whose layers all run contiguous
        # splits these rows like any other; no test covers that, so it stays rejected too.
        raise ValueError(
            "Engram does not support --dataloader-inter-document-masking with context "
            "parallelism unless --sft is set: a zigzag layer gets those rows in a padded "
            "per-sequence zigzag, while Engram partitions packed zigzag rows per document."
        )
    if packed_sequences and args.pipeline_model_parallel_size > 1:
        row_length = _dataset_row_length(args)
        if args.max_seqlen_per_dp_cp_rank != row_length:
            # Pipeline activations and the prefetched tokens have the dataset's row width, and
            # --pad-packed-seq-alignment max targets max_seqlen_per_dp_cp_rank, so the two
            # capacities must agree.
            raise ValueError(
                "Engram with packed sequences and pipeline parallelism requires "
                f"--max-seqlen-per-dp-cp-rank ({args.max_seqlen_per_dp_cp_rank}) to equal the "
                f"packed row width ({row_length}): --max-seq-length-per-sample when it is set, "
                "--seq-length otherwise."
            )
    return packed_sequences


def build_engram_config(args: Any, transformer_config: Any) -> EngramConfig | None:
    """Build and validate n-gram memory configuration from Megatron CLI/YAML arguments."""
    if getattr(args, "engram_vocab_sizes", None) is None:
        return None
    variant = resolve_variant(getattr(args, "engram_variant", DEEPSEEK_VARIANT_NAME))
    config = EngramConfig(
        global_vocab_sizes=tuple(args.engram_vocab_sizes),
        layer_ids=tuple(args.engram_layer_ids or ()),
        max_ngram_order=args.engram_max_ngram_order,
        num_hash_heads=args.engram_num_hash_heads,
        memory_dim=args.engram_memory_dim,
        kernel_size=args.engram_kernel_size,
        hash_seed=args.engram_hash_seed,
        boundary_token_id=_resolve_boundary_token_id(args, variant),
        tokenizer_map_path=args.engram_tokenizer_map or "",
        variant=variant.name,
        unigram_vocab_size=getattr(args, "engram_unigram_vocab_size", None),
        embedding_lr_multiplier=args.engram_embedding_lr_multiplier,
        embedding_weight_decay=args.engram_embedding_weight_decay,
        freeze_embedding=getattr(args, "engram_freeze_embedding", False),
        overlap_lookup=getattr(args, "engram_overlap_lookup", False),
        parallel_size=getattr(args, "engram_parallel_size", None),
        table_storage=getattr(args, "engram_table_storage", "model"),
        communication_backend=getattr(args, "engram_communication_backend", None),
        symmetric_workspace_mb=getattr(args, "engram_symmetric_workspace_mb", 64),
    )
    packed_sequences = _validate_packed_sequence_args(args)
    validate_engram_training_config(
        config,
        transformer_config,
        packed_sequences=packed_sequences,
        sequence_length=_dataset_row_length(args),
        hybrid_layer_pattern=getattr(args, "hybrid_layer_pattern", None),
        use_fsdp=bool(
            getattr(args, "use_torch_fsdp2", False) or getattr(args, "use_megatron_fsdp", False)
        ),
    )
    if getattr(args, "padded_vocab_size", None) is not None:
        config.validate_vocabulary(args.padded_vocab_size)
    # The hybrid model reads engram_enabled to route token IDs to the Engram layers. Set it
    # here too, so that a TransformerConfig built without the argument namespace (YAML
    # configs, callers supplying an explicit config) does not keep it False while the
    # Engram modules are built.
    transformer_config.engram_enabled = True
    return config


def validate_engram_training_config(
    config: EngramConfig,
    transformer_config: Any,
    expected_tokenizer_vocab_size: int | None = None,
    packed_sequences: bool = False,
    use_fsdp: bool = False,
    sequence_length: int | None = None,
    hybrid_layer_pattern: str | None = None,
) -> None:
    """Validate a training host before allocating Engram tables on any pipeline stage."""
    if any(layer_id > transformer_config.num_layers for layer_id in config.layer_ids):
        raise ValueError(
            "engram_layer_ids must fall within the model's 1-based layer range "
            f"[1, {transformer_config.num_layers}]; got {config.layer_ids}."
        )
    if config.overlap_lookup:
        if transformer_config.cuda_graph_impl != "none":
            raise ValueError("Engram lookup overlap requires eager training.")
        if config.communication_backend == "symmetric" and config.table_storage == "mxfp8":
            raise ValueError("Engram lookup overlap does not support symmetric MXFP8 tables.")
    if expected_tokenizer_vocab_size is not None:
        config.validate_vocabulary(expected_tokenizer_vocab_size)
    memory_layers = {}
    if transformer_config.context_parallel_size > 1 and (
        sequence_length is not None or packed_sequences
    ):
        memory_layers = _memory_layer_cp_layouts(config, transformer_config, hybrid_layer_pattern)
    config.validate_parallelism(
        transformer_config, sequence_length, packed_sequences, set(memory_layers)
    )
    _validate_packed_sequences(transformer_config, packed_sequences, memory_layers)
    _validate_unsupported_features(transformer_config, use_fsdp)


def _memory_layer_cp_layouts(
    config: EngramConfig, transformer_config: Any, hybrid_layer_pattern: str | None
) -> dict[str, list[int]]:
    """Return the memory layers by the context-parallel layout they run in.

    The pattern gives the type of every layer, and the type gives the layout
    (cp_layout.cp_layout_of_layer_type). Without a pattern the result is empty, as it is
    for a layer the pattern does not describe, which the layer specs reject later.
    """
    if hybrid_layer_pattern is None:
        return {}
    layer_types = hybrid_layer_types(hybrid_layer_pattern)
    layer_ids_by_layout: dict[str, list[int]] = {}
    for layer_id in config.layer_ids:
        if layer_id > len(layer_types):
            continue
        layer_config_type = Symbols.LAYER_CONFIG_MAP.get(layer_types[layer_id - 1])
        if layer_config_type is None:
            continue
        layout = cp_layout_of_layer_type(transformer_config, layer_config_type)
        layer_ids_by_layout.setdefault(layout, []).append(layer_id)
    return layer_ids_by_layout


def _validate_packed_sequences(
    transformer_config: Any, packed_sequences: bool, memory_layers: dict[str, list[int]]
) -> None:
    if not packed_sequences:
        return
    if transformer_config.context_parallel_size > 1 and stack_mixes_cp_layouts(transformer_config):
        # A stack that runs its attention layers and its other layers in different layouts
        # gives a zigzag layer a packed row in the padded per-sequence zigzag, which Engram
        # does not follow. Engram.lookup raises on such a row, but only on the ranks that
        # own the layer, so reject the placement here, on every rank and before any table
        # exists.
        zigzag_layer_ids = memory_layers.get(ZIGZAG_CP_LAYOUT)
        if zigzag_layer_ids:
            raise ValueError(
                f"engram_layer_ids {zigzag_layer_ids} run in the zigzag context-parallel "
                "layout of a stack whose linear_cp_layout and attention_cp_layout differ. "
                "Packed sequences reach a zigzag layer of such a stack in the padded "
                "per-sequence zigzag, which Engram does not follow; place the memory on "
                "layers that run in the contiguous layout, or use one layout for the stack."
            )
    # Context parallelism with packed rows is supported: packed rows zigzag per document,
    # and the convolution restores that layout from cu_seqlens before convolving (verified
    # at module level to 5.6e-17 against the un-sharded result at CP2 and CP4). The CP data
    # path partitions unpadded packs by cu_seqlens when cu_seqlens_padded is None. In the
    # contiguous layout a packed row is split like an unpacked one.
    if transformer_config.pipeline_model_parallel_size > 1:
        # Pipeline activations use the fixed sequence-capacity shape, so packed rows must
        # be padded to the capacity on every stage; the prefetched tokens are zero-padded
        # to the same capacity to stay aligned with the hidden states.
        if getattr(transformer_config, "pad_packed_seq_alignment", None) != "max":
            raise ValueError(
                "Engram with packed sequences and pipeline parallelism requires "
                "--pad-packed-seq-alignment max so every stage sees fixed-capacity rows."
            )


def _validate_unsupported_features(transformer_config: Any, use_fsdp: bool) -> None:
    if transformer_config.fp16:
        # The hashed tables and the PLE gate are plain torch modules in params_dtype; fp16's
        # range is too small for the sqrt-gated scores. BF16 is the production dtype and
        # FP32 is needed for numerical validation against reference implementations.
        raise ValueError("Engram does not support FP16 parameters; use BF16 or FP32.")
    if transformer_config.fp4 is not None:
        raise ValueError("Engram does not yet support FP4 training.")
    # Multi-token prediction is permitted: layer_ids name main-decoder layers, and MTP
    # layers, which number their layers locally, never build an Engram module.
    if transformer_config.transformer_impl == "inference_optimized":
        raise ValueError("Engram does not yet support inference-optimized model execution.")
    if getattr(transformer_config, "overlap_moe_expert_parallel_comm", False):
        # The fine-grained attention callable does not forward input_ids, so the Engram
        # layers would fail on the first microbatch.
        raise ValueError("Engram does not yet support overlap_moe_expert_parallel_comm.")
    if getattr(transformer_config, "wide_residual", None) is not None:
        # Engram reads its stream count from the mHC configuration and expects hidden states
        # of num_streams * hidden_size in that layout; wide-residual layers carry their own
        # stream layout through the same layer entry point.
        raise ValueError(
            "Engram does not yet support wide_residual: the memory residual is defined over "
            "the standard or mHC residual streams only."
        )
    if getattr(transformer_config, "moe_shortcut_connection", False):
        # Shortcut-connected attention/MoE pairs run both halves outside
        # TransformerLayer._forward_attention, where the Engram residual is added, so the
        # memory would be silently skipped.
        raise ValueError(
            "Engram does not yet support moe_shortcut_connection: shortcut-connected layer "
            "pairs bypass the layer entry point that applies the memory."
        )
    if getattr(transformer_config, "enable_attention_residuals", False):
        # Attention-residual hybrid entries (configs that carry the field) run through
        # their own layer entry point, which bypasses TransformerLayer._forward_attention,
        # where the Engram residual is added, so the memory would be silently skipped.
        raise ValueError(
            "Engram does not yet support enable_attention_residuals: attention-residual "
            "hybrid entries bypass the layer entry point that applies the memory."
        )
    if getattr(transformer_config, "use_mup", False):
        # muP scales the learning rate of matrix parameters, which collides with the
        # learning-rate override of the 2-D Engram tables.
        raise ValueError(
            "Engram does not yet support use_mup: muP's learning-rate overrides conflict "
            "with the Engram embedding learning-rate override."
        )
    if getattr(transformer_config, "moe_expert_rank_capacity_factor", None) is not None:
        # The paged-stash runner that this factor selects replays overflowing microbatches
        # through plain iterators, which bypass the Engram token prefetch.
        raise ValueError(
            "Engram does not support moe_expert_rank_capacity_factor: its paged-stash "
            "runner replays the microbatches through plain iterators, which bypass the "
            "Engram token prefetch."
        )
    # Activation recomputation is supported: the recompute path passes input_ids to the
    # Engram layers it replays, and the Engram collectives stay rank-symmetric under
    # replay because every rank in the EP/TP group recomputes the same layer block.
    # CUDA graphs: the Engram lookup's hashed gather and all-to-all have data-dependent
    # shapes, so no capture scope may contain an Engram layer. Transformer Engine capture
    # restricted to the MoE scopes meets that: is_graphable_for_scope then captures only
    # layers whose MLP is a MoE layer, and apply_engram_to_hybrid_stack_spec rejects
    # Engram on MoE layers under this capture mode. Every other scope, whole-layer capture
    # and the 'local' and 'full_iteration' implementations can capture an Engram layer.
    if transformer_config.cuda_graph_impl not in ("none", "transformer_engine"):
        raise ValueError(
            "Engram does not yet support cuda_graph_impl="
            f"{transformer_config.cuda_graph_impl!r}: whole-layer and full-iteration "
            "capture take the Engram lookup with them, and its hashed gather and "
            "all-to-all have data-dependent shapes."
        )
    if transformer_config.cuda_graph_impl == "transformer_engine":
        modules, _, _ = normalize_cuda_graph_modules(transformer_config.cuda_graph_modules)
        if not modules or not set(modules) <= _MOE_CAPTURE_MODULES:
            names = sorted(module.name for module in modules)
            raise ValueError(
                "Engram supports cuda_graph_impl='transformer_engine' only with "
                "cuda_graph_modules restricted to the MoE scopes "
                "(moe / moe_router / moe_preprocess), which leave every Engram layer "
                f"eager; got {names or 'whole-layer capture'}. "
                "The Engram lookup's hashed gather and all-to-all have data-dependent "
                "shapes and cannot be captured."
            )
    if use_fsdp:
        raise ValueError("Engram does not yet support FSDP.")
