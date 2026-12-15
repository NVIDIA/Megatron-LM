# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Apertus output vocabulary and rotary embeddings on the shared Hybrid lifecycle."""

from functools import partial
from typing import TYPE_CHECKING

from megatron.bridge.models.common.hybrid import BridgeHybridModelBuilder
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.models.hybrid.hybrid_layer_allocation import MTPSplit, Symbols
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.training.vocab_utils import calculate_padded_vocab_size

if TYPE_CHECKING:
    from megatron.bridge.models.apertus.model_config import ApertusModelConfig


def _reject_unequal_vocab_generation(model, args, kwargs) -> None:
    """Keep unsupported generation out of Core's equal-width logits handling."""
    # HybridModel accepts inference_context as its sixth positional argument;
    # the deprecated inference_params alias is keyword-only.
    context = args[5] if len(args) > 5 else kwargs.get("inference_context")
    if (
        context is not None
        or kwargs.get("inference_params") is not None
        or InferenceMode.is_active()
    ):
        raise NotImplementedError(
            "Apertus generation with unequal input and output vocabulary widths is not "
            "supported yet. Training and context-free forward passes remain supported."
        )


class ApertusModelBuilder(BridgeHybridModelBuilder):
    """Apply Apertus construction choices before checkpoint loading and wrapping."""

    _model_config: "ApertusModelConfig"

    def _resolve_hybrid_stack_spec(self) -> ModuleSpec:
        """Reject a stock MLP, which cannot own the learned xIELU state."""
        spec = super()._resolve_hybrid_stack_spec()
        mlp = spec.submodules.mlp_layer.submodules.mlp
        factory = mlp.func if isinstance(mlp, partial) else mlp
        if (isinstance(mlp, ModuleSpec) and mlp.module is MLP) or getattr(
            factory, "__self__", None
        ) is MLP:
            raise ValueError(
                "Apertus xIELU requires a stateful MLP; use apertus_hybrid_stack_spec."
            )
        return spec

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> HybridModel:
        """Build a Hybrid stage with Apertus output width and llama3 RoPE."""
        model_config = self._model_config
        assert (
            model_config.vocab_size is not None
        ), "vocab_size must be configured before calling build_model()"
        if model_config.should_pad_vocab:
            padded_vocab_size = calculate_padded_vocab_size(
                model_config.vocab_size,
                model_config.make_vocab_size_divisible_by,
                model_config.transformer.tensor_model_parallel_size,
            )
        else:
            padded_vocab_size = model_config.vocab_size

        output_vocab_size = model_config.output_vocab_size
        unequal_vocab = output_vocab_size not in (None, model_config.vocab_size)
        if output_vocab_size is not None:
            if output_vocab_size < 1:
                raise ValueError("output_vocab_size must be positive.")
            if (
                model_config.share_embeddings_and_output_weights
                and output_vocab_size != model_config.vocab_size
            ):
                raise ValueError("Tied embeddings require equal input and output vocabulary sizes.")
            if model_config.should_pad_vocab:
                output_vocab_size = calculate_padded_vocab_size(
                    output_vocab_size,
                    model_config.make_vocab_size_divisible_by,
                    model_config.transformer.tensor_model_parallel_size,
                )

        replace_output_head = output_vocab_size not in (None, padded_vocab_size)
        pattern = model_config.hybrid_layer_pattern or model_config.hybrid_override_pattern or ""
        if replace_output_head and (
            model_config.transformer.mtp_num_layers
            or Symbols.MTP_SEPARATOR in pattern
            or any(entry is MTPSplit for entry in (model_config.hybrid_layer_config_list or ()))
        ):
            raise ValueError("Separate output vocabulary widths are not supported with MTP.")

        model = super().build_model(pg_collection, pre_process, post_process, vp_stage)
        if unequal_vocab:
            # Install on every PP stage, including stages without an output head.
            # TODO: Remove this guard once generation supports separate output widths.
            model.register_forward_pre_hook(_reject_unequal_vocab_generation, with_kwargs=True)
        if replace_output_head and model.post_process:
            # Release the original head before allocating its replacement. This runs
            # before HF loading, optimizer creation, and distributed wrapping.
            del model.output_layer
            model.output_layer = ColumnParallelLinear(
                model.config.hidden_size,
                output_vocab_size,
                config=model.config,
                init_method=(
                    model.config.embedding_init_method
                    if model.config.use_mup
                    else model.config.init_method
                ),
                bias=False,
                skip_bias_add=False,
                gather_output=not model.parallel_output,
                tp_group=model.pg_collection.tp,
                output_dtype=model.logit_dtype,
                pg_collection=model.pg_collection,
            )
            # Unequal widths reject tied weights and MTP above, so this only restores
            # the ordinary embedding/output optimizer tags, without shared-weight collectives.
            model.setup_embeddings_and_output_layer()
        if (
            model_config.rope_scaling
            and model_config.position_embedding_type == "rope"
            and isinstance(getattr(model, "rotary_pos_emb", None), RotaryEmbedding)
        ):
            # Configure standard RoPE before HF loading or distributed wrapping.
            model.rotary_pos_emb = RotaryEmbedding(
                kv_channels=model.config.kv_channels,
                rotary_percent=model_config.rotary_percent,
                seq_len_interpolation_factor=model_config.seq_len_interpolation_factor,
                rotary_base=model_config.rotary_base,
                rope_scaling=True,
                rope_scaling_factor=model_config.rope_scaling_factor,
                use_cpu_initialization=model.config.use_cpu_initialization,
                cp_group=model.pg_collection.cp,
            )
        return model
