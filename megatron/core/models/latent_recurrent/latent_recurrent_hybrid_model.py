# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""LatentRecurrentHybridModel: HybridModel whose decoder is a LatentRecurrentBlock."""

from copy import copy

from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.spec_utils import ModuleSpec, build_module

from .latent_recurrent_block import LatentRecurrentBlock
from .latent_recurrent_config import LatentRecurrentConfig


class LatentRecurrentHybridModel(HybridModel):
    """HybridModel with latent recurrence: [Input] -> [Recurrent x K] -> [Output].

    Overrides ``_build_decoder`` so ``HybridModel.__init__`` builds a
    ``LatentRecurrentBlock`` holding three ``HybridStack`` sub-blocks (from consecutive
    slices of the parsed layer pattern) instead of one flat stack. Everything else
    (embeddings, RoPE, output layer, forward, MTP, inference) is inherited.

    Args:
        config: TransformerConfig for the model.
        hybrid_stack_spec: ModuleSpec of the stack (its ``.submodules`` provide the layers).
        latent_recurrent_config: Block split and loop policy.
        **kwargs: Passed through to ``HybridModel.__init__``.
    """

    def __init__(
        self,
        config: TransformerConfig,
        hybrid_stack_spec: ModuleSpec,
        *args,
        latent_recurrent_config: LatentRecurrentConfig,
        **kwargs,
    ) -> None:
        # Stored before super().__init__() because _build_decoder() runs inside it.
        self.latent_recurrent_config = latent_recurrent_config
        super().__init__(config, hybrid_stack_spec, *args, **kwargs)

    def _build_decoder(
        self,
        hybrid_stack_spec,
        layer_config_list,
        layer_offset,
        hash_moe_layer_threshold,
        **schedule_kwargs,
    ):
        if schedule_kwargs:
            raise NotImplementedError(
                "Grouped layer schedules are unsupported with latent recurrence"
            )
        if self.config.wide_residual is not None:
            raise NotImplementedError(
                "Latent recurrence does not support wide residual streams yet"
            )
        rc = self.latent_recurrent_config
        n_input, n_recurrent, n_output = (
            rc.n_input_layers,
            rc.n_recurrent_layers,
            rc.n_output_layers,
        )
        if len(layer_config_list) != rc.total_layers:
            raise ValueError(
                f"hybrid_layer_pattern has {len(layer_config_list)} layers but "
                f"n_input_layers + n_recurrent_layers + n_output_layers = {rc.total_layers}"
            )

        # Full activation recompute keys its RNG snapshots by layer; the recurrent stack is
        # executed K times so it would recompute K times with mismatched RNG. Selective
        # recompute is per call and safe.
        recurrent_config = self.config
        if recurrent_config.recompute_granularity == 'full':
            recurrent_config = copy(self.config)
            recurrent_config.recompute_granularity = 'selective'

        def _build(cfg, types, offset, post_process, post_layer_norm, name):
            return build_module(
                hybrid_stack_spec,
                cfg,
                pre_process=True,
                layer_config_list=types,
                pp_layer_offset=offset,
                post_process=post_process,
                post_layer_norm=post_layer_norm,
                dtype=cfg.params_dtype,
                pg_collection=self.pg_collection,
                hash_moe_layer_threshold=hash_moe_layer_threshold or None,
                name=name,
            )

        input_block = None
        if n_input > 0:
            input_block = _build(
                self.config,
                layer_config_list[:n_input],
                layer_offset,
                False,
                False,
                "decoder.input_block",
            )
        recurrent_block = _build(
            recurrent_config,
            layer_config_list[n_input : n_input + n_recurrent],
            layer_offset + n_input,
            False,
            False,
            "decoder.recurrent_block",
        )
        output_block = None
        if n_output > 0:
            output_block = _build(
                self.config,
                layer_config_list[n_input + n_recurrent :],
                layer_offset + n_input + n_recurrent,
                self.post_process,
                True,
                "decoder.output_block",
            )

        return LatentRecurrentBlock(
            config=self.config,
            recurrence_config=rc,
            input_block=input_block,
            recurrent_block=recurrent_block,
            output_block=output_block,
            pre_process=self.pre_process,
            post_process=self.post_process,
            post_layer_norm=True,
            pg_collection=self.pg_collection,
        )
