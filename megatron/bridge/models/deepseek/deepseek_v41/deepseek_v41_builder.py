# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Construction of the Bridge-local DeepSeek-V4.1 text model from declarative configuration."""

import contextlib

import torch

from megatron.bridge.models.common.logit_dtype import logit_dtype_kwarg
from megatron.bridge.models.deepseek.deepseek_v41.modeling.model import DeepSeekV41HybridModel
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.training.models.hybrid import HybridModelBuilder
from megatron.training.vocab_utils import calculate_padded_vocab_size


class DeepSeekV41ModelBuilder(HybridModelBuilder):
    """Build the Bridge-local DeepSeek-V4.1 layers through the Core ``HybridModel`` API."""

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> DeepSeekV41HybridModel:
        """Build this rank's pipeline stage of the decoder with explicit process groups."""
        config = self._model_config
        config.finalize()
        if pg_collection is None:
            raise ValueError("DeepSeek-V4.1 requires an explicit process-group collection.")
        if config.vocab_size is None:
            raise ValueError("vocab_size must be configured before calling build_model().")
        vocab_size = config.vocab_size
        if config.should_pad_vocab:
            vocab_size = calculate_padded_vocab_size(
                vocab_size, config.make_vocab_size_divisible_by, config.tensor_model_parallel_size
            )
        init_context = (
            torch.device("meta") if config.init_model_with_meta_device else contextlib.nullcontext()
        )
        with init_context:
            return DeepSeekV41HybridModel(
                config=config.transformer,
                vocab_size=vocab_size,
                max_sequence_length=config.seq_length,
                fp16_lm_cross_entropy=config.fp16_lm_cross_entropy,
                **logit_dtype_kwarg(HybridModel, config.logit_dtype),
                parallel_output=config.parallel_output,
                share_embeddings_and_output_weights=config.share_embeddings_and_output_weights,
                pre_process=(
                    pre_process if pre_process is not None else is_pp_first_stage(pg_collection.pp)
                ),
                post_process=(
                    post_process if post_process is not None else is_pp_last_stage(pg_collection.pp)
                ),
                pg_collection=pg_collection,
                vp_stage=vp_stage,
            )


__all__ = ["DeepSeekV41ModelBuilder"]
