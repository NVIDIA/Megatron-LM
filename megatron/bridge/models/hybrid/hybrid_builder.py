# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/53c20f81cb575f19af34ff0ae1749fb13b07999b/src/megatron/bridge/models/hybrid/hybrid_builder.py
# Source license: Apache-2.0.

import copy
import inspect

from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.models.hybrid.hybrid_layer_specs import (
    hybrid_inference_stack_spec as default_hybrid_inference_stack_spec,
)
from megatron.core.models.hybrid.hybrid_layer_specs import (
    hybrid_stack_spec as default_hybrid_stack_spec,
)
from megatron.core.models.hybrid.hybrid_layer_specs import with_norm_backend
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.post_training.modelopt.hybrid.model_specs import get_hybrid_stack_modelopt_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.transformer import ModuleSpec
from megatron.core.transformer.enums import AttnBackend
from megatron.training.models.hybrid import (
    HybridModelBuilder,
    HybridModelConfig,
    resolve_hybrid_stack_spec,
)
from megatron.training.vocab_utils import calculate_padded_vocab_size

DEFAULT_MAMBA_CHUNK_SIZE = 128


def transformer_engine_hybrid_stack_spec() -> ModuleSpec:
    """Return the default Hybrid stack spec with Transformer Engine layers.

    This is a named function (not a lambda) to allow proper serialization
    and reconstruction from checkpoints. Named functions can be imported
    via their module path, unlike lambdas.

    Returns:
        Default Hybrid stack specification from megatron.core.
    """
    return default_hybrid_stack_spec


def modelopt_hybrid_stack_spec(config: "HybridModelConfig | None" = None) -> ModuleSpec:
    """Hybrid stack specification for quantization with ModelOpt.

    Uses Norm instead of TENorm and ColumnParallelLinear/RowParallelLinear
    instead of TE layers to enable proper quantizer insertion by ModelOpt.

    Args:
        config: Optional Hybrid configuration object.

    Returns:
        Module specification for quantization-ready Hybrid stack.
    """
    return get_hybrid_stack_modelopt_spec(local_core_attention=False, remap_te_layernorm=True)


def get_default_hybrid_stack_spec(config: "HybridModelConfig") -> ModuleSpec:
    """Determine the most appropriate Hybrid stack specification based on configuration.

    Args:
        config: Hybrid configuration object.

    Returns:
        Appropriate module specification based on config.
    """
    transformer = getattr(config, "transformer", config)
    if transformer.transformer_impl == "inference_optimized":
        return default_hybrid_inference_stack_spec
    if config.restore_modelopt_state:
        return modelopt_hybrid_stack_spec(config)
    return transformer_engine_hybrid_stack_spec()


def configure_mamba_chunk_size(stack_spec: ModuleSpec, chunk_size: int) -> ModuleSpec:
    """Return a stack spec whose Mamba mixer uses the requested scan chunk size.

    Args:
        stack_spec: Hybrid stack specification.
        chunk_size: Chunk size of the Mamba scan.

    Returns:
        ``stack_spec`` for the default chunk size, otherwise a configured copy.
    """
    if chunk_size == DEFAULT_MAMBA_CHUNK_SIZE:
        return stack_spec

    configured_spec = copy.deepcopy(stack_spec)
    mixer_spec = configured_spec.submodules.mamba_layer.submodules.mixer
    mixer_spec.params = {**mixer_spec.params, "chunk_size": chunk_size}
    return configured_spec


def use_local_core_attention(stack_spec: ModuleSpec) -> ModuleSpec:
    """Return a copy of a stack spec whose attention layers use Megatron Core's local attention.

    Args:
        stack_spec: Hybrid stack specification.

    Returns:
        A copy of ``stack_spec`` with ``DotProductAttention`` as its core attention.
    """
    from megatron.core.transformer.dot_product_attention import DotProductAttention

    local_spec = copy.deepcopy(stack_spec)
    attention_layer = getattr(local_spec.submodules, "attention_layer", None)
    if attention_layer is not None:
        attention_layer.submodules.self_attention.submodules.core_attention = DotProductAttention
    return local_spec


class BridgeHybridModelBuilder(HybridModelBuilder):
    """Hybrid builder supporting stack-spec factories and model-specific settings.

    The configured stack spec may be a ``ModuleSpec`` or a factory that takes no
    arguments or the model config. When it is unset, Bridge's default selection
    applies, which also remaps fused Transformer Engine layer norms for ModelOpt
    checkpoints. The local attention backend and a non-default Mamba chunk size
    are applied to a copy of the resolved spec.
    """

    def _resolve_hybrid_stack_spec(self) -> ModuleSpec:
        """Resolve the stack spec for the configured model.

        Returns:
            Stack specification used to build every stage.
        """
        model_config = self._model_config
        transformer = model_config.transformer
        stack_spec = model_config.hybrid_stack_spec
        if stack_spec is None:
            # Bridge's default selection has no wide-residual stacks; Megatron Core's does.
            if transformer.wide_residual is not None:
                resolved_spec = resolve_hybrid_stack_spec(model_config)
            else:
                resolved_spec = get_default_hybrid_stack_spec(model_config)
        elif isinstance(stack_spec, ModuleSpec):
            resolved_spec = stack_spec
        elif inspect.signature(stack_spec).parameters:
            resolved_spec = stack_spec(model_config)
        else:
            resolved_spec = stack_spec()

        if transformer.attention_backend in {AttnBackend.local, "local"}:
            resolved_spec = use_local_core_attention(resolved_spec)
        return configure_mamba_chunk_size(resolved_spec, model_config.mamba_chunk_size)

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> HybridModel:
        """Build a Hybrid stage from the resolved stack spec.

        Args:
            pg_collection: Process groups used to construct the model.
            pre_process: Whether to include input processing on this stage.
            post_process: Whether to include output processing on this stage.
            vp_stage: Virtual pipeline stage to construct.

        Returns:
            The constructed Hybrid model stage.
        """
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
            model_config.transformer.mtp_num_layers or Symbols.MTP_SEPARATOR in pattern
        ):
            raise ValueError("Separate output vocabulary widths are not supported with MTP.")

        pre_process = (
            pre_process if pre_process is not None else is_pp_first_stage(pg_collection.pp)
        )
        post_process = (
            post_process if post_process is not None else is_pp_last_stage(pg_collection.pp)
        )
        model = HybridModel(
            config=model_config.transformer,
            hybrid_stack_spec=with_norm_backend(
                self._resolve_hybrid_stack_spec(), model_config.transformer.rmsnorm_impl
            ),
            vocab_size=padded_vocab_size,
            max_sequence_length=model_config.seq_length,
            hybrid_layer_pattern=model_config.hybrid_layer_pattern,
            fp16_lm_cross_entropy=model_config.fp16_lm_cross_entropy,
            logit_dtype=model_config.logit_dtype,
            parallel_output=model_config.parallel_output,
            share_embeddings_and_output_weights=model_config.share_embeddings_and_output_weights,
            position_embedding_type=model_config.position_embedding_type,
            rotary_percent=model_config.rotary_percent,
            rotary_base=model_config.rotary_base,
            seq_len_interpolation_factor=model_config.seq_len_interpolation_factor,
            pre_process=pre_process,
            post_process=post_process,
            pg_collection=pg_collection,
            vp_stage=vp_stage,
        )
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


__all__ = [
    "DEFAULT_MAMBA_CHUNK_SIZE",
    "BridgeHybridModelBuilder",
    "configure_mamba_chunk_size",
    "get_default_hybrid_stack_spec",
    "modelopt_hybrid_stack_spec",
    "transformer_engine_hybrid_stack_spec",
    "use_local_core_attention",
]
