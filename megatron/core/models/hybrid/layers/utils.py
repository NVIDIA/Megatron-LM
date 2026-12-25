# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from collections.abc import Callable, Sequence
from dataclasses import replace

from torch import Tensor

from megatron.core.context_parallel.module import prepare_module_cp_input
from megatron.core.packed_seq_params import PackedSeqParams, require_flat
from megatron.core.ssm.gdn_layer_config import GDNLayerConfig
from megatron.core.ssm.kda_layer_config import KDALayerConfig
from megatron.core.ssm.mamba_layer_config import MambaLayerConfig
from megatron.core.ssm.mlp_layer_config import MLPLayerConfig
from megatron.core.transformer.attention_layer_config import AttentionLayerConfig
from megatron.core.transformer.experimental_attention_variant.dsa_layer_config import DSALayerConfig
from megatron.core.transformer.experimental_attention_variant.dsv4_layer_config import (
    CSALayerConfig,
)
from megatron.core.transformer.layer_interface import AuxInputs, LayerAuxOutputs, LayerOutput
from megatron.core.transformer.mla_layer_config import MLALayerConfig
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.moe_layer_config import MoELayerConfig
from megatron.core.transformer.transformer_config import TransformerConfig


class Symbols:
    """Symbols for different layer types and pattern separators."""

    MAMBA = "M"
    GDN = 'G'
    KDA = 'K'
    ATTENTION = "*"
    DS_ATTENTION = "D"
    CSA = "C"  # DSv4 Compressed Sparse Attention (compress_ratio=4)
    HCA = "H"  # DSv4 Heavily Compressed Attention (compress_ratio=128)
    MLA = "+"
    WINDOW = "W"  # DSv4 sliding-window-only attention (compress_ratio=0)
    MLP = "-"
    MOE = 'E'
    PIPE = '|'
    MTP_SEPARATOR = "/"
    # Brackets mark layers that share one EP-overlap schedule entry, e.g. ``[M*E]``.
    # See "Bracketed layer groups" in
    # docs/user-guide/hybrid-model-migration.md.
    GROUP_START = "["
    GROUP_END = "]"
    LAYER_CONFIG_MAP = {
        MAMBA: MambaLayerConfig,
        GDN: GDNLayerConfig,
        KDA: KDALayerConfig,
        ATTENTION: AttentionLayerConfig,
        DS_ATTENTION: DSALayerConfig,
        CSA: CSALayerConfig,
        HCA: CSALayerConfig,
        MLA: MLALayerConfig,
        WINDOW: CSALayerConfig,
        MLP: MLPLayerConfig,
        MOE: MoELayerConfig,
    }
    DSV4_COMPRESS_RATIO_MAP = {CSA: 4, HCA: 128, WINDOW: 0}
    MLA_ATTENTION = {MLA, DS_ATTENTION, CSA, HCA, WINDOW}
    ATTENTION_LAYER_CONFIGS = {AttentionLayerConfig, DSALayerConfig, CSALayerConfig, MLALayerConfig}
    # Dynamic inference keeps these layers' state in the paged KV cache ...
    KV_CACHE_LAYERS = {ATTENTION, DS_ATTENTION, MLA}
    # ... and these layers' state in the per-request recurrent-state cache. MLP and MoE layers
    # keep no inference state, and KDA and the DSv4 layers (CSA, HCA, WINDOW) do not support
    # inference yet, so they get no cache space.
    RECURRENT_STATE_LAYERS = {MAMBA, GDN}

    @classmethod
    def name_sorted_valid_layer_symbols(cls) -> list[str]:
        """Return valid layer symbols sorted by their public attribute names."""
        valid_layer_attrs = []
        for name, value in vars(cls).items():
            if not name.startswith('_') and isinstance(value, str) and is_valid_symbol(value):
                valid_layer_attrs.append((name, value))
        valid_layer_attrs.sort()
        return [value for (_, value) in valid_layer_attrs]


def is_valid_symbol(layer_symbol: str, allow_pipe: bool = False) -> bool:
    """Return whether ``layer_symbol`` identifies a supported layer or allowed pipe.

    Args:
        layer_symbol: Symbol to validate.
        allow_pipe: Whether to also accept the pipeline separator symbol.
    """
    return layer_symbol in Symbols.LAYER_CONFIG_MAP or (allow_pipe and layer_symbol == Symbols.PIPE)


def create_layer_config(config: TransformerConfig, layer_symbol: str) -> TransformerConfig:
    """Create a layer-specific config from a normalized stack-level config.

    Args:
        config: Normalized stack-level config to copy.
        layer_symbol: Symbol identifying the layer config type to create.

    Returns:
        An independent config of the type corresponding to ``layer_symbol``.

    Raises:
        ValueError: If ``layer_symbol`` does not identify a supported hybrid layer.
    """
    if not is_valid_symbol(layer_symbol):
        raise ValueError(f"Unexpected hybrid layer symbol: {layer_symbol}")
    layer_config = Symbols.LAYER_CONFIG_MAP[layer_symbol].from_config(config)
    if type(layer_config) is CSALayerConfig:
        layer_config.compress_ratio = Symbols.DSV4_COMPRESS_RATIO_MAP[layer_symbol]
    return layer_config


def get_layer_symbol_from_config(layer_config: TransformerConfig) -> str:
    """Return the canonical symbol for a layer config.

    Args:
        layer_config: Layer config whose hybrid symbol should be returned.

    Returns:
        The symbol corresponding to ``layer_config``.

    Raises:
        ValueError: If the exact config type or DSv4 compression ratio is unsupported.
    """
    if type(layer_config) is CSALayerConfig:
        for symbol, compress_ratio in Symbols.DSV4_COMPRESS_RATIO_MAP.items():
            if layer_config.compress_ratio == compress_ratio:
                return symbol
        valid_ratios = sorted(Symbols.DSV4_COMPRESS_RATIO_MAP.values())
        raise ValueError(
            f"Unexpected CSALayerConfig compress_ratio: {layer_config.compress_ratio}. "
            f"Expected one of {valid_ratios}."
        )

    for symbol, config_type in Symbols.LAYER_CONFIG_MAP.items():
        if type(layer_config) is config_type:
            return symbol
    raise ValueError(f"Unexpected hybrid layer config type: {type(layer_config).__name__}")


def get_custom_layer_type(layer_config: object) -> type[MegatronModule] | None:
    """Resolve a config's direct implementation reference without a registry or imports."""
    if not isinstance(layer_config, TransformerConfig):
        return None
    layer_type = getattr(layer_config, "layer_type", None)
    if layer_type is None:
        return None
    if not isinstance(layer_type, type) or not issubclass(layer_type, MegatronModule):
        raise TypeError("layer_type must be a MegatronModule subclass.")
    return layer_type


def uses_chunkwise_cp(config: TransformerConfig) -> bool:
    """Check whether a Mamba layer uses chunkwise context parallelism."""
    return type(config) is MambaLayerConfig and config.linear_cp_mode == "chunkwise"


def invoke_custom_layer(layer: MegatronModule, hidden_states: Tensor, inputs: AuxInputs) -> Tensor:
    """Apply the custom-layer calling convention in eager and recomputed execution.

    ``inputs.input_ids`` may be None, including in HybridModel's MTP stacks.
    Custom layers must handle missing IDs. Token-dependent MTP execution is not supported.
    A layer that handles shared-prefix batches sets ``supports_shared_prefix``, which
    ``MegatronModule`` declares as False.
    """
    # Specialized stacks can reuse layer construction while running their own layer loop.
    forward_interface = getattr(layer, "forward_interface", None)
    if not callable(forward_interface):
        raise TypeError(
            f"{type(layer).__name__} must implement forward_interface(hidden_states, aux_inputs) "
            "to run in HybridStack."
        )
    if not layer.supports_shared_prefix:
        require_flat(inputs.packed_seq_params, type(layer).__name__)

    input_ids = inputs.input_ids
    padding_mask = inputs.padding_mask
    # Compatibility boundary for external layers that declare a whole-module layout.
    # Built-in branches use the same converter inside their residual read/write pair.
    target_layout = (
        getattr(layer, "cp_input_layout", None) or layer.config.linear_attention_cp_layout
    )
    hidden_states, packed_seq_params, reverse = prepare_module_cp_input(
        layer,
        hidden_states,
        inputs.packed_seq_params,
        target_layout=target_layout,
        attention_mask=inputs.attention_mask,
    )
    if reverse is not None:
        forward = replace(
            reverse,
            source_partition_mode=reverse.target_partition_mode,
            target_partition_mode=reverse.source_partition_mode,
        )
        input_ids = forward.convert(input_ids, seq_dim=1)
        padding_mask = (
            ~forward.convert(~padding_mask, seq_dim=1) if padding_mask is not None else None
        )
        if packed_seq_params is None:
            packed_seq_params = PackedSeqParams(qkv_format="sbhd", cp_partition_mode=target_layout)
    if (
        reverse is not None
        or inputs.recompute.residual_stream_plan
        or inputs.packed_sequence_cp_metadata is not None
    ):
        inputs = AuxInputs(
            attention_mask=inputs.attention_mask,
            rotary=inputs.rotary,
            packed_seq_params=packed_seq_params,
            padding_mask=padding_mask,
            input_ids=input_ids,
        )
    result = forward_interface(hidden_states, inputs)
    output = validate_custom_layer_output(hidden_states, result)
    return reverse.convert(output) if reverse is not None else output


def validate_custom_layer_output(hidden_states: Tensor, result: LayerOutput) -> Tensor:
    """Require a shape-preserving activation with no deferred bias from a custom layer."""
    if not (
        isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], LayerAuxOutputs)
    ):
        raise TypeError("A custom forward_interface must return (Tensor, LayerAuxOutputs).")
    output, aux_outputs = result
    if aux_outputs.bias is not None:
        raise ValueError("A custom hybrid layer must apply its bias before returning.")
    if not isinstance(output, Tensor) or output.shape != hidden_states.shape:
        raise ValueError("A custom hybrid layer must return a tensor with the input shape.")
    return output


def validate_shared_rotary_config(
    layer_configs: Sequence[TransformerConfig], kv_channels: int, position_embedding_type: str
) -> None:
    """Require standard attention layers to match the model's shared RoPE width.

    MLA, DSA, and CSA construct their own rotary embeddings and are not constrained here.
    """
    if position_embedding_type not in ("rope", "yarn"):
        return
    for layer_config in layer_configs:
        if type(layer_config) is AttentionLayerConfig and layer_config.kv_channels != kv_channels:
            raise ValueError(
                f"AttentionLayerConfig.kv_channels ({layer_config.kv_channels}) must match "
                f"HybridModel config.kv_channels ({kv_channels}) when using "
                f"position_embedding_type={position_embedding_type!r}: decoder and MTP "
                "attention layers use the model's shared rotary embeddings."
            )


def get_attention_variant_loss_scale_func(
    layer_configs: Sequence[TransformerConfig],
) -> Callable[[Tensor], None] | None:
    """Return the scheduler loss-scale hook required by the architecture's indexers."""
    if any(
        type(layer_config) in (DSALayerConfig, CSALayerConfig) for layer_config in layer_configs
    ):
        from megatron.core.transformer.experimental_attention_variant.dsa import (
            DSAIndexerLossAutoScaler,
        )

        return DSAIndexerLossAutoScaler.set_loss_scale
    return None


def validate_tp_comm_overlap(
    config: TransformerConfig, segment: str, has_mtp: bool = False
) -> None:
    """Validate TP communication overlap support for built-in hybrid layers.

    Args:
        config: Config whose TP communication overlap setting should be validated.
        segment: Layer symbols governed by ``config``.
        has_mtp: Whether this model instance will build an MTP block.

    Raises:
        ValueError: If TP communication overlap is enabled with MLA, DSA, DSv4 attention, or MTP.
    """
    unsupported_features: list[str] = []
    if Symbols.MLA in segment:
        unsupported_features.append("MLA")
    if Symbols.DS_ATTENTION in segment:
        unsupported_features.append("DSA")
    if any(symbol in segment for symbol in (Symbols.CSA, Symbols.HCA, Symbols.WINDOW)):
        unsupported_features.append("DSv4 attention")
    if has_mtp:
        unsupported_features.append("MTP")

    if not config.tp_comm_overlap or not unsupported_features:
        return

    raise ValueError(
        "TP communication overlap is not supported with hybrid "
        f"{'/'.join(unsupported_features)} layers. Set tp_comm_overlap=False."
    )
