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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/deepseek/deepseek_v4_bridge.py
# Source license: Apache-2.0.

"""Bridge for the DeepSeek-V4 model family.

The bridge covers DeepSeek-V4 variants that share the ``deepseek_v4`` HF config
schema. It derives dimension- and layer-dependent fields from the HF config and
dispatches checkpoint import by tensor dtype so FP8 and FP8+MXFP4 formats can
share the same conversion path.

Checkpoint format notes: DeepSeek-V4 uses a custom serialisation format that
differs from standard HuggingFace Transformers naming conventions:

  - embed.weight            (not model.embed_tokens.weight)
  - head.weight             (not lm_head.weight)
  - norm.weight             (not model.norm.weight)
  - layers.N.attn_norm.weight / layers.N.ffn_norm.weight
  - layers.N.attn.wq_a / wq_b / wkv / wo_a / wo_b …
  - layers.N.ffn.gate / experts / shared_experts …
  - layers.N.hc_attn_fn / hc_attn_base / hc_attn_scale  (Hyper-Connections)
  - layers.N.hc_ffn_fn  / hc_ffn_base  / hc_ffn_scale
  - hc_head_fn / hc_head_base / hc_head_scale            (global HC head, learned output contraction)
  - mtp.N.*                                               (MTP layers)

Quantisation schemes: Two on-disk formats coexist in this family. The bridge
dispatches purely on tensor dtype, so the same code path handles both:

  Released variant     Attn / shared experts     Routed experts
  -------------------  ------------------------  ----------------------------
  Flash (post-trained) FP8_E4M3 + F8_E8M0 (...)  MXFP4 packed I8 + F8_E8M0
  Flash-Base / Pro /   FP8_E4M3 + F32  (...)     FP8_E4M3 + F32 (...)
  Pro-Base (raw)

All scale tensors are 128x128 block-tile geometry (scale.shape[i] == ceil(weight.shape[i]/128))
except the MXFP4 expert path, where scale is per-row over 32-element K-tiles.
``maybe_modify_loaded_hf_weight`` flattens both F8_E8M0 and F32 scales to
F32 via ``.to(torch.float32)`` and selects the tile expansion automatically.
All weights are dequantised to bfloat16 during import.

MoE router note: The first ``moe_num_hash_layers`` MoE positions in the hybrid
pattern contain a `tid2eid` buffer (int32 vocab→expert lookup table). Buffers are
not parameters, so Megatron does not expose them via `named_parameters()`.
The bridge maps `tid2eid` with an `AutoMapping`, since conversion covers
persistent buffers as well as parameters.

Megatron-Core prerequisites:
  - HyperConnectionModule
  - DSv4HybridSelfAttention / CompressedSparseAttention / CSAIndexer / Compressor
  - Hash-routing tid2eid support and SwiGLU clamp
  - Separate MTP e_proj / h_proj modules with hyper-connections
"""

from collections.abc import Sequence
from typing import Any, Dict, Mapping

import torch
from transformers import PretrainedConfig

from megatron.bridge.conversion import quantization_utils
from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge, WeightConversionTask
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    ColumnParallelMapping,
    GatedMLPMapping,
    HCAlphaMapping,
    ReplicatedMapping,
)
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource
from megatron.bridge.models.common.hybrid.hybrid_builder import transformer_engine_hybrid_stack_spec
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_config import DeepSeekV4ModelConfig
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer.enums import AttnBackend

try:
    import transformer_engine  # noqa: F401

    HAVE_TE = True
except (ImportError, ModuleNotFoundError):
    HAVE_TE = False


_DSV4_LAYER_TYPE_TO_COMPRESS_RATIO = {
    "sliding_attention": 0,
    "compressed_sparse_attention": 4,
    "heavily_compressed_attention": 128,
}

_DSV4_COMPRESS_RATIO_TO_LAYER_TYPE = {
    ratio: layer_type for layer_type, ratio in _DSV4_LAYER_TYPE_TO_COMPRESS_RATIO.items()
}

_DSV4_FUSED_DSA_WRAPPERS = (
    "compactify_wrapper",
    "dense_attn_score_recompute_wrapper",
    "dense_indexer_backward_wrapper",
    "dense_indexer_score_recompute_wrapper",
    "indexer_backward_wrapper",
    "indexer_forward_wrapper",
    "indexer_top_k_wrapper",
    "sparse_attention_backward_wrapper",
    "sparse_attn_score_recompute_wrapper",
    "sparse_indexer_score_recompute_wrapper",
)


def deepseek_v4_supports_blackwell_fused_kernels() -> bool:
    """Return whether DSv4 Blackwell-only fused kernels should default on."""
    if not torch.cuda.is_available():
        return False

    major, _minor = torch.cuda.get_device_capability()
    return major >= 10


def deepseek_v4_supports_fused_dsa_kernels() -> bool:
    """Return whether DSv4 fused DSA kernels can be enabled."""
    try:
        from cudnn import DSA
        from flash_mla import flash_mla_sparse_fwd
    except ImportError:
        return False

    return callable(flash_mla_sparse_fwd) and all(
        callable(getattr(DSA, wrapper, None)) for wrapper in _DSV4_FUSED_DSA_WRAPPERS
    )


def set_deepseek_v4_pipeline_model_parallel_layout(
    model_cfg: DeepSeekV4ModelConfig, *, logical_layers_per_stage: Sequence[int] | None = None
) -> None:
    """Set matching native hybrid segments and pipeline layout metadata.

    DSv4 logical blocks contain an attention layer followed by a MoE layer.
    Keep those pairs together while splitting across PP/VPP stages. The native
    pattern controls MCore's layer allocation; the layout metadata records one
    decoder entry per physical layer, plus embedding and MTP/loss placement.
    Configurations without a hybrid pattern retain the legacy GPT layout.

    Args:
        model_cfg: DeepSeek-V4 model config to configure in place.
        logical_layers_per_stage: Optional block counts in VPP-major, PP-minor
            order. Otherwise distribute logical blocks as evenly as possible
            while keeping the hash-routed MoE blocks on the embedding stage.
    """
    pp_size = model_cfg.pipeline_model_parallel_size or 1
    vp_size = getattr(model_cfg, "virtual_pipeline_model_parallel_size", None) or 1
    if pp_size < 1 or vp_size < 1:
        raise ValueError("Pipeline and virtual pipeline sizes must be positive.")

    pattern = getattr(model_cfg, "hybrid_layer_pattern", None)
    main_pattern, separator, mtp_pattern = (pattern or "").partition(Symbols.MTP_SEPARATOR)
    main_pattern = main_pattern.replace(Symbols.PIPE, "")
    num_layers = int(getattr(model_cfg, "num_layers", 0) or 0)
    if pattern:
        blocks = [main_pattern[i : i + 2] for i in range(0, len(main_pattern), 2)]
        if any(
            len(block) != 2
            or block[0] not in {Symbols.WINDOW, Symbols.CSA, Symbols.HCA}
            or block[1] != Symbols.MOE
            for block in blocks
        ):
            raise ValueError("DSv4 hybrid layers must alternate W/C/H attention and E MoE layers.")
        if num_layers and num_layers != len(main_pattern):
            raise ValueError("num_layers must match the physical DSv4 hybrid layer count.")
    else:
        blocks = ["decoder"] * num_layers

    if pp_size == 1:
        if vp_size != 1:
            raise ValueError("DSv4 virtual pipeline parallelism requires PP > 1.")
        model_cfg.pipeline_model_parallel_layout = None
        if pattern:
            model_cfg.hybrid_layer_pattern = main_pattern + separator + mtp_pattern
        return
    if not blocks:
        model_cfg.pipeline_model_parallel_layout = None
        return

    num_stages = pp_size * vp_size
    if logical_layers_per_stage is None:
        # MCore requires every hash-routed MoE layer on the embedding stage, the only one that owns the token
        # IDs. Grow that stage when an even split would leave hash layers behind; otherwise the split is even.
        num_hash_blocks = min(len(blocks), int(getattr(model_cfg, "moe_num_hash_layers", 0) or 0))
        base, extra = divmod(len(blocks), num_stages)
        first = max(base + int(extra > 0), num_hash_blocks)
        base, extra = divmod(len(blocks) - first, num_stages - 1)
        counts = [first] + [base + int(stage < extra) for stage in range(num_stages - 1)]
    else:
        counts = list(logical_layers_per_stage)
        if (
            len(counts) != num_stages
            or any(not isinstance(count, int) or count < 0 for count in counts)
            or sum(counts) != len(blocks)
        ):
            raise ValueError(
                f"Expected {num_stages} nonnegative stage counts summing to {len(blocks)} logical layers."
            )

    mtp_layers = int(getattr(model_cfg, "mtp_num_layers", 0) or 0)
    layout: list[list[str]] = []
    segments: list[str] = []
    offset = 0
    for stage_idx, count in enumerate(counts):
        stage = ["embedding"] if stage_idx == 0 else []
        stage.extend(["decoder"] * count * (2 if pattern else 1))
        if stage_idx == num_stages - 1:
            stage.extend(["mtp"] * mtp_layers)
            stage.append("loss")
        layout.append(stage)
        if pattern:
            segments.append("".join(blocks[offset : offset + count]))
        offset += count

    model_cfg.pipeline_model_parallel_layout = layout
    if pattern:
        model_cfg.hybrid_layer_pattern = Symbols.PIPE.join(segments) + separator + mtp_pattern


def _dsv4_num_hash_layers(hf_config) -> int:
    num_hash_layers = getattr(hf_config, "num_hash_layers", None)
    if num_hash_layers is not None:
        return int(num_hash_layers)

    mlp_layer_types = getattr(hf_config, "mlp_layer_types", None)
    if mlp_layer_types is None:
        return 0

    n_hash = 0
    for layer_type in mlp_layer_types:
        if layer_type != "hash_moe":
            break
        n_hash += 1

    if any(layer_type == "hash_moe" for layer_type in mlp_layer_types[n_hash:]):
        raise ValueError("DeepSeek-V4 hash MoE layers must be a contiguous prefix.")

    return n_hash


def _dsv4_compress_ratios(hf_config) -> list[int]:
    num_hidden_layers = int(hf_config.num_hidden_layers)
    num_mtp_layers = int(getattr(hf_config, "num_nextn_predict_layers", 0) or 0)
    expected_len = num_hidden_layers + num_mtp_layers

    compress_ratios = getattr(hf_config, "compress_ratios", None)
    if compress_ratios is not None:
        ratios = [int(ratio) for ratio in compress_ratios]
    else:
        layer_types = getattr(hf_config, "layer_types", None)
        compress_rates = getattr(hf_config, "compress_rates", None)
        if layer_types is None or compress_rates is None:
            raise ValueError(
                "HF config missing 'compress_ratios' and native 'layer_types'/'compress_rates'. "
                "DeepSeek-V4 requires per-layer compression ratios."
            )

        ratios = []
        for layer_type in layer_types:
            if layer_type == "sliding_attention":
                ratios.append(0)
            elif layer_type in compress_rates:
                ratios.append(int(compress_rates[layer_type]))
            elif layer_type in _DSV4_LAYER_TYPE_TO_COMPRESS_RATIO:
                ratios.append(_DSV4_LAYER_TYPE_TO_COMPRESS_RATIO[layer_type])
            else:
                raise ValueError(f"Unsupported DeepSeek-V4 attention layer type: {layer_type!r}")

    if len(ratios) == num_hidden_layers and num_mtp_layers:
        ratios.extend([0] * num_mtp_layers)

    if len(ratios) < expected_len:
        raise ValueError(
            f"DeepSeek-V4 compression ratios length ({len(ratios)}) is shorter than "
            f"num_hidden_layers + num_nextn_predict_layers ({expected_len})."
        )

    return ratios[:expected_len]


# ---------------------------------------------------------------------------
# Hybrid layer-pattern helpers
#
# DeepSeek-V4 is expressed on Megatron's ``HybridModel`` by splitting every
# logical DSv4 block into TWO hybrid layers: an attention-only layer whose symbol
# encodes the per-layer compression (W=sliding-window/ratio 0, C=CSA/ratio 4,
# H=HCA/ratio 128) followed by a MoE-only layer (E). A DSv4 model with a flat
# per-layer compress-ratio list ``[0, 4, 128, ...]`` therefore becomes the pattern
# ``WE CE HE ...`` (and ``/WE`` per MTP depth). This mirrors the GPT-form-to-hybrid
# translation used by the upstream ``hybrid_dsv4`` recipe.
# ---------------------------------------------------------------------------

# Native symbols are available in both supported MCore pins.
_DSV4_RATIO_TO_HYBRID_SYMBOL = {0: Symbols.WINDOW, 4: Symbols.CSA, 128: Symbols.HCA}
_DSV4_HYBRID_SYMBOL_TO_RATIO = {
    symbol: ratio for ratio, symbol in _DSV4_RATIO_TO_HYBRID_SYMBOL.items()
}
_DSV4_MTP_HYBRID_PATTERN = Symbols.WINDOW + Symbols.MOE


def _dsv4_hybrid_layer_pattern(compress_ratios: list[int], num_hidden_layers: int) -> str:
    """Build the main hybrid ``hybrid_layer_pattern`` from flat per-layer compress ratios.

    Each logical DSv4 layer contributes an attention symbol (from its compression
    ratio) immediately followed by a MoE symbol, e.g. ratio list ``[0, 4, 128]`` ->
    ``"WECEHE"``.

    Args:
        compress_ratios: Flat per-logical-layer compression ratios (0, 4, or 128).
        num_hidden_layers: Number of logical DSv4 decoder layers.

    Returns:
        The main-decoder hybrid layer pattern string (2 * ``num_hidden_layers`` symbols).
    """
    parts = []
    for ratio in compress_ratios[:num_hidden_layers]:
        try:
            attn_symbol = _DSV4_RATIO_TO_HYBRID_SYMBOL[int(ratio)]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported DeepSeek-V4 compression ratio {ratio!r}; expected one of "
                f"{sorted(_DSV4_RATIO_TO_HYBRID_SYMBOL)}."
            ) from exc
        parts.append(attn_symbol + Symbols.MOE)
    return "".join(parts)


def _dsv4_hybrid_csa_compress_ratios(
    main_pattern: str, mtp_pattern: str, num_mtp: int
) -> list[int]:
    """Per-hybrid-layer compression ratios covering the main decoder and every MTP depth.

    Produces one entry per actual hybrid layer (C->4, H->128, everything else->0),
    matching the length MCore's ``dsv4_hybrid`` validation expects
    (``>= num_layers + mtp_num_layers``). MoE (``E``) and window (``W``) layers map
    to ratio 0.

    Args:
        main_pattern: Main-decoder hybrid pattern (e.g. ``"WECEHE"``).
        mtp_pattern: Per-MTP-depth hybrid pattern (e.g. ``"WE"``); may be empty.
        num_mtp: Number of MTP depths.

    Returns:
        Per-hybrid-layer compression ratios for the full (main + MTP) layer set.
    """
    ratios = [_DSV4_HYBRID_SYMBOL_TO_RATIO.get(symbol, 0) for symbol in main_pattern]
    for _ in range(num_mtp):
        ratios += [_DSV4_HYBRID_SYMBOL_TO_RATIO.get(symbol, 0) for symbol in mtp_pattern]
    return ratios


def _dsv4_use_mxfp4_export(hf_param: str, weight: torch.Tensor, source_scale: torch.Tensor) -> bool:
    """Routed DSv4 experts use packed MXFP4; all other scaled weights export as FP8."""
    if ".ffn.experts." not in hf_param or ".shared_experts." in hf_param:
        return False
    return quantization_utils.is_mxfp4_e2m1_scale_geometry(weight, source_scale)


def _dsv4_check_quantized_source(
    hf_param: str | Mapping[str, str], hf_state_dict: Mapping[str, torch.Tensor], hf_config: Any
) -> None:
    """Reject quantized source layouts that the ``.scale`` dequantization would misread.

    DeepSeek-V4 checkpoints pair each FP8 weight with a ``<name>.scale`` tensor over
    128x128 blocks, and each packed MXFP4 expert weight with one over 32-column tiles.
    The base loader separately dequantizes FP8 weights that have a ``<name>_scale_inv``
    companion, with the checkpoint's ``weight_block_size``. Rejecting those companions
    and other FP8 block sizes keeps every source tensor on exactly one of the two paths.

    Raises:
        ValueError: If the checkpoint declares FP8 blocks other than 128x128, or a weight
            has a ``_scale_inv`` companion.
    """
    block = quantization_utils.FP8_BLOCK_SIZE
    block_size = quantization_utils.fp8_weight_block_size(hf_config)
    if block_size is not None and block_size != (block, block):
        raise ValueError(
            f"DeepSeek-V4 FP8 weights use {block}x{block} scale blocks, but the checkpoint "
            f"declares weight_block_size={list(block_size)}."
        )
    for name in hf_param.values() if isinstance(hf_param, Mapping) else (hf_param,):
        if f"{name}_scale_inv" in hf_state_dict:
            raise ValueError(
                f"DeepSeek-V4 checkpoints pair quantized weights with '.scale' tensors, but "
                f"{name} has a '_scale_inv' companion."
            )


# ---------------------------------------------------------------------------
# Custom mapping helpers
# ---------------------------------------------------------------------------


class _ReplicatedOptional(ReplicatedMapping):
    """ReplicatedMapping for CSA-optional weights (compressor / indexer).

    Sets allow_hf_name_mismatch=True so the export path does not validate
    the HF key against the real checkpoint's key set.  Compressor and indexer
    weights only exist on non-hash layers; when we build a tiny smoke-test
    model whose layer indices don't match the production compress_ratios, a
    strict hf_keys check would wrongly skip those weights.

    resolve_wildcards() uses type(self)(...) which preserves this subclass,
    so allow_hf_name_mismatch stays True after wildcard expansion.
    """

    def __init__(self, megatron_param: str, hf_param: str) -> None:
        super().__init__(megatron_param, hf_param)
        self.allow_hf_name_mismatch = True


class _AutoOptional(AutoMapping):
    """AutoMapping for weights synthesized when absent from an HF checkpoint."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.allow_hf_name_mismatch = True


# ---------------------------------------------------------------------------
# Bridge registration
# ---------------------------------------------------------------------------


@MegatronModelBridge.register_bridge(
    source="DeepseekV4ForCausalLM", target=HybridModel, model_type="deepseek_v4"
)
class DeepSeekV4Bridge(MegatronModelBridge):
    """Megatron Bridge implementation for DeepSeek-V4 causal language models.

    DeepSeek-V4 is built on Megatron-Core's :class:`HybridModel`: each logical
    DSv4 block is expressed as an attention-only hybrid layer (``W``/``C``/``H``)
    followed by a MoE-only hybrid layer (``E``), driven by ``hybrid_layer_pattern``
    and :func:`transformer_engine_hybrid_stack_spec`. See the module docstring for the checkpoint
    naming implications of this split.
    """

    MODEL_CONFIG_CLASS = DeepSeekV4ModelConfig

    # ------------------------------------------------------------------
    # Model configuration
    # ------------------------------------------------------------------

    @staticmethod
    def configure_pipeline_layout(model_cfg: DeepSeekV4ModelConfig) -> None:
        """Set the pipeline stages of a DSv4 model for checkpoint conversion.

        MCore's HybridModel takes its stage boundaries from the ``|`` segments of
        ``hybrid_layer_pattern``, and the layout must list one decoder entry per
        physical layer, so conversion uses the same segmentation as the recipes.

        Args:
            model_cfg: DeepSeek-V4 model config with its pipeline parallel size
                set; updated in place.
        """
        set_deepseek_v4_pipeline_model_parallel_layout(model_cfg)

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Map a DeepSeek-V4 HF config to ``DeepSeekV4ModelConfig`` kwargs."""
        config_kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        use_dsa_kernel_fusion = (
            deepseek_v4_supports_blackwell_fused_kernels()
            and deepseek_v4_supports_fused_dsa_kernels()
        )

        # ---- Rotary embeddings (YaRN) ----
        # Two separate RoPE bases in V4:
        #   - compress_rope_theta for compressed-KV layers
        #   - rope_theta for pure sliding-window layers (layers 0,1)
        # Megatron keeps the regular and compressed CSA RoPE bases separately.
        rope_params = (
            getattr(hf_config, "rope_scaling", None)
            or getattr(hf_config, "rope_parameters", None)
            or {}
        )
        if "compress" in rope_params:
            main_rope_params = rope_params.get("main", {})
            compress_rope_params = rope_params["compress"]
        else:
            main_rope_params = rope_params
            compress_rope_params = rope_params
        rotary_base = float(main_rope_params.get("rope_theta", hf_config.rope_theta))  # 10000
        # A flat rope_scaling dict can carry the main base, so flat configs take the compressed
        # base from compress_rope_theta. Transformers' nested schema keeps it in
        # rope_parameters["compress"], which its model reads, and leaves compress_rope_theta at
        # the class default.
        compress_rotary_base = getattr(
            hf_config, "compress_rope_theta", compress_rope_params.get("rope_theta", rotary_base)
        )
        if "compress" in rope_params:
            compress_rotary_base = compress_rope_params.get("rope_theta", compress_rotary_base)

        # ---- CSA (Compressed Sparse Attention) ----
        # Legacy configs ship compress_ratios, while native Transformers configs
        # expose layer_types + compress_rates. MCore consumes the flattened list.
        _cr = _dsv4_compress_ratios(hf_config)
        _mtp = getattr(hf_config, "num_nextn_predict_layers", None)
        if _mtp is None:
            import logging

            logging.warning(
                "HF config missing 'num_nextn_predict_layers'; defaulting to 0. "
                "DeepSeek-V4-Flash uses num_nextn_predict_layers=1."
            )
            _mtp = 0
        num_hidden_layers = hf_config.num_hidden_layers

        # ---- Hybrid layer pattern ----
        # Split each logical DSv4 layer into an attention-only layer (symbol from its
        # compression ratio) + a MoE-only layer, then append one "/WE" MTP depth per
        # nextn-predict layer. The Hybrid finalize() combines the main pattern with
        # mtp_hybrid_override_pattern and derives num_layers from it.
        main_pattern = _dsv4_hybrid_layer_pattern(_cr, num_hidden_layers)
        mtp_pattern = _DSV4_MTP_HYBRID_PATTERN if _mtp else ""
        if _mtp:
            config_kwargs["mtp_hybrid_override_pattern"] = mtp_pattern

        config_kwargs.update(
            # ---- Attention ----
            experimental_attention_variant="dsv4_hybrid",
            multi_latent_attention=True,
            # HybridModel builds its heterogeneous per-layer stack from the hybrid layer
            # pattern (set below) via the standard hybrid stack. That config-aware spec
            # reuses GPT's dsv4_hybrid attention module for the C/H/W symbols, so the
            # attention layers are numerically identical to the GPT-form dsv4_hybrid path.
            # Keep a named factory so checkpoint reload does not deserialize the
            # unused module templates in the expanded MCore stack.
            hybrid_stack_spec=transformer_engine_hybrid_stack_spec,
            qk_layernorm=True,
            normalization="RMSNorm",
            add_bias_linear=False,
            # V4 MLA geometry
            # head_dim = 512 (nope_dim + rope_dim = 448 + 64)
            v_head_dim=hf_config.head_dim,  # 512
            qk_pos_emb_head_dim=hf_config.qk_rope_head_dim,  # 64
            # HF's partial_rotary_factor (0.125) is relative to head_dim (512); the rope split is
            # already fully encoded by qk_pos_emb_head_dim (64). The generic partial_rotary_factor
            # -> rotary_percent mapping would shrink the rope cache to 64*0.125 = 8 dims: the
            # unfused path then silently rotates only 8 of 64 rope dims, and the fused MLA rope
            # kernel reads cos/sin out of bounds (garbage values -> the SFT loss NaN).
            rotary_percent=1.0,
            # qk_head_dim and kv_lora_rank derived automatically in DSv4HybridConfig
            q_lora_rank=hf_config.q_lora_rank,  # 1024
            output_projection_groups=hf_config.o_groups,  # 8
            output_projection_lora_rank=hf_config.o_lora_rank,  # 1024
            apply_rope_fusion=True,
            rope_type="yarn",
            rotary_base=rotary_base,
            csa_compress_rotary_base=float(compress_rotary_base),  # 160000
            rotary_scaling_factor=float(compress_rope_params["factor"]),  # 16
            original_max_position_embeddings=int(
                compress_rope_params["original_max_position_embeddings"]
            ),  # 65536
            beta_fast=float(compress_rope_params.get("beta_fast", 32)),
            beta_slow=float(compress_rope_params.get("beta_slow", 1)),
            # DSv4 has no mscale in HF config; Set both equal to cancel out (like DSv3).
            mscale=1.0,
            mscale_all_dim=1.0,
            hybrid_layer_pattern=main_pattern,
            num_layers=len(main_pattern),
            # Per-hybrid-layer compression ratios (doubled relative to the flat GPT-form list:
            # each logical layer -> [attn_ratio, 0]; each MTP depth -> [0, 0]).
            csa_compress_ratios=_dsv4_hybrid_csa_compress_ratios(main_pattern, mtp_pattern, _mtp),
            csa_window_size=hf_config.sliding_window,  # 128
            # DSA indexer geometry (matches index_n_heads / index_head_dim / index_topk in config)
            dsa_indexer_n_heads=hf_config.index_n_heads,  # 64
            dsa_indexer_head_dim=hf_config.index_head_dim,  # 128
            dsa_indexer_topk=hf_config.index_topk,  # 512
            dsa_kernel_backend="cudnn" if use_dsa_kernel_fusion else "none",
            # ---- Hyper-Connections (mHC) ----
            enable_mhc_connections=True,
            mhc_num_residual_streams=hf_config.hc_mult,  # 4
            # DeepSeek-V4 adds rms_norm_eps inside the square root of the mHC mapping norm.
            # Only the unfused mHC path supports that, so the bridge maps it on every GPU;
            # recipes that enable fused mHC also set mhc_norm_eps_inside_sqrt=False.
            mhc_norm_eps_inside_sqrt=True,
            use_fused_mhc=False,
            mhc_sinkhorn_iterations=hf_config.hc_sinkhorn_iters,  # 20
            # ---- MoE ----
            gated_linear_unit=True,
            moe_grouped_gemm=True,
            moe_router_pre_softmax=False,  # V4 uses post-topk normalisation
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
            moe_flex_dispatcher_num_sms=16,
            moe_permute_fusion_into_hybridep=False,
            moe_router_load_balancing_type="noaux_tc",
            moe_shared_expert_overlap=True,
            moe_router_score_function=hf_config.scoring_func,  # "sqrtsoftplus"
            moe_router_enable_expert_bias=True,
            moe_router_dtype="fp32",
            moe_permute_fusion=True,
            moe_aux_loss_coeff=0.0,
            moe_router_topk=hf_config.num_experts_per_tok,  # 6
            moe_router_topk_scaling_factor=hf_config.routed_scaling_factor,  # 1.5
            # Hash routing. MCore counts MoE positions in the hybrid pattern rather than all
            # hybrid symbols, so this remains the logical HF hash-layer count.
            moe_num_hash_layers=_dsv4_num_hash_layers(hf_config),  # 3 for DSv4 Flash
            hash_moe_vocab_size=hf_config.vocab_size,  # 129280
            # SwiGLU activation clamp
            activation_func_clamp_value=hf_config.swiglu_limit,  # 10.0
            # MoE placement is driven by the hybrid layer pattern (the E symbols), not by
            # moe_layer_freq; keep it uniform so HybridModel never treats a layer as dense.
            moe_layer_freq=1,
            moe_shared_expert_intermediate_size=hf_config.moe_intermediate_size
            * hf_config.n_shared_experts,
            # ---- MTP ----
            mtp_num_layers=getattr(hf_config, "num_nextn_predict_layers", 0) or None,
            # ---- Misc ----
            share_embeddings_and_output_weights=bool(hf_config.tie_word_embeddings),
            gradient_accumulation_fusion=True,
            bias_dropout_fusion=True,
            cross_entropy_fusion_impl="te",
            cross_entropy_loss_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            hidden_dropout=0.0,
            attention_softmax_in_fp32=False,
            make_vocab_size_divisible_by=1280,
            seq_length=4096,
            # Bridge's HybridModelProvider default, which the builder config does not share.
            attention_backend=AttnBackend.flash,
        )
        return config_kwargs

    # ------------------------------------------------------------------
    # Export: HF config reconstruction
    # ------------------------------------------------------------------

    @classmethod
    def megatron_to_hf_config(cls, provider: DeepSeekV4ModelConfig) -> dict:
        hf_cfg = super(DeepSeekV4Bridge, cls).megatron_to_hf_config(provider)

        # Recover the flat GPT-form view (one entry per logical DSv4 layer) from the
        # hybrid layer pattern. The main decoder alternates attention/MoE symbols, so the
        # attention symbols (even positions) give the per-logical-layer compression.
        hybrid_pattern = getattr(provider, "hybrid_layer_pattern", None) or ""
        main_pattern = hybrid_pattern.split(Symbols.MTP_SEPARATOR)[0].replace(Symbols.PIPE, "")
        attn_symbols = main_pattern[::2]
        num_hidden_layers = len(attn_symbols)
        symbol_to_ratio = {Symbols.WINDOW: 0, Symbols.CSA: 4, Symbols.HCA: 128}
        flat_ratios = [symbol_to_ratio[symbol] for symbol in attn_symbols]

        hf_cfg["num_hidden_layers"] = num_hidden_layers
        hf_cfg["num_nextn_predict_layers"] = getattr(provider, "mtp_num_layers", None) or 0
        num_mtp = hf_cfg["num_nextn_predict_layers"]

        num_hash_layers = getattr(provider, "moe_num_hash_layers", 0)
        hf_cfg["num_hash_layers"] = num_hash_layers
        hf_cfg["mlp_layer_types"] = ["hash_moe"] * min(num_hidden_layers, num_hash_layers) + [
            "moe"
        ] * max(0, num_hidden_layers - num_hash_layers)
        hf_cfg["swiglu_limit"] = getattr(provider, "activation_func_clamp_value", 0.0)
        hf_cfg["o_groups"] = provider.output_projection_groups
        hf_cfg["o_lora_rank"] = provider.output_projection_lora_rank

        hf_cfg["compress_ratios"] = flat_ratios + [0] * num_mtp
        hf_cfg["layer_types"] = [_DSV4_COMPRESS_RATIO_TO_LAYER_TYPE[ratio] for ratio in flat_ratios]
        hf_cfg["compress_rates"] = {
            "compressed_sparse_attention": _DSV4_LAYER_TYPE_TO_COMPRESS_RATIO[
                "compressed_sparse_attention"
            ],
            "heavily_compressed_attention": _DSV4_LAYER_TYPE_TO_COMPRESS_RATIO[
                "heavily_compressed_attention"
            ],
        }

        hf_cfg["sliding_window"] = getattr(provider, "csa_window_size", 128)
        hf_cfg["hc_mult"] = getattr(provider, "mhc_num_residual_streams", 4)
        hf_cfg["hc_sinkhorn_iters"] = getattr(provider, "mhc_sinkhorn_iterations", 20)
        hf_cfg["n_shared_experts"] = getattr(
            provider, "moe_shared_expert_intermediate_size", 0
        ) // hf_cfg.get("moe_intermediate_size", 1)

        # Invert the import's MLA geometry: head_dim -> v_head_dim, qk_rope_head_dim -> qk_pos_emb_head_dim.
        # Import pins rotary_percent to 1.0, but Transformers derives qk_rope_head_dim as
        # head_dim * partial_rotary_factor, so export the factor that reproduces the RoPE width.
        hf_cfg["head_dim"] = provider.v_head_dim
        hf_cfg["partial_rotary_factor"] = provider.qk_pos_emb_head_dim / provider.v_head_dim

        # Import replaces the context length and router aux-loss coefficient with training settings, and this
        # export keeps the reference config's RoPE parameters, so let the reference supply these fields as well.
        for hf_name in (
            "max_position_embeddings",
            "router_aux_loss_coef",
            "aux_loss_alpha",
            "rope_theta",
        ):
            hf_cfg.pop(hf_name, None)

        return hf_cfg

    # ------------------------------------------------------------------
    # FP8 / MXFP4 dequantisation on import
    # ------------------------------------------------------------------

    def maybe_modify_loaded_hf_weight(self, hf_param, hf_state_dict: Mapping[str, torch.Tensor]):
        """Dequantise quantized weights using their accompanying block-scale tensor.

        V4 stores attention/embedding weights as float8_e4m3fn with 128x128-block
        scales, and expert FFN weights as MXFP4 packed (I8, 2 nibbles/byte) with
        F8_E8M0 per-32-element scales.  For dict hf_param (GatedMLPMapping etc.),
        dequantizes each key independently so expert gate/up weights are handled.
        Optional CSA indexer weights may use the legacy flat name or the native
        Transformers scorer submodule name.
        """
        if (
            isinstance(hf_param, str)
            and hf_param.endswith(".ffn.gate.bias")
            and hf_param not in hf_state_dict
        ):
            return torch.zeros(self.hf_config.n_routed_experts, dtype=torch.float32)

        if isinstance(hf_param, str) and hf_param not in hf_state_dict:
            legacy_param = hf_param.replace(
                ".indexer.scorer.weights_proj.", ".indexer.weights_proj."
            )
            if legacy_param in hf_state_dict:
                hf_param = legacy_param
        # Dequantizing here leaves no E4M3 or MXFP4 tensor for the base loader's `_scale_inv` step.
        _dsv4_check_quantized_source(hf_param, hf_state_dict, getattr(self, "hf_config", None))
        # The check above admits only 128x128 FP8 blocks, so a one-row weight's grid is not
        # read as per-row tiles.
        return quantization_utils.maybe_dequantize_hf_quantized_weight(
            hf_param, hf_state_dict, fp8_block_scales=True
        )

    # ------------------------------------------------------------------
    # Weight mapping registry
    # ------------------------------------------------------------------

    def mapping_registry(self) -> MegatronMappingRegistry:  # noqa: C901
        """HF-checkpoint <-> Megatron ``HybridModel`` weight mappings for DeepSeek-V4.

        Each logical DSv4 layer ``i`` maps to two hybrid layers: the attention-only
        layer at ``decoder.layers.{2*i}`` and the MoE-only layer at
        ``decoder.layers.{2*i + 1}``. Because DSv4 always enables hyper-connections,
        every hybrid layer is wrapped in a ``HyperConnectionHybridLayer``, so the inner
        transformer weights live under ``...inner_layer.*`` and the per-layer mHC weights
        under ``...hyper_connection.*``. MTP depths nest their own two-layer HybridStack
        under ``mtp.layers.{k}.mtp_model_layer.layers.{0,1}.*``.
        """
        hf_config = self.hf_config
        num_hidden_layers = int(hf_config.num_hidden_layers)
        num_mtp = getattr(hf_config, "num_nextn_predict_layers", 0) or 0
        # Released checkpoints keep the indexer score projection outside `scorer`. Map the name the source uses,
        # so exports keyed by mapping name (e.g. the ModelOpt quantized export) need no rename.
        hf_state = getattr(getattr(self, "hf_pretrained", None), "state", None)
        state_source = getattr(hf_state, "source", None)
        hf_keys = (
            frozenset(state_source.get_all_keys()) if state_source is not None else frozenset()
        )

        def _indexer_weights_proj(ck: str) -> str:
            legacy = f"{ck}.attn.indexer.weights_proj.weight"
            return legacy if legacy in hf_keys else f"{ck}.attn.indexer.scorer.weights_proj.weight"

        def _hc_alpha_mappings(hc_prefix: str, hf_scale_param: str) -> list:
            """mHC alpha triplet: one 3-vector hc_*_scale <-> alpha_pre/post/res scalars."""
            return [
                HCAlphaMapping(f"{hc_prefix}.alpha_pre", hf_scale_param, 0),
                HCAlphaMapping(f"{hc_prefix}.alpha_post", hf_scale_param, 1),
                HCAlphaMapping(f"{hc_prefix}.alpha_res", hf_scale_param, 2),
            ]

        def _attention_layer_mappings(layer_prefix: str, ck: str) -> list:
            """Mappings for one attention hybrid layer (wrapper prefix ``layer_prefix``).

            ``ck`` is the HF checkpoint prefix (e.g. ``layers.3`` or ``mtp.0``). The
            compressor/indexer weights only exist on CSA/HCA layers; they are declared
            for every attention layer and tolerated-absent (``_ReplicatedOptional``) on
            window-only layers.
            """
            inner = f"{layer_prefix}.inner_layer"
            core = f"{inner}.self_attention.core_attention"
            hc = f"{layer_prefix}.hyper_connection"
            out = [
                AutoMapping(f"{inner}.input_layernorm.weight", f"{ck}.attn_norm.weight"),
                # Q down / Q norm / Q up (MLA)
                AutoMapping(
                    f"{inner}.self_attention.linear_q_down_proj.weight", f"{ck}.attn.wq_a.weight"
                ),
                AutoMapping(
                    f"{inner}.self_attention.q_layernorm.weight", f"{ck}.attn.q_norm.weight"
                ),
                AutoMapping(
                    f"{inner}.self_attention.linear_q_up_proj.weight", f"{ck}.attn.wq_b.weight"
                ),
                # KV (single projection) / KV norm
                AutoMapping(
                    f"{inner}.self_attention.linear_kv_proj.weight", f"{ck}.attn.wkv.weight"
                ),
                AutoMapping(
                    f"{inner}.self_attention.kv_layernorm.weight", f"{ck}.attn.kv_norm.weight"
                ),
                # MLM #7971 adds a TE module; the fallback keeps the bare 2D parameter.
                ReplicatedMapping(
                    f"{inner}.self_attention.linear_o_group_proj.weight", f"{ck}.attn.wo_a.weight"
                ),
                ReplicatedMapping(
                    f"{inner}.self_attention.linear_o_group_proj", f"{ck}.attn.wo_a.weight"
                ),
                AutoMapping(f"{inner}.self_attention.linear_proj.weight", f"{ck}.attn.wo_b.weight"),
                # Attention sink: split by TP (size = num_heads // TP on each rank)
                ColumnParallelMapping(f"{core}.attn_sink", f"{ck}.attn.attn_sink"),
                # Compressor (CSA/HCA layers only). All compressor linears are duplicated -> replicated.
                _ReplicatedOptional(
                    f"{core}.compressor.linear_wkv.weight", f"{ck}.attn.compressor.wkv.weight"
                ),
                _ReplicatedOptional(
                    f"{core}.compressor.linear_wgate.weight", f"{ck}.attn.compressor.wgate.weight"
                ),
                _ReplicatedOptional(f"{core}.compressor.ape", f"{ck}.attn.compressor.ape"),
                _ReplicatedOptional(
                    f"{core}.compressor.norm.weight", f"{ck}.attn.compressor.norm.weight"
                ),
                # Indexer (CSA layers only) and its own sub-compressor.
                _ReplicatedOptional(
                    f"{core}.indexer.linear_wq_b.weight", f"{ck}.attn.indexer.wq_b.weight"
                ),
                _ReplicatedOptional(
                    f"{core}.indexer.linear_weights_proj.weight", _indexer_weights_proj(ck)
                ),
                _ReplicatedOptional(
                    f"{core}.indexer.compressor.linear_wkv.weight",
                    f"{ck}.attn.indexer.compressor.wkv.weight",
                ),
                _ReplicatedOptional(
                    f"{core}.indexer.compressor.linear_wgate.weight",
                    f"{ck}.attn.indexer.compressor.wgate.weight",
                ),
                _ReplicatedOptional(
                    f"{core}.indexer.compressor.ape", f"{ck}.attn.indexer.compressor.ape"
                ),
                _ReplicatedOptional(
                    f"{core}.indexer.compressor.norm.weight",
                    f"{ck}.attn.indexer.compressor.norm.weight",
                ),
                # Hyper-connection wrapping the attention residual (mHC not in AutoMapping registry).
                ReplicatedMapping(f"{hc}.mapping_proj.weight", f"{ck}.hc_attn_fn"),
                ReplicatedMapping(f"{hc}.bias", f"{ck}.hc_attn_base"),
            ]
            out += _hc_alpha_mappings(hc, f"{ck}.hc_attn_scale")
            return out

        def _moe_layer_mappings(layer_prefix: str, ck: str, *, sequential_experts: bool) -> list:
            """Mappings for one MoE hybrid layer (wrapper prefix ``layer_prefix``).

            ``sequential_experts`` also emits the per-local-expert (non-grouped) form used
            by ModelOpt pruning; MTP layers ship grouped experts only.
            """
            inner = f"{layer_prefix}.inner_layer"
            hc = f"{layer_prefix}.hyper_connection"
            out = [
                AutoMapping(f"{inner}.pre_mlp_layernorm.weight", f"{ck}.ffn_norm.weight"),
                # MoE router weight, expert bias, and hash-routing lookup table (buffer).
                AutoMapping(f"{inner}.mlp.router.weight", f"{ck}.ffn.gate.weight"),
                # Import gives a learned router whose source checkpoint has no bias a zero one.
                # Once training moves it, saving writes it although the source lacks the key.
                _AutoOptional(
                    f"{inner}.mlp.router.expert_bias",
                    f"{ck}.ffn.gate.bias",
                    export_if_missing_from_source=True,
                ),
                AutoMapping(f"{inner}.mlp.router.tid2eid", f"{ck}.ffn.gate.tid2eid"),
                # Routed expert MLP (w1=gate, w3=up, w2=down in V4 naming).
                GatedMLPMapping(
                    megatron_param=f"{inner}.mlp.experts.linear_fc1.weight*",
                    gate=f"{ck}.ffn.experts.*.w1.weight",
                    up=f"{ck}.ffn.experts.*.w3.weight",
                ),
                AutoMapping(
                    f"{inner}.mlp.experts.linear_fc2.weight*", f"{ck}.ffn.experts.*.w2.weight"
                ),
                # Shared expert MLP.
                GatedMLPMapping(
                    megatron_param=f"{inner}.mlp.shared_experts.linear_fc1.weight",
                    gate=f"{ck}.ffn.shared_experts.w1.weight",
                    up=f"{ck}.ffn.shared_experts.w3.weight",
                ),
                AutoMapping(
                    f"{inner}.mlp.shared_experts.linear_fc2.weight",
                    f"{ck}.ffn.shared_experts.w2.weight",
                ),
                # Hyper-connection wrapping the MoE residual.
                ReplicatedMapping(f"{hc}.mapping_proj.weight", f"{ck}.hc_ffn_fn"),
                ReplicatedMapping(f"{hc}.bias", f"{ck}.hc_ffn_base"),
            ]
            if sequential_experts:
                out += [
                    GatedMLPMapping(
                        megatron_param=f"{inner}.mlp.experts.local_experts.*.linear_fc1.weight",
                        gate=f"{ck}.ffn.experts.*.w1.weight",
                        up=f"{ck}.ffn.experts.*.w3.weight",
                    ),
                    AutoMapping(
                        f"{inner}.mlp.experts.local_experts.*.linear_fc2.weight",
                        f"{ck}.ffn.experts.*.w2.weight",
                    ),
                ]
            out += _hc_alpha_mappings(hc, f"{ck}.hc_ffn_scale")
            return out

        mappings = []

        # ------ Embeddings / LM head / final norm / global HC head ------
        mappings += [
            AutoMapping("embedding.word_embeddings.weight", "embed.weight"),
            AutoMapping("output_layer.weight", "head.weight"),
            # HybridModel names the final normalization weight differently from GPTModel.
            AutoMapping("decoder.final_norm.weight", "norm.weight"),
            # Global HC head (lives on the HybridStack, not a parallel module -> replicated).
            ReplicatedMapping("decoder.hc_head_fn", "hc_head_fn"),
            ReplicatedMapping("decoder.hc_head_base", "hc_head_base"),
            ReplicatedMapping("decoder.hc_head_scale", "hc_head_scale"),
        ]

        # ------ Main decoder layers (attention at 2*i, MoE at 2*i + 1) ------
        for i in range(num_hidden_layers):
            ck = f"layers.{i}"
            mappings += _attention_layer_mappings(f"decoder.layers.{2 * i}", ck)
            mappings += _moe_layer_mappings(
                f"decoder.layers.{2 * i + 1}", ck, sequential_experts=True
            )

        # ------ MTP layers ------
        # Each MTP depth owns its embed/hidden norms, e/h projections, final norm, and HC
        # head, plus a nested two-layer HybridStack (window attention + MoE) under
        # ``mtp_model_layer.layers.{0,1}``.
        for k in range(num_mtp):
            ck = f"mtp.{k}"
            mg = f"mtp.layers.{k}"
            mappings += [
                AutoMapping(f"{mg}.enorm.weight", f"{ck}.enorm.weight"),
                AutoMapping(f"{mg}.hnorm.weight", f"{ck}.hnorm.weight"),
                AutoMapping(f"{mg}.final_layernorm.weight", f"{ck}.norm.weight"),
                # e_proj / h_proj are separate ColumnParallelLinear modules (mHC MTP path).
                AutoMapping(f"{mg}.e_proj.weight", f"{ck}.e_proj.weight"),
                AutoMapping(f"{mg}.h_proj.weight", f"{ck}.h_proj.weight"),
                # Per-MTP-layer HC head (output contraction); mirrors decoder.hc_head_*.
                ReplicatedMapping(f"{mg}.hc_head_fn", f"{ck}.hc_head_fn"),
                ReplicatedMapping(f"{mg}.hc_head_base", f"{ck}.hc_head_base"),
                ReplicatedMapping(f"{mg}.hc_head_scale", f"{ck}.hc_head_scale"),
            ]
            mappings += _attention_layer_mappings(f"{mg}.mtp_model_layer.layers.0", ck)
            mappings += _moe_layer_mappings(
                f"{mg}.mtp_model_layer.layers.1", ck, sequential_experts=False
            )

        return MegatronMappingRegistry(*mappings)

    # ------------------------------------------------------------------
    # Export: restore HF quantized weight/scale pairs
    # ------------------------------------------------------------------

    def maybe_modify_converted_hf_weight(
        self,
        task: WeightConversionTask,
        converted_weights_dict: Dict[str, torch.Tensor],
        hf_state_dict: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Restore the DSv4 source checkpoint's keys and quantized weight layout.

        Import synthesizes a zero expert bias for a learned router whose source checkpoint
        has none, and export omits that bias again while it is still zero. A bias that
        training changed decides expert selection, so it is kept; its mapping sets
        ``export_if_missing_from_source``, so saving writes it to an extra shard. When
        ``task.skip_requantize`` is true, skip the source codec; the generic export path
        casts only explicit torch dtypes and retains native dtypes in ``"megatron"`` mode.
        """
        omitted_expert_biases = {
            key
            for key, value in converted_weights_dict.items()
            if key.endswith(".ffn.gate.bias")
            and key not in hf_state_dict
            and not torch.any(value).item()
        }
        if omitted_expert_biases:
            converted_weights_dict = {
                key: value
                for key, value in converted_weights_dict.items()
                if key not in omitted_expert_biases
            }
        if task.skip_requantize:
            return converted_weights_dict

        # The hash router uses int32 internally. Restore the release's wider table
        # without reading its values or rounding any trained weights.
        for name, weight in converted_weights_dict.items():
            if name.endswith(".tid2eid") and weight.dtype == torch.int32 and name in hf_state_dict:
                source = getattr(hf_state_dict, "source", None)
                dtype = (
                    source.source_dtypes[name]
                    if isinstance(source, SafeTensorsStateSource)
                    else hf_state_dict[name].dtype
                )
                if dtype == torch.int64:
                    converted_weights_dict = {**converted_weights_dict, name: weight.long()}

        return quantization_utils.requantize_hf_weight_scale_pairs(
            converted_weights_dict,
            hf_state_dict,
            use_mxfp4=_dsv4_use_mxfp4_export,
            fp8_block_scales=True,
        )

    def hf_source_encoding_scale_keys(self, hf_pretrained) -> set[str] | None:
        """Qualify packed expert scales using the DeepSeek-V4 source format."""
        source = getattr(getattr(hf_pretrained, "state", None), "source", None)
        if not isinstance(source, SafeTensorsStateSource):
            return None
        config = hf_pretrained.config
        text = getattr(config, "text_config", config)
        expert_dtype = (
            text.get("expert_dtype", "")
            if isinstance(text, dict)
            else getattr(text, "expert_dtype", "")
        )
        packed = str(expert_dtype).lower().startswith(("fp4", "mxfp4"))
        return source.encoded_scale_keys(packed_weights=packed)

    def prepare_plain_hf_export_config(self, config: PretrainedConfig, native_dtype) -> None:
        """Describe plain expert weights with the DeepSeek-V4 dtype aliases."""
        super().prepare_plain_hf_export_config(config, native_dtype)
        aliases = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}
        for scope in (config, getattr(config, "text_config", None)):
            if scope is None:
                continue
            values = scope if isinstance(scope, dict) else vars(scope)
            if "expert_dtype" in values:
                dtype = values["dtype"]
                if isinstance(dtype, str):
                    dtype = getattr(torch, dtype)
                values["expert_dtype"] = aliases.get(dtype, str(dtype).removeprefix("torch."))
