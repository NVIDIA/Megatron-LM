# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Declarative configuration of the Bridge-local DeepSeek-V4.1 text model."""

from dataclasses import dataclass
from typing import ClassVar

from megatron.bridge.models.common.hybrid.model_config import BridgeHybridModelConfig
from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.bridge.models.deepseek.deepseek_v41.modeling import kernels

LAYER_RECOMPUTE_MODULES = ("mla_up_proj", "mhc")
"""Selective ``recompute_modules`` that the DeepSeek-V4.1 layers implement."""


@dataclass
class DeepSeekV41TransformerConfig(TransformerConfig):
    """Transformer settings of DeepSeek-V4.1: CSA2 attention, single-pass mHC and Engram.

    The model is two hybrid layers per released block: the attention layer of block ``i`` is
    physical layer ``2 * i`` and its MoE layer is ``2 * i + 1``. Every layer list below is
    indexed by zero-based physical layer, as in Megatron Core's DeepSeek configs.

    The inherited ``csa_compress_ratios`` holds one entry per physical layer (0 on MoE layers
    and on sliding-window-only attention layers). ``csa_window_size``,
    ``csa_compress_rotary_base``, ``dsa_indexer_n_heads``, ``dsa_indexer_head_dim`` and
    ``dsa_indexer_topk`` are inherited too.

    The inherited ``dsa_kernel_backend`` selects how the sparse attention and the sparse indexer
    loss run: ``"cudnn"`` on Megatron Core's fused FlashMLA/cuDNN kernels, ``"none"`` in plain
    PyTorch. Left unset, the kernels are used where they can run and are tested (see
    :func:`~.modeling.kernels.unavailable_reason`).

    Activation recomputation is ``recompute_granularity="full"``, or ``"selective"`` with
    ``recompute_modules`` out of ``"mla_up_proj"`` (the attention query is projected again in
    backward) and ``"mhc"`` (blocks of ``mhc_recompute_layer_num`` layers keep only the residual
    streams they end with; unset, a pipeline stage is one block).

    ``fp8`` with ``fp8_recipe="mxfp8"`` quantizes the GEMMs of the attention projections, the
    indexer's query projection, the Engram projection and the MoE layers, as the DeepSeek-V4.1
    recipe does. The compressor, the indexer's key and weight projections, the grouped output
    projection, the hyper connections and the sparse attention itself stay in the model's dtype.
    With ``fp8_param`` the quantized projections and experts keep their weights in MXFP8 instead
    of the model's dtype: imported weights are quantized once, and an export returns them as
    they were quantized.
    """

    q_lora_rank: int = 1280
    """Rank of the low-rank query projection."""

    v_head_dim: int = 512
    """Width of an attention head, and of the key/value latent all heads share."""

    qk_pos_emb_head_dim: int = 64
    """Trailing channels of a head that carry the rotary position."""

    output_projection_groups: int = 8
    """Head groups of the grouped low-rank output projection."""

    output_projection_lora_rank: int = 1024
    """Rank of each group of the output projection."""

    attention_rotary_base: float = 10000.0
    """RoPE base of sliding-window-only layers, which do not apply YaRN."""

    rotary_scaling_factor: float = 16.0
    """YaRN scaling factor of layers with a compression ratio."""

    original_max_position_embeddings: int = 65536
    """YaRN training context of layers with a compression ratio."""

    beta_fast: float = 32.0
    """YaRN rotation count below which a dimension keeps its frequency."""

    beta_slow: float = 1.0
    """YaRN rotation count above which a dimension is fully rescaled."""

    csa2_kv_source_layers: list[int] | None = None
    """Attention layers that compress their own input into the shared keys/values."""

    csa2_index_source_layers: list[int] | None = None
    """Attention layers that select compressed positions with their own indexer."""

    csa2_candidate_source_layer: int | None = None
    """Index source whose block-level selection bounds every later index source."""

    csa2_candidate_topk_blocks: int = 2048
    """Blocks the candidate source keeps per query."""

    csa2_candidate_block_size: int = 8
    """Compressed positions per candidate block."""

    mhc_epsilon: float = 1e-6
    """Epsilon of the hyper-connection collapse weights and Sinkhorn normalizations."""

    engram_layers: list[int] | None = None
    """Attention layers that add an Engram lookup to the residual streams before attending."""

    engram_table_vocab_size: int | None = None
    """Lower bound of every Engram table's prime row count."""

    engram_max_ngram_size: int = 4
    """Longest hashed n-gram; orders 2 to this size each get their own tables."""

    engram_n_heads: int = 8
    """Hash heads, and so tables, per n-gram order."""

    engram_head_dim: int = 256
    """Width of an Engram table row."""

    engram_pad_token_id: int | None = None
    """Token that stands in for a lookback before the start of a document."""

    engram_projection_use_muon: bool = True
    """Whether Muon updates an Engram's projection of the looked-up rows, as it does the other
    weight matrices. With False the scalar optimizer updates it. The projection is the largest
    matrix by far (157M elements in the released model), and the padded layout of Megatron's
    layer-wise optimizer gives every data-parallel rank a shard of the largest tensor's size."""

    engram_compressed_vocab_size: int | None = None
    """Size of the compressed token ID space that the n-grams are hashed over."""

    engram_token_map_path: str | None = None
    """``.pt`` file with the 1-D compressed ID of every token, built from the tokenizer."""

    engram_freeze_tables: bool = False
    """Exclude the Engram tables from training."""

    variable_seq_lengths: bool = True
    """A pipeline stage sends its state inside the activation tensor, whose width therefore
    varies with the state; the stages exchange the tensor's shape with every send."""

    def _validate_cp_layouts(self) -> None:
        """Run Core's layout checks for a model whose own attention handles contiguous slices.

        Core rejects contiguous attention slices of batches packed by a
        ``sequence_packing_scheduler`` for every attention variant but its own ``dsv4_hybrid``.
        The DeepSeek-V4.1 layers attend over contiguous slices of packed documents themselves,
        so the remaining checks run as they do for that variant.
        """
        variant = self.experimental_attention_variant
        self.experimental_attention_variant = "dsv4_hybrid"
        try:
            super()._validate_cp_layouts()
        finally:
            self.experimental_attention_variant = variant

    def finalize(self) -> None:
        """Run the deferred Megatron Core post-init, then settle ``dsa_kernel_backend``.

        The selective recompute modules that the DeepSeek-V4.1 layers implement stay in
        ``recompute_modules``.

        Raises:
            ValueError: If the fused kernels are requested but cannot run this model here.
        """
        requested = self.dsa_kernel_backend
        own: list[str] = []
        if self.recompute_granularity == "selective" and self.recompute_modules:
            # Megatron Core ties these names to its own MLA and mHC modules, which this model
            # does not build. Keep them out of Core's checks; the layers here implement them.
            own = [name for name in self.recompute_modules if name in LAYER_RECOMPUTE_MODULES]
            self.recompute_modules = [name for name in self.recompute_modules if name not in own]
        super().finalize()
        self.recompute_modules = [*self.recompute_modules, *own]
        reason = None
        if requested != "none":
            reason = kernels.unavailable_reason(self, requested=requested == "cudnn")
        if requested == "cudnn" and reason is not None:
            raise ValueError(f"dsa_kernel_backend='cudnn' cannot run here: {reason}.")
        self.dsa_kernel_backend = "none" if requested == "none" or reason is not None else "cudnn"


@dataclass(kw_only=True)
class DeepSeekV41ModelConfig(BridgeHybridModelConfig):
    """Build settings of the Bridge-local DeepSeek-V4.1 text model.

    The model is built from a per-layer config list rather than a hybrid layer pattern, so
    ``hybrid_layer_pattern`` stays unset.
    """

    builder: ClassVar[str] = (
        "megatron.bridge.models.deepseek.deepseek_v41.deepseek_v41_builder.DeepSeekV41ModelBuilder"
    )
    transformer_config_class: ClassVar[type[TransformerConfig]] = DeepSeekV41TransformerConfig

    def validate(self) -> None:
        """Check the settings against what the Bridge-local model supports.

        Raises:
            ValueError: If the architecture settings are inconsistent.
            NotImplementedError: If a parallelism or execution mode is not supported.
        """
        super().validate()
        self._validate_execution()
        self._validate_attention()
        self._validate_engram()

    def _validate_execution(self) -> None:
        if self.hybrid_layer_pattern is not None or self.hybrid_stack_spec is not None:
            raise ValueError(
                "DeepSeek-V4.1 builds its layers from the transformer config; leave "
                "hybrid_layer_pattern and hybrid_stack_spec unset."
            )
        if self.position_embedding_type != "none":
            raise ValueError("DeepSeek-V4.1 attention layers apply their own rotary embedding.")
        if self.share_embeddings_and_output_weights:
            raise ValueError("DeepSeek-V4.1 does not tie its embedding and output weights.")
        if self.tensor_model_parallel_size != 1 or self.sequence_parallel:
            raise NotImplementedError("DeepSeek-V4.1 currently requires TP=1.")
        if self.context_parallel_size != 1:
            # A rank reads the last tokens of the rank before it, so the ranks must hold
            # consecutive slices of the sequence, and the same slices in every layer.
            if self.linear_cp_layout != "contiguous" or self.attention_cp_layout != "contiguous":
                raise ValueError(
                    "DeepSeek-V4.1 context parallelism splits the sequence into contiguous "
                    "slices; set linear_cp_layout and attention_cp_layout to 'contiguous'."
                )
            if self.dynamic_context_parallel or self.hierarchical_context_parallel_sizes:
                raise NotImplementedError(
                    "DeepSeek-V4.1 context parallelism uses one static group; dynamic and "
                    "hierarchical context parallelism are not supported."
                )
        stages = self.pipeline_model_parallel_size * (
            self.virtual_pipeline_model_parallel_size or 1
        )
        if stages > 1:
            if (self.num_layers or 0) // 2 < stages:
                raise ValueError(
                    f"{(self.num_layers or 0) // 2} DeepSeek-V4.1 blocks cannot fill {stages} "
                    "pipeline stages; every stage needs at least one block."
                )
            if not self.variable_seq_lengths:
                # A stage sends its state along with the residual streams, in a tensor whose
                # width depends on the state; the stages exchange its shape with every send.
                raise ValueError(
                    "DeepSeek-V4.1 pipeline parallelism requires variable_seq_lengths=True."
                )
            if self.pipeline_dtype not in (None, self.params_dtype):
                raise ValueError(
                    "DeepSeek-V4.1 sends its activations between pipeline stages unchanged; "
                    "pipeline_dtype must equal params_dtype."
                )
        if self.dsa_kernel_backend not in (None, "none", "cudnn"):
            raise ValueError(
                "DeepSeek-V4.1 runs dsa_kernel_backend 'cudnn' or 'none', not "
                f"{self.dsa_kernel_backend!r}."
            )
        if self.cuda_graph_impl not in ("none", "full_iteration"):
            raise NotImplementedError(
                "DeepSeek-V4.1 runs in a full-iteration CUDA graph only, not with "
                f"cuda_graph_impl={self.cuda_graph_impl!r}."
            )
        if self.cuda_graph_impl == "full_iteration":
            # A captured step replays fixed shapes and reads nothing back from the device.
            # Where packed documents sit decides the shapes of the layers, and a pipeline
            # stage reads the layout of the state it receives.
            if self.sequence_packing_scheduler is not None:
                raise NotImplementedError(
                    "A DeepSeek-V4.1 full-iteration CUDA graph needs ordinary [sequence, batch] "
                    "inputs; leave sequence_packing_scheduler unset."
                )
            if stages > 1:
                raise NotImplementedError(
                    "A DeepSeek-V4.1 full-iteration CUDA graph needs a single pipeline stage."
                )
        if self.recompute_granularity == "selective":
            modules = list(self.recompute_modules or [])
            if not modules or set(modules) - set(LAYER_RECOMPUTE_MODULES):
                raise NotImplementedError(
                    "DeepSeek-V4.1 selective recomputation covers recompute_modules "
                    f"{list(LAYER_RECOMPUTE_MODULES)}, not {self.recompute_modules}."
                )
            block = self.mhc_recompute_layer_num
            if block is not None and (isinstance(block, bool) or block < 1):
                raise ValueError("mhc_recompute_layer_num must be a positive number of layers.")
        if self.mtp_num_layers or self.fp4:
            raise NotImplementedError("DeepSeek-V4.1 MTP and FP4 are not supported yet.")
        if self.fp8:
            if self.fp8_recipe != "mxfp8":
                raise NotImplementedError(
                    "DeepSeek-V4.1 FP8 training is tested with fp8_recipe='mxfp8' only, not "
                    f"{self.fp8_recipe!r}."
                )
        if self.enable_mhc_connections:
            raise ValueError(
                "Disable Core mHC expansion/contraction: the DeepSeek-V4.1 layers own their "
                "single-pass hyper connections."
            )
        if self.mhc_num_residual_streams < 1 or self.mhc_sinkhorn_iterations < 1:
            raise ValueError("DeepSeek-V4.1 requires at least one residual stream and iteration.")
        if not self.num_moe_experts:
            raise ValueError("DeepSeek-V4.1 requires MoE layers; set num_moe_experts.")
        if self.moe_num_hash_layers:
            raise ValueError("DeepSeek-V4.1 uses learned MoE routing in every layer.")

    def _validate_attention(self) -> None:
        num_layers = self.num_layers
        if not num_layers or num_layers % 2:
            raise ValueError("DeepSeek-V4.1 uses an attention/MoE layer pair for every block.")
        ratios = self.csa_compress_ratios
        if ratios is None or len(ratios) != num_layers:
            raise ValueError("csa_compress_ratios must hold one entry per physical layer.")
        if any(ratio < 0 for ratio in ratios) or any(ratios[1::2]):
            raise ValueError(
                "csa_compress_ratios must be nonnegative and 0 on the (odd) MoE layers."
            )
        if self.num_attention_heads % self.output_projection_groups:
            raise ValueError("The attention heads must divide evenly into output groups.")
        rope = self.qk_pos_emb_head_dim
        if rope % 2 or rope > self.v_head_dim:
            raise ValueError("The rotary width must be even and fit in an attention head.")

        kv_sources = list(self.csa2_kv_source_layers or [])
        index_sources = list(self.csa2_index_source_layers or [])
        for name, layers in (("KV", kv_sources), ("index", index_sources)):
            if len(set(layers)) != len(layers) or any(
                not 0 <= layer < num_layers or layer % 2 or not ratios[layer] for layer in layers
            ):
                raise ValueError(
                    f"CSA2 {name} sources must be distinct attention layers with a compression "
                    "ratio."
                )
        if not set(kv_sources) <= set(index_sources):
            raise ValueError(
                "Every CSA2 KV source must also be an index source: the selection that later "
                "layers reuse has to refer to the keys/values it published."
            )
        # Every layer with a ratio reads the keys/values of the latest KV source.
        published = 0
        for layer in range(0, num_layers, 2):
            if layer in kv_sources:
                published = ratios[layer]
            elif ratios[layer] and ratios[layer] != published:
                raise ValueError(
                    f"Attention layer {layer} has compression ratio {ratios[layer]}, but the "
                    f"latest KV source before it publishes ratio {published}."
                )
        if index_sources:
            for name in ("dsa_indexer_n_heads", "dsa_indexer_head_dim", "dsa_indexer_topk"):
                if not getattr(self, name) or getattr(self, name) < 1:
                    raise ValueError(f"DeepSeek-V4.1 CSA2 requires a positive {name}.")
            if rope > self.dsa_indexer_head_dim:
                raise ValueError("The rotary width must fit in a CSA2 indexer head.")
        candidate_source = self.csa2_candidate_source_layer
        if candidate_source is not None:
            if candidate_source not in index_sources:
                raise ValueError("The CSA2 candidate source must be an index source.")
            capacity = self.csa2_candidate_topk_blocks * self.csa2_candidate_block_size
            if min(self.csa2_candidate_topk_blocks, self.csa2_candidate_block_size) < 1:
                raise ValueError("CSA2 candidate blocks need a positive count and size.")
            if capacity < self.dsa_indexer_topk:
                raise ValueError(
                    "The CSA2 candidate blocks must hold at least dsa_indexer_topk positions."
                )
            if any(
                ratios[layer] != ratios[candidate_source]
                for layer in index_sources
                if layer > candidate_source
            ):
                raise ValueError(
                    "Index sources after the CSA2 candidate source must share its ratio."
                )

    def _validate_engram(self) -> None:
        layers = list(self.engram_layers or [])
        if not layers:
            return
        if len(set(layers)) != len(layers) or any(
            not 0 <= layer < self.num_layers or layer % 2 for layer in layers
        ):
            raise ValueError("Engram layers must be distinct attention layers.")
        for name in (
            "engram_table_vocab_size",
            "engram_compressed_vocab_size",
            "engram_token_map_path",
        ):
            if not getattr(self, name):
                raise ValueError(f"DeepSeek-V4.1 Engram requires {name}.")
        if self.engram_pad_token_id is None or self.engram_pad_token_id < 0:
            raise ValueError("DeepSeek-V4.1 Engram requires engram_pad_token_id.")
        if self.engram_max_ngram_size < 2 or min(self.engram_n_heads, self.engram_head_dim) < 1:
            raise ValueError("Engram needs n-grams of at least two tokens and positive widths.")


__all__ = ["DeepSeekV41ModelConfig", "DeepSeekV41TransformerConfig"]
