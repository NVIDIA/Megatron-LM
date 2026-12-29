# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import argparse
import inspect
import logging
import math
import os
import warnings
from copy import deepcopy
from dataclasses import MISSING, dataclass, field, fields
from typing import Any, Callable, Dict, List, Literal, Optional, Self, Tuple, Union

import torch
import torch.nn.functional as F

from megatron.core._rank_utils import warn_single_rank
from megatron.core.activations import squared_relu
from megatron.core.context_parallel import CPLayout
from megatron.core.enums import Fp4Recipe, Fp8Recipe
from megatron.core.inference.moe import InferenceGroupedGemmBackend
from megatron.core.quantization.quant_config import RecipeConfig
from megatron.core.transformer.cuda_graph_config import (
    ALLOWED_INFERENCE_SCOPES,
    PACKED_DSA_CP_CUDA_GRAPH_WARNING,
    cuda_graph_captures_attention,
    get_deprecated_cuda_graph_modules_migration,
    is_packed_dsa_cp_cuda_graph_experimental,
    is_whole_moe_cuda_graph_scope,
    normalize_cuda_graph_modules,
    normalize_inference_cuda_graph_scope,
    validate_deprecated_cuda_graph_modules_migration_inputs,
    validate_moe_cuda_graph_support,
)
from megatron.core.transformer.enums import (
    AttnBackend,
    CudaGraphModule,
    CudaGraphScope,
    InferenceCudaGraphScope,
    LayerType,
)
from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout
from megatron.core.transformer.wide_residual_config import WideResidualConfig
from megatron.core.utils import experimental_api

from .._rank_utils import log_single_rank
from ..activations import situlu
from ..fusions.fused_bias_geglu import quick_gelu
from ..model_parallel_config import ModelParallelConfig
from ..utils import (
    _validate_dsa_kernel_backend_dependencies,
    get_te_version,
    init_method_normal,
    is_te_min_version,
    is_torch_min_version,
    mup_scaled_init_method_normal,
    scaled_init_method_normal,
)

logger = logging.getLogger(__name__)

try:
    from packaging.version import Version as PkgVersion

    HAVE_PACKAGING = True
except ImportError:
    HAVE_PACKAGING = False


def _validate_dsa_index_share_pipeline_layout(
    layout: PipelineParallelLayerLayout, num_layers: int, topk_freq: int, skip_topk_offset: int
) -> None:
    """Reject a pipeline layout whose model chunks would start on a DSA index-sharing layer.

    With ``dsa_indexer_topk_freq > 1`` a skip layer reuses the top-k of the most recent
    computing layer through the index-share holders of one model chunk's forward, so that
    computing layer must run earlier in the same (PP rank, VPP stage) chunk. The model
    builders check each local chunk once the model is built; this checks every chunk of the
    layout at configuration time, so an invalid PP or VPP layout fails on every rank alike
    and without a GPU.

    Decoder layers are numbered 1..``num_layers`` in the layout's execution order (VPP stage
    major, then PP rank) and MTP layers continue from ``num_layers + 1``. Within a chunk the
    numbers are consecutive, so a chunk is valid exactly when its first DSA layer computes
    its own top-k: every later skip layer of the chunk then finds its source inside the chunk.
    """
    # Lazy import: the DSA module imports this one.
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        is_dsa_skip_topk_layer,
        source_dsa_compute_layer,
    )

    next_decoder_layer = 1
    for vp_stage in range(layout.virtual_pipeline_model_parallel_size):
        for pp_rank in range(layout.pipeline_model_parallel_size):
            chunk = layout.layout[pp_rank][vp_stage]
            num_decoder_layers = chunk.count(LayerType.decoder)
            if num_decoder_layers > 0:
                first_layer = next_decoder_layer
                next_decoder_layer += num_decoder_layers
            elif LayerType.mtp in chunk:
                first_layer = num_layers + 1
            else:
                continue
            if not is_dsa_skip_topk_layer(first_layer, skip_topk_offset, topk_freq):
                continue
            source_layer = source_dsa_compute_layer(first_layer, skip_topk_offset, topk_freq)
            kind = "decoder" if num_decoder_layers > 0 else "MTP"
            raise ValueError(
                f"pipeline_model_parallel_layout {layout!r} is invalid for DSA top-k sharing: "
                f"the chunk at PP rank {pp_rank}, VPP stage {vp_stage} starts on {kind} layer "
                f"{first_layer}, which reuses the top-k of layer {source_layer} from an earlier "
                "chunk. Cross-layer top-k sharing does not cross PP/VPP chunk boundaries, so "
                "every chunk must start on a layer that computes its own top-k "
                f"(dsa_indexer_topk_freq={topk_freq}, "
                f"dsa_indexer_skip_topk_offset={skip_topk_offset})."
            )


def _default_dsa_kernel_backend(
    experimental_attention_variant: Optional[str], apply_dsa_kernel_fusion: Optional[bool]
) -> str:
    """The DSA kernel backend when none is selected: ``cudnn`` for DSv4 hybrid attention
    without the deprecated fusion switch, else ``none``."""
    return (
        "cudnn"
        if experimental_attention_variant == "dsv4_hybrid" and apply_dsa_kernel_fusion is None
        else "none"
    )


def _legacy_dsa_kernel_backend(dsa_kernel_backend: str, apply_dsa_kernel_fusion: bool) -> str:
    """Fold the deprecated DSv4 ``apply_dsa_kernel_fusion`` switch into the backend (True maps
    to ``cudnn``, False to ``none``); raises on a conflicting explicit backend."""
    legacy_backend = "cudnn" if apply_dsa_kernel_fusion else "none"
    if dsa_kernel_backend not in ("none", legacy_backend):
        raise ValueError(
            "Conflicting DSA kernel controls: "
            f"apply_dsa_kernel_fusion={apply_dsa_kernel_fusion} maps to "
            f"dsa_kernel_backend={legacy_backend!r}, but "
            f"dsa_kernel_backend={dsa_kernel_backend!r} was also selected. "
            "Remove apply_dsa_kernel_fusion and use dsa_kernel_backend only."
        )
    return legacy_backend


def resolve_dsa_kernel_backend(
    experimental_attention_variant: Optional[str],
    dsa_kernel_backend: Optional[str],
    apply_dsa_kernel_fusion: Optional[bool],
) -> str:
    """The ``dsa_kernel_backend`` that ``TransformerConfig.__post_init__`` resolves from the
    raw (canonical) attention variant, backend and deprecated fusion switch, without building
    a config (argument-time checks use it): the default when unset, then the fusion switch
    folded in for DSv4 hybrid attention."""
    backend = dsa_kernel_backend
    if backend is None:
        backend = _default_dsa_kernel_backend(
            experimental_attention_variant, apply_dsa_kernel_fusion
        )
    if apply_dsa_kernel_fusion is not None and experimental_attention_variant == "dsv4_hybrid":
        backend = _legacy_dsa_kernel_backend(backend, apply_dsa_kernel_fusion)
    return backend


@dataclass
@experimental_api
class TransformerConfig(ModelParallelConfig):
    """Configuration object for megatron-core transformers.

    The initialization function has an argument for each parameter,
    including those in ModelParallelConfig.
    """

    ####################
    # model architecture
    ####################

    num_layers: int = field(default=0, metadata={"argparse_meta": {"default": None}})
    """Number of transformer layers in a transformer block."""

    loop_architecture: Literal["none", "huginn", "mor"] = "none"
    """Experimental shared-depth decoder; num_layers counts physical layers."""

    loop_prelude_layers: int = 2
    loop_core_layers: int = 4
    loop_iterations: int = 4
    loop_untie_core: bool = False
    """Fixed-depth compute baseline with a separate physical core for each iteration.
    GPT loop: loop_core_layers x loop_iterations physical layers. Hybrid loop (role mode,
    the carrier ablation's 'plain-inject'): the physical core holds loop_iterations equal
    segments cut on block boundaries; segment r runs once, after its own Huginn adapter
    [state; prelude output] -> state, and is followed by its own loop norm (the injection
    carrier's round body with untied weights)."""
    loop_sample_depth: bool = False
    """Sample one depth uniformly from {1, 2, 4, 8}, shared by the TP/EP domain."""

    loop_bptt_iterations: int = 0
    """Differentiate the last K iterations; zero means full BPTT."""

    loop_reuse_sparse_kv: bool = False
    """Reuse first-pass sparse KV and selected indices alongside each later pass's own
    local-window KV. DSv4 uses compressed slots; native DSA uses token positions."""

    loop_shard_packed_sparse_kv: bool = False
    """Keep the first packed DSA visit's latent KV in CP shards and gather it on later visits."""

    loop_compact_packed_window: bool = False
    """Exchange the local causal window of a recurrent DSA pass across packed zigzag CP ranks."""

    gtp_visit_prefetch: bool = False
    """Use the observed dense GTP weight sequence in a fixed PP1 training schedule.
    Verify discovery across ranks before issuing lookahead gathers."""

    loop_gtp_recompute_prefetch: bool = False
    """Prefetch MoK FC1 and FC2 weights in the replay order of each GLM checkpoint."""

    glm54_release_gate: bool = False
    """Use the released two independent RMS-normalized scalar gates with biases.
    Historical checkpoints with learned norm weights keep their original parameterization.
    """

    glm54_release_accuracy: bool = False
    """Use the BF16 GLM-5.4 text reference math, including the release gates.
    No sparse scorer quantization, forced routing, auxiliary draft heads or fused attention.
    """

    loop_sparse_mask_optimization: bool = False
    """Use the sparse empty-row gradient path when its ownership contract is satisfied."""

    loop_direct_query_rope: bool = False
    """Write the absorbed BF16 query and its rotary channels directly to the final layout."""

    loop_rebuild_r2_kv: bool = False
    """For live packed CP attention on the second GLM visit, retain the first visit's
    local KV shard and the compact window. Gather the prefix again before cuDNN backward.
    All eligible CP peers participate regardless of the activation offload fraction."""

    loop_rsbf_offload_sparse_kv: bool = False
    """Keep native DSA first-pass KV and its consumer adjoint in pinned CPU memory between
    uses during two-round RSBF training. Top-k indices remain on the device."""

    loop_sparse_kv_window_size: int = 128
    """Local window in tokens (including the query position) of a native DSA consumer pass.
    DSv4 uses its existing csa_window_size."""

    loop_reuse_indexer: bool = False
    """Use the first round's causal compressed-slot selections on later rounds of a tied
    DSv4 hybrid core. The learned indexer and its training loss run on the source round."""

    loop_recompute: bool = False
    """Checkpoint individual recurrences with non-reentrant autograd."""

    loop_recompute_block_stride: Optional[int] = None
    """Hybrid Huginn loop with loop_recompute: checkpoint every loop_recompute_block_stride core
    sublayers of a round instead of the whole round (block checkpoints). Sublayers are counted
    as for loop_rsbf_block_stride (symbols of the hybrid pattern, so one attention + MLP layer
    is 2); 1 <= stride <= the sublayers one round runs (the core, or one untied segment). It
    need not divide them (the last block is then shorter); equal to them is one block per round,
    bitwise the same as None. The first block of a round also runs the Huginn adapter and the
    last one the loop norm. None keeps one checkpoint per round. Math-neutral: only the saved
    activations and the recompute granularity change."""

    loop_recompute_edges: bool = False
    """Hybrid Huginn loop with loop_recompute_block_stride: also checkpoint the prelude and the
    coda, in blocks of the same stride. The MTP depths and the output layer keep their
    activations."""

    loop_offload_checkpoint_inputs: bool = False
    """Keep the inputs of eager hybrid loop block checkpoints in host memory until replay."""

    loop_checkpoint_input_memory: Literal["pinned", "pageable"] = "pinned"
    """Host allocation for offloaded loop checkpoint boundaries. Pageable storage uses
    synchronous copies and avoids reserving a pinned allocator block per boundary."""

    loop_token_execution: Literal["masked", "compact"] = "compact"
    loop_router_balance_coeff: float = 0.01
    loop_router_z_loss_coeff: float = 0.001

    loop_prelude_sublayers: Optional[int] = None
    """Hybrid loop: number of sublayers (symbols of the main hybrid layer pattern, without
    '|' and the MTP part) that run once before the shared core. Set together with
    loop_coda_sublayers; the core is the remaining sublayers. Replaces loop_prelude_layers /
    loop_core_layers, which apply to the GPT loop only."""

    loop_coda_sublayers: Optional[int] = None
    """Hybrid loop: number of sublayers of the main hybrid layer pattern that run once after
    the shared core. Set together with loop_prelude_sublayers."""

    loop_schedule: Literal["standard", "rsbf", "ring", "contiguous"] = "standard"
    """Training schedule of a hybrid Huginn loop. 'rsbf' runs training steps through the
    round-synchronous breadth-first executor (forward_backward_loop_rsbf: per-sample exit,
    round-input checkpoints, per-round backward items); evaluation keeps the standard
    schedule. The other loop_rsbf_* / loop_exit_criterion / loop_depth_* / loop_min_rounds
    fields require 'rsbf'. Under 'rsbf' every cell call has batch 1, so the MoE aux and DSA
    indexer loss gradients are the standard schedule's at micro_batch_size 1 whatever the
    micro_batch_size (at MBS b the standard schedule averages them over the b rows of a
    microbatch, a 1/b smaller coefficient); their logged values match the standard schedule's
    logs at the same micro_batch_size. 'ring' runs the loop over pipeline stages (PP > 1): the
    main pattern carries P x k '|' segments of the unchanged layer sequence (k = 1 one chunk per
    rank, k > 1 the standard virtual-pipeline chunks), the first one holding the prelude and the
    last one the coda, and every round of every microbatch passes the stage ring once, so the
    shared core weights live once, on the chunk that holds them. A ring chunk runs only through
    the ring schedule's round views; the supported features are listed by
    loop/guards.py (validate_loop_ring_config, validate_ring_layout)."""

    loop_contiguous_coda_prefix_blocks: int = 0
    """Number of complete coda blocks executed immediately after core pass two on PP2."""

    loop_contiguous_checkpoint_stride: int = 8
    """Maximum contiguous trunk sublayers per checkpoint, independent of the MTP policy."""

    loop_contiguous_recompute_blocks: Optional[List[int]] = None
    """Leading decoder blocks checkpointed on each physical contiguous stage.
    With full/uniform and no explicit counts all blocks are checkpointed. MTP
    uses its own policy."""

    loop_ring_separate_edges: bool = False
    """Build three physical chunks per PP rank (prelude, tied core, coda) and run the native
    interleaved schedule over prelude, first core pass, second core pass, and coda/head."""

    loop_ring_shifted_heads: bool = False
    """Start the core on the last rank of the first sweep. The penultimate rank produces
    the trunk and draft hidden states, and the last rank computes their projections/loss."""

    loop_ring_split_heads: bool = False
    """Keep prelude/core ownership and gates on their ordinary stages. Run final decoder
    normalization and MTP on the penultimate rank, then projections/loss on the last rank."""

    loop_ring_mtp_split_depth: int = 0
    """Run this many repeated MTP depths on the penultimate stage and the rest on the loss
    stage. A positive value enables early P2P of DSA selectors in the coda."""

    loop_recompute_ring_gates: bool = False
    """Checkpoint each GLM loop residual gate independently of the local layers."""

    loop_ring_recompute_plan: Optional[str] = None
    """loop_schedule='ring': the recompute plan, one code per (pipeline stage, round view): P
    '/'-separated groups (stage 0 first) of R x k codes, R = loop_iterations and k the virtual
    pipeline size (round view v = r * k + j runs chunk j in round r). 'C' checkpoints the round
    body (needs loop_recompute), 'n' keeps its activations. With loop_recompute_block_stride,
    each 'C' view checkpoints its local core in blocks and, if loop_recompute_edges is set,
    also checkpoints its prelude or coda. Without a stride, 'C' checkpoints the entire local
    core and the first view's prelude. Example:
    'CCCCCCCC/CCCCCCCn' for P = 2, k = 2, R = 4. None: every view 'C' with loop_recompute and 'n'
    without. With loop_ring_separate_edges the four codes on each stage describe prelude,
    core pass 1, core pass 2 and coda. Edge checkpointing also requires loop_recompute_edges."""

    loop_dp_live_tail_blocks: Optional[List[int]] = None
    """Retain the last N complete decoder blocks of Prelude, R1, R2 and Coda in
    the standard two-pass GLM loop. Keep the original uniform replay stride on
    each earlier prefix. Omit for the fully checkpointed baseline."""

    loop_ring_recompute_group_sizes: Optional[List[int]] = None
    """Full uniform recomputation on a fixed standard or separate-edge GLM
    loop: maximum local sublayers per
    checkpoint on each visit, in prelude, core pass(es), coda order, shared by all PP stages.
    None uses recompute_num_layers on every visit. The MTP head keeps its own policy."""

    loop_ring_live_tail_blocks: Optional[str] = None
    """Keep N complete DSA and FFN pairs live at the end of each checkpointed visit.
    Use one slash-separated row per physical rank. Each row lists nonnegative counts
    for Prelude, R1, R2 and Coda, e.g. 0,0,2,1/0,0,1,0/0,0,1,0/0,0,2,0.
    Residual gates, draft depths and output heads keep their independent policies."""

    loop_ring_live_coda_prefix: bool = False
    """Interpret the Coda column of loop_ring_live_tail_blocks as a live prefix."""

    loop_ring_live_recompute_modules: Optional[List[str]] = None
    """Checkpoint LayerNorm and the MLA up projection only in live ring ranges.
    Unset keeps the original full-checkpoint policy and leaves retained blocks untouched."""

    loop_kv_rebuild_mode: Literal["none", "sync", "prefetch"] = "none"
    """Recover packed latent KV from local shards for live attention backward.
    The prefetch mode pipelines the next CP gather within each local live range."""

    loop_ring_trim_cache_before_first_grad_sync: bool = False
    """Release unused CUDA allocator blocks once before this loop model first finalizes its
    training gradients, to leave room for communication library initialization."""

    loop_rsbf_waves: int = 1
    """RSBF: passes (waves) per optimizer step; gradients accumulate across waves. Must divide
    the number of microbatches per step."""

    loop_rsbf_fill: Literal["drain", "sample_order", "refill"] = "drain"
    """RSBF: when a sample's backward chain runs. 'drain': in the backward phase of the slot
    after its exit; 'sample_order': every chain after the last forward round, in sample order
    (the eager reference's accumulation order). 'refill': admit new samples in input order on
    a home replica as space becomes available, with one window for the whole update."""

    loop_rsbf_refill_window: int = 2
    """Maximum live samples per data replica when loop_rsbf_fill is 'refill'."""

    loop_rsbf_rebalance: bool = True
    """RSBF with data parallelism (one EU per DP rank, the DP group is the domain): min-move
    rebalancing of the active samples between forward rounds (only the surplus above
    ceil(active / EUs) moves, preferring an EU that already holds the sample's injection).
    False keeps every sample on the EU that loaded it. Must be the same on every rank."""

    loop_rsbf_move_transport: Literal["p2p", "all_to_all"] = "p2p"
    """RSBF with data parallelism: how sample, chain and item moves travel between EUs.
    'p2p': batch_isend_irecv on the non-empty pairs of each move phase; 'all_to_all': one
    all_to_all_single per move phase over the whole domain."""

    loop_rsbf_tail_item_moves: bool = True
    """RSBF with data parallelism: once fewer than 2 x EUs backward items remain in a slot's
    backward phase, move ready CORE / CODA items together with their checkpoint to idle EUs
    (chain-parallel tail). False runs every item where its checkpoint lives."""

    loop_rsbf_over_budget: Literal["raise", "warn"] = "raise"
    """RSBF with a static per-rank MoE budget (moe_expert_rank_capacity_factor, HybridEP): what
    happens when a dispatch overflowed the budget (tokens dropped) on any rank of the domain
    during a step; the flags are reduced over the domain first, so every rank decides alike.
    'raise': every rank raises at the end of the step; 'warn': the domain's first rank logs the
    offending ranks and training continues."""

    loop_rsbf_item_form: Literal["whole_round", "block", "nested"] = "whole_round"
    """RSBF: the form of the per-round backward (CORE) item. 'whole_round': recompute the whole
    round from its checkpointed input, then back-propagate it. 'block': the block-checkpoint
    item; the forward sweep also stores the input of every loop_rsbf_block_stride-th core
    sublayer, and the item recomputes and back-propagates one block of that many sublayers at a
    time, last block first. 'nested': the item first rebuilds the round without keeping a graph,
    storing the block inputs, then recomputes and back-propagates one block at a time (blocks of
    loop_rsbf_block_stride core sublayers, default 1). All forms give the same gradients; they
    trade recompute work against live activation memory."""

    loop_rsbf_block_stride: Optional[int] = None
    """RSBF: the block length of the 'block' and 'nested' item forms, in core sublayers (symbols
    of the core part of the hybrid pattern, so one attention + MLP layer is 2). Required for
    'block' (1 <= stride <= the core sublayers; equal to them is the whole round; it need not
    divide them, the last block is then shorter); optional for 'nested' (1 <= stride < the core
    sublayers, default 1); must be unset for 'whole_round'."""

    loop_rsbf_coda_retain_sublayers: int = 0
    """Keep activations for this many trailing coda sublayers in the RSBF coda item. Earlier
    coda sublayers and the prelude use the usual edge checkpoints. Requires loop_recompute_edges.
    A D+E decoder block has two sublayers. The separate MTP/LM head is outside this count."""

    loop_rsbf_coda_recompute_mla_up_proj: bool = False
    """RSBF: recompute the up projection and RoPE (the q / kv up-projection activations) of the
    DSv4 attentions of the coda sublayers and the MTP layers in the coda item's backward instead
    of keeping them (selective recompute of the coda item only). Needs
    experimental_attention_variant='dsv4_hybrid'; gradients are unchanged."""

    loop_exit_criterion: Literal["fixed", "sampled", "stratified", "online"] = "fixed"
    """RSBF: per-sample exit. 'fixed': every sample runs loop_iterations rounds. 'sampled':
    each sample's depth is drawn from loop_depth_probs with a counter-based generator keyed by
    (loop_depth_seed, iteration, global sample index). 'online': decide after each core
    visit from its gated hidden state, using loop_exit_thresholds."""

    loop_exit_thresholds: Optional[List[float]] = None
    """Online exit: stop at or below the corresponding score after each non-final round."""

    loop_depth_probs: Optional[List[float]] = None
    """RSBF, 'sampled' exit: P(depth = 1..loop_iterations); loop_iterations nonnegative values
    summing to 1."""

    loop_depth_counts: Optional[List[int]] = None
    """Stratified exit: exact sample counts at depths 1..loop_iterations per optimizer update."""

    loop_depth_group_size: int = 1
    """Stratified exit: consecutive global sample positions sharing one assigned depth."""

    loop_min_rounds: int = 1
    """RSBF: no exit before this round (1 <= loop_min_rounds <= loop_iterations)."""

    loop_depth_seed: int = 0
    """RSBF, 'sampled' exit: seed of the counter-based depth generator."""

    loop_carrier: Literal["injection", "residual", "attn_res", "gated_residual"] = "injection"
    """Hybrid Huginn loop: what carries the state across rounds. 'injection': the Huginn
    adapter [state; prelude output] at every round entry plus the loop norm (default).
    'residual': the core repeated on one continuing residual stream, no adapter and no norm
    (the 'attn_res' w = 0 reference). 'attn_res': Kimi-K3-style attention residuals with block
    boundaries on round boundaries (LoopAttnResHybridStack, the loop_attn_res_hybrid_*_stack_spec
    specs; eager only). 'gated_residual': continue the prelude stream and gate each core
    pass's candidate update with its own sigmoid(linear(RMSNorm(pass input)))."""

    loop_attn_res_blocks_per_round: int = 1
    """loop_carrier='attn_res': depth blocks per round (k). Each round's core splits into k
    equal blocks whose cuts lie on attention + MLP block boundaries."""

    mtp_num_layers: Optional[int] = None
    """Number of Multi-Token Prediction (MTP) Layers.
    MTP extends the prediction scope to multiple future tokens at each position.
    This MTP implementation sequentially predict additional tokens
    by using D sequential modules to predict D additional tokens.
    """

    mtp_loss_scaling_factor: Optional[float] = 0.1
    """Weighting factor of Multi-Token Prediction (MTP) loss.
    We compute the average of the MTP losses across all depths, 
    and multiply it the scaling factor to obtain the overall MTP loss, 
    which serves as an additional training objective.
    """

    mtp_loss_type: str = "cross_entropy"
    """Training objective for Multi-Token Prediction (MTP) heads.

    Supported values are ``cross_entropy`` and ``e2e_tv``. The end-to-end total
    variation objective directly optimizes the normalized expected acceptance
    length under rejection-sampling verification.
    """

    mtp_ce_loss_weight: float = 1.0
    """Nonnegative weight of the MTP cross-entropy objective."""

    mtp_kl_loss_weight: float = 0.0
    """Nonnegative weight of training-only KL(main-model teacher || MTP student)."""

    mtp_kd_logit_temperature: float = 1.0
    """Positive temperature for the teacher and student MTP distillation distributions."""

    mtp_kd_loss_scale: Optional[float] = None
    """KL multiplier before mtp_kl_loss_weight. None uses mtp_kd_logit_temperature squared."""

    mtp_normalize_loss_by_main_tokens: bool = False
    """Normalize summed MTP losses with the global main-loss token count.

    By default, each rank and microbatch first normalizes MTP loss with its local number of
    valid MTP targets. Enabling this option instead leaves MTP losses as sums so the normal
    per-token gradient finalization divides them by the global main-loss token count. This
    makes the MTP objective invariant to how samples with different valid-token fractions are
    partitioned across ranks and gradient-accumulation microbatches. Requires
    ``calculate_per_token_loss=True``.
    """

    mtp_use_repeated_layer: bool = False
    """Use a single MTP layer repeatedly instead of multiple separate layers."""

    freeze_base_model_for_mtp: bool = False
    """Freeze every non-MTP parameter and avoid recording backbone activations."""

    keep_mtp_in_bf16: bool = False
    """Keep MTP layers out of FP8 and FP4 quantization contexts."""

    mtp_repeated_layer_shared_components: Optional[List[str]] = None
    """Components obtained by the first repeated MTP layer invocation and reused by later ones.
    Currently supported components are "latent_kv" and "sparse_attention_index". None or an
    empty list disables repeated-layer sharing."""

    mtp_detach_heads: bool = False
    """If True, detach MTP head inputs from the main model graph.
    This prevents MTP loss gradients from flowing back to the main model,
    only training the MTP heads themselves."""

    mtp_hsm: bool = False
    """Enable uniform per-token Hidden State Mixing (HSM) for MTP layers.
    At every MTP depth, each token independently draws its input from the main model
    hidden state and the outputs of the earlier depths, all aligned on the same target
    token. Only takes effect during training and requires at least two MTP layers,
    since a single depth has nothing to mix. Model constructors validate this
    against the resolved architecture."""

    mtp_recompute_tv_heads: bool = False
    """Recompute each detached draft projection and TV comparison with its true loss gradient."""

    mtp_offload_tv_teacher: bool = False
    """Keep the shared frozen teacher logits on the host between eager forward and TV replay."""

    mtp_tv_head_chunk_size: int = 0
    """Local sequence positions per draft projection and full-vocabulary TV comparison.
    Zero projects the whole sequence. A checkpointed chunk replays independently."""

    mtp_loss_early_backward: bool = False
    """Run each MTP head's vocabulary projection, cross-entropy and their backward back-to-back
    during the forward pass instead of deferring the backward to the main backward pass.
    By default autograd keeps the [seq, batch, vocab] fp32 softmax of every MTP head alive from
    the forward until the main backward reaches it, on top of the main head's, so peak memory
    grows by one full logits tensor per MTP depth. With this option the loop is
    fwd(head_k) -> bwd(head_k) for every head: the head's logits/softmax are freed before the
    next head starts, the output-layer weight gradient is accumulated immediately, and only the
    [seq, batch, hidden] gradient of the head input is kept and injected into the main backward.
    No recomputation is involved. With e2e_tv, handle all depths together for
    each sequence chunk, then inject only the detached draft input gradients."""

    mtp_tv_full_graph_early_backward: bool = False
    """Capture joint E2E-TV draft gradients with their consumers in a full-iteration graph.
    Requires mtp_loss_early_backward, a fixed packed schedule and detached TP1 draft heads."""

    mtp_hybrid_override_pattern: Optional[str] = None
    """DEPRECATED: Use unified hybrid_layer_pattern instead.
    Legacy argument for loading old checkpoints.
    Force a specific hybrid layer pattern for MTP layers.
    """

    num_layers_in_first_pipeline_stage: Optional[int] = None
    """Number of transformer layers on first pipeline stage.
    None implies equal layer division across PP ranks."""

    num_layers_in_last_pipeline_stage: Optional[int] = None
    """Number of transformer layers on last pipeline stage.
    None implies equal layer division across PP ranks."""

    pipeline_model_parallel_layout: Optional[Union[str, list, PipelineParallelLayerLayout]] = None
    """Custom definition of the pipeline parallel partitioning.
    Support type:
    - str: e.g., 'Et*3|(tt|)*29,m|L'. Stages are split by '|', replicated stages or layers
    can be described with multiplication. Commas can be used cosmetically.
    - list: e.g., [['embedding', 'decoder'], ['decoder', 'decoder', 'decoder', 'loss']].
    - PipelineParallelLayerLayout: a PipelineParallelLayerLayout object.
    If given either a string or a list, it will be transferred into a PipelineParallelLayerLayout
    in post init. Let i = a * pp_size + b, then layout[i] gives a list of the layers 
    in the a-th vpp stage and the b-th pp stage, i.e., vpp(0)pp(0), vpp(0)pp(1), ..., 
    vpp(i)pp(j), vpp(i)pp(j+1), ..., vpp(-1)pp(-2), vpp(-1)pp(-1).
    In the inner lists of layers, 'embedding' or 'E' denotes the embedding layer, 'loss' or 'L'
    denotes the loss function, and 'decoder' or 't' denotes the transformer decoder layer.
    Examples:
        [['embedding', 'decoder'], ['decoder', 'decoder', 'decoder', 'loss']]:
        pp = 2, vpp = None
        pp rank 0 holds: embedding, decoder
        pp rank 1 holds: decoder*3, loss
        'E|(tt|)*2,(t|)*4,mL':
        pp = 2, vpp = 4
        vpp rank 0 pp rank 0 holds: embedding
        vpp rank 0 pp rank 1~2 holds: decoder*2
        vpp rank 0 pp rank 3 holds: decoder
        vpp rank 1 pp rank 0~2 holds: decoder
        vpp rank 1 pp rank 3 holds: mtp, loss"""

    account_for_embedding_in_pipeline_split: bool = False
    """If set, the embedding layer will be treated as a standard transformer
    layer in the context of partition and placement for pipeline parallelism."""

    account_for_loss_in_pipeline_split: bool = False
    """If set, the loss layer will be treated as a standard transformer
    layer in the context of partition and placement for pipeline parallelism."""

    hidden_size: int = field(default=0, metadata={"argparse_meta": {"default": None}})
    """Transformer hidden size."""

    num_attention_heads: int = field(default=0, metadata={"argparse_meta": {"default": None}})
    """Number of transformer attention heads."""

    attention_backend: AttnBackend = AttnBackend.auto
    """Attention backend to run. By default we let transformer engine
    decide the best backend to run (except in the case of local).
    If attention backend is local we use the local pytorch implementation in mcore.
    Users can specify exact backend by changing this config. """

    flash_attention_version: Optional[Literal[2, 3, 4]] = None
    """Pin the FlashAttention generation (2, 3, or 4) used by both the training
    (TransformerEngine) and inference (mcore dynamic-batching) attention paths. When
    None, each path selects a version automatically based on what is installed. Pinning
    is required for batch-invariant mode: the training-side logprob recompute and the
    inference engine must run the same kernel, since different FlashAttention
    generations use different tile sizes and softmax accumulation orders and therefore
    differ bitwise. On the training side this is enforced via TransformerEngine's
    NVTE_FLASH_ATTN_V2/V3/V4 selection environment variables."""

    softmax_scale: Optional[float] = None
    """Softmax scale for attention scaling."""

    softmax_type: Literal['vanilla', 'off-by-one', 'learnable'] = 'vanilla'
    """Applies modified softmax from https://www.evanmiller.org/attention-is-off-by-one.html. 
       Supports both TE FusedAttention and local unfused attention. Supports both a fixed offset and 
       and learnable offset."""

    attn_logit_softcapping: Optional[float] = None
    """If not None, cap the attention logits at this value using cap * tanh(logits / cap) before
    softmax. Must be positive; use None to disable softcapping. Note that TransformerEngine
    spells the disabled state as 0.0 rather than None, so 0.0 is rejected here to keep the two
    from meaning different things."""

    num_query_groups: Optional[int] = field(
        default=None, metadata={"argparse_meta": {"default": 1}}
    )
    """Number of query groups for group query attention. If None, normal attention is used."""

    ffn_hidden_size: Optional[int] = None
    """Transformer Feed-Forward Network hidden size. This is set to 4*hidden_size
    if not provided."""

    kv_channels: Optional[int] = None
    """Projection weights dimension in multi-head attention. This is set to hidden_size //
    num_attention_heads if not provided."""

    hidden_dropout: float = 0.1
    """Dropout probability for transformer hidden state."""

    attention_dropout: float = 0.1
    """Post attention dropout probability."""

    fp32_residual_connection: bool = False
    """If true, move residual connections to fp32."""

    # @jcasper should we keep this option?
    apply_residual_connection_post_layernorm: bool = False
    """If True, uses the original BERT residule connection ordering."""

    layernorm_epsilon: float = field(
        default=1e-5, metadata={"argparse_meta": {"arg_names": ["--norm-epsilon"]}}
    )
    """Epsilon value for any LayerNorm/RMSNorm operations."""

    layernorm_zero_centered_gamma: bool = field(
        default=False, metadata={"argparse_meta": {"arg_names": ["--apply-layernorm-1p"]}}
    )
    """If set to True, the LayerNorm is adjusted to center the gamma values around 0. This improves
    numerical stability."""

    add_bias_linear: bool = field(
        default=True, metadata={"argparse_meta": {"arg_names": ["--disable-bias-linear"]}}
    )
    """Include/exclude a bias term in all linear layers (QKV projections, after core attention,
    and two in MLP layer)."""

    add_qkv_bias: bool = False
    """Add a bias term only for QKV projections."""

    gated_linear_unit: bool = False
    """Use a gated linear unit for the first linear layer in the MLP."""

    activation_func: Callable[[torch.Tensor], torch.Tensor] = F.gelu
    """Activation function to use for the non-linearity in the MLP."""

    activation_func_fp8_input_store: bool = False
    """Store the input of MLP activation function in FP8 for backprop to save memory.
    The stored input is casted back to the original precision before backprop compuatation."""

    glu_linear_offset: float = 0.0
    """Offset term in the GLU activation function: activation_func(x[0]) * (x[1] + offset). Only 
    used when gated_linear_unit is True"""

    activation_func_clamp_value: Optional[float] = None
    """Clamp the output of the linear_fc1 in the activation function. Only used when activation_func
    is quick_gelu or SwiGLU (MoE only)."""

    activation_func_tanh_clamp_scale: Optional[float] = None
    """If set, precondition the input of the activation function with `s * tanh(x / s)`, where `s`
    is this value. For a gated activation (silu only) this instead selects SiTU-GLU. The fused MoE
    path (use_transformer_engine_op_fuser) requires a Transformer Engine with ScaledTanhSReLU."""

    activation_func_tanh_clamp_scale_linear: Optional[float] = None
    """Soft clamp scale for the linear (up) half of a gated activation, decoupled from the gate
    scale in activation_func_tanh_clamp_scale. Requires activation_func_tanh_clamp_scale."""

    num_moe_experts: Optional[int] = None
    """Number of experts to use for MoE layer. When set, it replaces MLP with MoE layer. Set to None
    for no MoE."""

    rotary_interleaved: bool = False
    """True is rotate pairs of even and odd dimensions (RoFormer style), False is rotate pairs of
    first half and second half (LLaMa style). Default to False."""

    window_size: Optional[Tuple[int, int]] = None
    """If not None, then will use sliding window attention. The size of the window is specified by
    the numbers inside the tuple; -1 is special value meaning "infinite window size"."""

    window_attn_skip_freq: Optional[Union[int, List[int]]] = None
    """Frequency of full attention layers among sliding window attention layers. Accepts either:
    - An integer N: Represents a (N-1):1 ratio, one full attention layer after (N-1) SWA layers.
    - A list that defines a custom pattern, e.g.: [1,1,1,1,0,0,0,0], where 1 represents SWA. """

    normalization: Literal['LayerNorm', 'RMSNorm'] = "LayerNorm"
    """Which norm to use for normalization layers, valid options are `LayerNorm` and `RMSNorm`."""

    qk_layernorm: bool = False
    """Whether to apply `normalization` type of normalization to the query and key embeddings."""

    qk_l2_norm: bool = False
    """Whether to apply llama 4-style qk L2 norm."""

    qk_clip: bool = False
    """Whether to clip the query and key weights. Needed for Muon MLA Model training."""

    qk_clip_alpha: float = 0.5
    """The balancing alpha for qk-clip. Q = Q * (eta ** alpha)"""

    qk_clip_threshold: float = 100
    """The balancing threshold for qk-clip. eta = min(threshold / max_attention_logits, 1.0)"""

    log_max_attention_logit: bool = False
    """Whether to log the max attention logit across whole model. Decoupled from qk_clip,
    defualts to False. Setting qk_clip will automatically log the max logit"""

    attention_output_gate: bool = False
    """Whether to apply output gating to attention layers.

    The gate projection granularity is controlled by
    ``gated_attention_proj_granularity``. It is mutually exclusive with
    ``head_wise_attn_gate``.
    """

    gated_attention_proj_granularity: Literal['elementwise', 'headwise'] = "elementwise"
    """Projection granularity for ``attention_output_gate``.

    ``elementwise`` projects one gate per attention output element. ``headwise`` projects one
    scalar gate per attention head and is currently supported only by Multi-Latent Attention.
    """

    attention_output_gate_fusion: bool = False
    """Fuse the elementwise ``attention_output_gate`` of Multi-Latent Attention (the FP32
    sigmoid, its cast to the activation dtype and the multiply) into one Triton kernel per
    direction (``megatron.core.fusions.fused_attention_output_gate``). Forward values and
    gradients are bit-identical to the eager composition, which keeps the FP32 sigmoid output
    and the cast scale alive until backward; the fusion keeps only the two gate inputs.
    Requires ``attention_output_gate`` with ``gated_attention_proj_granularity='elementwise'``,
    ``multi_latent_attention`` and Triton; the headwise gate and regular attention are not
    supported yet.
    """

    rotary_base_per_layer: Optional[List[float]] = None
    """Per-layer RoPE theta values. Length must equal num_layers. When set, each
    SelfAttention layer creates its own RotaryEmbedding with the corresponding base;
    the shared model-level rotary_pos_emb is not created."""
    head_wise_attn_gate: bool = False
    """Apply a per-head scalar output gate (Step-3.5-Flash g_proj):
    num_attention_heads scalar gates fused as the trailing rows of
    linear_qkv; sigmoid scales each head uniformly across head_dim.
    Contrast with `attention_output_gate` (full head_dim gate, inline
    per-group); the two are mutually exclusive. Self-attention only.
    dist-ckpt TP resharding is handled by a ShardedTensorFactory in
    SelfAttention.sharded_state_dict. Requires (validated in
    __post_init__): num_attention_heads % tp == 0,
    num_query_groups >= tp, and under fp8/fp4 a per-partition
    linear_qkv_out_dim aligned to 16/32."""

    test_mode: bool = False
    """Whether to run real-time tests."""

    calculate_per_token_loss: bool = False
    """Whether cross entropy loss is calculated over the actual number of non-padded tokens in the
    global batch, versus the default behavior of assuming all tokens are non-padded."""

    multi_latent_attention: bool = False
    """Whether to use multi-latent attention."""

    no_rope_freq: Optional[Union[int, List[int]]] = None
    """Controls which layers perform Rotary Position Embedding (RoPE). Accepts either:
    An integer N: Creates a pattern where RoPE is skipped every N-1 layers. For example,
    no_rope=4 means RoPE is applied for 3 layers, then skipped for 1 layer, repeating this pattern.
    A list of integers: Defines a custom pattern where 1 means skip RoPE and 0 means apply RoPE.
    For example, [0,1,1,0] means: apply RoPE, skip RoPE, skip RoPE, apply RoPE."""

    ####################
    # attention variant
    ####################
    experimental_attention_variant: Optional[
        Literal['gdn', 'gdn2', 'kda', 'gated_delta_net', 'dsa', 'dsv4_hybrid']
    ] = None
    """Type of experimental attention variant to use.

    ``gdn`` and ``kda`` select Gated DeltaNet and Kimi Delta Attention, respectively.
    ``gdn2`` selects the GDN2 (Gated DeltaNet-2) variant of the gated delta net layer, with
    channel-wise decay, erase and write gates; it requires flash-linear-attention >= 0.5.1.
    Both gdn and gdn2 also select the layer built for the hybrid layer pattern symbol 'G'.
    ``gated_delta_net`` is a deprecated compatibility alias for ``gdn`` and is normalized in
    ``__post_init__`` with a ``DeprecationWarning``.
    """

    cp_partition_mode: Literal["zigzag", "contiguous"] = "zigzag"
    """How THD sequence rows are partitioned across context-parallel ranks.

    Contiguous partitioning is defined only for THD inputs; BSHD context parallelism uses the
    standard zigzag layout.
    """

    experimental_attention_variant_loss_scale_func: Optional[Callable[[torch.Tensor], None]] = None
    """Optional hook for experimental attention variants to receive the main loss scale."""

    ####################
    # DSA
    ####################
    dsa_indexer_mode: Literal['standard', 'simplified'] = 'standard'
    """DSA indexer formulation. Simplified uses one Q head and a plain Q/K dot product."""

    dsa_indexer_n_heads: Optional[int] = None
    """Number of DSA indexer heads."""

    dsa_indexer_head_dim: Optional[int] = None
    """Dimension per DSA indexer head."""

    dsa_indexer_topk: Optional[int] = None
    """Number of top-k tokens to select in DSA indexer."""

    dsa_indexer_topk_freq: int = 1
    """Frequency of DSA indexer top-k computation across globally numbered Transformer and MTP
    layers. A value greater than 1 enables cross-layer top-k sharing. This does not control
    sharing across repeated MTP layer invocations; use mtp_repeated_layer_shared_components."""

    dsa_indexer_skip_topk_offset: int = 0
    """Global layer-number offset for DSA cross-layer top-k sharing."""
    dsa_fwd_use_dense_attn: bool = False
    """Whether DSA min-memory backends use dense GQA attention forward for indexer warmup."""

    dsa_reset_indexer_on_load: bool = False
    """Whether to reset DSA indexer parameters and optimizer state after checkpoint load."""

    dsa_indexer_loss_coeff: Optional[float] = None
    """Coefficient for the DSA indexer KL divergence loss.
    Set to 0 to disable indexer loss; in that mode the non-differentiable indexer projections are
    frozen and excluded from gradient/optimizer bookkeeping.
    With KPool selection (``dsa_indexer_kpool > 1``), a positive coefficient trains the whole
    KPool indexer, its pool gate and slot bias included, with a sparse pool-level KL over the
    selected pools; it requires ``dsa_indexer_use_sparse_loss=True``. Unset or 0 keeps the KPool
    selector frozen.
    """

    dsa_indexer_use_sparse_loss: bool = False
    """Whether to use sparse DSA indexer loss. If True, the indexer loss will be computed using the
    top-k indices. KPool selection trains only with the sparse loss, computed over the selected
    pools: the teacher is the main attention's probability mass of each selected pool (the
    query-local tail counts in each head's normalizer, not in the target), summed over heads and
    L1-normalized; the student is the selector's own pool score."""

    dsa_indexer_reuse_checkpoint_topk: bool = False
    """Whether a recomputed DSA layer reuses the top-k selected by its checkpoint's first call.

    The first call of a checkpointed top-k-computing layer runs without grad and skips the
    indexer loss, so its replay reruns the dense indexer and top-k only to recover the
    selected scores for that loss. When enabled, the first call also keeps the selected fp32
    scores, ``[batch, sequence, dsa_indexer_topk]`` per computing layer per in-flight
    microbatch, and the replay computes the sparse indexer loss from them. With a frozen
    indexer (``dsa_indexer_loss_coeff`` <= 0 or unset) the replay needs no scores and none
    are kept: it reuses the top-k selection that the first call published for cross-layer
    sharing, and skips the indexer projections, the dense scoring and the top-k. Requires
    ``dsa_kernel_backend='cudnn'``, the fused DSA kernels and cross-layer top-k sharing
    (``dsa_indexer_topk_freq > 1``), plus the sparse indexer loss when the indexer loss is
    on. Not supported with KPool selection (``dsa_indexer_kpool > 1``, frozen or trainable),
    nor for a frozen indexer whose projections are quantized with ``fp8_recipe`` 'delayed' or
    'custom' or ``fp4_recipe`` 'custom'. Has no effect without full or ``core_attn``
    recompute."""

    dsa_checkpoint_indexer_policy: Literal["default", "delay", "target"] = "default"
    """Choose how non-reentrant GLM checkpoints handle the trained sparse selector loss.
    'delay' computes the selector gradients once in backward. 'target' additionally
    retains the normalized teacher probabilities for replay. 'default' keeps the
    original forward-computed gradients. All modes keep the same top-k support."""

    dsa_indexer_offload_checkpoint_topk_scores: bool = False
    """Store selected FP32 indexer scores on pageable CPU memory between an eager
    checkpoint's first call and its replay. Replay copies the scores back for the sparse
    indexer loss. The sparse KV, selected indices and their lengths stay on their
    original devices. Requires trained indexers and dsa_indexer_reuse_checkpoint_topk."""

    dsa_indexer_skip_masked_score_fill: bool = True
    """Whether the cuDNN packed-THD DSA indexer scorer may skip its ``-inf`` score prefill.

    cuDNN frontend fills the whole dense indexer score buffer (up to tens of GiB per call
    at 1M context) with ``-inf`` before every scorer launch, although the kernel writes
    every column that a top-k reads. When the installed frontend names a ``clean_logits``
    parameter on ``indexer_forward_wrapper`` and ships the top-k out-of-bounds-lane guard
    (cuDNN frontend >= 1.29), the general packed THD scorer passes ``clean_logits=False``
    and clamps every reader to the kernel's per-row column limit. Other scorer paths, and
    frontends without the switch, keep the prefill. Disable for A/B comparisons."""

    dsa_indexer_topk_backend: Literal["cudnn", "deepselect"] = "cudnn"
    """Kernel of the non-deterministic DSA indexer top-k on the cuDNN fused DSA path.

    ``'cudnn'`` runs the cuDNN frontend radix top-k in row chunks whose scratch fits
    ``dsa_cudnn_topk_scratch_gib``.
    ``'deepselect'`` selects every row in one DeepSelect launch with no scratch, using the
    tuned ``ds_tune`` build if it imports, else upstream ``deep_select``. On GB300 (CUDA
    graph) ``ds_tune`` took 5.90 ms against 14.34 ms per 1M-token CP64 rank-0 call
    (16384 x 1048576 scores) and 0.43 ms against 0.57 ms at 128K (4096 x 131072; cuDNN with
    an 8 GiB top-k scratch budget), ``deep_select`` 7.94 ms at 1M; both are slower than cuDNN
    on narrow rows. It applies only where DeepSelect
    is installed, validated and fast
    (SM 10.3: the sm_100a kernels for GB200 have not run on a GPU, so SM 10.0 keeps cuDNN with
    a warning; FP32 or BF16 scores starting 16-byte aligned with a row stride that is a
    multiple of 1024 bytes, row width to below 2**23 and from 65536 for FP32 ``ds_tune``
    (81920 for calls of more than 4096 rows), 16384 for BF16 ``ds_tune`` or 524288 for
    ``deep_select``, a compiled config for the score dtype and top-k <= 4096 and top-k a
    multiple of 8, of 16 for BF16); every other call, and deterministic mode, keeps the cuDNN
    top-k, and the choice is logged once per reason and score dtype.
    BF16 scores (``ds_tune`` config ``h_t256_o2_b2_2k_d3``: 4.20 against 6.08 ms for FP32 at
    1M, 0.337 against 0.469 ms at 128K) have their own width threshold: on GB300 ``ds_tune``
    BF16 was 1.70-2.69x faster than cuDNN's BF16 radix top-k at every measured width
    16384..131072 and row count 2048..16384 (top-k 2048; the threshold is applied to every row
    count and top-k), narrower BF16 rows (not measured) keep cuDNN, and ``deep_select`` (not
    timed on BF16) keeps 524288; selected values keep the scores' dtype.
    ``ds_tune`` is built against one torch version and does not import under another, which
    also falls back with one warning: check for the "DSA indexer top-k uses DeepSelect" log
    line. Selected sets equal cuDNN's except for which equal scores fill the last slots. A
    query row longer than top-k that sees a NaN score selects its first top-k in-row columns
    with NaN scores, so with the sparse indexer loss (selected scores kept) it ends with
    ``topk_length`` 0 and attends to no key, and without it attends to those first columns;
    cuDNN keeps top-k - 1 real keys there. Requires ``dsa_kernel_backend='cudnn'``. KPool
    selection (``dsa_indexer_kpool > 1``) runs this top-k only with
    ``dsa_indexer_scorer_backend='cudnn'`` (over pools instead of tokens)."""

    dsa_cudnn_topk_scratch_gib: float = 2.0
    """Per-launch workspace budget in GiB for DSA indexer selection.

    The packed DeepGEMM scorer also limits its BF16 score slab to this budget, accounting for
    its physical key tiles, 1024-byte row stride and padded query rows. It uses at least
    one aligned 128-query group when multiple slabs
    are required. Each query still scores its full visible key range. DeepSelect reads the slab
    in place. If cuDNN handles selection, its scratch can coexist with the slab.

    Each cuDNN top-k launch allocates a transient int32 scratch of ``rows x 2 x cols`` (twice
    the FP32 scores of its rows), and the indexer runs the top-k in row chunks sized to this
    budget, at least one 32-byte-aligned row group per launch (at most 8 rows of FP32 or 16 of
    BF16 scores). The frontend also limits a launch to 2**31 scratch elements (8 GiB), so
    budgets above 8 GiB give no larger launches. Larger budgets give fewer, fuller launches on
    long rows: on GB300 (cuDNN frontend 1.31, top-k 2048, CUDA graph) 8 GiB took the 1M-token
    CP64 rank-0 call (16384 x 1048576 scores) from 21.05 ms (64 launches of 256 rows at 2 GiB)
    to 14.26 ms (16 launches of 1024 rows), and runs all 4096 rows of the 128K CP32 rank-0 call
    in one launch (0.593 to 0.566 ms). Budgets above 2 GiB only change the executors that hand
    the top-k a whole score buffer: the general packed THD scorer (cuDNN scores or DeepGEMM
    logits) and the dense indexer loss (loss on, ``dsa_indexer_use_sparse_loss=False``). The
    plain causal, unfused bounds and single-sequence packed CP executors score in chunks of at
    most 1 GiB of FP32 scores, whose top-k needs at most 2 GiB of scratch, so the default
    already runs each chunk in one launch there. The cost is transient memory, eagerly and
    inside CUDA graph memory pools: every call takes up to min(budget, twice its FP32 score
    buffer), so a budget above the default costs more on every whole-buffer call whose FP32
    scores exceed 1 GiB, e.g. 8 GiB instead of 2 GiB for a 32K-token CP1 packed THD call with
    4 GiB of scores. The scratch is sized as for FP32 scores, which over-estimates BF16 ones.
    Applies with ``dsa_kernel_backend='cudnn'`` to every cuDNN top-k of the DSA indexer; the
    DeepSelect top-k (``dsa_indexer_topk_backend``) needs no scratch, and the ``dsv4_hybrid``
    CSA paths size their own."""

    dsa_indexer_scorer_backend: Literal["torch", "cudnn", "deepgemm"] | None = None
    """Kernel that scores the DSA indexer's selection, per token or per KPool pool.

    Unset keeps each selector's own scorer:

    ============== ======================== ===================================
    value          per-token selection      KPool (``dsa_indexer_kpool > 1``)
    ============== ======================== ===================================
    unset          cuDNN scorer             PyTorch scorer
    ``'torch'``    rejected                 PyTorch scorer
    ``'cudnn'``    cuDNN scorer             cuDNN indexer kernel over the pools
    ``'deepgemm'`` DeepGEMM, MXFP8 only     rejected
    ============== ======================== ===================================

    The per-token column is the cuDNN fused DSA path (``dsa_kernel_backend='cudnn'``); the
    other kernel backends do not read this option.

    Per-token selection with ``dsa_indexer_precision='mxfp8'``:
    ``'cudnn'`` runs the cuDNN frontend MXFP8 dense scorer. ``'deepgemm'`` runs DeepGEMM's
    ``fp8_fp4_mqa_logits`` on the general packed THD path (any CP size): TE MXFP8 Q and
    original K, per-row key ranges ``[starts, starts + length)``, BF16 logits of half the
    FP32 size, read in place by DeepSelect's BF16 top-k (``dsa_indexer_topk_backend=
    'deepselect'``, the intended pairing) or by cuDNN's BF16 radix top-k on narrower rows or
    with ``'cudnn'``. Per 1M-token CP64 rank-0 call (16384 x 1048576 scores) on GB300 (CUDA
    graph): 28.8 ms against 43.0 ms for the cuDNN MXFP8 scorer and 58.1 ms for BF16 (both with
    DeepSelect FP32); 1.04 / 1.84 / 2.38 ms at 128K CP32. Paired with ``'cudnn'`` it keeps
    little of that at wide rows: cuDNN's BF16 radix top-k is slower than its FP32 one there
    (22.75 against 14.44 ms at the 1M CP64 rank-0 call, frontend 1.31 binary with an 8 GiB top-k
    scratch budget; DeepSelect BF16 took 4.2 ms).
    Calls of more query rows than one DeepGEMM call takes (116208 with 32 heads, 58104 with 64)
    are split by rows. Its recall matches the cuDNN MXFP8 scorer's within 0.1 percentage points,
    and the two selections overlap 99.2 percent (MXFP8 itself cost 2-4 percentage points of
    recall@2048 against BF16 on untrained-indexer inputs, so this is experimental).
    The indexer loss never uses DeepGEMM's values: as for any MXFP8 scorer
    (``dsa_indexer_precision='mxfp8'``), the selected keys' scores are recomputed in FP32
    from the BF16 indexer Q/K/weights, so this option changes only which keys are selected,
    and a call that falls back to the cuDNN MXFP8 scorer feeds the loss the same way (the
    87.3-nat KL saturation described there applies to both).
    It needs a ``deep_gemm >= 2.8.1`` build importable under the running torch (imported at the
    first call), SM 10.3, cuDNN frontend >= 1.29 (the radix top-k out-of-bounds lane guard,
    since DeepGEMM leaves the logits past each row's length unwritten), 32 or 64 indexer
    heads of dim 128, BF16 weights and Transformer Engine MXFP8. Without them, on SM 10.0
    (not validated yet), under ``torch.use_deterministic_algorithms`` or when DeepGEMM's JIT
    warm-up fails (not a CUDA out-of-memory error, which propagates), a call falls back to
    the cuDNN MXFP8 scorer, logged once per reason: check for the "DSA indexer scorer uses
    DeepGEMM" line. A fallback scores in FP32, so its score buffer is twice DeepGEMM's BF16
    one (64 against 32 GiB per 1M CP64 rank-0 call); memory budgeted for DeepGEMM may not
    hold it. Requires ``dsa_indexer_precision='mxfp8'`` (and with it every MXFP8
    requirement) and is not available with ``deterministic_mode``. Kernels JIT-compile at the
    first eager call per device and head count: set ``DG_JIT_CACHE_DIR`` to a persistent
    directory shared by all ranks and run at least one eager step before CUDA graph capture
    (capturing a cold kernel raises). A process runs DeepGEMM on one device, the first that
    calls it (its JIT keeps one kernel handle per process); a call on another device falls
    back. Ties: BF16 logits tie far more often than FP32 scores; which tied keys fill the
    last slots is unspecified. A layer recomputed without
    ``dsa_indexer_reuse_checkpoint_topk`` selects again in its replay, which must repeat the
    first call's choice. On GB300 (cuDNN frontend 1.31) DeepSelect BF16 repeats bitwise but
    cuDNN's BF16 radix top-k picks other tied keys on a repeat, and it takes every call
    DeepSelect declines (all calls with ``dsa_indexer_topk_backend='cudnn'``, the narrow ones
    with ``'deepselect'``). So full recompute and selective ``core_attn`` recompute (the
    recomputes that replay the indexer) require ``dsa_indexer_reuse_checkpoint_topk``, with the
    indexer loss on or frozen (a config error otherwise): the replay's selection feeds the
    recomputed attention, whose gradients must match the first call's output; selective
    recompute of other modules (e.g. ``layernorm``) does not replay the indexer.
    NaN: a NaN in an indexer Q or K row can make the affected logits NaN; a query row longer
    than the top-k that sees a NaN logit then selects its first top-k keys under DeepSelect,
    while cuDNN's radix top-k ranks a positive NaN above every number (one slot per NaN key)
    and a negative one below; with the indexer loss on, every selected slot whose logit is
    not finite is dropped, as for the cuDNN scorers. A per-rank fallback (one node without
    the build) under tensor parallelism would select different keys on different TP ranks;
    install the build on every node.

    KPool selection, frozen or trainable: the option is how DSAttention scores pools and picks
    their top-k. A trainable indexer's loss recomputes the scores of the selected pools in
    PyTorch, whichever backend selected them.

    ``'torch'``, and unset, scores every query row against every pooled key with PyTorch in
    FP32 and query chunks, then masks and selects (the reference path).
    ``'cudnn'`` scores the pooled keys with the cuDNN fused DSA indexer kernel at ratio
    ``dsa_indexer_kpool``, whose causal rule (row at token position ``p`` sees pools
    ``[0, (p + 1) // dsa_indexer_kpool)``) is KPool's, and selects with the indexer top-k
    of ``dsa_indexer_topk_backend``. The kernel sums scores from the BF16 q, pooled keys and
    head weights (with ``dsa_indexer_hf_scoring``, the BF16 projection; the HF uniform scale
    does not change the selection), accumulating in another order than the FP32 PyTorch
    scorer, so a row can swap pools whose scores tie at the selection boundary; the
    selected pools come in the top-k kernel's order rather than by score. It needs
    ``dsa_kernel_backend='cudnn'``, fused DSA kernels (``attention_backend`` not
    ``unfused``), ReLU scoring, no FP8 KPool scoring and BF16 head weights (no
    ``dsa_indexer_weights_proj_output_dtype='fp32'`` without HF scoring). It applies to
    causal layouts without an attention mask whose query positions are known: non-packed
    input without CP or with allgather CP in zigzag order (query positions not taken from
    ``position_ids``, which DSAttention reads only under CP or for a TP sequence-parallel
    local query), and packed THD, where each row is scored against its own document's pools:
    without CP from the pack's device boundaries when the query rows are the whole pack (also
    inside a CUDA graph capture), under CP from the host boundaries of the prebuilt CP routes
    (outside a capture). Other calls keep ``'torch'``, logged once per reason, as do
    off-pool-grid query chunks on a cuDNN frontend without ``q_causal_offsets`` (before
    1.26).
    On GB300 at the 1M CP64 rank shape (16,384 rows x 262,144 pools) one selection took
    about 22 ms against 893 ms for ``'torch'``.
    """

    dsa_indexer_precision: Literal["bf16", "mxfp8"] = "bf16"
    """Precision of the DSA indexer scorer that produces the scores for Top-K selection.

    ``dsv4_hybrid`` uses it for the fused compact CSA indexer forward and Top-K. For
    ``dsa`` with ``dsa_kernel_backend='cudnn'``, ``'mxfp8'`` quantizes the indexer Q and K
    (E4M3 with E8M0 1x32 scales) for the cuDNN dense scorer on the general packed THD path;
    it needs SM100+, cuDNN frontend >= 1.29, ``dsa_indexer_head_dim=128``, 32 or 64 indexer
    heads, BF16 indexer weights, the sparse indexer loss and the fused DSA kernels
    (``attention_backend`` other than unfused). Other DSA scorer paths, and any layer that
    would fall back to the BF16 PyTorch reference indexer, raise. Weights and the indexer
    loss/backward stay BF16, and MXFP8 decides only which keys are selected: with the
    indexer loss on, the selected keys' scores that feed the sparse KL (and that
    ``dsa_indexer_reuse_checkpoint_topk`` keeps for the checkpoint replay) are recomputed
    in FP32 from the BF16 indexer Q/K/weights (cuDNN
    ``sparse_indexer_score_recompute_wrapper``), so given the selection the KL gradient is
    the BF16 path's. That is one sparse recompute per loss-on scorer call, estimated (not
    measured) at about 1.5-3 ms per 1M-token CP64 rank-0 call (16384 x 1048576 scores) and
    0.1-0.5 ms per 128K-token CP32 rank-0 call (4096 x 131072); frozen-indexer and
    selection-only calls keep only indices and never recompute.
    The KL value equals the BF16 path's too, except that a selected key whose indexer
    probability underflows FLT_MIN (a logit more than 87.3 below the row's log-sum-exp over
    the selection, which exceeds the row's maximum by up to ln(top-k): from about 79.7 below
    the maximum at top-k 2048) contributes at most about 87.3 nats where the BF16 path's term
    keeps growing.
    The recompute follows this compute precision only, not the scorer kernel
    (``dsa_indexer_scorer_backend``, including its fallback) or the dtype of its scores;
    ``'bf16'`` keeps the BF16 scorer's own FP32 scores (a scorer computing in BF16 with BF16
    scores would keep its values too), and ``dsv4_hybrid`` keeps its own indexer-loss
    semantics. ``'mxfp8'`` cannot be combined with KPool selection
    (``dsa_indexer_kpool > 1``), which bypasses the dense scorer; use
    ``dsa_indexer_kpool_use_quantization`` for quantized KPool scoring instead.
    ``dsa_indexer_qk_proj_use_quantization`` only picks the precision context of the indexer
    Q/K projection GEMMs, whose BF16 outputs the MXFP8 scorer then quantizes itself, so the
    two are independent. The DSA MXFP8 scale storage is allocated per scorer call, so
    ``dsa_compact_indexer_workspace_sharing`` (CSA only) does not apply to it."""

    dsa_compact_indexer_workspace_sharing: bool = True
    """Under CUDA graphs the fused compact DSA indexer keeps a persistent workspace per static
    geometry (MXFP8 q/k quantization destinations, packed scales, candidate offsets) that has to be
    prepared outside capture. When True, every CSA layer built from this config shares one such
    workspace per geometry and balanced-indexer slot instead of owning its own copy: the layers of
    a graph run serially on one stream and nothing in the workspace outlives the indexer dispatch
    that fills it, so sharing only removes duplicates (one workspace per layer costs ~7 GiB per
    rank on DSv4 at 16K tokens). False restores per-layer workspaces."""

    dsa_kernel_backend: (
        Literal["none", "tilelang", "cudnn", "min-memory-triton", "min-memory-torch", "reference"]
        | None
    ) = None
    """Which DSA implementation to run. This is the only backend selector.

    When unset, DSv4 hybrid resolves to ``cudnn`` and every other attention variant to
    ``none``, which the DSA-over-GQA path then resolves again as described below.
    Explicit ``tilelang`` or ``cudnn`` enables only that backend; unsupported DSA-over-MLA
    layouts continue to use the PyTorch fallback.

    Support matrix:

    =================== ============ ============ =========================================
    value               DSA over MLA DSA over GQA notes
    =================== ============ ============ =========================================
    ``none``            yes          no           no fused kernels; PyTorch fallback
    ``tilelang``        yes          no           fused TileLang kernels
    ``cudnn``           yes          no           fused cuDNN kernels
    ``min-memory-triton`` no         yes          chunked min-memory, Triton kernels
    ``min-memory-torch``  no         yes          chunked min-memory, Triton dispatch off
    ``reference``       no           yes          dense-mask reference the kernels are A/B'd against
    =================== ============ ============ =========================================

    ``cudnn`` selects the fused cuDNN indexer, which exists only on the standard-indexer path
    and so is MLA-only: the simplified indexer the GQA path requires has no cuDNN branch.

    On the DSA-over-GQA path ``none`` resolves to ``min-memory-triton``, since "no fused
    kernels" has no meaning there. ``tilelang`` and ``cudnn`` are rejected rather than silently
    downgraded; see ``__post_init__``."""

    dsa_indexer_rope_interleaved: bool = False
    """Whether DSA indexer RoPE should use MLA-style interleaving."""

    dsa_indexer_rotate_activation: bool = True
    """Whether DSA indexer should apply Hadamard rotation before scoring."""

    dsa_indexer_scoring_relu: bool = True
    """Whether DSA indexer should apply ReLU to q@k scores before weighting."""

    dsa_indexer_hf_scoring: bool = False
    """Use the KPool scoring order of the Hugging Face reference indexer for
    zai-org/GLM-5.3-Flash (transformers v5.16.1, Glm5NextTextIndexer): upcast projected
    head weights before scaling, scale FP32 q@k before ReLU, and reduce heads with FP32
    matmul. Compression rounding and score-input quantization remain independent options.
    This is the arithmetic of the default PyTorch KPool scorer; with
    ``dsa_indexer_scorer_backend='cudnn'`` the cuDNN kernel scores from the BF16
    projection and drops the uniform scale, which selects the same pools up to ties.
    """

    dsa_indexer_qk_proj_use_quantization: bool = True
    """Whether indexer query/key projections use the enclosing FP8/FP4 context.
    When disabled, these projections use the configured unquantized dtype (e.g. BF16).
    This does not control ``linear_weights_proj`` or index-score quantization.
    """

    dsa_indexer_k_norm_epsilon: Optional[float] = None
    """Optional epsilon override for the DSA indexer key LayerNorm."""

    dsa_indexer_k_norm_fp32: bool = False
    """Whether DSA indexer key LayerNorm should run on fp32 inputs."""
    dsa_indexer_weights_proj_use_quantization: bool = True
    """Whether ``DSAIndexer`` weights projection follows the enclosing FP8/FP4
    quantization context. Disable this to keep the projection parameter outside FP8/FP4;
    ``dsa_indexer_weights_proj_output_dtype`` then controls its BF16 or FP32 output contract.
    This option does not affect ``CSAIndexer``, which keeps its FP8-disabled BF16 projection."""

    dsa_indexer_weights_proj_output_dtype: Literal["bf16", "fp32"] = "bf16"
    """Output dtype of the ``DSAIndexer`` weights projection. BF16 preserves the existing
    path. FP32 uses a true FP32-output projection and is not compatible with the cuDNN DSA
    backend. The final index scores remain FP32 independently of this option. This option does
    not affect ``CSAIndexer``, which keeps its FP8-disabled BF16 projection."""

    dsa_cp_balance_indexer: bool = False
    """Enable the load-balanced context-parallel DSA indexer path. The contiguous CP split makes the
    causal indexer's per-query cost grow with rank, so later CP ranks become stragglers. When True,
    each rank instead scores a balanced low-position + high-position chunk pair (two launches of the
    existing indexer kernel) so every rank does ~constant work, then combines the top-k back to
    contiguous order. Balancing requires the per-sequence zigzag and the fused indexer kernel
    backend. Eligibility is decided from the actual microbatch: its per-rank row count must be
    even, and every padded sequence length (including any capacity tail) must be divisible by
    ``2 * cp_size``. ``pad_packed_seq_alignment`` only controls capacity rounding and may be
    ``None``, ``"max"``, or an integer; it is not an eligibility guarantee. An ineligible eager
    pack takes the contiguous reference path for that microbatch, so eager runs may switch paths
    and capacities between packs. The current
    fused kernel package silently corrupts any fused call above 32768 query rows that is
    not the process's first fused call (verified on GB200, cudnn-frontend 1.26.0): the
    balanced two-half-call path therefore fails closed above per-rank capacities of
    2 * 32768 rows, balanced-run reference fallbacks above 32768 rows take the unfused
    implementation, and pre-existing paths keep their behavior with a once-per-process
    correctness warning. Whether balancing is worthwhile for a workload is decided once,
    at recipe level, by this flag.
    Selection Q inherits the effective per-layer precision. Only delayed-scaling selection
    uses a stateless nonquantized projection; its canonical local projection still records once
    in eval/no-grad checkpoint forwards so amax and recompute metadata remain consistent.
    Compact BF16/MXFP8 scoring returns its sparse-loss prediction with the selected indices in
    the existing combine collectives. MXFP8 never takes an unfused BF16 fallback.
    For Transformer Engine CUDA graphs that capture attention, fixed-capacity dynamic-pack routing
    is enabled automatically when ``sequence_packing_scheduler="dp_balanced"``. Data preparation
    then builds one fixed-shape source plan from each microbatch's ``cu_seqlens``. The decoder stack
    copies its two typed metadata owners once into a fixed-address graph-slot arena shared by all
    captured DSA callables. Staged route inputs retain their originating slot so replay cannot
    follow mutable layer microbatch state; this does not change the existing CUDA-graph/recompute
    compatibility matrix. PP/VPP also requires ``cuda_graph_dynamic_microbatches`` so a graph input
    slot cannot be reused while its forward remains live. Dynamic CP, local CUDA graphs, and
    full-iteration CUDA graphs do not use dynamic-pack routing. A step batch-size schedule may not
    increase the source global batch size after capture; doing so would require retaining graph
    instances sized for the largest future schedule entry. Other graph configurations retain the
    static-composition behavior."""

    @property
    def dsa_cp_balance_indexer_graph_dynamic_packs(self) -> bool:
        """Whether CUDA-graphed balanced DSA routing supports varying pack compositions.

        This is derived rather than user-configurable so data preparation, graph capture, and
        replay always agree on whether fixed-capacity dynamic route metadata is required.
        """
        return bool(
            self.dsa_cp_balance_indexer
            and self.cuda_graph_impl == "transformer_engine"
            and cuda_graph_captures_attention(self)
            and self.sequence_packing_scheduler == "dp_balanced"
        )

    dsa_indexer_kpool: int = 1
    """Number of keys per softmax-weighted indexer pool; 1 keeps per-token selection.
    When greater than one, ``dsa_indexer_topk`` must be divisible by this value. The KPool
    selector is frozen unless ``dsa_indexer_loss_coeff > 0``, which trains it with the sparse
    pool-level indexer loss (``dsa_indexer_use_sparse_loss=True``). A trainable KPool indexer
    rejects FP8 KPool scoring, ``cuda_graph_impl='full_iteration'``, full recompute and
    selective ``core_attn`` recompute; at runtime it rejects explicit attention masks,
    CP-local lengths that are not a multiple of ``2 * dsa_indexer_kpool`` and, for packed THD
    with context parallelism, packs whose padded documents are not multiples of
    ``2 * cp_size * dsa_indexer_kpool`` or that lack the host boundaries of the prebuilt CP
    routes. Not supported with ``dsa_indexer_mode='simplified'`` or
    ``dsa_indexer_reuse_checkpoint_topk``.
    """

    dsa_indexer_kpool_use_quantization: bool = False
    """Quantize KPool scoring inputs to E4M3 with power-of-two scales after Hadamard
    rotation. This does not change projection parameter or GEMM precision. Frozen KPool
    selectors only: the E4M3 round trip has no training gradient.
    """

    dsa_indexer_kpool_key_dtype_compression: bool = False
    """Cast pool probabilities to the key dtype before multiplication and reduction.
    This matches the compression arithmetic of the Hugging Face reference indexer
    (transformers v5.16.1, Glm5NextTextIndexer.get_pooled_states). False preserves
    FP32 weighted reduction from the upstream KPool implementation. Score-input
    quantization is independent of this compression precision choice.
    """

    dsa_indexer_kpool_always_select_tail: bool = True
    """Append each query's incomplete causal pool after selected history pools.
    This widens the output to ``dsa_indexer_topk + dsa_indexer_kpool - 1``; unused slots are -1.
    Set to False for fixed-width pool-only selection. Only applies when
    ``dsa_indexer_kpool > 1``.
    """

    ####################
    # DeepSeek-v4 hybrid attention
    ####################
    csa_window_size: int = 128
    """Sliding window size for compressed sparse attention."""

    hca_aligned_backward: bool = False
    """Enable cuDNN aligned HCA backward for GB300/Rubin, CP4/8/16 and 8K-128K tokens.
    Requires one padded sequence and a supporting cuDNN Frontend; other layouts use stock.
    Captured replay must preserve boundaries; warm backward eagerly before capture."""

    csa_compress_ratios: Optional[List[int]] = None
    """Per-layer compress ratios, e.g. [0, 0, 4, 128, 4, 128, ...]. A value of 0 is a
    sliding-window-only layer (no compressor / no top-k indexer; the 'W' hybrid layer symbol)."""

    csa_compress_rotary_base: float = 40000.0
    """RoPE base for compressed KV positions in compressed sparse attention."""

    csa_dense_mode: bool = False
    """Whether to use dense mode for compressed sparse attention. If True, the CSA indexer will be
    disabled."""

    apply_dsa_kernel_fusion: Optional[bool] = None
    """Deprecated DSv4 fused-kernel switch. Use ``dsa_kernel_backend`` instead. For
    ``dsv4_hybrid`` only, True maps to ``cudnn`` and False maps to ``none``."""

    ####################
    # linear attention
    ####################
    linear_attention_type: Optional[str] = None
    """Type of linear attention to use.
    Deprecated. Use experimental_attention_variant instead."""
    linear_attention_freq: Optional[Union[int, List[int]]] = None
    """Frequency between LA (linear attention) layers 
    and SDPA (scaled dot-product attention) layers.
    Accepts either:
    - An integer N: Represents a (N-1):N ratio, meaning (N-1) LA layers for every 1 SDPA layer
    - A list that defines a custom pattern, e.g.: [1,1,1,0,1,1,1,0,1,1,1,0]"""

    gdn_kernel_backend: Literal["transformer_engine", "fla", "torch"] = "fla"
    """Kernel backend for Gated DeltaNet. The selected backend is required to be available;
    there is no automatic fallback. ``torch`` selects the PyTorch-native reference
    implementation and is required when deterministic mode is enabled."""

    linear_conv_kernel_dim: Optional[int] = 4
    """Conv kernel dimension for the gated delta net."""

    linear_key_head_dim: Optional[int] = 128
    """Query and key head dimension for the gated delta net."""

    linear_value_head_dim: Optional[int] = 128
    """Value and gate head dimension for the gated delta net."""

    linear_num_key_heads: Optional[int] = 16
    """Number of query and key heads for the gated delta net."""

    linear_num_value_heads: Optional[int] = 32
    """Number of value and gate heads for the gated delta net."""

    kda_f_lora_rank: Optional[int] = None
    """Rank of KDA's bias-free low-rank F-decay projection; None keeps it full-rank."""

    kda_gate_lora_rank: Optional[int] = None
    """Rank of KDA's bias-free low-rank output gate; None keeps it full-rank.

    When both KDA ranks are None, KDA uses its legacy fused input projection.
    """

    kda_safe_gate: bool = False
    """Whether the KDA kernel should use bounded gate values."""

    kda_lower_bound: Optional[float] = None
    """Optional lower bound for KDA's bounded gate values."""

    gdn_pre_gated_delta_rule_fusion: bool = False
    """Whether to use streamed Triton pre-GDR preprocessing for GDN-family attention."""

    gdn_conv_pad_alignment: Optional[int] = None
    """When set, pad packed GDN causal-conv inputs to this token alignment.
    This is only valid without chunkwise CP: padding a chunk-local causal-conv input changes
    the sequence seen by later chunks and therefore changes the GDN recurrence numerics."""

    gdn_gated_output_norm_fusion: bool = False
    """Fuse GDN-family output RMSNorm with SiLU gating for GDN or sigmoid gating for KDA.
    Unsupported configurations and layouts raise on every forward; see
    docs/developer/gdn_ew_fusion.md for requirements."""

    ####################
    # initialization
    ####################
    init_method: Optional[Callable] = None
    """Method to initialize weights. Note that bias is always set to zero. Should be a function that
    takes a single Tensor and initializes it. If None, will be set to
    megatron.core.utils.init_method_normal(init_method_std) which is torch nn init normal with
    mean=0.0 and std=init_method_std."""

    output_layer_init_method: Optional[Callable] = None
    """Method to initialize weights of the output layer of both attention and MLP blocks. If None,
    will be set to megatron.core.utils.scaled_init_method_normal(init_method_std) which is torch nn
    init normal with mean=0.0 and std=init_method_std / math.sqrt(2.0 * num_layers).
    Note: this does not control vocab readout/unembedding initialization."""

    init_method_std: float = 0.02
    """Standard deviation of the zero mean normal for the default initialization method, not used if
    init_method and output_layer_init_method are provided."""

    embedding_init_method: Optional[Callable] = None
    """
    Method to initialize weights of the embedding layer. If None, will be set as described 
    in init_method above.
    """

    embedding_init_method_std: Optional[float] = None
    """
    Standard deviation of the zero mean normal for the default initialization method for the 
    embedding layer. If None, will be set to init_method_std. Setting this to a value around
    1.0 may avoid loss spikes in training. Setting this to any value will also skip applying
    weight decay on embedding weights to avoid shrinkage towards zero.
    See https://arxiv.org/abs/2312.16903 for more details.
    """

    init_model_with_meta_device: bool = False
    """
    If True, initializes the model with the meta device. This is helpful for
    training of very large models. This feature is only works when megatron fsdp is turned on.
    """

    ####################
    # MuP (Maximal Update Parameterization)
    ####################
    use_mup: bool = False
    """
    Enable Maximal Update Parameterization (MuP) for hyperparameter transfer across
    model widths. When enabled, learning rates and initialization are scaled according
    to the width multiplier to ensure consistent training dynamics.
    """

    mup_width_mult: float = 1.0
    """
    Width multiplier for MuP scaling, computed as hidden_size / mup_base_hidden_size.
    This value is automatically computed in __post_init__ when use_mup is enabled.
    """

    mup_base_hidden_size: Optional[int] = None
    """
    Base hidden size for MuP width scaling. This is the reference width from which
    scaling factors are computed. Defaults to hidden_size if not specified (base model
    case where width_mult=1.0). Set this to your base/proxy model's hidden size when
    scaling up.
    """

    mup_embedding_mult: float = 1.0
    """
    Multiplier for embedding layer output. Applied after the embedding lookup.
    Default: 1.0 (no scaling).
    """

    mup_output_mult: float = 1.0
    """
    Multiplier for output logits before softmax. When MuP is enabled and this is left
    at 1.0, it is auto-set to 1/mup_width_mult to keep output variance stable across
    widths. Override to customize output scaling.
    Default: 1.0.
    """

    mup_base_head_dim: Optional[float] = None
    """
    Base head dimension for MuP attention scaling. When set,
    softmax_scale = sqrt(mup_base_head_dim) / (kv_channels ** mup_attn_scale_power).
    Set to base model's d_head (e.g., 64) to match standard 1/sqrt(d_head) scaling
    at the base width, ensuring non-MuP compatibility for that specific value.
    """

    mup_attn_scale_power: float = 1.0
    """
    Power for attention scaling: softmax_scale = 1 / (kv_channels ** mup_attn_scale_power).
    0.5 = standard attention (1/sqrt(d_head)), 1.0 = MuP attention (1/d_head).
    Default: 1.0 (MuP scaling when use_mup is True). Set to 0.5 for standard scaling.
    """

    ####################
    # mixed-precision
    ####################
    apply_query_key_layer_scaling: bool = False
    """If true, scale Q * K^T by 1 / layer-number. This improve numeric stability when training with
    fp16. Also sets `attention_softmax_in_fp32` to True."""

    attention_softmax_in_fp32: bool = True
    """If True, run attention masking and softmax in fp32. This should be True if
    apply_query_key_layer_scaling is True."""

    disable_bf16_reduced_precision_matmul: bool = False
    """If True, sets torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False to
    prevent matmul from using reduced precision accumulation when using BF16."""

    ####################
    # fusion
    ####################
    bias_activation_fusion: bool = False
    """If True, fuses bias addition and the activation function when possible."""

    masked_softmax_fusion: bool = False
    """If True, uses softmax fusion."""

    persist_layer_norm: bool = False
    """If True, uses the persistent fused layer norm kernel. This kernel only supports a fixed set
    of hidden sizes."""

    memory_efficient_layer_norm: bool = False
    """If True, and using local layers (not from TransformerEngine), tells Apex to use the memory
    efficient fused LayerNorm kernel. Ignored if not using LayerNorm."""

    bias_dropout_fusion: bool = False  # TODO: this should be bias_dropout_add_fusion?
    """If True, uses bias dropout fusion."""

    apply_rope_fusion: bool = False
    """If True, use fused RoPE kernel."""

    use_fused_weighted_squared_relu: bool = False
    """If True, uses the fused squared relu kernel: for MoE experts, the per-token
    weighted variant; for the dense MLP, the tanh soft-clamped variant when
    activation_func_tanh_clamp_scale is set."""

    fused_single_qkv_rope: bool = False
    """If set, avoid splitting QKV before ROPE forward and avoid concatenating ROPE dgrads."""

    use_transformer_engine_op_fuser: bool = False
    """If True, submodules may use Transformer Engine's operation fuser
    API to enable advanced fusions."""

    fused_residual_rmsnorm: bool = False
    """If True, fuses residual connection and RMSNorm backward pass when TE is used."""

    ####################
    # activation recomputation
    ####################
    recompute_granularity: Optional[Literal['full', 'selective']] = None
    """Determines which type of activation recompute to use.  Megatron-core supports 'selective'
    activation checkpointing where the submodules set in --recompute-modules is checkpointed.
    The default is "core_attn" which is the memory intensive part of attention.
    These memory intensive activations are also less compute intensive which makes activation
    checkpointing more efficient for LLMs (20B+).  See Reducing Activation Recomputation in Large
    Transformer Models (https://arxiv.org/abs/2205.05198) for more details.  'full' will checkpoint
    the entire transformer layer.  If None, no recompute is performed and all activations are saved.
    If set, must be 'selective' or 'full'. 'selective' always uses all layers.
    """

    recompute_method: Optional[Literal['uniform', 'block']] = None
    """Determines which transformer layers will be recomputed. uniform will uniformly divide the
    total number of transformer layers in a transformer block and recompute the input activation of
    each divided chunk at the specified granularity.  block will recompute the input activations for
    only a set number of transformer layers per pipeline stage.  The rest of the layers in the
    pipeline stage will not have any activations recomputed.  If None, and recompute is enabled, all
    layers will do recomputation. If set, must be 'uniform' or 'block'."""

    recompute_num_layers: Optional[int] = None
    """When recompute_method is uniform, recompute_num_layers is the number of transformer layers in
    each uniformly divided recompute unit.  When recompute_method is block, recompute_num_layers is
    the number of transformer layers to recompute within each pipeline stage.  Must be None for
    'selective' activation checkpointing."""

    distribute_saved_activations: Optional[bool] = False
    """If True, distribute recomputed activations across the model parallel group."""

    recompute_modules: Optional[List[str]] = None
    """The submodules to recompute.
    choices: "core_attn", "moe_act", "layernorm", "mla_up_proj", "mlp", "moe",
    "shared_experts", "mhc", "gdn", "gdn_norm_out", "gdp_in_proj", "gdp_qkv",
    "shortcut_pre_mlp_layernorm", "residual_stream", "dsa_simple_routing",
    "dsa_indexer_k", "dsa_selected_scores", "attn_res".
    default: ["core_attn"].
    "attn_res": recompute the Attention Residuals depth aggregation: its output (the
            sublayer's norm input, or the normalized input under attn_res_norm_fusion) is
            released after the sublayer's forward and rebuilt from the depth sources when
            the sublayer output's gradient arrives, before the "layernorm" checkpoint of the
            same sublayer replays. The depth sources and partial sums stay saved. Requires
            enable_attention_residuals=True; incompatible with attn_norm/mlp_norm offloading.
            Uses output-discarding checkpointing.
    "core_attn": recompute the core attention part of the transformer layer.
    "moe_act": recompute the MoE MLP activation function.
    "layernorm": recompute the input_layernorm and pre_mlp_layernorm.
    "mla_up_proj": recompute the MLA up projection and RoPE applying parts.
    "mlp": recompute the dense MLP submodule.
    "moe": recompute the MoE layer.
    "shared_experts": recompute the shared experts in the MoE layer.
    "mhc": recompute HyperConnection intermediate activations via
            CheckpointWithoutOutput + MHCCheckpointManager. Requires
            enable_hyper_connections=True. Cannot be used with "mlp".
    "gdn": recompute the entire GDN-family layer, including GatedDeltaNet and KDA
            (input projections, conv1d, gated delta rule, gated norm, CP all-to-all, and
            out_proj). Requires a GDN-family experimental attention variant or a hybrid model.
    "gdn_norm_out": recompute gated output normalization and layout restoration for
            Gated DeltaNet-family layers, including GatedDeltaNet and KDA.
    "gdp_in_proj": recompute the GatedDeltaProduct input projection and its CP gather/split
    preprocessing.
    "gdp_qkv": recompute the GatedDeltaProduct causal conv and QKV preparation.
    "moe_act", "layernorm", "mla_up_proj", "mhc", "gdn_norm_out", "gdp_in_proj", and
    "gdp_qkv" use output-discarding checkpointing,
    "core_attn", "mlp", "moe", "shared_experts", and "gdn" use normal checkpointing.
    "gdn_norm_out": recompute the GatedDeltaNet output norm and HP-to-CP all-to-all.
    "gdp_in_proj": recompute the GatedDeltaProduct input projection and its CP gather/split
    preprocessing.
    "gdp_qkv": recompute the GatedDeltaProduct causal conv and QKV preparation.
    "mhc": recompute HyperConnection intermediate activations via
            CheckpointWithoutOutput + CheckpointWithoutOutputManager. Requires
            enable_mhc_connections=True. Cannot be used with "mlp".
    "shortcut_pre_mlp_layernorm": recompute the shortcut router's input normalization.
            Requires moe_shortcut_connection=True and selective recomputation.
    "residual_stream": replay wide-residual reads, connected norms, and writes via
            CheckpointWithoutOutput + CheckpointWithoutOutputManager.
    "dsa_simple_routing": recompute the simplified DSA routing top-k in the backward pass
            instead of saving the forward indices, trading backward compute for roughly
            O(batch * seq_len * dsa_indexer_topk) of index storage. Applies only to the
            min-memory DSA backends, which are the only ones that can save the routing.
    "dsa_indexer_k": reproject the full DSA indexer K in the backward pass instead of saving
            it, trading backward compute for roughly
            O(batch * seq_len * dsa_indexer_head_dim) of storage.
    "dsa_selected_scores": recompute the selected DSA indexer logits in the backward pass
            instead of saving roughly O(batch * seq_len * dsa_indexer_topk) of them. Only the
            sparse KL objective materializes these, so this has no effect without
            dsa_indexer_use_sparse_loss.
    "moe_act", "layernorm", "mla_up_proj", "gdn_norm_out", "gdp_in_proj", "gdp_qkv", "mhc",
    "shortcut_pre_mlp_layernorm", and "residual_stream" use output-discarding checkpointing;
    "core_attn", "mlp", "moe", "shared_experts", and "gdn" use normal checkpointing.
    """

    ####################
    # fp8 related
    ####################
    fp8: Optional[Literal['e4m3', 'hybrid']] = field(
        default=None, metadata={"argparse_meta": {"arg_names": ["--fp8-format"]}}
    )
    """If set, enables the use of FP8 precision through Transformer Engine. There are 2 predefined
    choices (1) 'e4m3' uniformly uses e4m3 for all FP8 tensors, (2) 'hybrid' uses e4m3 for all FP8
    activation and weight tensors and e5m2 for all FP8 output activation gradient tensors."""

    fp8_recipe: Optional[Literal['tensorwise', 'delayed', 'mxfp8', 'blockwise', 'custom']] = (
        "delayed"
    )
    """If set, enables the use of FP8 precision through Transformer Engine. There are 5 predefined
    choices (1) 'tensorwise' uses per tensor current scaling recipe, (2) 'delayed'
    uses delayed scaling recipe, 3) 'mxfp8' for Blackwell architecture only,
    4) 'blockwise' for blockwise scaling recipe, 5) 'custom' for custom quantization recipe."""

    fp8_param: bool = False
    """If set, keep the parameters in fp8 precision to save memory. This option must be used
    together with fp8 mode (i.e., TransformerConfig.fp8 is not None). Note that not all parameters
    will be converted to fp8; for example, biases will remain unchanged. The parameters affected are
    primarily the weights of GEMMs. The specific parameters that will be converted to fp8 are
    determined by TE."""

    fp8_quantizer_factory: Optional[str] = None
    """Python import path to a callable quantizer factory, e.g., package.module.quantizer_factory.
    Required when fp8_recipe is custom."""

    fp8_margin: int = 0
    """Margin for the scaling factor computation."""

    fp8_interval: int = 1
    """DEPRECATED from TransformerEngine v1.8.0. This flag is ignored.
    Controls how often the scaling factor is recomputed.
    """

    fp8_amax_history_len: int = 1
    """The length of the amax history window used for scaling factor computation."""

    fp8_amax_compute_algo: Literal['most_recent', 'max'] = "most_recent"
    """Algorithm used for choosing the `amax` value for the scaling factor computation. There are 2
    predefined choices: `max` chooses the largest `amax` in the history window, while `most_recent`
    always chooses the most recently seen value.

    """

    fp8_wgrad: bool = True
    """When set to False, override FP8 config options and do the wgrad computation
    in higher precision."""

    fp8_output_proj: bool = False
    """If True, run the LM-head output projection with a TE ColumnParallelLinear
    under the MXFP8 autocast context. Only active when fp8=True and
    fp8_recipe='mxfp8', or with fp4, where the LM head runs under its own MXFP8 autocast."""

    cross_entropy_mxfp8_grad: bool = False
    """With the MXFP8 LM head (fp8_output_proj) and Transformer Engine's fused cross entropy
    (cross_entropy_loss_fusion=True, cross_entropy_fusion_impl='te'), let the cross entropy
    backward return the gradient of the logits already quantized to MXFP8, in the LM head's
    gradient format, so the LM head does not quantize it again. Transformer Engine writes it
    from the loss kernel directly with tensor parallel size 1, BF16 logits and token count and
    vocabulary multiples of 128, and quantizes the BF16 gradient otherwise. Either way the
    gradient has the bytes the LM head's own quantization would produce. Requires a Transformer
    Engine whose parallel_cross_entropy accepts grad_quantizer."""

    fp8_recipe_attrs: Optional[Dict[str, Any]] = None
    """Attributes to set in the FP8 recipe."""

    fp8_dot_product_attention: bool = False
    """When set to True, use the FP8 implementation of Dot Product Attention."""

    fp8_multi_head_attention: bool = False
    """When set to True, use the FP8 implementation of Multi Head Attention."""

    tp_only_amax_red: bool = False
    """When set to True, reduce the FP8 AMAX only in the TP or TP-CP domain"""

    first_last_layers_bf16: bool = False
    """If True, retains first and last N TransformerBlocks in BF16 as opposed to FP8."""

    num_layers_at_start_in_bf16: int = 1
    """Number of layers at the start of the model to keep in BF16 precision when
    first_last_layers_bf16 is True."""

    num_layers_at_end_in_bf16: int = 1
    """Number of layers at the end of the model to keep in BF16 precision when
    first_last_layers_bf16 is True."""

    use_kitchen: bool = False
    """Use the kitchen extension for transformer quantization."""

    use_kitchen_attention: bool = False
    """Use the kitchen extension for attention (instead of TE's attention)."""

    kitchen_attention_backend: Literal["sdpa", "fa"] = "sdpa"
    """Which kitchen attention backend to use when use_kitchen_attention=True.
    "sdpa" for KitchenDotProductAttention, "fa" for KitchenFlashAttention."""

    ####################
    # fp4 related
    ####################
    fp4: Optional[Literal['e2m1']] = field(
        default=None, metadata={"argparse_meta": {"arg_names": ["--fp4-format"]}}
    )
    """If set, enables the use of FP4 precision through Transformer Engine. Currently only 
    supports 'nvfp4' which uses NVFP4BlockScaling recipe (requires TE >= 2.7.0.dev0)."""

    fp4_recipe: Optional[Literal['nvfp4', 'custom']] = "nvfp4"
    """If set, enables the use of FP4 precision through Transformer Engine."""
    fp4_recipe_attrs: Optional[Dict[str, Any]] = None
    """Attributes to set in the FP4 recipe."""

    fp4_param: bool = field(
        default=False, metadata={"argparse_meta": {"arg_names": ["--fp4-param-gather"]}}
    )
    """If set, keep the parameters in fp4 precision to save memory. This option must be used
    together with fp4 mode (i.e., TransformerConfig.fp4 is not None). Note that not all parameters
    will be converted to fp4; for example, biases will remain unchanged."""

    fp4_quantizer_factory: Optional[str] = None
    """Python import path to a callable quantizer factory, e.g., package.module.quantizer_factory.
    Required when fp4_recipe is custom."""

    high_priority_a2a_comm_stream: bool = False
    """If True, the communication stream created by set_streams for combined 1f1b
    a2a overlap is created with CUDA high priority."""

    ####################
    # MoE related
    ####################
    moe_shared_expert_intermediate_size: Optional[int] = None
    """Shared expert total ffn hidden size.
    It should be equal to 'num_shared_experts * ffn_size_of_each_shared_expert' if
    there are multiple shared experts.
    None means no shared expert.
    By default, the shared experts execute before the router. However, when
    moe_shared_expert_overlap or overlap_moe_expert_parallel_comm is set,
    the shared experts execute after the router, before the routed experts.
    This makes the gradients from the router and the shared experts added in
    different orders to the hidden_states, causing minor numerical differences
    in the hidden_states gradient."""

    moe_shared_expert_gate: bool = False
    """Enable gate for shared expert. Only effective when
    moe-shared-expert-intermediate-size is set."""

    moe_shared_expert_overlap: bool = False
    """Enable overlapping between shared expert computations and dispatcher communications.
    Without this, the shared experts execute before the router. 
    Only effective when moe-shared-expert-intermediate-size is set.
    """

    use_grouped_gemm_for_shared_expert: bool = False
    """Use GroupedLinear(num_groups=1) for the shared expert MLP to trigger the
    Transformer Engine grouped SwiGLU fusion path. Only effective when
    moe-shared-expert-intermediate-size is set.
    """

    moe_shared_expert_glu_interleave_size: Optional[int] = None
    """When set, GLU activations in the shared expert MLP will use a block
    interleaved format. This is only effective when
    use_grouped_gemm_for_shared_expert is set.
    Requires BF16 or FP16 model parameters when GLU is enabled.
    """
    moe_shortcut_connection: bool = False
    """Enable ScMoE shortcut-connected routing. When enabled, the MoE router and routed experts
    process the preceding layer's output (via a shortcut connection) instead of the current layer's
    post-attention representation, allowing the two layers to be run in parallel and hiding the MoE
    layer's A2A communication. Supported only by HybridStack and requires num_moe_experts > 0.
    CUDA graphs are not supported. For the first MoE layer (no preceding layer), falls back to
    standard routing."""

    moe_shortcut_post_norm: bool = False
    """Apply the configured normalization to the combined routed and shared expert output.
    Requires moe_shortcut_connection = True."""

    moe_shortcut_disable_mtp: bool = False
    """Disable shortcut MoE connections in hybrid MTP stacks while keeping them in the decoder.
    Each MTP depth runs its compute and MoE layers sequentially, using the ordinary MoE
    normalization and routing path. Also applies to a shared, repeated MTP layer.
    Only affects shortcut MoE; other MTP, recomputation, and offloading settings are preserved.
    Changing this setting requires converting the MTP state when resuming a checkpoint.
    Defaults to False to preserve existing MTP behavior."""

    moe_shortcut_parallel: bool = False
    """Overlap shortcut MoE All-to-All communication with paired Attention/Mamba compute.
    Dispatch and combine collectives run on a side CUDA stream; routing, experts, and paired
    compute remain on the main stream. Requires moe_shortcut_connection = True and
    num_moe_experts > 0. Mutually exclusive with moe_shared_expert_overlap and unsupported with
    full activation recomputation."""

    moe_megakernel_backend: Optional[str] = None
    """Optional backend that replaces MoE dispatch, expert computation, and combine.
    Supported values: None and "mok". When set, the megakernel owns dispatch/combine;
    moe_token_dispatcher_type and moe_flex_dispatcher_backend do not select its transport.
    """

    moe_mok_checkpoint_forward_context: bool = False
    """Register MoK's per-call schedule and activation tensors with autograd so that an
    enclosing activation checkpoint can release them and restore them from its replay."""

    moe_megakernel_backend_config: Optional[dict] = None
    """MCore-managed common options and backend-specific options for moe_megakernel_backend.

    MCore consumes ``shared_expert_mode``: ``auto`` (default) fuses compatible shared
    MLPs, ``fused`` requires compatibility, and ``native`` runs shared experts in
    MCore. Activation selection is independent. Native shared experts retain the
    model's precision policy; MOK-fused shared experts use BF16.
    Remaining options, such as MOK's ``fwd_num_comm_sms``, are passed to the backend.
    """

    moe_layer_freq: Union[int, List[int]] = 1
    """Frequency between MoE layers and Dense layers. Accepts either:
    - An integer N: Represents a 1:N ratio, meaning one expert layer for every N-1 dense layers.
    - A list that defines a custom pattern, e.g.: [1,1,1,0,1,1,1,0,1,1,1,0]"""

    moe_ffn_hidden_size: Optional[int] = None
    """MoE Feed-Forward Network hidden size. If not specified, defaults to the ffn_hidden_size."""

    moe_router_load_balancing_type: Union[str, List[str]] = "aux_loss"
    """The load balancing strategy for the router.
    Options:
    - "aux_loss": Load balancing loss used in GShard and SwitchTransformer, calculated at
    micro-batch level.
    - "seq_aux_loss": Load balancing loss used in DeepSeekV2 and DeepSeekV3, computes loss
    for each individual sample.
    - "global_aux_loss": Load balancing loss calculated at global batch level.
    - "sinkhorn": Balancing algorithm used in S-BASE.
    - "quantile_balancing": Quantile balancing (QB). ``micro_batch`` preserves the exact
    per-microbatch estimator, while ``global_batch`` uses Kimi K3's pooled histogram estimator.
    Load balance is handled internally and auxiliary losses must be disabled.
    - "none": No load balancing.
    A list of strings can be provided to combine multiple aux-loss load balancing types.
    The default is "aux_loss".
    """

    moe_router_topk: int = 2
    """Number of experts to route to for each token."""

    moe_enable_routing_replay: bool = False
    """If True, enable the routing replay feature for MoE layers."""

    moe_router_topk_limited_devices: Optional[int] = None
    """Number of EP ranks to consider for each token in group-limited routing,
    DEPRECATED and replaced by moe_router_num_groups and moe_router_group_topk.
    """

    moe_router_padding_for_quantization: Optional[bool] = False
    """Whether to pad the routing_map to make sure the number of tokens each expert receives
    is a multiple of 16/32 for quantized precision (e.g., FP8, FP4). This can remove the explicit
    padding in the GroupedMLP layer."""

    moe_router_padding_for_fp8: Optional[bool] = False
    """[Compatibility alias for moe_router_padding_for_quantization]
    Enabling this will also enable moe_router_padding_for_quantization."""

    moe_router_num_groups: Optional[int] = None
    """Number of groups to divide experts into for group-limited routing.
    When using group-limited routing:
    1. Experts are divided into 'moe_router_num_groups' equal-sized groups
    2. For each token, 'moe_router_group_topk' groups are selected based on sum of
    top-('moe_router_topk'/'moe_router_group_topk') routing scores within each group
    3. From these selected groups, 'moe_router_topk' individual experts are chosen
    Two common use cases:
    - Device-limited routing: Set 'moe_router_num_groups' equal to expert parallel size (EP)
    to limit each token to experts on a subset of devices
    (See DeepSeek-V2: https://arxiv.org/pdf/2405.04434)
    - Node-limited routing: Set 'moe_router_num_groups' equal to number of nodes in EP group
    to limit each token to experts on a subset of nodes
    (See DeepSeek-V3: https://arxiv.org/pdf/2412.19437)
    """

    moe_router_group_topk: Optional[int] = None
    """Number of selected groups for group-limited routing."""

    moe_router_pre_softmax: bool = False
    """Enable pre-softmax(pre-sigmoid) routing for MoE, which means softmax is before the
    top-k selection.
    By default, softmax is done after top-k."""

    moe_router_topk_scaling_factor: Optional[float] = None
    """Scaling factor for routing score in top-k selection. Defaults to None, which means no
    scaling."""

    moe_router_score_function: Literal['softmax', 'sigmoid', 'sqrtsoftplus'] = "softmax"
    """Score function for MoE routing. Can be "softmax", "sigmoid" or "sqrtsoftplus"."""

    moe_router_dtype: Optional[Literal['fp32', 'fp64']] = None
    """Data type for routing and expert output weighted averaging. Using fp32 or fp64 can
    improve stability especially when the number of experts is large (e.g. finegrained-moe).
    None means no changes for dtype."""

    moe_router_skip_muon: bool = False
    """Use the scalar optimizer instead of Muon for MoE router parameters."""

    moe_router_enable_expert_bias: bool = False
    """TopK routing with dynamic per-expert bias in the aux-loss-free load balancing strategy.
    The routing decision is based on the sum of the routing scores and the expert bias.
    See https://arxiv.org/abs/2408.15664 for details."""

    moe_router_bias_update_rate: float = 1e-3
    """The expert bias is updated based on the number of assigned tokens to each expert
    in a global batch, where the bias is increased for the experts with less assigned tokens
    and decreased for the experts with more assigned tokens.
    The default value 1e-3 is same as that used in DeepSeekV3."""

    moe_router_quantile_balancing_estimation_scope: Literal['global_batch', 'micro_batch'] = (
        "global_batch"
    )
    """Population used to estimate the Quantile Balancing bias.

    ``global_batch`` preserves dev's Kimi K3 histogram estimator. ``micro_batch``
    selects main's exact dual estimator, averaged and EMA-updated each global batch.
    """

    moe_router_quantile_balancing_ema: float = 0.0
    """EMA coefficient for the micro-batch quantile-balancing bias (`qb_beta`). At each global
    batch the bias is updated as `qb_beta = ema * qb_beta + (1 - ema) * local_quantile`. The
    default 0.0 means no memory: the bias is replaced by the latest estimate each step."""

    moe_router_qb_num_bins: int = 1000
    """Number of persistent uniform histogram bins per expert for global-batch QB."""

    moe_router_force_load_balancing: bool = False
    """[Experimental] Force load balancing with random logits for MoE router, supports naive topk 
    and group-limited topk. This is an experimental feature and only for benchmark."""

    moe_router_force_biased: Optional[float] = None
    """Apply random expert bias in normal distribution with specified std
    to router logits. Shared seed across all ranks ensures identical bias.
    If positive, generates new random bias each forward pass.
    If negative, generates bias once per layer and reuses it (abs value is std).
    This is an experimental feature for benchmarking purposes."""

    moe_n_hash_layers: int = 0
    """Number of leading layers that use hash-based MoE routing. Standard transformer
    stacks compare this value with layer_number; hybrid stacks count only MoE positions
    in the hybrid layer pattern. Hash layers use a pre-computed tid2eid lookup table for
    expert selection instead of learned top-k routing."""

    actual_vocab_size: Optional[int] = None
    """Padded actual vocabulary size. Required when moe_n_hash_layers > 0 for the
    tid2eid lookup buffer in hash-based MoE routing."""

    dense_grouped_gemm: bool = False
    moe_num_hash_layers: int = 0
    """Number of leading MoE layers that use hash-based routing.
    In HybridModel this counts MoE positions in the layer pattern rather than
    all hybrid symbols. Other transformer stacks use the layer number directly."""

    hash_moe_vocab_size: Optional[int] = None
    """TP-independent vocabulary size of the token-to-expert lookup table.
    Required when ``moe_num_hash_layers > 0``."""

    use_grouped_gemm_for_dense_mlp: bool = False
    """Alias of ``dense_grouped_gemm``. Use GroupedLinear(num_groups=1) for dense MLP to
    trigger the ForwardGroupedMLP_CuTeGEMMSwiGLU_MXFP8 fusion on SM100+ with MXFP8 recipe.
    Requires ``use_te_op_fuser=True`` and SwiGLU activation.
    """

    log_moe_overload_factor: bool = False
    """When True, log MoE overload metrics (avg/max vs balanced token count per step; max cum
    overload = peak cumulative actual tokens / peak cumulative balanced count over interleaved
    fwd/bwd) to TensorBoard/W&B and console. Records tokens_per_expert.sum() after dispatch;
    use for debugging."""

    moe_grouped_gemm: bool = True
    """Use grouped GEMM to execute multiple local MoE experts together (enabled by default).

    The concrete implementation is selected by Transformer Engine. Set
    ``moe_use_grouped_tensor=True`` to use its CUDA-graph-safe GroupedTensor path.
    Setting this to False selects the deprecated SequentialMLP on the TE backend.
    The local backend still uses SequentialMLP regardless of this setting.
    """

    moe_use_grouped_tensor: bool = False
    """Use Transformer Engine's native GroupedTensor path for grouped MoE GEMMs.

    This path uses padded expert segments and CUDA split metadata so it can be captured in CUDA
    graphs. Enabling the Transformer Engine operation fuser also enables this option.
    """

    moe_single_grouped_weight: bool = False
    """When using TE GroupedLinear for MoE experts, store expert weights as a single grouped
    parameter via Transformer Engine's `GroupedTensor`. Requires ``moe_grouped_gemm=True`` and
    ``moe_use_grouped_tensor=True``.
    """

    moe_single_grouped_bias: bool = False
    """When using TE GroupedLinear for MoE experts, store expert biases as a single grouped
    parameter via Transformer Engine's `GroupedTensor`. Requires ``moe_grouped_gemm=True``,
    ``moe_use_grouped_tensor=True``, and ``add_bias_linear=True``."""

    moe_aux_loss_coeff: Union[float, List[float]] = 0.0
    """Scaling coefficient for the aux loss. A starting value of 1e-2 is recommended.
    If a list of load balancing types is provided for `moe_router_load_balancing_type`,
    a corresponding list of coefficients should be provided here."""

    moe_z_loss_coeff: Optional[float] = None  # 1e-3 would be a good start value for z-loss
    """Scaling coefficient for the z-loss. A starting value of 1e-3 is recommended."""

    moe_input_jitter_eps: Optional[float] = None
    """Add noise to the input tensor by applying jitter with a specified epsilon value."""

    moe_token_dropping: bool = False
    """This feature involves selectively dropping and padding tokens for each expert to achieve a
    specified capacity, similar to GShard, Switch-Transformer, and DeepSpeed-MoE. Note that this is
    currently unsupported so should remain False."""

    moe_token_dispatcher_type: Literal['allgather', 'alltoall', 'flex'] = "alltoall"
    """The type of token dispatcher to use. The default is 'alltoall'.
    Options are 'allgather','alltoall' and 'flex'."""

    moe_enable_deepep: bool = False
    """[Experimental] Enable DeepEP for efficient token dispatching and combine in MoE models."""

    moe_flex_dispatcher_backend: Literal['deepep', 'deepepv2', 'hybridep', 'ncclep'] = "deepep"
    """[Experimental] The backend to use for flex token dispatcher. The default is "deepep".
    Options are "deepep", "deepepv2", "hybridep", and "ncclep". Currently only "hybridep"
    backend supports the MNNVL case. "ncclep" uses NVIDIA NCCL Expert Parallelism via
    TransformerEngine's transformer_engine.pytorch.ep API."""

    moe_virtual_expert_load_balance: bool = False
    """Balance physical expert placement using HybridEP or the MoK megakernel."""

    moe_permute_fusion_into_hybridep: bool = False
    """Fuse token rearrangement ops during token dispatching for HybridEP."""

    moe_hybridep_pad_variable_tokens: bool = False
    """Dynamically pad uneven local token counts to the HybridEP group maximum before dispatch.

    Enable this when local token counts can differ across ranks. When disabled, the caller must
    guarantee equal token counts across the HybridEP communication group, for example by padding
    THD inputs to a fixed maximum before dispatch. CUDA Graph inputs should be statically padded
    upstream and leave this option disabled.
    """

    moe_hybridep_pad_uneven_dispatch_inputs: bool = False
    """Main-branch spelling of moe_hybridep_pad_variable_tokens; either enables the same padding."""

    moe_per_layer_logging: bool = False
    """Enable per-layer logging for MoE, currently supports auxiliary loss and z loss."""

    moe_expert_capacity_factor: Optional[float] = None
    """moe_expert_capacity_factor (float): The capacity factor for each expert, None means no token
    will be dropped. The default is None."""

    moe_expert_rank_capacity_factor: Optional[float] = None
    """moe_expert_rank_capacity_factor (float): The capacity factor for each expert rank, i.e. the
    per-rank token budget. None means no token will be dropped. The default is None.
    With the 'hybridep' backend, tokens exceeding this budget are dropped. With the 'ncclep'
    backend, setting it selects static shapes (fixed receive buffer, CUDA-graph capturable) and
    leaving it None selects eager mode (receive buffer sized per step from the received-token
    count)."""

    moe_pad_expert_input_to_capacity: bool = False
    """moe_pad_expert_input_to_capacity (bool): If True, pads the input for each expert to match
    the expert capacity length, effective only after the moe_expert_capacity_factor is set. The
    default setting is False."""

    moe_pad_experts_for_cuda_graph_inference: bool = False
    """moe_pad_experts_for_cuda_graph_inference (bool): If True, the router will switch to dropping
    and padding during decode time which does not have a D2H sync. The capacity factor is set to the
    max that an expert could see during inference so no tokens are actually dropped. The default
    setting is False."""

    moe_token_drop_policy: Literal['probs', 'position'] = "probs"
    """The policy to drop tokens. Can be either "probs" or "position". If "probs", the tokens with
    the lowest probabilities will be dropped. If "position", tokens at the end of each batch will
    be dropped.
    """

    moe_layer_recompute: bool = False
    """Memory optimization: checkpointing moe_layer to save actiavtion memory."""

    moe_permute_fusion: bool = False
    """Fuse token rearrangement ops during token dispatching."""

    moe_router_fusion: bool = False
    """Enable fusion for MoE TopK routing and aux-loss computation. This is only
    supported in TransformerEngine 2.7.0 and above.
    """

    moe_router_aux_loss_fusion: Optional[bool] = None
    """Enable fusion for the MoE aux loss only, independently of the fused TopK routing.
    ``None`` follows ``moe_router_fusion`` and is resolved to a concrete bool in
    ``__post_init__``.
    """

    moe_apply_probs_on_input: bool = False
    """Apply probs on input of experts instead of applying after activation and glu."""

    moe_latent_size: Optional[int] = None
    """Latent projection dimension for MoE. If None, MoE latent projections are not used."""

    moe_latent_up_projection_rmsnorm: bool = False
    """Apply RMSNorm immediately before the duplicated MoE latent up-projection."""

    moe_use_norm_before_up_proj: bool = False
    """Apply normalization before the latent-to-hidden MoE projection. Requires
    ``moe_latent_size`` to be set."""

    gtp_remat_opt_in_modules: list[str] = field(default_factory=list)
    """Extra modules to apply GTP_remat weight sharding to, beyond the default set (attention,
    Mamba, MLP, expert linears, embeddings). Allowed values:

      - ``"moe_latent_proj"`` — shard ``fc1_latent_proj`` / ``fc2_latent_proj`` (MoE latent
        projections, ``parallel_mode="duplicated"``). Only beneficial when ``moe_latent_size``
        is large enough for the all-gather to amortize.
    """

    moe_flex_dispatcher_num_sms: Optional[int] = None
    """Number of SMs for the flex token dispatcher's dispatch/combine communication, for all
    backends (deepep, deepepv2, hybridep, ncclep). None lets each backend use its own default.
    Unifies the deprecated per-backend moe_{deepep,hybridep}_num_sms knobs (routed in
    __post_init__)."""

    moe_deepep_num_sms: Optional[int] = None
    """DEPRECATED: use moe_flex_dispatcher_num_sms. Number of SMs to use for DeepEP (historical
    default 20). If set, routed to moe_flex_dispatcher_num_sms in __post_init__."""

    moe_hybridep_num_sms: Optional[int] = None
    """DEPRECATED: use moe_flex_dispatcher_num_sms. Number of SMs to use for HybridEP (None uses the
    default from DeepEP). If set, routed to moe_flex_dispatcher_num_sms in __post_init__."""

    moe_hybridep_num_blocks_permute: Optional[int] = None
    """Number of CUDA thread blocks for the permute part in HybridEP.
    When permute_fusion_into_hybridep is True, this sets the number
    of SMs for the permute part (only 1 block per SM)."""

    moe_hybridep_num_blocks_unpermute: Optional[int] = None
    """Number of CUDA thread blocks for the unpermute part in HybridEP.
    When permute_fusion_into_hybridep is True, this sets the number
    of SMs for the unpermute part (only 1 block per SM)."""

    moe_hybridep_num_sms_preprocessing: int = 108
    """Number of SMs to use for HybridEP preprocessing (metadata scan kernel)."""

    moe_hybridep_routing_map_mode: Literal['indices', 'bool'] = 'indices'
    """Routing-map format for HybridEP. ``indices`` requests int16 top-k indices and is the
    default, while ``bool`` forces the bool token-to-expert map. Index routing remains gated on
    Transformer Engine and HybridEP support and the int16 expert limit; unsupported configurations
    fall back to the bool routing-map path."""

    moe_ncclep_static_shape: Optional[bool] = field(
        default=None,
        metadata={
            "argparse_meta": {
                "action": argparse.BooleanOptionalAction,
                "arg_names": ["--moe-ncclep-static-shape"],
            }
        },
    )
    """Compatibility check for NCCL-EP shape policy, not an independent backend switch.
    A rank capacity selects static shapes; omitting it selects eager shapes. Explicit
    True/False must agree with that canonical capacity setting. Bounded dynamic views
    cannot be requested by setting this flag to False while retaining a rank capacity."""

    moe_ncclep_use_symm_mem: bool = False
    """Compatibility alias for moe_ncclep_zero_copy, now implemented by NCCL-EP."""
    moe_ncclep_zero_copy: bool = False
    """For the 'ncclep' flex dispatcher: use the NCCL symmetric-memory zero-copy IO path
    (ep_bootstrap zero_copy + symm-mem-backed receive/combine buffers) instead of the default HBM
    staged-copy path, saving one copy on the wire. Requires moe_expert_rank_capacity_factor (the
    symm-mem buffers are a fixed [recv_capacity, hidden] and cannot be resized per step) and the
    fused op (use_transformer_engine_op_fuser). Defaults to False."""

    moe_dispatch_fwd_dtype: Literal['bf16', 'mxfp8', 'nvfp4'] = 'bf16'
    """Wire dtype of the MoE dispatch forward payload ('ncclep' flex dispatcher only). With
    'mxfp8', TransformerEngine quantizes the payload before the all-to-all and the receive
    buffer comes back as a per-expert MXFP8 GroupedTensor that the grouped GEMM consumes
    directly. With 'nvfp4' (FP4 models only), TransformerEngine packs each token to NVFP4 with
    a per-token scale for the wire and builds the NVFP4 GroupedTensor that the grouped GEMM
    consumes on the receiver. Requires moe_grouped_gemm and use_transformer_engine_op_fuser.
    Defaults to 'bf16' (no quantization on the wire)."""

    moe_combine_bwd_dtype: Literal['bf16', 'mxfp8', 'nvfp4'] = 'bf16'
    """Wire dtype of the MoE combine backward gradient ('ncclep' flex dispatcher only). With
    'mxfp8', TransformerEngine quantizes the gradient before the all-to-all and the
    expert-output gradient comes back as a per-expert MXFP8 GroupedTensor that the grouped
    GEMM backward consumes directly. With 'nvfp4' (FP4 models only), the gradient goes over the
    wire in NVFP4 with stochastic rounding, as the NVFP4 recipe quantizes gradients. Same
    requirements as moe_dispatch_fwd_dtype. Defaults to 'bf16' (no quantization on the
    wire)."""

    moe_mlp_glu_interleave_size: Optional[int] = None
    """When set, GLU activations in the MoE grouped MLP layer will use a
    block interleaved format. Instead of interpreting the input tensor
    as a concatenation of gates and linear units, it will be
    interpreted as alternating blocks of gates and linear units.
    This data format is experimental and primarily intended to enable
    advanced fused kernels. Requires BF16 or FP16 model parameters when GLU is enabled."""

    ##################
    # Context Parallel
    ##################
    cp_comm_type: Optional[Union[str, List[str]]] = None
    """Inter-gpu communication type for context parallelism.
    str: all layers share same communication type.
    List[str]: each layer has its separate communication type.
    cp_comm_type of each layer can be "p2p" or "all_gather" or "a2a" or "a2a+p2p".
    This option controls standard attention layers. Linear-attention layers use
    `linear_cp_mode` instead.
    "p2p": Exchange KV chunks with P2P communications in ring topology. P2P is async and can be
    overlapped with attention compute.
    "all_gather": All-gather to get full sequence of KV before attention. The all-gather is not
    async, and cannot be overlapped.
    "a2a": Like DeepSpeed Ulysses, scatter attention heads across the CP group, and gather to get
    full sequence of QKV.
    "a2a+p2p": A hierarchical implementation of context parallelism to attention.
    It uses A2A communications in low-level CP groups (e.g., via NVLink),
    and P2P communications in high-level CP groups (e.g., via IBLink).
    """

    linear_cp_mode: Optional[Literal["headwise", "chunkwise"]] = None
    """Linear-attention CP algorithm. Unset uses chunkwise for dev GDN/KDA and
    legacy HybridModel configurations, and headwise for other layer families.
    Explicit settings take precedence. Layer-specific config views preserve Mamba's
    headwise default unless the explicit layout API requests chunkwise GDP execution."""

    linear_cp_layout: Optional[CPLayout] = None
    """Layout at linear-layer boundaries. Unset follows legacy cp_partition_mode;
    GDN/KDA perform their own module-local chunkwise conversion. Set contiguous
    explicitly with chunkwise GDP to use stack-level CP layout conversion."""

    _linear_cp_layout_explicit: Optional[bool] = field(default=None, repr=False, compare=False)
    """Internal: whether linear_cp_layout was set explicitly. Derived in __post_init__ and
    carried by dataclasses.replace(), so the filled-in zigzag default stays implicit."""

    attention_cp_layout: CPLayout = "zigzag"
    """CP layout for softmax-attention layers."""

    #############################
    # Pipeline Parallel Prewarm
    #############################
    pipeline_model_parallel_prewarm: bool = False
    """Initialize lazy kernels concurrently across pipeline stages before training.

    Each PP rank runs one synthetic eager forward/backward pass for every transformer layer in
    its local PP/VPP model chunks. The passes do not use pipeline P2P communication, so pipeline
    stages can initialize their local kernels concurrently. This does not capture or replay CUDA
    Graphs and can be used independently of ``cuda_graph_impl``.

    Layer discovery covers top-level ``decoder`` and ``mtp`` stacks, including through model
    wrappers. Nested decoders such as ``language_model.decoder`` are not discovered. A stage
    with no discovered layers logs a warning and still participates in the prewarm barriers.
    THD inputs require ``sequence_packing_scheduler``; otherwise the synthetic inputs use SBHD,
    even if the dataset supplies packed sequences during training.

    Megatron-FSDP and Torch-FSDP2 are not supported because the synthetic layer forward calls
    bypass FSDP module hooks.
    """

    ##################
    # Cuda Graphs
    ##################
    enable_cuda_graph: bool = False
    """DEPRECATED and replaced by cuda_graph_impl.
    When set to true, either partial CUDA graph (1/many CUDA graph per layer) or full iteration
    CUDA graph (1 CUDA graph for whole iteration excluding optimizer) is enabled. cuda_graph_modules
    determines the scope of graph capture."""

    cuda_graph_use_single_mempool: bool = True
    """For cuda_graph_impl "full_iteration" only.

    When True, full-iteration graph replay (training and evaluation) and optimizer graph
    capture/replay share the same CUDA graph memory pool."""

    cuda_graph_retain_backward_graph: bool = False
    """When set to true, cudagraph backward passes will be graph captured with 'retain_grad=True'
    This may enable cudagraphs for certain modules that are not completely cudagraph safe. For
    more details, see: https://pytorch.org/docs/stable/generated/torch.Tensor.backward.html."""

    cuda_graph_warmup_steps: int = 3
    """Number of warmup steps for CUDA graphs. Note: GTP (``gtp_weight_remat_size > 1``) forces a
    minimum of 2 per-graph warmup steps regardless of this value, because the first warmup builds
    the weight-prefetch chain and the second exercises the prefetch path before capture."""

    external_cuda_graph: bool = False
    """DEPRECATED and replaced by cuda_graph_impl.
    When set to true, TransformerLayer layers are swapped with user provided CUDA graphs."""

    cuda_graph_impl: Literal['none', 'local', 'transformer_engine', 'full_iteration'] = "none"
    """Determines the CUDA graph capture implementation.
    "none": no CUDA graph.
    "local": MCore CUDA graph implementation. During training, graphable modules own per-layer
    CUDA graphs controlled by cuda_graph_modules. During inference, graph ownership is controlled
    separately by inference_cuda_graph_scope.
    "transformer_engine": Transformer Engine CUDA graph implementation. During training, TE
    make_graphed_callables() creates per-layer CUDA graphs controlled by cuda_graph_modules.
    Inference CUDA graphs are not supported; inference_cuda_graph_scope must be "none".
    "full_iteration": full-iteration CUDA graph implementation for the training iteration
    (1 CUDA graph for the whole forward-backward path excluding the optimizer step). Inference
    CUDA graphs are not supported; inference_cuda_graph_scope must be "none".
    cuda_graph_modules has no effect when cuda_graph_impl="none" and must be empty when
    cuda_graph_impl="full_iteration"."""

    cuda_graph_thd_max_packed_sequences: Optional[int] = None
    """THD metadata capacity, including the dummy padding document.

    Bounds real-document packing and fixes all four cumulative-offset tensor
    shapes in eager and TE graph execution. Padding reserves one document slot.
    Setting this capacity also applies during eager execution; it does not enable CUDA graphs.
    """

    cuda_graph_modules: Union[str, CudaGraphModule, List[str], List[CudaGraphModule]] = "full"
    """Selects training capture coverage within per-layer CUDA graphs (local and
    transformer_engine implementations).
    Valid values are "attn", "mlp", "moe", "moe_router", "moe_preprocess", and "mamba":
    "attn": captures operations in TransformerLayer._forward_attention().
    "mlp": captures operations in TransformerLayer._forward_mlp() for a dense layer.
    "moe": captures operations in TransformerLayer._forward_mlp() for a MoE layer.
    "moe_router": captures operations in TransformerLayer._forward_mlp() up to MoELayer.router(),
    including the shared experts if they are not overlapped with EP comm.
    "moe_preprocess": captures operations in MoELayer.preprocess(). Must be used together with
    "moe_router".
    "mamba": captures the mamba layer.
    An empty list means capturing the whole Transformer layer.
    This field is meaningless when cuda_graph_impl="full_iteration" and must be empty.
    Backward compatibility: "full" is deprecated but kept for backward compatibility; it is
    transformed to an empty list in __post_init__. The deprecated values "full_iteration" and
    "full_iteration_inference" are also accepted and migrated to the new API in __post_init__."""

    create_attention_mask_in_dataloader: bool = True
    """Whether training data loaders create and pass an attention_mask tensor.

    This mirrors the training argument of the same name so Transformer Engine CUDA graph capture
    can preserve the actual forward signature. When disabled for causal/no-mask attention,
    the graph capture path should not allocate a synthetic global-sequence attention mask.
    """

    inference_cuda_graph_scope: Optional[InferenceCudaGraphScope] = field(
        default=None,
        metadata={
            "argparse_meta": {
                "type": str,
                "choices": [scope.name for scope in InferenceCudaGraphScope],
            }
        },
    )
    """Controls the CUDA graph scope during inference.
    When unset, the effective default is derived from cuda_graph_impl:
    "local" -> "layer", all other impls -> "none".
    "none": inference runs in eager mode (no CUDA graphs).
    "layer": inference graphs are owned at the module/layer boundary, e.g. TransformerLayer or
    MambaLayer.
    "block": inference graphs are owned by the enclosing block, e.g. TransformerBlock or
    HybridBlock.
    Currently supported combinations are:
    cuda_graph_impl="local" -> "layer" or "block";
    all other cuda_graph_impl values -> "none"."""

    cuda_graph_scope: Optional[
        Union[
            str, CudaGraphModule, CudaGraphScope, List[Union[str, CudaGraphModule, CudaGraphScope]]
        ]
    ] = None
    """Deprecated: renamed to cuda_graph_modules. Accepted for backward compatibility and
    migrated to cuda_graph_modules in __post_init__. Will be removed in a future release.
    CudaGraphScope instances deserialized from pre-refactor checkpoints are converted to their
    string names before normalization so existing CUDA_GRAPH_MODULES_DEPRECATIONS handles them."""

    thd_max_packed_sequences: Optional[int] = field(
        default=None, metadata={"argparse_meta": {"arg_names": ["--thd-max-packed-sequences"]}}
    )
    """Optional maximum number of THD packed sequences per microbatch, including any
    dummy sequence appended for a padding tail. The dp_balanced packing scheduler reserves
    that dummy slot when THD padding appends one. When set, cu_seqlens tensors are padded
    to this size + 1 in both eager and CUDA Graph modes. THD CUDA Graph requires this value.

    Sizing guidance: choose a value that comfortably covers the worst-case packing,
    roughly ceil(max_seqlen_per_dp_cp_rank * cp_size / min_seq_len_after_filter).
    Setting it too small results in more microbatches with smaller packs (wasted
    token budget); setting it too large just allocates a slightly larger cu_seqlens
    buffer."""

    cuda_graph_dynamic_microbatches: bool = False
    """Allow CUDA graph replay when runtime microbatch count varies across iterations.
    This option is only meaningful for cuda_graph_impl=transformer_engine. For THD sequence
    packing, capture uses a conservative upper bound on the packed microbatch count so graph
    replay can cover iterations whose real packed microbatch count changes at a fixed source
    global batch size. Increasing the source global batch size with step_batch_size_schedule
    after capture is rejected rather than retaining an unbounded number of graph instances."""

    cuda_graph_static_dynamic_cp: bool = False
    """Allow dynamic CP with a full-iteration graph only through the static-certificate path.

    This is an explicit fail-closed opt-in, not general dynamic-CP CUDA Graph support. The
    dynamic scheduler still runs eagerly before every iteration, while each realized
    microbatch slot must retain the captured microbatch count, effective CP size, process-group
    identity and rank membership, partition mode, and (for CP>1) exact packed boundaries and
    route-defining geometry. Any mismatch is rejected before replay. This option is only valid
    for the full-iteration CUDA Graph implementation; layer/chunk implementations reject it.
    """

    ####################
    # Hyper-Connection Configuration
    ####################
    enable_hyper_connections: bool = False
    """Enable mHC residual connections."""

    num_residual_streams: int = 4
    """Number of residual streams (n in paper)."""

    mhc_sinkhorn_iterations: int = 20
    """Number of Sinkhorn-Knopp iterations for doubly stochastic projection."""

    mhc_init_gating_factor: float = 0.01
    """Initial value of Gating Factor (alpha in paper)."""

    mhc_norm_eps_inside_sqrt: bool = False
    """Use rsqrt(mean(x**2) + layernorm_epsilon) for the mHC mapping norm."""

    mhc_keep_mappings_in_fp32: bool = False
    """Keep mHC coefficients and stream mixing in FP32 until the output cast."""

    mhc_learned_output_contract: bool = True
    """Contract residual streams to the ordinary hidden width using token-dependent gating;
    otherwise average the streams."""

    use_fused_mhc: bool = False
    """Use fused kernels for mHC operations when supported.

    With the default ``auto`` backend policy, selection is operation-specific
    and unavailable accelerated implementations fall back to native torch.
    Set ``mhc_fused_backend`` to request an explicit backend policy.
    """

    mhc_recompute_layer_num: Optional[int] = None
    """Number of layers per mHC recompute block, used when 'mhc' is in recompute_modules.

    Each TransformerBlock or HybridStack instance splits the layers it holds, in order, into
    blocks of this many layers; its last layer always ends a block, so blocks never cross a
    pipeline stage boundary. Within a block, mHC checkpoints its residual-stream operations
    and separate norms into one CheckpointWithoutOutputManager. The block's last residual
    write is not checkpointed; its output is the block boundary. After that layer, the
    manager releases the checkpointed outputs and registers one hook on the boundary that
    recomputes them during backward.

    If None, all layers of a TransformerBlock or HybridStack form a single recompute block.

    Must be a positive integer when set."""

    mhc_recompute_attn_cuda_graph_split: bool = False
    """Opt into the attention-only Transformer Engine CUDA Graph split for mHC recompute.

    Off by default, in which case an mHC layer captures the same range as any other layer --
    the whole ``_forward_attention``, mHC aggregate and post-processing included. The MLP-side
    mHC recompute group then works as it does without CUDA graphs; checkpoints inside the
    captured attention range are inert, as for any checkpoint a graph captures.

    When set, the captured callable shrinks to input-layernorm plus self-attention, leaving the
    mHC producer and post-processing eager so their per-microbatch checkpoint registration is
    not swallowed by the capture. The eager producer then writes its aggregate directly into
    the graph's captured input buffer through ``MHCRecomputeArena``, so forward and recompute
    land at the same fixed address.

    This buys the aggregate checkpoint's activation back -- one ``[s, b, C]`` per layer in the
    recompute group -- at the cost of a smaller captured region. The rest of the mHC recompute
    group is outside the attention graph either way and is unaffected. The split additionally
    constrains the configuration (see ``__post_init__``), which is why it is opt-in rather than
    implied by ``recompute_modules=[mhc]``.

    Supported for GPT mHC layers and HybridStack attention-only mHC wrappers. Other HybridStack
    layer families remain eager with the attention-only graph scope. ``mla_up_proj`` may also
    be included in ``recompute_modules``; its checkpoint stays inside the attention consumer,
    independently of the eager mHC recompute group. Packed (THD) sequences use the same
    fixed-capacity sequence metadata inputs as ordinary attention CUDA graphs.
    """

    ####################
    # Hyper-Connection Configuration
    ####################
    enable_mhc_connections: bool = False
    """Enable mHC residual connections."""

    mhc_num_residual_streams: int = 4
    """Number of residual streams (n in paper)."""

    mhc_fused_backend: Literal["auto", "native", "triton", "cutile"] = "auto"
    """Backend policy for fused mHC operations.

    ``auto`` selects the fastest available implementation for each operation.
    Explicit policies require the requested dependency and device support, and
    never select a different accelerated backend. Operations without an
    implementation in the selected backend retain their native implementation.
    """

    ####################
    # Wide Residual Configuration
    ####################
    wide_residual: Optional[WideResidualConfig] = None
    """Optional streamwise wide-residual architecture configuration.

    When set, the model carries ``num_streams * hidden_size`` features between
    layers while attention and MLP branches continue to operate at ``hidden_size``.
    """

    residual_stream_recompute_num_layers: Optional[int] = None
    """Number of local layers per ordered residual-stream replay block.

    ``None`` places all local layers in one block. This setting requires selective
    recomputation with ``"residual_stream"`` in ``recompute_modules``.
    """

    ####################
    # Attention Residuals (AttnRes) Configuration
    ####################
    enable_attention_residuals: bool = False
    """Enable Attention Residuals (AttnRes, arXiv:2603.15031): replaces the fixed residual
    accumulation with per-token softmax attention over depth sources (token embedding, completed
    depth-block sums, and the running intra-block partial sum). Each self-attention and MLP
    sublayer aggregates the sources with its own zero-initialized pseudo-query, and the final
    output head aggregates all sources before the final layernorm. Mutually exclusive with
    enable_hyper_connections / enable_mhc_connections, wide_residual and
    moe_shortcut_connection."""

    attn_res_block_layers: Optional[int] = None
    """Block AttnRes: number of transformer layers per depth block for GPT stacks (the paper's
    block size S counted in sublayers is twice this value), or number of pattern entries per
    depth block for hybrid stacks (each entry is one sublayer). Required when
    enable_attention_residuals=True. The total number of trunk depth sources at the network
    output is
    floor((num_layers - 1) / attn_res_block_layers) + 2 (completed blocks + token embedding +
    trailing partial block); every MTP depth reuses this immutable trunk source tuple and adds
    its own running partial. The paper finds ~8-10 sources recover most of the quality gain."""

    attn_res_impl: str = "fla"
    """Implementation of the AttnRes depth aggregation.

    Options:

    - 'eager': a memory-lean custom autograd Function built from plain PyTorch ops.
    - 'compile': a plain PyTorch forward wrapped in torch.compile, with AOTAutograd generating
      its backward and one specialization per depth arity; falls back to the eager custom
      Function with a warning if compilation is unavailable.
    - 'fla': FLA's three-kernel fused training implementation with checkpoint_level=1; requires
      flash-linear-attention.

    The eager loop is CPU-dispatch-bound — measured ~3-4 ms of CPU wall per aggregation on GB200
    at small hidden sizes — so 'fla' is the default, with 'compile' as the dependency-free
    optimized path."""

    attn_res_norm_fusion: bool = False
    """Fuse the RMSNorm that consumes each AttnRes aggregation (the sublayer's input_layernorm
    or pre_mlp_layernorm) into FLA's fused AttnRes kernel (``fused_attnres(output_rms_weight=...)``,
    flash-linear-attention >= 0.5.1): the kernel emits the normalized sublayer input directly and
    the mixed residual is never materialized. The norm modules keep owning their weights, so
    checkpoints are interchangeable with the unfused path; only their forward is bypassed.
    Requires attn_res_impl='fla', RMSNorm without zero-centered gamma and no attn_norm/mlp_norm
    fine-grained offloading. Sublayers whose norm is folded into their first linear (TE
    LayerNormLinear specs, e.g. the dense MLP entry of Kimi-K3; mla_down_proj_fusion is rejected)
    keep the unfused aggregation, and so does the final-norm aggregation. With selective recompute,
    'attn_res' and 'layernorm' must be enabled together or not at all: the fused output is the
    norm output, so one output-discarding checkpoint covers both."""

    hybrid_layer_pattern: Optional[str] = None
    """Unified hybrid layer pattern string (mirrors --hybrid-layer-pattern; populated
    automatically by the argument bridge). Consumed by config-only consumers that need the
    hybrid pipeline segmentation — currently the attention-residual pipeline payload widths,
    whose per-boundary slice counts derive from the cumulative '|' segment lengths. The
    HybridModel itself keeps receiving the pattern through its constructor argument."""

    ####################
    # miscellaneous
    ####################
    clone_scatter_output_in_embedding: bool = True
    """When set to True, clone the output of scatter_to_sequence_parallel_region in embedding layer
    to facilitate garbage collection of input."""

    disable_parameter_transpose_cache: bool = False
    """When set to true, the parameter transposes are not cached for subsequent iterations."""

    config_logger_dir: str = ""
    """When non-empty, dumps entry-point configs to config_logger_dir"""

    flash_decode: bool = False
    """ Use the optimized flash decoding kernel during inference. """

    batch_invariant_mode: bool = False
    """If true, uses batch-invariant kernels that provide deterministic forward execution regardless
       of batch size. This ensures bitwise identical results when the same inputs are processed
       in different batch configurations. This will significantly affect speed of 
       training and inference as the kernels are not full optimized.
       Defaults to False."""

    batch_invariant_backend: Literal["te_native", "deepgemm", "triton"] = "te_native"
    """Which batch-invariant GEMM backend to use when batch_invariant_mode is
    enabled: "te_native" (default: keep the native cuBLASLt kernels and obtain
    invariance via workspace starvation — lowest overhead, no extra
    dependencies, and the configuration verified bitwise-identical to the TE
    training forward) or "triton" (persistent Triton matmul for dense GEMMs, any
    dtype; grouped expert GEMMs stay native under the same workspace starvation).
    "deepgemm" is deprecated: it is accepted with a DeprecationWarning and runs
    as "te_native"."""

    batch_invariant_collective: Literal["ordered", "multimem"] = "ordered"
    """Cross-rank EP combine collective under batch_invariant_mode. "ordered"
    (default) reduces with an explicit fixed rank-order fp32 Triton kernel —
    deterministic by construction on any hardware. "multimem" keeps the native
    NVLS in-switch reduce-scatter: measured to return the correctly-rounded
    exact fp32 sum (bitwise-equal to an fp64 reference over 16.7M adversarial
    channels on B200), deterministic and batch-invariant, with better scaling
    at large NVLink domains; software paths that must match it bitwise should
    accumulate in fp64."""

    moe_ep_invariant_combine: bool = False
    """Under batch_invariant_mode, combine each token's expert outputs over one fixed fp32
    reduction tree over the expert ids (moe/ep_invariant_combine.py) instead of per-EP-rank
    partials added in rank order, so MoE outputs are bitwise identical at every power-of-two
    expert-parallel size dividing num_moe_experts (e.g. training and inference with
    different EP). Covers the training AllToAll combine and the inference NVLS combine of
    the 'torch' and 'vllm' grouped-GEMM backends, which use the ordered fp32 combine
    (whatever the batch-invariant collective). With expert tensor parallelism, inference
    sums each expert row over expert TP before the combine, as training does."""

    use_te_activation_func: bool = False
    """Whether to use ffn activation functions implemented by TransformerEngine"""

    situ_glu_beta1: float = 4.0
    """SiTU-GLU gate tanh soft-cap."""

    situ_glu_beta2: float = 25.0
    """SiTU-GLU up-branch tanh soft-cap."""

    use_te_rng_tracker: bool = False
    """ Whether to use the TE or MCore version of the RNG tracker. """

    inference_rng_tracker: bool = False
    """ Whether we should instantiate a separate RNG tracker for inference. """

    inference_sampling_seed: int = 42
    """ Random seed to use for sampling during inference. """

    symmetric_ar_type: Optional[Literal['two_shot', "one_shot", "multimem_all_reduce"]] = None
    """What type of symmetric all reduce to use. The default is None
    which is no use of symmetric memory.
    """

    nccl_all_reduce_for_prefill: bool = False
    """If True, use NCCL all-reduce kernels when symmetric all-reduce is enabled."""

    use_inference_optimized_layers: bool = False
    """If True, use inference optimized transformer layers during inference."""

    inference_fuse_tp_communication: bool = False
    """ If true, uses a fused reduce-scatter-residual-norm-allgather kernel during inference. """

    inference_disable_triton_nvls_kernels: bool = False
    """ If true, disables the use of Triton NVLS kernels during inference. """

    inference_grouped_gemm_backend: Literal['flashinfer', 'torch', 'vllm'] = "vllm"
    """Specifies the backend to use for grouped GEMM operations during inference.
    Options:
    - 'flashinfer': Uses FlashInfer cutlass_fused_moe for BF16 and tanh-clamped
      squared-ReLU MXFP8, and TRT-LLM routed block-scale MoE for unclamped MXFP8.
      The MXFP8 paths retain canonical expert weights
      for refit and also store a derived execution copy, increasing
      expert-weight memory relative to the torch backend.
    - 'torch': Uses torch.nn.functional.grouped_mm (mcore_fused_moe with Triton kernels).
      Supports both BF16 and MXFP8.
    - 'vllm': Uses vLLM's Triton fused MoE kernel for BF16. Avoids physical token
      permutation via indirect addressing. MXFP8 expert layers use MCore's scaled
      grouped-GEMM path, allowing per-layer mixed BF16/MXFP8 policies.
    """

    moe_training_matches_inference: bool = False
    """Run the training MoE forward through generation's FlashInfer routed MXFP8 or
    per-token NVFP4 expert kernel, so training log-probs match generation bitwise.
    Tokens go through training's all-to-all dispatcher; the backward comes from the TE
    recompute pass. Requires transformer_impl='inference_optimized',
    inference_grouped_gemm_backend='flashinfer', moe_token_dispatcher_type='alltoall',
    batch_invariant_mode, selective 'moe' recompute, and generation's expert-parallel
    size. The kernel weights are built
    from the parameters and held until an in-place write to them, an optimizer step, a
    checkpoint load, or training_matches_inference.release_inference_value_pass_weights(model).
    A caller that writes the parameters outside PyTorch in-place ops, an optimizer step
    or a load (for example TE quantizing a high-precision value into an MXFP8 parameter)
    must call that first."""
    inference_moe_disable_fused_quant_kernels: bool = False
    """When False (default), use fused kernels that combine permute/activation with
    MXFP8 quantization + swizzle into a single kernel launch. Only applies when
    fp8_recipe='mxfp8' with inference_grouped_gemm_backend='torch' or 'vllm'. Set to
    True to disable fusion and use separate kernel launches (useful for debugging)."""

    inference_moe_router_backend: Literal['torch', 'triton'] = 'triton'
    """Backend for InferenceTopKRouter top-k routing in inference mode.
    - 'torch': torch.compile'd PyTorch routing.
    - 'triton': A fused Triton sigmoid top-k kernel for sigmoid scores with an expert
      bias, fp32 logits and top-k up to 32, with or without gradients enabled; its
      outputs carry no autograd graph. Probabilities match 'torch' bitwise for top-k
      below eight and to within the last fp32 bit otherwise. Other score functions,
      group-limited routing, router replay and moe_router_fusion use the 'torch' path.
      Default.
    Batch-invariant mode does not use this setting: it runs the same kernel for sigmoid
    routing with an expert bias in both training and inference."""

    inference_flashinfer_mxfp8_token_capacity: int | None = None
    """Optional fixed token-row capacity for FlashInfer routed MXFP8 and per-token
    NVFP4 MoE (inference_moe_nvfp4_recipe).

    Decode-only dynamic-inference graphs use this fixed prefix when their
    host-known EP-wide token ceiling fits. Prefill, mixed, static-inference,
    and oversized decode graphs retain the full dispatcher buffer. Requires
    the NVLS inference dispatcher and EP > 1.
    """

    inference_moe_nvfp4_recipe: Optional[Literal['per_token']] = None
    """NVFP4 recipe for routed experts during inference; None keeps them in BF16.
    Options:
    - 'per_token': NVFP4 weights x NVFP4 activations with one FP32 scale per token.

    BF16 expert weights are quantized to NVFP4 (one FP32 global scale per expert)
    when the MoE layer first runs and requantized in place by
    refresh_flashinfer_nvfp4_weights() when they change; 'per_token' quantizes
    activations online, so no calibration is required. Uses the
    FlashInfer CuTe DSL grouped GEMMs (requires nvidia-cutlass-dsl) and requires
    transformer_impl='inference_optimized', inference_grouped_gemm_backend='flashinfer',
    non-gated squared-ReLU or gated SiLU (SwiGLU) experts without GLU clamping, offset or
    interleaving, BF16 expert parameters, and FlashInfer >= 0.7.0 on
    Blackwell (SM100/SM103). The BF16 expert weights stay resident as the refit
    destination alongside the padded NVFP4 copy. Supports batch_invariant_mode (with
    the NVLS dispatcher when EP > 1), like FlashInfer MXFP8.
    """

    inference_moe_token_dispatcher_type: Literal['nccl', 'nvls'] = 'nvls'
    """Token dispatcher to use for MoE expert parallelism during inference.
    - 'nccl': AllGather/ReduceScatter via NCCL. Fixed token counts per rank; requires
      decode-only CUDA graphs (forced automatically).
    - 'nvls': Variable-count AllGather-V/ReduceScatter-V via NVLS multimem kernels.
      Requires Hopper+ GPUs with NVLink and symmetric memory. Default.
    Only applies when transformer_impl='inference_optimized' and EP > 1."""

    mrope_section: Optional[List[int]] = None
    """ Multimodal rope section is for channel dimension of temporal, height and width
    in rope calculation. """

    mrope_interleaved: bool = False
    """When True, use the interleaved T/H/W MRoPE layout (Qwen3.5-VL style) where
    H freqs occupy stride-3 positions {1,4,7,...} and W freqs occupy {2,5,8,...}.
    When False (default), use the original section-based layout (Qwen2-VL style)
    that cycles through T/H/W per mrope_section chunk."""

    is_hybrid_model: bool = False
    """ Indicates whether this is a hybrid model. """

    mamba_state_dim: int = 128
    """The dimensionality of the state representation in Mamba layers."""

    mamba_head_dim: int = 64
    """The dimensionality of the heads in the Mamba layers."""

    mamba_num_groups: int = 8
    """The number of groups used in Mamba layers."""

    mamba_num_heads: Optional[int] = None
    """The number of heads used in Mamba layers.
    If None, the number of heads will be hidden_size * expand // mamba_head_dim."""

    gdp_num_householder: int = 3
    """The number of Householder reflections used in Gated Delta Product layers."""

    gdp_g_clamp_value: Optional[float] = None
    """Optional positive magnitude of the lower bound on GDP's per-token log decay.

    For example, 50 clamps g to a minimum of -50 before the recurrent kernel in
    training and inference. None leaves g unchanged. GDP gate metrics report raw g.
    When loading checkpoint arguments, a saved value is restored if this is omitted;
    an explicit CLI value takes precedence.
    """

    mamba_training_ssm_states_dtype: Optional[torch.dtype] = None
    """dtype of the materialized inter-chunk SSM states in Mamba training forwards and backwards.
    None causes the states to follow the activation dtype."""

    use_mamba_mem_eff_path: bool = field(
        default=True, metadata={"argparse_meta": {"arg_names": ["--disable-mamba-mem-eff-path"]}}
    )
    """Controls usage of the memory efficient path for Mamba layers."""

    gdp_cutedsl_kernel: bool = False
    """Whether to use the CuTeDSL kernel for the GatedDeltaProduct mixer."""

    gdp_num_chunk_states_to_recompute: int = 2
    """Checkpoint-coarsening ratio N in [0, 64] for the CuTeDSL GatedDeltaProduct kernel.
    N=0 checkpoints every chunk state for the backward pass (dense, no recompute). N>=1
    stores one checkpoint per group of N+1 chunks (1/(N+1) the checkpoint memory) and the
    backward recomputes each group's N missing chunk states, trading recompute time for
    activation memory monotonically in N (sweet spot N=2..3). Only honored by kernel
    builds that expose ``recompute_chunk_num`` or the legacy
    ``num_chunk_states_to_recompute`` argument."""

    mlp_chunks_for_prefill: int = 1
    """The number of chunks along the sequence dimension to use for MLP computation
    during prefill."""
    mlp_chunks_for_training: int = 1
    """The number of chunks along the sequence dimension to use for MLP computation
    during training."""

    heterogeneous_block_specs: bool = False
    """Whether to use heterogeneous block specs (nemotron-nas architecture)."""

    hetereogenous_dist_checkpoint: bool = False
    """Whether to use heterogenous layers in distributed checkpoint."""

    ####################
    # Quantization
    ####################
    quant_recipe: Optional[RecipeConfig] = None
    """Configuration of any per-module quantization settings to be applied to the model"""

    transformer_impl: Literal['local', 'transformer_engine', 'inference_optimized'] = (
        "transformer_engine"
    )
    """Transformer implementation to use.
    Options are 'transformer_engine' for Transformer Engine and 'local' for MCore."""

    fallback_to_eager_attn: bool = False
    """Whether to fallback to eager attention in TE implementation.
    Suggested for when desired features are not available in TE implementation."""
    #####################################
    # Fine-grained Activation Offloading
    #####################################
    fine_grained_activation_offloading: bool = False
    """If True, offload the input of the specified modules to the CPU.
    Fine-grained activation offloading is a module-level offloading method
    instead of a layer-level offloading method like cpu_offloading."""

    offload_modules: Optional[list[str]] = field(default_factory=list)
    """The submodules to offload its input.
    choices: "attn_norm", "qkv_linear", "core_attn", "attn_proj",
             "mlp_norm", "expert_fc1", "moe_act", "fused_group_mlp", "fused_moe_op", "gdp_qkv",
             "shortcut_post_norm".
    "attn_norm": offload the input of the normalization in the attention part.
    "qkv_linear": offload the input of the qkv linear part.
    "core_attn": offload the input of the core attention part.
    "attn_proj": offload the input of the attn linear projection part.
    "mlp_norm": offload the input of the normalization in the mlp part.
    "expert_fc1": offload the input of the expert fc1 part.
    "moe_act": offload the input of the moe act part.
    "fused_group_mlp": offload the input of the whole fused grouped MLP.
        "fused_group_mlp" and "expert_fc1" + "moe_act" are two spellings of the same request
        for the two GroupedMLP paths (fused TE op-fuser vs. unfused), and are mutually
        exclusive in the config. Each GroupedMLP instance maps whichever is given onto its own
        path: a fused instance offloads the block input, an unfused instance offloads the fc1
        and activation inputs. So either spelling covers a model that mixes fused (quantized)
        and unfused (e.g. bf16 MTP) experts.
    "gdp_qkv": offload the input of the causal conv and QKV preparation in the
               GatedDeltaProduct mixer.
    "shortcut_post_norm": offload the input of the shortcut output normalization.
            Requires moe_shortcut_connection=True.
    """
    min_offloaded_tensor_size: int = 1024 * 1024
    """The minimum size of the tensor to be offloaded."""

    delay_offload_until_cuda_graph: bool = False
    """If True, delay the offload until the CUDA graph is executed for minimal CPU overhead.
    For more details, see the documentation:
    https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/fine_grained_activation_offloading.md#cuda-graph-integration.
    """

    delta_offload_bytes_across_pp_ranks: int = 0
    """Difference of offload bytes across PP ranks to balance the offload load.
    For more details, see the documentation:
    https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/fine_grained_activation_offloading.md#tuning-parameters.
    """

    activation_offload_fraction: float = 1.0
    """Fraction of eligible activation offload groups to offload across configured modules.
    For details, see:
    https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/fine_grained_activation_offloading.md#activation-offload-fraction.
    """

    fine_grained_offloading_max_inflight_offloads: Optional[int] = None
    """Per fine-grained offloading group name, max number of inflight offloads for that name not
    yet joined on the main stream (wait_event on D2H). The same cap applies to every name (e.g.,
    ``moe_act`` and ``qkv_linear`` each have their own pending queue). 0 = wait after every
    offload for that name. 1 = at most one not-yet-waited offload per name, etc. None = do not
    insert these joins. This feature is particularly useful when using with full-iteration CUDA
    graphs"""

    moe_paged_stash: bool = False
    """If True, enable paged stash for all routed-expert activations needed for backward"""

    moe_paged_stash_page_size: int = 64
    """Number of tokens per page for paged stash memory management."""

    moe_paged_stash_buffer_size_factor_cuda: float = 1.10
    """Scale factor for paged stash CUDA buffer allocation.

    Sign selects sizing: positive = avg-based, negative = actual-max. Magnitude is headroom
    (e.g. 1.10 = 10%%)."""

    moe_paged_stash_buffer_size_factor_cpu: float = 0.0
    """Scale factor for paged stash host buffer. 0 disables host buffer.

    Same sign convention as moe_paged_stash_buffer_size_factor_cuda: positive = avg-based,
    negative = actual-max; scale = abs(factor)."""

    fine_grained_offloading_buffer_size_gib: float = 0.0
    """Fixed pinned activation buffer capacity per rank, in GiB; zero disables it.
    Capacity in bytes must be a positive multiple of 256 bytes and is pinned at that
    size, not rounded up to a power of two. The buffer is allocated once, at the first
    forward pass, and never grows; running out raises an error. Space is reused only
    once every backup has been reloaded, so the buffer must hold everything offloaded
    between such points, with each tensor aligned to 256 bytes. That is one microbatch
    when each backward finishes before the next forward starts (PP=1, or the last
    pipeline stage without virtual pipeline stages, and no
    overlap_moe_expert_parallel_comm); otherwise it is everything the rank offloads in
    an iteration, across all microbatches and model chunks. This bounds the shared
    offload buffer, not other host allocations or allocator caches."""

    moe_cuda_graph_static_budget_without_paged_stash: bool = False
    """Opt in to Transformer Engine whole-MoE CUDA graphs on sync-free HybridEP with rank
    capacity but without the paged stash (requires moe_paged_stash=False). The static
    budget makes the capture sync-free, but nothing retries a step whose tokens exceed it:
    the caller must check the token dispatcher's over-budget flag
    (``check_over_budget()``) every step, as only the paged-stash runner does otherwise.
    The other prerequisites are those of the paged-stash path (transformer_engine impl,
    flex dispatcher with the hybridep backend, moe_expert_rank_capacity_factor,
    use_transformer_engine_op_fuser)."""

    @classmethod
    def from_config(cls, config: "TransformerConfig") -> Self:
        """Create this config type from an existing normalized transformer config.

        The source config's instance dictionary is deep-copied without invoking
        the target class's initializer or ``__post_init__``. This preserves normalized
        values and dynamically added attributes while producing an independent config.
        Fields introduced by the target class receive their declared defaults;
        required new fields must be supplied by constructing the target config directly.

        Args:
            config: The transformer config to copy.

        Returns:
            An independent copy of ``config`` whose type is ``cls``.
        """
        new_config = cls.__new__(cls)
        memo = {id(config): new_config}
        new_config.__dict__ = deepcopy(config.__dict__, memo)

        for target_field in fields(cls):
            name = target_field.name
            if name in new_config.__dict__:
                continue
            if target_field.default is not MISSING:
                value = deepcopy(target_field.default, memo)
            elif target_field.default_factory is not MISSING:
                value = target_field.default_factory()
            else:
                raise TypeError(
                    f"{cls.__name__}.from_config requires a value for {name!r}; "
                    "construct the config directly."
                )
            setattr(new_config, name, value)
        for config_type in type(config).__mro__:
            for attr in getattr(config_type, "__slots__", ()):
                if attr not in ("__dict__", "__weakref__") and hasattr(config, attr):
                    setattr(new_config, attr, deepcopy(getattr(config, attr), memo))
        return new_config

    def _normalize_sync_compatibility_fields(self) -> None:
        """Normalize branch-compatible names before validating the shared configuration."""
        if self.linear_attention_type is not None:
            warnings.warn(
                "linear_attention_type is deprecated, "
                "use experimental_attention_variant instead."
            )
            self.experimental_attention_variant = self.linear_attention_type
            self.linear_attention_type = None
        self.moe_hybridep_pad_variable_tokens = (
            self.moe_hybridep_pad_variable_tokens or self.moe_hybridep_pad_uneven_dispatch_inputs
        )
        self.moe_hybridep_pad_uneven_dispatch_inputs = self.moe_hybridep_pad_variable_tokens
        if self.experimental_attention_variant == "dsv4_hybrid":
            if self.cp_partition_mode == "contiguous":
                self.attention_cp_layout = "contiguous"
            self.cp_partition_mode = self.attention_cp_layout
            if self.linear_cp_layout is None:
                self.linear_cp_layout = self.attention_cp_layout
        for legacy, canonical, default in (
            ("moe_n_hash_layers", "moe_num_hash_layers", 0),
            ("actual_vocab_size", "hash_moe_vocab_size", None),
        ):
            legacy_value = getattr(self, legacy)
            canonical_value = getattr(self, canonical)
            if legacy_value != default:
                if canonical_value not in (default, legacy_value):
                    raise ValueError(f"Conflicting {legacy} and {canonical}.")
                canonical_value = legacy_value
                setattr(self, canonical, canonical_value)
            setattr(self, legacy, canonical_value)
        self.enable_mhc_connections = self.enable_mhc_connections or self.enable_hyper_connections
        self.enable_hyper_connections = self.enable_mhc_connections
        if self.num_residual_streams != 4:
            if self.mhc_num_residual_streams not in (4, self.num_residual_streams):
                raise ValueError("Conflicting num_residual_streams and mhc_num_residual_streams.")
            self.mhc_num_residual_streams = self.num_residual_streams
        self.num_residual_streams = self.mhc_num_residual_streams
        if self.num_residual_streams < 1:
            raise ValueError("The number of mHC residual streams must be positive.")
        if self.moe_latent_up_projection_rmsnorm and self.moe_use_norm_before_up_proj:
            raise ValueError(
                "Choose either fused latent RMSNorm or a separate latent norm, not both."
            )
        if self.moe_ncclep_use_symm_mem:
            self.moe_ncclep_zero_copy = True
        if (
            self.moe_flex_dispatcher_backend == "ncclep"
            and self.moe_ncclep_static_shape is True
            and self.moe_expert_rank_capacity_factor is None
        ):
            raise ValueError(
                "moe_ncclep_static_shape=True requires moe_expert_rank_capacity_factor."
            )
        if (
            self.moe_flex_dispatcher_backend == "ncclep"
            and self.moe_ncclep_static_shape is False
            and self.moe_expert_rank_capacity_factor is not None
        ):
            raise ValueError(
                "moe_ncclep_static_shape=False conflicts with moe_expert_rank_capacity_factor; "
                "NCCL-EP shape policy is selected by the rank capacity, "
                "not this compatibility flag."
            )
        self._linear_cp_mode_was_default = self.linear_cp_mode is None
        if self.linear_cp_mode is None:
            variant = self.experimental_attention_variant
            self.linear_cp_mode = (
                "headwise"
                if self.moe_shortcut_connection
                else (
                    "chunkwise"
                    if variant in ("gdn", "gated_delta_net", "kda")
                    or (self.is_hybrid_model and variant != "gdn2")
                    else "headwise"
                )
            )
        if self.linear_cp_layout is None:
            self._linear_cp_layout_explicit = False
        elif self._linear_cp_layout_explicit is None or self.linear_cp_layout != "zigzag":
            # dataclasses.replace() passes the filled-in zigzag default back through
            # __init__; keep the carried flag so that default does not become explicit.
            self._linear_cp_layout_explicit = True
        if self.experimental_attention_variant == "dsv4_hybrid":
            # Preserve dev's uniform runtime-CP ownership for DSv4. Migrating dynamic
            # and balanced indexer routes to the newer per-layer layout manager is a
            # separate refactor; the attention modules already own these boundaries.
            if self.linear_cp_layout not in (None, self.attention_cp_layout) and (
                self.context_parallel_size > 1 or self.dynamic_context_parallel
            ):
                raise ValueError("DSv4 requires a uniform attention/linear CP layout.")
            self._linear_cp_layout_explicit = False
        if self.linear_cp_layout is None:
            self.linear_cp_layout = "zigzag"
        if hasattr(self, "o_groups"):
            for legacy, canonical, default in (
                ("o_groups", "output_projection_groups", 8),
                ("o_lora_rank", "output_projection_lora_rank", 1024),
            ):
                legacy_value = getattr(self, legacy)
                canonical_value = getattr(self, canonical)
                if legacy_value is not None:
                    if canonical_value not in (default, legacy_value):
                        raise ValueError(f"Conflicting {legacy} and {canonical}.")
                    canonical_value = legacy_value
                    setattr(self, canonical, canonical_value)
                setattr(self, legacy, canonical_value)

    def _validate_dsv4_execution_scope(self) -> None:
        """Validate dev indexer choices before the shared layout/backend checks."""
        if self.experimental_attention_variant != "dsv4_hybrid":
            return
        if self.dsa_indexer_precision not in ("bf16", "mxfp8"):
            raise ValueError(
                "dsa_indexer_precision must be 'bf16' or 'mxfp8', "
                f"got {self.dsa_indexer_precision!r}"
            )

    def _validate_cp_layouts(self) -> None:
        """Validate context-parallel layout settings."""
        if (
            self.linear_cp_mode == "chunkwise"
            and self.linear_cp_layout != "contiguous"
            and self._linear_cp_layout_explicit
        ):
            raise ValueError("linear_cp_mode='chunkwise' requires linear_cp_layout='contiguous'.")
        if (
            self.context_parallel_size > 1
            and self.attention_cp_layout == "contiguous"
            and self.experimental_attention_variant != "dsv4_hybrid"
        ):
            raise ValueError(
                "attention_cp_layout='contiguous' is not yet supported with context parallelism."
            )
        if (
            self.context_parallel_size > 1
            and self.linear_cp_layout != self.attention_cp_layout
            and self.sequence_parallel
            and self.tensor_model_parallel_size > 1
            and self.tensor_model_parallel_size % 2 != 0
        ):
            raise ValueError(
                "Sequence-parallel CP layout conversion requires an even "
                f"tensor-parallel size, got {self.tensor_model_parallel_size}."
            )

    def _validate_attention_residuals(self):
        """Validate the Attention Residuals (AttnRes) configuration.

        Supported: eager/compile/FLA training with TP/SP/CP/EP, pipeline parallelism
        (non-interleaved: full depth-source prefix concatenated along the
        sequence dimension; interleaved VPP: per-boundary deltas padded to a
        uniform width plus a rank-local source cache — see
        attention_residual.AttnResStageSources), selective recompute of modules
        that live inside a sublayer (e.g. core_attn), MoE (incl. shared-expert
        overlap), fine-grained activation offloading, and MTP in the standard
        or hybrid last-stage placement. Everything rejected below either has no
        mechanism yet (CUDA graphs, full recompute, EP-overlap fine-grained
        schedule, zero-layer virtual chunks, the per-layer CP layout manager,
        wide residuals, shortcut MoE blocks) or
        would silently bypass the AttnRes residual interception (fused residual
        norms, fp32 residual connection) or the interleaved schedule's uniform
        payload-width reasoning (variable sequence lengths with VPP).

        Two memory knobs are validated here as well: ``'attn_res'`` in
        ``recompute_modules`` (output-discarding recompute of the aggregation) and
        ``attn_res_norm_fusion`` (the consuming RMSNorm fused into the FLA kernel).
        """
        recompute_attn_res = (
            self.recompute_granularity == "selective"
            and self.recompute_modules is not None
            and "attn_res" in self.recompute_modules
        )
        if not self.enable_attention_residuals:
            if self.attn_res_block_layers is not None:
                raise ValueError("attn_res_block_layers requires enable_attention_residuals=True.")
            if self.attn_res_norm_fusion:
                raise ValueError("attn_res_norm_fusion requires enable_attention_residuals=True.")
            if recompute_attn_res:
                raise ValueError(
                    "'attn_res' in recompute_modules requires enable_attention_residuals=True."
                )
            return

        if self.enable_hyper_connections or self.enable_mhc_connections:
            raise ValueError(
                "enable_attention_residuals and enable_hyper_connections / "
                "enable_mhc_connections are mutually exclusive residual-stream generalizations."
            )
        if (
            not isinstance(self.attn_res_block_layers, int)
            or isinstance(self.attn_res_block_layers, bool)
            or self.attn_res_block_layers < 1
        ):
            raise ValueError(
                "enable_attention_residuals requires attn_res_block_layers to be a "
                f"positive integer, got {self.attn_res_block_layers!r}."
            )
        if self.attn_res_impl not in ("eager", "compile", "fla"):
            raise ValueError(
                "attn_res_impl must be 'eager', 'compile', or 'fla', "
                f"got {self.attn_res_impl!r}."
            )
        norm_offload_modules = set()
        if self.fine_grained_activation_offloading and self.offload_modules:
            norm_offload_modules = {"attn_norm", "mlp_norm"} & set(self.offload_modules)
        if recompute_attn_res and norm_offload_modules:
            # Both target the aggregation output (the norm input): the recompute releases it
            # and regenerates it in backward, so there is nothing for the offload to transfer.
            raise ValueError(
                "'attn_res' in recompute_modules is incompatible with offload_modules "
                f"{sorted(norm_offload_modules)}: they offload the AttnRes aggregation output "
                "that the recompute discards. Remove one of the two."
            )
        if self.attn_res_norm_fusion:
            if self.attn_res_impl != "fla":
                raise ValueError(
                    "attn_res_norm_fusion requires attn_res_impl='fla' (the consuming RMSNorm is "
                    f"applied by FLA's fused_attnres kernel), got {self.attn_res_impl!r}."
                )
            if self.normalization != "RMSNorm" or self.layernorm_zero_centered_gamma:
                raise ValueError(
                    "attn_res_norm_fusion fuses a plain RMSNorm (y = x * rsqrt(mean(x^2) + eps) "
                    "* w) into the aggregation; it requires normalization='RMSNorm' without "
                    "layernorm_zero_centered_gamma."
                )
            if getattr(self, "mla_down_proj_fusion", False):
                raise ValueError(
                    "attn_res_norm_fusion requires standalone input norms; mla_down_proj_fusion "
                    "folds the MLA input norm into the down projections."
                )
            if norm_offload_modules:
                raise ValueError(
                    "attn_res_norm_fusion is incompatible with offload_modules "
                    f"{sorted(norm_offload_modules)}: the norm input is never materialized."
                )
            recompute_layernorm = (
                self.recompute_granularity == "selective"
                and self.recompute_modules is not None
                and "layernorm" in self.recompute_modules
            )
            if recompute_layernorm != recompute_attn_res:
                raise ValueError(
                    "With attn_res_norm_fusion, 'attn_res' and 'layernorm' in recompute_modules "
                    "must be enabled together or not at all: the fused kernel's output is the "
                    "norm output, so one output-discarding checkpoint covers both (got "
                    f"layernorm={recompute_layernorm}, attn_res={recompute_attn_res})."
                )
        unsupported = []
        has_variable_sequences = (
            self.variable_seq_lengths or self.sequence_packing_scheduler is not None
        )
        if has_variable_sequences and self.virtual_pipeline_model_parallel_size is not None:
            # The packing scheduler sets variable_seq_lengths later in
            # __post_init__, so check the scheduler itself here as well.
            # Non-interleaved pipeline parallelism is fine with per-microbatch
            # shapes: the boundary payload is one plain [s * slices, b, h]
            # tensor whose shape p2p_communication exchanges dynamically, and
            # unpacking only needs the static slice count derived from the
            # layer layout. The interleaved schedule instead pads every
            # boundary to a single uniform width computed from seq_length and
            # keys its rank-local source cache by microbatch, neither of which
            # has been reasoned through for variable shapes.
            unsupported.append(
                "variable_seq_lengths (incl. sequence packing) together with the "
                "interleaved (VPP) schedule"
            )
        if self.virtual_pipeline_model_parallel_size is not None and (
            self.account_for_embedding_in_pipeline_split or self.account_for_loss_in_pipeline_split
        ):
            # Zero-layer virtual chunks (standalone embedding/loss stages) are
            # not covered by the delta-payload window bookkeeping yet.
            unsupported.append(
                "interleaved VPP together with account_for_embedding/loss_in_pipeline_split"
            )
        if self.cuda_graph_impl != "none":
            unsupported.append(f"cuda_graph_impl={self.cuda_graph_impl!r}")
        if self.recompute_granularity == "full":
            unsupported.append("recompute_granularity='full'")
        if self.overlap_moe_expert_parallel_comm:
            unsupported.append("overlap_moe_expert_parallel_comm")
        if self.fused_residual_rmsnorm:
            unsupported.append("fused_residual_rmsnorm (bypasses residual interception)")
        if self.fp32_residual_connection:
            unsupported.append("fp32_residual_connection")
        if self.apply_residual_connection_post_layernorm:
            unsupported.append("apply_residual_connection_post_layernorm")
        if self.cpu_offloading:
            unsupported.append(
                "cpu_offloading (depth sources outlive the per-layer lifetime model)"
            )
        if self.heterogeneous_block_specs:
            unsupported.append("heterogeneous_block_specs")
        if self.pipeline_model_parallel_layout is not None:
            unsupported.append("pipeline_model_parallel_layout (incl. standalone MTP stages)")
        if (
            self.num_layers_in_first_pipeline_stage is not None
            or self.num_layers_in_last_pipeline_stage is not None
        ):
            unsupported.append("num_layers_in_first/last_pipeline_stage")
        if (
            self.mtp_num_layers is not None
            and self.pipeline_model_parallel_size > 1
            and (
                self.account_for_embedding_in_pipeline_split
                or self.account_for_loss_in_pipeline_split
            )
        ):
            # With these splits the final-layernorm stage (which aggregates and
            # consumes the depth sources) can differ from the post_process stage
            # that runs MTP; the depth-source hand-off does not cross that
            # boundary yet.
            unsupported.append("MTP together with account_for_embedding/loss_in_pipeline_split")
        if self.wide_residual is not None:
            # Wide residual streams generalize the residual stream in their own way
            # (ResidualConnection read/write sites); AttnRes intercepts the same sites.
            unsupported.append("wide_residual")
        if self.moe_shortcut_connection:
            # ShortcutMoEBlock runs an attention + MoE pair as one execution unit and
            # bypasses the per-entry residual interception of the hybrid stack.
            unsupported.append("moe_shortcut_connection")
        if self.is_hybrid_model:
            if self.pipeline_model_parallel_size > 1:
                if not self.hybrid_layer_pattern:
                    raise ValueError(
                        "enable_attention_residuals with a hybrid model and pipeline "
                        "parallelism requires hybrid_layer_pattern (the pipeline payload "
                        "widths derive from the pattern's '|' segmentation)."
                    )
                main_pattern = self.hybrid_layer_pattern.split('/')[0]
                if '|' in main_pattern:
                    num_segments = main_pattern.count('|') + 1
                    expected_segments = self.pipeline_model_parallel_size * (
                        self.virtual_pipeline_model_parallel_size or 1
                    )
                    if num_segments != expected_segments:
                        unsupported.append(
                            f"hybrid pattern with {num_segments} pipe segments != "
                            f"pipeline_model_parallel_size x virtual_pipeline_model_parallel_size "
                            f"= {expected_segments}"
                        )
        if unsupported:
            raise ValueError(
                "enable_attention_residuals is not yet supported with: " + "; ".join(unsupported)
            )

    def _validate_glm_dsa_recompute(self, standard_glm: bool) -> None:
        """Validate experimental replay policies before any CP collective."""
        if self.loop_gtp_recompute_prefetch:
            if not (
                standard_glm
                and self.loop_schedule == "standard"
                and self.pipeline_model_parallel_size == 1
                and self.loop_iterations == 2
                and not self.loop_sample_depth
                and not self.loop_bptt_iterations
                and self.loop_exit_criterion == "fixed"
                and self.recompute_granularity == "selective"
                and self.loop_ring_recompute_group_sizes
                and len(self.loop_ring_recompute_group_sizes) == 4
                and self.loop_ring_recompute_group_sizes[2] == 0
                and all(self.loop_ring_recompute_group_sizes[i] > 0 for i in (0, 1, 3))
                and self.expert_gtp_weight_remat_size > 1
                and self.moe_megakernel_backend == "mok"
                and not self.enable_cuda_graph
                and not self.external_cuda_graph
            ):
                raise ValueError(
                    "Loop GTP replay prefetch requires fixed two-visit PP1 GLM, live R2, "
                    "checkpointed edges and R1, eager MoK and expert weight sharding."
                )
        policy = self.dsa_checkpoint_indexer_policy
        if policy not in ("default", "delay", "target"):
            raise ValueError("dsa_checkpoint_indexer_policy must be default, delay or target")
        if not standard_glm or self.dsa_kernel_backend != "cudnn":
            raise ValueError("DSA replay policies require the fixed standard cuDNN GLM loop")
        if self.cuda_graph_impl != "none":
            raise ValueError("DSA replay policies require eager execution")
        if policy != "default" and not (
            self.dsa_indexer_reuse_checkpoint_topk
            and self.dsa_indexer_use_sparse_loss
            and (self.dsa_indexer_loss_coeff or 0) > 0
        ):
            raise ValueError(
                "dsa_checkpoint_indexer_policy requires checkpoint top-k reuse "
                "and a trained sparse indexer"
            )
        if self.loop_rebuild_r2_kv and not (
            self.loop_iterations == 2
            and self.loop_reuse_sparse_kv
            and self.loop_shard_packed_sparse_kv
            and self.loop_compact_packed_window
            and (self.context_parallel_size > 1 or self.dynamic_context_parallel)
        ):
            raise ValueError(
                "loop_rebuild_r2_kv requires two visits, active CP, sharded packed "
                "sparse KV reuse and a compact packed window"
            )

    def _validate_hybrid_loop_roles(self) -> None:
        """Validate loop_prelude_sublayers / loop_coda_sublayers of a hybrid loop config.

        The pattern-dependent role rules (block-boundary cuts, hash layers in the prelude,
        supported sublayers) are checked when the loop stack is built.
        """
        prelude, coda = self.loop_prelude_sublayers, self.loop_coda_sublayers
        if prelude is None or coda is None:
            raise ValueError("loop_prelude_sublayers and loop_coda_sublayers must be set together")
        if prelude < 0 or coda < 0:
            raise ValueError("loop_prelude_sublayers and loop_coda_sublayers must be nonnegative")
        if self.num_layers > 0 and prelude + coda >= self.num_layers:
            raise ValueError(
                f"Hybrid loop roles leave an empty core: loop_prelude_sublayers ({prelude}) + "
                f"loop_coda_sublayers ({coda}) must be less than num_layers ({self.num_layers})"
            )
        if self.loop_untie_core and self.loop_carrier != "injection":
            # Imported lazily: the guards module imports model code.
            from megatron.core.transformer.loop.guards import UNTIED_CORE_CARRIER

            raise ValueError(f"Hybrid loop does not support: {UNTIED_CORE_CARRIER}")
        # Refuse the GPT layer counts rather than ignore them silently. Passing their
        # defaults explicitly cannot be told apart from not passing them, and is harmless.
        gpt_defaults = (TransformerConfig.loop_prelude_layers, TransformerConfig.loop_core_layers)
        if (self.loop_prelude_layers, self.loop_core_layers) != gpt_defaults:
            raise ValueError(
                "Loop does not support: GPT loop layer counts in role mode "
                "(loop_prelude_layers / loop_core_layers are GPT-loop fields; "
                "use loop_prelude_sublayers / loop_coda_sublayers)"
            )

    def __post_init__(self):
        """Python dataclass method that is used to modify attributes after initialization.
        See https://docs.python.org/3/library/dataclasses.html#post-init-processing for more
        details.
        """
        # Full-iteration capture cannot include the per-step pipeline shape handshake. Enable
        # the shared fixed-shape packed-P2P path before the base config validates its static
        # token-capacity, padding, and sequence-parallel divisibility requirements.
        if self.cuda_graph_impl == "full_iteration" and (
            self.sequence_packing_scheduler is not None or self.dynamic_context_parallel
        ):
            self.pipeline_p2p_fixed_shape = True
        super().__post_init__()
        hybrid_loop_roles = (
            self.loop_prelude_sublayers is not None or self.loop_coda_sublayers is not None
        )
        native_dsa_loop = hybrid_loop_roles and self.experimental_attention_variant == "dsa"
        if self.glm54_release_gate or self.glm54_release_accuracy:
            if not (
                native_dsa_loop
                and self.loop_architecture == "huginn"
                and self.loop_iterations == 2
                and self.loop_carrier == "gated_residual"
                and self.loop_exit_criterion == "fixed"
                and not self.loop_sample_depth
                and not self.loop_untie_core
                and self.multi_latent_attention
            ):
                raise ValueError("Release gates require a fixed, tied two-pass GLM DSA loop")
        if self.glm54_release_accuracy:
            from megatron.core.transformer.glm54_validation import validate_accuracy

            validate_accuracy(self)
        standard_glm = False
        if native_dsa_loop:
            from megatron.core.transformer.loop.guards import fixed_glm_standard

            standard_glm = fixed_glm_standard(self)
            if (
                standard_glm
                and self.cuda_graph_impl == "full_iteration"
                and self.cuda_graph_warmup_steps < 1
            ):
                raise ValueError("Fixed GLM full-iteration capture requires an eager warmup step")

        if self.loop_sparse_mask_optimization or self.loop_direct_query_rope:
            from megatron.core.transformer.loop.guards import fixed_packed_kernel_ring

            packed_standard = (
                standard_glm
                and self.loop_schedule == "standard"
                and self.pipeline_model_parallel_size == 1
            )
            if not (
                (packed_standard or (native_dsa_loop and fixed_packed_kernel_ring(self)))
                and self.tensor_model_parallel_size == 1
                and self.multi_latent_attention
                and self.dsa_kernel_backend == "cudnn"
                and self.dsa_indexer_kpool == 1
                and self.loop_iterations == 2
                and self.loop_reuse_sparse_kv
                and self.loop_exit_criterion == "fixed"
                and not self.loop_recompute
                and not self.loop_sample_depth
            ):
                raise ValueError(
                    "The opt-in packed attention kernels require a fixed two-visit TP1 GLM "
                    "loop with cuDNN MLA, shared sparse KV and KPool1, using standard PP1 "
                    "or a split-head PP4 or PP7 ring with retained outputs and packed zigzag CP."
                )
        contiguous = self.loop_schedule == "contiguous"
        if contiguous:
            from megatron.core.transformer.loop.contiguous_layout import validate_contiguous_config

            validate_contiguous_config(self)
        elif (
            self.loop_contiguous_coda_prefix_blocks
            or self.loop_contiguous_recompute_blocks is not None
            or self.loop_contiguous_checkpoint_stride != 8
        ):
            raise ValueError("Contiguous layout options require loop_schedule='contiguous'")

        stratified = self.loop_exit_criterion == "stratified"
        online = self.loop_exit_criterion == "online"
        if online:
            if not (
                native_dsa_loop
                and self.loop_iterations == 3
                and self.loop_min_rounds == 1
                and self.loop_carrier == "gated_residual"
                and self.loop_schedule in ("standard", "rsbf", "ring")
                and (self.loop_schedule != "ring" or self.loop_ring_separate_edges)
            ):
                raise ValueError("online exit requires a native gated DSA loop with three rounds")
            if (
                self.loop_exit_thresholds is None
                or len(self.loop_exit_thresholds) != 2
                or not all(math.isfinite(value) for value in self.loop_exit_thresholds)
            ):
                raise ValueError("online exit needs two finite loop_exit_thresholds for R1 and R2")
            if self.loop_schedule == "rsbf" and self.loop_rsbf_fill != "refill":
                raise ValueError("online DSA RSBF requires the refill scheduling policy")
            if self.loop_schedule in ("rsbf", "standard") and self.num_moe_experts:
                if self.loop_schedule == "standard" and (
                    self.moe_megakernel_backend != "mok" or self.moe_virtual_expert_load_balance
                ):
                    raise ValueError("standard online DSA MoE on PP1 requires owner-only MoK")
                if "global_aux_loss" in self.moe_router_load_balancing_type:
                    raise ValueError(
                        "online DSA on PP1 cannot synchronize a cross-replica global_aux_loss"
                    )
            if self.loop_depth_probs is not None or self.loop_sample_depth:
                raise ValueError("online exit uses the round output and forbids sampled depths")
        elif self.loop_exit_thresholds is not None:
            raise ValueError("loop_exit_thresholds require online exit")
        if self.loop_rsbf_fill == "refill":
            if not (
                online
                and self.loop_schedule == "rsbf"
                and self.loop_rsbf_waves == 1
                and self.loop_rsbf_refill_window >= 1
            ):
                raise ValueError("RSBF refill requires online exit, one wave and a positive window")
        elif self.loop_rsbf_refill_window != 2:
            raise ValueError("loop_rsbf_refill_window requires refill scheduling")
        if stratified:
            from megatron.core.transformer.loop.depth_schedule import validate_stratified_depth

            if self.loop_schedule != "rsbf" and not (
                self.loop_schedule == "ring" and self.loop_ring_separate_edges and native_dsa_loop
            ):
                raise ValueError("stratified exit requires RSBF or a native DSA separate-edge ring")
            if self.loop_depth_probs is not None:
                raise ValueError(
                    "stratified exit uses loop_depth_counts instead of loop_depth_probs"
                )
            validate_stratified_depth(self)
        elif self.loop_depth_counts is not None or self.loop_depth_group_size != 1:
            raise ValueError("loop_depth_counts and loop_depth_group_size require stratified exit")
        if self.loop_rsbf_offload_sparse_kv and not (
            native_dsa_loop
            and self.loop_schedule == "rsbf"
            and self.loop_reuse_sparse_kv
            and self.loop_iterations == 2
            and self.loop_exit_criterion == "fixed"
        ):
            raise ValueError(
                "loop_rsbf_offload_sparse_kv requires native two-pass DSA RSBF sparse KV reuse"
            )
        if self.loop_ring_separate_edges and self.loop_schedule != "ring":
            raise ValueError("loop_ring_separate_edges requires loop_schedule='ring'")
        if self.loop_ring_mtp_split_depth and not (
            self.loop_ring_split_heads
            and not self.mtp_hsm
            and self.mtp_use_repeated_layer
            and 0 < self.loop_ring_mtp_split_depth < (self.mtp_num_layers or 0)
            and {"latent_kv", "sparse_attention_index"}
            <= set(self.mtp_repeated_layer_shared_components or ())
            and self.tensor_model_parallel_size == 1
        ):
            raise ValueError(
                "loop_ring_mtp_split_depth requires split heads, TP1, a nonempty prefix and "
                "suffix of one repeated MTP block, and latent_kv/sparse_attention_index sharing"
            )
        if self.loop_ring_split_heads and self.loop_ring_shifted_heads:
            raise ValueError(
                "loop_ring_split_heads and loop_ring_shifted_heads are mutually exclusive"
            )
        if (self.loop_ring_split_heads or self.loop_ring_shifted_heads) and not (
            native_dsa_loop
            and self.loop_schedule == "ring"
            and self.loop_ring_separate_edges
            and self.loop_iterations == 2
            and self.loop_exit_criterion == "fixed"
            and self.pipeline_model_parallel_size >= 3
            and (self.mtp_num_layers or 0) > 0
        ):
            which_heads = (
                "loop_ring_split_heads" if self.loop_ring_split_heads else "loop_ring_shifted_heads"
            )
            raise ValueError(
                f"{which_heads} "
                "requires a fixed two-pass GLM DSA ring with "
                "separate edges, distinct input/MTP/loss ranks, and at least one MTP depth"
            )
        if native_dsa_loop:
            single_stage = (
                self.loop_schedule in ("standard", "rsbf")
                and self.pipeline_model_parallel_size == 1
                and not self.virtual_pipeline_model_parallel_size
            )
            separate_ring = self.loop_ring_separate_edges and self.pipeline_model_parallel_size > 1
            if not (
                self.multi_latent_attention
                and self.loop_architecture == "huginn"
                and 1 <= self.loop_iterations <= 3
                and self.loop_exit_criterion in ("fixed", "stratified", "online")
                and not self.loop_sample_depth
                and not self.loop_untie_core
                and self.loop_bptt_iterations == 0
                and (single_stage or separate_ring or contiguous)
                and self.tensor_model_parallel_size == 1
                and not self.sequence_parallel
                and not self.enable_mhc_connections
            ):
                raise ValueError(
                    "A native DSA hybrid loop requires MLA, one to three tied rounds, full BPTT, "
                    "TP1 without sequence parallelism or mHC, and "
                    "standard/RSBF PP1 or separate edge ring PP."
                )
            if self.context_parallel_size > 1 and (
                self.attention_cp_layout != "zigzag"
                or self.linear_cp_layout not in (None, "zigzag")
                or self.cp_partition_mode != "zigzag"
                or (
                    self.dynamic_context_parallel
                    and not (
                        (separate_ring or standard_glm or contiguous)
                        and self.loop_exit_criterion == "fixed"
                    )
                )
            ):
                raise ValueError(
                    "Native DSA loop CP requires uniform zigzag "
                    "shards in each group. Dynamic CP requires a "
                    "fixed-depth GLM loop."
                )
            if self.loop_reuse_indexer and not self.loop_reuse_sparse_kv:
                raise ValueError("Native DSA index reuse requires loop_reuse_sparse_kv")
            if self.loop_reuse_sparse_kv and self.loop_sparse_kv_window_size < 1:
                raise ValueError("Native DSA loop_sparse_kv_window_size must be positive")
            if (
                self.loop_reuse_sparse_kv
                and self.recompute_granularity == "selective"
                and "core_attn" in (self.recompute_modules or ["core_attn"])
            ):
                raise ValueError(
                    "Native DSA cross-loop KV requires loop_recompute for attention replay. "
                    "Selective core_attn recompute does not restore the first-pass bank."
                )
        if self.loop_reuse_sparse_kv or self.loop_reuse_indexer:
            # Each schedule owns the source bank within a different lifetime. The ring
            # and RSBF validators below also enforce their schedule-specific layout.
            if self.loop_schedule in ("ring", "contiguous"):
                supported_layout = self.pipeline_model_parallel_size >= 2
            else:
                supported_layout = (
                    self.loop_schedule in ("standard", "rsbf")
                    and self.pipeline_model_parallel_size == 1
                    and not self.virtual_pipeline_model_parallel_size
                )
            if not (
                hybrid_loop_roles
                and (self.experimental_attention_variant == "dsv4_hybrid" or native_dsa_loop)
                and self.loop_architecture == "huginn"
                and (
                    self.loop_exit_criterion == "fixed"
                    or (native_dsa_loop and (stratified or online))
                )
                and not self.loop_sample_depth
                and (self.loop_iterations >= 2 or (native_dsa_loop and self.loop_iterations == 1))
                and self.loop_carrier in ("injection", "residual", "gated_residual")
                and not self.loop_untie_core
                and self.loop_bptt_iterations == 0
                and supported_layout
            ):
                raise ValueError(
                    "loop_reuse_sparse_kv / loop_reuse_indexer require a tied DSv4 or native DSA "
                    "Huginn core with hybrid sublayer roles, an injection, residual or "
                    "gated_residual carrier, full BPTT, "
                    "and supported exit depths on standard PP1, RSBF PP1 or ring PP"
                )
        if self.loop_architecture != "none":
            # Hybrid loops count roles in sublayers of the hybrid pattern
            # (loop_prelude_sublayers / loop_coda_sublayers); the GPT layer counts
            # (loop_prelude_layers / loop_core_layers) apply only without them.
            if self.loop_iterations < 1 or (not hybrid_loop_roles and self.loop_core_layers < 1):
                raise ValueError("Loop iterations and core layers must be positive")
            if hybrid_loop_roles:
                self._validate_hybrid_loop_roles()
            elif not 0 <= self.loop_prelude_layers <= self.num_layers - self.loop_core_layers:
                raise ValueError("Loop prelude/core must fit in physical num_layers")
            if self.loop_bptt_iterations < 0:
                raise ValueError("loop_bptt_iterations must be nonnegative")
            if self.loop_untie_core:
                if (
                    self.loop_architecture != "huginn"
                    or self.loop_sample_depth
                    or self.loop_bptt_iterations
                ):
                    raise ValueError("Untied loop baseline requires fixed-depth Huginn")
                # Role mode counts segments in the hybrid pattern (UNTIED_CORE_SEGMENTS, checked
                # when the stack is built); the GPT bank count applies to the GPT loop only.
                if (
                    not hybrid_loop_roles
                    and self.loop_prelude_layers + self.loop_core_layers * self.loop_iterations
                    > self.num_layers
                ):
                    raise ValueError("Untied core banks must fit in physical num_layers")
            if self.loop_architecture == "mor" and (
                self.loop_sample_depth or self.loop_bptt_iterations
            ):
                raise ValueError("MoR uses token-choice depth and full BPTT")
            if self.loop_carrier != "injection" and (
                not hybrid_loop_roles or self.loop_architecture != "huginn"
            ):
                raise ValueError(
                    f"loop_carrier='{self.loop_carrier}' needs a hybrid Huginn loop "
                    "(loop_architecture='huginn' with loop_prelude_sublayers / "
                    "loop_coda_sublayers)"
                )
            if self.loop_attn_res_blocks_per_round != 1 and (
                self.loop_carrier != "attn_res" or self.loop_attn_res_blocks_per_round < 1
            ):
                raise ValueError(
                    "loop_attn_res_blocks_per_round must be >= 1 and needs "
                    "loop_carrier='attn_res'"
                )
            # Imported lazily: the guards module imports model code.
            from megatron.core.transformer.loop.guards import validate_loop_carrier

            validate_loop_carrier(self)
            # Imported lazily: module.py imports this file.
            from megatron.core.transformer.module import is_first_microbatch_tracked

            if is_first_microbatch_tracked(self) and not self.disable_parameter_transpose_cache:
                # With is_first_microbatch tracked, TE overwrites (instead of accumulating)
                # the weight gradient on the first call of each step, and a loop calls its
                # core layers several times per step.
                raise ValueError(
                    "Loop does not support: quantized loop without "
                    "disable_parameter_transpose_cache (FP8 / FP4 / kitchen / quant_recipe "
                    "loop configs must set disable_parameter_transpose_cache=True)"
                )
        elif hybrid_loop_roles:
            raise ValueError(
                "loop_prelude_sublayers / loop_coda_sublayers require loop_architecture"
            )
        elif self.loop_carrier != "injection" or self.loop_attn_res_blocks_per_round != 1:
            raise ValueError("loop_carrier / loop_attn_res_blocks_per_round require a hybrid loop")
        if self.dsa_indexer_offload_checkpoint_topk_scores:
            if (
                not self.dsa_indexer_reuse_checkpoint_topk
                or (self.dsa_indexer_loss_coeff or 0) <= 0
            ):
                raise ValueError(
                    "dsa_indexer_offload_checkpoint_topk_scores requires checkpoint top-k reuse "
                    "and a positive indexer loss coefficient"
                )
            if self.cuda_graph_impl != "none":
                raise ValueError(
                    "DSA checkpoint score CPU transfers require cuda_graph_impl='none'"
                )
        if (
            self.loop_checkpoint_input_memory == "pageable"
            and not self.loop_offload_checkpoint_inputs
        ):
            raise ValueError(
                "pageable loop checkpoint inputs require loop_offload_checkpoint_inputs"
            )
        if self.loop_offload_checkpoint_inputs:
            from megatron.core.transformer.loop.guards import fixed_glm_loop

            block_recompute = self.loop_recompute and self.loop_recompute_block_stride is not None
            full_recompute = self.recompute_granularity == "full" and fixed_glm_loop(self)
            if not hybrid_loop_roles or not (block_recompute or full_recompute):
                raise ValueError(
                    "loop_offload_checkpoint_inputs requires hybrid loop block checkpoints"
                )
            if self.cuda_graph_impl != "none" or self.enable_cuda_graph or self.external_cuda_graph:
                raise ValueError("loop_offload_checkpoint_inputs requires eager execution")
        if (self.loop_recompute_block_stride is not None or self.loop_recompute_edges) and not (
            self.loop_architecture != "none" and hybrid_loop_roles
        ):
            # Only the hybrid loop stack runs block checkpoints; elsewhere the fields would be
            # ignored silently. Imported lazily: the guards module imports model code.
            from megatron.core.transformer.loop.guards import RECOMPUTE_BLOCKS_WITHOUT_HYBRID_LOOP

            raise ValueError(f"Loop does not support: {RECOMPUTE_BLOCKS_WITHOUT_HYBRID_LOOP}")
        if self.loop_schedule == "rsbf":
            # Imported lazily: the guards module imports model code.
            from megatron.core.transformer.loop.guards import validate_rsbf_config

            validate_rsbf_config(self)
        else:
            rsbf_only = [
                name
                for name, is_set in (
                    (
                        "loop_exit_criterion",
                        self.loop_exit_criterion not in ("fixed", "stratified", "online"),
                    ),
                    ("loop_depth_probs", self.loop_depth_probs is not None),
                    ("loop_min_rounds", self.loop_min_rounds != 1),
                    ("loop_rsbf_waves", self.loop_rsbf_waves != 1),
                    ("loop_rsbf_fill", self.loop_rsbf_fill != "drain"),
                    ("loop_rsbf_rebalance", not self.loop_rsbf_rebalance),
                    ("loop_rsbf_move_transport", self.loop_rsbf_move_transport != "p2p"),
                    ("loop_rsbf_tail_item_moves", not self.loop_rsbf_tail_item_moves),
                    ("loop_rsbf_over_budget", self.loop_rsbf_over_budget != "raise"),
                    ("loop_rsbf_item_form", self.loop_rsbf_item_form != "whole_round"),
                    ("loop_rsbf_block_stride", self.loop_rsbf_block_stride is not None),
                    ("loop_rsbf_coda_retain_sublayers", self.loop_rsbf_coda_retain_sublayers != 0),
                    (
                        "loop_rsbf_coda_recompute_mla_up_proj",
                        self.loop_rsbf_coda_recompute_mla_up_proj,
                    ),
                )
                if is_set
            ]
            if rsbf_only:
                raise ValueError(f"{', '.join(rsbf_only)} require loop_schedule='rsbf'")
        if (
            self.loop_recompute_ring_gates
            and not (standard_glm or contiguous)
            and not (
                self.loop_schedule == "ring"
                and self.loop_ring_separate_edges
                and self.loop_carrier == "gated_residual"
                and self.experimental_attention_variant == "dsa"
            )
        ):
            raise ValueError(
                "loop_recompute_ring_gates requires a fixed "
                "standard or separate-edge gated GLM DSA loop"
            )
        if self.loop_ring_trim_cache_before_first_grad_sync and not (
            standard_glm or self.loop_schedule == "ring"
        ):
            raise ValueError(
                "loop_ring_trim_cache_before_first_grad_sync "
                "requires a ring or fixed standard GLM loop"
            )
        if self.loop_ring_recompute_group_sizes is not None:
            full_uniform = (
                self.recompute_granularity == "full" and self.recompute_method == "uniform"
            )
            selective_standard = standard_glm and self.recompute_granularity == "selective"
            if not (
                (
                    (
                        standard_glm
                        or (self.loop_schedule == "ring" and self.loop_ring_separate_edges)
                    )
                    and full_uniform
                )
                or selective_standard
            ):
                raise ValueError(
                    "loop_ring_recompute_group_sizes requires full uniform recomputation or "
                    "selective recomputation on a fixed standard GLM loop"
                )
            sizes = self.loop_ring_recompute_group_sizes
            if (
                not isinstance(sizes, (list, tuple))
                or len(sizes) != self.loop_iterations + 2
                or any(type(size) is not int or size < 0 for size in sizes)
            ):
                raise ValueError(
                    "loop_ring_recompute_group_sizes requires one non-negative integer per visit "
                    "(0 disables recompute on that visit; prelude, "
                    f"{self.loop_iterations} core passes, coda)"
                )
        if (
            self.loop_ring_live_tail_blocks is not None
            or self.loop_ring_live_coda_prefix
            or self.loop_ring_live_recompute_modules is not None
        ) and self.loop_schedule != "ring":
            raise ValueError("Per-visit live blocks require loop_schedule='ring'")
        if self.loop_schedule == "ring":
            # Imported lazily: the guards module imports model code.
            from megatron.core.transformer.loop.guards import validate_loop_ring_config

            validate_loop_ring_config(self)
        elif self.loop_ring_recompute_plan is not None:
            raise ValueError("loop_ring_recompute_plan requires loop_schedule='ring'")
        # Dynamic CP can assign a multi-rank group even when configured CP is one.
        has_context_parallelism = self.context_parallel_size > 1 or self.dynamic_context_parallel

        # Imported lazily because the module-spec module imports TransformerConfig.
        from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
            is_gated_delta_net_variant,
            normalize_experimental_attention_variant,
        )

        if self.mtp_loss_type not in ("cross_entropy", "e2e_tv"):
            raise ValueError(
                "mtp_loss_type must be one of 'cross_entropy' or 'e2e_tv', "
                f"got {self.mtp_loss_type!r}."
            )
        if self.mtp_recompute_tv_heads and self.mtp_loss_type != "e2e_tv":
            raise ValueError("mtp_recompute_tv_heads requires mtp_loss_type='e2e_tv'.")
        if self.mtp_offload_tv_teacher:
            if not self.mtp_recompute_tv_heads:
                raise ValueError("mtp_offload_tv_teacher requires mtp_recompute_tv_heads")
            if self.cuda_graph_impl != "none" or self.enable_cuda_graph or self.external_cuda_graph:
                raise ValueError("mtp_offload_tv_teacher requires eager execution")
        if self.mtp_tv_head_chunk_size < 0:
            raise ValueError("mtp_tv_head_chunk_size must be non-negative.")
        if self.mtp_tv_head_chunk_size and self.mtp_loss_type != "e2e_tv":
            raise ValueError("mtp_tv_head_chunk_size requires mtp_loss_type='e2e_tv'.")
        if self.mtp_tv_full_graph_early_backward:
            if not (
                self.mtp_loss_type == "e2e_tv"
                and self.mtp_loss_early_backward
                and self.mtp_detach_heads
                and (self.mtp_num_layers or 0) > 0
            ):
                raise ValueError("Graph TV requires early backward and detached E2E-TV drafts.")
            if not (
                self.cuda_graph_impl == "full_iteration"
                and self.cuda_graph_static_dynamic_cp
                and self.cuda_graph_warmup_steps > 0
                and self.dynamic_context_parallel
                and self.sequence_packing_scheduler == "default_dynamic_cp"
                and self.calculate_per_token_loss
            ):
                raise ValueError("Graph TV requires warmup and certified static dynamic CP.")
            if (
                self.pipeline_model_parallel_size != 1
                or self.loop_schedule != "standard"
                or self.loop_recompute
                or self.loop_recompute_edges
                or any(self.loop_ring_recompute_group_sizes or ())
                or self.recompute_granularity == "full"
            ):
                raise ValueError("Graph TV requires standard PP1 without outer block replay.")
        if self.mtp_loss_type == "e2e_tv" and self.mtp_loss_early_backward:
            if self.mtp_recompute_tv_heads or self.mtp_offload_tv_teacher:
                raise ValueError("Early TV backward cannot replay heads or offload the teacher.")
            if self.mtp_tv_head_chunk_size <= 0:
                raise ValueError("Early TV backward requires a positive mtp_tv_head_chunk_size.")
            if self.tensor_model_parallel_size != 1 or self.sequence_parallel:
                raise ValueError("Early TV backward requires TP1 without sequence parallelism.")
            if (
                (self.cuda_graph_impl != "none" and not self.mtp_tv_full_graph_early_backward)
                or self.enable_cuda_graph
                or self.external_cuda_graph
            ):
                raise ValueError("Early TV backward requires eager execution or explicit graph TV.")
            if self.attention_cp_layout == "contiguous":
                raise ValueError("Early TV backward requires addressed target rows.")
        if self.mtp_loss_type == "e2e_tv":
            if not self.mtp_detach_heads:
                warnings.warn(
                    "mtp_loss_type='e2e_tv' requires detached MTP inputs "
                    "and shared output weights; "
                    "setting mtp_detach_heads=True automatically to prevent MTP loss "
                    "gradients from flowing into the main model.",
                    UserWarning,
                    stacklevel=2,
                )
                self.mtp_detach_heads = True
        self._normalize_sync_compatibility_fields()
        self._validate_dsv4_execution_scope()
        self._validate_cp_layouts()

        for name in ("mtp_ce_loss_weight", "mtp_kl_loss_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not math.isfinite(self.mtp_kd_logit_temperature) or self.mtp_kd_logit_temperature <= 0:
            raise ValueError("MTP KD temperature must be finite and positive")
        if self.mtp_kd_loss_scale is not None and (
            not math.isfinite(self.mtp_kd_loss_scale) or self.mtp_kd_loss_scale < 0
        ):
            raise ValueError("MTP KD loss scale must be finite and nonnegative")

        if self.attn_logit_softcapping is not None and not (
            math.isfinite(self.attn_logit_softcapping) and self.attn_logit_softcapping > 0
        ):
            raise ValueError(
                "attn_logit_softcapping must be a positive finite value, got "
                f"{self.attn_logit_softcapping}. Use None to disable softcapping. A cap of 0.0 "
                "disables softcapping in TransformerEngine but collapses every logit to zero in "
                "the local attention path, a negative cap is silently applied as its absolute "
                "value there while FlashAttention ignores it entirely, and a non-finite cap "
                "produces NaN logits."
            )

        # Unset means "follow moe_router_fusion". Resolve it here so every consumer
        # downstream reads a plain bool.
        if self.moe_router_aux_loss_fusion is None:
            self.moe_router_aux_loss_fusion = self.moe_router_fusion

        if self.wide_residual is not None:
            if self.enable_mhc_connections:
                raise ValueError("wide_residual and enable_mhc_connections are mutually exclusive.")
            if (
                self.cuda_graph_impl != "none" or self.enable_cuda_graph or self.external_cuda_graph
            ) and not (
                self.cuda_graph_impl == "local"
                and not self.enable_cuda_graph
                and not self.external_cuda_graph
                and normalize_inference_cuda_graph_scope(
                    self.inference_cuda_graph_scope, self.cuda_graph_impl
                )
                == InferenceCudaGraphScope.block
            ):
                raise NotImplementedError(
                    "wide_residual supports CUDA graphs only with cuda_graph_impl='local' "
                    "and inference_cuda_graph_scope='block'."
                )
            if self.pipeline_model_parallel_size > 1:
                raise NotImplementedError(
                    "wide_residual does not yet support pipeline_model_parallel_size > 1. "
                    "Inter-stage communication buffers are still sized from hidden_size."
                )
            if self.inference_fuse_tp_communication:
                raise NotImplementedError(
                    "wide_residual is not compatible with inference_fuse_tp_communication. "
                    "The fused inference path assumes an ordinary-width residual tensor."
                )
            if self.heterogeneous_block_specs:
                raise NotImplementedError(
                    "wide_residual does not yet support heterogeneous_block_specs. "
                    "Residual-stream width is currently owned by the enclosing block."
                )
            if self.overlap_moe_expert_parallel_comm:
                raise NotImplementedError(
                    "wide_residual does not yet support overlap_moe_expert_parallel_comm. "
                    "The fine-grained EP-overlap schedule invokes the pre-MLP norm and MLP BDA "
                    "outside TransformerLayer._forward_mlp, bypassing the wide-residual MLP "
                    "read and write connection."
                )

        if self.experimental_attention_variant is not None:
            self.experimental_attention_variant = normalize_experimental_attention_variant(
                self.experimental_attention_variant
            )

        if self.dsa_kernel_backend is None:
            self.dsa_kernel_backend = _default_dsa_kernel_backend(
                self.experimental_attention_variant, self.apply_dsa_kernel_fusion
            )

        if self.use_transformer_engine_op_fuser and self.moe_grouped_gemm:
            self.moe_use_grouped_tensor = True

        if self.moe_use_grouped_tensor and not self.moe_grouped_gemm:
            raise ValueError("moe_use_grouped_tensor=True requires moe_grouped_gemm=True.")

        if self.mtp_normalize_loss_by_main_tokens and not self.calculate_per_token_loss:
            raise ValueError(
                "mtp_normalize_loss_by_main_tokens=True requires calculate_per_token_loss=True."
            )

        # When fp32 residual connections are enabled, pipeline parallel communication must
        # use fp32 to match the dtype of the residual stream between pipeline stages.
        if self.fp32_residual_connection and self.pipeline_dtype is not None:
            if self.pipeline_dtype != torch.float:
                log_single_rank(
                    logger,
                    logging.WARNING,
                    f"fp32_residual_connection is enabled, overriding pipeline_dtype "
                    f"from {self.pipeline_dtype} to torch.float to match the "
                    f"residual stream dtype between pipeline stages.",
                )
            self.pipeline_dtype = torch.float

        if self.fp16 and self.bf16:
            raise ValueError(
                f"Only one of self.fp16: {self.fp16} and self.bf16 {self.bf16} should be True."
            )

        if self.gdp_num_householder < 1:
            raise ValueError(
                f"gdp_num_householder must be positive, got {self.gdp_num_householder}."
            )

        if self.gdp_g_clamp_value is not None and (
            not math.isfinite(self.gdp_g_clamp_value) or self.gdp_g_clamp_value <= 0
        ):
            raise ValueError("gdp_g_clamp_value must be finite and positive when set.")

        # Apply BF16 matmul precision setting if needed
        if self.bf16 and self.disable_bf16_reduced_precision_matmul:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        if self.num_attention_heads % self.tensor_model_parallel_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a multiple of "
                f"tensor_model_parallel_size ({self.tensor_model_parallel_size})."
            )

        if self.ffn_hidden_size is None:
            self.ffn_hidden_size = 4 * self.hidden_size

        if self.kv_channels is None:
            self.kv_channels = self.hidden_size // self.num_attention_heads

        if self.num_query_groups is None:
            self.num_query_groups = self.num_attention_heads

        if self.gated_attention_proj_granularity not in ('elementwise', 'headwise'):
            raise ValueError(
                "gated_attention_proj_granularity must be either 'elementwise' or 'headwise', "
                f"got {self.gated_attention_proj_granularity!r}."
            )
        if self.gated_attention_proj_granularity == 'headwise' and not self.multi_latent_attention:
            raise ValueError(
                "Regular attention does not support headwise "
                "gated_attention_proj_granularity; use 'elementwise'."
            )
        if self.attention_output_gate_fusion:
            if not self.attention_output_gate:
                raise ValueError("attention_output_gate_fusion requires attention_output_gate.")
            if self.gated_attention_proj_granularity != 'elementwise':
                raise ValueError(
                    "attention_output_gate_fusion supports only "
                    "gated_attention_proj_granularity='elementwise', got "
                    f"{self.gated_attention_proj_granularity!r}."
                )
            if not self.multi_latent_attention:
                raise ValueError(
                    "attention_output_gate_fusion is currently supported only with "
                    "multi_latent_attention."
                )
            from megatron.core.fusions.fused_attention_output_gate import HAVE_TRITON

            if not HAVE_TRITON:
                raise ValueError(
                    "attention_output_gate_fusion requires Triton >= 3.0 "
                    "(triton.language.extra.libdevice)."
                )

        if self.num_query_groups > 0 and self.num_attention_heads % self.num_query_groups != 0:
            raise ValueError(
                f"num_query_groups ({self.num_query_groups}) must be a divisor of "
                f"num_attention_heads ({self.num_attention_heads})."
            )

        if (
            self.num_query_groups % self.tensor_model_parallel_size != 0
            and self.tensor_model_parallel_size % self.num_query_groups != 0
        ):
            raise ValueError(
                f"num_query_groups ({self.num_query_groups}) must be a multiple or divisor of "
                f"tensor_model_parallel_size ({self.tensor_model_parallel_size})."
            )

        if self.head_wise_attn_gate:
            tp = self.tensor_model_parallel_size
            if self.attention_output_gate:
                raise ValueError(
                    "head_wise_attn_gate and attention_output_gate cannot both be enabled "
                    "(incompatible linear_qkv row layouts)."
                )
            if self.num_attention_heads % tp != 0:
                raise ValueError(
                    f"head_wise_attn_gate requires num_attention_heads "
                    f"({self.num_attention_heads}) divisible by tp ({tp})."
                )
            # The gate peel-off in SelfAttention runs before the
            # num_query_groups < world_size AllGather+reslice fallback, so the
            # gate cannot ride that path without over-taking V/K rows.
            if self.num_query_groups < tp:
                raise ValueError(
                    f"head_wise_attn_gate requires num_query_groups "
                    f"({self.num_query_groups}) >= tp ({tp})."
                )
            # TE FP8/FP4 GEMM requires per-partition output dim aligned to
            # 16/32. attention_output_gate's wider gate gets this for free;
            # head_wise's num_attention_heads-row increment can mis-align.
            if self.fp8 is not None or self.fp4 is not None:
                align = 32 if self.fp4 is not None else 16
                linear_qkv_out_dim = (
                    self.kv_channels * self.num_attention_heads
                    + 2 * self.kv_channels * self.num_query_groups
                    + self.num_attention_heads
                )
                per_partition = linear_qkv_out_dim // tp
                if per_partition % align != 0:
                    fp_name = "fp4" if self.fp4 is not None else "fp8"
                    raise ValueError(
                        f"head_wise_attn_gate under {fp_name} requires per-partition "
                        f"linear_qkv output dim ({per_partition}) to be a multiple of "
                        f"{align}; got num_attention_heads={self.num_attention_heads}, "
                        f"num_query_groups={self.num_query_groups}, "
                        f"kv_channels={self.kv_channels}, tp={tp}."
                    )
        if self.gdn_kernel_backend not in {"transformer_engine", "fla", "torch"}:
            raise ValueError(
                "gdn_kernel_backend must be one of {'transformer_engine', 'fla', 'torch'}, "
                f"got {self.gdn_kernel_backend!r}."
            )

        if is_gated_delta_net_variant(self.experimental_attention_variant):
            if (
                self.experimental_attention_variant != "kda"
                and self.deterministic_mode
                and self.gdn_kernel_backend != "torch"
            ):
                raise ValueError(
                    "deterministic_mode=True requires gdn_kernel_backend='torch' for "
                    "Gated DeltaNet."
                )

            # gdn2 may also be enabled for GDN layers built via the hybrid layer pattern
            # symbol 'G', where linear_attention_freq is unused; the GPT experimental
            # attention route raises a clear error downstream if it is missing.
            if self.experimental_attention_variant == "gdn" and not self.is_hybrid_model:
                assert (
                    self.linear_attention_freq is not None
                ), "linear_attention_freq must be set for linear gdn."

        if self.experimental_attention_variant is not None:
            self.experimental_attention_variant = normalize_experimental_attention_variant(
                self.experimental_attention_variant
            )

        if self.use_transformer_engine_op_fuser and self.moe_grouped_gemm:
            self.moe_use_grouped_tensor = True

        if self.moe_use_grouped_tensor and not self.moe_grouped_gemm:
            raise ValueError("moe_use_grouped_tensor=True requires moe_grouped_gemm=True.")

        if self.cp_partition_mode not in ("zigzag", "contiguous"):
            raise ValueError(f"Unsupported cp_partition_mode: {self.cp_partition_mode}")

        if self.cp_partition_mode == "contiguous" and (
            self.context_parallel_size > 1 or self.dynamic_context_parallel
        ):
            if self.sequence_packing_scheduler is None and not (
                self.experimental_attention_variant == "dsv4_hybrid"
                and not self.dynamic_context_parallel
            ):
                raise ValueError(
                    "cp_partition_mode='contiguous' with context parallelism requires THD "
                    "inputs from a sequence_packing_scheduler; BSHD inputs are not supported. "
                    "The legacy non-scheduler CP batch slicing path only supports zigzag layout."
                )
            # Static DSv4 callers may supply THD metadata directly (main #7469).
            # CSA validates the actual input format at runtime and still rejects SBHD CP.
            if (
                (self.mtp_num_layers or 0) > 0
                and self.tensor_model_parallel_size > 1
                and self.sequence_parallel
            ):
                raise ValueError(
                    "MTP with tensor_model_parallel_size > 1, sequence_parallel=True, and "
                    "cp_partition_mode='contiguous' has a known token-side padding-mask layout "
                    "bug. This combination is temporarily unsupported and will be fixed in a "
                    "follow-up change."
                )

        if has_context_parallelism:
            if self.cp_partition_mode == "contiguous":
                if (
                    self.multi_latent_attention
                    and self.experimental_attention_variant != "dsv4_hybrid"
                ):
                    raise ValueError(
                        "cp_partition_mode='contiguous' is not supported with "
                        "multi_latent_attention outside dsv4_hybrid."
                    )
                if self.experimental_attention_variant != "dsv4_hybrid" and not (
                    is_gated_delta_net_variant(self.experimental_attention_variant)
                ):
                    raise ValueError(
                        "cp_partition_mode='contiguous' with context parallelism currently "
                        "requires experimental_attention_variant to be 'dsv4_hybrid', 'gdn', "
                        "or 'kda'."
                    )
                if (
                    is_gated_delta_net_variant(self.experimental_attention_variant)
                    and self.linear_cp_mode == "headwise"
                ):
                    raise ValueError(
                        "cp_partition_mode='contiguous' is incompatible with "
                        "GDN-family linear_cp_mode='headwise'."
                    )
                if self.experimental_attention_variant == "gdn2":
                    # GDN2 always runs headwise CP; see linear_cp_mode.
                    raise ValueError(
                        "cp_partition_mode='contiguous' is incompatible with "
                        "experimental_attention_variant='gdn2', which supports only headwise CP."
                    )
            elif self.cp_partition_mode == "zigzag":
                if self.experimental_attention_variant == "dsv4_hybrid":
                    raise ValueError(
                        "DSv4 Hybrid with context parallelism requires "
                        "cp_partition_mode='contiguous'."
                    )

        if self.dsa_cp_balance_indexer and self.experimental_attention_variant != "dsv4_hybrid":
            # The flag is consumed only by the CSA indexer; on any other model the
            # data-step prebuild would burn per-microbatch host syncs for nothing.
            raise ValueError(
                "dsa_cp_balance_indexer requires " "experimental_attention_variant='dsv4_hybrid'."
            )

        # Normalize the deprecated DSv4 kernel switch only after all deprecated attention
        # selectors have been folded into experimental_attention_variant, and immediately
        # before the centralized attention-variant validation consumes dsa_kernel_backend.
        if self.apply_dsa_kernel_fusion is not None:
            if self.experimental_attention_variant != "dsv4_hybrid":
                log_single_rank(
                    logger,
                    logging.WARNING,
                    "apply_dsa_kernel_fusion is deprecated and ignored outside "
                    "experimental_attention_variant='dsv4_hybrid'; use dsa_kernel_backend "
                    "instead.",
                )
            else:
                legacy_backend = _legacy_dsa_kernel_backend(
                    self.dsa_kernel_backend, self.apply_dsa_kernel_fusion
                )
                log_single_rank(
                    logger,
                    logging.WARNING,
                    "apply_dsa_kernel_fusion is deprecated and will be removed in a future "
                    f"release; use dsa_kernel_backend={legacy_backend!r} instead.",
                )
                self.dsa_kernel_backend = legacy_backend

        if self.dsa_indexer_weights_proj_output_dtype not in ("bf16", "fp32"):
            raise ValueError(
                "dsa_indexer_weights_proj_output_dtype must be either 'bf16' or 'fp32', got "
                f"{self.dsa_indexer_weights_proj_output_dtype!r}."
            )
        if (
            self.dsa_indexer_weights_proj_use_quantization
            and self.dsa_indexer_weights_proj_output_dtype == "fp32"
        ):
            raise ValueError(
                "dsa_indexer_weights_proj_output_dtype='fp32' requires "
                "dsa_indexer_weights_proj_use_quantization=False because quantized "
                "TELinear does not guarantee a true-FP32 output for this projection."
            )
        if (
            self.dsa_indexer_weights_proj_output_dtype == "fp32"
            and self.dsa_kernel_backend == "cudnn"
            and self.dsa_indexer_kpool <= 1
        ):
            raise ValueError(
                "dsa_indexer_weights_proj_output_dtype='fp32' is not supported by "
                "dsa_kernel_backend='cudnn' for per-token DSA, which requires a BF16 indexer "
                "weights tensor. The PyTorch KPool scorer (dsa_indexer_kpool > 1 without "
                "dsa_indexer_scorer_backend='cudnn') does not use it; use KPool or "
                "dsa_kernel_backend='tilelang'/'none'."
            )

        if self.dsa_cp_balance_indexer:
            # Startup preconditions for the flag to be meaningful. The per-pack verdict in
            # cp_balanced_indexer does the actual routing; ineligible packs take the
            # contiguous reference path. The alignment setting is intentionally absent
            # here because it is only a capacity-rounding policy, not proof that the
            # current pack's sequence boundaries are zigzag-representable.
            # Evaluated after the deprecated apply_dsa_kernel_fusion switch is folded
            # into dsa_kernel_backend above, so the predicate sees the final backend.
            from megatron.core.transformer.experimental_attention_variant.dsa_kernels import (
                use_fused_dsa_kernels,
            )

            if not use_fused_dsa_kernels(self):
                raise ValueError(
                    "dsa_cp_balance_indexer requires the fused DSA indexer backend "
                    "(dsa_kernel_backend != 'none' and attention_backend != unfused): "
                    "the balanced zigzag scorer is fused-only."
                )
            if not (self.context_parallel_size > 1 or self.dynamic_context_parallel):
                raise ValueError(
                    "dsa_cp_balance_indexer requires active context parallelism "
                    "(context_parallel_size > 1 or dynamic_context_parallel=True)."
                )
            ratios = self.csa_compress_ratios or []
            if self.csa_dense_mode or 4 not in ratios:
                raise ValueError(
                    "dsa_cp_balance_indexer requires a DSA indexer to exist: "
                    "CompressedSparseAttention builds one only for compress-ratio-4 "
                    "layers with csa_dense_mode=False "
                    f"(csa_dense_mode={self.csa_dense_mode}, "
                    f"csa_compress_ratios={self.csa_compress_ratios}). Without one the "
                    "flag would only add per-microbatch prebuild work."
                )

        shared_components = self.mtp_repeated_layer_shared_components
        if shared_components is not None and not isinstance(shared_components, list):
            raise ValueError("mtp_repeated_layer_shared_components must be a list or None.")
        if shared_components is not None:
            allowed_components = {"latent_kv", "sparse_attention_index"}
            if any(not isinstance(component, str) for component in shared_components):
                raise ValueError(
                    "mtp_repeated_layer_shared_components entries must be strings; supported "
                    "components are 'latent_kv' and 'sparse_attention_index'."
                )
            if len(shared_components) != len(set(shared_components)):
                raise ValueError(
                    "mtp_repeated_layer_shared_components must not contain duplicate components."
                )
            unknown_components = set(shared_components) - allowed_components
            if unknown_components:
                raise ValueError(
                    "Unsupported mtp_repeated_layer_shared_components "
                    f"{sorted(unknown_components)}; supported components are "
                    f"{sorted(allowed_components)}."
                )

        if shared_components:
            if self.experimental_attention_variant != "dsa":
                raise ValueError(
                    "mtp_repeated_layer_shared_components currently requires "
                    "experimental_attention_variant='dsa'."
                )
            if not self.mtp_use_repeated_layer:
                raise ValueError(
                    "mtp_repeated_layer_shared_components requires mtp_use_repeated_layer=True."
                )
            if self.mtp_num_layers is None or self.mtp_num_layers <= 1:
                raise ValueError(
                    "mtp_repeated_layer_shared_components requires mtp_num_layers > 1."
                )

        if is_gated_delta_net_variant(self.experimental_attention_variant):
            if not self.is_hybrid_model:
                assert (
                    self.linear_attention_freq is not None
                ), "linear_attention_freq must be set for linear attention."
                if self.pad_packed_seq_alignment is not None:
                    tail_policy = self.thd_tail_padding_policy or 'append_dummy_seq'
                    assert tail_policy == 'append_dummy_seq', (
                        "GDN-family attention with pad_packed_seq_alignment requires "
                        "thd_tail_padding_policy='append_dummy_seq'."
                    )

            # Required by both standalone GDN and hybrid KDA layers.
            assert (
                self.linear_conv_kernel_dim is not None
            ), "linear_conv_kernel_dim must be set for a GDN-family layer."
            assert (
                self.linear_key_head_dim is not None
            ), "linear_key_head_dim must be set for a GDN-family layer."
            assert (
                self.linear_value_head_dim is not None
            ), "linear_value_head_dim must be set for a GDN-family layer."
            assert (
                self.linear_num_key_heads is not None
            ), "linear_num_key_heads must be set for a GDN-family layer."
            assert (
                self.linear_num_value_heads is not None
            ), "linear_num_value_heads must be set for a GDN-family layer."

            if self.experimental_attention_variant == "kda":
                if self.linear_num_key_heads != self.linear_num_value_heads:
                    raise ValueError("KDA requires equal key and value head counts.")
                if self.linear_key_head_dim != self.linear_value_head_dim:
                    raise ValueError("KDA requires equal key and value head dimensions.")
                if self.kda_f_lora_rank is not None and self.kda_f_lora_rank <= 0:
                    raise ValueError(
                        f"KDA requires kda_f_lora_rank > 0, got {self.kda_f_lora_rank}."
                    )
                if self.kda_gate_lora_rank is not None and self.kda_gate_lora_rank <= 0:
                    raise ValueError(
                        "KDA requires kda_gate_lora_rank > 0, " f"got {self.kda_gate_lora_rank}."
                    )
                if self.kda_safe_gate:
                    if self.kda_lower_bound is None:
                        raise ValueError("KDA requires kda_lower_bound when kda_safe_gate=True.")
                    if not (-5.0 <= self.kda_lower_bound < 0.0):
                        raise ValueError(
                            "KDA requires kda_lower_bound to be in [-5, 0) "
                            "when kda_safe_gate=True."
                        )

            if (
                self.experimental_attention_variant == "gdn2"
                and has_context_parallelism
                and self.linear_cp_mode != "headwise"
            ):
                raise ValueError("GDN2 context parallelism requires linear_cp_mode='headwise'.")
            assert self.linear_num_value_heads % self.linear_num_key_heads == 0, (
                f"linear_num_value_heads ({self.linear_num_value_heads}) must be a multiple of "
                f"linear_num_key_heads ({self.linear_num_key_heads})."
            )
            if (
                self.experimental_attention_variant == "kda" or has_context_parallelism
            ) and self.linear_cp_mode not in ("headwise", "chunkwise"):
                raise ValueError(
                    f"linear_cp_mode must be either 'headwise' or 'chunkwise', "
                    f"got {self.linear_cp_mode!r}."
                )
            if self.gdn_conv_pad_alignment is not None:
                assert self.gdn_conv_pad_alignment > 0, (
                    f"gdn_conv_pad_alignment must be positive when set, "
                    f"got {self.gdn_conv_pad_alignment}."
                )

            if has_context_parallelism:
                if self.experimental_attention_variant == "gdn2" and self.dynamic_context_parallel:
                    raise ValueError(
                        "experimental_attention_variant='gdn2' does not support "
                        "dynamic_context_parallel=True: GDN2 shards heads over the static CP "
                        "group and does not follow the per-microbatch CP group."
                    )
                if self.gdn_conv_pad_alignment is not None:
                    assert self.linear_cp_mode != "chunkwise", (
                        "gdn_conv_pad_alignment is incompatible with "
                        "linear_cp_mode='chunkwise' with context parallelism. "
                        "Padding chunk-local GDN causal-conv inputs can change later "
                        "chunk numerics."
                    )
            # Check tensor parallelism compatibility. Headwise CP splits linear-attention heads
            # across CP ranks; chunkwise CP keeps all TP-local heads on each CP rank. GDN2 has no
            # chunkwise path and always splits its heads across CP ranks.
            linear_head_parallel_size = self.tensor_model_parallel_size
            if self.context_parallel_size > 1 and (
                self.linear_cp_mode == "headwise" or self.experimental_attention_variant == "gdn2"
            ):
                linear_head_parallel_size *= self.context_parallel_size
            assert self.linear_num_key_heads % linear_head_parallel_size == 0, (
                f"{self.linear_num_key_heads=} must be a multiple of "
                f"{linear_head_parallel_size=} for {self.linear_cp_mode=} "
                f"and {self.experimental_attention_variant=}."
            )
            assert self.linear_num_value_heads % linear_head_parallel_size == 0, (
                f"{self.linear_num_value_heads=} must be a multiple of "
                f"{linear_head_parallel_size=} for {self.linear_cp_mode=} "
                f"and {self.experimental_attention_variant=}."
            )
        if self.dsa_indexer_topk_backend not in ("cudnn", "deepselect"):
            raise ValueError(
                "dsa_indexer_topk_backend must be 'cudnn' or 'deepselect', "
                f"got {self.dsa_indexer_topk_backend!r}."
            )
        if self.dsa_indexer_topk_backend == "deepselect" and (
            self.experimental_attention_variant != "dsa" or self.dsa_kernel_backend != "cudnn"
        ):
            raise ValueError(
                "dsa_indexer_topk_backend='deepselect' replaces the top-k of the cuDNN fused DSA "
                "indexer and requires experimental_attention_variant='dsa' with "
                f"dsa_kernel_backend='cudnn', got {self.experimental_attention_variant!r} and "
                f"{self.dsa_kernel_backend!r}."
            )
        if not (
            math.isfinite(self.dsa_cudnn_topk_scratch_gib) and self.dsa_cudnn_topk_scratch_gib > 0
        ):
            raise ValueError(
                "dsa_cudnn_topk_scratch_gib must be a positive number of GiB, "
                f"got {self.dsa_cudnn_topk_scratch_gib!r}."
            )
        if (
            self.loop_gtp_recompute_prefetch
            or self.loop_rebuild_r2_kv
            or self.dsa_checkpoint_indexer_policy != "default"
        ):
            self._validate_glm_dsa_recompute(standard_glm)
        if self.dsa_indexer_scorer_backend not in (None, "torch", "cudnn", "deepgemm"):
            raise ValueError(
                "dsa_indexer_scorer_backend must be unset, 'torch', 'cudnn' or 'deepgemm', "
                f"got {self.dsa_indexer_scorer_backend!r}."
            )
        if self.dsa_indexer_scorer_backend == "deepgemm" and (
            self.experimental_attention_variant != "dsa" or self.dsa_kernel_backend != "cudnn"
        ):
            raise ValueError(
                "dsa_indexer_scorer_backend='deepgemm' replaces the MXFP8 scorer of the cuDNN "
                "fused DSA indexer and requires experimental_attention_variant='dsa' with "
                f"dsa_kernel_backend='cudnn', got {self.experimental_attention_variant!r} and "
                f"{self.dsa_kernel_backend!r}."
            )
        if self.experimental_attention_variant == "dsa":
            _validate_dsa_kernel_backend_dependencies(self.dsa_kernel_backend)
            if self.add_bias_linear:
                raise ValueError(
                    "DSA uses AbsorbedMLASelfAttention, which requires add_bias_linear=False. "
                    "Disable linear bias for DSA configs."
                )
            if self.dsa_indexer_topk_freq < 1:
                raise ValueError(
                    f"dsa_indexer_topk_freq must be positive, got {self.dsa_indexer_topk_freq}."
                )
            if self.dsa_indexer_precision not in ("bf16", "mxfp8"):
                raise ValueError(
                    "dsa_indexer_precision must be 'bf16' or 'mxfp8', "
                    f"got {self.dsa_indexer_precision!r}."
                )
            if self.dsa_indexer_precision == "mxfp8":
                # Static requirements of the cuDNN MXFP8 dense indexer scorer. The SM100+
                # device and the installed frontend's MXFP8 API are checked at the first
                # scorer call, since config validation can run without a GPU.
                from megatron.core.transformer.experimental_attention_variant.dsa_kernels import (
                    use_fused_dsa_kernels,
                )

                if self.dsa_kernel_backend != "cudnn":
                    raise ValueError(
                        "dsa_indexer_precision='mxfp8' for DSA requires "
                        f"dsa_kernel_backend='cudnn', got {self.dsa_kernel_backend!r}."
                    )
                if not use_fused_dsa_kernels(self):
                    raise ValueError(
                        "dsa_indexer_precision='mxfp8' for DSA requires the fused DSA kernels "
                        "(attention_backend != unfused); the unfused path scores the indexer "
                        "in BF16 only."
                    )
                if self.dsa_indexer_head_dim != 128 or self.dsa_indexer_n_heads not in (32, 64):
                    raise ValueError(
                        "dsa_indexer_precision='mxfp8' for DSA requires dsa_indexer_head_dim=128 "
                        "and dsa_indexer_n_heads of 32 or 64, got "
                        f"head_dim={self.dsa_indexer_head_dim}, "
                        f"n_heads={self.dsa_indexer_n_heads}."
                    )
                if not self.dsa_indexer_use_sparse_loss:
                    raise ValueError(
                        "dsa_indexer_precision='mxfp8' for DSA supports only the sparse "
                        "indexer loss; set dsa_indexer_use_sparse_loss=True."
                    )
                if self.dsa_indexer_weights_proj_output_dtype != "bf16":
                    raise ValueError(
                        "dsa_indexer_precision='mxfp8' for DSA requires BF16 indexer weights; "
                        "set dsa_indexer_weights_proj_output_dtype='bf16'."
                    )
                if self.dsa_indexer_kpool > 1:
                    raise ValueError(
                        "dsa_indexer_precision='mxfp8' for DSA is the per-token cuDNN dense "
                        "scorer; KPool selection (dsa_indexer_kpool > 1) bypasses it. Use "
                        "dsa_indexer_kpool_use_quantization for quantized KPool scoring."
                    )
            if self.dsa_indexer_scorer_backend == "deepgemm":
                if self.dsa_indexer_kpool > 1:
                    raise ValueError(
                        "dsa_indexer_scorer_backend='deepgemm' is the per-token MXFP8 "
                        "scorer and does not apply to KPool selection "
                        "(dsa_indexer_kpool > 1); use 'torch' or 'cudnn'."
                    )
                if self.dsa_indexer_precision != "mxfp8":
                    raise ValueError(
                        "dsa_indexer_scorer_backend='deepgemm' is the MXFP8 selection scorer; "
                        "set dsa_indexer_precision='mxfp8', got "
                        f"{self.dsa_indexer_precision!r}."
                    )
                if self.deterministic_mode:
                    raise ValueError(
                        "dsa_indexer_scorer_backend='deepgemm' does not support "
                        "deterministic_mode: BF16 logits and DeepSelect do not keep the "
                        "lowest-index ties of the deterministic top-k; use "
                        "dsa_indexer_scorer_backend='cudnn'."
                    )
            if self.dsa_indexer_skip_topk_offset < 0:
                raise ValueError(
                    "dsa_indexer_skip_topk_offset must be non-negative, got "
                    f"{self.dsa_indexer_skip_topk_offset}."
                )
            if self.dsa_indexer_reuse_checkpoint_topk:
                from megatron.core.transformer.experimental_attention_variant.dsa_kernels import (
                    use_fused_dsa_kernels,
                )

                if self.dsa_kernel_backend != "cudnn":
                    raise ValueError(
                        "dsa_indexer_reuse_checkpoint_topk requires dsa_kernel_backend='cudnn', "
                        f"got {self.dsa_kernel_backend!r}."
                    )
                if not use_fused_dsa_kernels(self):
                    raise ValueError(
                        "dsa_indexer_reuse_checkpoint_topk requires the fused DSA kernels "
                        "(attention_backend != unfused); otherwise the replay always reruns the "
                        "dense indexer."
                    )
                if self.overlap_moe_expert_parallel_comm and self.recompute_granularity == "full":
                    raise ValueError(
                        "dsa_indexer_reuse_checkpoint_topk does not support full recompute with "
                        "overlap_moe_expert_parallel_comm: that schedule replays layers without "
                        "the DSA checkpoint phase wrapper, so no top-k can be reused."
                    )
                indexer_loss_on = (self.dsa_indexer_loss_coeff or 0.0) > 0
                if indexer_loss_on and not self.dsa_indexer_use_sparse_loss:
                    raise ValueError(
                        "dsa_indexer_reuse_checkpoint_topk with the indexer loss on "
                        "(dsa_indexer_loss_coeff > 0) requires the sparse indexer loss: set "
                        "dsa_indexer_use_sparse_loss=True, or dsa_indexer_loss_coeff=0 for a "
                        "frozen indexer."
                    )
                # KPool never reuses a checkpoint's top-k, with the loss on or off.
                if self.dsa_indexer_kpool > 1:
                    raise ValueError(
                        "dsa_indexer_reuse_checkpoint_topk does not support KPool selection "
                        f"(dsa_indexer_kpool > 1), got dsa_indexer_kpool={self.dsa_indexer_kpool}."
                    )
                # TE keeps a per-module recompute stash for delayed scaling, which a custom
                # recipe (FP8 or FP4) can also carry.
                stateful_recipe = None
                if self.fp8 and self.fp8_recipe in ("delayed", "custom"):
                    stateful_recipe = f"fp8_recipe='{Fp8Recipe(self.fp8_recipe).value}'"
                elif self.fp4 and self.fp4_recipe == "custom":
                    stateful_recipe = "fp4_recipe='custom'"
                if (
                    not indexer_loss_on
                    and stateful_recipe is not None
                    and (
                        self.dsa_indexer_qk_proj_use_quantization
                        or self.dsa_indexer_weights_proj_use_quantization
                    )
                ):
                    raise ValueError(
                        "dsa_indexer_reuse_checkpoint_topk with a frozen indexer "
                        "(dsa_indexer_loss_coeff <= 0) does not support quantized indexer "
                        f"projections with {stateful_recipe}: the replay skips those "
                        "projections, so Transformer Engine's delayed-scaling recompute stash "
                        "of their first call is never consumed. Use a recipe without delayed "
                        "scaling (e.g. mxfp8), or disable "
                        "dsa_indexer_qk_proj_use_quantization and "
                        "dsa_indexer_weights_proj_use_quantization."
                    )
                if self.dsa_indexer_topk_freq <= 1:
                    raise ValueError(
                        "dsa_indexer_reuse_checkpoint_topk reuses top-k through cross-layer "
                        "sharing and requires dsa_indexer_topk_freq > 1, got "
                        f"{self.dsa_indexer_topk_freq}."
                    )
            if has_context_parallelism:
                cp_comm_types = (
                    self.cp_comm_type
                    if isinstance(self.cp_comm_type, list)
                    else [self.cp_comm_type]
                )
                assert all(
                    cp_comm_type is not None
                    and cp_comm_type.replace("_", "").lower() == "allgather"
                    for cp_comm_type in cp_comm_types
                ), (
                    "DSAttention context parallelism currently supports "
                    "cp_comm_type=allgather only."
                )
            if self.dsa_indexer_kpool < 1:
                raise ValueError(
                    f"dsa_indexer_kpool must be positive, got {self.dsa_indexer_kpool}."
                )
            if self.dsa_indexer_hf_scoring and (
                self.dsa_indexer_kpool <= 1
                or self.dsa_indexer_weights_proj_output_dtype != "bf16"
                or not self.dsa_indexer_scoring_relu
            ):
                raise ValueError(
                    "dsa_indexer_hf_scoring requires KPool > 1, BF16 projection output "
                    "and ReLU scoring."
                )
            if self.dsa_indexer_kpool > 1:
                if self.dsa_indexer_topk is None:
                    raise ValueError(
                        "dsa_indexer_topk must be set when dsa_indexer_kpool is greater than 1."
                    )
                if self.dsa_indexer_topk < 1:
                    raise ValueError(
                        "dsa_indexer_topk must be positive"
                        " when dsa_indexer_kpool is greater than 1."
                    )
                if self.dsa_indexer_topk % self.dsa_indexer_kpool != 0:
                    raise ValueError(
                        "dsa_indexer_topk must be divisible"
                        " by dsa_indexer_kpool for pool selection; "
                        f"got topk={self.dsa_indexer_topk}, kpool={self.dsa_indexer_kpool}."
                    )
            if self.dsa_indexer_kpool > 1 and self.dsa_indexer_mode == "simplified":
                # The simplified (GQA) indexer has no pool code; without this rule a KPool
                # config with a frozen indexer would be accepted and KPool silently ignored.
                raise ValueError(
                    "dsa_indexer_mode='simplified' does not support KPool selection "
                    "(dsa_indexer_kpool > 1): the simplified indexer has no pool compression, "
                    "so the pools would be silently ignored; got "
                    f"dsa_indexer_kpool={self.dsa_indexer_kpool}."
                )
            if self.dsa_indexer_kpool > 1 and (self.dsa_indexer_loss_coeff or 0.0) > 0:
                # A positive coefficient trains the KPool indexer with the sparse pool-level
                # loss. The remaining trainable-KPool rules (full_iteration CUDA graphs and
                # recompute that replays the selection) are checked once those options are
                # final, below.
                if not self.dsa_indexer_use_sparse_loss:
                    raise ValueError(
                        "DSA indexer loss is not supported with kpool selection unless it is "
                        "the sparse pool-level loss: set dsa_indexer_use_sparse_loss=True to "
                        "train the KPool indexer, dsa_indexer_loss_coeff=0 to keep it frozen, "
                        "or dsa_indexer_kpool=1."
                    )
                if self.dsa_indexer_kpool_use_quantization:
                    raise ValueError(
                        "A trainable KPool indexer (dsa_indexer_kpool > 1 with "
                        "dsa_indexer_loss_coeff > 0) does not support FP8 KPool scoring "
                        "(dsa_indexer_kpool_use_quantization): its E4M3 round trip has no "
                        "defined training gradient."
                    )
            if self.dsa_indexer_scorer_backend == "torch" and self.dsa_indexer_kpool <= 1:
                raise ValueError(
                    "dsa_indexer_scorer_backend='torch' is the PyTorch KPool scorer and "
                    "applies only to KPool selection (dsa_indexer_kpool > 1), got "
                    f"dsa_indexer_kpool={self.dsa_indexer_kpool}."
                )
            if self.dsa_indexer_scorer_backend == "cudnn" and self.dsa_indexer_kpool > 1:
                if self.dsa_kernel_backend != "cudnn":
                    raise ValueError(
                        "KPool selection with dsa_indexer_scorer_backend='cudnn' needs "
                        f"dsa_kernel_backend='cudnn', got {self.dsa_kernel_backend!r}."
                    )
                if not self.dsa_indexer_scoring_relu:
                    raise ValueError(
                        "KPool selection with dsa_indexer_scorer_backend='cudnn' needs ReLU "
                        "scoring (dsa_indexer_scoring_relu=True), as the cuDNN indexer "
                        "kernel does."
                    )
                from megatron.core.transformer.experimental_attention_variant.dsa_kernels import (
                    use_fused_dsa_kernels,
                )

                if not use_fused_dsa_kernels(self):
                    raise ValueError(
                        "KPool selection with dsa_indexer_scorer_backend='cudnn' needs the "
                        "fused DSA kernels; attention_backend='unfused' disables them."
                    )
                if self.dsa_indexer_kpool_use_quantization:
                    raise ValueError(
                        "KPool selection with dsa_indexer_scorer_backend='cudnn' scores BF16 "
                        "inputs and does not support FP8 KPool scoring "
                        "(dsa_indexer_kpool_use_quantization)."
                    )
                if (
                    self.dsa_indexer_weights_proj_output_dtype == "fp32"
                    and not self.dsa_indexer_hf_scoring
                ):
                    raise ValueError(
                        "KPool selection with dsa_indexer_scorer_backend='cudnn' needs BF16 "
                        "indexer head weights; dsa_indexer_weights_proj_output_dtype='fp32' "
                        "would be rounded to BF16. Use "
                        "dsa_indexer_weights_proj_output_dtype='bf16'."
                    )
        elif self.experimental_attention_variant == "dsv4_hybrid":
            if self.dsa_indexer_precision not in ("bf16", "mxfp8"):
                raise ValueError(
                    "dsa_indexer_precision must be 'bf16' or 'mxfp8', "
                    f"got {self.dsa_indexer_precision!r}"
                )
            assert self.multi_latent_attention, "DSv4 Hybrid requires multi_latent_attention."
            assert self.csa_compress_ratios is not None, "csa_compress_ratios must be set"
            mtp_layers = self.mtp_num_layers or 0
            # Minimum length is num_layers + mtp_num_layers (the GPT path uses exactly this,
            # where mtp_num_layers == #MTP transformer layers). On HybridModel an MTP "depth"
            # can expand to MULTIPLE hybrid layers, so mtp_num_layers (= depth count) undercounts
            # the real MTP layers and csa_compress_ratios must be at least long enough to index
            # every MTP attention layer (num_layers + layer_number - 1). Hence ">=", not "==".
            expected_len = self.num_layers + mtp_layers
            assert len(self.csa_compress_ratios) >= expected_len, (
                f"csa_compress_ratios length ({len(self.csa_compress_ratios)}) must be at least "
                f"num_layers + mtp_num_layers ({self.num_layers} + {mtp_layers} = {expected_len})"
            )
            assert all(
                ratio in [0, 4, 128] for ratio in self.csa_compress_ratios
            ), "csa_compress_ratios must be 0, 4, or 128"
            assert (
                self.tensor_model_parallel_size == 1
            ), "DSv4 Hybrid Attention only supports TP size 1."
            if self.context_parallel_size > 1 and self.attention_cp_layout != "contiguous":
                raise ValueError(
                    "DSv4 context parallelism requires attention_cp_layout='contiguous'."
                )
            if self.dynamic_context_parallel and not self.dsa_cp_balance_indexer:
                # NOTE(nightly-sync 26_10_2026): main rejects DSv4 + dynamic CP outright
                # ("not supported yet"), but dev has since implemented it for the balanced
                # zigzag indexer: the dsa_cp_balance_indexer precondition above accepts
                # ``dynamic_context_parallel=True`` as a valid CP activation. Scoping the
                # rejection to the unbalanced path keeps main's guard for the configurations
                # it was written for while preserving dev's support, so both sides' tests
                # hold -- test_dsv4_hybrid_attention.py::
                # test_config_rejects_dynamic_context_parallel (main, no balanced indexer)
                # and test_cp_balanced_indexer_layout.py::
                # test_balanced_config_accepts_dynamic_context_parallelism (dev).
                raise ValueError("DSv4 dynamic context parallelism is not supported yet.")
            assert not self.qk_clip, "QK clipping is not supported with DSv4 Hybrid Attention."
            self.hetereogenous_dist_checkpoint = True

            uses_ratio4_indexer = 4 in self.csa_compress_ratios and not self.csa_dense_mode
            indexer_loss_enabled = (self.dsa_indexer_loss_coeff or 0.0) > 0
            uses_mxfp8_indexer = uses_ratio4_indexer and self.dsa_indexer_precision == "mxfp8"
            if uses_mxfp8_indexer and self.dsa_kernel_backend != "cudnn":
                raise ValueError("MXFP8 DSA indexer precision requires dsa_kernel_backend='cudnn'")

            if self.dsa_kernel_backend == "tilelang":
                raise ValueError(
                    "dsv4_hybrid does not support dsa_kernel_backend='tilelang'; use 'cudnn' "
                    "for fused CSA kernels or 'none' for the PyTorch fallback."
                )
            _validate_dsa_kernel_backend_dependencies(self.dsa_kernel_backend)

            if self.dsa_kernel_backend == "cudnn":
                sm = torch.cuda.get_device_capability()
                assert sm[0] >= 9, (
                    f"dsa_kernel_backend='cudnn' requires SM90+ (Hopper or later), "
                    f"but current device has compute capability {sm[0]}.{sm[1]}."
                )
                if uses_mxfp8_indexer:
                    if sm[0] < 10:
                        raise ValueError("MXFP8 compact DSA indexer requires SM100 or later")
                    if self.dsa_indexer_n_heads != 64 or self.dsa_indexer_head_dim != 128:
                        raise ValueError(
                            "MXFP8 compact DSA indexer requires dsa_indexer_n_heads=64 and "
                            "dsa_indexer_head_dim=128"
                        )
                    if indexer_loss_enabled and not self.dsa_indexer_use_sparse_loss:
                        raise ValueError(
                            "MXFP8 DSA indexer loss supports only sparse loss; set "
                            "dsa_indexer_use_sparse_loss=True"
                        )

                if (
                    sm[0] == 9
                    and uses_ratio4_indexer
                    and indexer_loss_enabled
                    and not self.dsa_indexer_use_sparse_loss
                ):
                    raise ValueError(
                        "DSv4 with fused DSA and dense indexer loss is not supported on SM90 "
                        "because the cuDNN Frontend SM90 dense DSA kernels are not reliable for "
                        "this path. Use sparse indexer loss or set dsa_kernel_backend='none'."
                    )

                from cudnn import DSA

                if sm[0] >= 10 and uses_ratio4_indexer:
                    compact_wrapper = getattr(DSA, "indexer_forward_top_k_wrapper", None)
                    required_parameters = {"deterministic"}
                    if uses_mxfp8_indexer:
                        required_parameters.update(
                            {
                                "precision",
                                "q_scale",
                                "k_scale",
                                "cu_seqlens_q_scale_padded",
                                "cu_seqlens_k_scale_padded",
                                "sf_vec_size",
                            }
                        )
                    wrapper_parameters = (
                        set(inspect.signature(compact_wrapper).parameters)
                        if callable(compact_wrapper)
                        else set()
                    )
                    missing_parameters = required_parameters - wrapper_parameters
                    if missing_parameters:
                        raise ValueError(
                            "Fused DSA indexer requires a compatible cuDNN Frontend compact "
                            "wrapper; "
                            f"missing parameters: {', '.join(sorted(missing_parameters))}"
                        )

                if (
                    self.context_parallel_size > 1 or self.dynamic_context_parallel
                ) and uses_ratio4_indexer:
                    required_wrappers = [DSA.indexer_forward_wrapper]
                    if indexer_loss_enabled and not self.dsa_indexer_use_sparse_loss:
                        required_wrappers.extend(
                            [
                                DSA.dense_indexer_score_recompute_wrapper,
                                DSA.dense_attn_score_recompute_wrapper,
                                DSA.dense_indexer_backward_wrapper,
                            ]
                        )
                    missing_offsets = [
                        wrapper.__name__
                        for wrapper in required_wrappers
                        if "q_causal_offsets" not in inspect.signature(wrapper).parameters
                    ]
                    if missing_offsets:
                        raise ValueError(
                            "DSv4 CP with ratio-4 fused DSA requires cuDNN Frontend wrappers "
                            "with q_causal_offsets support; missing from: "
                            f"{', '.join(missing_offsets)}. Install a compatible cuDNN Frontend "
                            "build or set dsa_kernel_backend='none'."
                        )

        if self.gdn_pre_gated_delta_rule_fusion and self.experimental_attention_variant not in (
            "gdn",
            "kda",
        ):
            raise ValueError(
                "gdn_pre_gated_delta_rule_fusion is only supported with "
                "experimental_attention_variant='gdn' or 'kda'."
            )
        # Explicit allow-list: GDN_ATTENTION_VARIANTS also contains "gdn2", which has no
        # fused gated output norm. The deprecated "gated_delta_net" alias is already
        # normalized to "gdn" above.
        if self.gdn_gated_output_norm_fusion and self.experimental_attention_variant not in (
            "gdn",
            "kda",
        ):
            raise ValueError(
                "gdn_gated_output_norm_fusion is only supported with "
                "experimental_attention_variant='gdn' or 'kda' "
                "or deprecated alias experimental_attention_variant='gated_delta_net'."
            )

        if self.fp8:
            # cannot support first last layer bf16 with delayed scaling
            if self.first_last_layers_bf16 and self.fp8_recipe == Fp8Recipe.delayed:
                raise ValueError("Delayed scaling does not support first / last layer in BF16.")

            # max bf16 layers per pipeline stage
            max_bf16_layers_per_pipeline_stage = (
                self.num_layers // self.pipeline_model_parallel_size
            )

            # check start/end bf16 layer counts are valid
            if self.first_last_layers_bf16:
                if (
                    self.num_layers_at_start_in_bf16 < 0
                    or self.num_layers_at_start_in_bf16 > max_bf16_layers_per_pipeline_stage
                ):
                    raise ValueError(
                        f"num_layers_at_start_in_bf16 ({self.num_layers_at_start_in_bf16}) must be "
                        f"between 0 and number of layers per pipeline stage "
                        f"({max_bf16_layers_per_pipeline_stage})."
                    )
                if (
                    self.num_layers_at_end_in_bf16 < 0
                    or self.num_layers_at_end_in_bf16 > max_bf16_layers_per_pipeline_stage
                ):
                    raise ValueError(
                        f"num_layers_at_end_in_bf16 ({self.num_layers_at_end_in_bf16}) must be "
                        f"between 0 and number of layers per pipeline stage "
                        f"({max_bf16_layers_per_pipeline_stage})."
                    )

            if self.fp8_recipe == Fp8Recipe.custom:
                if not self.fp8_quantizer_factory:
                    raise ValueError(
                        "fp8_quantizer_factory must be provided when fp8_recipe is 'custom'. "
                        "Specify a Python import path (e.g., package.module.quantizer_factory) "
                        "via --fp8-quantizer-factory."
                    )

        if self.fp8_param and not self.fp8:
            raise ValueError("fp8_param must be used together with fp8 mode.")

        if self.fp8_output_proj and not self.fp4:
            # FP4 models run the LM head under its own MXFP8 autocast.
            if not self.fp8:
                raise ValueError("fp8_output_proj must be used together with fp8 or fp4 mode.")
            if self.fp8_recipe != Fp8Recipe.mxfp8:
                raise ValueError(
                    f"fp8_output_proj requires fp8_recipe='mxfp8', got " f"'{self.fp8_recipe}'."
                )

        if self.cross_entropy_mxfp8_grad:
            if not self.fp8_output_proj:
                raise ValueError("cross_entropy_mxfp8_grad requires fp8_output_proj=True.")
            if not (self.cross_entropy_loss_fusion and self.cross_entropy_fusion_impl == "te"):
                raise ValueError(
                    "cross_entropy_mxfp8_grad requires cross_entropy_loss_fusion=True and "
                    "cross_entropy_fusion_impl='te'."
                )
            if self.use_mup:
                raise ValueError(
                    "cross_entropy_mxfp8_grad does not support use_mup: the MuP logit scaling "
                    "between the LM head and the loss would take the MXFP8 gradient."
                )

        # FP4 validation
        if self.fp4_param and not self.fp4:
            raise ValueError("fp4_param must be used together with fp4 mode.")

        if self.fp4 and self.fp8:
            raise ValueError("fp4 and fp8 cannot be used simultaneously. Please choose one.")

        if self.fp4 and self.fp4_recipe == Fp4Recipe.custom:
            if not self.fp4_quantizer_factory:
                raise ValueError(
                    "fp4_quantizer_factory must be provided when fp4_recipe is 'custom'. "
                    "Specify a Python import path (e.g., package.module.quantizer_factory) "
                    "via --fp4-quantizer-factory."
                )

        if self.apply_query_key_layer_scaling:
            self.attention_softmax_in_fp32 = True

        if self.expert_model_parallel_size > 1 and self.num_moe_experts is None:
            raise ValueError("num_moe_experts must be non None to use expert-parallel.")

        if self.inference_moe_nvfp4_recipe is not None and (
            self.transformer_impl != "inference_optimized" or self.num_moe_experts is None
        ):
            raise ValueError(
                "inference_moe_nvfp4_recipe requires transformer_impl='inference_optimized' "
                "and an MoE model (num_moe_experts set)."
            )

        if self.transformer_impl == "inference_optimized" and self.num_moe_experts is not None:
            self.inference_grouped_gemm_backend = InferenceGroupedGemmBackend.from_config(
                self.inference_grouped_gemm_backend
            )
            if self.inference_moe_router_backend not in ('torch', 'triton'):
                raise ValueError(
                    "inference_moe_router_backend must be 'torch' or 'triton', "
                    f"got {self.inference_moe_router_backend!r}"
                )

            mxfp8_enabled = bool(self.fp8) and self.fp8_recipe == Fp8Recipe.mxfp8
            if (
                self.expert_tensor_parallel_size > 1
                and self.inference_moe_token_dispatcher_type != "nvls"
            ):
                raise ValueError(
                    "Inference-optimized MoE layers support expert tensor parallelism only "
                    "with inference_moe_token_dispatcher_type='nvls'."
                )
            if self.moe_expert_capacity_factor is not None:
                raise ValueError("Inference-optimized MoE layers only support dropless MoE ")
            if self.moe_router_padding_for_quantization:
                raise ValueError(
                    "Inference-optimized MoE layers do not support padded "
                    "routing map for quantization."
                )
            if self.moe_router_dtype != "fp32":
                raise ValueError(
                    "--transformer-impl='inference_optimized' requires --moe-router-dtype=fp32 "
                    "to avoid costly dtype conversions during decode."
                )

            if self.inference_moe_nvfp4_recipe is not None:
                if self.inference_grouped_gemm_backend != InferenceGroupedGemmBackend.FLASHINFER:
                    raise ValueError(
                        "inference_moe_nvfp4_recipe requires "
                        "inference_grouped_gemm_backend='flashinfer', got "
                        f"'{self.inference_grouped_gemm_backend}'."
                    )
                if self.activation_func != (F.silu if self.gated_linear_unit else squared_relu):
                    raise ValueError(
                        "inference_moe_nvfp4_recipe supports only non-gated squared-ReLU or "
                        "gated SiLU (SwiGLU) experts. Set activation_func=squared_relu with "
                        "gated_linear_unit=False, or activation_func=F.silu with "
                        "gated_linear_unit=True."
                    )
                if self.activation_func_tanh_clamp_scale is not None:
                    raise ValueError(
                        "inference_moe_nvfp4_recipe does not support "
                        "activation_func_tanh_clamp_scale: the FlashInfer per-token NVFP4 "
                        "kernels only implement unclamped Relu2 and SwiGLU."
                    )
                if self.gated_linear_unit and (
                    self.activation_func_clamp_value is not None
                    or self.glu_linear_offset != 0.0
                    or self.moe_mlp_glu_interleave_size is not None
                ):
                    raise ValueError(
                        "inference_moe_nvfp4_recipe supports only plain SwiGLU: "
                        "activation_func_clamp_value, glu_linear_offset and "
                        "moe_mlp_glu_interleave_size must be unset."
                    )
                if self.fp8 or self.fp4_param:
                    raise ValueError(
                        "inference_moe_nvfp4_recipe quantizes BF16 expert weights and "
                        "cannot be combined with FP8 inference or fp4_param."
                    )

            # Gated linear units (SwiGLU/GeGLU) are supported by the torch and vLLM
            # grouped-GEMM backends, and SwiGLU by FlashInfer per-token NVFP4.
            if (
                self.gated_linear_unit
                and self.inference_grouped_gemm_backend
                not in (InferenceGroupedGemmBackend.TORCH, InferenceGroupedGemmBackend.VLLM)
                and self.inference_moe_nvfp4_recipe is None
            ):
                raise ValueError(
                    "--transformer-impl='inference_optimized' supports gated linear units "
                    "(SwiGLU/GeGLU) only with --inference-grouped-gemm-backend torch or vllm, "
                    "or with inference_moe_nvfp4_recipe, "
                    f"got '{self.inference_grouped_gemm_backend}'."
                )

            if (
                self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.FLASHINFER
                and (mxfp8_enabled or self.activation_func_tanh_clamp_scale is not None)
                and self.activation_func != squared_relu
            ):
                raise ValueError(
                    "FlashInfer MXFP8 or tanh-clamped MoE supports only non-gated squared-ReLU "
                    "experts."
                )

            if (
                self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.FLASHINFER
                and self.activation_func_tanh_clamp_scale is not None
            ):
                if not math.isfinite(self.activation_func_tanh_clamp_scale):
                    raise ValueError("FlashInfer ClampedRelu2 requires a finite clamp scale.")
                if mxfp8_enabled:
                    expert_hidden = (
                        self.moe_latent_size
                        if self.moe_latent_size is not None
                        else self.hidden_size
                    )
                    expert_ffn = (
                        self.moe_ffn_hidden_size
                        if self.moe_ffn_hidden_size is not None
                        else self.ffn_hidden_size
                    )
                    if expert_hidden % 128 or expert_ffn % 128:
                        raise ValueError(
                            "FlashInfer CUTLASS MXFP8 requires expert hidden and FFN "
                            f"dimensions divisible by 128; got ({expert_hidden}, {expert_ffn})."
                        )
                if self.add_bias_linear:
                    raise ValueError(
                        "FlashInfer CUTLASS ClampedRelu2 requires add_bias_linear=False."
                    )
                if self.batch_invariant_mode:
                    raise ValueError(
                        "FlashInfer CUTLASS ClampedRelu2 does not support batch_invariant_mode."
                    )
                if self.inference_flashinfer_mxfp8_token_capacity is not None:
                    raise ValueError(
                        "inference_flashinfer_mxfp8_token_capacity is supported only by the "
                        "unclamped routed backend, not CUTLASS ClampedRelu2."
                    )

            if mxfp8_enabled:
                if not self.fp8_param:
                    raise ValueError(
                        "fp8_param must be enabled when using "
                        "--transformer-impl='inference_optimized' with --fp8-recipe='mxfp8'. "
                        "Please set --fp8-param-gather."
                    )

            if self.inference_flashinfer_mxfp8_token_capacity is not None:
                if self.inference_flashinfer_mxfp8_token_capacity <= 0:
                    raise ValueError(
                        "inference_flashinfer_mxfp8_token_capacity must be > 0, got "
                        f"{self.inference_flashinfer_mxfp8_token_capacity}"
                    )
                if (
                    self.inference_grouped_gemm_backend != InferenceGroupedGemmBackend.FLASHINFER
                    or not (mxfp8_enabled or self.inference_moe_nvfp4_recipe is not None)
                    or self.inference_moe_token_dispatcher_type != "nvls"
                    or self.expert_model_parallel_size <= 1
                ):
                    raise ValueError(
                        "inference_flashinfer_mxfp8_token_capacity requires "
                        "inference_grouped_gemm_backend='flashinfer', FP8 enabled with "
                        "fp8_recipe='mxfp8' or inference_moe_nvfp4_recipe, "
                        "inference_moe_token_dispatcher_type='nvls' and "
                        "expert_model_parallel_size > 1"
                    )

            if self.batch_invariant_mode:
                if self.inference_grouped_gemm_backend not in (
                    InferenceGroupedGemmBackend.FLASHINFER,
                    InferenceGroupedGemmBackend.TORCH,
                    InferenceGroupedGemmBackend.VLLM,
                ):
                    raise ValueError(
                        "batch_invariant_mode requires inference_grouped_gemm_backend "
                        "'flashinfer', 'torch', or 'vllm'."
                    )
                if (
                    self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.FLASHINFER
                    and not mxfp8_enabled
                    and self.inference_moe_nvfp4_recipe is None
                ):
                    raise ValueError(
                        "batch_invariant_mode currently supports the FlashInfer grouped-GEMM "
                        "backend only for an MXFP8 model configuration or "
                        "inference_moe_nvfp4_recipe. Selectively BF16 expert layers within "
                        "an MXFP8 configuration remain supported."
                    )
                if (
                    self.expert_model_parallel_size > 1
                    and self.inference_moe_token_dispatcher_type != "nvls"
                ):
                    raise ValueError(
                        "batch_invariant_mode with inference-optimized MoE and expert "
                        "parallelism requires inference_moe_token_dispatcher_type='nvls'."
                    )

        if self.moe_training_matches_inference:
            if self.transformer_impl != "inference_optimized":
                raise ValueError(
                    "moe_training_matches_inference requires "
                    f"transformer_impl='inference_optimized'; got '{self.transformer_impl}'."
                )
            # Not yet converted to the enum on every path.
            backend = self.inference_grouped_gemm_backend
            if isinstance(backend, InferenceGroupedGemmBackend):
                backend = backend.value
            if backend != InferenceGroupedGemmBackend.FLASHINFER.value:
                raise ValueError(
                    "moe_training_matches_inference supports only "
                    f"inference_grouped_gemm_backend='flashinfer'; got '{backend}'. "
                    "The torch and vLLM kernels already match TE training under "
                    "batch_invariant_mode."
                )
            if (
                not (bool(self.fp8) and self.fp8_recipe == Fp8Recipe.mxfp8)
                and self.inference_moe_nvfp4_recipe is None
            ):
                raise ValueError(
                    "moe_training_matches_inference requires FlashInfer routed MXFP8 "
                    "(fp8_recipe='mxfp8') or per-token NVFP4 (inference_moe_nvfp4_recipe). "
                    "The FlashInfer BF16 kernel is not batch invariant."
                )
            if self.expert_tensor_parallel_size > 1:
                raise ValueError(
                    "moe_training_matches_inference does not support expert tensor parallelism."
                )
            if not self.batch_invariant_mode:
                raise ValueError(
                    "moe_training_matches_inference requires batch_invariant_mode, so "
                    "that a token's output does not depend on how many tokens share the "
                    "kernel launch."
                )
            if self.moe_token_dispatcher_type != "alltoall":
                raise ValueError(
                    "moe_training_matches_inference requires "
                    "moe_token_dispatcher_type='alltoall', whose batch-invariant combine "
                    "adds the EP ranks as generation's does; got "
                    f"'{self.moe_token_dispatcher_type}'."
                )
            # moe_layer_recompute (deprecated) adds 'moe' later; None later means ["core_attn"].
            if not self.moe_layer_recompute and (
                self.recompute_granularity != "selective"
                or "moe" not in (self.recompute_modules or [])
            ):
                raise ValueError(
                    "moe_training_matches_inference requires "
                    "recompute_granularity='selective' with 'moe' in recompute_modules: "
                    "the value pass stores no activations, so the backward must come "
                    "from a recompute pass."
                )
            if self.cuda_graph_impl == "local":
                raise ValueError(
                    "moe_training_matches_inference is incompatible with "
                    "cuda_graph_impl='local', which disables MoE-layer recompute."
                )
            if self.overlap_moe_expert_parallel_comm:
                raise ValueError(
                    "moe_training_matches_inference is incompatible with "
                    "overlap_moe_expert_parallel_comm: the overlapped schedule does "
                    "not go through MoELayer.forward, where the value pass is chosen."
                )
            # The recompute runs the training router; these make it pick other experts than
            # the value pass, which routes as generation does.
            balancing = self.moe_router_load_balancing_type
            balancing = balancing if isinstance(balancing, list) else [balancing]
            unsupported = {"sinkhorn", "quantile_balancing"}.intersection(balancing)
            if unsupported:
                raise ValueError(
                    f"moe_training_matches_inference does not support "
                    f"moe_router_load_balancing_type={sorted(unsupported)}: generation "
                    "routes with plain top-k, so the training forward would select "
                    "different experts."
                )
            if self.moe_input_jitter_eps is not None:
                raise ValueError(
                    "moe_training_matches_inference is incompatible with "
                    "moe_input_jitter_eps: jitter perturbs the router input in "
                    "training only, so the two forwards would route differently."
                )
            if self.moe_router_force_load_balancing or self.moe_router_force_biased is not None:
                raise ValueError(
                    "moe_training_matches_inference is incompatible with "
                    "moe_router_force_load_balancing / moe_router_force_biased, which "
                    "overwrite the training router's logits."
                )

        if self.num_moe_experts is not None and self.num_moe_experts <= 0:
            raise ValueError("num_moe_experts must be non-negative.")

        if self.moe_latent_up_projection_rmsnorm and self.moe_latent_size is None:
            raise ValueError("moe_latent_up_projection_rmsnorm requires moe_latent_size to be set.")

        if self.num_moe_experts is not None and self.moe_ffn_hidden_size is None:
            self.moe_ffn_hidden_size = self.ffn_hidden_size
            warnings.warn("moe_ffn_hidden_size is not set, using ffn_hidden_size instead.")

        if self.num_moe_experts is None and self.moe_ffn_hidden_size is not None:
            is_mixed_model = (
                isinstance(self.moe_layer_freq, list) and 0 in self.moe_layer_freq
            ) or (isinstance(self.moe_layer_freq, int) and self.moe_layer_freq > 1)
            if is_mixed_model:
                warnings.warn(
                    "moe_ffn_hidden_size is set but num_moe_experts is None. "
                    "This is expected for dense layers in a mixed dense/MoE model "
                    "(moe_layer_freq indicates some layers remain dense). "
                    "moe_ffn_hidden_size will be ignored for this layer."
                )
                self.moe_ffn_hidden_size = None
            else:
                raise ValueError(
                    "moe_ffn_hidden_size is set but num_moe_experts is None. "
                    "Please set num_moe_experts or remove moe_ffn_hidden_size."
                )

        if self.moe_single_grouped_weight or self.moe_single_grouped_bias:
            if not self.moe_grouped_gemm:
                raise ValueError(
                    "moe_single_grouped_weight and moe_single_grouped_bias require "
                    "moe_grouped_gemm=True."
                )
            if not is_te_min_version("2.14.0"):
                raise ValueError(
                    "moe_single_grouped_weight and moe_single_grouped_bias require "
                    f"transformer-engine>=2.14.0, but your version is {get_te_version()}."
                )
        if self.moe_single_grouped_weight:
            # Single grouped weights are supported for high-precision primary weights
            # (BF16/FP16), MXFP8 primary weights, and NVFP4 primary weights.
            # Other quantized primary-weight paths need grouped partial-cast support
            # before they are safe to enable.
            if (self.fp8 and self.fp8_recipe != Fp8Recipe.mxfp8) or (
                self.fp4 and self.fp4_recipe != Fp4Recipe.nvfp4
            ):
                raise ValueError(
                    "moe_single_grouped_weight is currently supported with high-precision "
                    "primary weights, fp8_recipe='mxfp8', or fp4_recipe='nvfp4'."
                )
            if self.fp4 and not self.fp4_param:
                raise ValueError(
                    "moe_single_grouped_weight with FP4 compute requires fp4_param=True "
                    "(--fp4-param-gather). Without FP4 parameter gather, Transformer Engine "
                    "uses a split-quantize fallback that is being deprecated."
                )
            if not self.moe_use_grouped_tensor:
                raise ValueError("moe_single_grouped_weight requires moe_use_grouped_tensor=True.")
        if self.moe_single_grouped_bias and not self.add_bias_linear:
            raise ValueError("moe_single_grouped_bias requires add_bias_linear=True.")
        if self.moe_single_grouped_bias and not self.moe_use_grouped_tensor:
            raise ValueError("moe_single_grouped_bias requires moe_use_grouped_tensor=True.")

        if self.moe_enable_deepep:
            if self.moe_token_dispatcher_type != "flex":
                raise ValueError("DeepEP backend is only supported with flex token dispatcher.")
            if self.moe_flex_dispatcher_backend != "deepep":
                raise ValueError("Only one backend is supported for flex token dispatcher.")
            self.moe_flex_dispatcher_backend = "deepep"
            warnings.warn(
                "moe_enable_deepep is deprecated."
                "Please use --moe-flex-dispatcher-backend=deepep instead."
            )

        if self.moe_token_dispatcher_type == "flex":
            if self.moe_pad_expert_input_to_capacity and (
                self.moe_enable_deepep or self.moe_flex_dispatcher_backend in ("deepep", "deepepv2")
            ):
                raise ValueError(
                    "Flex token dispatcher with deepep/deepepv2 backend does not support "
                    "moe_pad_expert_input_to_capacity"
                )

        if self.moe_hybridep_routing_map_mode not in ("indices", "bool"):
            raise ValueError("moe_hybridep_routing_map_mode must be one of 'indices' or 'bool'.")
        if (
            self.moe_hybridep_routing_map_mode == "indices"
            and self.moe_pad_expert_input_to_capacity
            and self.moe_token_dispatcher_type == "flex"
            and self.moe_flex_dispatcher_backend == "hybridep"
        ):
            warnings.warn(
                "moe_hybridep_routing_map_mode='indices' is disabled by "
                "moe_pad_expert_input_to_capacity: a pad-to-capacity routing map can hold more "
                "than topk assignments per token, which dense top-k indices cannot represent. "
                "HybridEP will use the bool routing-map path."
            )

        if self.moe_flex_dispatcher_backend == "ncclep":
            if self.moe_token_dispatcher_type != "flex":
                raise ValueError(
                    "moe_flex_dispatcher_backend='ncclep' requires "
                    "moe_token_dispatcher_type='flex'."
                )

        if self.moe_dispatch_fwd_dtype != 'bf16' or self.moe_combine_bwd_dtype != 'bf16':
            if (
                self.moe_token_dispatcher_type != "flex"
                or self.moe_flex_dispatcher_backend != "ncclep"
            ):
                raise ValueError(
                    "moe_dispatch_fwd_dtype / moe_combine_bwd_dtype require the 'ncclep' flex "
                    "dispatcher backend."
                )
            if not (self.use_transformer_engine_op_fuser and self.moe_grouped_gemm):
                raise ValueError(
                    "moe_dispatch_fwd_dtype / moe_combine_bwd_dtype = 'mxfp8' or 'nvfp4' require "
                    "BOTH use_transformer_engine_op_fuser and moe_grouped_gemm: only the fused "
                    "grouped GEMM path consumes the pre-quantized GroupedTensor payload."
                )
            if 'nvfp4' in (self.moe_dispatch_fwd_dtype, self.moe_combine_bwd_dtype):
                if not (self.fp4 and self.fp4_recipe == Fp4Recipe.nvfp4):
                    raise ValueError(
                        "moe_dispatch_fwd_dtype / moe_combine_bwd_dtype = 'nvfp4' require fp4 "
                        "with fp4_recipe='nvfp4': the experts then quantize their inputs and "
                        "output gradients to NVFP4 anyway."
                    )
                if self.first_last_layers_bf16:
                    # The dispatcher builds one wire recipe from the global config, so the
                    # layers kept in BF16 would still get NVFP4 payloads and gradients.
                    raise ValueError(
                        "moe_dispatch_fwd_dtype / moe_combine_bwd_dtype = 'nvfp4' cannot be "
                        "combined with first_last_layers_bf16: the layers kept in BF16 would "
                        "still receive NVFP4 payloads from the dispatcher."
                    )

        if self.moe_use_norm_before_up_proj and self.moe_latent_size is None:
            raise ValueError("moe_use_norm_before_up_proj requires moe_latent_size to be set.")

        # moe_deepep_num_sms / moe_hybridep_num_sms are deprecated and unified into
        # moe_flex_dispatcher_num_sms. If either is set, route it (an explicit
        # moe_flex_dispatcher_num_sms takes precedence) and warn.
        _deprecated_num_sms = {
            name: getattr(self, name)
            for name in ("moe_deepep_num_sms", "moe_hybridep_num_sms")
            if getattr(self, name) is not None
        }
        if _deprecated_num_sms:
            warn_single_rank(
                f"{', '.join(_deprecated_num_sms)} is deprecated. "
                "Use moe_flex_dispatcher_num_sms instead."
            )
            if self.moe_flex_dispatcher_num_sms is None:
                if len(set(_deprecated_num_sms.values())) > 1:
                    raise ValueError(
                        f"Conflicting deprecated SM-count knobs {_deprecated_num_sms}; set a "
                        "single moe_flex_dispatcher_num_sms instead."
                    )
                self.moe_flex_dispatcher_num_sms = next(iter(_deprecated_num_sms.values()))
        shortcut_pre_norm_recompute = "shortcut_pre_mlp_layernorm" in (self.recompute_modules or [])
        shortcut_post_norm_offload = "shortcut_post_norm" in (self.offload_modules or [])
        if (shortcut_pre_norm_recompute or shortcut_post_norm_offload) and not (
            self.moe_shortcut_connection
        ):
            raise ValueError(
                "shortcut_pre_mlp_layernorm recompute and shortcut_post_norm offload require "
                "moe_shortcut_connection=True."
            )
        if shortcut_pre_norm_recompute and self.recompute_granularity != "selective":
            raise ValueError(
                "shortcut_pre_mlp_layernorm in recompute_modules requires "
                "recompute_granularity='selective'."
            )

        if self.moe_shortcut_connection:
            assert (
                self.num_moe_experts is not None and self.num_moe_experts > 0
            ), "moe_shortcut_connection requires MoE to be enabled (num_moe_experts > 0)"
            if self.recompute_granularity == 'full':
                raise ValueError(
                    "moe_shortcut_connection is not supported with full activation recomputation"
                )
            if self.moe_shared_expert_overlap:
                raise ValueError(
                    "moe_shortcut_connection is mutually exclusive with "
                    "moe_shared_expert_overlap. ScMoE computes shared experts inline."
                )

        if self.moe_shortcut_post_norm and not self.moe_shortcut_connection:
            raise ValueError("moe_shortcut_post_norm requires moe_shortcut_connection = True.")
        if shortcut_post_norm_offload and not self.moe_shortcut_post_norm:
            raise ValueError(
                "shortcut_post_norm in offload_modules requires " "moe_shortcut_post_norm = True."
            )

        if self.moe_shortcut_parallel:
            assert (
                self.moe_shortcut_connection
            ), "moe_shortcut_parallel requires moe_shortcut_connection = True"
            assert (
                self.num_moe_experts is not None and self.num_moe_experts > 0
            ), "moe_shortcut_parallel requires MoE to be enabled (num_moe_experts > 0)"

        if self.moe_virtual_expert_load_balance:
            mok = self.moe_megakernel_backend == "mok"
            MAX_VIRTUAL_EXPERT_EP_SIZE = 64

            def require(condition: bool, message: str) -> None:
                if not condition:
                    raise ValueError(f"Virtual-expert load balancing requires {message}.")

            required_values = {
                "bf16": True,
                "params_dtype": torch.bfloat16,
                "fp4": None,
                "add_bias_linear": False,
                "moe_grouped_gemm": True,
                "moe_expert_rank_capacity_factor": None,
                "moe_paged_stash": False,
                "gradient_accumulation_fusion": True,
                "moe_router_dtype": "fp32",
                "expert_tensor_parallel_size": 1,
                "delay_wgrad_compute": False,
                "overlap_dispatch_backward_with_experts_wgrad": False,
                "overlap_moe_expert_parallel_comm": False,
                "moe_shared_expert_overlap": False,
                "moe_expert_capacity_factor": None,
                "moe_hybridep_pad_uneven_dispatch_inputs": False,
                "moe_token_dropping": False,
                "moe_apply_probs_on_input": False,
            }
            if mok:
                # The planner runs after the logical router. MoK owns dispatch,
                # materializes no TE expert slots, and consumes logical router bias normally.
                required_values["cuda_graph_impl"] = "none"
            else:
                required_values.update(
                    {
                        "moe_token_dispatcher_type": "flex",
                        "moe_flex_dispatcher_backend": "hybridep",
                        "moe_hybridep_routing_map_mode": "indices",
                        "moe_single_grouped_weight": False,
                        "moe_use_grouped_tensor": True,
                        "moe_router_enable_expert_bias": False,
                    }
                )
            for name, value in required_values.items():
                require(getattr(self, name) == value, f"{name}={value!r}")
            require(
                2 <= self.expert_model_parallel_size <= MAX_VIRTUAL_EXPERT_EP_SIZE,
                f"2<=expert_model_parallel_size<={MAX_VIRTUAL_EXPERT_EP_SIZE}",
            )
            require(
                self.num_moe_experts is not None and self.num_moe_experts <= 8192,
                "1<=num_moe_experts<=8192",
            )
            require(
                self.num_moe_experts % self.expert_model_parallel_size == 0,
                "num_moe_experts divisible by expert_model_parallel_size",
            )
            require(
                1 <= self.moe_router_topk <= min(32, self.num_moe_experts),
                "1<=moe_router_topk<=min(32, num_moe_experts)",
            )
            routing = self.moe_router_load_balancing_type
            require(
                "sinkhorn" not in ((routing,) if isinstance(routing, str) else routing),
                "no sinkhorn routing",
            )
            require(
                (self.gated_linear_unit and self.activation_func in (F.silu, quick_gelu))
                or (
                    not self.gated_linear_unit
                    and self.activation_func == squared_relu
                    and self.use_fused_weighted_squared_relu
                ),
                "fused SwiGLU, quick-GeGLU, or weighted squared-ReLU activation",
            )
            require(
                (self.moe_latent_size or self.hidden_size) % 128 == 0,
                "moe_latent_size (or hidden_size) divisible by 128",
            )
            require(self.moe_ffn_hidden_size % 128 == 0, "moe_ffn_hidden_size divisible by 128")
            mxfp8 = self.fp8 == "e4m3" and self.fp8_recipe == Fp8Recipe.mxfp8 and self.fp8_param
            require(
                not self.fp8 or mxfp8,
                "fp8=None for BF16, or fp8='e4m3' with fp8_recipe='mxfp8' " "and fp8_param=True",
            )
            require(
                not self.moe_router_padding_for_quantization or mxfp8,
                "moe_router_padding_for_quantization=False unless using native MXFP8",
            )
            require(
                self.moe_flex_dispatcher_num_sms is None or self.moe_flex_dispatcher_num_sms > 0,
                "moe_flex_dispatcher_num_sms>0",
            )

        if self.moe_shared_expert_intermediate_size is not None:
            if self.moe_shared_expert_intermediate_size <= 0:
                raise ValueError(
                    f"moe_shared_expert_intermediate_size must be "
                    f"num_shared_experts * ffn_size_of_each_shared_expert, "
                    f"but got {self.moe_shared_expert_intermediate_size}"
                )
            if self.moe_shared_expert_overlap and self.moe_token_dispatcher_type not in [
                "alltoall",
                "flex",
            ]:
                raise ValueError(
                    f"moe_shared_expert_overlap only works with alltoall or flex token dispatcher."
                )

        if self.moe_router_load_balancing_type == ["quantile_balancing"]:
            assert (
                isinstance(self.moe_aux_loss_coeff, list) and len(self.moe_aux_loss_coeff) == 1
            ), (
                "moe_aux_loss_coeff must be a list of the same length as "
                "moe_router_load_balancing_type"
            )
            self.moe_router_load_balancing_type = "quantile_balancing"
            self.moe_aux_loss_coeff = self.moe_aux_loss_coeff[0]

        from megatron.core.transformer.moe.epco_contract import validate_epco

        validate_epco(self)
        if self.gtp_visit_prefetch:
            from megatron.core.transformer.loop.guards import fixed_glm_standard

            if not (
                fixed_glm_standard(self)
                and self.gtp_weight_remat_size > 1
                and self.tensor_model_parallel_size == self.expert_gtp_weight_remat_size == 1
                and not self.overlap_moe_expert_parallel_comm
                and not self.loop_gtp_recompute_prefetch
                and self.cuda_graph_impl in ("none", "full_iteration")
                and (self.cuda_graph_impl == "none" or self.cuda_graph_warmup_steps >= 2)
            ):
                raise ValueError(
                    "Visit prefetch requires fixed PP1 GLM, dense GTP, EGTP1, and "
                    "eager execution or full graphs with two or more warmup iterations"
                )
        if self.loop_dp_live_tail_blocks is not None or (
            self.loop_schedule != "ring" and self.loop_kv_rebuild_mode != "none"
        ):
            from megatron.core.transformer.loop.guards import validate_dp_live_config

            validate_dp_live_config(self)
        if self.moe_megakernel_backend not in (None, "mok", "te"):
            raise ValueError(
                "moe_megakernel_backend must be None, 'te' or 'mok', got "
                f"{self.moe_megakernel_backend!r}"
            )
        if self.moe_mok_checkpoint_forward_context and self.moe_megakernel_backend != "mok":
            raise ValueError("moe_mok_checkpoint_forward_context requires the MoK megakernel")
        if self.moe_megakernel_backend is None and self.moe_megakernel_backend_config:
            raise ValueError(
                "moe_megakernel_backend_config requires moe_megakernel_backend to be set"
            )
        if self.moe_megakernel_backend == "mok":
            from megatron.core.transformer.moe.megakernel import megakernel_fuses_shared_expert

            fuse_shared = megakernel_fuses_shared_expert(self)
            if self.moe_router_dtype == "fp64":
                raise ValueError("MOK does not support moe_router_dtype='fp64'; use 'fp32' instead")
            if self.use_transformer_engine_op_fuser:
                raise ValueError("MOK requires use_transformer_engine_op_fuser=False")
            # TODO: Add a materialized-wgrad adapter for non-fused accumulation.
            if not self.gradient_accumulation_fusion:
                raise ValueError("MOK currently requires gradient_accumulation_fusion=True")
            if not self.moe_grouped_gemm:
                raise ValueError("MOK currently requires moe_grouped_gemm=True")
            if self.add_bias_linear:
                raise ValueError("MOK requires add_bias_linear=False")
            if self.moe_apply_probs_on_input:
                raise ValueError("MOK does not support moe_apply_probs_on_input")
            if self.glu_linear_offset != 0.0:
                raise ValueError("MOK requires glu_linear_offset=0.0")
            if self.activation_func_tanh_clamp_scale is not None:
                raise ValueError("MOK does not support activation_func_tanh_clamp_scale")
            mok_bf16 = (
                self.bf16
                and not self.fp16
                and self.fp8 is None
                and not self.fp8_param
                and self.fp4 is None
                and not self.fp4_param
            )
            mok_mxfp8 = (
                self.fp8 is not None and self.fp8_recipe == Fp8Recipe.mxfp8 and self.fp8_param
            )
            if not (mok_bf16 or mok_mxfp8):
                raise ValueError(
                    "MOK routed experts require either bf16=True with no FP8/FP4 mode, "
                    "or MXFP8 with fp8_param=True; FP32, FP16, and FP4 are not supported"
                )
            if self.overlap_moe_expert_parallel_comm:
                raise ValueError(
                    "MOK does not support overlap_moe_expert_parallel_comm; the megakernel "
                    "replaces MCore's dispatcher/expert/combine schedule"
                )
            if self.moe_shortcut_connection:
                raise ValueError("MOK does not support moe_shortcut_connection")
            if self.transformer_impl == "inference_optimized":
                raise ValueError("MOK does not support inference_optimized layers")
            if self.delay_wgrad_compute:
                raise ValueError("MOK does not support delay_wgrad_compute")
            if self.overlap_dispatch_backward_with_experts_wgrad:
                raise ValueError(
                    "MOK does not support overlap_dispatch_backward_with_experts_wgrad; "
                    "the megakernel never runs the native dispatch path"
                )
            if self.expert_gtp_weight_remat_size != 1:
                if self.moe_single_grouped_weight:
                    raise ValueError(
                        "MOK with expert GTP weight rematerialization requires split per-expert "
                        "weights (moe_single_grouped_weight=False)"
                    )
                if self.moe_virtual_expert_load_balance:
                    raise ValueError(
                        "MOK with expert GTP weight rematerialization does not support "
                        "moe_virtual_expert_load_balance"
                    )
            if self.expert_tensor_parallel_size != 1:
                raise ValueError("MOK currently requires expert TP=1")
            # ETP=1 routed weights are unsharded; MOK consumes each rank's SP tokens.
            # TP-sharded shared experts and duplicated latent projections stay native.
            if self.tensor_model_parallel_size > 1 and not self.sequence_parallel:
                raise ValueError("MOK with TP>1 requires sequence_parallel=True")
            if self.expert_model_parallel_size not in (1, 4, 8, 16, 32, 64):
                raise ValueError("MOK requires EP in {1, 4, 8, 16, 32, 64}")
            if self.moe_shared_expert_overlap:
                raise ValueError("MOK does not support MCore shared-expert overlap")
            if (
                fuse_shared
                and self.recompute_modules
                and "shared_experts" in self.recompute_modules
            ):
                raise ValueError(
                    "MOK does not support recompute_modules=['shared_experts']; shared-expert "
                    "computation is fused into the megakernel. Use whole-MoE recompute "
                    "instead."
                )
            if self.log_moe_overload_factor:
                raise ValueError(
                    "MOK does not support log_moe_overload_factor because it bypasses the "
                    "native token-dispatcher accounting path"
                )
            if not self.gated_linear_unit or self.activation_func not in (F.silu, situlu):
                raise ValueError("MOK requires SwiGLU or SiTU-GLU")

        if isinstance(self.moe_router_load_balancing_type, list):
            assert isinstance(self.moe_aux_loss_coeff, list) and len(
                self.moe_aux_loss_coeff
            ) == len(self.moe_router_load_balancing_type), (
                "moe_aux_loss_coeff must be a list of the same length as "
                "moe_router_load_balancing_type"
            )

        if (
            isinstance(self.moe_router_load_balancing_type, list)
            and "quantile_balancing" in self.moe_router_load_balancing_type
        ):
            raise ValueError("quantile_balancing must be the sole moe_router_load_balancing_type.")
        if self.moe_router_load_balancing_type == "quantile_balancing":
            aux_coeffs = (
                self.moe_aux_loss_coeff
                if isinstance(self.moe_aux_loss_coeff, list)
                else [self.moe_aux_loss_coeff]
            )
            if any(float(coeff) != 0.0 for coeff in aux_coeffs):
                raise ValueError(
                    "quantile_balancing requires moe_aux_loss_coeff=0 because it replaces "
                    "the auxiliary load-balancing loss."
                )
            if self.moe_router_quantile_balancing_estimation_scope not in (
                "global_batch",
                "micro_batch",
            ):
                raise ValueError(
                    "quantile balancing estimation scope must be global_batch or micro_batch."
                )
            if not 0.0 <= self.moe_router_quantile_balancing_ema <= 1.0:
                raise ValueError("moe_router_quantile_balancing_ema must be between zero and one.")
            if self.moe_router_quantile_balancing_estimation_scope == "micro_batch":
                if self.moe_router_fusion:
                    raise ValueError("micro_batch quantile balancing requires native routing.")
                if self.dynamic_context_parallel:
                    raise ValueError("micro_batch quantile balancing requires static TP/CP groups.")
            elif self.moe_router_quantile_balancing_ema != 0.0:
                raise ValueError(
                    "quantile balancing EMA is supported only with micro_batch estimation."
                )
            if self.moe_router_quantile_balancing_estimation_scope == "global_batch":
                if self.moe_router_score_function != "sigmoid":
                    raise ValueError(
                        "quantile_balancing requires moe_router_score_function='sigmoid'."
                    )
                if self.moe_router_pre_softmax:
                    raise ValueError("quantile_balancing does not use pre-softmax routing.")
            if self.moe_router_enable_expert_bias:
                raise ValueError(
                    "quantile_balancing selects the expert-bias update rule; do not also enable "
                    "the DeepSeek-style moe_router_enable_expert_bias."
                )
            if self.moe_router_num_groups is not None or self.moe_router_group_topk is not None:
                raise ValueError("quantile_balancing does not support group-limited routing.")
            if self.moe_enable_routing_replay:
                raise ValueError("quantile_balancing does not support routing replay.")
            if (
                self.moe_router_quantile_balancing_estimation_scope == "global_batch"
                and self.moe_expert_capacity_factor is not None
                and self.moe_expert_capacity_factor >= 0
            ):
                raise ValueError("quantile_balancing does not support per-expert token dropping.")
            if self.moe_expert_rank_capacity_factor is not None and not self.moe_paged_stash:
                raise ValueError(
                    "quantile_balancing with expert-rank capacity requires moe_paged_stash "
                    "so an over-budget attempt can be retried without token dropping."
                )
            if self.num_moe_experts is None or not 0 < self.moe_router_topk < self.num_moe_experts:
                raise ValueError(
                    "quantile_balancing requires 0 < moe_router_topk < num_moe_experts."
                )
            if self.moe_router_qb_num_bins <= 1:
                raise ValueError("moe_router_qb_num_bins must be greater than one.")

        if self.moe_expert_capacity_factor is not None:
            if self.moe_expert_capacity_factor < 0:
                self.moe_expert_capacity_factor = None
            if isinstance(self.moe_router_load_balancing_type, list):
                for load_balancing_type in self.moe_router_load_balancing_type:
                    if load_balancing_type not in [
                        "aux_loss",
                        "seq_aux_loss",
                        "global_aux_loss",
                        "none",
                    ]:
                        raise ValueError(
                            "moe_expert_capacity_factor only works with aux_loss, "
                            "seq_aux_loss, global_aux_loss or none load balancing"
                        )
            elif self.moe_router_load_balancing_type not in [
                "aux_loss",
                "seq_aux_loss",
                "global_aux_loss",
                "none",
            ] and not (
                self.moe_router_load_balancing_type == "quantile_balancing"
                and self.moe_expert_capacity_factor is None
            ):
                raise ValueError(
                    "moe_expert_capacity_factor only works with aux_loss, "
                    "seq_aux_loss, global_aux_loss or none load balancing"
                )

        if self.moe_pad_expert_input_to_capacity:
            if self.moe_expert_capacity_factor is None:
                raise ValueError(
                    "moe_expert_capacity_factor must be set to use moe_pad_expert_input_to_capacity"
                )

        if self.moe_expert_rank_capacity_factor is not None:
            if self.moe_flex_dispatcher_backend not in ("hybridep", "ncclep"):
                raise ValueError(
                    "moe_expert_rank_capacity_factor requires moe_flex_dispatcher_backend to be "
                    "'hybridep' or 'ncclep'."
                )
            if (
                self.moe_flex_dispatcher_backend == "hybridep"
                and not self.use_transformer_engine_op_fuser
                and not self.moe_use_grouped_tensor
            ):
                raise ValueError(
                    "moe_expert_rank_capacity_factor with the 'hybridep' backend requires "
                    "use_transformer_engine_op_fuser=True or moe_use_grouped_tensor=True."
                )

        if self.cpu_offloading and (
            self.cpu_offloading_num_layers < 0 or self.cpu_offloading_num_layers >= self.num_layers
        ):
            raise ValueError(
                f"CPU offloading can be done only for layers less than {self.num_layers}"
            )

        if self.cpu_offloading and self.pipeline_model_parallel_size > 1:
            raise ValueError(
                "Currently there is no support for Pipeline parallelism with CPU offloading"
            )

        if self.cpu_offloading and self.recompute_granularity is not None:
            raise ValueError(
                "CPU offloading does not work when activation recomputation is enabled"
            )

        if self.recompute_granularity is not None:
            if self.recompute_granularity not in ["full", "selective"]:
                raise ValueError(
                    f'When using recompute_granuarlity: {self.recompute_granularity} must be "full"'
                    'or "selective".'
                )

            if self.recompute_method is not None:
                if self.recompute_method not in ["block", "uniform"]:
                    raise ValueError(
                        f'recompute_method: {self.recompute_method} must be "block" or "uniform".'
                    )
            elif self.recompute_granularity != "selective":
                raise ValueError(
                    f"Using recompute_granularity: {self.recompute_granularity} so "
                    'recompute_method must be "block" or "uniform"'
                )

            if self.recompute_granularity != "selective" and self.recompute_num_layers is None:
                raise ValueError(
                    f"When using recompute_granularity: {self.recompute_granularity} "
                    "recompute_num_layers must be between "
                    "1 and num_layers_per_pipeline_rank: "
                    f"{self.num_layers // self.pipeline_model_parallel_size}"
                )
            elif (
                self.recompute_granularity == "selective" and self.recompute_num_layers is not None
            ):
                raise ValueError(
                    f"When using recompute_granularity: {self.recompute_granularity} "
                    "recompute_num_layers must be None."
                )

            if self.distribute_saved_activations and self.sequence_parallel:
                raise ValueError(
                    f"distribute_saved_activations: {self.distribute_saved_activations} must be "
                    f"false when sequence parallel is enabled: {self.sequence_parallel}"
                )

        if self.recompute_modules is None:
            self.recompute_modules = ["core_attn"]

        if self.recompute_granularity == "selective":
            from megatron.core.ssm.kda_layer_config import KDALayerConfig

            is_kda_variant = isinstance(self, KDALayerConfig) or (
                self.experimental_attention_variant == "kda"
            )
            if (
                "latent_kv" in (self.mtp_repeated_layer_shared_components or [])
                and "core_attn" in self.recompute_modules
            ):
                raise ValueError(
                    "mtp_repeated_layer_shared_components containing latent_kv does not support "
                    "selective core_attn recompute. Use full recompute, select mla_up_proj "
                    "instead, or disable latent_kv sharing."
                )
            if len(self.recompute_modules) > 0:
                allowed_modules = {
                    "core_attn",
                    "moe_act",
                    "layernorm",
                    "mla_up_proj",
                    "mlp",
                    "moe",
                    "shared_experts",
                    "gdn",
                    "gdn_norm_out",
                    "gdp_in_proj",
                    "gdp_qkv",
                    "mhc",
                    "shortcut_pre_mlp_layernorm",
                    "residual_stream",
                    "dsa_simple_routing",
                    "dsa_indexer_k",
                    "dsa_selected_scores",
                    "attn_res",
                }
                invalid_modules = set(self.recompute_modules) - allowed_modules
                assert not invalid_modules, (
                    f"Invalid choices for recompute_modules: {invalid_modules}. "
                    f"Allowed modules are: {allowed_modules}"
                )

            if "moe_act" in self.recompute_modules and not self.moe_grouped_gemm:
                raise ValueError(
                    "moe_act in recompute_modules is only supported with moe_grouped_gemm."
                )

            if "mla_up_proj" in self.recompute_modules and not self.multi_latent_attention:
                raise ValueError(
                    "mla_up_proj in recompute_modules is only supported with "
                    "multi_latent_attention."
                )

            if (
                "gdn_norm_out" in self.recompute_modules
                and not self.is_hybrid_model
                and not is_kda_variant
                and not is_gated_delta_net_variant(self.experimental_attention_variant)
            ):
                raise ValueError(
                    "gdn_norm_out in recompute_modules is only supported with "
                    f"GDN-family layers, but got {self.experimental_attention_variant=}."
                )

            if (
                "gdn" in self.recompute_modules
                and not self.is_hybrid_model
                and not is_kda_variant
                and not is_gated_delta_net_variant(self.experimental_attention_variant)
            ):
                raise ValueError(
                    "gdn in recompute_modules is only supported with GDN-family layers, but got "
                    f"{self.experimental_attention_variant=} and {self.is_hybrid_model=}."
                )

            if "gdn" in self.recompute_modules and "gdn_norm_out" in self.recompute_modules:
                raise ValueError(
                    "'gdn' and 'gdn_norm_out' in recompute_modules cannot be used together. "
                    "'gdn' recomputes the full GDN-family layer, including gated norm."
                )
            if "core_attn" in self.recompute_modules:
                warnings.warn(
                    "If you are using transformer_engine as the transformer implementation, "
                    "the core_attn is from transformer_engine and may be the fused version. "
                    "For fused attention, you have no need to set 'core_attn' to recompute. "
                    "Please check that the core_attn recompute is really needed."
                )

            if "shared_experts" in self.recompute_modules:
                if (
                    self.moe_shared_expert_intermediate_size is not None
                    and self.moe_shared_expert_overlap
                ):
                    raise ValueError(
                        "shared_experts recompute cannot work with --moe-shared-expert-overlap."
                    )

            if self.fp8:
                fp8_output_discarding_modules = {
                    "moe_act",
                    "layernorm",
                    "shortcut_pre_mlp_layernorm",
                }
                if fp8_output_discarding_modules & set(self.recompute_modules):
                    if self.fp8_recipe == 'delayed':
                        raise ValueError(
                            "Delayed scaling does not support moe_act, layernorm, or "
                            "shortcut_pre_mlp_layernorm recompute for fp8."
                        )
                    if not is_te_min_version("2.6.0dev0"):
                        raise ValueError(
                            "moe_act, layernorm, and shortcut_pre_mlp_layernorm recompute for "
                            "fp8 need "
                            "transformer-engine>=2.6.0dev0, "
                            f"but your version is {get_te_version()}."
                        )

        if self.moe_layer_recompute:
            warnings.warn(
                "--moe-layer-recompute is deprecated. "
                "Use --recompute-granularity selective --recompute-modules moe_layer instead."
            )
            if self.recompute_granularity == "full":
                raise ValueError(
                    "Do not set --moe-layer-recompute with full recompute granularity. "
                )
            self.recompute_granularity = "selective"
            if "moe" not in self.recompute_modules:
                self.recompute_modules.append("moe")

        # DeepGEMM's BF16 logits under activation recompute, checked once the recompute options
        # above are final. A checkpoint replay that runs the DSA indexer again selects again,
        # and its selection feeds the recomputed sparse attention, whose backward gives the
        # gradients (and, with the indexer loss on, that loss). cuDNN's BF16 radix top-k, which
        # takes every call DeepSelect declines (all calls with dsa_indexer_topk_backend='cudnn',
        # the narrow ones with 'deepselect'), does not repeat its choice among tied BF16 logits
        # (measured on GB300 with cuDNN frontend 1.31), so a replay could use other keys than
        # the first call, whose output the forward already used. This holds for a frozen
        # indexer as well: its replay without the reuse reruns the dense indexer and top-k.
        if (
            self.dsa_indexer_scorer_backend == "deepgemm"
            and not self.dsa_indexer_reuse_checkpoint_topk
        ):
            replay = None
            if self.recompute_granularity == "full":
                replay = "recompute_granularity='full'"
            elif self.recompute_granularity == "selective" and "core_attn" in (
                self.recompute_modules or []
            ):
                replay = "selective recompute of 'core_attn'"
            if replay is not None:
                raise ValueError(
                    f"dsa_indexer_scorer_backend='deepgemm' with {replay} requires "
                    "dsa_indexer_reuse_checkpoint_topk=True, with the indexer loss on or "
                    "frozen: the checkpoint replay would select the top-k again from BF16 "
                    "logits, and cuDNN's BF16 radix top-k (every call DeepSelect declines) does "
                    "not repeat its choice among tied keys, so the replay could recompute the "
                    "attention (its gradients, and the indexer loss when it is on) on other keys "
                    "than the first call, whose output the forward used. Set "
                    "dsa_indexer_reuse_checkpoint_topk=True (with dsa_indexer_topk_freq > 1), "
                    "use a recompute that does not replay core attention (e.g. selective "
                    "'layernorm'), or dsa_indexer_scorer_backend='cudnn'."
                )

        # A trainable KPool indexer under activation recompute, checked once the recompute
        # options above are final. A checkpoint replay of the DSA layer selects its pools
        # again, and the cuDNN top-k does not repeat its choice among tied scores (nor need
        # the PyTorch top-k after any rounding change), so the replayed sparse attention and
        # indexer loss could use other pools than the first call, whose output the forward
        # used. KPool has no checkpoint top-k reuse, so reject the replaying recomputes.
        if self.dsa_indexer_kpool > 1 and (self.dsa_indexer_loss_coeff or 0.0) > 0:
            replay = None
            if self.recompute_granularity == "full":
                replay = "recompute_granularity='full'"
            elif self.recompute_granularity == "selective" and "core_attn" in (
                self.recompute_modules or []
            ):
                replay = "selective recompute of 'core_attn'"
            if replay is not None:
                raise ValueError(
                    "A trainable KPool indexer (dsa_indexer_kpool > 1 with "
                    f"dsa_indexer_loss_coeff > 0) does not support {replay}: the checkpoint "
                    "replay would select the pools again, and the cuDNN top-k does not repeat "
                    "its choice among tied scores, so the replayed sparse attention and "
                    "indexer loss could use other pools than the first call, whose output the "
                    "forward used. Use a recompute that does not replay core attention (e.g. "
                    "selective 'mla_up_proj' or 'mhc')."
                )

        # Validation for "mhc" in recompute_modules
        if self.recompute_granularity == "selective" and "mhc" in self.recompute_modules:
            if not self.enable_hyper_connections:
                raise ValueError(
                    "'mhc' in recompute_modules requires enable_hyper_connections=True."
                )
            if "mlp" in self.recompute_modules:
                raise ValueError(
                    "'mhc' and 'mlp' in recompute_modules cannot be used together. "
                    "They use different checkpoint mechanisms that may conflict."
                )
            if self.mhc_recompute_layer_num is not None and (
                isinstance(self.mhc_recompute_layer_num, bool)
                or not isinstance(self.mhc_recompute_layer_num, int)
                or self.mhc_recompute_layer_num < 1
            ):
                raise ValueError(
                    "mhc_recompute_layer_num must be a positive integer when "
                    "'mhc' is in recompute_modules."
                )
            if self.fine_grained_activation_offloading and self.offload_modules:
                # mHC checkpoints wrap input_layernorm (inside attn_norm offload context)
                # and pre_mlp_layernorm (inside mlp_norm offload context). The unified
                # recompute trigger runs before GroupCommitFunction.backward() initializes
                # the backward chunk, so tensor_pop hits a None chunk for these modules.
                # Other offload modules (qkv_linear, core_attn, attn_proj, expert_fc1,
                # moe_act) live inside self_attention/MLP which are NOT wrapped by mHC
                # checkpoints, so they are safe to use with mHC recompute -- except
                # under the attention-only CUDA Graph split, which narrows the three
                # attention-scope modules further down in __post_init__ (the split
                # predicate needs normalized cuda_graph_modules, which are not
                # available yet here).
                _MHC_CONFLICTING_OFFLOAD_MODULES = {"attn_norm", "mlp_norm"}
                conflicting = _MHC_CONFLICTING_OFFLOAD_MODULES & set(self.offload_modules)
                if conflicting:
                    raise ValueError(
                        f"'mhc' in recompute_modules is incompatible with "
                        f"offload_modules {conflicting}. The mHC recompute replay starts "
                        f"before the offloading backward chunk is initialized for these "
                        f"modules, causing tensor_pop on a None chunk. Remove "
                        f"{conflicting} from offload_modules or remove 'mhc' from "
                        f"recompute_modules."
                    )

        use_residual_stream_recompute = (
            self.recompute_granularity == "selective"
            and "residual_stream" in self.recompute_modules
        )
        if "residual_stream" in self.recompute_modules and not use_residual_stream_recompute:
            raise ValueError(
                "'residual_stream' in recompute_modules requires "
                "recompute_granularity='selective'."
            )
        if use_residual_stream_recompute:
            if self.wide_residual is None:
                raise ValueError(
                    "'residual_stream' recomputation requires a configured wide residual stream."
                )
            if self.residual_stream_recompute_num_layers is not None and (
                isinstance(self.residual_stream_recompute_num_layers, bool)
                or not isinstance(self.residual_stream_recompute_num_layers, int)
                or self.residual_stream_recompute_num_layers < 1
            ):
                raise ValueError(
                    "residual_stream_recompute_num_layers must be a positive integer or None."
                )
            if self.fine_grained_activation_offloading:
                replay_owned_norms = {"attn_norm", "mlp_norm"} & set(self.offload_modules or [])
                if replay_owned_norms:
                    warnings.warn(
                        "Residual-stream recomputation owns residual reads, connected-branch "
                        "norms, and writes. Fine-grained activation offloading will skip "
                        f"{sorted(replay_owned_norms)} only on connected branches."
                    )
            if self.cuda_graph_impl != "none":
                raise ValueError(
                    "'residual_stream' recomputation requires cuda_graph_impl='none' because "
                    "its Python checkpoint manager remains outside CUDA graph capture."
                )
        elif self.residual_stream_recompute_num_layers is not None:
            raise ValueError(
                "residual_stream_recompute_num_layers requires selective recomputation with "
                "'residual_stream' in recompute_modules."
            )

        use_mhc_recompute = (
            self.recompute_granularity == "selective" and "mhc" in self.recompute_modules
        )
        # NOTE: the mHC-recompute/CUDA-graph capability gate lives further down in
        # __post_init__, after cuda_graph_modules normalization and the deprecated
        # enable_cuda_graph/external_cuda_graph migration, so that string module
        # forms and legacy flags reach the same gate.

        # There is deliberately no mHC-recompute/EP-overlap/CUDA-graph gate here.
        # #5841 inherited one asserting that "explicit group replay is eager-only",
        # then exempted the shapes it had validated. Measured on 4xGB200 against the
        # pre-#5841 tree with that check patched out, EP overlap plus an attn-scope
        # TE graph plus mHC recompute trains cleanly over 15 iterations, with and
        # without VPP (grad norms 4.5-6.7; loss 11.962 -> 11.850 on the PP1 run and
        # 11.964 -> 11.838 on the PP2/VPP2 run). The assertion
        # was false, so the exemptions it needed are gone with it. What the split
        # itself requires is checked further down, under
        # mhc_recompute_attn_cuda_graph_split.

        if self.enable_hyper_connections and not use_mhc_recompute:
            warnings.warn(
                "HyperConnections are enabled but 'mhc' is not in "
                "recompute_modules with selective recompute. Consider adding 'mhc' to "
                "recompute_modules with selective recompute to reduce activation memory."
            )

        # Validation for use_fused_mhc
        if self.use_fused_mhc:
            if not self.enable_hyper_connections:
                raise ValueError("use_fused_mhc requires enable_hyper_connections=True.")
            if self.mhc_norm_eps_inside_sqrt or self.mhc_keep_mappings_in_fp32:
                raise ValueError(
                    "use_fused_mhc does not support mhc_norm_eps_inside_sqrt or "
                    "mhc_keep_mappings_in_fp32; use the unfused mHC path."
                )

        valid_mhc_fused_backends = ("auto", "native", "triton", "cutile")
        if self.mhc_fused_backend not in valid_mhc_fused_backends:
            raise ValueError(
                f"Unknown mhc_fused_backend {self.mhc_fused_backend!r}; expected one of "
                f"{valid_mhc_fused_backends}."
            )
        if self.mhc_fused_backend != "auto" and not self.use_fused_mhc:
            raise ValueError("mhc_fused_backend requires use_fused_mhc=True when set explicitly.")

        if self.enable_mhc_connections and self.inference_fuse_tp_communication:
            raise NotImplementedError(
                "mHC is not compatible with inference_fuse_tp_communication; "
                "that path expects a single residual stream."
            )
        if self.enable_mhc_connections:
            # Dev's GPT combined-1F1B schedule carries mHC streams through VPP
            # and runs mHC post-processing on the compute stream. Main's HybridModel
            # has no equivalent overlap schedule, so keep its restriction scoped.
            if (
                self.is_hybrid_model
                and self.pipeline_model_parallel_size > 1
                and self.overlap_moe_expert_parallel_comm
            ):
                raise NotImplementedError(
                    "mHC HybridModel pipeline parallelism does not support "
                    "overlap_moe_expert_parallel_comm. "
                    "Use the ordinary pipeline schedule for multi-stream residuals."
                )
            if self.fp32_residual_connection:
                raise NotImplementedError(
                    "enable_mhc_connections is not compatible with fp32_residual_connection: "
                    "the multi-stream residual and H_res batched matmul require the same dtype."
                )
            if self.mhc_sinkhorn_iterations < 1:
                raise ValueError(
                    "mhc_sinkhorn_iterations must be >= 1; the Sinkhorn-Knopp backward "
                    f"assumes at least one row-normalization pass, got "
                    f"{self.mhc_sinkhorn_iterations}."
                )

            if self.mhc_init_gating_factor < 0:
                raise ValueError(
                    "mhc_init_gating_factor must be non-negative, got "
                    f"{self.mhc_init_gating_factor}."
                )

        buffer_size = self.fine_grained_offloading_buffer_size_gib
        if buffer_size != 0:
            buffer_bytes = buffer_size * 2**30
            if not math.isfinite(buffer_bytes) or buffer_bytes <= 0:
                raise ValueError("Pinned offload buffer requires a finite positive buffer_size_gib")
            if not self.fine_grained_activation_offloading:
                raise ValueError(
                    "Pinned offload buffer requires fine_grained_activation_offloading"
                )
            capacity = int(buffer_bytes)
            if capacity != buffer_bytes or capacity < 256 or capacity % 256:
                raise ValueError(
                    "Pinned offload buffer capacity must be a positive multiple of 256 bytes, "
                    "so the size in GiB must be a multiple of 2**-22 (for example 152 or "
                    f"152.5); got fine_grained_offloading_buffer_size_gib={buffer_size} "
                    f"({buffer_bytes} bytes)"
                )

        self._validate_attention_residuals()

        if self.fine_grained_activation_offloading:
            assert (
                not self.cpu_offloading
            ), "fine_grained_activation_offloading cannot be enabled with cpu_offloading."
            assert self.offload_modules is not None and len(self.offload_modules) > 0
            allowed_modules = {
                "core_attn",
                "attn_proj",
                "expert_fc1",
                "fused_group_mlp",
                "fused_moe_op",
                "moe_act",
                "attn_norm",
                "mlp_norm",
                "qkv_linear",
                "gdp_qkv",
                "shortcut_post_norm",
            }
            invalid_modules = set(self.offload_modules) - allowed_modules
            assert not invalid_modules, (
                f'Invalid choices for offload_modules: {invalid_modules}. '
                f'Allowed modules are: {allowed_modules}'
            )
            if "attn_proj" in self.offload_modules and "core_attn" not in self.offload_modules:
                raise ValueError(
                    "attn_proj cannot be set to offload_modules alone without core_attn "
                    "because the input of attn_proj is the output of core_attn, "
                    "which is needed in core_attn.backward()."
                )
            if (
                "gdp_qkv" in self.offload_modules
                and self.recompute_granularity == "selective"
                and "gdp_in_proj" in self.recompute_modules
            ):
                raise ValueError(
                    "gdp_qkv cannot be set in offload_modules together with gdp_in_proj in "
                    "recompute_modules, because gdp_in_proj discards the input of the causal "
                    "conv and rematerializes it at the start of the mixer backward, leaving "
                    "nothing for the gdp_qkv offload group to keep on the host."
                )
            if self.recompute_granularity == "selective" and "moe" in self.recompute_modules:
                offload_inside_moe = {"moe_act", "expert_fc1", "fused_group_mlp"} & set(
                    self.offload_modules
                )
                assert not offload_inside_moe, (
                    f"Cannot offload {offload_inside_moe} while recomputing the entire MoE layer. "
                    f"'moe' in recompute_modules wraps the full MoE forward in a checkpoint, "
                    f"so offloading activations inside it is redundant and will cause errors. "
                    f"Either remove 'moe' from --recompute-modules or remove "
                    f"{offload_inside_moe} from --offload-modules."
                )
            assert (
                self.min_offloaded_tensor_size >= 0
            ), "min_offloaded_tensor_size must be non-negative."
            assert (
                self.activation_offload_fraction >= 0 and self.activation_offload_fraction <= 1
            ), "activation_offload_fraction must be in range [0, 1]."
            assert (
                self.delta_offload_bytes_across_pp_ranks >= 0
            ), "delta_offload_bytes_across_pp_ranks must be non-negative."
            if self.fine_grained_offloading_max_inflight_offloads is not None:
                assert (
                    self.fine_grained_offloading_max_inflight_offloads >= 0
                ), "fine_grained_offloading_max_inflight_offloads must be non-negative when set."
            if "fused_group_mlp" in self.offload_modules:
                if not self.use_transformer_engine_op_fuser:
                    raise ValueError("fused_group_mlp requires use_transformer_engine_op_fuser.")
                # "fused_group_mlp" and "expert_fc1" + "moe_act" are equivalent spellings that
                # each GroupedMLP maps onto its own path; listing both is redundant.
                moe_partial_offload = {"expert_fc1", "moe_act"} & set(self.offload_modules)
                if moe_partial_offload:
                    raise ValueError(
                        "fused_group_mlp is equivalent to expert_fc1 + moe_act (each GroupedMLP "
                        "maps either onto its own fused/unfused path), so it cannot be combined "
                        f"with expert_fc1 or moe_act. Remove: {moe_partial_offload}"
                    )

        if self.gdp_cutedsl_kernel:
            assert 0 <= self.gdp_num_chunk_states_to_recompute <= 64, (
                "gdp_num_chunk_states_to_recompute must be in range [0, 64], got "
                f"{self.gdp_num_chunk_states_to_recompute}."
            )

        if self.gtp_remat_opt_in_modules:
            _allowed_gtp_remat_opt_in_modules = {"moe_latent_proj"}
            invalid = set(self.gtp_remat_opt_in_modules) - _allowed_gtp_remat_opt_in_modules
            assert not invalid, (
                f"Invalid choices for gtp_remat_opt_in_modules: {invalid}. "
                f"Allowed modules are: {_allowed_gtp_remat_opt_in_modules}"
            )

        if self.moe_cuda_graph_static_budget_without_paged_stash and self.moe_paged_stash:
            raise ValueError(
                "moe_cuda_graph_static_budget_without_paged_stash is the static budget without "
                "the paged stash; set moe_paged_stash=False (the paged-stash path needs no "
                "opt-in)."
            )

        if self.moe_paged_stash:
            assert not self.cpu_offloading, "moe_paged_stash cannot be enabled with cpu_offloading."
            assert self.moe_expert_rank_capacity_factor is not None, (
                "moe_paged_stash requires moe_expert_rank_capacity_factor to be set; "
                "there is no need to use paged stashing without it."
            )
            moe_offload_conflict = {
                "expert_fc1",
                "moe_act",
                "fused_group_mlp",
                "fused_moe_op",
            } & set(self.offload_modules)
            if moe_offload_conflict:
                raise ValueError(
                    "When moe_paged_stash is enabled, offload_modules must not include "
                    f"expert_fc1, moe_act, or fused_group_mlp "
                    f"(paged stash covers those activations). "
                    f"Remove: {moe_offload_conflict}"
                )
            if not self.use_transformer_engine_op_fuser:
                if not self.moe_use_grouped_tensor:
                    raise ValueError(
                        "moe_paged_stash without use_transformer_engine_op_fuser requires "
                        "moe_use_grouped_tensor=True."
                    )
                if (
                    not self.bias_activation_fusion
                    or not self.gated_linear_unit
                    or self.activation_func not in (F.silu, quick_gelu)
                    or self.moe_mlp_glu_interleave_size is not None
                ):
                    raise ValueError(
                        "moe_paged_stash with the non-op-fuser GroupedTensor path requires "
                        "fused SwiGLU or QuickGeGLU: set bias_activation_fusion=True, "
                        "gated_linear_unit=True, activation_func to silu or quick_gelu, and "
                        "moe_mlp_glu_interleave_size=None."
                    )

        if (
            self.num_layers_in_first_pipeline_stage is not None
            or self.num_layers_in_last_pipeline_stage is not None
        ) and (
            self.account_for_embedding_in_pipeline_split or self.account_for_loss_in_pipeline_split
        ):
            raise ValueError(
                "num_layers_in_first_pipeline_stage and num_layers_in_last_pipeline_stage cannot be"
                "set at the same time with account_for_embedding_in_pipeline_split"
                "and account_for_loss_in_pipeline_split"
            )

        # PP layout
        if self.pipeline_model_parallel_layout is not None:
            # If pipeline layout is set, we will check the conflicts
            # with other pipeline layout arguments.
            any_conflict = (
                self.num_layers_in_first_pipeline_stage is not None
                or self.num_layers_in_last_pipeline_stage is not None
                or self.account_for_embedding_in_pipeline_split
                or self.account_for_loss_in_pipeline_split
            )
            if any_conflict:
                raise ValueError(
                    "pipeline_model_parallel_layout cannot be set"
                    " with other pipeline layout arguments."
                    f" {self.num_layers_in_first_pipeline_stage=},"
                    f" {self.num_layers_in_last_pipeline_stage=},"
                    f" {self.account_for_embedding_in_pipeline_split=},"
                    f" {self.account_for_loss_in_pipeline_split=}."
                )

            # Transfer pipeline_model_parallel_layout from str or list to
            # PipelineParallelLayerLayout
            if isinstance(self.pipeline_model_parallel_layout, str):
                self.pipeline_model_parallel_layout = PipelineParallelLayerLayout.from_str(
                    layout=self.pipeline_model_parallel_layout,
                    pipeline_model_parallel_size=self.pipeline_model_parallel_size,
                )
            elif isinstance(self.pipeline_model_parallel_layout, list):
                # Since list is not hashable, the initialization will not be cached.
                self.pipeline_model_parallel_layout = PipelineParallelLayerLayout(
                    layout=self.pipeline_model_parallel_layout,
                    pipeline_model_parallel_size=self.pipeline_model_parallel_size,
                )

            # Check whether the input VPP size conflicts with the PP layout
            detected_vpp_size = (
                self.pipeline_model_parallel_layout.virtual_pipeline_model_parallel_size
            )
            if self.virtual_pipeline_model_parallel_size is not None:
                assert self.virtual_pipeline_model_parallel_size == detected_vpp_size, (
                    f"virtual_pipeline_model_parallel_size conflicts with"
                    f" pipeline_model_parallel_layout,"
                    f" ({self.virtual_pipeline_model_parallel_size=}, "
                    f" {detected_vpp_size=})"
                )
            elif detected_vpp_size > 1:
                self.virtual_pipeline_model_parallel_size = detected_vpp_size

            # Check whether the layout is valid.
            mtp_was_standalone = self.mtp_standalone
            self.mtp_standalone = self.pipeline_model_parallel_layout.validate_layer_layout(
                num_layers=self.num_layers, mtp_num_layers=self.mtp_num_layers
            )
            if self.mtp_standalone and not mtp_was_standalone:
                # The base config cannot see layout-derived standalone MTP. Warn once when this
                # post-layout transition makes the fixed-shape flag a no-op.
                self._warn_if_pipeline_p2p_fixed_shape_has_no_effect()
            if self.experimental_attention_variant == "dsa" and self.dsa_indexer_topk_freq > 1:
                _validate_dsa_index_share_pipeline_layout(
                    self.pipeline_model_parallel_layout,
                    num_layers=self.num_layers,
                    topk_freq=self.dsa_indexer_topk_freq,
                    skip_topk_offset=self.dsa_indexer_skip_topk_offset,
                )

        # Uneven PP
        elif (
            self.num_layers_in_first_pipeline_stage is not None
            or self.num_layers_in_last_pipeline_stage is not None
        ):
            pipeline_parallel_size = self.pipeline_model_parallel_size
            num_layers = self.num_layers

            if self.num_layers_in_first_pipeline_stage is not None:
                if self.num_layers_in_first_pipeline_stage <= 0:
                    raise ValueError("num_layers_in_first_pipeline_stage must be larger than 0")

                if self.virtual_pipeline_model_parallel_size is not None:
                    if (
                        self.num_layers_in_first_pipeline_stage
                        % self.virtual_pipeline_model_parallel_size
                        != 0
                    ):
                        raise ValueError(
                            f"number of layers at first stage: "
                            f"{self.num_layers_in_first_pipeline_stage}"
                            f"must be divisible by virtual pipeline"
                            f"parallel degree {self.virtual_pipeline_model_parallel_size}"
                        )
                num_layers -= self.num_layers_in_first_pipeline_stage
                pipeline_parallel_size -= 1

            if self.num_layers_in_last_pipeline_stage is not None:
                if self.num_layers_in_last_pipeline_stage <= 0:
                    raise ValueError("num_layers_in_last_pipeline_stage must be larger than 0")

                if self.virtual_pipeline_model_parallel_size is not None:
                    if (
                        self.num_layers_in_last_pipeline_stage
                        % self.virtual_pipeline_model_parallel_size
                        != 0
                    ):
                        raise ValueError(
                            f"number of layers at last stage: "
                            f"{self.num_layers_in_last_pipeline_stage}"
                            f"must be divisible by virtual pipeline"
                            f"parallel degree {self.virtual_pipeline_model_parallel_size}"
                        )
                num_layers -= self.num_layers_in_last_pipeline_stage
                pipeline_parallel_size -= 1

            # Ensure you either have middle pp stages and layers or none of them.
            if bool(num_layers) != bool(pipeline_parallel_size):
                raise ValueError(
                    f"Mismatch: {num_layers} middle layers remaining but {pipeline_parallel_size} "
                    f"middle PP stages available."
                )

            # Here pipeline_parallel_size is the number of middle PP stages. If there are middle
            # PP stages, check number of layers at middle stage is divisible by middle PP size.
            if pipeline_parallel_size and not num_layers % pipeline_parallel_size == 0:
                raise ValueError(
                    f"number of layers at middle stage: {num_layers} must be divisible by"
                    f"the middle pipeline model parallel size {pipeline_parallel_size}"
                )

            # If there are middle PP stages, check number of layers
            # on each middle PP rank is divisible by VPP size.
            if pipeline_parallel_size and self.virtual_pipeline_model_parallel_size is not None:
                num_layers_per_middle_pipeline_rank = num_layers // pipeline_parallel_size
                if (
                    not num_layers_per_middle_pipeline_rank
                    % self.virtual_pipeline_model_parallel_size
                    == 0
                ):
                    raise ValueError(
                        f"number of layers on each middle pipeline rank:"
                        f"{num_layers_per_middle_pipeline_rank} must be divisible by virtual"
                        f"pipeline parallel degree {self.virtual_pipeline_model_parallel_size}"
                    )

        elif (
            self.account_for_embedding_in_pipeline_split or self.account_for_loss_in_pipeline_split
        ):
            if self.virtual_pipeline_model_parallel_size is None:
                num_layers = self.num_layers

                if self.account_for_embedding_in_pipeline_split:
                    num_layers += 1

                if self.account_for_loss_in_pipeline_split:
                    num_layers += 1

                if not num_layers % self.pipeline_model_parallel_size == 0:
                    raise ValueError(
                        f"number of middle layers: {num_layers} must be divisible by "
                        f"middle pipeline_model_parallel_size {self.pipeline_model_parallel_size}"
                    )
            else:
                num_layers = self.num_layers
                if self.account_for_embedding_in_pipeline_split:
                    num_layers += 1

                if self.account_for_loss_in_pipeline_split:
                    num_layers += 1

                if not num_layers % self.pipeline_model_parallel_size == 0:
                    raise ValueError(
                        f"num_layers: {num_layers} after enable"
                        f"account_for_embedding_in_pipeline_split or "
                        f"account_for_loss_in_pipeline_split must be divisible"
                        f"by pipeline_model_parallel_size "
                        f"{self.pipeline_model_parallel_size}"
                    )

                num_layers_per_pipeline_rank = num_layers // self.pipeline_model_parallel_size
                if (
                    not num_layers_per_pipeline_rank % self.virtual_pipeline_model_parallel_size
                    == 0
                ):
                    raise ValueError(
                        f"number of layers on each pipeline rank: {num_layers_per_pipeline_rank}"
                        f"(after enable account_for_embedding_in_pipeline_split or "
                        f"account_for_loss_in_pipeline_split) must be divisible by"
                        f"virtual_pipeline_model_parallel_size"
                        f"{self.virtual_pipeline_model_parallel_size}"
                    )

        if self.apply_query_key_layer_scaling:
            self.attention_softmax_in_fp32 = True

        has_glu_interleave = self.moe_mlp_glu_interleave_size is not None or (
            self.use_grouped_gemm_for_shared_expert
            and self.moe_shared_expert_glu_interleave_size is not None
        )
        if self.gated_linear_unit and has_glu_interleave and self.params_dtype == torch.float32:
            raise ValueError(
                "GLU interleave is not supported with FP32 model parameters. Use BF16 or FP16."
            )
        if self.gated_linear_unit and self.moe_mlp_glu_interleave_size is not None:
            assert self.expert_gtp_weight_remat_size == 1, (
                "Routed expert GLU interleave is not supported with GTP weight sharding. "
                "Disable routed expert GLU interleave or expert GTP weight sharding."
            )
        if (
            self.gated_linear_unit
            and self.use_grouped_gemm_for_shared_expert
            and self.moe_shared_expert_glu_interleave_size is not None
        ):
            assert self.gtp_weight_remat_size == 1, (
                "Shared expert GLU interleave is not supported with GTP weight sharding. "
                "Disable shared expert GLU interleave or GTP weight sharding."
            )

        if self.bias_activation_fusion:
            if self.activation_func not in [F.gelu, F.silu, quick_gelu]:
                raise ValueError(
                    "When bias_activation_fusion is True, activation function should be either "
                    "gelu, swiglu, or quick_geglu"
                )
            if (
                self.activation_func == F.gelu
                and not self.gated_linear_unit
                and not self.add_bias_linear
            ):
                raise ValueError(
                    "When bias_activation_fusion is True, gated_linear_unit is False "
                    "and activation function is gelu, add_bias_linear must also be True."
                )
            if self.activation_func == quick_gelu and not self.gated_linear_unit:
                raise ValueError(
                    "When bias_activation_fusion is True and activation function is quick_gelu, "
                    "gated_linear_unit must be True."
                )
            if self.glu_linear_offset != 0.0 and self.activation_func != quick_gelu:
                raise ValueError(
                    "When bias_activation_fusion is True and glu_linear_offset is non-zero, "
                    "activation function must be quick_gelu."
                )

            if self.use_te_activation_func:
                raise ValueError(
                    "bias_activation_fusion and use_te_activation_func cannot be both true. "
                    "If you use bias in MLP FC1, we recommend setting bias_activation_fusion "
                    "to True and use_te_activation_func to False."
                )

        if self.fused_residual_rmsnorm:
            if self.normalization != "RMSNorm":
                raise ValueError(
                    "fused_residual_rmsnorm is only supported when normalization is RMSNorm."
                )

        if self.use_te_activation_func:
            if self.activation_func not in (F.gelu, F.silu, F.relu, situlu):
                raise ValueError(
                    "TransformerEngine only supports gelu, geglu, silu, swiglu, relu, reglu, "
                    "and situ-glu. "
                    "If you don't want to use TransformerEngine activation function, set "
                    "use_te_activation_func to False"
                )

        if self.activation_func == situlu:
            if not self.gated_linear_unit:
                raise ValueError("SiTU-GLU requires gated_linear_unit=True.")
            if self.activation_func_clamp_value is not None:
                raise ValueError("SiTU-GLU does not use activation_func_clamp_value.")
            if self.glu_linear_offset != 0.0:
                raise ValueError("SiTU-GLU requires glu_linear_offset=0.0.")
            if not math.isfinite(self.situ_glu_beta1) or self.situ_glu_beta1 <= 0:
                raise ValueError("situ_glu_beta1 must be finite and positive.")
            if not math.isfinite(self.situ_glu_beta2) or self.situ_glu_beta2 <= 0:
                raise ValueError("situ_glu_beta2 must be finite and positive.")

        if self.activation_func_tanh_clamp_scale is not None:
            if self.activation_func_tanh_clamp_scale <= 0.0:
                raise ValueError(
                    "activation_func_tanh_clamp_scale must be positive, got "
                    f"{self.activation_func_tanh_clamp_scale}."
                )
            if self.use_te_activation_func:
                raise ValueError(
                    "activation_func_tanh_clamp_scale is not supported with "
                    "use_te_activation_func, since the TE activation modules cannot clamp."
                )
            if self.gated_linear_unit and self.activation_func != F.silu:
                raise ValueError(
                    "activation_func_tanh_clamp_scale with a gated activation is implemented as "
                    "SiTU-GLU, which replaces the swish gate, so it requires silu."
                )
            if self.bias_activation_fusion and not (
                self.activation_func == F.silu and self.gated_linear_unit
            ):
                raise ValueError(
                    "activation_func_tanh_clamp_scale with bias_activation_fusion is only "
                    "implemented for SwiGLU. The fused gelu, geglu and quick_geglu kernels do not "
                    "apply the clamp, so set bias_activation_fusion to False."
                )
            if self.activation_func_clamp_value is not None:
                raise ValueError(
                    "activation_func_tanh_clamp_scale and activation_func_clamp_value both clamp "
                    "the activation input; set only one of them."
                )

        if self.activation_func_tanh_clamp_scale_linear is not None:
            if self.activation_func_tanh_clamp_scale_linear <= 0.0:
                raise ValueError(
                    "activation_func_tanh_clamp_scale_linear must be positive, got "
                    f"{self.activation_func_tanh_clamp_scale_linear}."
                )
            if self.activation_func_tanh_clamp_scale is None:
                raise ValueError(
                    "activation_func_tanh_clamp_scale_linear only clamps the linear half of "
                    "SiTU-GLU, so it requires activation_func_tanh_clamp_scale for the gate half. "
                    "Clamping the linear half alone would leave the gate unbounded."
                )
            if not self.gated_linear_unit:
                raise ValueError(
                    "activation_func_tanh_clamp_scale_linear requires gated_linear_unit."
                )

        if self.activation_func_fp8_input_store:
            if self.activation_func != F.silu or not self.gated_linear_unit:
                raise ValueError("Storing activation input in FP8 is supported only for SwiGLU.")

        if (
            self.activation_func_clamp_value is not None
            and self.activation_func == F.silu
            and self.gated_linear_unit
        ):
            if (
                not math.isfinite(self.activation_func_clamp_value)
                or self.activation_func_clamp_value <= 0
            ):
                raise ValueError(
                    "activation_func_clamp_value for SwiGLU must be finite and greater than zero."
                )
            if self.num_moe_experts is None:
                raise ValueError(
                    "activation_func_clamp_value for SwiGLU is only supported with MoE."
                )
            if self.glu_linear_offset != 0.0:
                raise ValueError(
                    "glu_linear_offset must be zero when activation_func_clamp_value "
                    "is set for SwiGLU."
                )
            if self.use_te_activation_func:
                raise ValueError(
                    "use_te_activation_func must be False "
                    "when activation_func_clamp_value is not None for SwiGLU"
                )

        if self.apply_rope_fusion:
            if self.multi_latent_attention:
                warnings.warn(
                    "apply_rope_fusion for multi-latent attention only supports training. "
                    "It is experimental and may change in future versions."
                )
            else:
                fused_mrope_available = False
                # Triton fused mRoPE supports split-half RoPE only. Keep rotary_interleaved
                # configs on the TE validation path so the TE >= 2.3 check still applies.
                if self.mrope_section is not None and not self.rotary_interleaved:
                    try:
                        from megatron.core.fusions.fused_mrope import is_fused_mrope_available

                        fused_mrope_available = is_fused_mrope_available()
                    except ImportError:
                        fused_mrope_available = False

                if self.rotary_interleaved and not fused_mrope_available:
                    if not is_te_min_version("2.3.0"):
                        raise ValueError(
                            "rotary_interleaved does not work with apply_rope_fusion for "
                            "TE < 2.3.0. Please install TE >= 2.3.0"
                        )

                from megatron.core.models.common.embeddings.rope_utils import (
                    fused_apply_rotary_pos_emb,
                    fused_apply_rotary_pos_emb_thd,
                )

                if (
                    fused_apply_rotary_pos_emb is None
                    and fused_apply_rotary_pos_emb_thd is None
                    and not fused_mrope_available
                ):
                    raise ValueError(
                        "apply_rope_fusion is not available. Please install TE >= 1.4 "
                        "or Triton for fused mRoPE."
                    )

        if self.fused_single_qkv_rope:
            if self.attention_output_gate:
                raise ValueError("fused_single_qkv_rope does not support gated attention for now.")

        if self.multi_latent_attention and self.rotary_interleaved:
            raise ValueError("rotary_interleaved does not work with multi_latent_attention.")

        # MuP (Maximal Update Parameterization) configuration
        if self.use_mup:
            # Default base_hidden_size to hidden_size (base model case, width_mult=1.0)
            if self.mup_base_hidden_size is None:
                self.mup_base_hidden_size = self.hidden_size
            assert self.mup_base_hidden_size > 0, "--mup-base-hidden-size must be positive."
            # Compute width multiplier
            self.mup_width_mult = self.hidden_size / self.mup_base_hidden_size

            # MuP attention scaling: 1/d_head instead of 1/sqrt(d_head).
            if self.softmax_scale is None:
                base_head_scale = (
                    1.0 if self.mup_base_head_dim is None else self.mup_base_head_dim**0.5
                )
                self.softmax_scale = base_head_scale / (self.kv_channels**self.mup_attn_scale_power)

            # MuP output scaling: scale logits by 1/width_mult to keep outputs O(1).
            # Only auto-set if user hasn't explicitly configured it.
            if self.mup_output_mult == 1.0 and self.mup_width_mult != 1.0:
                self.mup_output_mult = 1.0 / self.mup_width_mult

            overridden_init_methods = []
            if self.init_method is not None:
                overridden_init_methods.append("init_method")
            if self.output_layer_init_method is not None:
                overridden_init_methods.append("output_layer_init_method")
            if overridden_init_methods:
                overridden_init_methods_text = " and ".join(overridden_init_methods)
                verb = "is" if len(overridden_init_methods) == 1 else "are"
                warnings.warn(
                    "use_mup is enabled, but custom "
                    + overridden_init_methods_text
                    + f" {verb} set. This may break MuP initialization assumptions.",
                    UserWarning,
                )

        # Set the embedding init method.
        # NOTE: This block must run AFTER the MuP block above but BEFORE the init_method
        # block below. When MuP is enabled and init_method is None (the common case),
        # embedding_init_method is set here using the unscaled init_method_std, while
        # init_method (set below) gets MuP width-scaling. This ordering ensures embeddings
        # use the base (unscaled) initialization as required by MuP.
        if self.embedding_init_method_std is None:
            # By default, use the same init std as you use for every other non-output layer.
            self.embedding_init_method_std = self.init_method_std

        if self.embedding_init_method is None:
            if self.init_method is None or (self.embedding_init_method_std != self.init_method_std):
                # In this case, we set both the init method and the embedding init method to
                #  whatever std value requested (or defaulted) for the embedding_init_layer
                self.embedding_init_method = init_method_normal(self.embedding_init_method_std)
            else:
                # Replicate the current behavior where if you are not changing the std of the
                #  embedding init differently and the init method is set, we fallback to the
                #  init method for this layer. Since we are here after an OR we know that
                #  init_method is not None
                self.embedding_init_method = self.init_method

        if self.init_method is None:
            if self.use_mup:
                # MuP: scale std by 1/sqrt(width_mult).
                self.init_method = init_method_normal(
                    self.init_method_std / math.sqrt(self.mup_width_mult)
                )
            else:
                self.init_method = init_method_normal(self.init_method_std)

        if self.output_layer_init_method is None:
            if self.use_mup:
                # MuP: depth and width scaling for output layers.
                self.output_layer_init_method = mup_scaled_init_method_normal(
                    self.init_method_std,
                    self.num_layers,
                    self.mup_width_mult,
                    multiplier=2.0 if not self.is_hybrid_model else 1.0,
                )
            else:
                self.output_layer_init_method = scaled_init_method_normal(
                    self.init_method_std,
                    self.num_layers,
                    multiplier=2.0 if not self.is_hybrid_model else 1.0,
                )

        if self.num_moe_experts is not None and self.add_bias_linear:
            assert (
                self.expert_tensor_parallel_size == 1
            ), "Bias in Moe is only supported when ETP==1"

        if self.moe_router_enable_expert_bias and self.moe_router_score_function not in (
            "sigmoid",
            "sqrtsoftplus",
        ):
            raise ValueError(
                "Expert bias for aux-loss-free routing only supports 'sigmoid' and 'sqrtsoftplus' "
                "score functions. Please set --moe-router-score-function to 'sigmoid' or "
                "'sqrtsoftplus', or unset --moe-router-enable-expert-bias."
            )

        if self.moe_num_hash_layers > 0:
            assert (
                self.hash_moe_vocab_size is not None and self.hash_moe_vocab_size > 0
            ), "hash_moe_vocab_size must be positive when moe_num_hash_layers > 0."
            assert (
                self.num_moe_experts is not None
            ), "num_moe_experts must be set when moe_num_hash_layers > 0."
            if not 1 <= self.moe_router_topk <= self.num_moe_experts:
                raise ValueError("Hash MoE requires 1 <= moe_router_topk <= num_moe_experts.")
            if self.pipeline_model_parallel_size > 1 and not self.is_hybrid_model:
                assert self.pipeline_model_parallel_layout is not None, (
                    "pipeline_model_parallel_layout must be set when using hash MoE "
                    "layers with pipeline parallelism (PP > 1)."
                )
                embedding_stage = self.pipeline_model_parallel_layout.layout[0][0]
                n_decoders_with_embedding = embedding_stage.count(LayerType.decoder)
                assert self.moe_num_hash_layers <= n_decoders_with_embedding, (
                    "All hash MoE layers must currently share the virtual pipeline stage "
                    "that owns the embedding. The embedding stage has "
                    f"{n_decoders_with_embedding} decoder layers, but "
                    f"moe_num_hash_layers={self.moe_num_hash_layers}."
                )
            assert (
                not self.overlap_moe_expert_parallel_comm
            ), "overlap_moe_expert_parallel_comm does not support hash MoE layers yet."

        if self.num_moe_experts and self.fp8:
            # TE version below 1.7.0 will raise Error when handle zeros tokens for expert
            if not is_te_min_version("1.7.0.dev0"):
                raise ValueError(
                    "Only transformer-engine>=1.7.0 supports MoE FP8 training, "
                    f"but your version is {get_te_version()}."
                )

            if self.moe_grouped_gemm and not is_te_min_version("1.11.0"):
                raise ValueError(
                    "Only transformer-engine>=1.11.0 supports FP8 grouped gemm, "
                    f"but your version is {get_te_version()}."
                )

        if self.moe_router_padding_for_fp8:
            # enable moe_router_padding_for_quantization
            warnings.warn(
                "--moe-router-padding-for-fp8 is going to be deprecated. "
                "Use --moe-router-padding-for-quantization instead."
            )
            self.moe_router_padding_for_quantization = True

        if self.moe_router_padding_for_quantization:
            if self.fp8 is None and self.fp4 is None:
                raise ValueError(
                    "fp8/fp4 must be specified when moe_router_padding_for_quantization is True."
                )

            if self.moe_token_dispatcher_type in ["allgather", "alltoall_seq"]:
                raise ValueError(
                    "allgather and alltoall_seq dispatcher does not support "
                    "moe_router_padding_for_quantization."
                )

        if (
            self.moe_router_topk == 1
            and self.moe_router_score_function == "softmax"
            and not self.moe_router_pre_softmax
            and self.moe_router_load_balancing_type != "sinkhorn"
        ):
            # Requires applying softmax before selecting the top-k when k is 1,
            # since softmax on a [num_tokens, 1] would yield a zero gradient.
            raise ValueError("Please use --moe-router-pre-softmax when topk is 1.")

        if self.moe_router_group_topk:
            if self.moe_router_topk_limited_devices:
                raise ValueError(
                    "moe_router_topk_limited_devices is deprecated and replaced by "
                    "moe_router_group_topk and moe_router_num_groups."
                )
            if not self.moe_router_num_groups:
                raise ValueError(
                    "When using group limited routing, moe_router_num_groups must be specified."
                )
            else:
                assert self.num_moe_experts % self.moe_router_num_groups == 0, (
                    f"num_moe_experts ({self.num_moe_experts}) should be divisible by "
                    f"moe_router_num_groups ({self.moe_router_num_groups})."
                )
                assert self.moe_router_group_topk <= self.moe_router_num_groups, (
                    f"moe_router_group_topk ({self.moe_router_group_topk}) should be smaller than "
                    f"moe_router_num_groups ({self.moe_router_num_groups})."
                )
        elif self.moe_router_topk_limited_devices:
            warnings.warn(
                "moe_router_topk_limited_devices is deprecated. Use moe_router_group_topk and "
                "moe_router_num_groups instead."
            )
            self.moe_router_group_topk = self.moe_router_topk_limited_devices
            self.moe_router_num_groups = self.expert_model_parallel_size

        if self.enable_cuda_graph or self.external_cuda_graph:
            assert (
                self.cuda_graph_impl == "none"
            ), "Do not use enable_cuda_graph or external_cuda_graph with cuda_graph_impl."
            assert (
                not self.enable_cuda_graph or not self.external_cuda_graph
            ), "enable_cuda_graph and external_cuda_graph cannot be enabled at the same time."

            if self.enable_cuda_graph:
                warnings.warn('enable_cuda_graph is deprecated, use cuda_graph_impl=local instead.')
                self.cuda_graph_impl = "local"
            if self.external_cuda_graph:
                warnings.warn(
                    'external_cuda_graph is deprecated, '
                    'use cuda_graph_impl=transformer_engine instead.'
                )
                self.cuda_graph_impl = "transformer_engine"

        if self.cuda_graph_static_dynamic_cp:
            assert self.cuda_graph_impl == "full_iteration", (
                "--cuda-graph-static-dynamic-cp is only valid with "
                "cuda_graph_impl='full_iteration'."
            )
            assert (
                self.dynamic_context_parallel
            ), "--cuda-graph-static-dynamic-cp requires --dynamic-context-parallel."
            assert self.sequence_packing_scheduler == 'default_dynamic_cp', (
                "--cuda-graph-static-dynamic-cp requires "
                "sequence_packing_scheduler='default_dynamic_cp'."
            )

        if self.dynamic_context_parallel:
            # Captured graphs bake in static communicators, so they cannot follow the
            # per-microbatch CP group that dynamic context parallelism selects at runtime.
            # NOTE(nightly-sync 26_10_2026): dev has since implemented packed-DSA
            # dynamic CP under CUDA graphs as an experimental-but-supported path --
            # is_packed_dsa_cp_cuda_graph_experimental() takes dynamic_context_parallel
            # as an explicit input and only warns (see the warnings.warn call later in
            # this method, plus PACKED_DSA_CP_CUDA_GRAPH_WARNING's "set
            # cuda_graph_impl='none' to use the supported eager path"). Main's blanket
            # rejection would make that whole path unreachable, so scope it to the
            # configurations main wrote it for. Main's guard tests set neither
            # experimental_attention_variant="dsa" nor the dynamic-pack scheduler, so
            # the predicate is False for them and they still raise --
            # test_transformer_config.py::test_dynamic_context_parallel_validation and
            # test_hybrid_context_parallel_args.py::
            # test_hybrid_context_parallel_rejects_cuda_graph_impl hold, as does dev's
            # test_attention_variant_dsa.py::
            # test_packed_dsa_cp_cuda_graph_warning_boundary[dynamic_te_mlp].
            packed_dsa_cp_cuda_graphs = is_packed_dsa_cp_cuda_graph_experimental(
                experimental_attention_variant=self.experimental_attention_variant,
                sequence_packing_scheduler=self.sequence_packing_scheduler,
                dynamic_context_parallel=self.dynamic_context_parallel,
                context_parallel_size=self.context_parallel_size,
                cuda_graph_impl=self.cuda_graph_impl,
            )
            # Full-iteration graphs validate dynamic CP with the THD checks below, which
            # accept it only through the explicit cuda_graph_static_dynamic_cp certificate.
            assert (
                self.cuda_graph_impl in ("none", "full_iteration") or packed_dsa_cp_cuda_graphs
            ), "Dynamic context parallelism not supported with CUDA Graph"
            assert (
                self.calculate_per_token_loss
            ), "Dynamic context parallelism must be used with calculate_per_token_loss"
            # The router z-loss still scales by the static TP x CP group, not the runtime one.
            assert (
                self.moe_z_loss_coeff is None
            ), "Dynamic context parallelism not supported with moe_z_loss_coeff"

        if self.cuda_graph_scope is not None:
            assert self.cuda_graph_modules in (
                "full",
                None,
                [],
            ), "cuda_graph_scope and cuda_graph_modules cannot be set together."
            warnings.warn(
                "cuda_graph_scope is deprecated, use cuda_graph_modules instead.",
                DeprecationWarning,
                stacklevel=2,
            )

            # CudaGraphScope is preserved as a standalone class (not an alias of CudaGraphModule)
            # so pre-refactor checkpoint values deserialize with the correct member identity.
            # Convert to string names here so normalize_cuda_graph_modules handles them uniformly.
            def _scope_to_str(s):
                return s.name if isinstance(s, CudaGraphScope) else s

            scope = self.cuda_graph_scope
            if isinstance(scope, list):
                self.cuda_graph_modules = [_scope_to_str(s) for s in scope]
            else:
                self.cuda_graph_modules = _scope_to_str(scope)
            self.cuda_graph_scope = None

        normalized_scopes, deprecated_scopes, used_full_scope = normalize_cuda_graph_modules(
            self.cuda_graph_modules
        )
        validate_deprecated_cuda_graph_modules_migration_inputs(
            deprecated_scopes, self.cuda_graph_impl, self.inference_cuda_graph_scope
        )
        if used_full_scope:
            warnings.warn(
                "full scope is deprecated. "
                "Use empty cuda_graph_modules to capture the whole layer."
            )
        for scope, attr, value in deprecated_scopes:
            migration = get_deprecated_cuda_graph_modules_migration(
                scope, attr, value, self.cuda_graph_impl
            )
            if migration is None:
                warnings.warn(
                    f"cuda_graph_modules '{scope}' is deprecated and has no effect when "
                    "cuda_graph_impl='none'. Use cuda_graph_impl='local' with "
                    "inference_cuda_graph_scope='block' to enable inference CUDA graphs.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                continue
            migration_attr, migration_value = migration
            warnings.warn(
                f"cuda_graph_modules '{scope}' is deprecated. "
                f"Use {migration_attr}={migration_value!r} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            setattr(self, migration_attr, migration_value)
        self.cuda_graph_modules = normalized_scopes
        assert all(
            isinstance(scope, CudaGraphModule) for scope in self.cuda_graph_modules
        ), f"cuda_graph_modules must be a list of CudaGraphModule, got {self.cuda_graph_modules}."

        assert self.cuda_graph_impl in [
            "none",
            "transformer_engine",
            "local",
            "full_iteration",
        ], f"Invalid cuda graph implementation: {self.cuda_graph_impl}"

        if self.cuda_graph_thd_max_packed_sequences is not None:
            # Dev's --thd-max-packed-sequences already provides a static THD capacity with its own
            # padding and graph path, so the two capacity settings must not be combined.
            assert self.thd_max_packed_sequences is None, (
                "cuda_graph_thd_max_packed_sequences and thd_max_packed_sequences both set the "
                "static THD capacity; set only one of them."
            )
            assert self.sequence_packing_scheduler == "dp_balanced"
            assert not self.dynamic_context_parallel
            pad_enabled = self.pad_packed_seq_alignment is not None or (
                self.fp8 is not None and self.fp8_recipe == Fp8Recipe.mxfp8
            )
            assert self.cuda_graph_thd_max_packed_sequences >= (
                2 if pad_enabled else 1
            ), "THD metadata capacity must leave room for the dummy padding document."
        # These constraints belong to the cuda_graph_thd_max_packed_sequences path. THD CUDA
        # graphs configured with thd_max_packed_sequences keep the checks below.
        scheduler_te_graphs = (
            self.sequence_packing_scheduler is not None
            and self.cuda_graph_impl == "transformer_engine"
            and self.cuda_graph_thd_max_packed_sequences is not None
        )
        if scheduler_te_graphs and self.pipeline_model_parallel_size > 1:
            assert not self.overlap_moe_expert_parallel_comm and not self.delay_wgrad_compute
            assert not self.moe_paged_stash
        if scheduler_te_graphs:
            assert self.pad_packed_seq_alignment in ("max", self.max_seqlen_per_dp_cp_rank)
            assert self.cuda_graph_thd_max_packed_sequences is not None
            assert self.cuda_graph_modules == [
                CudaGraphModule.attn
            ], "Scheduler-produced THD CUDA graphs currently support attention capture only."
            assert is_te_min_version("2.18.0"), "Packed TE graphs require TE >= 2.18.0."

        self.inference_cuda_graph_scope = normalize_inference_cuda_graph_scope(
            self.inference_cuda_graph_scope, self.cuda_graph_impl
        )

        assert self.inference_cuda_graph_scope in ALLOWED_INFERENCE_SCOPES[self.cuda_graph_impl], (
            "Invalid inference CUDA graph scope "
            f"{self.inference_cuda_graph_scope.name!r} for cuda_graph_impl="
            f"{self.cuda_graph_impl!r}."
        )
        assert not (
            self.cuda_graph_impl == "full_iteration" and self.cuda_graph_modules
        ), 'cuda_graph_modules must be empty when cuda_graph_impl="full_iteration".'

        if (
            self.cuda_graph_impl == "full_iteration"
            and self.dsa_indexer_kpool > 1
            and (self.dsa_indexer_loss_coeff or 0.0) > 0
        ):
            # The trainable KPool loss path has no full-iteration capture test yet.
            raise ValueError(
                "A trainable KPool indexer (dsa_indexer_kpool > 1 with dsa_indexer_loss_coeff "
                "> 0) does not support cuda_graph_impl='full_iteration'."
            )

        if (
            self.mlp_chunks_for_training > 1
            and (self.num_moe_experts or 0) > 0
            and self.cuda_graph_impl != "none"
            and (
                is_whole_moe_cuda_graph_scope(self.cuda_graph_modules)
                or CudaGraphModule.moe_router in self.cuda_graph_modules
                or CudaGraphModule.moe_preprocess in self.cuda_graph_modules
            )
        ):
            raise ValueError(
                "Chunked MoE training does not support CUDA graphs that capture MoE routing "
                "or dispatch. Use attention-only capture or unchunked MoE execution."
            )

        if self.moe_megakernel_backend == "mok":
            if self.cuda_graph_impl in ("local", "transformer_engine"):
                # Empty modules mean whole-layer capture here, not full_iteration.
                # Per-layer replay needs per-microbatch ownership or recomputation
                # of MOK's saved schedule/activations; this bridge has no stash integration.
                if not self.cuda_graph_modules:
                    raise ValueError(
                        "MOK does not support per-layer whole-layer CUDA Graph capture"
                    )
                if any(
                    scope in self.cuda_graph_modules
                    for scope in (
                        CudaGraphModule.moe,
                        CudaGraphModule.moe_router,
                        CudaGraphModule.moe_preprocess,
                    )
                ):
                    raise ValueError(
                        "MOK does not support per-layer CUDA Graph scopes containing "
                        "moe/moe_router/moe_preprocess"
                    )
            elif self.cuda_graph_impl not in ("none", "full_iteration"):
                raise ValueError(f"MOK does not support cuda_graph_impl={self.cuda_graph_impl!r}")
        if (
            self.fine_grained_activation_offloading
            and self.offload_modules
            and self.cuda_graph_impl == "transformer_engine"
            and not self.cuda_graph_modules
        ):
            warnings.warn(
                "Fine-grained activation offloading with Transformer Engine whole-layer "
                "CUDA Graph capture (empty cuda_graph_modules) does not currently install "
                "the per-module offload event boundary. This pre-existing limitation is "
                "shared by GPTModel and HybridModel and may cause CUDA capture dependency "
                "errors. Use explicit partial scopes containing the relevant region ('attn' "
                "for attention-side offload or 'moe_router' for partial MoE expert offload) "
                "until whole-layer offload integration is fixed.",
                UserWarning,
                stacklevel=2,
            )

        delayed_expert_modules = {"expert_fc1", "moe_act", "fused_group_mlp", "fused_moe_op"} & set(
            self.offload_modules or []
        )
        delayed_partial_expert_offload = (
            self.fine_grained_activation_offloading
            and self.delay_offload_until_cuda_graph
            and self.cuda_graph_impl == "transformer_engine"
            and CudaGraphModule.moe_router in self.cuda_graph_modules
            and bool(delayed_expert_modules)
        )
        if (
            delayed_partial_expert_offload
            and self.is_hybrid_model
            and self.enable_hyper_connections
        ):
            warnings.warn(
                "HybridModel mHC wrappers do not currently support "
                "delay_offload_until_cuda_graph for expert offloads "
                f"{sorted(delayed_expert_modules)}. Their eager expert continuation "
                "commits offloads immediately; captured attention offloads are unaffected. "
                "Disable delay_offload_until_cuda_graph until the Hybrid delayed queue has "
                "an explicit end-of-iteration drain.",
                UserWarning,
                stacklevel=2,
            )
        elif delayed_partial_expert_offload:
            # TODO: replace this compatibility warning with a supported explicit
            # end-of-iteration drain for the final delayed expert group.
            log_single_rank(
                logger,
                logging.WARNING,
                "Delayed expert offload currently flushes only at a later Transformer Engine "
                "CUDA Graph replay. The final eager expert group can remain queued and be "
                "discarded by the pipeline reset without a D2H copy, reducing the intended "
                "memory saving. Disable delay_offload_until_cuda_graph to commit every expert "
                "group immediately until an explicit end-of-iteration drain is implemented.",
            )
        # mHC selective recompute composes with CUDA graphs on two paths: the
        # opt-in attention-only split, and whole-range capture for everything
        # else. This gate must stay below the cuda_graph_modules normalization
        # and the deprecated flag migration above:
        # earlier placement would compare unnormalized string module forms and let
        # enable_cuda_graph/external_cuda_graph bypass the gate entirely.
        # Two things about mHC recompute depend on CUDA graphs regardless of the
        # split, and both are wrong-result mechanisms rather than lost savings, so
        # they fail closed whether or not the split is on.
        #
        # full_iteration with dropout: RNG state cannot be rewound inside stream
        # capture, so a captured recompute replays a different dropout mask than
        # its forward.
        if (
            use_mhc_recompute
            and self.cuda_graph_impl == "full_iteration"
            and (self.hidden_dropout != 0.0 or self.attention_dropout != 0.0)
        ):
            raise ValueError(
                "mHC recompute with cuda_graph_impl='full_iteration' requires "
                "hidden_dropout=0 and attention_dropout=0: RNG state cannot be "
                "rewound inside CUDA graph capture, so a captured recompute "
                "would replay a different dropout mask than its forward pass."
            )

        # local per-layer capture: CheckpointWithoutOutput.checkpoint() bypasses
        # only under is_graph_warmup(), not is_graph_capturing(), so the local
        # implementation records the checkpoint bodies and their registration into
        # the layer graph. Replays run no Python, so nothing re-registers while the
        # group-end discard still runs eagerly -- and the local backward graph
        # captures torch.autograd.grad, so a recompute hook recorded there fires
        # under stream capture, where the RNG rewind either raises (cloned
        # snapshot) or silently replays a different dropout mask (live snapshot).
        # That is the same failure full_iteration fails closed on above. Nothing is
        # forfeited by rejecting: a captured checkpoint recovers no memory either
        # way, so this combination has no upside to preserve.
        if use_mhc_recompute and self.cuda_graph_impl == "local":
            raise ValueError(
                "mHC recompute is not supported with cuda_graph_impl='local': the "
                "local per-layer capture records the mHC checkpoints and their "
                "recompute hooks into the layer graphs, where the backward-time "
                "RNG rewind cannot run. Use cuda_graph_impl='transformer_engine', "
                "cuda_graph_impl='full_iteration' with dropout disabled, or "
                "disable CUDA graphs."
            )

        # Everything else #5841 gated is a property of the attention-only split, so
        # it is checked only when the split is asked for. With the switch off an mHC
        # layer captures the same range as any other layer and behaves as it did
        # before the split existed -- the configurations that reaches were running
        # then, and rejecting them was the regression this PR undoes.
        if (
            use_mhc_recompute
            and not self.mhc_recompute_attn_cuda_graph_split
            and not self.is_hybrid_model  # hybrid_block emits its own capture-scope warning
            and self.cuda_graph_impl == "transformer_engine"
            and list(self.cuda_graph_modules or []) == [CudaGraphModule.attn]
            and set(self.recompute_modules) <= {"mhc", "mla_up_proj"}
        ):
            # Exactly the shape that ran the #5841 split implicitly: such configs
            # hit this branch when they omit the new switch, and whole-attention
            # capture -- while correct -- is not equivalent: the mHC producer is
            # captured (its checkpoint no longer pays) and the static hidden input
            # grows from [s, b, C] to [s, b, n*C]. Say so once at config time,
            # since the alternative is a silent memory regression relative to the
            # split. Only recommend the switch for supported recompute modules.
            warnings.warn(
                "mHC recompute with an attn-scope Transformer Engine CUDA Graph is "
                "capturing the whole attention range: the captured mHC producer's "
                "checkpoint is not recovered and the static graph input is "
                "[s, b, n*C]. Set mhc_recompute_attn_cuda_graph_split=True for the "
                "attention-only split, which keeps the producer eager and shrinks "
                "the captured input to [s, b, C].",
                UserWarning,
                stacklevel=2,
            )

        if self.mhc_recompute_attn_cuda_graph_split and not use_mhc_recompute:
            # The split exists to keep the eager mHC recompute producer outside the
            # captured consumer; without mHC recompute there is nothing to split
            # and the flag changes nothing. Warn rather than reject so a config
            # that toggles recompute off for an ablation does not have to also
            # remember this flag.
            warnings.warn(
                "mhc_recompute_attn_cuda_graph_split has no effect without mHC "
                "selective recompute (recompute_granularity='selective' with 'mhc' "
                "in recompute_modules).",
                UserWarning,
                stacklevel=2,
            )

        if use_mhc_recompute and self.mhc_recompute_attn_cuda_graph_split:
            if self.cuda_graph_impl != "transformer_engine":
                raise ValueError(
                    "mhc_recompute_attn_cuda_graph_split requires "
                    f"cuda_graph_impl='transformer_engine', got "
                    f"{self.cuda_graph_impl!r}: the split is a Transformer Engine "
                    "per-layer capture."
                )
            if list(self.cuda_graph_modules or []) != [CudaGraphModule.attn] or set(
                self.recompute_modules
            ) - {"mhc", "mla_up_proj"}:
                raise ValueError(
                    "mhc_recompute_attn_cuda_graph_split requires "
                    "cuda_graph_modules=[attn] with recompute_modules=[mhc] or "
                    "[mhc, mla_up_proj]: the split "
                    "captures input-layernorm plus self-attention only, so the eager mHC "
                    "producer stays outside the captured consumer. Clear "
                    "mhc_recompute_attn_cuda_graph_split to capture the whole attention "
                    "range instead."
                )
            if self.fine_grained_activation_offloading:
                # HyperConnectionTransformerLayer._te_cuda_graph_capture replaces
                # TransformerLayer's implementation for the split rather than extending
                # it, so it never plants the offload synchronization edges the full-layer
                # capture plants -- backward_record() on the graph input and
                # forward_record() after capture. _set_offload_modules turns on
                # offload_module_in_cuda_graph for exactly these modules without
                # consulting the split predicate, so replay still hands TE the offload
                # stream and event while capture planted no edges, and the copies race
                # the captured attention. The failure is silent activation corruption,
                # so fail closed. Without the split the override falls through to the
                # parent, which does plant them -- hence this lives under the switch.
                # (The replay half of the same gap is fixed rather than rejected: see
                # _replay_mhc_attention_consumer.)
                attn_scope_offload = {"qkv_linear", "core_attn", "attn_proj"} & set(
                    self.offload_modules or []
                )
                if attn_scope_offload:
                    raise ValueError(
                        f"mhc_recompute_attn_cuda_graph_split is incompatible with "
                        f"offload_modules {sorted(attn_scope_offload)}: the split capture "
                        f"path omits the offload stream synchronization the full-layer "
                        f"capture path performs, so the offload copies can race the "
                        f"captured attention. Drop {sorted(attn_scope_offload)} from "
                        f"offload_modules, or clear mhc_recompute_attn_cuda_graph_split."
                    )

        graph_captures_attention = cuda_graph_captures_attention(self)

        if self.dsa_cp_balance_indexer_graph_dynamic_packs:
            if self.dynamic_context_parallel or self.context_parallel_size <= 1:
                raise ValueError(
                    "CUDA-graphed balanced DSA dynamic-pack routing requires fixed context "
                    "parallelism with context_parallel_size > 1 and dynamic_context_parallel=False."
                )
            if self.max_seqlen_per_dp_cp_rank is None:
                raise ValueError(
                    "CUDA-graphed balanced DSA dynamic-pack routing requires "
                    "max_seqlen_per_dp_cp_rank to define the fixed per-rank graph capacity."
                )
            if self.max_seqlen_per_dp_cp_rank <= 0:
                raise ValueError(
                    "CUDA-graphed balanced DSA dynamic-pack routing requires a positive "
                    "max_seqlen_per_dp_cp_rank."
                )
            if self.max_seqlen_per_dp_cp_rank % 2 != 0:
                raise ValueError(
                    "CUDA-graphed balanced DSA dynamic-pack routing requires an even "
                    "max_seqlen_per_dp_cp_rank because every rank scores two fixed-size halves."
                )
            from megatron.core.transformer.experimental_attention_variant.dsa_fused_safety import (
                FUSED_INDEXER_MAX_SAFE_ROWS,
            )

            if self.max_seqlen_per_dp_cp_rank // 2 > FUSED_INDEXER_MAX_SAFE_ROWS:
                raise ValueError(
                    "CUDA-graphed balanced DSA dynamic-pack routing would issue fused "
                    "indexer calls "
                    f"with {self.max_seqlen_per_dp_cp_rank // 2} rows, above the verified-safe "
                    f"limit of {FUSED_INDEXER_MAX_SAFE_ROWS}. Increase CP or reduce "
                    "max_seqlen_per_dp_cp_rank."
                )
            graph_dynamic_pp_vpp = (
                self.pipeline_model_parallel_size > 1
                or (self.virtual_pipeline_model_parallel_size or 1) > 1
            )
            if graph_dynamic_pp_vpp and not self.cuda_graph_dynamic_microbatches:
                raise ValueError(
                    "CUDA-graphed balanced DSA dynamic-pack routing with PP/VPP requires "
                    "cuda_graph_dynamic_microbatches=True so each in-flight forward owns a "
                    "distinct CUDA graph input slot until its backward completes."
                )
            if self.overlap_moe_expert_parallel_comm or self.delay_wgrad_compute:
                raise ValueError(
                    "CUDA-graphed balanced DSA dynamic-pack routing does not yet support "
                    "overlap_moe_expert_parallel_comm or delay_wgrad_compute: those modes force "
                    "CUDA graph capture back to the runtime microbatch count instead of the THD "
                    "packing upper bound, so a still-live graph input slot could be reused."
                )
        if (
            self.dsa_cp_balance_indexer
            and not self.dsa_cp_balance_indexer_graph_dynamic_packs
            and graph_captures_attention
            and (
                self.pipeline_model_parallel_size > 1
                or (self.virtual_pipeline_model_parallel_size or 1) > 1
            )
        ):
            # The legacy graph path pins one static pack composition and cannot
            # disambiguate the different PackedSeqParams views hosted by PP/VPP.
            raise ValueError(
                "dsa_cp_balance_indexer with attention-capturing CUDA graphs currently "
                "supports PP/VPP only when dynamic-pack routing is inferred from "
                "cuda_graph_impl='transformer_engine' and "
                "sequence_packing_scheduler='dp_balanced'. Use those settings, disable "
                "attention capture, or disable pipeline parallelism."
            )

        if is_packed_dsa_cp_cuda_graph_experimental(
            experimental_attention_variant=self.experimental_attention_variant,
            sequence_packing_scheduler=self.sequence_packing_scheduler,
            dynamic_context_parallel=self.dynamic_context_parallel,
            context_parallel_size=self.context_parallel_size,
            cuda_graph_impl=self.cuda_graph_impl,
        ):
            warnings.warn(PACKED_DSA_CP_CUDA_GRAPH_WARNING, stacklevel=2)

        cp_layout_conversion_required = is_gated_delta_net_variant(
            self.experimental_attention_variant
        )
        # (dsa_cp_balance_indexer does NOT belong in this predicate: the balanced DSA
        # indexer operates natively on the contiguous layout and performs no
        # module-local THD CP layout conversion.)
        if (
            (self.context_parallel_size > 1 or self.dynamic_context_parallel)
            and self.sequence_packing_scheduler is not None
            and graph_captures_attention
            and cp_layout_conversion_required
        ):
            raise ValueError(
                "THD context parallel layout conversion is required for this model "
                "configuration, but it is not supported by CUDA graph capture that includes "
                "attention "
                f"(experimental_attention_variant={self.experimental_attention_variant!r}, "
                f"cuda_graph_impl={self.cuda_graph_impl!r}, "
                f"cuda_graph_modules={self.cuda_graph_modules!r})."
            )
        if (
            self.mtp_repeated_layer_shared_components
            and graph_captures_attention
            and self.cuda_graph_impl != "full_iteration"
        ):
            raise ValueError(
                "mtp_repeated_layer_shared_components does not support per-layer CUDA graph "
                "scopes that capture attention. Use a MoE-only scope or a full-iteration graph "
                "that contains the complete MTP producer-consumer chain."
            )

        assert not (
            self.moe_shortcut_connection
            and self.cuda_graph_impl != "none"
            and not (
                self.cuda_graph_impl == "local"
                and self.inference_cuda_graph_scope == InferenceCudaGraphScope.block
            )
        ), (
            "moe_shortcut_connection supports CUDA graphs only with "
            "cuda_graph_impl='local' and inference_cuda_graph_scope='block'."
        )

        if self.pipeline_model_parallel_prewarm:
            assert (
                self.pipeline_model_parallel_size > 1
            ), "pipeline_model_parallel_prewarm requires pipeline_model_parallel_size > 1."

        if self.cuda_graph_impl != "none":

            if self.cpu_offloading and self.cuda_graph_impl != "full_iteration":
                raise ValueError("CUDA graphs not supported with CPU offloading.")

            # Check cuda graph scopes for per-layer implementations.
            if self.cuda_graph_impl in ("local", "transformer_engine"):
                if self.cuda_graph_impl == "local":
                    # local impl doesn't currently distinguish between moe_preprocess or moe_router
                    # so just set both if either is specified.
                    if (
                        CudaGraphModule.moe_router in self.cuda_graph_modules
                        or CudaGraphModule.moe_preprocess in self.cuda_graph_modules
                    ):
                        if CudaGraphModule.moe_router not in self.cuda_graph_modules:
                            self.cuda_graph_modules.append(CudaGraphModule.moe_router)
                        if CudaGraphModule.moe_preprocess not in self.cuda_graph_modules:
                            self.cuda_graph_modules.append(CudaGraphModule.moe_preprocess)

                if self.cuda_graph_impl != "transformer_engine":
                    assert not self.cuda_graph_dynamic_microbatches, (
                        "cuda_graph_dynamic_microbatches is only supported with "
                        "cuda_graph_impl=transformer_engine."
                    )

                assert (
                    CudaGraphModule.moe not in self.cuda_graph_modules
                    or CudaGraphModule.moe_router not in self.cuda_graph_modules
                ), 'cuda_graph_modules must not contain both moe and moe_router.'
                if CudaGraphModule.moe_preprocess in self.cuda_graph_modules:
                    assert (
                        CudaGraphModule.moe_router in self.cuda_graph_modules
                    ), 'moe_preprocess cuda graph is only supported with moe_router cuda graph.'
                if self.num_moe_experts is None or self.num_moe_experts <= 1:
                    assert (
                        CudaGraphModule.moe not in self.cuda_graph_modules
                        and CudaGraphModule.moe_router not in self.cuda_graph_modules
                    ), 'moe cuda graph is only supported for MoE.'
                else:
                    if self.moe_layer_freq == 1 or (
                        isinstance(self.moe_layer_freq, list) and 0 not in self.moe_layer_freq
                    ):
                        assert CudaGraphModule.mlp not in self.cuda_graph_modules, (
                            'mlp cuda graph is only supported for dense layers, '
                            'but not found in the model.'
                        )
                    if self.moe_virtual_expert_load_balance:
                        # The virtual-expert planner keeps its routing metadata private to one
                        # forward, which only the whole-layer moe scope preserves.
                        assert not {
                            CudaGraphModule.moe_router,
                            CudaGraphModule.moe_preprocess,
                        } & set(self.cuda_graph_modules), (
                            'virtual-expert load balancing supports the moe CUDA graph scope only; '
                            'moe_router and moe_preprocess are not supported.'
                        )
                    elif (
                        self.moe_expert_capacity_factor is None
                        or not self.moe_pad_expert_input_to_capacity
                    ):
                        if CudaGraphModule.moe in self.cuda_graph_modules:
                            validate_moe_cuda_graph_support(self)
                        if self.moe_token_dispatcher_type == 'alltoall' and (
                            self.moe_expert_capacity_factor is not None
                            or self.moe_router_padding_for_fp8
                        ):
                            assert CudaGraphModule.moe_preprocess not in self.cuda_graph_modules, (
                                'moe_preprocess cuda graph is not supported when there are '
                                'DtoH copies and synchronizations in the preprocess step.'
                            )

            te_whole_moe_paged_stash = (
                self.cuda_graph_impl == "transformer_engine"
                and is_whole_moe_cuda_graph_scope(self.cuda_graph_modules)
                and self.moe_paged_stash
            )
            if te_whole_moe_paged_stash:
                if not is_te_min_version("2.19.0"):
                    raise ValueError(
                        "Transformer Engine whole-MoE CUDA graphs with paged stash require "
                        f"Transformer Engine >= 2.19.0, but found {get_te_version()}."
                    )
                assert not self.cuda_graph_dynamic_microbatches, (
                    "Transformer Engine whole-MoE CUDA graphs with paged stash require a fixed "
                    "runtime microbatch schedule; cuda_graph_dynamic_microbatches is not "
                    "supported."
                )
                assert self.cuda_graph_warmup_steps >= 2, (
                    "Transformer Engine whole-MoE CUDA graphs with paged stash require at least "
                    "2 cuda_graph_warmup_steps to record the pipeline schedule before capture."
                )

            if self.cuda_graph_impl == "full_iteration" and self.moe_paged_stash:
                assert self.cuda_graph_warmup_steps >= 2, (
                    "Full-iteration CUDA graphs with paged stash require at least two eager "
                    "warmup steps to discover the stash schedule and allocate its buffers "
                    "before capture."
                )

            if self.recompute_granularity:
                if self.recompute_granularity != "selective":
                    assert (
                        self.cuda_graph_impl == "full_iteration"
                    ), "full recompute is only supported with full iteration CUDA graph."
                else:
                    # The recompute module should be inside or outside of the graph scope.
                    # Recompute module coverring graph scope is not allowed.
                    if (
                        self.cuda_graph_impl == "transformer_engine"
                        and "moe" in self.recompute_modules
                    ):
                        assert (
                            CudaGraphModule.moe_router not in self.cuda_graph_modules
                        ), "moe recompute is not supported with moe_router CUDA graph with: "
                        "--cuda-graph-impl transformer_engine."

                    # Graphed recompute module doesn't accept random number.
                    # full_cudagraph means either full_iteration impl or an empty per-layer scope
                    # (which captures the whole layer).
                    if self.cuda_graph_impl == "full_iteration" or not self.cuda_graph_modules:
                        full_cudagraph = True
                    else:
                        full_cudagraph = False
                    if self.attention_dropout != 0.0:
                        assert (
                            not full_cudagraph
                            and CudaGraphModule.attn not in self.cuda_graph_modules
                        ) or "core_attn" not in self.recompute_modules, (
                            "attention dropout is not supported with graphed attention "
                            "recomputation."
                        )
                    if self.hidden_dropout != 0.0:
                        assert (
                            (
                                not full_cudagraph
                                and CudaGraphModule.mlp not in self.cuda_graph_modules
                            )
                            or "mlp" not in self.recompute_modules
                        ) and (
                            (
                                not full_cudagraph
                                and CudaGraphModule.moe not in self.cuda_graph_modules
                            )
                            or "moe" not in self.recompute_modules
                        ), "hidden dropout is not supported with graphed MLP/MoE recomputation."
                    if self.moe_input_jitter_eps is not None:
                        assert (
                            not full_cudagraph
                            and CudaGraphModule.moe not in self.cuda_graph_modules
                        ) or "moe" not in self.recompute_modules, (
                            "moe_input_jitter_eps is not supported with graphed moe recomputation."
                        )

                    if (
                        self.gtp_weight_remat_size > 1
                        and self.cuda_graph_impl == "local"
                        and (self.fp8 is not None or self.fp4 is not None)
                        and self.moe_shared_expert_intermediate_size is not None
                        and not self.moe_shared_expert_overlap
                        and (
                            full_cudagraph
                            or CudaGraphModule.moe in self.cuda_graph_modules
                            or CudaGraphModule.moe_router in self.cuda_graph_modules
                        )
                    ):
                        assert "shared_experts" not in self.recompute_modules, (
                            "GTP + local CUDA graphs that capture shared_experts "
                            "(moe_router/moe scope) cannot recompute it under fp8/fp4: "
                            "te_checkpoint requires .backward(), but the local fwd-graph "
                            "warmup uses .grad(). Drop 'shared_experts' from "
                            "--recompute-modules (GTP-shard + offload instead), or use "
                            "--cuda-graph-impl full_iteration."
                        )

            if self.fine_grained_activation_offloading:
                offload_modules = set(self.offload_modules or [])
                if self.cuda_graph_impl == "local":
                    local_supported_offload_modules = {
                        "expert_fc1",
                        "moe_act",
                        "fused_group_mlp",
                        "fused_moe_op",
                    }
                    unsupported_offload_modules = offload_modules - local_supported_offload_modules
                    assert not unsupported_offload_modules, (
                        "fine-grained activation offloading with cuda_graph_impl='local' "
                        "only supports offload_modules 'expert_fc1', 'moe_act', and "
                        "'fused_group_mlp'. "
                        f"Unsupported offload_modules: {sorted(unsupported_offload_modules)}."
                    )
                    assert self.cuda_graph_modules, (
                        "fine-grained activation offloading with cuda_graph_impl='local' "
                        "is not supported with whole-layer CUDA graph capture."
                    )
                local_partial_moe_offload = (
                    self.cuda_graph_impl == "local"
                    and bool(offload_modules)
                    and offload_modules
                    <= {"expert_fc1", "moe_act", "fused_group_mlp", "fused_moe_op"}
                    and CudaGraphModule.moe not in self.cuda_graph_modules
                )
                assert (
                    self.cuda_graph_impl in ("transformer_engine", "full_iteration")
                    or local_partial_moe_offload
                ), (
                    "fine-grained activation offloading is only supported with "
                    "transformer_engine CUDA graph implementation or local CUDA graph "
                    "implementation with partial MoE offload. Local partial CUDA graphs "
                    "are supported only for expert_fc1, moe_act, or fused_group_mlp "
                    "offload when the full MoE module is not captured."
                )
                assert (
                    CudaGraphModule.moe not in self.cuda_graph_modules
                ), "Token-drop MoE is temporarily not supported with activation offloading."
                assert self.cuda_graph_warmup_steps > 0, (
                    "cuda_graph_warmup_steps must be greater than 0 when enabling "
                    "fine-grained activation offloading."
                )
                if self.cuda_graph_impl == "full_iteration":
                    assert self.fine_grained_offloading_max_inflight_offloads is not None, (
                        "fine_grained_offloading_max_inflight_offloads must be set when using "
                        "fine-grained activation offloading with full-iteration CUDA graphs "
                    )

        # Only meaningful for MoE models; dense models never dispatch tokens,
        # so the (unused) dispatcher default must not fail validation.
        if self.num_moe_experts is not None and self.moe_token_dispatcher_type in ["allgather"]:
            if self.variable_seq_lengths is True:
                raise ValueError(
                    f"Token dispatcher type: {self.moe_token_dispatcher_type} does not support "
                    f"variable sequence length, please use alltoall dispatcher instead."
                )

        if self.moe_permute_fusion:
            from megatron.core.transformer.moe.moe_utils import (
                fused_permute,
                fused_permute_with_probs,
                fused_sort_chunks_by_index,
                fused_sort_chunks_by_index_with_probs,
                fused_unpermute,
            )

            if (
                fused_permute is None
                or fused_permute_with_probs is None
                or fused_sort_chunks_by_index is None
                or fused_sort_chunks_by_index_with_probs is None
                or fused_unpermute is None
            ):
                raise ValueError("fused permutation is not available. Please install TE >= 2.1.0.")

        if self.overlap_moe_expert_parallel_comm:
            # TODO: remove this after we fix the hang issue with torch version < 2.6.0
            assert is_torch_min_version(
                "2.6.0"
            ), "A2A Overlap encounters hang issue with torch version < 2.6.0"
            if self.pipeline_model_parallel_size > 1:
                assert self.virtual_pipeline_model_parallel_size is not None, (
                    "If enabling EP A2A overlap, virtual_pipeline_model_parallel_size "
                    "must be specified when pipeline_model_parallel_size > 1"
                )
            # Expert model parallelism requirements
            assert (
                self.expert_model_parallel_size > 1
            ), 'overlap_moe_expert_parallel_comm is only supported with expert model parallelism'
            assert self.moe_token_dispatcher_type in [
                'alltoall',
                'flex',
            ], 'overlap_moe_expert_parallel_comm is supported with alltoall/flex token dispatcher'

            if self.recompute_granularity == 'full':
                # Full recompute runs per layer segment; recompute_method /
                # recompute_num_layers control the decoder grouping and are validated by
                # the shared checks above. MTP under 'block' and the FP8/FP4 block window
                # intentionally differ from the non-overlap checkpoint path. See
                # megatron/core/models/common/model_chunk_schedule_plan.py.
                # Segment replay is currently supported only in eager execution,
                # including when the generic full-iteration graph checks allow recompute.
                assert self.cuda_graph_impl == "none", (
                    "overlap_moe_expert_parallel_comm full recompute is not yet supported "
                    "together with CUDA graphs (cuda_graph_impl != \"none\")."
                )
                # The replay is hand-rolled rather than a checkpoint primitive, so it
                # cannot shard the retained segment input across TP ranks.
                assert not self.distribute_saved_activations, (
                    'overlap_moe_expert_parallel_comm full recompute does not support '
                    'distribute_saved_activations: the segment replay does not go through '
                    'a checkpoint primitive, so the retained input is not sharded.'
                )
                # MTP is segmented under both methods here, so unlike
                # MultiTokenPredictionLayer._checkpointed_forward there is no 'block'
                # exemption. The 'uniform' restriction below is config parity with that
                # function's own assert, not a constraint of this schedule - multi-layer
                # decoder segments hand the mHC bridge over correctly.
                if self.mtp_num_layers and self.recompute_method == 'uniform':
                    assert (
                        self.recompute_num_layers == 1
                    ), 'recompute_num_layers must be 1 for MTP recompute'
                # With dropout the forward RNG stream is interleaved across microbatches
                # in the 1F1B schedule and cannot yet be faithfully replayed.
                assert self.attention_dropout == 0.0 and self.hidden_dropout == 0.0, (
                    'overlap_moe_expert_parallel_comm full recompute currently requires '
                    'attention_dropout==0 and hidden_dropout==0 (RNG replay across the '
                    'interleaved 1F1B schedule is not yet supported for nonzero dropout)'
                )
                # Delayed-scaling FP8 accumulates amax into a persistent
                # amax_history across microbatches. Both the initial no_grad forward
                # and the backward-time recompute run under the delayed FP8 autocast,
                # and this path does not enter TE's activation-recompute
                # (recompute_phase) machinery that te_checkpoint uses to snapshot and
                # restore FP8 metadata, so the recompute would update amax_history a
                # second time and silently diverge. Current-scaling recipes
                # (tensorwise / mxfp8 / blockwise) derive scales from the current
                # tensor each pass, so the replayed forward re-derives identical
                # scales (validated bitwise-identical to recompute-off); only delayed
                # scaling is rejected here.
                assert not (self.fp8 and self.fp8_recipe == Fp8Recipe.delayed), (
                    'overlap_moe_expert_parallel_comm full recompute is not yet supported '
                    'with delayed-scaling FP8 (fp8_recipe="delayed"): the backward-time '
                    'recompute would double-update the persistent amax_history. Use a '
                    'current-scaling recipe (tensorwise / mxfp8 / blockwise) instead.'
                )
                # The offload manager pairs a forward-pushed group with the backward that
                # pops it. Under full recompute the initial forward saves nothing and the
                # replay pushes its groups immediately before its own backward, which does
                # not fit that pairing.
                assert not self.fine_grained_activation_offloading, (
                    "overlap_moe_expert_parallel_comm full recompute is not yet supported "
                    "together with fine_grained_activation_offloading."
                )
                # Paged stash numbers layers and indexes its captured pipeline schedule from a
                # process-wide manager (PagedStashManager.current_layer /
                # current_schedule_index), advanced on every group commit. Under full recompute
                # the initial no_grad forward and the segment replay both commit the same layer
                # while only the replay registers a backward, and the segment snapshots do not
                # cover that manager, so its bookkeeping no longer matches the execution order.
                assert not self.moe_paged_stash, (
                    "overlap_moe_expert_parallel_comm full recompute is not yet supported "
                    "together with moe_paged_stash."
                )
            else:
                assert self.recompute_method is None, (
                    'disable recomputation method when enabling ' 'overlap_moe_expert_parallel_comm'
                )
                assert self.recompute_num_layers is None, (
                    'recompute_num_layers must be None when enabling '
                    'overlap_moe_expert_parallel_comm'
                )
            assert (
                "moe" not in self.recompute_modules
            ), 'disable moe in recompute_modules when enabling overlap_moe_expert_parallel_comm'

            # Check if bf16 or fp16 is used
            assert (
                self.bf16 or self.fp16
            ), 'overlap_moe_expert_parallel_comm is only supported with bf16 or fp16 model'

            assert (
                not self.moe_shared_expert_overlap
            ), 'disable moe_shared_expert_overlap when enabling overlap_moe_expert_parallel_comm'
            assert self.mtp_num_layers is None or self.mtp_num_layers >= 0, (
                "mtp_num_layers must be non-negative when enabling "
                "overlap_moe_expert_parallel_comm."
            )
            if self.mtp_num_layers is not None and self.mtp_num_layers > 1:
                # The schedule plan runs each MTP layer module as its own layer plan and
                # chains the depths in its callables instead of calling
                # MultiTokenPredictionBlock.forward, so depth-level features that live in
                # that forward (or need a cross-depth hand-off) are gated here.
                assert not self.mtp_use_repeated_layer, (
                    "mtp_use_repeated_layer with mtp_num_layers > 1 is not yet supported with "
                    "overlap_moe_expert_parallel_comm: the schedule plan builds one layer plan "
                    "per MTP layer module, so a shared layer would run only one depth."
                )
                assert not self.mtp_hsm, (
                    "mtp_hsm is not yet supported with overlap_moe_expert_parallel_comm: the "
                    "hidden-state mixing runs in MultiTokenPredictionBlock.forward, which the "
                    "overlap schedule does not call."
                )
                assert not self.enable_mhc_connections, (
                    "enable_mhc_connections with mtp_num_layers > 1 is not yet supported with "
                    "overlap_moe_expert_parallel_comm: the overlap schedule feeds each MTP depth "
                    "the contracted, normalized output of the previous depth instead of its "
                    "multi-stream output."
                )
                assert self.recompute_granularity != "full", (
                    "full recompute with mtp_num_layers > 1 is not yet supported with "
                    "overlap_moe_expert_parallel_comm: each MTP depth is its own recompute "
                    "segment, and replaying a later depth would reuse the no-grad outputs of "
                    "the earlier depths and drop their loss gradients."
                )

            # NCCL EP (ncclep flex backend) mirrors hybridep's comm/compute overlap, but a few
            # configs are not yet safe under the 1F1B split and are gated here.
            if (
                self.moe_token_dispatcher_type == 'flex'
                and self.moe_flex_dispatcher_backend == 'ncclep'
            ):
                assert not (
                    self.fine_grained_activation_offloading
                    and 'expert_fc1' in (self.offload_modules or [])
                ), (
                    "overlap_moe_expert_parallel_comm with ncclep does not support offloading "
                    "'expert_fc1': it forces expert FC1 to save the raw bf16 input, which the "
                    'overlap path eagerly frees.'
                )

            if self.cuda_graph_impl != "none":
                if self.cuda_graph_impl == "transformer_engine":
                    # Empty cuda_graph_modules means whole-layer capture, which
                    # covers the MoE/MLP part just like an explicit moe/mlp
                    # scope does, so it must be rejected here too — the replay
                    # asserts the same condition at runtime.
                    assert (
                        self.cuda_graph_modules
                        and CudaGraphModule.moe not in self.cuda_graph_modules
                        and CudaGraphModule.mlp not in self.cuda_graph_modules
                    ), (
                        'CUDA graph capture covering the MoE/MLP part (scope moe '
                        'or mlp, or empty cuda_graph_modules meaning whole-layer '
                        'capture) is not supported with '
                        'overlap_moe_expert_parallel_comm'
                    )

        # Check delay_wgrad_compute compatibility
        if self.delay_wgrad_compute:
            assert (
                self.overlap_moe_expert_parallel_comm
            ), 'overlap_moe_expert_parallel_comm must be enabled when enabling delay_wgrad_compute'
            if self.cuda_graph_impl == "transformer_engine":
                assert is_te_min_version("2.10.0"), (
                    'TE version >= 2.10.0 is required for delay_wgrad_compute with '
                    'partial cuda graph'
                )

        if self.overlap_dispatch_backward_with_experts_wgrad:
            assert not self.overlap_moe_expert_parallel_comm, (
                'overlap_moe_expert_parallel_comm must be disabled when enabling '
                'overlap_dispatch_backward_with_experts_wgrad.'
            )
            assert is_te_min_version(
                "2.3.0"
            ), 'TE version >= 2.3.0 is required for overlap_dispatch_backward_with_experts_wgrad'
            assert not self.delay_wgrad_compute, (
                'delay_wgrad_compute and overlap_dispatch_backward_with_experts_wgrad '
                'are mutually exclusive; use only one'
            )

        if self.ep_overlap_early_attn_memory_release:
            assert self.overlap_moe_expert_parallel_comm, (
                'overlap_moe_expert_parallel_comm must be enabled when enabling '
                'ep_overlap_early_attn_memory_release'
            )

        if self.ep_overlap_use_scheduled_tensor_release:
            if self.moe_ncclep_zero_copy:
                # NCCL-EP zero-copy routes persistent symmetric-memory buffers through the 1F1B
                # schedule nodes. Scheduled release would take ownership of those shared buffers
                # and empty their storage, bypassing ScheduleNode's symmetric-memory exemption.
                raise ValueError(
                    'moe_ncclep_zero_copy is not supported with '
                    'ep_overlap_use_scheduled_tensor_release'
                )
            assert self.overlap_moe_expert_parallel_comm, (
                'overlap_moe_expert_parallel_comm must be enabled when enabling '
                'ep_overlap_use_scheduled_tensor_release'
            )

        if has_context_parallelism and self.cp_comm_type is not None:
            if isinstance(self.cp_comm_type, list):
                assert len(self.cp_comm_type) == self.num_layers, (
                    f"Length of cp_comm_type ({len(self.cp_comm_type)}) should equal to "
                    f"the total number of transformer layers ({self.num_layers})!"
                )
            else:
                assert isinstance(
                    self.cp_comm_type, str
                ), "Unsupported communication type for context parallelism!"

        assert (
            self.pipeline_model_parallel_size > 0
        ), f"Pipeline model parallel size must be larger than 0 \
            when enable --standalone-embedding-stage and --standalone-loss-stage"

        if (
            self.num_moe_experts is not None
            and self.num_moe_experts >= 32
            and not self.moe_router_dtype
        ):
            warnings.warn(
                "Using a large number of experts (e.g. >=32) without fp32 routing. "
                "Consider enabling moe_router_dtype for better numerical stability."
            )
        if self.symmetric_ar_type is not None:
            if not HAVE_PACKAGING:
                raise ImportError(
                    "packaging is not installed. Please install it with `pip install packaging`."
                )
            assert is_torch_min_version("2.7.0a0"), "Must have at least torch version 2.7 or higher"
            assert is_te_min_version("2.3.0") or get_te_version() == PkgVersion(
                "2.3.0.dev0+39c0e70"
            ), "Must have at least TE version 2.3 or higher to use symmetric memory all reduce"

        if self.rotary_base_per_layer is not None:
            if self.mtp_num_layers is not None:
                total_num_layers = self.num_layers + self.mtp_num_layers
            else:
                total_num_layers = self.num_layers
            assert len(self.rotary_base_per_layer) == total_num_layers, (
                f"rotary_base_per_layer length ({len(self.rotary_base_per_layer)}) "
                f"must equal num_layers ({total_num_layers})"
            )

        if self.no_rope_freq:
            assert not self.flash_decode, "flash_decode cannot be used with no_rope."
            if isinstance(self.no_rope_freq, int):
                assert self.num_layers % self.no_rope_freq == 0, (
                    f"no_rope_freq={self.no_rope_freq} should be "
                    f"divisible by num_layers={self.num_layers}."
                )
                # Convert integer pattern to list pattern
                # e.g. no_rope=4 with num_layers=8 becomes [0,0,0,1,0,0,0,1]
                pattern = [0] * (self.no_rope_freq - 1) + [1]
                self.no_rope_freq = pattern * (self.num_layers // self.no_rope_freq)
            else:
                assert len(self.no_rope_freq) == self.num_layers, (
                    f"Length of no_rope list ({len(self.no_rope_freq)}) must match "
                    f"the number of layers ({self.num_layers})"
                )

        if self.fallback_to_eager_attn:
            assert self.transformer_impl == "transformer_engine", (
                f"fallback_to_eager_attn is only available with transformer_engine implementation,"
                f" but got {self.transformer_impl=}."
            )

        if self.fallback_to_eager_attn or self.transformer_impl == "local":
            if has_context_parallelism and self.cp_comm_type is not None:
                all_cp_comm_types_are_all_gather = (
                    all(item == "all_gather" for item in self.cp_comm_type)
                    if isinstance(self.cp_comm_type, list)
                    else self.cp_comm_type == "all_gather"
                )
                if not all_cp_comm_types_are_all_gather:
                    raise ValueError(
                        f"fallback_to_eager_attn only supports all_gather communication type "
                        f"for context parallelism, but got {self.cp_comm_type=} instead."
                    )

        if self.transformer_impl == "inference_optimized":
            assert self.normalization == "RMSNorm"
            assert not self.layernorm_zero_centered_gamma
            assert not self.add_bias_linear
            assert not self.add_qkv_bias
            assert not self.use_kitchen

        if self.dsa_fwd_use_dense_attn:
            assert (
                self.experimental_attention_variant == "dsa"
            ), "dsa_fwd_use_dense_attn requires experimental_attention_variant='dsa'."
        if self.dsa_indexer_mode == "simplified":
            assert (
                self.experimental_attention_variant == "dsa"
            ), "dsa_indexer_mode='simplified' requires experimental_attention_variant='dsa'."
        if self.dsa_reset_indexer_on_load:
            assert (
                self.experimental_attention_variant == "dsa"
            ), "dsa_reset_indexer_on_load requires experimental_attention_variant='dsa'."

        if self.experimental_attention_variant == "dsa":
            assert self.dsa_indexer_mode in (
                'standard',
                'simplified',
            ), "dsa_indexer_mode must be 'standard' or 'simplified'."
            simplified_indexer = self.dsa_indexer_mode == 'simplified'
            # The dense indexer warmup and the indexer reset were built for, and have only
            # been exercised with, the simplified indexer. The standard DeepSeek indexer
            # reaches the same code paths, so refuse the combination rather than let an
            # untested one run.
            assert (
                simplified_indexer or not self.dsa_fwd_use_dense_attn
            ), "dsa_fwd_use_dense_attn requires dsa_indexer_mode='simplified'."
            assert (
                simplified_indexer or not self.dsa_reset_indexer_on_load
            ), "dsa_reset_indexer_on_load requires dsa_indexer_mode='simplified'."
            if simplified_indexer:
                assert (
                    self.num_query_groups == 1
                ), "The initial simplified DSA implementation requires num_query_groups == 1."
                assert self.dsa_indexer_n_heads in (None, 1), (
                    "Simplified DSA derives one indexer Q head from the single KV group; "
                    "leave dsa_indexer_n_heads unset or set it to 1."
                )
                assert self.dsa_indexer_head_dim is None or self.dsa_indexer_head_dim > 0, (
                    "Simplified DSA requires a positive dsa_indexer_head_dim when "
                    "explicitly set."
                )
                assert (
                    self.dsa_indexer_topk is not None and self.dsa_indexer_topk > 0
                ), "dsa_indexer_topk must be set to a positive integer when using DSA."
                self.dsa_indexer_n_heads = 1
                if self.dsa_indexer_head_dim is None:
                    self.dsa_indexer_head_dim = self.kv_channels
                # Simplified DSA scores a plain Q/K dot product, with no Hadamard rotation to
                # apply. dsa_indexer_rotate_activation defaults True for the standard indexer,
                # so resolve it here rather than making every simplified config turn it off.
                self.dsa_indexer_rotate_activation = False
            else:
                # The standard indexer belongs to DSA over MLA, which upstream reaches through
                # the 'D' layer-pattern symbol. That symbol sets experimental_attention_variant
                # for the user without supplying indexer parameters, so requiring them here
                # would reject a configuration upstream considers valid. Sanity-check what is
                # set and leave the rest to that path's own owner.
                assert (
                    self.dsa_indexer_topk is None or self.dsa_indexer_topk > 0
                ), "dsa_indexer_topk must be positive when set."
            # These limits are DSGroupedSelfAttention's, and the simplified indexer is the only
            # signal the config has for it. Non-MLA alone also caught standard-indexer
            # DSAttention with one query group, which has none of them.
            dsa_over_gqa = not self.multi_latent_attention and self.dsa_indexer_mode == 'simplified'
            # 'none' is the field default and means "no fused kernels" on the MLA path. The GQA
            # path has no such mode, so resolve it to the chunked min-memory backend -- the one
            # intended for production -- rather than failing. Note this is not a literal reading
            # of "none": that backend does use Triton kernels. Resolve before anything reads the
            # field, so the checks below see the backend that will actually run.
            if dsa_over_gqa and self.dsa_kernel_backend == 'none':
                self.dsa_kernel_backend = 'min-memory-triton'
            min_memory_dsa_backend = self.dsa_kernel_backend in (
                'min-memory-triton',
                'min-memory-torch',
            )
            dense_dsa_warmup = self.dsa_fwd_use_dense_attn
            assert (
                not dense_dsa_warmup or min_memory_dsa_backend
            ), "dsa_fwd_use_dense_attn requires a min-memory dsa_kernel_backend."
            # The simplified indexer has only ever been exercised on the GQA path. Rather than
            # let an untested combination run, refuse it; the MLA path keeps the standard indexer.
            assert not (
                self.multi_latent_attention and self.dsa_indexer_mode == 'simplified'
            ), "dsa_indexer_mode='simplified' is not supported with multi_latent_attention."

            if dsa_over_gqa:
                assert self.dsa_kernel_backend in (
                    'min-memory-triton',
                    'min-memory-torch',
                    'reference',
                ), (
                    "DSA over GQA supports dsa_kernel_backend in ('min-memory-triton', "
                    f"'min-memory-torch', 'reference'); got {self.dsa_kernel_backend!r}. "
                    "'tilelang' and 'cudnn' select fused kernels and are MLA-only."
                )
                # DSA over MLA supports CP/SP (upstream gates CP on cp_comm_type=allgather
                # below). The GQA path does not: its min-memory kernels have no
                # sequence-parallel gather and no CP support yet.
                assert (
                    self.context_parallel_size == 1
                ), "Context parallelism is not supported by DSA over GQA."
                assert (
                    not self.sequence_parallel
                ), "Sequence parallelism is not supported by DSA over GQA."
                # Fused RoPE packing covers DSA over MLA only; it is untested on the GQA path.
                assert not self.apply_rope_fusion, "RoPE fusion is not supported by DSA over GQA."
            if min_memory_dsa_backend:
                if dense_dsa_warmup:
                    assert not self.dsa_indexer_use_sparse_loss, (
                        "dsa_fwd_use_dense_attn uses dense indexer loss; do not set "
                        "dsa_indexer_use_sparse_loss."
                    )
                    assert (
                        self.dsa_indexer_loss_coeff or 0.0
                    ) > 0.0, "dsa_fwd_use_dense_attn requires dsa_indexer_loss_coeff > 0."
                else:
                    assert (
                        self.dsa_indexer_loss_coeff or 0.0
                    ) > 0.0, "min-memory dsa_kernel_backend requires dsa_indexer_loss_coeff > 0."
                assert simplified_indexer or self.dsa_indexer_rotate_activation, (
                    "min-memory dsa_kernel_backend requires dsa_indexer_rotate_activation for "
                    "the standard DeepSeek indexer."
                )

        if self.inference_fuse_tp_communication:
            assert self.transformer_impl == "inference_optimized", (
                "inference_fuse_tp_communication is only supported "
                "for inference_optimized transformer implementation."
            )
            assert (
                self.num_moe_experts is None
            ), "--inference-fuse-tp-communication is not supported for MoE models."

        if self.inference_disable_triton_nvls_kernels:
            assert self.transformer_impl == "inference_optimized", (
                "inference_disable_triton_nvls_kernels is only supported "
                "for inference_optimized transformer implementation."
            )

        if self.flash_attention_version is not None:
            assert self.flash_attention_version in (2, 3, 4), (
                "flash_attention_version must be one of 2, 3, or 4, got "
                f"{self.flash_attention_version}"
            )

        if self.moe_ep_invariant_combine:
            if not self.batch_invariant_mode:
                raise ValueError("moe_ep_invariant_combine requires batch_invariant_mode=True.")
            if self.num_moe_experts:
                from megatron.core.transformer.moe.ep_invariant_combine import check_ep_size

                check_ep_size(self.num_moe_experts, self.expert_model_parallel_size)
            if self.transformer_impl == "inference_optimized" and (
                self.inference_grouped_gemm_backend
                not in (InferenceGroupedGemmBackend.TORCH, InferenceGroupedGemmBackend.VLLM)
            ):
                raise ValueError(
                    "moe_ep_invariant_combine supports inference_grouped_gemm_backend="
                    "'torch' or 'vllm' for inference-optimized MoE: FlashInfer sums a "
                    "token's routes inside its kernel."
                )

        if self.batch_invariant_mode:
            from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
                _BATCH_INVARIANT_BACKENDS,
                _resolve_backend,
            )

            # "deepgemm" is deprecated: warn and run as "te_native".
            self.batch_invariant_backend = _resolve_backend(self.batch_invariant_backend)
            # argparse validates via the Literal annotation; guard here too so
            # programmatic TransformerConfig construction fails at build time
            # rather than inside enable_batch_invariant_mode() after model init.
            assert self.batch_invariant_backend in _BATCH_INVARIANT_BACKENDS, (
                f"Unknown batch_invariant_backend {self.batch_invariant_backend!r}; "
                f"expected one of {_BATCH_INVARIANT_BACKENDS}."
            )
            assert self.params_dtype == torch.bfloat16, (
                "Batch invariant mode supports BF16 model parameters only; "
                f"got {self.params_dtype}."
            )
            # Current tensorwise scaling uses an activation amax across batch
            # rows, so neighbors change quantized target values before GEMM.
            assert not (self.fp8 and self.fp8_recipe == Fp8Recipe.tensorwise), (
                "Batch invariant mode does not support tensorwise FP8: current "
                "activation scaling depends on neighboring batch rows."
            )
            # Default NVFP4 shares activation scaling across rows; TE's row-local
            # alternative cannot retain the required columnwise training storage.
            assert not (self.fp4 and self.fp4_recipe == Fp4Recipe.nvfp4), (
                "Batch invariant mode does not support NVFP4: tensor-global "
                "activation scaling depends on neighboring batch rows."
            )
            assert (
                self.attention_backend == AttnBackend.flash
            ), "Batch invariant mode only supports FlashAttention (--attention-backend flash)"
            # The training (TransformerEngine) and inference attention paths must run
            # the same FlashAttention kernel, so the version cannot be left to each
            # path's autodetection. FlashAttention-2 is excluded because it does not
            # expose the fixed num_splits schedule the batch-invariant kernels require.
            assert self.flash_attention_version in (3, 4), (
                "Batch invariant mode requires --flash-attention-version 3 or 4 so the "
                "training and inference attention paths run the same batch-invariant "
                f"FlashAttention kernel (got {self.flash_attention_version})."
            )
            if self.is_hybrid_model:
                from megatron.core.ssm.ops.common.determinism import use_deterministic_mode

                # Checked rather than set: the autotune config lists are fixed at
                # import, so setting the flag here would change nothing.
                assert use_deterministic_mode(), (
                    "Batch invariant mode on a hybrid model requires MAMBA_DETERMINISTIC=1 "
                    "in the environment before Megatron is imported, so the SSM Triton "
                    "kernels pin their autotune configs instead of choosing per call "
                    "shape. Setting it after import has no effect; relaunch with it set."
                )

            # Context parallelism routes through TE's FA2 fwd/bwd kernels directly, which
            # cannot be pinned to another version; dropout is not batch-invariant.
            assert (
                self.context_parallel_size == 1
            ), "Batch invariant mode does not support context parallelism"
            assert (
                self.attention_dropout == 0.0
            ), "Batch invariant mode does not support attention dropout"
            if (self.num_moe_experts or 0) > 0:
                if self.transformer_impl != "inference_optimized":
                    assert self.moe_token_dispatcher_type == "alltoall", (
                        "Batch-invariant MoE training requires "
                        "moe_token_dispatcher_type='alltoall'."
                    )
                    # Both backends run TE's native grouped GEMMs for the experts.
                    # Import lazily: the TE extension imports TransformerConfig.
                    from megatron.core.extensions.transformer_engine import (
                        TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT,
                    )

                    assert (
                        not self.use_transformer_engine_op_fuser
                    ), "Batch-invariant training does not support TE op fuser."
                    assert self.moe_use_grouped_tensor or not bool(
                        int(os.getenv("NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM", "0"))
                    ), (
                        "Enable device-metadata GEMM with moe_use_grouped_tensor=True, "
                        "not just NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM, so expert "
                        "padding uses the required "
                        f"{TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT}-row alignment."
                    )
                mxfp8_params_enabled = (
                    bool(self.fp8)
                    and self.fp8_recipe == Fp8Recipe.mxfp8
                    and self.fp8_param
                    and not self.fp4
                )
                squared_relu_or_swiglu = (
                    not self.gated_linear_unit and self.activation_func == squared_relu
                ) or (self.gated_linear_unit and self.activation_func == F.silu)
                if self.transformer_impl == "inference_optimized":
                    mxfp8_supported = mxfp8_params_enabled and (
                        (
                            self.inference_grouped_gemm_backend
                            in (InferenceGroupedGemmBackend.TORCH, InferenceGroupedGemmBackend.VLLM)
                            and squared_relu_or_swiglu
                        )
                        or (
                            self.inference_grouped_gemm_backend
                            == InferenceGroupedGemmBackend.FLASHINFER
                            and not self.gated_linear_unit
                            and self.activation_func == squared_relu
                        )
                    )
                else:
                    # The training policy uses TE GroupedLinear directly; the inference
                    # backend selector is generation-only and therefore irrelevant here.
                    mxfp8_supported = (
                        mxfp8_params_enabled
                        and self.moe_grouped_gemm
                        and self.batch_invariant_backend == "te_native"
                        and squared_relu_or_swiglu
                    )
                assert mxfp8_supported or not (self.fp8 or self.fp4), (
                    "Batch-invariant MoE supports BF16; TE MXFP8 squared-ReLU/SwiGLU "
                    "training experts; and Torch/vLLM MXFP8 squared-ReLU/SwiGLU "
                    "or FlashInfer MXFP8 squared-ReLU inference experts."
                )
                assert not (self.moe_permute_fusion or self.moe_permute_fusion_into_hybridep), (
                    "Batch-invariant MoE requires the unfused permute/unpermute path so "
                    "top-k reductions use the fixed batch-invariant add tree."
                )
                assert not (
                    self.moe_pad_expert_input_to_capacity
                    or self.moe_pad_experts_for_cuda_graph_inference
                ), (
                    "Batch-invariant MoE supports dynamic dropless routing only. "
                    "Disable MoE capacity/expert padding."
                )

        # Scheduler-value, max-seqlen, and variable_seq_lengths handling live in
        # ModelParallelConfig.__post_init__ next to the field definitions; only the
        # transformer-stack requirements are validated here.
        if self.sequence_packing_scheduler is not None:
            # Check TE version.
            if not HAVE_PACKAGING:
                raise ImportError(
                    "packaging is not installed. Please install it with `pip install packaging`."
                )
            # TODO: remove this after we fix the convergence issue with TE < 2.9.
            if not (
                is_te_min_version("2.9.0") or get_te_version() == PkgVersion("2.9.0.dev0+5b3092a")
            ):
                raise ValueError(
                    "SFT sequence packing requires Transformer Engine >= 2.9.0 "
                    f"but got {get_te_version()} (TE < 2.9.0 may have convergence issues)."
                )

            # TODO(tailaim): add support for other dispatcher types
            # Only relevant for MoE models; dense models never dispatch tokens,
            # so the (unused) dispatcher default must not fail validation. For
            # allgather specifically, the general variable_seq_lengths check
            # above raises first (packing derives variable_seq_lengths=True).
            if self.num_moe_experts is not None:
                assert self.moe_token_dispatcher_type in ("alltoall", "flex"), (
                    "sequence_packing only supports moe_token_dispatcher_type in "
                    "('alltoall', 'flex'), "
                    f"got '{self.moe_token_dispatcher_type}'"
                )
                # pad_packed_seq_alignment='max', or an integer alignment equal to
                # max_seqlen_per_dp_cp_rank, pads every pack to max_seqlen_per_dp_cp_rank tokens
                # per CP rank before the CP slice (pad_packed_batch_before_cp_slice), so every
                # dispatcher rank holds the same token count, the upstream padding the field's
                # contract asks for; the per-layer all-reduce of the group maximum (a host
                # synchronization) is then not needed.
                if (
                    self.moe_megakernel_backend is None
                    and self.moe_token_dispatcher_type == "flex"
                    and self.moe_flex_dispatcher_backend == "hybridep"
                    and not self.moe_hybridep_pad_variable_tokens
                    and self.pad_packed_seq_alignment not in ("max", self.max_seqlen_per_dp_cp_rank)
                ):
                    raise ValueError(
                        "sequence_packing with HybridEP requires "
                        "moe_hybridep_pad_variable_tokens=True because packed token "
                        "counts can differ across dispatcher ranks, unless "
                        "pad_packed_seq_alignment ('max' or max_seqlen_per_dp_cp_rank) pads "
                        "every pack to max_seqlen_per_dp_cp_rank"
                    )

        if self.cuda_graph_impl != "none" and (
            self.sequence_packing_scheduler is not None or self.dynamic_context_parallel
        ):
            if (
                self.thd_max_packed_sequences is None
                and self.cuda_graph_thd_max_packed_sequences is None
            ):
                raise ValueError("THD CUDA Graph requires --thd-max-packed-sequences to be set.")
            assert (
                self.pad_packed_seq_alignment is not None
            ), "THD CUDA Graph requires --pad-packed-seq-alignment to be set."
            assert (
                self.pad_packed_seq_alignment == "max"
                or self.pad_packed_seq_alignment == self.max_seqlen_per_dp_cp_rank
            ), (
                "THD CUDA Graph requires --pad-packed-seq-alignment='max' "
                "or --pad-packed-seq-alignment equal to max_seqlen_per_dp_cp_rank "
                f"({self.max_seqlen_per_dp_cp_rank}), got {self.pad_packed_seq_alignment}."
            )
            if self.cuda_graph_impl == "full_iteration":
                # The full-iteration graph captures the whole forward_backward_func,
                # so the entire batch path must satisfy the THD static-input
                # contract: fixed per-rank token capacity, fixed cu_seqlens width,
                # a fixed num_microbatches per step, and a static CP topology.
                assert self.sequence_packing_scheduler is not None, (
                    "THD full-iteration CUDA graph is only supported with a "
                    "sequence packing scheduler."
                )
                if self.dynamic_context_parallel:
                    assert self.cuda_graph_static_dynamic_cp, (
                        "THD full-iteration CUDA graph with dynamic context parallelism "
                        "requires --cuda-graph-static-dynamic-cp. This explicit opt-in "
                        "enables per-slot realized-schedule certification; it does not "
                        "permit the schedule topology to change after capture."
                    )
                assert self.max_seqlen_per_dp_cp_rank is not None, (
                    "THD full-iteration CUDA graph requires --max-seqlen-per-dp-cp-rank "
                    "to define the static per-rank token capacity."
                )
                assert (
                    self.thd_max_packed_sequences is not None and self.thd_max_packed_sequences > 0
                ), (
                    "THD full-iteration CUDA graph requires a positive "
                    "--thd-max-packed-sequences to define the static cu_seqlens width."
                )
                assert not self.mtp_standalone, (
                    "THD full-iteration CUDA graph does not support standalone MTP: "
                    "its PP shape handshake is not graph-capturable."
                )
                if self.context_parallel_size > 1 or self.dynamic_context_parallel:
                    assert self.cuda_graph_warmup_steps > 0, (
                        "THD full-iteration CUDA graph with context parallelism requires "
                        "cuda_graph_warmup_steps > 0 so consumers can materialize "
                        "host-derived device layout caches before graph capture."
                    )
                assert (
                    self.pipeline_p2p_fixed_shape
                ), "THD full-iteration CUDA graph requires fixed-shape pipeline communication."

        # 'extend_last' THD tail padding with context parallelism requires the
        # global metadata to be extended before CP slicing, which only the
        # sequence-packing scheduler path performs. Restrict this combination.
        if (
            self.sequence_packing_scheduler is None
            and self.pad_packed_seq_alignment is not None
            and (self.thd_tail_padding_policy or 'append_dummy_seq') == 'extend_last'
            and (self.context_parallel_size > 1 or self.dynamic_context_parallel)
        ):
            raise ValueError(
                "thd_tail_padding_policy='extend_last' with context parallelism is only "
                "supported together with a sequence_packing_scheduler. Either enable a "
                "sequence_packing_scheduler, or use thd_tail_padding_policy='append_dummy_seq'."
            )

        if self.sequence_packing_scheduler is not None:
            # Check TE version.
            if not HAVE_PACKAGING:
                raise ImportError(
                    "packaging is not installed. Please install it with `pip install packaging`."
                )
            # TODO: remove this after we fix the convergence issue with TE < 2.9.
            if not (
                is_te_min_version("2.9.0") or get_te_version() == PkgVersion("2.9.0.dev0+5b3092a")
            ):
                raise ValueError(
                    "SFT sequence packing requires Transformer Engine >= 2.9.0 "
                    f"but got {get_te_version()} (TE < 2.9.0 may have convergence issues)."
                )

            # Needed for passing variable sequences between pp stages.
            self.variable_seq_lengths = True

            if self.num_moe_experts is not None:
                assert self.moe_token_dispatcher_type in ("alltoall", "flex"), (
                    f"sequence_packing only supports moe_token_dispatcher_type in "
                    f"('alltoall', 'flex'), got '{self.moe_token_dispatcher_type}'"
                )

            supported_schedulers = ['dp_balanced', 'default_dynamic_cp']
            if (
                self.sequence_packing_scheduler is not None
                and self.sequence_packing_scheduler not in supported_schedulers
            ):
                raise ValueError(
                    f"Unsupported scheduler: {self.sequence_packing_scheduler}. "
                    f"Available schedulers: {supported_schedulers}"
                )


@dataclass
@experimental_api
class MLATransformerConfig(TransformerConfig):
    """Configuration object for megatron-core Multi-Latent Attention (MLA) transformers.

    The initialization function has an argument for each parameter, including those in
    ModelParallelConfig. Included YaRN RoPE parameters that is fused in MLA.
    """

    multi_latent_attention: bool = True
    """Whether to use Multi-Latent Attention."""

    mla_proj_use_quantization: bool = True
    """Whether absorbed-MLA projections use the enclosing FP8/FP4 context.
    When disabled, they use the configured unquantized dtype (e.g. BF16). Core-attention
    precision is unchanged.
    """

    use_fused_mla_q_uproj: bool = False
    """Use the cuDNN fused MLA Q up-proj + per-head RoPE + MXFP8-quant kernel (SM100 only).
    Requires apply_rope_fusion=True, q_lora_rank set, TP=1, SBHD, MXFP8 DPA, and zero
    attention dropout."""

    use_fused_mla_kv_rope_quant: bool = False
    """Split the key/value up-projection output, apply RoPE to the key and quantize key and value
    for MXFP8 attention in one Transformer Engine kernel (SM100 only), and quantize the RoPE'd
    query before attention, instead of writing BF16 key and value that attention then
    quantizes. Bitwise identical. Requires apply_rope_fusion=True, MXFP8 DPA (with fp4, Transformer
    Engine's NVTE_DPA_FP8_RECIPE=MXFP8BlockScaling and NVTE_DPA_FP8_FORMAT=HYBRID or E4M3, checked
    at run time; custom recipes use the unfused path), zero attention
    dropout and qk_head_dim=128, qk_pos_emb_head_dim=64, v_head_dim=128; layers with TP or CP
    above 1, THD inputs, FP16 inputs, recomputed up-projections or checkpointed core attention,
    NVTE_FP8_DPA_BWD=0 and evaluation use the unfused path."""

    q_lora_rank: int = 512
    """Rank of Query tensor's low rank representation."""

    kv_lora_rank: int = 512
    """Rank of Key and Value tensors' low rank representation.
       This is not used for DSv4 Hybrid Attention and will be overridden automatically."""

    attention_latent_norm_epsilon: float | None = None
    """Epsilon for the primary query and key-value latent norms in attention.
       If unset, inherit ``layernorm_epsilon`` for backward compatibility."""

    qk_head_dim: int = 128
    """Dimension of the head in the QK projection. q_head_dim = qk_head_dim + qk_pos_emb_head_dim
       This is not used for DSv4 Hybrid Attention and will be overridden automatically."""

    qk_pos_emb_head_dim: int = 64
    """Dimension of the position embedding in the QK projection."""

    v_head_dim: int = 128
    """Dimension of the head in the V projection."""

    normalization: str = "RMSNorm"
    """Default normalization layer for MLA models is RMSNorm."""

    rope_type: str = "yarn"
    """Type of RoPE to use. Default to yarn, options are rope and yarn."""

    rotary_base: float = 10000
    """Rotary base for the rotary embeddings, used by rope and yarn."""

    rotary_percent: float = 1.0
    """Rotary percent for the rotary embeddings, used by rope."""

    rotary_scaling_factor: float = 40
    """Rotary scaling factor for the rotary embeddings, used by yarn."""

    original_max_position_embeddings: int = 4096
    """Original maximum position embeddings for the original model, used by yarn."""

    beta_fast: float = 32
    """Beta fast for YaRN RoPE, used by yarn."""

    beta_slow: float = 1
    """Beta slow for YaRN RoPE, used by yarn."""

    mscale: float = 1.0
    """Mscale for YaRN RoPE in Multi-Latent Attention, used by yarn."""

    mscale_all_dim: float = 0.0
    """Mscale all dimensions for YaRN RoPE in Multi-Latent Attention, used by yarn."""

    o_groups: Optional[int] = None
    """Deprecated alias for output_projection_groups."""

    o_lora_rank: Optional[int] = None
    """Deprecated alias for output_projection_lora_rank."""

    output_projection_groups: int = 8
    """Number of groups for the grouped low-rank output projection (wo_a)."""

    output_projection_lora_rank: int = 1024
    """Low-rank dimension per group for the grouped output projection (wo_a)."""

    cache_mla_latents: bool = False
    """Cache the low dimensional tensors for MLA rather than full KV cache.
       This is only for the dynamic inference backend and requires that 
       Flash MLA is installed."""

    mla_down_proj_fusion: bool = False
    """Enable fused q/kv down-projection and fused input layernorm when backend supports.
       Otherwise fall back to the unfused MLA.
    """

    def __post_init__(self):
        super().__post_init__()
        if self.attention_latent_norm_epsilon is None:
            self.attention_latent_norm_epsilon = self.layernorm_epsilon

        if (
            self.multi_latent_attention
            and self.apply_rope_fusion
            and self.rope_type not in ("rope", "yarn")
            and self.experimental_attention_variant != "dsv4_hybrid"
        ):
            raise ValueError("apply_rope_fusion for MLA requires standard or YARN RoPE.")

        if self.use_fused_mla_q_uproj and (
            self.fp8 is None
            or self.fp8_recipe != Fp8Recipe.mxfp8
            or not self.fp8_dot_product_attention
            or self.attention_dropout != 0.0
        ):
            raise ValueError(
                "use_fused_mla_q_uproj requires FP8 with fp8_recipe='mxfp8' and "
                "fp8_dot_product_attention=True so TE interprets the pre-quantized Q/K/V "
                "scale layout correctly, plus attention_dropout=0.0 because MXFP8 attention "
                "backward does not support dropout."
            )

        # FP4 models can run attention in MXFP8 (TE's NVTE_DPA_FP8_RECIPE=MXFP8BlockScaling).
        # The fused kernel is then used only when that holds at run time; see
        # _is_mxfp8_attention_active.
        mxfp8_linear_recipe = self.fp8 is not None and self.fp8_recipe == Fp8Recipe.mxfp8
        if self.use_fused_mla_kv_rope_quant and (
            not (mxfp8_linear_recipe or self.fp4)
            or not self.fp8_dot_product_attention
            or self.attention_dropout != 0.0
        ):
            raise ValueError(
                "use_fused_mla_kv_rope_quant requires FP8 with fp8_recipe='mxfp8' or FP4, and "
                "fp8_dot_product_attention=True, because it feeds MXFP8 Q/K/V to attention, "
                "plus attention_dropout=0.0 because MXFP8 attention backward does not support "
                "dropout."
            )

        if self.attention_output_gate and self.mla_down_proj_fusion:
            raise ValueError(
                "MLA output gating does not support fused down projections; "
                "disable mla_down_proj_fusion to use the unfused path."
            )

        # DSv4 hybrid: derive qk_head_dim and kv_lora_rank from v_head_dim and qk_pos_emb_head_dim.
        if self.experimental_attention_variant == "dsv4_hybrid":
            assert (
                not self.mla_down_proj_fusion
            ), "MLA down projection fusion must be disabled for DSv4 hybrid mode."
            assert self.q_lora_rank is not None, "DSv4 hybrid mode requires q_lora_rank."
            assert (
                self.output_projection_groups > 0
            ), "DSv4 hybrid mode requires output_projection_groups to be positive."
            assert (
                self.output_projection_lora_rank > 0
            ), "DSv4 hybrid mode requires output_projection_lora_rank to be positive."
            assert (
                self.num_attention_heads * self.v_head_dim
            ) % self.output_projection_groups == 0, (
                "num_attention_heads * v_head_dim must be divisible by " "output_projection_groups."
            )
            log_single_rank(
                logger,
                logging.WARNING,
                "DSv4 hybrid mode is enabled, deriving qk_head_dim and kv_lora_rank from "
                "v_head_dim and qk_pos_emb_head_dim",
            )
            derived = self.v_head_dim - self.qk_pos_emb_head_dim
            assert derived > 0, "v_head_dim must be greater than qk_pos_emb_head_dim."
            self.qk_head_dim = derived
            self.kv_lora_rank = derived

        if self.cache_mla_latents:
            assert (
                self.apply_rope_fusion is False
            ), "Rope Fusion is not compatible with caching latents"
