# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import warnings
from dataclasses import InitVar, dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, List, Literal, Optional, Sequence, Tuple, Union

import torch

from megatron.core.enums import Fp8Recipe
from megatron.core.inference.moe import InferenceGroupedGemmBackend
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import get_attr_wrapped_model

if TYPE_CHECKING:
    from megatron.core.inference.shards_spec import InferenceShardSpec


@dataclass
class MambaInferenceStateConfig:
    """
    Config for initializing recurrent mixer inference state tensors.

    Note that we maintain separate metadata for decode, regular prefill, and
    chunked prefill requests because the recurrent kernels do not yet support
    mixing these. Once the kernels have been updated we can simplify this code.
    """

    layer_type_list: List[str]
    """
    A list of strings that indicates the layer type (Mamba / GDN / Attention / MLP) for each layer.
    See `megatron/core/models/hybrid/hybrid_layer_allocation.py` for the list of symbols.
    """

    conv_states_shape: Tuple[int]
    """Recurrent mixer's conv state shape per request."""

    ssm_states_shape: Tuple[int]
    """Recurrent mixer state shape per request."""

    conv_states_dtype: torch.dtype
    """The dtype to use for the Mamba conv state tensor. Defaults to the model dtype."""

    ssm_states_dtype: torch.dtype
    """The dtype to use for Mamba SSM state. Batch-invariant mode requires FP32."""

    mamba_chunk_size: int = 128
    """The chunk size used by the Mamba SSM Triton kernels."""

    ssm_chunk_alignment: Optional[int] = None
    """Token quantum that a prefill chunk boundary must land on for the model's
    SSM mixers to see a clean chunk boundary. Defaults to `mamba_chunk_size`,
    which is correct for any Mamba-only model.

    This is the mixers' shared `ssm_inference_chunk_size`, which is not always
    their `chunk_size`: the forked Gated Delta Product prefill kernels run at a
    fixed 64 whatever `chunk_size` says. `from_model` asserts every SSM layer
    agrees rather than reconciling a mixed stack. Only the paths that genuinely
    require an aligned boundary consult it -- batch-invariant chunked prefill,
    which replays the partial tail at decode, and recurrent-state extraction for
    prefix caching, which can only snapshot at a chunk boundary. Ordinary
    chunked prefill splits anywhere, because each step re-chunks from its own
    slice start."""

    gdp_num_householder: int = 0
    """Number of Householder copies of the Gated Delta Product layers, 1 for GDN,
    or 0 for other mixers. Sizes the chunk descriptors used by the forked prefill
    kernels, whose Householder-expanded token stream is this many times longer."""

    def __post_init__(self):
        if self.ssm_chunk_alignment is None:
            self.ssm_chunk_alignment = self.mamba_chunk_size

    @classmethod
    def from_model(
        cls,
        model: MegatronModule,
        conv_states_dtype: Optional[torch.dtype] = None,
        ssm_states_dtype: Optional[torch.dtype] = None,
    ) -> Optional["MambaInferenceStateConfig"]:
        """Return recurrent inference state config for a Mamba or GDN hybrid model."""
        from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
        from megatron.core.ssm.ssm_inference import ssm_chunking

        decoder = get_attr_wrapped_model(model, "decoder")
        layer_type_list = getattr(decoder, "layer_type_list", None)
        recurrent_symbols = Symbols.RECURRENT_STATE_LAYERS
        if layer_type_list is not None and any(
            symbol in layer_type_list for symbol in recurrent_symbols
        ):
            present_recurrent_symbols = {
                symbol for symbol in recurrent_symbols if symbol in layer_type_list
            }
            if len(present_recurrent_symbols) > 1:
                raise ValueError(
                    "Dynamic inference does not support mixing Mamba and GDN layers; "
                    "the recurrent-state cache and prefill metadata use one shared shape "
                    "and chunk size."
                )
            if (
                Symbols.GDN in present_recurrent_symbols
                and model.config.experimental_attention_variant == "gdn2"
            ):
                raise NotImplementedError("GDN2 does not support dynamic inference.")
            mamba_conv_states_shape, mamba_ssm_states_shape = (
                decoder.mamba_state_shapes_per_request()
            )
            if conv_states_dtype is None:
                conv_states_dtype = model.config.params_dtype
            if model.config.batch_invariant_mode:
                if ssm_states_dtype not in (None, torch.float32):
                    raise ValueError(
                        "batch_invariant_mode requires FP32 Mamba SSM states; "
                        f"got {ssm_states_dtype}."
                    )
                # State passing carries an unrounded FP32 boundary value across
                # chunks. Rounding the cache to BF16 changes the next transition.
                ssm_states_dtype = torch.float32
            elif ssm_states_dtype is None:
                ssm_states_dtype = model.config.params_dtype
            # `decoder.layers` is pipeline-local, so a stage holding no SSM
            # layer falls back to the Mamba defaults while a stage holding GDP
            # layers reports 64. Safe today because every consumer of a
            # disagreeing value is stage-local (bookkeeping-buffer sizing) or
            # gated off for GDP (batch-invariant chunk lengths, prefix-cache
            # extraction offsets). A future cross-rank consumer must reconcile
            # these across the PP group.
            # Align layers with layer_type_list (Shortcut-MoE registers each pair as one module).
            chunking = ssm_chunking(decoder.layer_type_list, decoder.physical_layers())
            if chunking is None:
                mamba_chunk_size = 128
                ssm_chunk_alignment = mamba_chunk_size
                gdp_num_householder = 0
            else:
                mamba_chunk_size = chunking.chunk_size
                ssm_chunk_alignment = chunking.inference_chunk_size
                gdp_num_householder = chunking.num_householder
            return cls(
                layer_type_list=layer_type_list,
                conv_states_shape=mamba_conv_states_shape,
                ssm_states_shape=mamba_ssm_states_shape,
                conv_states_dtype=conv_states_dtype,
                ssm_states_dtype=ssm_states_dtype,
                mamba_chunk_size=mamba_chunk_size,
                ssm_chunk_alignment=ssm_chunk_alignment,
                gdp_num_householder=gdp_num_householder,
            )
        return None


def layer_types_from_model(model: MegatronModule) -> Optional[List[str]]:
    """Layer types of this pipeline stage's main decoder, or None for a non-hybrid model or a
    model without a `decoder`.

    Lets `DynamicInferenceContext` give KV-cache planes to the attention layers of every hybrid
    model, including one without Mamba or GDN layers, which has no `MambaInferenceStateConfig`.
    """
    try:
        decoder = get_attr_wrapped_model(model, "decoder")
    except RuntimeError:
        return None
    layer_type_list = getattr(decoder, "layer_type_list", None)
    return list(layer_type_list) if layer_type_list is not None else None


def mtp_layer_types_from_model(model: MegatronModule) -> Optional[List[str]]:
    """Layer types of one MTP draft-head depth, or None for a non-hybrid model.

    The MTP head's layer types come from the unified hybrid pattern ("<main>/<mtp>/..."), which
    only HybridModel parses. Independent of whether the MAIN decoder has recurrent layers, so it
    cannot be derived from `MambaInferenceStateConfig`.

    Callers that never enable speculative decoding do not need this: the draft-KV gate requires
    `num_speculative_tokens > 0` first, so leaving `InferenceConfig.mtp_layer_type_list` at None
    is correct for them.
    """
    try:
        mtp_pattern = get_attr_wrapped_model(model, "mtp_pattern")
    except RuntimeError:
        return None
    return list(mtp_pattern) if mtp_pattern else None


class PrefixCachingEvictionPolicy(str, Enum):
    """Eviction policy for prefix caching blocks.

    Only applies when enable_prefix_caching is True.
    """

    REF_ZERO = "ref_zero"
    """Deregister blocks immediately when ref_count hits 0. No caching after release."""

    LRU = "lru"
    """Keep released blocks in hash table. Evict oldest ref=0 blocks when space is needed."""


class PrefixCachingCoordinatorPolicy(str, Enum):
    """Routing policy for the DP inference coordinator with prefix caching."""

    LONGEST_PREFIX = "longest_prefix"
    """Route to the rank with the longest consecutive prefix match."""

    FIRST_PREFIX_BLOCK = "first_prefix_block"
    """Route to the rank that has the first block hash cached. O(ranks) check."""

    LOAD_BALANCED = "load_balanced"
    """Route to the rank with the fewest in-flight requests. Ignores prefix affinity."""


def routes_on_prefix(policy) -> bool:
    """Whether `policy` needs per-request block hashes to make a routing decision.

    Frontends call this to decide whether hashing a prompt is worth anything: under
    LOAD_BALANCED the coordinator discards the hashes, so computing them is pure
    overhead on the request path. Kept beside the enum so a new prefix-aware policy
    only has to be added in one place.

    Accepts the enum, its string value, or None (no policy configured).
    """
    if policy is None:
        return False
    return PrefixCachingCoordinatorPolicy(policy) in (
        PrefixCachingCoordinatorPolicy.LONGEST_PREFIX,
        PrefixCachingCoordinatorPolicy.FIRST_PREFIX_BLOCK,
    )


class MediaCacheCoordinatorPolicy(str, Enum):
    """Routing policy for the DP inference coordinator with media caching."""

    AFFINITY = "affinity"
    """Prefer ranks assigned the same media key when vision embeddings are cached."""

    LOAD_BALANCED = "load_balanced"
    """Ignore media affinity and route using prefix affinity and load."""


class KVCacheManagementMode(str, Enum):
    """Mode for handling large tensors (KV cache, Mamba states) during suspend/resume."""

    PERSIST = "persist"
    """Do not deallocate and reallocate large tensors; keep them on GPU."""

    OFFLOAD = "offload"
    """Offload large tensors to CPU during deallocation; onload during allocation."""

    RECOMPUTE = "recompute"
    """Deallocate large tensors and recompute them from scratch during allocation."""


class CudaGraphSizingDistribution(str, Enum):
    """How CUDA graph token-count sizes are spaced when generating the captured graphs.

    EXPONENTIAL — token counts halve from `cuda_graph_max_tokens` down to `tp_size`,
    giving a log-spaced distribution. Bounded relative padding (~2x worst case) at every scale and
    `log2(max_tokens)` total graphs.

    LINEAR — Include size-1 and size-2 graphs where applicable, linear spacing up until 256, and
    sparser linear spacing past 256. e.g. `[1, 2, 4] + range(8, 256, 8) + range(256, max+1, 16)`.
    Higher graph density at the top end.

    HYBRID (default) — EXPONENTIAL for prefill and mixed graphs, LINEAR for decode-only graphs.
    The two
    serve different ranges: prefill token counts span the whole `cuda_graph_max_tokens` (thousands),
    where log spacing keeps padding bounded at ~2x for a handful of graphs, while decode-only counts
    are capped at `max_requests * (num_speculative_tokens + 1)` (tens), where halving is far too
    coarse -- a 33-request step would pad up to a 64-request graph. Linear spacing there covers
    every small request count densely for little extra capture cost.
    """

    EXPONENTIAL = "exponential"
    LINEAR = "linear"
    HYBRID = "hybrid"


class AsyncScheduleMode(str, Enum):
    """Async scheduling mode for dynamic inference."""

    LEGACY = "legacy"
    """Resolve requests before preparing the next forward pass."""

    ASYNC = "async"
    """Overlap asynchronous scheduling phases by reordering them to prepare-before-resolve."""


@dataclass
class ImageProcessingConfig:
    """Configuration for converting raw images into model input tensors.

    Each image is resized to a patch grid, normalized, and flattened into
    ``[1, num_patches, 3 * patch_dim**2]`` with its resized ``[H, W]`` in ``imgs_sizes``.
    """

    patch_dim: int
    """Side length in pixels of each square patch the vision encoder embeds. For example,
    with 16, a 448x448 image is split into a 28x28 grid of 16x16-pixel patches (784 total)."""

    dynamic_resolution: bool = False
    """Resize each image to its own aspect-preserving patch grid. Required for raw image
    bytes (all HTTP requests); static-tiling inputs must be preprocessed tensors passed to
    ``engine.add_request`` or ``InferenceClient``."""

    use_tiling: bool = False
    """Static tiling. Overrides ``dynamic_resolution`` and is not preprocessed in-core."""

    pixel_shuffle: bool = False
    """Round patch-grid sides to even numbers so 2x2 pixel shuffle can merge patches."""

    spatial_merge_size: int = 1
    """Round patch-grid sides to a multiple of this, e.g. 2 for a 2x2 patch merger. Also
    scales the ``dynamic_resolution_model_length`` budget by ``spatial_merge_size**2``."""

    image_break_token_id: Optional[int] = None
    """Token placed after each row of a dynamic-resolution image's tokens except the last, e.g.
    [IMG_BREAK]. None lays out each image as one run of image tokens."""

    image_end_token_id: Optional[int] = None
    """Token placed after the last row of a dynamic-resolution image's tokens, e.g. [IMG_END]."""

    dynamic_resolution_min_patches: int = 1
    """Minimum patches per image; smaller images are upscaled to reach it."""

    dynamic_resolution_max_patches: int = 128
    """Maximum patches per image (or per video frame), e.g. 1024 with 16-px patches
    caps a square image near 512x512."""

    vision_model_type: str = "radio"
    """Encoder registry key, e.g. ``radio`` or ``siglip``, used to look up pixel
    mean/std when ``pixel_mean`` or ``pixel_std`` is unset."""

    pixel_mean: Optional[List[float]] = None
    """Per-channel RGB mean for normalization, e.g. ``[0.485, 0.456, 0.406]``."""

    pixel_std: Optional[List[float]] = None
    """Per-channel RGB std for normalization, e.g. ``[0.229, 0.224, 0.225]``."""

    img_h: Optional[int] = None
    """Tile height for static tiling. Not read by in-core preprocessing."""

    img_w: Optional[int] = None
    """Tile width for static tiling. Not read by in-core preprocessing."""

    max_num_tiles: int = 1
    """Maximum tiles per image for static tiling. Not read by in-core preprocessing."""

    use_thumbnail: bool = False
    """Append a downscaled thumbnail tile for static tiling. Not read by in-core preprocessing."""

    num_img_embeddings_per_tile: int = 0
    """Embeddings per tile for static tiling. Not read by in-core preprocessing."""

    dynamic_resolution_model_length: Optional[int] = None
    """Token budget shared by a request's images, mirroring HF ``max_model_len``. Each image's
    max patches becomes ``min(max_patches, (length - 4) * spatial_merge_size**2)``, e.g.
    16384 with a 2x2 merge allows up to 65520 patches."""

    dynamic_resolution_rounding_mode: Literal["ceil", "round_plus_half"] = "ceil"
    """How pixel sides round to patch counts before scaling. For a 48-px side and 16-px
    patches, ``ceil`` gives 3 and ``round_plus_half`` (HF's ``round(x + 0.5)``) gives 4."""

    dynamic_resolution_resize_mode: Literal["pil", "torch_bicubic_antialias"] = "pil"
    """Resize backend: ``pil`` uses ``PIL.Image.resize``; ``torch_bicubic_antialias`` uses
    ``F.interpolate(mode="bicubic", antialias=True)`` to match torch-based HF processors."""

    def __post_init__(self):
        if self.dynamic_resolution_rounding_mode not in ("ceil", "round_plus_half"):
            raise ValueError(
                "ImageProcessingConfig.dynamic_resolution_rounding_mode must be "
                "'ceil' or 'round_plus_half'."
            )
        if self.dynamic_resolution_resize_mode not in ("pil", "torch_bicubic_antialias"):
            raise ValueError(
                "ImageProcessingConfig.dynamic_resolution_resize_mode must be "
                "'pil' or 'torch_bicubic_antialias'."
            )
        if (
            self.dynamic_resolution_model_length is not None
            and self.dynamic_resolution_model_length <= 4
        ):
            raise ValueError(
                "ImageProcessingConfig.dynamic_resolution_model_length must be " "greater than 4."
            )


@dataclass
class VideoProcessingConfig:
    """Configuration for decoding raw video bytes into model input tensors.

    Frames are sampled uniformly, resized to the first frame's grid, and packed like
    images, with per-video ``num_frames``, ``video_frame_indices``, and ``video_fps``.
    """

    image_config: ImageProcessingConfig
    """Per-frame preprocessing. Requires ``dynamic_resolution=True`` without tiling."""

    num_frames: int = 8
    """Frames sampled uniformly, rounded down to a multiple of ``temporal_patch_size``,
    e.g. 8 of 300 frames gives indices ``0, 43, 85, ..., 299``."""

    temporal_patch_size: int = 1
    """Consecutive frames per tubelet, e.g. 2 turns 8 sampled frames into 4 tubelets."""

    frame_manifest_magic: Optional[bytes] = None
    """Prefix for pre-extracted frame payloads: ``magic + UTF-8 JSON`` with ``frame_paths`` and
    optional ``metadata`` (``frames_indices``, ``fps``). Must supply exactly ``num_frames``."""

    video_maintain_aspect_ratio: bool = True
    """Fit each frame's grid to ``dynamic_resolution_max_patches``. With 256 patches, True maps
    16:9 to 12x21 and False to a 16x16 square."""


@dataclass(frozen=True)
class MediaPromptSpec:
    """Map one API media type to the model's prompt-token contract.

    Each media block renders as ``prefix + model_token + suffix``, e.g. Nemotron Omni
    images as ``<img><image></img>``.
    """

    model_token: str = "<image>"
    """Single tokenizer token marking where media embeddings go, e.g. ``<image>``."""

    prefix: str = ""
    """Text tokenized before the media token, e.g. ``<img>``."""

    suffix: str = ""
    """Text tokenized after the media token, e.g. ``</img>``."""

    content_part_separator: str = ""
    """Joins a media message's content parts, e.g. ``"\\n"`` renders [image, text] as
    ``<img><image></img>\\nWhat is this?``."""

    expansion_mode: Literal["single", "temporal_patch"] = "single"
    """``single`` wraps each media item once; ``temporal_patch`` wraps each video tubelet,
    e.g. 8 frames with ``temporal_patch_size=2`` become 4 newline-joined blocks."""

    include_frame_timestamps_for_nemotron_vl: bool = False
    """Prefix each tubelet with its frame times, e.g. ``Frame 1 sampled at 0.00 seconds and
    frame 2 sampled at 0.03 seconds: <img><image></img>``. Requires ``temporal_patch``."""

    def __post_init__(self):
        if self.expansion_mode not in ("single", "temporal_patch"):
            raise ValueError(
                "MediaPromptSpec.expansion_mode must be 'single' or "
                f"'temporal_patch', got {self.expansion_mode!r}."
            )
        if (
            self.include_frame_timestamps_for_nemotron_vl
            and self.expansion_mode != "temporal_patch"
        ):
            raise ValueError(
                "MediaPromptSpec.include_frame_timestamps_for_nemotron_vl requires "
                "expansion_mode='temporal_patch'."
            )


@dataclass(frozen=True)
class MultimodalPromptConfig:
    """Prompt contracts used to lower structured image/video blocks.

    Chat endpoints use this to turn OpenAI-style media blocks into prompt tokens;
    model wrappers such as ``NemotronOmniInferenceWrapper`` define their defaults.
    """

    image_spec: MediaPromptSpec = field(default_factory=MediaPromptSpec)
    """Prompt contract for ``image_url`` blocks."""

    video_spec: MediaPromptSpec = field(default_factory=MediaPromptSpec)
    """Prompt contract for ``video_url`` blocks."""

    content_part_order: Literal["preserve", "media_first"] = "preserve"
    """``preserve`` keeps each message's content order; ``media_first`` moves media ahead of
    text, e.g. [text, video] renders the video first."""

    def __post_init__(self):
        if self.content_part_order not in ("preserve", "media_first"):
            raise ValueError(
                "MultimodalPromptConfig.content_part_order must be 'preserve' or "
                f"'media_first', got {self.content_part_order!r}."
            )

    def get_spec(self, modality: str) -> MediaPromptSpec:
        """Return the prompt specification for ``image`` or ``video``."""
        if modality == "image":
            return self.image_spec
        if modality == "video":
            return self.video_spec
        raise ValueError(f"Unsupported media modality: {modality!r}")

    @classmethod
    def from_dict(cls, value, defaults=None):
        """Build from image and video overrides, preserving optional defaults."""
        if not value:
            return defaults or cls()
        defaults = defaults or cls()
        return cls(
            image_spec=replace(defaults.image_spec, **dict(value.get("image_spec", {}))),
            video_spec=replace(defaults.video_spec, **dict(value.get("video_spec", {}))),
            content_part_order=value.get("content_part_order", defaults.content_part_order),
        )


@dataclass
class InferenceConfig:
    """
    Config for inference.

    NOTE: Must remain mutually exclusive with the `TransformerConfig`.
    """

    require_gpu_local_cpu_affinity: Optional[bool] = None
    """Raise at dynamic engine init if the engine thread may run on non-GPU-local CPUs, and
    warn about other such threads after warmup. None enables it on Grace (aarch64) hosts only.
    Skipped where the GPU's NUMA node is unknown. Disable with
    --no-require-gpu-local-cpu-affinity."""

    # =================================
    # KV cache and Mamba states config
    # =================================
    block_size_tokens: int = 256
    """Size of KV cache block size."""

    buffer_size_gb: int = 20
    """
    On-GPU portion of the shared KV cache block pool.
    If `unified_memory_level` >= 1, then CPU memory is additionally utilized, resulting in a total
    buffer size of `buffer_size_gb + paused_buffer_size_gb`.
    """

    paused_buffer_size_gb: Optional[int] = None
    """
    Memory used to derive the paused-request block retention budget. This does not reserve blocks
    from active requests: active requests may use the entire shared pool of usable KV cache blocks.
    When the pool cannot satisfy new allocations, paused requests retain blocks only within this
    budget and excess paused requests may be evicted. The total buffer size depends on
    `unified_memory_level` (uvm):
        - uvm 0: buffer_size_gb (paused buffer is inclusive)
        - uvm 1: buffer_size_gb + paused_buffer_size_gb
    """

    mamba_inference_state_config: Optional[MambaInferenceStateConfig] = None
    """The Mamba inference state config if the model is a hybrid model."""

    layer_type_list: Optional[List[str]] = None
    """Layer types of this pipeline stage's main decoder, one symbol per layer, for a hybrid
    model, or None for a non-hybrid model. Read by `DynamicInferenceContext` to give KV-cache
    planes to the attention layers only. Defaults to the list in `mamba_inference_state_config`
    when that is set."""

    mtp_layer_type_list: Optional[List[str]] = None
    """Layer types of one MTP draft-head depth, one symbol per layer, or None for a non-hybrid
    model, whose head is a single attention layer by construction. Read by
    `DynamicInferenceContext` to decide whether the MTP draft attention can be given its own KV
    plane."""

    mamba_memory_ratio: Optional[float] = None
    """
    Percentage of memory buffer to allocate for Mamba states. If not specified, allocates Mamba
    state tensors for each KV cache block. Only used for hybrid models.
    """

    max_requests: Optional[int] = None
    """
    Max number of active requests to use for decode-only forward passes.
    This is primarily limited by the combination of `buffer_size_gb` and `max_sequence_length`.
    """

    reserve_recurrent_state_dummy_slot: bool = False
    """
    Reserve one recurrent-state buffer for expert-parallel dummy forwards.

    Disaggregated handoff can retain every request-owned recurrent-state slot after its request
    leaves the active batch. An idle tp_ep rank still needs a state buffer for the dummy forward
    that joins its peers' collectives. The reserved entry is outside normal request capacity and
    is only allocated for hybrid models whose tp_ep group (expert TP x EP) has more than one rank.
    """

    max_tokens: Optional[int] = None
    """
    Max number of tokens to use for forward passes. This is primarily limited by prefill activation
    memory usage. Must be divisible by the tensor parallel size. Batch-invariant inference also
    requires alignment to the dynamic context's token rounding size. (Defaults to 16384).
    """

    unified_memory_level: int = 0
    """
    Sets unified memory usage within the dynamic inference context.
    The levels are:
        0) no unified memory (default)
        1) allocate `memory_buffer` in unified memory.
    Eventually, additional levels will be included to control other tensors within the context.
    """

    kv_cache_management_mode: KVCacheManagementMode = KVCacheManagementMode.PERSIST
    """
    Mode used to determine how large tensors are handled by the allocate and deallocate methods.
    See `KVCacheManagementMode` for options.
    """

    start_suspended: bool = False
    """
    Construct the engine in the `SUSPENDED` state instead of `RUNNING`, so it can be built
    before its weights are in place. CUDA-graph capture waits for the first `resume()`.
    The inference-state buffers are still allocated at construction and are then held or
    released according to `kv_cache_management_mode`, as after a regular `suspend()`.
    """

    # =================================
    # CUDA graph config
    # =================================
    num_cuda_graphs: Optional[int] = None
    """
    Maximum number of cuda graphs to capture.
    Graph token counts are spaced from 1 up to a per-graph-type budget:
      - Decode-only graphs are always bounded by `max_requests * (num_speculative_tokens + 1)`.
      - Prefill/mixed graphs are bounded by `cuda_graph_max_tokens` by default,
        or extend up to `max_tokens` when `cuda_graph_all_prefills` is set.
    Due to rounding, the actual number of cuda graphs may not equal this argument.
    """

    cuda_graph_mixed_prefill_count: Optional[int] = 16
    """
    The number of mixed prefill graphs to capture if mixed prefill/decode graphs are enabled.
    """

    cuda_graph_sizing_distribution: CudaGraphSizingDistribution = CudaGraphSizingDistribution.HYBRID
    """
    How CUDA graph token counts are spaced. HYBRID (default) applies EXPONENTIAL to prefill and
    mixed graphs and LINEAR to decode-only graphs, since the two cover ranges that differ by
    orders of magnitude. EXPONENTIAL halves from `cuda_graph_max_tokens` down to `tp_size`
    (log-spaced, ~log2(max_tokens) graphs). LINEAR uses a range of linear strides (includes small
    graphs + mid-range linearity + a bigger step size at the top end). Set EXPONENTIAL or LINEAR
    explicitly to apply one distribution to both families.
    """

    use_cuda_graphs_for_non_decode_steps: bool = True
    """
    Whether to use CUDA graphs for non-decode steps.
    """

    cuda_graph_all_prefills: bool = False
    """
    Whether prefill/mixed CUDA graphs should span up to `max_tokens`.
    When False (default), prefill/mixed graphs are bounded by `cuda_graph_max_tokens`.
    When True, prefill/mixed graph capture is extended to cover the full `max_tokens` budget.
    """

    cuda_graph_max_tokens: int = 512
    """
    Token ceiling for the largest captured prefill/mixed CUDA graph.
    This is a raw token count (not scaled by speculative decoding). The effective ceiling is
    clamped to `[max_requests * (num_speculative_tokens + 1), max_tokens]` so it never falls
    below the decode bound nor exceeds the token budget. Ignored when `cuda_graph_all_prefills`
    is set, which extends capture to the full `max_tokens`.
    """

    static_kv_memory_pointers: bool = False
    """
    Whether the KV cache (and Mamba states) will reside at the same memory addresses
    after suspend/resume as before. When True, CUDA graphs that reference these buffers
    remain valid across suspend/resume cycles and do not need to be recaptured.
    Requires either UVM or `torch_memory_saver` when `kv_cache_management_mode` is not PERSIST.
    """

    # =================================
    # Model config
    # =================================
    max_sequence_length: int = 2560
    """Max possible sequence length (prompt + output) that will occur."""

    pg_collection: Optional[ProcessGroupCollection] = None
    """A `ProcessGroupCollection` for distributed execution."""

    image_preprocessing_config: Optional[ImageProcessingConfig] = None
    """Configuration for preprocessing raw image payloads."""

    video_preprocessing_config: Optional[VideoProcessingConfig] = None
    """Configuration for decoding and preprocessing raw video payloads."""

    multimodal_prompt_config: Optional[MultimodalPromptConfig] = None
    """Optional per-engine overrides for the inference wrapper's media prompt contract."""

    use_flashinfer_fused_rope: Optional[bool] = False
    """
    If True, use flashinfer's fused rope implementation.
    If None, defaults to using flash-infer if available.
    """

    materialize_only_last_token_logits: bool = True
    """
    Whether to only materialize logits for the last token. This should be set to False
    if returning log probs.
    """

    # =================================
    # Engine config
    # =================================
    enable_chunked_prefill: bool = False
    """Whether to enable chunked prefill."""

    num_speculative_tokens: int = 0
    """The number of speculative tokens to generate for decode steps."""

    mamba_replay_ssm: bool = False
    """For Mamba speculative decoding: enable ReplaySSM-style state management
    (https://tridao.me/blog/2026/replayssm/). Instead of writing the SSM state to HBM every decode
    step (and checkpointing per-draft states for rollback), keep a checkpoint state plus a small
    per-(layer, slot) ring buffer of cached SSM inputs (post-conv `x`/`B` and raw `dt`).
    Decode outputs are computed directly from the checkpoint and the cached inputs without
    materializing intermediate states; the checkpoint is re-materialized only on (early-)flush
    steps, and speculative rollback becomes a device-side ring-pointer move. Requires a per-head
    scalar `A` (Mamba-2 / TIE_HDIM). Only affects the SSM state; conv-state rollback is
    unchanged. No effect when `num_speculative_tokens == 0`."""

    mamba_replay_buffer_len: int = 16
    """ReplaySSM committed-history buffer length `B` (tokens). The logical flush threshold is
    `L = B + W` where `W = 1 + num_speculative_tokens` is the verification-window length, and
    the physical ring buffer is padded to the next power of two of `L`. A flush is scheduled one
    window early (`write_pos + 2W > L`) so a full window always fits. Must satisfy `B >= W`.
    Only used when `mamba_replay_ssm` is True."""

    mtp_verification: Literal['exact_match', 'rejection'] = 'rejection'
    """How MTP draft tokens are verified against the main model.

    "rejection" uses standard speculative (rejection) sampling: draft x_k is accepted with
    probability min(1, p(x_k) / q(x_k)) and the first rejected position emits a sample from
    normalize(max(0, p - q)), so per-position acceptance is sum_x min(p, q). "exact_match" samples
    the target independently and accepts a draft only if it equals that sample (acceptance
    sum_x p * q). Both emit target-distributed tokens and are identical for greedy (top_k=1)
    requests. The q above is the draft distribution set by `mtp_draft_sample_method`; with greedy
    drafts (one-hot q) both modes reduce to the same rule, accept with probability p(x) and
    otherwise emit a target sample other than x."""

    mtp_draft_sample_method: Literal['greedy', 'probabilistic'] = 'greedy'
    """How each MTP depth chooses its draft token (the same choice as vLLM's
    `draft_sample_method`, and the same default).

    "greedy" drafts the argmax of the depth's logits and treats the draft distribution as one-hot:
    a draft x is accepted with probability p(x), so per-position acceptance is p(argmax q). It
    keeps no draft distributions. "probabilistic" samples the draft from the request's filtered
    draft distribution q (temperature / top-k / top-p) and, under `mtp_verification='rejection'`,
    keeps q for verification (num_mtp_depths x max_requests x vocab fp32), raising acceptance to
    sum_x min(p, q). Greedy (top_k=1) requests draft the argmax either way. "probabilistic" with
    rejection verification is not yet supported with disaggregated inference (see
    `validate_mtp_disaggregation`)."""

    enable_prefix_caching: bool = False
    """Whether to enable prefix caching for KV cache block sharing."""

    vision_embedding_cache_max_bytes: int = 0
    """Maximum GPU bytes retained for reusable vision embeddings.

    A value of zero disables the cache. Cache entries use an automatically
    generated media-content key and, unless ``allow_stale_multimodal_embeddings``
    is enabled, are discarded whenever the inference engine is suspended or its
    generation epoch changes.
    """

    prefix_caching_eviction_policy: PrefixCachingEvictionPolicy = PrefixCachingEvictionPolicy.LRU
    """Eviction policy for prefix caching blocks. See `PrefixCachingEvictionPolicy` for options.

    Only applies when enable_prefix_caching is True.
    """

    prefix_caching_coordinator_policy: PrefixCachingCoordinatorPolicy = (
        PrefixCachingCoordinatorPolicy.LONGEST_PREFIX
    )
    """Routing policy for the DP inference coordinator. See
    `PrefixCachingCoordinatorPolicy` for options.

    Only applies when enable_prefix_caching is True and using a coordinator.
    """

    prefix_caching_routing_alpha: float = 1.0
    """How hard the coordinator penalises load when routing on prefix affinity:
    score = cache_score - alpha * relative_load.

    ``relative_load`` is a rank's in-flight count measured against the fleet mean, so it is
    zero while ranks are even and grows only as they diverge. Both terms are normalized, which
    makes alpha dimensionless: 0 is pure prefix affinity, and higher values divert to idle ranks
    more readily as the fleet becomes lopsided. Must be non-negative; it is not a blend weight
    and is not capped at 1.

    At 1.0 a single request of imbalance across two ranks exactly cancels a full cache hit, so
    affinity stops being decisive as soon as the fleet is uneven at all. The default keeps a hit
    decisive against mild imbalance while still diverting to idle ranks once ranks genuinely
    diverge. Larger fleets are less sensitive, since one request moves the mean less; the
    16-engine runs this was tuned on ran at 1.0.

    Only applies when enable_prefix_caching is True and using a coordinator.
    """

    prefix_cache_ttl_seconds: float = 300.0
    """How long the coordinator assumes an engine still holds routed prefix blocks or media.

    The coordinator sees cacheable work being routed but never sees evictions, so its view only
    gets staler. It prunes stale prefix-block entries on prefix updates and stale media-engine
    assignments on media updates.
    """

    media_cache_coordinator_policy: MediaCacheCoordinatorPolicy = (
        MediaCacheCoordinatorPolicy.AFFINITY
    )
    """Media-cache routing policy for the DP inference coordinator.

    Media affinity is active only when ``vision_embedding_cache_max_bytes`` is
    greater than zero. Media-salted prefix affinity is controlled separately by
    ``prefix_caching_coordinator_policy``.
    """

    media_cache_routing_weight: float = 1.0
    """Estimated vision-encoder reuse cost in compact-prompt block units.

    Multimodal coordinator routing combines this media-hit value with the number
    of matching routing-prefix blocks before blending cache affinity with load
    using ``prefix_caching_routing_alpha``. The engine independently uses
    post-expansion hashes for authoritative KV lookup. Must be non-negative.
    """

    prefix_caching_mamba_gb: Optional[float] = None
    """GPU memory budget (in GB) for the Mamba state cache used by prefix caching
    on hybrid models. Each cache slot stores SSM and conv states for all Mamba layers
    at a single block boundary. When set, Mamba states at KV divergence and last-aligned
    block boundaries are cached and reused across requests with matching prefixes.

    This budget covers both buffers allocated by MambaSlotAllocator: the durable cache
    (ssm_states/conv_states, max_slots slots reused across requests) and the per-step
    extraction scratch (intermediate_ssm_out/intermediate_conv_out). The scratch is
    sized to the tighter of two per-step bounds,
    ``min(ceil(max_tokens / block_size_tokens), 3 * max_requests)``, since a single
    engine step can extract at most one state per block_size_tokens of its token budget
    (and at most 3 per request). The scratch is reserved from this budget first, so a
    smaller ``max_tokens`` (or ``max_requests``) shrinks the scratch and leaves more
    durable cache slots."""

    disaggregation_shards: Optional[Union[str, Sequence["InferenceShardSpec"], Sequence[dict]]] = (
        None
    )
    """Prefill and decode shard topology for native disaggregated inference."""

    kv_transport_backend: Literal["nixl", "nccl"] = "nixl"
    """Backend for disaggregated KV and recurrent-state transfers."""

    kv_transfer_fabric_memory: Optional[bool] = None
    """Allocate the disaggregated transfer buffers (KV cache, DSA indexer keys, Mamba
    states) as CUDA VMM memory with FABRIC handles, so NIXL/UCX can read them with
    ``cuda_ipc`` over multi-node NVLink (e.g. prefill and decode on different nodes of
    one NVL72 rack) instead of over the network. Legacy CUDA IPC handles of the default
    allocator cannot be opened on another node. ``None`` enables it for NIXL
    disaggregation when the device supports FABRIC handles and an IMEX channel is
    visible; ``True`` requires it; ``False`` keeps the default allocator. Applies only
    with ``kv_cache_management_mode='persist'``."""

    disaggregation_role: Optional[Literal["prefill", "decode"]] = None
    """This engine's side of a prefill/decode split, or None when not disaggregated.

    Must be set before the context is built: a decode context drops
    ``prefix_caching_mamba_gb``, so one config can serve both roles. Native disaggregation
    sets it from ``disaggregation_shards``; callers that build their own context set it
    directly.
    """

    # =================================
    # Logging config
    # =================================
    track_paused_request_events: bool = False
    """
    Whether to track paused request events. If True, `add_event_pause()` is called on
    requests when they are paused during bookkeeping.
    """

    track_generated_token_events: bool = False
    """
    Whether to track per-token events with timestamps for each generated token.
    When enabled, each generated token creates a GENERATED_TOKEN event with a
    timestamp, useful for per-token latency analysis.
    """

    metrics_writer: Optional["WandbModule"] = None
    """Wandb module for writing metrics."""

    logging_step_interval: int = 0
    """
    The step interval at which to log inference metrics to wandb.
    Defaults to 0, which means no logging.
    """

    dsa_backend: Literal['triton', 'flashinfer'] = 'triton'
    """Kernels for DSA-over-GQA (simplified indexer) attention in dynamic batching. Both run
    indexer selection and sparse attention for decode, prefill and mixed steps from a per-step
    plan, so every step type can run as a CUDA graph. "triton" uses Megatron's Triton/Gluon
    kernels with FlashInfer's ``top_k_varlen`` (KV blocks a multiple of 128 tokens). "flashinfer"
    uses FlashInfer's DSA kernels (``flashinfer.sdsa`` and ``flashinfer.token_sparse``,
    trtllm-gen token-sparse decode) and FA4 (KV blocks a multiple of 64 tokens), and raises if
    they are missing."""

    sampling_backend: Literal['torch', 'flashinfer'] = 'torch'
    """Which sampling kernels to use during inference. Falls back to "torch" with a warning if
    "flashinfer" is requested but the package is not installed."""

    offset_sampling_seed_by_dp_rank: bool = True
    """
    If True, offset `inference_sampling_seed` by the data-parallel rank when seeding the
    sampling RNG. This gives each DP rank a unique generation seed so that the same prompt
    routed to different ranks produces different samples (important for RL training).
    If False (or `ModelParallelConfig.deterministic_mode` / `--deterministic-mode` is
    enabled), then all DP ranks share the same sampling / generation seed.
    """

    async_sched_mode: AsyncScheduleMode = AsyncScheduleMode.ASYNC
    """Mode used to schedule dynamic batching inference work. Defaults to async scheduling; use
    ``AsyncScheduleMode.LEGACY`` to disable it."""

    gc_mode: Literal["default", "defer_full"] = "defer_full"
    """Python garbage collection policy while the engine serves requests.

    `default` keeps CPython's automatic collection unchanged.
    `defer_full` keeps its collections of young objects and defers its full collections
    (which would walk every live object of the process including the in-flight request states)
    until the engine is idle, suspended, or shut down. Defaults to `defer_full`.
    """

    logprobs_mode: Literal['raw_logprobs', 'processed_logprobs'] = 'raw_logprobs'
    """Whether log-probs of engine-sampled tokens are modified by the sampling parameters.

    `'processed_logprobs'` applies each request's temperature, top-k, and top-p to the
    log-probs of tokens the engine sampled, including the top-N log-probs at those
    positions. Prompt log-probs and prompt top-N log-probs score tokens the engine did
    not sample, so they always use the raw distribution in both modes.
    """

    request_metadata_types: Optional[List[Tuple[str, torch.dtype]]] = None
    """
    A list of the per-request metadata types to track. Each entry is a tuple
    consisting of the string label and the target dtype.
    """

    coordinator_host: str = "127.0.0.1"
    """Address that the coordinator and engine ZMQ sockets bind to: the inference coordinator and
    the sockets the engine ranks open among themselves (collectives, request fan-out and
    KV-handoff completion). It does not affect the HTTP frontend, which has its own address
    (`ServeConfig.host`, or `--host` in the launch scripts).

    The default is loopback, so nothing is reachable from another machine. Multi-node inference
    or RL has to opt in with a wider address, typically ``0.0.0.0`` (every interface). Peers are
    then given this machine's hostname to connect to.

    WARNING: only use ``0.0.0.0`` on an isolated or secure network. The sockets have no
    authentication or encryption, so anyone who can reach them can control the engines.
    """

    use_synchronous_zmq_collectives: bool = False
    """Whether to use synchronous ZMQ collectives for inference. If True, the
    all_reduce_max operation will be performed synchronously, which can help reduce
    performance variability for MoEs.
    """

    ep_consensus_interval: int = 20
    """How many steps to skip between EP-consensus all-reduces when the engine
    has pending work. Consensus is always run immediately when there is no
    global work (to detect new arrivals quickly); this interval only applies
    to the busy case, where skipping avoids per-step all-reduce overhead.
    In the worst case, pausing is delayed by this many steps (~10–20 ms per
    step at typical decode throughput).
    """

    verbose: InitVar[bool] = False
    """Whether to log detailed context configuration at initialization.
    This is an InitVar and is not stored as a field on the config."""

    allow_stale_multimodal_embeddings: bool = False
    """Allow projected-media embeddings to survive weight-change boundaries.

    By default, suspend/resume and generation-epoch changes invalidate both the
    shared vision-embedding cache and request-local vision state. Enable this
    only when model weights are guaranteed not to change across those boundaries.
    """

    inference_shortcut_moe_overlap: bool = False
    """Overlap routed Shortcut MoE work with the ordinary predecessor forward."""

    def validate_mtp_disaggregation(self) -> None:
        """Reject probabilistic-draft rejection verification under disaggregated serving.

        Verifying a probabilistic draft by rejection sampling needs the draft distributions q it
        was sampled from. A disaggregated decode engine does not yet receive q with a prefill
        handoff, so the imported request's first drafts could only be verified by exact match,
        a silent drop in acceptance. Until the disaggregated MTP draft-distribution handoff
        lands, this combination is an error. Called again once the engine has its
        `disaggregation_role`, since that may be set after construction.
        """
        disaggregated = (
            self.disaggregation_shards is not None or self.disaggregation_role is not None
        )
        if (
            disaggregated
            and self.num_speculative_tokens > 0
            and self.mtp_verification == "rejection"
            and self.mtp_draft_sample_method == "probabilistic"
        ):
            raise ValueError(
                "mtp_verification='rejection' with mtp_draft_sample_method='probabilistic' is "
                "not yet supported with disaggregated inference: it requires the disaggregated "
                "MTP draft-distribution handoff, which is not implemented yet. Use "
                "mtp_draft_sample_method='greedy' or mtp_verification='exact_match'."
            )

    def validate_shortcut_moe_model(self, model_config) -> None:
        """Validate model compatibility before engine setup and CUDA graph capture."""
        if not self.inference_shortcut_moe_overlap:
            return
        if not model_config.moe_shortcut_connection:
            raise ValueError("inference_shortcut_moe_overlap requires Shortcut MoE")

        if model_config.transformer_impl != "inference_optimized":
            raise ValueError(
                "inference_shortcut_moe_overlap requires "
                "transformer_impl='inference_optimized' for the language model"
            )
        if model_config.params_dtype != torch.bfloat16:
            raise ValueError("inference_shortcut_moe_overlap requires BF16 model parameters")
        if model_config.fp4:
            raise ValueError("Shortcut MoE overlap with FP4 requires further testing")
        if model_config.fp8 and (
            model_config.fp8_recipe != Fp8Recipe.mxfp8
            or model_config.inference_grouped_gemm_backend != InferenceGroupedGemmBackend.FLASHINFER
        ):
            raise ValueError(
                "Shortcut MoE overlap with FP8 requires fp8_recipe='mxfp8' and "
                "inference_grouped_gemm_backend='flashinfer'. Other backends are intended for "
                "testing, not performance. Other FP8 recipes require further testing."
            )
        if model_config.fp8 and model_config.activation_func_tanh_clamp_scale is None:
            raise ValueError(
                "MXFP8 shortcut overlap requires activation_func_tanh_clamp_scale "
                "for FlashInfer experts; unclamped MXFP8 overlap is not yet validated."
            )
        if model_config.context_parallel_size != 1:
            raise ValueError("inference_shortcut_moe_overlap requires CP=1")
        # TP > 1 is safe because every TP-group collective stays on the main stream: see
        # ShortcutMoEBlock._forward_inference_overlap. These checks keep it that way.
        if model_config.tensor_model_parallel_size > 1 and not model_config.sequence_parallel:
            raise ValueError("inference_shortcut_moe_overlap with TP>1 requires sequence_parallel")
        if model_config.moe_shared_expert_overlap:
            # Would run the shared expert's TP collectives on a third stream.
            raise ValueError(
                "inference_shortcut_moe_overlap requires moe_shared_expert_overlap=False"
            )
        if model_config.inference_fuse_tp_communication:
            # Its fused reduce-scatter writes the residual (the pair input) in place on the
            # main stream while the shortcut stream reads that input.
            raise ValueError(
                "inference_shortcut_moe_overlap requires inference_fuse_tp_communication=False"
            )
        if model_config.inference_moe_token_dispatcher_type != "nvls":
            raise ValueError("inference_shortcut_moe_overlap requires the NVLS dispatcher")
        if model_config.inference_disable_triton_nvls_kernels:
            raise ValueError("inference_shortcut_moe_overlap requires Triton NVLS kernels")
        if model_config.fine_grained_activation_offloading:
            raise ValueError(
                "inference_shortcut_moe_overlap requires "
                "fine_grained_activation_offloading=False"
            )
        if model_config.batch_invariant_mode:
            raise ValueError(
                "inference_shortcut_moe_overlap requires further testing with batch-invariant mode"
            )

    def resolve_pg_collection(self) -> ProcessGroupCollection:
        """Return the configured process groups, falling back to the MPU globals.

        This is the compatibility boundary for inference: engines and wrappers call it and can then
        assume a collection, instead of each re-deriving one from global state. Resolution is lazy
        so it happens after ``initialize_model_parallel``, not at config construction.

        The fallback is returned without being stored on the config. ``pg_collection`` stays
        ``None`` unless the caller set it, because the inference context and controller read that
        field and treat ``None`` as "no explicit collection". Storing the global groups would
        change which branch they take depending on which component resolved first, and would pin
        the groups of one parallel-state initialization onto a long-lived config.
        """
        if self.pg_collection is not None:
            return self.pg_collection
        return ProcessGroupCollection.use_mpu_process_groups()

    def __post_init__(self, verbose: bool):
        self._verbose = verbose
        self.async_sched_mode = AsyncScheduleMode(self.async_sched_mode)
        # Not capped at 1: alpha stopped being a blend weight when the score became
        # cache_score - alpha * relative_load, and values above 1 are meaningful --
        # they let load outweigh a full cache hit once ranks diverge.
        if self.prefix_caching_routing_alpha < 0.0:
            raise ValueError(
                f"prefix_caching_routing_alpha must be non-negative, "
                f"got {self.prefix_caching_routing_alpha}"
            )
        if self.media_cache_routing_weight < 0:
            raise ValueError(
                "media_cache_routing_weight must be non-negative, "
                f"got {self.media_cache_routing_weight}"
            )

        if self.logprobs_mode not in ("raw_logprobs", "processed_logprobs"):
            raise ValueError(
                f"Unsupported logprobs_mode {self.logprobs_mode!r}. "
                "Supported modes: raw_logprobs, processed_logprobs."
            )

        if self.gc_mode not in ("default", "defer_full"):
            raise ValueError(
                f"Unsupported gc_mode {self.gc_mode!r}. Supported modes: default, defer_full."
            )

        # The speculative log-probs path does not yet apply processed-logprobs.
        if self.logprobs_mode == "processed_logprobs" and self.num_speculative_tokens > 0:
            raise ValueError(
                "logprobs_mode='processed_logprobs' is not yet supported with speculative decoding "
                "(num_speculative_tokens > 0)."
            )

        if self.mtp_verification not in ("exact_match", "rejection"):
            raise ValueError(
                f"Unsupported mtp_verification {self.mtp_verification!r}. "
                "Supported values: exact_match, rejection."
            )

        if self.mtp_draft_sample_method not in ("greedy", "probabilistic"):
            raise ValueError(
                f"Unsupported mtp_draft_sample_method {self.mtp_draft_sample_method!r}. "
                "Supported values: greedy, probabilistic."
            )

        self.validate_mtp_disaggregation()

        if self.sampling_backend == 'flashinfer':
            try:
                import flashinfer  # noqa: F401
            except ImportError:
                warnings.warn(
                    "sampling_backend='flashinfer' was requested but the flashinfer "
                    "package is not installed; falling back to sampling_backend='torch'."
                )
                self.sampling_backend = 'torch'
