# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Registry of the GPU kernels Megatron-LM dispatches and the determinism tests that cover them.

Every kernel-bearing source file in ``megatron/`` must be registered here, and every
registered kernel must name at least one bit-exact test (or an explicit exemption with a
reason). Two consumers enforce this:

* ``tests/unit_tests/determinism/kernels/test_manifest.py`` -- fails the unit-test bucket
  when a kernel file in the tree is unregistered, a registered path does not exist, or an
  entry has neither tests nor an exemption.
* ``tools/check_kernel_determinism_coverage.py`` -- runs in the ``linting`` CI job on the
  files a PR changes and fails when a kernel-bearing file is unregistered, or when a
  registered kernel source changes without its determinism test changing too (override
  with the ``EXEMPT_LABEL`` PR label).

Keep this module importable with the standard library only: the CI tool loads it by file
path in a job without torch installed.

A *kernel* here is any code path where Megatron itself launches or selects a GPU kernel
whose numerical result could depend on scheduling: Triton ``@jit`` kernels, ``jit_fuser`` /
``torch.compile`` fused functions, C++/CUDA extensions, Transformer Engine and external
library dispatch with algorithm choices (grouped GEMM, causal_conv1d, mamba_ssm, FLA,
DeepEP), and torch ops with a non-deterministic accumulation (``scatter_add_``,
``index_add_``, ``index_put_(accumulate=True)``, ``bincount``, embedding backward).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

# PR label that lets a kernel change merge without touching its determinism test
# (refactors, comment-only edits). Maintainers create it once in the repository.
EXEMPT_LABEL = "determinism-exempt"

# Directories whose every ``.py`` file (``__init__.py`` excluded) must be registered.
KERNEL_DIRECTORIES: Tuple[str, ...] = ("megatron/core/fusions", "megatron/core/ssm/ops")

# Regular expressions (``re.MULTILINE``) that mark a source file as kernel-bearing wherever
# it lives. Matched against the file's current contents by both consumers.
KERNEL_CONTENT_PATTERNS: Tuple[str, ...] = (
    r"@triton\.(jit|autotune|heuristics)",
    r"^\s*(import|from) triton\b",
    r"^\s*(import|from) tilelang\b",
    r"@jit_fuser\b",
    r"\btorch\.compile\b",
    r"\bload_inline\(",
    r"\bCUDAExtension\(",
    r"\.scatter_add_?\(",
    r"\.index_add_?\(",
    r"index_put_?\((?:[^()\n]|\([^()\n]*\))*accumulate\s*=\s*True",
    r"\btorch\.bincount\(",
    r"\btorch\.histc\(",
    r"\bF\.embedding\(",
    # -- external-library kernel dispatch: call sites, never bare imports (a module that
    #    only imports a class or checks isinstance() does not launch anything). Files that
    #    match are registered with ``kind="dispatch"`` (see ``KernelEntry``).
    # Transformer Engine C++ extension (``import transformer_engine_torch as tex``).
    r"\btex\.[A-Za-z_]\w*\(",
    # TE collectives / GEMM / FP8-FP4 master-weight casts / CUDA-graph capture.
    r"\b(gather_along_first_dim|reduce_scatter_along_first_dim)\s*\(",
    r"\b(general_gemm|te_general_gemm|cast_to_fp8|fp8_gemm|cast_master_weights_to_fp8|quantize_master_weights)\s*\(",
    r"\bmake_graphed_callables\s*\(",
    # Fused RoPE (TE / flash-attn / Megatron Triton MLA RoPE) dispatch.
    r"\b(fused_apply_rotary_pos_emb\w*|apply_fused_qkv_rotary_pos_emb|fused_apply_mla_rope_for_\w+|apply_rotary_emb_flash)\s*\(",
    # causal_conv1d / mamba_ssm / flash-linear-attention.
    r"\bcausal_conv1d_(fn|update|update_cuda|varlen_fn|varlen_states|varlen_carry_states|cp)\s*\(",
    r"\b(mamba_chunk_scan_combined\w*|mamba_split_conv1d_scan_combined\w*|selective_state_update|selective_scan_fn)\s*\(",
    r"\b((chunk|fused_recurrent)_gated_delta_(rule|product)\w*|chunk_gdn2|l2_norm|l2norm_(fwd|bwd))\s*\(",
    # DeepEP buffers and cuTile kernels.
    r"\bfused_(dispatch|combine)\s*\(|\b\w*buffer\.(low_latency_)?(dispatch|combine)\s*\(",
    r"@ct\.kernel\b|\bct\.launch\s*\(",
    # FlashInfer (sampling, MXFP8 quantize / GEMM, fused MoE).
    r"\bflashinfer\w*\.[A-Za-z_][\w.]*\(|\bflashinfer_\w+\s*\(|\b(mxfp8_quantize|mm_mxfp8|shuffle_matrix_a|cutlass_fused_moe|get_shuffle_matrix_sf_a_row_indices)\s*\(",
    # apex / TE multi-tensor kernels (scale, l2norm, Adam).
    r"\bmulti_tensor_applier\s*\(",
)


@dataclass(frozen=True)
class KernelEntry:
    """One kernel (or tightly coupled kernel family) and its determinism coverage."""

    name: str
    sources: Tuple[str, ...]
    tests: Tuple[str, ...] = ()
    # Kernel family (``triton``, ``torch.compile``, ``cuda-ext``, ``te-wrapper``, ``torch-op``,
    # ``external-lib``, ``tilelang``) or ``dispatch``: the sources do not define a kernel but
    # select among / call external ones (TE, causal_conv1d, mamba_ssm, FLA, FlashInfer, apex).
    # Dispatch entries are covered by the tests of the kernels they call (named in ``notes``),
    # so ``test_manifest`` does not require their tests to import the source module.
    kind: str = ""
    training_path: bool = True
    notes: str = ""
    # Set (with a reason) only when a bit-exact test is impossible in CI, e.g. the kernel
    # needs hardware or a dependency the CI container lacks. Visible coverage debt.
    exempt_reason: str = ""


# Test-file prefixes used below.
K = "tests/unit_tests/determinism/kernels/"
C = "tests/unit_tests/determinism/correctness/"

KERNELS: Tuple[KernelEntry, ...] = (
    KernelEntry(
        name="csa_output_rope_reconstruction",
        sources=("megatron/core/ops/attention/csa/output_rope.py",),
        tests=(K + "test_csa_output_rope.py",),
        kind="triton",
        notes="Alias-safe output/gradient reconstruction, SBHD B>1 and THD/CP positions. The "
        "opt-in in-place un-rotation (MCORE_OUTPUT_ROPE_DO_INPLACE for the output gradient, "
        "MCORE_OUTPUT_ROPE_O_INPLACE for the saved output) runs the same kernel without its NoPE "
        "copy; the test checks that it hands the backward the same bits and leaves dq, dkv, "
        "d_sink and the parameter gradients bit-identical through the packed, joint and SBHD "
        "Functions and wo_a, with stand-in kernels and, on SM10x, with FlashMLA and cuDNN's "
        "deterministic backward.",
    ),
    KernelEntry(
        name="cross_layer_tensor_state",
        sources=(
            "megatron/core/transformer/state_boundary.py",
            "megatron/core/transformer/stateful_module.py",
            "megatron/core/context_parallel/shared_state.py",
        ),
        tests=(K + "test_shared_tensor_state.py",),
        kind="dispatch",
        notes="Eager/checkpoint/Torch and TE graph state replay, plus explicit CP layout/gather gradients.",
    ),
    # ---------------------------------------------------------------- fused elementwise (jit_fuser / torch.compile)
    KernelEntry(
        name="fused_bias_swiglu",
        sources=("megatron/core/fusions/fused_bias_swiglu.py",),
        tests=(K + "test_fused_activations.py",),
        kind="torch.compile",
        notes="Elementwise; weighted variants reduce the per-token weight grad over ffn (Inductor tree reduction).",
    ),
    KernelEntry(
        name="fused_bias_geglu",
        sources=("megatron/core/fusions/fused_bias_geglu.py",),
        tests=(K + "test_fused_activations.py",),
        kind="torch.compile",
    ),
    KernelEntry(
        name="fused_bias_gelu",
        sources=("megatron/core/fusions/fused_bias_gelu.py",),
        tests=(K + "test_fused_activations.py",),
        kind="torch.compile",
    ),
    KernelEntry(
        name="fused_weighted_squared_relu",
        sources=("megatron/core/fusions/fused_weighted_squared_relu.py",),
        tests=(K + "test_fused_activations.py",),
        kind="torch.compile",
    ),
    KernelEntry(
        name="fused_bias_dropout_add",
        sources=("megatron/core/fusions/fused_bias_dropout.py",),
        tests=(K + "test_fused_activations.py",),
        kind="torch.compile",
        notes="Consumes the CUDA RNG; replayed under a restored RNG state.",
    ),
    KernelEntry(
        name="compiled_activations",
        sources=(
            "megatron/core/activations.py",
            "megatron/core/transformer/utils.py",
            "megatron/core/transformer/torch_norm.py",
        ),
        tests=(K + "test_fused_activations.py",),
        kind="torch.compile",
        notes="squared_relu/quick_gelu/fast_gelu/tanh_soft_clamp/situ/situ_glu, openai/erf GELU, "
        "L2Norm._norm (row reduction).",
    ),
    KernelEntry(
        name="attention_kernels_and_dispatch",
        sources=("megatron/core/transformer/attention.py",),
        tests=(
            K + "test_fused_activations.py",
            K + "test_runtime_cp_attention.py",
            "tests/unit_tests/test_emerging_optimizers.py",
        ),
        kind="dispatch",
        notes="Attention._apply_output_gate is replayed in test_fused_activations.py. "
        "Packed SelfAttention dispatch through RoPE and TE attention is replayed with runtime "
        "CP1/CP2/CP4, including input/parameter gradients and CP-state restoration, in "
        "test_runtime_cp_attention.py. QKV layout-driven optimizer dispatch is covered in "
        "test_emerging_optimizers.py.",
    ),
    KernelEntry(
        name="fused_vocab_parallel_cross_entropy",
        sources=("megatron/core/fusions/fused_cross_entropy.py",),
        tests=(K + "test_fused_activations.py",),
        kind="torch.compile",
        notes="Rejected by --deterministic-mode (op catalog); the replay test records its status as xfail(strict=False).",
    ),
    KernelEntry(
        name="te_fused_cross_entropy",
        sources=("megatron/core/extensions/transformer_engine.py",),
        tests=(K + "test_te_wrappers.py",),
        kind="external-lib",
        notes="Replays TE's overwrite_input path when supported.",
    ),
    KernelEntry(
        name="jit_fuser",
        sources=("megatron/core/jit.py",),
        kind="torch.compile",
        exempt_reason="Decorator only (selects torch.compile / torch.jit.script); every decorated function is registered above.",
    ),
    KernelEntry(
        name="dsv4_q_rms_norm",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/deepseek_v4_hybrid_attention.py",
        ),
        tests=(
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2_early_compressor.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_shared_input_quant.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2.py",
            K + "test_fused_activations.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_hybrid_attention.py",
            K + "test_component_nvtx.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_cp_halo_async.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_qkv_glue.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_wqa_dgrad_accumulate.py",
        ),
        kind="torch.compile",
        notes="Weightless query RMS norm compiled with torch.compile (row reduction over head_dim); "
        "standalone replay is in test_fused_activations. The DSv4 module tests cover static-spec "
        "construction and optional latent norms around the registered TE / RoPE / CSA kernels. "
        "test_component_nvtx checks that the opt-in component NVTX ranges leave the module code "
        "untouched when off and its numerics bit-identical when on. test_dsv4_cp_halo_async "
        "checks that the asynchronous CP halo exchange (MCORE_DSV4_CP_HALO_ASYNC) keeps V4.1 "
        "attention stacks' outputs and gradients bit-identical, eagerly and in a CUDA graph. "
        "test_dsv4_qkv_glue checks the same for the shared CP RoPE positions "
        "(MCORE_DSV4_CP_SHARED_ROPE_POSITIONS) and the in-place halo KV-projection buffer "
        "(MCORE_DSV4_CP_HALO_KV_BUFFER) through V4.1 layer stacks, main_grad included.",
    ),
    KernelEntry(
        name="dsv4_batched_output_projection",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/dsv4_batched_linear.py",
        ),
        tests=(
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_hybrid_attention.py",
        ),
        kind="dispatch",
        notes="TE BF16/MXFP8 strided batched GEMM with flat optimizer-visible weights. "
        "The projection parity test checks repeated main-grad accumulation and three "
        "bit-exact forward/backward replays under contention when TE provides BatchedLinear.",
    ),
    KernelEntry(
        name="dsv4_grouped_projection_bmm",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/deepseek_v4_hybrid_attention.py",
        ),
        tests=(
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2_early_compressor.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_shared_input_quant.py",
            K + "test_dsv4_grouped_projection.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_hybrid_attention.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_cp_halo_async.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_qkv_glue.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_wqa_dgrad_accumulate.py",
        ),
        kind="torch-op",
        notes="Legacy (non-TE) grouped output projection as cuBLAS strided-batched GEMMs on the "
        "token-major tensors (MCORE_DSV4_GROUP_PROJ_BMM, on by default). The kernel test compares "
        "the output and the input and weight gradients with the torch.einsum path bit for bit "
        "(64K CP16 proxy and odd shapes), checks the dispatch conditions, and replays forward "
        "and backward bit-exactly under contention and in a CUDA graph; the module test repeats "
        "the comparison through a built attention module's native projection. The module's "
        "asynchronous CP halo exchange (MCORE_DSV4_CP_HALO_ASYNC) moves no projection; "
        "test_dsv4_cp_halo_async checks its outputs and gradients bit for bit.",
    ),
    # ---------------------------------------------------------------- Megatron Triton fusions
    KernelEntry(
        name="fused_pad_routing_map",
        sources=("megatron/core/fusions/fused_pad_routing_map.py",),
        tests=(K + "test_fused_triton_kernels.py",),
        kind="triton",
    ),
    KernelEntry(
        name="fused_indices_to_multihot",
        sources=("megatron/core/fusions/fused_indices_converter.py",),
        tests=(K + "test_fused_triton_kernels.py",),
        kind="triton",
    ),
    KernelEntry(
        name="fused_row_copy",
        sources=("megatron/core/fusions/fused_row_copy.py",),
        tests=(K + "test_fused_triton_kernels.py",),
        kind="triton",
        notes="Copy with unique stores; bit-identical to Tensor.contiguous.",
    ),
    KernelEntry(
        name="fused_embedding_wgrad",
        sources=("megatron/core/fusions/fused_embedding_wgrad.py",),
        tests=(K + "test_tensor_parallel_kernels.py",),
        kind="triton",
        notes="Embedding weight gradient added into main_grad from sorted per-token partial sums "
        "in a fixed order; bit-identical to PyTorch's embedding backward followed by main_grad.add_.",
    ),
    KernelEntry(
        name="fused_moe_residual_add",
        sources=("megatron/core/fusions/fused_moe_residual_add.py",),
        tests=(K + "test_fused_triton_kernels.py",),
        kind="triton",
        notes="Elementwise with unique stores; bit-identical to the two unfused adds it replaces.",
    ),
    KernelEntry(
        name="fused_mla_yarn_rope",
        sources=("megatron/core/fusions/fused_mla_yarn_rope_apply.py",),
        tests=(K + "test_fused_triton_kernels.py",),
        kind="triton",
        notes="Elementwise rotations under timing-based triton.autotune; fwd+bwd replay in sbhd and thd.",
    ),
    KernelEntry(
        name="fused_mhc_kernels",
        sources=(
            "megatron/core/fusions/fused_mhc_kernels.py",
            "megatron/core/transformer/hyper_connection.py",
        ),
        tests=(
            K + "test_fused_triton_kernels.py",
            "tests/unit_tests/transformer/test_single_pass_mhc.py",
            "tests/unit_tests/models/test_v41_state_integration.py",
            K + "test_component_nvtx.py",
        ),
        kind="triton",
        notes="Sinkhorn / h_aggregate / h_post_bda / proj_rms_compute_h on the triton, native (torch.compile) and cuTile backends."
        " test_component_nvtx covers the opt-in component NVTX ranges on the mHC entry points."
        " fused_add_3_sequential (MCORE_MHC_SP_FUSED_GRAD_ADD, default exact) rounds after each "
        "add like the two ordered eager adds it replaces and matches them bit for bit; "
        "test_fused_triton_kernels compares and replays it, test_single_pass_mhc checks the "
        "gradients of a sublayer chain with the switch off and on."
        " The opt-in single-pass cuTile projection + RMS (MCORE_MHC_SP_CUTILE_PROJ_RMS, "
        "eps_inside_sqrt) replays bit-exactly in test_fused_triton_kernels; it is not bit-identical "
        "to the default Inductor single-pass mapping.",
    ),
    KernelEntry(
        name="streamwise_residual_ops",
        sources=("megatron/core/transformer/streamwise_residual_ops.py",),
        tests=(K + "test_streamwise_residual_ops.py",),
        kind="triton",
        notes="Fused streamwise read/write with fixed-order controller-gradient reductions; "
        "replay covers identity carry and learned retention.",
    ),
    # ---------------------------------------------------------------- apex CUDA extensions and local TP layers
    KernelEntry(
        name="fused_layer_norm",
        sources=("megatron/core/fusions/fused_layer_norm.py",),
        tests=(K + "test_tensor_parallel_kernels.py",),
        kind="cuda-ext",
        notes="apex FastLayerNormFN / FusedLayerNormAffineFunction; dgamma/dbeta cross-row reduction.",
    ),
    KernelEntry(
        name="fused_scale_mask_softmax",
        sources=(
            "megatron/core/fusions/fused_softmax.py",
            "megatron/core/transformer/dot_product_attention.py",
        ),
        tests=(K + "test_tensor_parallel_kernels.py",),
        kind="cuda-ext",
        notes="apex scaled_(upper_triang_)masked_softmax_cuda; the local attention path around it is cuBLAS bmm.",
    ),
    KernelEntry(
        name="tensor_parallel_layers",
        sources=("megatron/core/tensor_parallel/layers.py",),
        tests=(
            K + "test_tensor_parallel_kernels.py",
            "tests/unit_tests/optimizer/test_grad_norm_gtp_invariance.py",
            "tests/unit_tests/tensor_parallel/test_tp_attrs_without_init.py",
        ),
        kind="torch-op",
        notes="VocabParallelEmbedding (weight[idx] deterministic branch vs F.embedding, and the main_grad "
        "accumulation of gradient_accumulation_fusion) and local Column/RowParallelLinear "
        "incl. apex fused_weight_gradient_mlp_cuda gradient-accumulation fusion. Optimizer "
        "layout metadata propagation is covered in test_tp_attrs_without_init.py.",
    ),
    KernelEntry(
        name="vocab_parallel_cross_entropy",
        sources=("megatron/core/tensor_parallel/cross_entropy.py",),
        tests=(K + "test_tensor_parallel_kernels.py",),
        kind="torch-op",
    ),
    KernelEntry(
        name="tensor_parallel_mappings",
        sources=("megatron/core/tensor_parallel/mappings.py",),
        tests=(
            C + "test_transformer_layer.py",
            C + "test_gpt_model.py",
            K + "test_csa_packed_kernels.py",
        ),
        kind="external-lib",
        notes="NCCL floating-point reductions pinned by NCCL_ALGO=Ring; covered by the TP/EP/FSDP cells of the model-level suite.",
    ),
    KernelEntry(
        name="tensor_parallel_random_share_storage",
        sources=("megatron/core/tensor_parallel/random.py",),
        kind="cuda-ext",
        exempt_reason="load_inline extension aliases tensor storage on the host; no GPU compute.",
    ),
    # ---------------------------------------------------------------- Transformer Engine wrappers
    KernelEntry(
        name="transformer_engine_wrappers",
        sources=("megatron/core/extensions/transformer_engine.py",),
        tests=(
            K + "test_te_wrappers.py",
            C + "test_fp8_determinism.py",
            K + "test_runtime_cp_attention.py",
            K + "test_mxfp8_weight_swizzle_cache.py",
        ),
        kind="te-wrapper",
        notes="TE Linear / LayerNormLinear / Norm / GroupedLinear / DotProductAttention / fused RoPE replayed standalone; "
        "FP8/FP4 recipes in the model-level suite. Runtime CP binding and restoration are "
        "replayed through packed SelfAttention in test_runtime_cp_attention.py. The Linear and "
        "LayerNormLinear forwards' MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE hook "
        "(mxfp8_weight_swizzle_cache) is replayed in test_mxfp8_weight_swizzle_cache.py and "
        "test_te_wrappers.py.",
    ),
    KernelEntry(
        name="mxfp8_weight_swizzle_cache",
        sources=("megatron/core/extensions/mxfp8_weight_swizzle_cache.py",),
        tests=(
            K + "test_mxfp8_weight_swizzle_cache.py",
            K + "test_te_wrappers.py",
            "tests/unit_tests/extension/test_mxfp8_weight_swizzle_cache.py",
        ),
        kind="dispatch",
        notes="Opt-in (MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE=1): on the first microbatch of a step, "
        "TE's swizzle_scales_for_gemm_ (the scale swizzle TE's GEMM runs) writes the scales of "
        "an MXFP8 primary weight into a staging buffer, which a device copy moves into "
        "persistent buffers; TE Linear/LayerNormLinear forward and dgrad GEMMs then read them "
        "instead of swizzling per GEMM. Replayed bit-exactly under contention through "
        "TEColumnParallelLinear (test_mxfp8_weight_swizzle_cache.py) and "
        "TELayerNormColumnParallelLinear (test_te_wrappers.py); the extension test compares "
        "outputs, input gradients and main_grad with the switch off and on across in-place "
        "weight updates, for TELinear, the column/row-parallel wrappers and "
        "TELayerNormColumnParallelLinear, eagerly and in one CUDA graph over all microbatches.",
    ),
    KernelEntry(
        name="te_shared_input_quantization",
        sources=(
            "megatron/core/extensions/te_shared_input_quantization.py",
            "megatron/core/transformer/experimental_attention_variant/deepseek_v4_hybrid_attention.py",
        ),
        tests=(
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2_early_compressor.py",
            K + "test_te_shared_input_quantization.py",
            "tests/unit_tests/extension/test_te_shared_input_quantization.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_shared_input_quant.py",
        ),
        kind="dispatch",
        notes="Opt-in (MCORE_DSV4_SHARED_INPUT_QUANT=1): DSv4 attention's wq_a quantizes its input "
        "h with TE's MXFP8 quantize (tex.quantize, the layer's own quantizer and usages) into rows "
        "D_window.. of buffers sized for [halo; h], and wkv, whose input is the halo rows in front "
        "of h's memory (MCORE_DSV4_CP_HALO_KV_BUFFER; h itself without CP), quantizes only the halo "
        "rows (the same TE kernel) and interleaves the two blocks' column-wise scale tiles "
        "(torch.cat); a wrapper of TE's _linear_forward_impl hands each armed layer that "
        "quantization through a stand-in input quantizer. Replayed bit-exactly under contention "
        "(two MXFP8 linears, MXFP8 primary weights, fused FP32 main_grad) in "
        "test_te_shared_input_quantization.py; the extension test compares every quantized byte "
        "with TE's own quantization of each input and the layers' outputs, input gradients and "
        "main_grads with separate quantizations, eagerly and in one CUDA graph; the DSv4 test "
        "does the same for V4.1 attention stacks (CP 1, 2 and 4, the halo switches off and on).",
    ),
    KernelEntry(
        name="te_wgrad_overlap",
        sources=(
            "megatron/core/extensions/te_wgrad_overlap.py",
            "megatron/core/transformer/experimental_attention_variant/deepseek_v4_hybrid_attention.py",
        ),
        tests=(
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2_early_compressor.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_shared_input_quant.py",
            K + "test_te_wgrad_overlap.py",
            "tests/unit_tests/extension/test_te_wgrad_overlap.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_hybrid_attention.py",
            "tests/unit_tests/test_te_wgrad_overlap_ddp.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_qkv_glue.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_wqa_dgrad_accumulate.py",
        ),
        kind="dispatch",
        notes="Opt-in per layer (MCORE_DSV4_WQB_WGRAD_OVERLAP=1 opts in DSv4's wq_b): inside an "
        "opted-in TE Linear's backward (scoped by pre/post hooks on its autograd node), a wrapper "
        "of TE's general_gemm runs the wgrad GEMM (cuBLASLt, fused FP32 main_grad accumulation) "
        "on a side stream forked before the dgrad GEMM and joined right after, with its own "
        "cuBLAS workspace; the GEMMs themselves are TE's. Replayed bit-exactly under contention "
        "(BF16 and MXFP8) in test_te_wgrad_overlap.py; the extension test compares outputs, input "
        "gradients and main_grad before and after enable() (column and row wrappers, with and "
        "without the MXFP8 swizzle cache, unfused wgrads, two stacked layers), eagerly and in one "
        "CUDA graph over all microbatches, and checks which GEMMs ran on which stream; the DSv4 "
        "module test does the same through a built attention layer, and the DDP test compares "
        "Muon/MXFP8 trajectories (parameter gather through the gradient buffer, overlapped "
        "gradient reduce), eagerly and graphed.",
    ),
    KernelEntry(
        name="te_dgrad_accumulate",
        sources=(
            "megatron/core/extensions/te_dgrad_accumulate.py",
            "megatron/core/transformer/experimental_attention_variant/deepseek_v4_hybrid_attention.py",
        ),
        tests=(
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2_early_compressor.py",
            K + "test_te_dgrad_accumulate.py",
            "tests/unit_tests/extension/test_te_dgrad_accumulate.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_wqa_dgrad_accumulate.py",
        ),
        kind="dispatch",
        notes="Opt-in per layer (MCORE_DSV4_WQA_DGRAD_ACCUMULATE=1 opts in DSv4's Q "
        "down-projection wq_a): an autograd node between a TE Linear's input and its other "
        "readers hands their gradient sum, summed by autograd as before, to the Linear's backward, "
        "and inside it (scoped by pre/post hooks on its autograd node) a wrapper of TE's "
        "general_gemm passes that sum to the dgrad GEMM as its output with accumulate=True "
        "(cuBLASLt beta = 1, which rounds the FP32 product to BF16 before adding, as the "
        "separate BF16 add did); the GEMMs themselves are TE's. Replayed bit-exactly under "
        "contention (BF16 and MXFP8 primary weights, DSv4.1's wq_a/wkv shapes) in "
        "test_te_dgrad_accumulate.py; the extension test compares the input, halo and weight "
        "gradients and main_grad with autograd's add (BF16, MXFP8 and MXFP8 primary weights, the "
        "proxy shape, -0.0 in the summed gradient, the fallbacks, stacked with te_wgrad_overlap), "
        "eagerly and in one CUDA graph; test_dsv4_wqa_dgrad_accumulate does the same through "
        "chained V4.1 attention layers (CP 1, 2 and 4, the halo and wq_b overlap switches "
        "off and on, mla_up_proj recompute), eagerly and in one CUDA graph.",
    ),
    KernelEntry(
        name="dsv4_rmsnorm_into_halo_buffer",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/deepseek_v4_hybrid_attention.py",
        ),
        tests=(
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2_early_compressor.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_shared_input_quant.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_qkv_glue.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_wqa_dgrad_accumulate.py",
        ),
        kind="dispatch",
        notes="Opt-in (MCORE_DSV4_CP_HALO_KV_BUFFER): under context parallelism the layer's input "
        "RMSNorm runs as TE's rmsnorm_fwd / rmsnorm_bwd with transformer_engine.pytorch.RMSNorm's "
        "arguments, writing into rows D_window.. of the KV projection's input buffer, which the "
        "projection then reads in place instead of a torch.cat. test_dsv4_qkv_glue compares the "
        "output and the input and weight gradients with te.RMSNorm bit for bit, and V4.1 layer "
        "stacks (CP 1, 2 and 4, MXFP8 and BF16, mla_up_proj recompute, the halo switches off and "
        "on) with the switch off, eagerly and in one CUDA graph, main_grad included, and under "
        "DDP with the distributed optimizer and an overlapped parameter all-gather.",
    ),
    KernelEntry(
        name="kitchen_extension",
        sources=("megatron/core/extensions/kitchen.py",),
        kind="te-wrapper",
        exempt_reason="Public stub of the internal Kitchen library; no kernels in this repository.",
    ),
    # ---------------------------------------------------------------- MoE
    KernelEntry(
        name="virtual_expert_planner",
        sources=("megatron/core/transformer/moe/ops/virtual_expert_triton.py",),
        tests=(
            K + "test_moe_kernels.py",
            "tests/unit_tests/transformer/moe/test_virtual_experts.py",
        ),
        kind="triton",
        notes="Route planning agrees with an independent CPU oracle for EP=1/2/4/8, skew/ties, "
        "empty and strided inputs. Cached shapes and alignments replay bit-exactly with changing "
        "routes in CUDA graphs. Production barrier timeouts cover both peer handshake phases "
        "and missing grid participants; delayed peers complete in eager and graph replay. "
        "Transport replay checks BF16/MXFP8 weights and FP32/BF16 gradients with scoped allocators.",
    ),
    KernelEntry(
        name="moe_utils",
        sources=("megatron/core/transformer/moe/moe_utils.py",),
        tests=(K + "test_moe_kernels.py",),
        kind="torch-op",
        notes="permute/unpermute (index_add_ vs scatter_add_), routing (index_put_ vs scatter), sort_chunks, aux loss, "
        "router gating GEMM, TE fused permutation/router kernels. The moe_env_flags trims (router operand "
        "fast cast, saved FP32 router input, 0-dim aux-loss gradient, RandomSTE empty_like) are compared "
        "bit for bit against their original paths.",
    ),
    KernelEntry(
        name="moe_router_fast_cast",
        sources=("megatron/core/transformer/moe/router_fast_cast.py",),
        tests=(K + "test_router_fast_cast.py",),
        kind="triton",
        notes="Elementwise BF16/FP16 -> FP32 widening of the router GEMM operands. Every 16-bit "
        "pattern, ragged tails, replay under contention, ineligible inputs and the cold-capture "
        "Tensor.to fallback match Tensor.to bit for bit; router gating parity is in test_moe_kernels.",
    ),
    KernelEntry(
        name="mok_route_adapter",
        sources=("megatron/core/transformer/moe/megakernel/mok/route_adapter.py",),
        tests=(K + "test_mok_kernels.py",),
        kind="triton",
        notes="Dense routing-map compaction and router-gradient scatter use one CTA per token "
        "and unique expert indices; replayed with missing routes and side-stream contention, and "
        "with the index gradient left unmaterialized (bit-identical to the materialized path).",
    ),
    KernelEntry(
        name="mok_runtime",
        sources=(
            "megatron/core/transformer/moe/megakernel/mok/backend.py",
            "megatron/core/transformer/moe/megakernel/mok/runtime.py",
            "megatron/core/transformer/moe/megakernel/mok/weights.py",
        ),
        kind="dispatch",
        exempt_reason="MOK forward/backward, schedule, and weight-descriptor kernels require "
        "Blackwell GPUs and the optional qizhang/mcore-integration MOK build, which are not "
        "available in the H100 determinism bucket. Routing conversion is replayed separately.",
    ),
    KernelEntry(
        name="moe_router",
        sources=("megatron/core/transformer/moe/router.py",),
        tests=(
            K + "test_moe_kernels.py",
            "tests/unit_tests/transformer/moe/test_virtual_experts.py",
        ),
        kind="torch.compile",
        notes="MoonEP compact IDs, scores and gradients replay for fused, unfused, hash and QB routing. "
        "The static per-token aux-loss token count is bit-identical to the all-reduced one.",
    ),
    KernelEntry(
        name="moe_token_dispatchers",
        sources=(
            "megatron/core/transformer/moe/token_dispatcher.py",
            "megatron/core/transformer/moe/moe_layer.py",
        ),
        tests=(K + "test_moe_kernels.py", K + "test_component_nvtx.py"),
        kind="torch-op",
        notes="MoELayer replay through the allgather / alltoall dispatchers (EP=1, EP=2) and flex+DeepEP when available; "
        "virtual-expert routing metadata and probability gradients replay under stream contention. "
        "test_component_nvtx covers the opt-in component NVTX range on MoELayer.forward.",
    ),
    KernelEntry(
        name="moe_experts",
        sources=("megatron/core/transformer/moe/experts.py",),
        tests=(K + "test_moe_kernels.py",),
        kind="te-wrapper",
        notes="TEGroupedMLP / SequentialMLP on uneven expert loads including an empty expert.",
    ),
    KernelEntry(
        name="moe_fused_a2a",
        sources=("megatron/core/transformer/moe/fused_a2a.py",),
        tests=(K + "test_moe_kernels.py",),
        kind="external-lib",
        notes="DeepEP flex dispatcher cell (skipped without deep_ep / >=2 GPUs). HybridEP and NCCL-EP backends are not yet "
        "replayed bit-exactly here.",
    ),
    KernelEntry(
        name="moe_shared_experts",
        sources=("megatron/core/transformer/moe/shared_experts.py",),
        kind="te-wrapper",
        exempt_reason="Composes TE linears and the registered activation fusions; no kernel of its own.",
    ),
    KernelEntry(
        name="moe_paged_stash",
        sources=("megatron/core/transformer/moe/ops/paged_stash.py",),
        tests=("tests/unit_tests/transformer/moe/test_paged_stashing.py",),
        kind="triton",
        notes="Activation page copy kernels (no arithmetic); functional round-trip coverage.",
    ),
    KernelEntry(
        name="moe_batch_invariant_unpermute",
        sources=("megatron/core/transformer/moe/batch_invariant.py",),
        tests=("tests/unit_tests/transformer/moe/test_moe_batch_invariant.py",),
        kind="torch-op",
    ),
    KernelEntry(
        name="inference_routing_mask_kernel",
        sources=("megatron/core/transformer/moe/inference_routing_mask_kernel.py",),
        tests=(K + "test_inference_kernels.py",),
        kind="triton",
        training_path=False,
    ),
    # ---------------------------------------------------------------- Triton config selection
    KernelEntry(
        name="triton_autotune_policy",
        sources=(
            "megatron/core/tuning/interception.py",
            "megatron/core/tuning/policy.py",
            "megatron/core/tuning/selection.py",
            "megatron/core/tuning/table.py",
        ),
        tests=(K + "test_autotune_kernels.py", K + "test_ssm_kernels.py"),
        kind="dispatch",
        notes="Bit-exact reduction replay through the Autotuner adapter using min-cost and "
        "JSON-table choices; every candidate of each config-invariant kernel must give "
        "bit-identical outputs; SSM replay runs the real SSM autotuners through runtime "
        "pinning, with autotune caching on and off.",
    ),
    # ---------------------------------------------------------------- SSM
    KernelEntry(
        name="ssm_causal_conv1d",
        sources=("megatron/core/ssm/causal_conv1d.py",),
        tests=(C + "test_ssm_conv1d.py",),
        kind="external-lib",
        notes="Dao-AILab causal_conv1d; channel-last backward reduces dweight/dbias with "
        "atomicAdd unless CAUSAL_CONV1D_DETERMINISTIC (>=1.6.0) picks the workspace path.",
    ),
    KernelEntry(
        name="ssm_mamba2_varlen_kernels",
        sources=(
            "megatron/core/ssm/ops/mamba2/ssd_combined.py",
            "megatron/core/ssm/ops/mamba2/ssd_bmm.py",
            "megatron/core/ssm/ops/mamba2/ssd_chunk_scan.py",
            "megatron/core/ssm/ops/mamba2/ssd_chunk_state.py",
            "megatron/core/ssm/ops/mamba2/ssd_state_passing.py",
            "megatron/core/ssm/ops/mamba2/mamba_ssm.py",
        ),
        tests=(K + "test_ssm_kernels.py",),
        kind="triton",
        notes="mamba_chunk_scan_combined_varlen and selective_state_update under the pinned autotune / ordered workspace.",
    ),
    KernelEntry(
        name="ssm_mamba2_batch_invariant_decode",
        sources=("megatron/core/ssm/ops/mamba2/batch_invariant_decode.py",),
        tests=("tests/unit_tests/ssm/ops/mamba2/test_batch_invariant_decode.py",),
        kind="triton",
        training_path=False,
    ),
    KernelEntry(
        name="ssm_common_kernels",
        sources=(
            "megatron/core/ssm/ops/common/causal_conv1d_triton.py",
            "megatron/core/ssm/ops/common/causal_conv1d_varlen.py",
            "megatron/core/ssm/ops/common/intermediate_extraction.py",
            "megatron/core/ssm/ops/common/determinism.py",
        ),
        tests=(K + "test_ssm_kernels.py",),
        kind="triton",
        notes="determinism.py provides ordered workspaces and re-exports the shared tuning "
        "policy; SSM replay checks that runtime pinning covers the module-level autotuners, "
        "with Triton's autotune cache enabled and disabled.",
    ),
    KernelEntry(
        name="ssm_gdp_kernels",
        sources=(
            "megatron/core/ssm/ops/gdp/chunk.py",
            "megatron/core/ssm/ops/gdp/chunk_h.py",
            "megatron/core/ssm/ops/gdp/chunk_o.py",
            "megatron/core/ssm/ops/gdp/common.py",
            "megatron/core/ssm/ops/gdp/cumsum.py",
            "megatron/core/ssm/ops/gdp/decode_prepare.py",
            "megatron/core/ssm/ops/gdp/fused_recurrent.py",
            "megatron/core/ssm/ops/gdp/metadata.py",
            "megatron/core/ssm/ops/gdp/scaled_dot_kkt.py",
            "megatron/core/ssm/ops/gdp/solve_tril.py",
            "megatron/core/ssm/ops/gdp/wy_fast.py",
            "megatron/core/ssm/context_parallel/gdp.py",
        ),
        tests=(K + "test_ssm_kernels.py",),
        kind="triton",
        notes="Gated Delta Product varlen chunk scan (drives cumsum/l2norm/kkt/solve_tril/wy_fast/chunk_h/chunk_o), "
        "fused recurrent decode and decode-prepare kernels. The decode kernels are replayed both "
        "for one token per request and for a speculative step of several draft tokens, where the "
        "recurrence also writes per-draft-token state snapshots for rollback.",
    ),
    KernelEntry(
        name="gated_delta_net",
        sources=(
            "megatron/core/ssm/gated_delta_net/common.py",
            "megatron/core/ssm/gated_delta_net/gdn.py",
            "megatron/core/ssm/gated_delta_net/gdn2.py",
        ),
        tests=(K + "test_ssm_kernels.py", K + "test_gated_norm.py", C + "test_hybrid_model.py"),
        kind="torch.compile",
        notes="deterministic_mode selects torch_chunk_gated_delta_rule over FLA (recorded non-deterministic). "
        "Dynamic-inference decode runs the Megatron forks causal_conv1d_update and "
        "fused_recurrent_gated_delta_rule_update (in-kernel gate), both replayed in "
        "test_ssm_kernels.py.",
    ),
    KernelEntry(
        name="gdn_pre_gated_delta_rule_fusion",
        sources=("megatron/core/fusions/fused_pre_gated_delta_rule.py",),
        kind="triton",
        exempt_reason="Pre-GDR fusion is explicitly rejected with deterministic_mode=True. "
        "Its backward uses atomic parameter-gradient reductions and timing-based autotuning; "
        "numerical parity and the rejection guard are covered by the GDN fusion unit tests.",
    ),
    KernelEntry(
        name="gdn_gated_output_norm_fusion",
        sources=("megatron/core/fusions/fused_gated_norm.py",),
        tests=(K + "test_gated_norm.py",),
        kind="triton",
        notes="GatedDeltaNet._apply_gated_norm dispatches fused RMSNorm/SiLU forward/backward "
        "with fixed launch configurations and ordered weight-gradient reduction; first-order replay.",
    ),
    KernelEntry(
        name="ssm_triton_cache_manager",
        sources=("megatron/core/ssm/triton_cache_manager.py",),
        kind="triton",
        exempt_reason="Triton compile-cache manager; no kernel.",
    ),
    # ---------------------------------------------------------------- optimizer / distributed
    KernelEntry(
        name="optimizer_kernels",
        sources=(
            "megatron/core/optimizer/clip_grads.py",
            "megatron/core/optimizer/__init__.py",
            "megatron/core/optimizer/optimizer.py",
            "megatron/training/utils/common_utils.py",
        ),
        tests=(
            K + "test_optimizer_kernels.py",
            K + "test_te_wrappers.py",
            "tests/unit_tests/optimizer/test_grad_norm_gtp_invariance.py",
            "tests/unit_tests/test_muon_fp8_param_gather.py",
            "tests/unit_tests/test_fp8_param.py",
            "tests/unit_tests/optimizer/test_muon_step_order_clip_fold.py",
        ),
        kind="external-lib",
        notes="multi_tensor l2norm / scale (TE, apex or local fallback) and fused Adam; "
        "optimizer.py (gradient unscaling) and training/utils/common_utils.py (param / grad norm "
        "logging) launch the same multi_tensor kernels through multi_tensor_applier. The clip "
        "computes its coefficient inline; clip_grads.clip_coefficient repeats those operations "
        "for MCORE_MUON_CLIP_FOLD (muon_clip_fold_and_step_order), which ChainedOptimizer.step "
        "and MegatronOptimizer.clip_grad_norm call for the main gradients.",
    ),
    KernelEntry(
        name="tensor_metric_l2",
        sources=("megatron/training/tensor_metrics/definitions.py",),
        tests=(K + "test_optimizer_kernels.py",),
        kind="dispatch",
        notes="L2NormMetric dispatches TE multi_tensor_l2norm with per-tensor output enabled, "
        "then squares each norm. Replayed for FP16, BF16 and FP32 batches under side-stream "
        "contention, with the per-tensor fallback forbidden so the fused path is exercised.",
    ),
    KernelEntry(
        name="ddp_grad_buffer_reductions",
        sources=("megatron/core/distributed/param_and_grad_buffer.py",),
        tests=(
            C + "test_gpt_model.py",
            "tests/unit_tests/distributed/test_param_storage_copyback.py",
            "tests/unit_tests/rl/test_rl_utils.py",
            "tests/unit_tests/test_muon_fp8_param_gather.py",
        ),
        kind="external-lib",
        notes="NCCL reduce-scatter / all-gather; covered by the FSDP/DP cells of the model-level suite. "
        "Relocated parameter storage is checked exactly after all-gather and CUDA graph replay; "
        "the RL test checks exact classic-DDP reduce-scatter after gradient-buffer restoration. "
        "Muon tests compare FP8 gather transport bitwise across layout and overlap modes.",
    ),
    KernelEntry(
        name="nccl_allocator",
        sources=("megatron/core/nccl_allocator.py",),
        kind="cuda-ext",
        exempt_reason="Pluggable allocator (ncclMemAlloc); allocation only, no compute kernel.",
    ),
    KernelEntry(
        name="vmm_symm_allocator",
        sources=("megatron/core/allocator/vmm_symm_allocator.py",),
        kind="cuda-ext",
        exempt_reason="Pluggable allocator (CUDA VMM driver calls); allocation only, no "
        "compute kernel.",
    ),
    # ---------------------------------------------------------------- inference (single GPU)
    KernelEntry(
        name="inference_kv_cache_tensor_ops",
        sources=(
            "megatron/core/inference/contexts/attention_context/triton/tensor_ops.py",
            "megatron/core/inference/contexts/fused_kv_append_kernel.py",
        ),
        tests=(K + "test_inference_kernels.py",),
        kind="triton",
        training_path=False,
    ),
    KernelEntry(
        name="inference_moe_kernels",
        sources=(
            "megatron/core/inference/moe/activations.py",
            "megatron/core/inference/moe/batch_invariant.py",
            "megatron/core/inference/moe/permute.py",
            "megatron/core/inference/moe/vllm_fused_moe.py",
            "megatron/core/inference/moe/fused_moe.py",
            "megatron/core/inference/quantization/mxfp8_quantize.py",
        ),
        tests=(K + "test_inference_kernels.py",),
        kind="triton",
        training_path=False,
        notes="Batch-invariant paths replay bit-exactly; the atomic default unpermute is the negative control. "
        "ordered_reduce_scatter_v (multi-rank) is not replayed here.",
    ),
    KernelEntry(
        name="batch_invariant_kernels",
        sources=("megatron/core/transformer/custom_layers/batch_invariant_kernels.py",),
        tests=(
            K + "test_inference_kernels.py",
            K + "test_te_wrappers.py",
            "tests/unit_tests/transformer/test_te_layers_batch_invariant.py",
        ),
        kind="triton",
    ),
    KernelEntry(
        name="mtp_speculative_decoding_kernels",
        sources=("megatron/core/inference/text_generation_controllers/mtp_utils_triton.py",),
        tests=("tests/unit_tests/inference/text_generation_controllers/test_mtp_utils.py",),
        kind="triton",
        training_path=False,
        notes="Integer bookkeeping and state copies checked for exact equality against the torch reference.",
    ),
    KernelEntry(
        name="inference_integer_bookkeeping",
        sources=(
            "megatron/core/inference/contexts/dynamic_context.py",
            "megatron/core/inference/contexts/kv_block_allocator.py",
            "megatron/core/context_parallel/layout.py",
        ),
        kind="torch-op",
        exempt_reason="bincount / scatter_add_ / index_add_ on integer counts: exact regardless of order.",
    ),
    KernelEntry(
        name="inference_nvls_symmetric_memory_collectives",
        sources=(
            "megatron/core/inference/communication/torch_symm_triton/barrier.py",
            "megatron/core/inference/communication/torch_symm_triton/collectives.py",
            "megatron/core/inference/communication/torch_symm_triton/fused_collectives.py",
            "megatron/core/inference/communication/torch_symm_triton/kernel_config.py",
            "megatron/core/inference/communication/torch_symm_triton/multimem_asm.py",
            "megatron/core/inference/communication/torch_symm_triton/utils.py",
            "megatron/core/inference/communication/torch_symm_triton/variable_collectives.py",
            "megatron/core/inference/moe/metadata.py",
            "megatron/core/inference/symmetric_memory.py",
        ),
        kind="triton",
        training_path=False,
        exempt_reason="Multi-rank NVLS multimem collectives over torch symmetric memory; the in-switch reduction "
        "order is hardware defined and needs an NVLink peer group. Batch-invariant mode routes around them.",
    ),
    KernelEntry(
        name="unified_memory_allocator",
        sources=("megatron/core/inference/unified_memory.py",),
        kind="cuda-ext",
        training_path=False,
        exempt_reason="cudaMallocManaged pluggable allocator; no compute kernel.",
    ),
    KernelEntry(
        name="nvshmem_chunked_copy",
        sources=("megatron/core/resharding/nvshmem_copy_service/kernels/chunked_kernel.cu",),
        kind="cuda-ext",
        training_path=False,
        exempt_reason="Byte copy for refit; needs NVSHMEM and a multi-GPU RL environment.",
    ),
    # ---------------------------------------------------------------- external-library dispatch sites
    # Modules that choose between / call external GPU kernels. Covered by the replay tests of
    # the kernels they call (and by module-level tests where they exist); ``notes`` say which.
    KernelEntry(
        name="ssm_mamba_mixer",
        sources=("megatron/core/ssm/mamba_mixer.py",),
        tests=(
            C + "test_ssm_conv1d.py",
            K + "test_ssm_kernels.py",
            "tests/unit_tests/inference/engines/test_batch_invariant_mamba_prefix_caching.py",
        ),
        kind="dispatch",
        notes="Selects the pip causal_conv1d / mamba_ssm kernels (causal_conv1d_fn, "
        "mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined, causal_conv1d_update_cuda) or "
        "the Megatron forks (ops/common, ops/mamba2: varlen scan, causal_conv1d_update, "
        "selective_state_update). Module-level replay: test_ssm_conv1d.py::TestMambaMixerDeterminism; "
        "kernels replayed piecewise in test_ssm_kernels.py.",
    ),
    KernelEntry(
        name="ssm_gated_delta_product",
        sources=("megatron/core/ssm/gated_delta_product.py",),
        tests=(
            K + "test_ssm_kernels.py",
            "tests/unit_tests/test_muon_mxfp8_param_gather.py",
            "tests/unit_tests/test_muon_blockwise_fp8_param_gather.py",
        ),
        kind="dispatch",
        notes="Dispatches FLA chunk_gated_delta_product / l2_norm, the CuTeDSL gdp_attn kernel "
        "(gdp_cutedsl_kernel; not in the CI container, uncovered), causal_conv1d and the Megatron "
        "GDP forks (chunk_gated_delta_product_varlen, fused_recurrent_gated_delta_rule_update), all "
        "replayed in test_ssm_kernels.py. ssm_decode also drives the speculative-decoding path, "
        "where causal_conv1d_update and the fused recurrence take several draft tokens per step and "
        "fill the conv / SSM rollback snapshot buffers; both are replayed there with the snapshots "
        "as outputs. GDP/MoE gather parity tests also exercise publication of directly read "
        "convolution weights. No module-level replay yet (HYBRID_CONFIGS has no GDP cell).",
    ),
    KernelEntry(
        name="rope_dispatch",
        sources=("megatron/core/models/common/embeddings/rope_utils.py",),
        tests=(K + "test_te_wrappers.py",),
        kind="dispatch",
        notes="apply_rotary_pos_emb selects TE fused RoPE (replayed in test_te_wrappers.py), "
        "flash-attn apply_rotary_emb (not in the CI container) or the unfused torch path.",
    ),
    KernelEntry(
        name="mla_rope_dispatch",
        sources=(
            "megatron/core/transformer/multi_latent_attention.py",
            "megatron/core/transformer/experimental_attention_variant/absorbed_mla.py",
        ),
        tests=(
            K + "test_fused_triton_kernels.py",
            K + "test_te_wrappers.py",
            "tests/unit_tests/transformer/test_multi_latent_attention.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_absorbed_mla.py",
        ),
        kind="dispatch",
        notes="Calls the Triton MLA YaRN RoPE kernels (fused_apply_mla_rope_for_q / _kv, replayed in "
        "test_fused_triton_kernels.py), TE fused RoPE and TE's fused MLA key/value RoPE + MXFP8 "
        "quantization (fused_mla_kv_rope_mxfp8, use_fused_mla_kv_rope_quant), both replayed in "
        "test_te_wrappers.py. The TE FusedMLAQUpProj GEMM path and mxfp8_quantize_only are not "
        "replayed. Owning-layer QKV layout metadata is covered in the MLA module tests.",
    ),
    KernelEntry(
        name="dsa_indexer_weights_projection",
        sources=("megatron/core/transformer/experimental_attention_variant/dsa.py",),
        tests=(K + "test_te_wrappers.py",),
        kind="dispatch",
        notes="Dispatches the non-quantized FP32 indexer projection to TE general_gemm when "
        "supported or FP32 torch.mm otherwise; the replay covers both forward routes and the "
        "custom-autograd dgrad and wgrad GEMMs.",
    ),
    KernelEntry(
        name="fp8_fp4_master_weight_casts",
        sources=(
            "megatron/core/fp8_utils.py",
            "megatron/core/fp4_utils.py",
            "megatron/core/optimizer/optimizer.py",
            "megatron/core/distributed/fsdp/src/megatron_fsdp/mixed_precision.py",
        ),
        tests=(
            C + "test_fp8_determinism.py",
            K + "test_optimizer_kernels.py",
            K + "test_te_wrappers.py",
            "tests/unit_tests/test_fp8_param.py",
            "tests/unit_tests/test_muon_fp8_param_gather.py",
            "tests/unit_tests/models/test_v41_engram.py",
            "tests/unit_tests/test_muon_step_order_clip_fold_e2e.py",
        ),
        kind="dispatch",
        notes="TE cast_master_weights_to_fp8 / cast_to_fp8 (covered at model level by "
        "test_fp8_determinism.py), NVFP4 quantize_master_weights (needs TE>=2.7 + Blackwell, "
        "uncovered) and the apex multi_tensor_scale used by Megatron-FSDP mixed precision "
        "(kernel replayed in test_optimizer_kernels.py). Native FP8 gather and checkpoint tests "
        "check exact quantized storage, optimizer state and resumed training trajectories. "
        "Rowwise MXFP8 chunking is compared byte-for-byte with TE and replayed for FP32 "
        "master and gathered-BF16 copy-back; a full Engram shard covers initialization and load.",
    ),
    KernelEntry(
        name="inference_mxfp8_quantization",
        sources=(
            "megatron/core/inference/quantization/mxfp8_tensor.py",
            "megatron/core/inference/quantization/utils.py",
            "megatron/core/inference/moe/flashinfer_mxfp8.py",
        ),
        tests=(K + "test_inference_kernels.py",),
        kind="dispatch",
        training_path=False,
        notes="MXFP8Tensor dispatches the Megatron quantize kernel (replayed: "
        "test_mxfp8_quantize_replays) or FlashInfer mxfp8_quantize / mm_mxfp8 / fused MoE, which need "
        "flashinfer on Blackwell and are not replayed in CI.",
    ),
    KernelEntry(
        name="inference_request_seed_sampling",
        sources=(
            "megatron/core/inference/sampling/torch_sampling.py",
            "megatron/core/inference/sampling/request_seed_noise.py",
        ),
        tests=(K + "test_request_seed_sampling.py",),
        kind="triton",
        training_path=False,
        notes="Request-local Philox exponential draws replay across batch layouts and "
        "scalar/batched launches, including under side-stream contention.",
    ),
    KernelEntry(
        name="inference_flashinfer_sampling",
        sources=("megatron/core/inference/sampling/flashinfer_sampling.py",),
        kind="dispatch",
        training_path=False,
        exempt_reason="FlashInfer top-k / top-p sampling kernels driven by an explicit torch.Generator "
        "with deterministic=True; a seed-restore replay test needs flashinfer in the unit-test "
        "container and is tracked as a follow-up.",
    ),
    KernelEntry(
        name="inference_tp_layers",
        sources=("megatron/core/tensor_parallel/inference_layers.py",),
        kind="dispatch",
        training_path=False,
        exempt_reason="Inference-only TP layers composing tex.rmsnorm_fwd (the TE norm kernel is "
        "replayed in test_te_wrappers.py), FlashInfer MXFP8 GEMM (Blackwell only) and TE "
        "gather / reduce-scatter collectives.",
    ),
    KernelEntry(
        name="te_tp_collectives",
        sources=("megatron/core/tensor_parallel/generalized_tensor_parallelism.py",),
        kind="dispatch",
        exempt_reason="TE gather_along_first_dim / reduce_scatter_along_first_dim of weights and "
        "wgrads in generalized tensor parallelism; multi-rank NCCL collectives pinned by "
        "NCCL_ALGO=Ring under --deterministic-mode, not exercised by the determinism model tests.",
    ),
    KernelEntry(
        name="te_thd_partitioned_indices",
        sources=(
            "megatron/core/datasets/data_schedule.py",
            "megatron/core/ssm/mamba_context_parallel.py",
            "megatron/core/utils.py",
            "megatron/core/models/mimo/partition/utils.py",
            "megatron/core/models/multimodal/llava_model.py",
            "megatron/rl/rl_utils.py",
        ),
        kind="dispatch",
        exempt_reason="tex.thd_get_partitioned_indices computes integer sequence partitions for THD "
        "context parallelism; exact regardless of execution order.",
    ),
    KernelEntry(
        name="cuda_graph_capture",
        sources=("megatron/core/transformer/cuda_graphs.py",),
        kind="dispatch",
        exempt_reason="TE make_graphed_callables captures and replays kernels that are registered on "
        "their own; the capture order is fixed by the callable list and adds no numerics.",
    ),
    KernelEntry(
        name="muon_newton_schulz_dispatch",
        sources=("megatron/core/optimizer/layer_sharded_muon.py",),
        tests=(
            "tests/unit_tests/optimizer/test_layer_sharded_muon.py",
            "tests/unit_tests/optimizer/test_layer_sharded_e2e_parity.py",
            "tests/unit_tests/test_emerging_optimizers.py",
        ),
        kind="dispatch",
        notes="LayerShardedMuon._run_ns calls emerging-optimizers newton_schulz on the assembled "
        "full matrices; use_syrk selects its Triton SYRK kernels (tsyrk_ex, and batched_tsyrk_ex "
        "for 3-D chunks when ns_batch_size > 1, emerging-optimizers >= 0.5.0a0), otherwise the "
        "GEMM / baddbmm path. The kernels live outside this repository. Bitwise coverage: "
        "test_layer_sharded_muon.py (test_step_matches_duplicated_mode, "
        "test_batched_matches_unbatched, test_concurrent_groups_match_serial_bitwise, "
        "test_exchange_plan_cache_bitwise_and_reused) and the e2e parity module against "
        "TensorParallelMuon duplicated mode. The CI container's emerging-optimizers runs the "
        "GEMM path; the SYRK paths are exercised only where the stack supports them.",
    ),
    KernelEntry(
        name="emerging_optimizer_update_dispatch",
        sources=("megatron/core/optimizer/emerging_optimizers.py",),
        tests=(
            K + "test_optimizer_kernels.py",
            K + "test_sinkhorn_fused.py",
            "tests/unit_tests/optimizer/test_sinkhorn_fused.py",
            K + "test_muon_fused_elementwise.py",
            "tests/unit_tests/optimizer/test_muon_fused_elementwise.py",
            K + "test_muon_syrk_configs.py",
            "tests/unit_tests/optimizer/test_muon_syrk_configs.py",
            "tests/unit_tests/optimizer/test_muon_step_order_clip_fold.py",
            "tests/unit_tests/test_muon_step_order_clip_fold_e2e.py",
        ),
        kind="dispatch",
        notes="With MCORE_MUON_STEP_REORDER, TensorParallelMuon's fused step updates the matrices "
        "in another order, GPU-heavy and host-heavy ones interleaved by estimated GPU time "
        "(muon_step_order); with MCORE_MUON_CLIP_FOLD it takes the "
        "clip coefficient per matrix into the momentum pass, or applies TE's clip multiply right "
        "before EO's step (muon_clip_fold); optimizer/test_muon_step_order_clip_fold.py and "
        "test_muon_step_order_clip_fold_e2e.py check both bit for bit against today's step. "
        "With use_syrk and MCORE_MUON_SYRK_FIXED_CONFIGS, TensorParallelMuon.__init__ "
        "installs the fixed SYRK launch configurations (muon_syrk_fixed_configs). "
        "TensorParallelMuon dispatches batched Newton-Schulz for complete query heads "
        "and single shared key heads. Replays cover FP32 and BF16 NS with spectral and "
        "actual per-head RMS scaling, including zero updates, under GEMM contention; "
        "V4.1 layout construction and update/resume parity are covered in test_csa2.py. "
        "Sinkhorn EMA/Nesterov and row/column L2 reductions replay embedding-shaped updates "
        "with zero and near-zero rows under contention, through EO's step and, with "
        "MCORE_SINKHORN_FUSED, through Sinkhorn.step's dispatch to the fused kernels "
        "(sinkhorn_fused); optimizer/test_sinkhorn_fused.py checks which parameters dispatch "
        "and that the others run EO's step in their original order. With "
        "MCORE_MUON_FUSED_ELEMENTWISE, TensorParallelMuon.step dispatches RMS-scaled unsharded "
        "matrices (and uniform per-head QKV splits) to muon_fused around the same EO "
        "Newton-Schulz steps; optimizer/test_muon_fused_elementwise.py checks bit-identity "
        "with EO's step, the dispatch and the order of the others.",
    ),
    KernelEntry(
        name="muon_syrk_fixed_configs",
        sources=("megatron/core/optimizer/muon_syrk_configs.py",),
        tests=(
            K + "test_muon_syrk_configs.py",
            "tests/unit_tests/optimizer/test_muon_syrk_configs.py",
        ),
        kind="dispatch",
        notes="Opt-in (MCORE_MUON_SYRK_FIXED_CONFIGS=1) launch configuration of Emerging-"
        "Optimizers' Triton SYRK kernels (syrk_kernel_bf16, batched_syrk_kernel_bf16; the "
        "kernels live outside this repository) per tuning key from a per-architecture table "
        "instead of the per-shape autotune: the autotuner holds a one-entry candidate list for "
        "the call. The kernels compute each output element once in a fixed K order (no atomics, "
        "no split-K), so a fixed configuration replays bit for bit: "
        "determinism/kernels/test_muon_syrk_configs.py replays the proxy's heaviest keys (2-D "
        "and batched, X X^T and A A^T, transposed input, N >= 5000 tiles) and two Muon steps "
        "under contention; optimizer/test_muon_syrk_configs.py checks bit-identity with the "
        "autotuned kernel that picked the same configuration, the same bits from other pruned "
        "candidates of proxy keys (so the switch matches an autotune that picks another one), "
        "the fallback to the autotune, the table's entries against the kernels' pruned "
        "candidates, and whole TensorParallelMuon steps with the fused elementwise path on and "
        "off. MCORE_MUON_SYRK_BY_SHAPE (use_syrk_for) only chooses between those SYRK steps "
        "and the cuBLAS steps per Newton-Schulz input shape, and keeps SYRK for the listed "
        "inputs whose cuBLAS steps round differently (KEEP_SYRK_SHAPES); the test checks each "
        "choice bit for bit against use_syrk off and on.",
    ),
    KernelEntry(
        name="muon_fused_elementwise",
        sources=("megatron/core/optimizer/muon_fused.py",),
        tests=(
            K + "test_muon_fused_elementwise.py",
            "tests/unit_tests/optimizer/test_muon_fused_elementwise.py",
            "tests/unit_tests/test_muon_fused_elementwise_e2e.py",
            "tests/unit_tests/optimizer/test_muon_syrk_configs.py",
            "tests/unit_tests/optimizer/test_muon_step_order_clip_fold.py",
            "tests/unit_tests/test_muon_step_order_clip_fold_e2e.py",
        ),
        kind="triton",
        notes="With a clip coefficient (MCORE_MUON_CLIP_FOLD) the momentum pass multiplies the "
        "gradient by it in registers with inline PTX mul.rn.ftz.f32 (TE's fast-math FMUL.FTZ) "
        "before both lerps: determinism/kernels/test_muon_fused_elementwise.py replays it under "
        "contention, optimizer/test_muon_step_order_clip_fold.py checks it bit for bit against TE's "
        "clip kernel over every FP32 pattern around the subnormal boundary. "
        "Its Newton-Schulz plan keeps the inputs that MCORE_MUON_SYRK_BY_SHAPE routes on "
        "the cuBLAS steps (optimizer/test_muon_syrk_configs.py: bit-identical to use_syrk off for "
        "those, to SYRK for the others). "
        "Opt-in (MCORE_MUON_FUSED_ELEMENTWISE=1) elementwise passes of the Muon step with "
        "RMS scaling: momentum/Nesterov, prenormalization with the BF16 cast, absmax, squares and "
        "the (transposing) update with weight decay, flat or register-tiled, one program per "
        "block, no reductions except the absmax's per-program maxima combined by integer atomic "
        "max of non-negative FP32 bit patterns (exact in any order); the norm and mean "
        "reductions and the Newton-Schulz GEMMs stay the reference's PyTorch / EO calls. "
        "Replayed bit-exactly under contention for the proxy's expert fc1 and transposed fc2 "
        "shapes and a 64-head batch, and the absmax with ties and NaN; "
        "optimizer/test_muon_fused_elementwise.py checks every pass against the PyTorch ops it "
        "replaces and whole steps bit-identical to EO's, and test_muon_fused_elementwise_e2e.py "
        "whole model trajectories (Muon + Adam, LayerWise, MXFP8 primary weights) on and off.",
    ),
    KernelEntry(
        name="muon_clip_fold_and_step_order",
        sources=(
            "megatron/core/optimizer/muon_clip_fold.py",
            "megatron/core/optimizer/muon_step_order.py",
        ),
        tests=(
            K + "test_muon_fused_elementwise.py",
            "tests/unit_tests/optimizer/test_muon_step_order_clip_fold.py",
            "tests/unit_tests/test_muon_step_order_clip_fold_e2e.py",
        ),
        kind="dispatch",
        notes="Opt-in MCORE_MUON_CLIP_FOLD: the gradient clip hands its device coefficient to "
        "TensorParallelMuon's fused step instead of TE's multi_tensor_scale_tensor pass over the "
        "Muon gradients (the momentum kernel multiplies with FMUL.FTZ; matrices on EO's step get "
        "TE's kernel on their gradient right before it; all other gradients keep TE's multiply in "
        "the clip). Opt-in MCORE_MUON_STEP_REORDER: the fused step's update order (GPU-heavy and "
        "host-heavy matrices interleaved; no kernel of its own). Replayed under contention in "
        "determinism/kernels/test_muon_fused_elementwise.py; the optimizer and model tests check "
        "parameters, momenta, Sinkhorn and Adam states and MXFP8 weights bit for bit against "
        "today's clip and order (clip active and clamped to 1 with subnormal gradients, fallback "
        "matrices, nested chains, LayerWise on four ranks).",
    ),
    KernelEntry(
        name="sinkhorn_fused_step",
        sources=("megatron/core/optimizer/sinkhorn_fused.py",),
        tests=(K + "test_sinkhorn_fused.py", "tests/unit_tests/optimizer/test_sinkhorn_fused.py"),
        kind="triton",
        notes="Opt-in (MCORE_SINKHORN_FUSED=1) Sinkhorn optimizer step: a momentum/row-norm "
        "pass and K + 1 sweeps over contiguous row chunks, one program per chunk, each "
        "writing its own row-norm or column partial sums (no atomics), which a multi-level "
        "kernel cascade adds in a fixed order, then a one-program column-factor update whose "
        "power-of-two rebalancing of the factors comes from a fixed-order sum of the column "
        "sums; launch configurations depend on the shapes only (pipeline stages on shared "
        "memory, which does not change the arithmetic). Replayed bit-exactly under contention "
        "for a padded 64K x 256 shard and a 2048 x 5120 matrix; optimizer/test_sinkhorn_fused.py "
        "checks bit-identical momentum and updates within a few ulps of EO's step, row-sharded "
        "groups of 2 and 4 ranks, tall matrices with up to 25 normalization steps and "
        "degenerate inputs.",
    ),
    # ---------------------------------------------------------------- Compressed sparse attention teacher LSE
    KernelEntry(
        name="csa2_cp_projection_compaction",
        sources=("megatron/core/ops/attention/csa/compressor_projection.py",),
        tests=(
            K + "test_csa_packed_kernels.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2_copy_nodes.py",
        ),
        kind="triton",
        notes="Compiled narrow CP projection gather and unique-source inverse gather. "
        "Bit-exact forward/backward replay and live-map graph replay cover r1/r2; CPU "
        "compressor tests check hidden-storage ownership, NaN padding and wgrad accumulation. "
        "cp_projection_maps(inplace=True) (MCORE_CSA2_COPY_KERNELS) masks its two new index "
        "tensors in place; test_csa2_copy_nodes compares the maps with the default bit for bit.",
    ),
    KernelEntry(
        name="csa2_cudnn_r2_pool",
        sources=("megatron/core/ops/attention/csa/cudnn_pooling.py",),
        tests=(
            K + "test_fused_triton_kernels.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2_copy_nodes.py",
        ),
        kind="dispatch",
        notes="cuDNN ratio-2 forward/dKV/dGate replay with unused dAPE; native fallback under "
        "strict determinism. BF16 padding and warmed CUDA Graph gradients are checked separately. "
        "With mask_rows (MCORE_CSA2_FUSED_GROUP_MASKS passes the csa_padding_rows MaskRows "
        "kernel) the input and output group masks give the masked_fill path's bits, forward and "
        "backward, in test_csa2_copy_nodes.",
    ),
    KernelEntry(
        name="csa2_shared_attention",
        sources=(
            "megatron/core/ops/attention/csa/indexer_quantization.py",
            "megatron/core/transformer/experimental_attention_variant/csa2.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/csa2_candidates.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/csa2_indexer.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/csa2_teacher_lse.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/csa2_context_parallel.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/thd_utils.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/"
            "csa2_shared_layouts.py",
        ),
        tests=(
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2_early_compressor.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2.py",
            "tests/unit_tests/transformer/experimental_attention_variant/"
            "test_csa2_reindex_chunk_rows.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2_copy_nodes.py",
            "tests/unit_tests/transformer/experimental_attention_variant/"
            "test_csa2_kv_gather_overlap.py",
            K + "test_component_nvtx.py",
            K + "test_csa_packed_kernels.py",
            "tests/unit_tests/transformer/experimental_attention_variant/"
            "test_csa2_shared_cp_layout.py",
        ),
        kind="triton",
        notes="CPU owner-gradient and packed-capacity contracts, plus window/sink teacher GPU parity "
        "and bit-exact replay. The opt-in MCORE_CSA2_REUSE_INDICES (each index source's compact "
        "attention indices, backward lengths and padding-row list built once and shared by its "
        "consumers; one THD padding-row list per forward) and MCORE_CSA2_SHARED_KV (one "
        "[local; global] KV buffer per KV source instead of a concatenation per attention call) "
        "launch no new kernel; test_csa2 runs Full/Reindex/SWA/Reuse stacks with the real "
        "kernels (CP 1 and 2, and captured in one CUDA graph) with each switch on and off "
        "and checks that every FlashMLA forward and cuDNN backward receives bit-identical inputs "
        "and, in cuDNN's deterministic mode, that outputs, losses, selections and gradients are "
        "bit-identical, with fewer compactify and device-assert launches. "
        "Full FlashMLA attention and shared-K atomic gradients remain "
        "unqualified for deterministic mode; this draft rejects that mode. test_component_nvtx "
        "covers the opt-in component NVTX ranges on the compressor, indexer and attention paths; "
        "test_csa_packed_kernels checks that THD layouts are bit-identical with the opt-in device "
        "metadata checks on and off, and that in-place THD padding-row zeroing "
        "(MCORE_CSA2_SPARSE_PAD_ZERO) matches masked_fill bit for bit, forward and backward. "
        "It also checks that compact Top-K selects the same keys with and without empty-K "
        "padding segments (MCORE_CSA2_TOPK_PAD_SEGMENTS) and replays them bit-exactly, and that "
        "candidate-source selections do not depend on the score-chunk budget "
        "(MCORE_CSA2_CANDIDATE_CHUNK_MIB). MXFP8 compact Top-K and candidate-source selections "
        "with H32 indexer heads scored natively (MCORE_CSA2_MXFP8_NATIVE_H32) are bit-identical "
        "to those with the heads zero-padded to H64 and replay bit-exactly. The opt-in cuDNN "
        "sparse indexer loss (MCORE_CSA2_CUDNN_INDEXER_LOSS, off by default) accumulates dK "
        "with unordered FP32 adds and is not replay bit-exact; its slot-map Triton kernel "
        "replays bit-exactly in test_csa_packed_kernels, and test_csa2 bounds the objective "
        "against Triton. The opt-in MCORE_CSA2_FUSED_PAD_MASK runs the THD padding-row writes of "
        "csa2 and thd_utils with the csa_padding_rows kernels and skips the unread masked copies "
        "of x and qr in SWA and Reuse layers; test_csa2 compares the stacks with it off and on "
        "bit for bit. The opt-in MCORE_CSA2_REINDEX_CHUNK_ROWS (Reindex selection chunks of N "
        "query rows instead of 128) selects the same bits as the default chunks in "
        "test_csa2_reindex_chunk_rows: at the 64K CP16 proxy shape on the first and last CP ranks "
        "(chunks of 192 to 4096 rows, which run cuDNN's large-occupancy radix Top-K), on packed "
        "segments with ragged chunks, on rows whose candidates all tie, and through a "
        "Full/Reindex/Reuse stack; the larger chunks replay bit-exactly under contention and in a "
        "CUDA graph. The opt-in MCORE_CSA2_COPY_KERNELS (integer metadata masked in place on the "
        "new temporaries instead of through masked_fill's copy, backward lengths from one "
        "torch.where, the candidate source's chunk results written straight into its output rows, "
        "and the csa_device_copy kernel for the remaining device copies) and "
        "MCORE_CSA2_FUSED_GROUP_MASKS (the compressor's and indexer's own row masks with the "
        "csa_padding_rows MaskRows kernel) remove memcpy nodes without changing a value: "
        "test_csa2_copy_nodes compares the layouts, maps, indexer inputs, masks and candidate "
        "selections with the default bit for bit, and runs the CSA2 stacks with the measured "
        "config's switches (CP 1 and 2, eager and replayed from one CUDA graph, whose memcpy "
        "nodes it counts) and chained V4.1 TransformerLayers (CP 2) with the switches off and on: "
        "kernel inputs, outputs, losses, selections and gradients match bit for bit. The opt-in "
        "MCORE_CSA2_SHARED_CP_LAYOUT (csa2_shared_layouts: the compression layout, under CP the "
        "CP compression layout and the compressor's projection maps, built by the first KV source "
        "of each ratio and kept on the forward's CSA2State for the later ones) launches no new "
        "kernel: test_csa2_shared_cp_layout compares the shared layouts and maps with per-layer "
        "builds field by field (CP 1, 2 and 4, ratio 1 and 2, padded packings, "
        "MCORE_CSA2_COPY_KERNELS off and on), and runs the CSA2 stacks (CP 1 and 2, kernel inputs "
        "recorded) and chained V4.1 TransformerLayers with both ratios (CP 1, 2 and 4, main_grad, "
        "eager and replayed from one CUDA graph) with the measured switches and the copy-kernel "
        "switches (MCORE_CSA2_COPY_KERNELS, MCORE_CSA2_FUSED_GROUP_MASKS) off and on: outputs, "
        "losses, selections and gradients match bit for bit, and no cached tensor changes by the "
        "end of the backward. The opt-in MCORE_CSA2_DEFER_KV_GATHER_WAIT (a CP KV source joins its "
        "global-KV all-gather after its indexer) and MCORE_CSA2_EARLY_KV_REDUCE_SCATTER (that "
        "gather's reduce-scatter launched asynchronously before the indexer's projection backward; "
        "csa2_kv_gather) launch no new kernel: the same collectives carry the same tensors in the "
        "same order. test_csa2_kv_gather_overlap compares V4.1 attention stacks (CP 2 and 4, ratio "
        "1 and 2, MXFP8 and BF16, with the CP halo, measured CSA2, shared-KV, "
        "MCORE_CSA2_COPY_KERNELS and MCORE_CSA2_FUSED_GROUP_MASKS switches off and on, eagerly and "
        "replayed from one CUDA graph) and the CSA2 CP2 stack's kernel inputs with the default bit "
        "for bit, and checks where the join, the reduce-scatter launch and its wait now happen. "
        "The opt-in MCORE_CSA2_EARLY_COMPRESSOR (csa2_early_compressor: a CP KV source's "
        "compressor stage and shared-K gather launches run in the DSv4 QKV projection, before "
        "wq_b) launches no new kernel; test_csa2_early_compressor compares V4.1 attention stacks "
        "(CP 2 and 4, with the halo, shared-input-quantization, wq_a-dgrad, "
        "MCORE_CSA2_COPY_KERNELS and MCORE_CSA2_FUSED_GROUP_MASKS switches off and on, eagerly and "
        "replayed from one CUDA graph) with the default bit for bit.",
    ),
    KernelEntry(
        name="csa_device_copy",
        sources=("megatron/core/ops/attention/csa/device_copy.py",),
        tests=(
            K + "test_csa_device_copy.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2_copy_nodes.py",
        ),
        kind="triton",
        notes="Opt-in (MCORE_CSA2_COPY_KERNELS) copy of contiguous CUDA tensors as one Triton "
        "launch instead of a cudaMemcpyAsync (a memcpy node in captured graphs): CSA2's shared-KV "
        "buffer head and tail, the packed causal offsets and the layout's prefix snapshots. A "
        "pure copy of integer words (8, 4, 2 or 1 bytes); each output word is written by one "
        "program. test_csa_device_copy compares it with Tensor.copy_/clone bit for bit (NaN "
        "payloads, infinities, signed zeros; odd sizes and offsets into a buffer; fallbacks), "
        "checks the captured graph holds a kernel node instead of a memcpy node, and replays it "
        "under contention and from a CUDA graph; test_csa2_copy_nodes runs the CSA2 stacks with "
        "the switch off and on.",
    ),
    KernelEntry(
        name="csa_padding_rows",
        sources=("megatron/core/ops/attention/csa/padding_rows.py",),
        tests=(
            K + "test_csa_padding_rows.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2.py",
        ),
        kind="triton",
        notes="Opt-in (MCORE_CSA2_FUSED_PAD_MASK) THD padding-row kernels: the padding-row list "
        "(one program, a running cumsum over the flags), zeroing listed rows of up to three "
        "tensors, saving and restoring them, and the masked row copy (MaskRows) for x, qr and "
        "the CP boundary KV. Pure copies and stores of integer words, each output word written "
        "by one program (duplicate list entries write equal values). test_csa_padding_rows "
        "compares each kernel with the ATen path bit for bit (NaN, infinities and signed zeros "
        "in padding rows; lists with unused, duplicate or no entries, capacity overflow; 4-, 2- "
        "and 1-byte words; non-contiguous gradients) and replays them under contention and "
        "from a CUDA graph; test_csa_packed_kernels runs both attention Functions with them "
        "against masked_fill; test_csa2 runs the CSA2 stacks (CP 1 and 2, MCORE_CSA2_REUSE_"
        "INDICES and MCORE_CSA2_SHARED_KV off and on, captured in one CUDA graph) with the "
        "switch off and on: kernel inputs, outputs, losses, selections and gradients match bit "
        "for bit.",
    ),
    KernelEntry(
        name="csa_teacher_lse",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/csa_utils/csa_teacher_lse.py",
        ),
        tests=(K + "test_fused_triton_kernels.py",),
        kind="triton",
        notes="Fixed-order window/sink and compressed-key LSE reductions; teacher-only forward kernels.",
    ),
    KernelEntry(
        name="csa_packed_layout_and_loss",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/csa_utils/cp_utils.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/csa_indexer_loss_kernels.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/packed_sparse_attention.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/packed_layout.py",
        ),
        tests=(
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2.py",
            K + "test_csa_packed_kernels.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_packed_cp.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_cp_halo_async.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_qkv_glue.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa2_copy_nodes.py",
        ),
        kind="triton",
        notes="Tensor-based packed layout, index sanitation and compiled KL. "
        "FlashMLA/cuDNN attention backward remains unqualified for bit-exact replay; "
        "numerical CP parity is covered by test_dsv4_packed_cp.py. The opt-in device metadata "
        "checks (MCORE_CSA2_DEVICE_CHECKS) only validate; parity is in test_csa_packed_kernels, "
        "which also compares the packed attention autograd Function with in-place padding-row "
        "zeroing (MCORE_CSA2_SPARSE_PAD_ZERO) against masked_fill bit for bit. The shared-index "
        "path (SparseIndexMetadata) and the shared-KV Function (CSASharedKVSparseAttnFunc) of "
        "MCORE_CSA2_REUSE_INDICES / MCORE_CSA2_SHARED_KV are compared with the default Function "
        "bit for bit in test_csa2, with FP64 stand-in kernels on the CPU and through "
        "CSA2 stacks with the real kernels; it also checks that cuDNN compactify is idempotent. "
        "The asynchronous CP halo exchange of cp_utils (MCORE_DSV4_CP_HALO_ASYNC: the same "
        "SendRecvs, joined at the first reader) is compared with the blocking one bit for bit in "
        "test_dsv4_cp_halo_async, alone and through V4.1 attention stacks (CP2 and CP4, eager "
        "and in one captured CUDA graph). "
        "The CP RoPE positions shared per forward (MCORE_DSV4_CP_SHARED_ROPE_POSITIONS) and the "
        "halo received into the KV projection's buffer (MCORE_DSV4_CP_HALO_KV_BUFFER) are compared "
        "with the default path bit for bit in test_dsv4_qkv_glue (CP 1, 2 and 4, eager and in one "
        "CUDA graph). "
        "With MCORE_CSA2_FUSED_PAD_MASK, both attention Functions save, zero and restore the "
        "backward's padding rows with the csa_padding_rows kernels; test_csa_packed_kernels "
        "compares them with masked_fill bit for bit. With MCORE_CSA2_COPY_KERNELS the shared-KV "
        "Functions copy the local KV into the buffer's head with the csa_device_copy kernel and "
        "build the backward lengths with one torch.where; test_csa2_copy_nodes compares them and "
        "the CSA2 stacks with the default bit for bit.",
    ),
    KernelEntry(
        name="v41_engram_embedding",
        sources=(
            "megatron/core/models/engram/distributed_embedding.py",
            "megatron/core/models/deepseek_v41/engram.py",
            "megatron/core/ops/engram.py",
        ),
        tests=(
            "tests/unit_tests/models/test_v41_engram.py",
            "tests/unit_tests/models/test_v41_engram_hash.py",
            "tests/unit_tests/models/test_v41_engram_static.py",
            "tests/unit_tests/ops/test_engram.py",
            K + "test_te_wrappers.py",
            "tests/unit_tests/models/test_v41_engram_gate.py",
        ),
        kind="triton",
        notes="Prepared single-table symmetric lookup captures GPU dedup/count exchange and "
        "forward/backward with fixed buffers, local bounds validation, int32 single-table "
        "row IDs, direct LSA table reads, zero-copy registered GIN sources, alternating "
        "slot cursors, and sequential FP32 duplicate reduction (accumulate and overwrite). "
        "Replay changes hash IDs and parameter values, "
        "and compares BF16/MXFP8 outputs and FP32 main_grad bit-exactly against the eager "
        "NCCL runtime, including duplicate IDs, empty owners and zero tokens. "
        "Fixed-runtime graphs cover two tables with two ring slots each, cross-stream "
        "prefetch/deferred-gradient dependencies, shared owner scratch and per-table "
        "gradient sources, accumulation/reset, in-place table updates, and forward-only "
        "consume-on-demand replay. Storage invalidation is rejected after graph destruction. "
        "Named training/validation schedules alternate replay with different microbatch counts, "
        "shared slots and distinct hash sources; retained source storage is charged once. "
        "Engram.forward's opt-in fused gate dispatch (MCORE_ENGRAM_FUSED_GATE) is compared "
        "with its eager gate, including the TE projection tuple and MXFP8 row trimming, in "
        "test_v41_engram_gate.py. "
        "Sorted repeated-row gradients and real Gloo EP lookup parity, including "
        "uneven shards and FP8 values/scales transport. Blackwell tests compare fused "
        "gather/pack and reorder/columnwise quantization against native TE, and replay "
        "payloads, scale padding, NCCL/HybridEP lookup, projection gradients and master "
        "copy-back. HybridEP parity includes integer IDs, all BF16 bit patterns, MXFP8 "
        "bytes/scales, interleaved nonblocking chunks, hotspots, empty ranks, independent "
        "buffers and multiple live lookup plans through backward. CuTe/NCCL device "
        "transport replays striped LSA/GIN exchanges with bounded slot reuse under "
        "side-stream contention. Prepared fixed-buffer exchanges capture zero counts, "
        "then replay GPU-varying gapped routes and reverse transfers against a bit-exact "
        "NCCL oracle, covering empty ranks, hotspots, slot reuse, inactive-row guards and "
        "actual LSA-domain skip masks. They interleave eager launches and graph replays "
        "to check cumulative signal epochs. Prepared BF16/MXFP8 lookup graphs replay "
        "changing IDs and weights against NCCL with one/four gradient rounds, shared "
        "owner arenas across two pending lookups, duplicate accumulation, empty owners "
        "and padding. Coverage also includes prepared BF16/FP8 table lookups with repeated IDs, "
        "empty requesters, offset table views and padded scale strides. Fused owner-first "
        "deduplication preserves native request/count/token mapping and replays under "
        "side-stream contention, including uneven and empty shards. "
        "EngramHasher's dispatch between the fused hash "
        "(v41_engram_hash) and its PyTorch reference is compared bit for bit in "
        "test_v41_engram_hash.py.",
    ),
    KernelEntry(
        name="v41_engram_hash",
        sources=("megatron/core/models/deepseek_v41/engram_hash_kernels.py",),
        tests=(
            K + "test_engram_hash_kernels.py",
            "tests/unit_tests/models/test_v41_engram_hash.py",
        ),
        kind="triton",
        notes="Fused EngramHasher addresses (MCORE_ENGRAM_FUSED_HASH, on by default): int64 "
        "token-map lookup, n-gram history blocking, wrapping products, XOR and floored modulo "
        "with one writer per output element and no reduction or atomics. The replay runs the "
        "proxy shape (2 layers x 24 columns, 4096 tokens + 3-token halo, THD documents, mask) "
        "under side-stream contention and equals the PyTorch reference; the model test "
        "compares masks, documents, int32/negative/strided ids, overflowing multipliers, "
        "CP 1/2/4 halos (neighbor exchange and tiny-shard all-gather) and CUDA-graph replay "
        "bit for bit, and checks that one Triton variant serves every length, stride and "
        "alignment. MCORE_ENGRAM_HASH_CHECKS adds a device-side token-id bounds assert "
        "(torch._assert_async, no host sync) that changes no output.",
    ),
    KernelEntry(
        name="v41_engram_static_exchange",
        sources=("megatron/core/models/engram/static_exchange.py",),
        tests=(
            K + "test_engram_static_exchange.py",
            "tests/unit_tests/models/test_v41_engram_static.py",
        ),
        kind="triton",
        notes="Static-shape Engram lookup (communication_backend='static'): the pack kernel "
        "writes one row ID or -1 per static slot and each request's slot, the owner gather "
        "copies MXFP8 bytes/scales or BF16 rows, the gradient scatter has unique destinations, "
        "and each sorted row segment has one writer that adds sequentially in FP32 (no "
        "atomics; the only atomic is an integer count of out-of-range IDs). Replays cover hot "
        "rows under contention and the complete EP lookup with its all-to-alls; the model "
        "tests match the NCCL backend and _embedding_row_gradients bit for bit, also after "
        "CUDA-graph replay.",
    ),
    KernelEntry(
        name="v41_engram_fused_gate",
        sources=("megatron/core/models/deepseek_v41/engram_gate.py",),
        tests=(K + "test_engram_gate.py", "tests/unit_tests/models/test_v41_engram_gate.py"),
        kind="triton",
        notes="Opt-in (MCORE_ENGRAM_FUSED_GATE=1) Engram gate. One program per (token, stream) "
        "for the forward and per token for the gate-gradient coefficients; token-chunk x "
        "hidden-block programs for the input gradients, each writing its own slice of FP32 "
        "q_weight/k_weight partials, which one kernel sums in chunk order. No atomics; launch "
        "configurations depend on the shapes only. Replayed bit-exactly under contention at the "
        "proxy shape for B=1, B=2 with token masks, and the MXFP8 lookup's padded [rows, width] "
        "kv (pad rows of its gradient zeroed); test_v41_engram_gate checks FP64 autograd, the "
        "eager gate, CUDA graph replay and Engram.forward dispatch.",
    ),
    KernelEntry(
        name="dsa_dispatch",
        sources=("megatron/core/transformer/experimental_attention_variant/dsa.py",),
        tests=(K + "test_fused_triton_kernels.py",),
        kind="dispatch",
        notes="DSA weights projection dispatches Transformer Engine general_gemm when available; "
        "replay covers the selected GEMM, deterministic torch fallback, and chunked KPool top-k.",
    ),
    # ---------------------------------------------------------------- DeepSeek sparse attention (TileLang)
    KernelEntry(
        name="dsa_tilelang_kernels",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/ops/indexer.py",
            "megatron/core/transformer/experimental_attention_variant/ops/sparse_mla.py",
            "megatron/core/transformer/experimental_attention_variant/ops/tilelang_dsa.py",
            "megatron/core/transformer/experimental_attention_variant/ops/tilelang_indexer_bwd.py",
            "megatron/core/transformer/experimental_attention_variant/ops/tilelang_indexer_fwd.py",
            "megatron/core/transformer/experimental_attention_variant/ops/tilelang_indexer_loss.py",
            "megatron/core/transformer/experimental_attention_variant/ops/tilelang_sparse_mla_bwd.py",
            "megatron/core/transformer/experimental_attention_variant/ops/tilelang_sparse_mla_fwd.py",
            "megatron/core/transformer/experimental_attention_variant/ops/tilelang_utils.py",
            "megatron/core/transformer/experimental_attention_variant/dsa_kernels.py",
            "megatron/core/transformer/experimental_attention_variant/dsa_tilelang_kernels.py",
        ),
        kind="tilelang",
        exempt_reason="Experimental DeepSeek sparse attention kernels (indexer / sparse MLA backward accumulate with "
        "atomics). Bit-exact replay is tracked as a follow-up; parity tests live in "
        "tests/unit_tests/transformer/experimental_attention_variant/.",
    ),
    # ---------------------------------------------------------------- DSA min-memory backends
    KernelEntry(
        name="dsa_min_memory_triton",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/dsa_min_memory_triton.py",
        ),
        tests=("tests/unit_tests/transformer/test_dsa_min_memory_kernels.py",),
        kind="triton",
        notes="Streaming top-k routing, selected-score forward/backward, scatter of the selected "
        "gradient and the normalized weight gradient. The tests assert torch.equal against the "
        "torch reference on the rows top-k orders stably.",
    ),
    KernelEntry(
        name="dsa_min_memory_torch",
        sources=("megatron/core/transformer/experimental_attention_variant/dsa_min_memory.py",),
        tests=("tests/unit_tests/transformer/test_dsa_min_memory_kernels.py",),
        kind="torch-op",
        notes="index_add_ accumulates the key, value and indexer-K gradients where top-k selects "
        "one key more than once, so the sum order follows kernel scheduling. The accumulation runs "
        "in FP32 regardless of the parameter dtype, which "
        "test_sparse_attention_backward_torch_accumulates_repeated_keys_in_fp32 pins.",
    ),
)


def entries_for(path: str) -> Tuple[KernelEntry, ...]:
    """Return the entries that list ``path`` among their sources."""
    return tuple(entry for entry in KERNELS if path in entry.sources)
