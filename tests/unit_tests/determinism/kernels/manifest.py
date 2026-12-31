# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.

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

from dataclasses import dataclass
from typing import Tuple

# PR label that lets a kernel change merge without touching its determinism test
# (refactors, comment-only edits). Maintainers create it once in the repository.
EXEMPT_LABEL = "determinism-exempt"

# Directories whose every ``.py`` file must be registered, except ``__init__.py`` and a deprecated
# import path left by a move, which only forwards to the module that now holds the kernel.
# ``megatron/core/ops`` is not one: its families keep operation modules (such as the norm
# modules) beside their kernels. Its kernel files are registered below by path, and new ones are
# found by ``KERNEL_CONTENT_PATTERNS``.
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
    r"\b(chunk|fused_recurrent)_kda\w*\s*\(",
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
R = "tests/unit_tests/context_parallel/runtime/"

DSV4_ZIGZAG = "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_zigzag_cp.py"

KERNELS: Tuple[KernelEntry, ...] = (
    KernelEntry(
        name="mtp_packed_cp1_roll",
        sources=("megatron/core/transformer/multi_token_prediction.py",),
        tests=(K + "test_dev_sync_kernels.py",),
        kind="torch-op",
        notes="CP1 packed roll forward/backward with repeated static metadata boundaries "
        "and physical padding not represented by logical documents. The same file replays the "
        "Attention Residuals MTP output head: MultiTokenPredictionLayer._postprocess aggregating "
        "the trunk depth-source tuple (MultiTokenPredictionInputs.attn_res_sources) with the "
        "depth's final_attn_res before the final layernorm.",
    ),
    KernelEntry(
        name="dev_csa_packed_compaction_and_routing",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/csa_utils/cp_layout_kernels.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/thd_layout_kernels.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/thd_indexer_kernels.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/fused_sparse_attention.py",
        ),
        tests=(K + "test_dsv4_dev_replay.py", DSV4_ZIGZAG),
        kind="triton",
        notes="Real CuTe compaction forward/unique-store backward, Triton/compiled integer "
        "routing metadata, and the cuDNN ``sparse_attn_score_recompute_wrapper`` indexer-loss "
        "target on strided SBHD->BSHD views (64 heads, no head padding; THD not covered) "
        "replay. Stock sparse-attention backward is not certified here; numerical "
        "CP/indexer parity remains in the dev CSA tests.",
    ),
    KernelEntry(
        name="aligned_hca_backward",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/csa_utils/aligned_hca.py",
        ),
        tests=(K + "test_dsv4_dev_replay.py",),
        kind="dispatch",
        notes="FlashMLA forward plus cudnn.aligned_hca_backward_wrapper "
        "(NVIDIA/cudnn-frontend#1198), with prepared packing and side-stream contention. "
        "Bypasses stock deterministic backward selection; uses grouped GEMMs and fixed-order "
        "FP32 partial reductions without atomic accumulation. Requires GB300/Rubin and the "
        "frontend API; skips on H100 CI.",
    ),
    KernelEntry(
        name="dev_csa_fused_compressor_dispatch",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/csa_utils/fused_compressor.py",
        ),
        tests=(K + "test_dsv4_dev_replay.py",),
        kind="dispatch",
        notes="Actual cuDNN frontend compressor forward replay and strict-determinism "
        "dispatch guard. dAPE backward uses atomics and remains unqualified for bit-exact replay.",
    ),
    KernelEntry(
        name="nonuniform_tp_mapping",
        sources=("megatron/core/distributed/nonuniform_tp.py",),
        tests=(K + "test_dev_sync_kernels.py",),
        kind="torch-op",
        notes="The detected bincount is CPU integer shard metadata inside ntp_map; replay it "
        "directly. This does not qualify NTP distributed resharding collectives.",
    ),
    KernelEntry(
        name="fused_linear_cross_entropy",
        sources=(
            "megatron/core/fusions/fused_linear_cross_entropy.py",
            "megatron/core/fusions/linear_cross_entropy/blackwell/bwd_partial_dlogits.py",
            "megatron/core/fusions/linear_cross_entropy/blackwell/entry.py",
            "megatron/core/fusions/linear_cross_entropy/blackwell/fwd_mainloop.py",
            "megatron/core/fusions/linear_cross_entropy/blackwell/triton.py",
            "megatron/core/fusions/linear_cross_entropy/utils.py",
        ),
        tests=(K + "test_dev_sync_kernels.py",),
        kind="cuda-ext",
        notes="Blackwell forward and input/weight backward through the public fused loss. "
        "The test skips on other architectures; distributed TP/SP parity is separate.",
    ),
    KernelEntry(
        name="fused_mrope",
        sources=("megatron/core/fusions/fused_mrope.py",),
        tests=(K + "test_dev_sync_kernels.py",),
        kind="triton",
        notes="SBHD fused multimodal rotation forward/backward. THD distributed parity "
        "remains covered by the existing mRoPE tests.",
    ),
    KernelEntry(
        name="fused_mtp_prefix_and_tv",
        sources=(
            "megatron/core/fusions/fused_mtp_prefix.py",
            "megatron/core/fusions/fused_mtp_tv.py",
        ),
        tests=(K + "test_dev_sync_kernels.py",),
        kind="triton",
        notes="Real fused prefix and full-vocabulary TV forward/backward, including zero "
        "acceptance and odd vocabulary tails; fused dispatch is asserted before replay.",
    ),
    KernelEntry(
        name="bagel_compiled_flex_attention",
        sources=(
            "megatron/core/models/bagel/flex_attention.py",
            "megatron/core/models/bagel/transformer_mot_layer.py",
        ),
        tests=(K + "test_dev_sync_kernels.py",),
        kind="dispatch",
        notes="Replay the compiled torch flex_attention callable from each module with a "
        "causal BlockMask; this is not a full BAGEL model or Ulysses-CP qualification.",
    ),
    KernelEntry(
        name="indexer_mxfp8_quantization",
        sources=("megatron/core/quantization/indexer_quantization.py",),
        tests=(K + "test_dev_sync_kernels.py",),
        kind="triton",
        notes="Compiled integer scale-prefix refresh plus actual TE MXFP8 conversion and "
        "Triton scale packing on Blackwell. End-to-end compact-indexer parity is in the dev suite.",
    ),
    KernelEntry(
        name="kda_recurrence",
        sources=("megatron/core/ssm/gated_delta_net/kda.py",),
        tests=(K + "test_dev_sync_kernels.py",),
        kind="dispatch",
        notes="KDA gate preparation and the selected FLA chunk_kda forward/backward at CP1, alone "
        "and feeding the fused sigmoid output norm that gdn_gated_output_norm_fusion selects in "
        "_apply_gated_norm, plus a module-level replay of the Kimi-K3 bias-free low-rank "
        "F-decay / output-gate projections (kda_f_lora_rank / kda_gate_lora_rank) with the "
        "TP-replicated beta projection under deterministic_mode. Multi-rank convolution and "
        "chunkwise CP remain in the existing parity suite.",
    ),
    KernelEntry(
        name="balanced_cp_route_metadata",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/cp_balanced_indexer.py",
        ),
        tests=(K + "test_dev_sync_kernels.py",),
        kind="torch-op",
        notes="Retained integer route metadata only, rebuilt on every replay rather than "
        "cache hits. This entry covers metadata, not balanced-indexer attention numerics.",
    ),
    KernelEntry(
        name="mtp_kl_loss",
        sources=("megatron/core/ops/mtp_kl_loss.py",),
        tests=(K + "test_mtp_kl_loss.py",),
        kind="torch.compile",
        notes="MTP KD local sum-exp/KL reductions and recomputed student gradient; no teacher gradient.",
    ),
    KernelEntry(
        name="csa_output_rope_reconstruction",
        sources=("megatron/core/ops/attention/csa/output_rope.py",),
        tests=(K + "test_csa_output_rope.py",),
        kind="triton",
        notes="Alias-safe output/gradient reconstruction, SBHD B>1 and THD/CP positions.",
    ),
    # ---------------------------------------------------------------- fused elementwise (jit_fuser / torch.compile)
    KernelEntry(
        name="fused_bias_swiglu",
        sources=("megatron/core/fusions/fused_bias_swiglu.py",),
        tests=(K + "test_fused_activations.py", R + 'test_activation_replay.py'),
        kind="torch.compile",
        notes="Elementwise; weighted variants reduce the per-token weight grad over ffn (Inductor tree reduction).",
    ),
    KernelEntry(
        name="fused_swiglu_triton",
        sources=("megatron/core/fusions/fused_swiglu_triton.py",),
        tests=(K + "test_fused_activations.py",),
        kind="triton",
        notes="Bias-free plain, clamped and router-weighted SwiGLU behind bias_swiglu_impl and "
        "weighted_bias_swiglu_impl; one row per program or several short rows per program. The "
        "weighted d_w is a per-row tl.sum over a fixed tile order; no atomics.",
    ),
    KernelEntry(
        name="fused_bias_geglu",
        sources=("megatron/core/fusions/fused_bias_geglu.py",),
        tests=(K + "test_fused_activations.py", R + 'test_activation_replay.py'),
        kind="torch.compile",
    ),
    KernelEntry(
        name="paged_stash_marker_propagation",
        sources=("megatron/core/extensions/transformer_engine.py",),
        tests=(
            K + "test_fused_activations.py",
            R + 'test_activation_replay.py',
            K + "test_te_wrappers.py",
        ),
        kind="dispatch",
        notes="Propagates TE's grouped-tensor marker across fused-activation views and casts; "
        "the marked SwiGLU and QuickGeGLU replay test covers values and gradients. "
        "Direct marker calls replay values and gradients in test_te_wrappers.py.",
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
        name="fused_bias_fp32_accumulation",
        sources=(
            "megatron/core/fusions/fused_bias_grad.py",
            "megatron/core/fusions/fused_bias_dropout.py",
            "megatron/core/fusions/fused_bias_gelu.py",
            "megatron/core/fusions/fused_bias_geglu.py",
            "megatron/core/fusions/fused_bias_swiglu.py",
        ),
        tests=(
            K + "test_fused_activations.py",
            "tests/unit_tests/distributed/test_dense_owner_reduce_coalescing.py",
        ),
        kind="torch.compile",
        notes="Replays the FP32 main_grad reduction and write under side-stream contention. "
        "Dropout replays restore the CUDA RNG state.",
    ),
    KernelEntry(
        name="compiled_activations",
        sources=(
            "megatron/core/activations.py",
            "megatron/core/transformer/utils.py",
            "megatron/core/ops/norm/torch_norm.py",
        ),
        tests=(K + "test_fused_activations.py",),
        kind="torch.compile",
        notes="squared_relu/quick_gelu/fast_gelu/tanh_soft_clamp/situ/situ_glu, openai/erf GELU, "
        "L2Norm._norm (row reduction), and eager unfused_fast_gelu for variable-length projections.",
    ),
    KernelEntry(
        name="attention_kernels_and_dispatch",
        sources=("megatron/core/transformer/attention.py",),
        tests=(
            K + "test_fused_activations.py",
            K + "test_runtime_cp_attention.py",
            K + "test_fused_triton_kernels.py",
        ),
        kind="dispatch",
        notes="Attention._apply_output_gate is replayed in test_fused_activations.py. "
        "fused_single_qkv_rope with qk_layernorm dispatches to fused_qkv_qknorm_rope, replayed "
        "in test_fused_triton_kernels.py. "
        "Packed SelfAttention dispatch through RoPE and TE attention is replayed with runtime "
        "CP1/CP2/CP4, including input/parameter gradients and CP-state restoration, in "
        "test_runtime_cp_attention.py. The dynamic-inference flash_decode_and_prefill "
        "dispatch (FA2 and FA4 prefill/decode) is replayed there with a config-driven "
        "softmax_scale, at KV lengths past FA4's split-KV threshold (split only on SM100/SM110).",
    ),
    KernelEntry(
        name="fused_vocab_parallel_cross_entropy",
        sources=("megatron/core/ops/loss/fused_cross_entropy.py",),
        tests=(K + "test_fused_activations.py",),
        kind="torch.compile",
        notes="Rejected by --deterministic-mode (op catalog); the replay test records its status as xfail(strict=False).",
    ),
    KernelEntry(
        name="te_fused_cross_entropy",
        sources=("megatron/core/extensions/transformer_engine.py",),
        tests=(K + "test_te_wrappers.py",),
        kind="external-lib",
        notes="Replays TE's overwrite_input path when supported, and the MXFP8 gradient "
        "output (cross_entropy_mxfp8_grad) when TE supports grad_quantizer.",
    ),
    KernelEntry(
        name="liger_cross_entropy",
        sources=("megatron/core/ops/loss/liger_cross_entropy.py",),
        tests=(K + "test_liger_loss.py",),
        kind="external-lib",
        notes="Vocab-parallel loss and logits gradients replayed "
        "under contention with explicit TP groups.",
    ),
    KernelEntry(
        name="te_batched_linear_matrix_parameter",
        sources=(
            "megatron/core/extensions/te_batched_linear.py",
            "megatron/core/transformer/experimental_attention_variant/deepseek_v4_hybrid_attention.py",
        ),
        tests=(
            K + "test_te_batched_linear.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_packed_cp.py",
            DSV4_ZIGZAG,
        ),
        kind="external-lib",
        notes="TE batched GEMM with a 2D optimizer owner; standalone BF16/MXFP8 and fused "
        "main-grad replay, plus the PyTorch batched-GEMM fallback. The packed CP2 full-width "
        "replay covers the DSv4 deterministic attention-to-projection path and its nonzero "
        "matrix wgrad; its backend is reported so the fallback is not mistaken for native "
        "TE coverage.",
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
            K + "test_fused_activations.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_hybrid_attention.py",
        ),
        kind="torch.compile",
        notes="Weightless query RMS norm compiled with torch.compile (row reduction over head_dim); "
        "deterministic FP32 uses eager operators to avoid grad-mode compiler specialization, "
        "while low precision preserves compiled rounding points. "
        "Standalone replay and grad/no-grad forward parity are in test_fused_activations. "
        "The DSv4 module tests cover static-spec "
        "construction and optional latent norms around the registered TE / RoPE / CSA kernels.",
    ),
    KernelEntry(
        name="attention_residual_aggregation",
        sources=("megatron/core/transformer/attention_residual.py",),
        tests=(K + "test_attn_res_aggregation.py", K + "test_dev_sync_kernels.py"),
        kind="torch.compile",
        notes="AttentionResidual depth-softmax aggregation (fp32 statistics, RMSNorm keys) on "
        "its three attn_res_impl backends: the eager memory-lean custom Function (gemv "
        "parameter-gradient reduction over tokens), the torch.compile plain-autograd math and "
        "FLA's fused_attnres, including the fused output RMSNorm of attn_res_norm_fusion. "
        "test_dev_sync_kernels.py replays the MTP depth output head built on it. The 'attn_res' "
        "output-discarding recompute path (CheckpointWithoutOutput) re-runs the same kernels and "
        "is covered functionally by tests/unit_tests/transformer/test_attention_residual.py.",
    ),
    KernelEntry(
        name="beam_output_gate_and_router_gemm",
        sources=("megatron/bridge/models/beam/modeling_beam/model.py",),
        tests=(K + "test_beam_kernels.py",),
        kind="torch.compile",
        notes="Beam's apply_output_gate (jit_fuser) gates the attention output with "
        "sigmoid(gate + per-head bias) in FP32; the bias gradient reduces over tokens and head width. "
        "Its router GEMM runs in Torch for an FP32/FP64 router dtype and through TE's general_gemm "
        "otherwise. test_beam_kernels.py replays both with input, weight and bias gradients.",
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
        name="fused_qkv_qknorm_rope",
        sources=("megatron/core/fusions/fused_qkv_qknorm_rope.py",),
        tests=(K + "test_fused_triton_kernels.py",),
        kind="triton",
        notes="Per-head tl.sum reductions; Q/K norm-weight grads summed from per-program "
        "partials in a fixed order. Fwd+bwd replay at both backward warp settings.",
    ),
    KernelEntry(
        name="fused_mla_yarn_rope",
        sources=("megatron/core/fusions/fused_mla_yarn_rope_apply.py",),
        tests=(K + "test_fused_triton_kernels.py",),
        kind="triton",
        notes="Elementwise rotations under timing-based triton.autotune; fwd+bwd replay in sbhd and thd. "
        "The k_pos_emb-gradient-only launch of the key/value split backward "
        "(fused_mla_rope_kv_split_emb_grad) is replayed too, and matches the full backward bit for "
        "bit at each BLOCK_H (it shares the autotuning key).",
    ),
    KernelEntry(
        name="fused_mhc_kernels",
        sources=(
            "megatron/core/fusions/fused_mhc_kernels.py",
            "megatron/core/transformer/hyper_connection.py",
        ),
        tests=(
            K + "test_fused_triton_kernels.py",
            "tests/unit_tests/fusions/test_fused_mhc_kernels.py",
        ),
        kind="triton",
        notes="Sinkhorn / h_aggregate / h_post_bda / proj_rms_compute_h on the triton, native (torch.compile) and cuTile backends.",
    ),
    KernelEntry(
        name="streamwise_residual_ops",
        sources=("megatron/core/transformer/streamwise_residual_ops.py",),
        tests=(K + "test_streamwise_residual_ops.py", K + "test_inference_triton_pdl.py"),
        kind="triton",
        notes="Fused streamwise read/write with fixed-order controller-gradient reductions; "
        "replay covers identity carry and learned retention.",
    ),
    # ---------------------------------------------------------------- apex CUDA extensions and local TP layers
    KernelEntry(
        name="liger_rmsnorm",
        sources=("megatron/core/ops/norm/liger_norm.py",),
        tests=(K + "test_liger_norm.py",),
        kind="external-lib",
        notes="RMSNorm outputs, input and weight gradients replayed under contention, "
        "with and without zero-centered gamma and deterministic algorithms.",
    ),
    KernelEntry(
        name="fused_layer_norm",
        sources=("megatron/core/ops/norm/fused_layer_norm.py",),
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
        sources=(
            "megatron/core/tensor_parallel/layers.py",
            "megatron/core/fusions/fused_bias_grad.py",
        ),
        tests=(
            "tests/unit_tests/distributed/test_dense_owner_reduce_coalescing.py",
            K + "test_tensor_parallel_kernels.py",
            "tests/unit_tests/optimizer/test_grad_norm_gtp_invariance.py",
        ),
        kind="torch-op",
        notes="VocabParallelEmbedding (weight[idx] deterministic branch vs F.embedding, and the main_grad "
        "accumulation of gradient_accumulation_fusion) and local Column/RowParallelLinear "
        "incl. apex fused_weight_gradient_mlp_cuda gradient-accumulation fusion.",
    ),
    KernelEntry(
        name="muse_glimmer_vision_position_table",
        sources=("megatron/bridge/models/muse_glimmer/modeling_muse_glimmer/model.py",),
        tests=(K + "test_muse_glimmer_vision.py",),
        kind="torch-op",
        notes="The vision patch embedder reads its learned position table (an nn.Embedding module "
        "call, which KERNEL_CONTENT_PATTERNS does not match) at the four bilinear corners of every "
        "patch, so embedding backward accumulates repeated rows. The replay covers images larger "
        "and smaller than the table and a two-frame video, with and without "
        "torch.use_deterministic_algorithms(True).",
    ),
    KernelEntry(
        name="vocab_parallel_cross_entropy",
        sources=("megatron/core/ops/loss/cross_entropy.py", "megatron/core/models/backends.py"),
        tests=(K + "test_tensor_parallel_kernels.py",),
        kind="torch-op",
        notes="Includes the materialized-logits target selected alongside output-layer linear + CE fusion.",
    ),
    KernelEntry(
        name="tensor_parallel_mappings",
        sources=("megatron/core/tensor_parallel/mappings.py",),
        tests=(
            C + "test_transformer_layer.py",
            C + "test_gpt_model.py",
            K + "test_csa_packed_kernels.py",
            K + "test_ordered_reduce_kernels.py",
        ),
        kind="external-lib",
        notes="NCCL floating-point reductions pinned by NCCL_ALGO=Ring; covered by the TP/EP/FSDP cells of the model-level suite. "
        "Under batch-invariant mode at TP >= 3 explicitly opted-in TP forward reductions use ordered_reduce (replayed in test_ordered_reduce_kernels.py).",
    ),
    KernelEntry(
        name="tensor_parallel_ordered_reduce",
        sources=("megatron/core/ops/collectives/ordered_reduce.py",),
        tests=(K + "test_ordered_reduce_kernels.py",),
        kind="triton",
        notes="Fixed-order rank/shard folds, direct-buffer symmetric-memory pulls, and NCCL "
        "all-to-all fallbacks. Replay coverage includes one and several partials per rank.",
    ),
    KernelEntry(
        name="ordered_row_linear",
        sources=("megatron/core/ops/linear/ordered.py",),
        tests=(K + "test_ordered_reduce_kernels.py",),
        kind="external-lib",
        notes="Torch and TE row-parallel GEMMs with operation-owned symmetric scratch and "
        "ordinary TP backward; replayed through shard and TE module paths.",
    ),
    KernelEntry(
        name="batch_invariant_vocab_sum",
        sources=("megatron/core/ops/loss/vocab_sum.py",),
        tests=(K + "test_ordered_reduce_kernels.py",),
        kind="triton",
        notes="Fixed-order vocabulary-shard row sums followed by ordered collective folding.",
    ),
    KernelEntry(
        name="tensor_parallel_random_share_storage",
        sources=("megatron/core/activation_policy/recompute/checkpointing.py",),
        kind="cuda-ext",
        exempt_reason="load_inline extension aliases tensor storage on the host; no GPU compute.",
    ),
    # ---------------------------------------------------------------- Transformer Engine wrappers
    KernelEntry(
        name="transformer_engine_wrappers",
        sources=("megatron/core/extensions/transformer_engine.py",),
        tests=(
            K + "test_mla_device_placement.py",
            K + "test_te_wrappers.py",
            C + "test_fp8_determinism.py",
            K + "test_runtime_cp_attention.py",
            R + 'test_te_replay.py',
        ),
        kind="te-wrapper",
        notes="TE Linear / LayerNormLinear / Norm / GroupedLinear / DotProductAttention / fused RoPE replayed standalone; "
        "MXFP8 ordered row reductions with BF16 master weights replay through TE autograd; "
        "other FP8/FP4 recipes are in the model-level suite. Runtime CP binding and restoration are "
        "replayed through packed SelfAttention in test_runtime_cp_attention.py. "
        "Batch-invariant all-gather CP attention on FA4 (sbhd and thd) is replayed at CP2/CP4 "
        "in test_te_wrappers.py. "
        "QB-capable TE routing replays probabilities, gradients, and atomic histograms.",
    ),
    KernelEntry(
        name="kitchen_extension",
        sources=("megatron/core/extensions/kitchen.py",),
        kind="te-wrapper",
        exempt_reason="Public stub of the internal Kitchen library; no kernels in this repository.",
    ),
    KernelEntry(
        name="gemma4_te_attention",
        sources=("megatron/bridge/models/gemma/modeling_gemma4/model.py",),
        tests=(K + "test_gemma4_attention.py",),
        kind="te-wrapper",
        notes="Gemma 4's TE core attention gives sliding layers TE's left window with causal "
        "attention (replayed per backend); global layers use plain TE causal attention, covered by "
        "transformer_engine_wrappers. Explicit masks run as TE arbitrary masks, which TE runs "
        "unfused: a vision model's sliding layers open image blocks with the window composed in, "
        "and a caller's padding reaches global layers the same way.",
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
        tests=(
            "tests/unit_tests/transformer/moe/test_moe_ep_invariant_combine.py",
            K + "test_moe_kernels.py",
            K + "test_te_wrappers.py",
            "tests/unit_tests/inference/test_batch_invariant_nvls.py",
        ),
        kind="torch-op",
        notes="permute/unpermute (index_add_ vs scatter_add_), routing (index_put_ vs scatter), sort_chunks, aux loss, "
        "router gating GEMM, TE fused permutation/router kernels, global-batch quantile "
        "score/logit histogram accumulation, pooled logit ranges, and bias updates. "
        "Real TE score/logit routing, compact outputs, and histograms replay in test_te_wrappers.py. "
        "Fused aux loss uses TE's "
        "fixed-order reduction when explicitly requested, with torch deterministic algorithms on or off; "
        "the default atomic branch is a negative control.",
    ),
    KernelEntry(
        name="megakernel_route_adapter",
        sources=("megatron/core/ops/moe/route_adapter.py",),
        tests=(K + "test_mok_kernels.py", K + "test_dev_sync_kernels.py"),
        kind="triton",
        notes="Dense routing-map compaction and router-gradient scatter use one CTA per token "
        "and unique expert indices; replayed with missing routes, a strided padding mask and "
        "side-stream contention. test_moe_kernels.py also replays it with MoELayer's padding mask, "
        "through a megakernel stand-in, in eager and CUDA-graph replay. "
        "test_dev_sync_kernels.py replays the bool-map gather, invalid-slot padding and "
        "probability-gradient scatter.",
    ),
    KernelEntry(
        name="mok_runtime",
        sources=(
            "megatron/core/transformer/moe/megakernel/mok/backend.py",
            "megatron/core/transformer/moe/megakernel/mok/package.py",
            "megatron/core/transformer/moe/megakernel/mok/runtime.py",
            "megatron/core/transformer/moe/megakernel/mok/weights.py",
            "megatron/core/transformer/moe/megakernel/mok/virtual_layout.py",
            "megatron/core/transformer/moe/mok_virtual_experts.py",
        ),
        tests=(K + "test_moe_kernels.py",),
        kind="dispatch",
        notes="Real BF16/MXFP8 routed-only SiTU with dP/main-grad replay, native shared/latent "
        "TP/SP, and legacy BF16 fused shared with output gate off/on; requires supported MOK/TE "
        "on SM100/SM103 with EP4. BF16 MoonEP replica replay uses a separate CUDA "
        "symmetric-memory process group for both standalone and CuTe MoK.",
    ),
    KernelEntry(
        name="te_fused_moe_op",
        sources=("megatron/core/transformer/moe/megakernel/te_fused_moe_op/backend.py",),
        tests=(K + "test_te_fused_moe_op.py",),
        kind="dispatch",
        notes="Distributed bit-exact replay through routing, NCCL EP dispatch, grouped MLP, "
        "and combine, including input, router-weight, and expert-weight gradients.",
    ),
    KernelEntry(
        name="moe_router",
        sources=("megatron/core/transformer/moe/router.py",),
        tests=(
            K + "test_moe_kernels.py",
            "tests/unit_tests/transformer/moe/test_virtual_experts.py",
            "tests/unit_tests/transformer/moe/test_aux_loss.py",
            "tests/unit_tests/transformer/moe/test_routers.py",
        ),
        kind="torch.compile",
        notes="MoonEP compact IDs, scores and gradients replay for fused, unfused, hash and QB routing. "
        "Global-batch QB also compares histograms and the compact-output compatibility fallback. "
        "Micro/global-batch QB diagnostic bias and load observations replay byte-exactly. "
        "Fused aux_loss, seq_aux_loss and global_aux_loss replay their logged scalar, "
        "input and router-weight gradients with fused TopK routing, and compare to the unfused reference. "
        "Flex deepep/ncclep dense routing replays dense indices with compact probs gathered at them. "
        "moe_router_fused_aux_scores (TE fused_topk_with_aux_loss_scores: per-token warp math, "
        "integer-atomic token counts) replays compact probs, indices, expert-bias counts and gradients.",
    ),
    KernelEntry(
        name="moe_token_dispatchers",
        sources=(
            "megatron/core/transformer/moe/token_dispatcher.py",
            "megatron/core/transformer/moe/moe_layer.py",
            "megatron/core/transformer/moe/training_matches_inference.py",
        ),
        tests=(
            "tests/unit_tests/transformer/moe/test_moe_ep_invariant_combine.py",
            K + "test_moe_kernels.py",
        ),
        kind="torch-op",
        notes="MoELayer replay through the allgather / alltoall dispatchers (EP=1, EP=2) and flex+DeepEP when available; "
        "virtual-expert routing metadata and probability gradients replay under stream contention; "
        "the FlashInfer per-token NVFP4 value pass (moe_training_matches_inference) with recompute "
        "backward, and its MXFP8 training-stack quantization. The megakernel branch passes the "
        "padding mask to a stand-in backend that runs MOK route compaction: replayed under stream "
        "contention against the reference semantics, and in a CUDA graph whose static mask "
        "changes between replays.",
    ),
    KernelEntry(
        name="moe_experts",
        sources=("megatron/core/transformer/moe/experts.py",),
        tests=(
            "tests/unit_tests/inference/test_moe_dispatching_and_routing.py",
            K + "test_moe_kernels.py",
            K + "test_inference_kernels.py",
        ),
        kind="te-wrapper",
        notes="TEGroupedMLP / SequentialMLP on uneven expert loads; real BF16 SwiGLU/SiTU op-fuser replay without recompute and explicit unfused checkpoint replay, with fused-recompute rejection checked. "
        "FlashInfer MXFP8/BF16 experts: top-k=1 side-stream graph replay matches serial.",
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
        tests=(K + "test_moe_kernels.py",),
        kind="te-wrapper",
        notes="FusedSharedExpertMLP's grouped TE ops replay on the unfused scaled-GLU route and on "
        "TE's fused grouped MLP (test_fused_shared_expert_replays, Blackwell). The dense "
        "SharedExpertMLP composes TE linears and the registered activation fusions.",
    ),
    KernelEntry(
        name="moe_paged_stash",
        sources=("megatron/core/transformer/moe/ops/paged_stash.py",),
        tests=("tests/unit_tests/transformer/moe/test_paged_stashing.py",),
        kind="triton",
        notes="Activation page copy kernels (no arithmetic); functional round-trip coverage.",
    ),
    KernelEntry(
        name="moe_ep_invariant_combine",
        sources=("megatron/core/transformer/moe/ep_invariant_combine.py",),
        tests=(
            "tests/unit_tests/transformer/moe/test_moe_ep_invariant_combine.py",
            "tests/unit_tests/inference/test_ep_invariant_ordered_rsv.py",
            K + "test_moe_kernels.py",
            K + "test_inference_kernels.py",
        ),
        kind="triton",
        notes="Fixed expert-order leaves and pairwise FP32 tree; parity across EP sizes and "
        "training/inference paths. Bit-exact replay of the training tree (forward, row and "
        "probability gradients) in test_ep_invariant_tree_replays and of the dense-map and "
        "top-k inference combines in test_ep_invariant_{dense_map,topk}_replays.",
    ),
    KernelEntry(
        name="moe_batch_invariant_unpermute",
        sources=("megatron/core/transformer/moe/batch_invariant.py",),
        tests=(
            "tests/unit_tests/transformer/moe/test_moe_ep_invariant_combine.py",
            "tests/unit_tests/transformer/moe/test_moe_batch_invariant.py",
            "tests/unit_tests/transformer/moe/test_batch_invariant_unpermute.py",
            "tests/unit_tests/transformer/moe/test_moe_batch_invariant_unpermute.py",
            K + "test_moe_kernels.py",
        ),
        kind="triton",
        notes="Fused rank-tree unpermute (probs=None) and its fixed-shape scatter backward "
        "replay bit-exactly in test_moe_kernels.py and match the reference loop bitwise.",
    ),
    KernelEntry(
        name="inference_routing_mask_kernel",
        sources=("megatron/core/transformer/moe/inference_routing_mask_kernel.py",),
        tests=(K + "test_inference_kernels.py", K + "test_inference_triton_pdl.py"),
        kind="triton",
        training_path=False,
    ),
    # ---------------------------------------------------------------- Triton config selection
    KernelEntry(
        name="triton_autotune_policy",
        sources=(
            "megatron/core/tuning/cutile.py",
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
        "pinning, with autotune caching on and off; the cuDNN frontend's cuTile GDN engine "
        "replays from cold launch caches with its timed picks recorded, merged and pinned.",
    ),
    KernelEntry(
        name="triton_block_pointer_compat",
        sources=("docker/common/triton_block_ptr_compat.py",),
        tests=(K + "test_triton_block_ptr_compat.py",),
        kind="dispatch",
        notes="CI-installed tl.make_block_ptr/advance/load/store adapter. The image's actual "
        "lowering is exercised by strided, boundary-masked, transposed and 3-D copy replay, "
        "including FP8 padding, and by H100/Blackwell offline compilation.",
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
        sources=(
            "megatron/core/ssm/ops/mamba2/batch_invariant_decode.py",
            "megatron/core/ssm/ops/mamba2/batch_invariant_decode_rows.py",
        ),
        tests=("tests/unit_tests/ssm/ops/mamba2/test_batch_invariant_decode.py",),
        kind="triton",
        training_path=False,
    ),
    KernelEntry(
        name="ssm_mamba2_replayssm_spec",
        sources=("megatron/core/ssm/ops/mamba2/mamba_ssm_replay.py",),
        tests=(K + "test_ssm_kernels.py",),
        kind="triton",
        training_path=False,
        notes="ReplaySSM speculative decode: fused scatter + B.C precompute, verify, flush and "
        "cursor-commit kernels. Fixed launch configs (no autotuning) and no atomics; one step "
        "with verify, flush and padding rows is replayed and its output, SSM checkpoint, ring "
        "caches and cursors compared.",
    ),
    KernelEntry(
        name="ssm_mamba2_cudnn",
        sources=("megatron/core/ssm/ops/mamba2/cudnn_ssd.py",),
        tests=(K + "test_ssm_kernels.py", C + "test_ssm_conv1d.py"),
        kind="external-lib",
        notes="mamba_kernel_backend='cudnn': the cuDNN frontend's CuTe DSL Mamba-2 forward "
        "(torch.ops.cudnn.mamba2_fwd) and backward (cudnn.pygraph mamba2_bwd) around the "
        "causal_conv1d channel-last conv, replayed forward and backward, batched and packed, "
        "with and without batch_invariant. Needs SM100-SM103/SM107 and "
        "nvidia-cudnn-frontend[cutedsl]: the cuDNN cases are marked launch_on_gb200 and skip "
        "on H100.",
    ),
    KernelEntry(
        name="ssm_common_kernels",
        sources=(
            "megatron/core/ssm/ops/common/causal_conv1d_triton.py",
            "megatron/core/ssm/ops/common/causal_conv1d_varlen.py",
            "megatron/core/ssm/ops/common/intermediate_extraction.py",
            "megatron/core/ssm/ops/common/determinism.py",
        ),
        tests=(K + "test_ssm_kernels.py", K + "test_inference_triton_pdl.py"),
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
            "megatron/core/ssm/ops/gdp/fused_recurrent.py",
            "megatron/core/ssm/ops/gdp/metadata.py",
            "megatron/core/ssm/ops/gdp/prepare.py",
            "megatron/core/ssm/ops/gdp/scaled_dot_kkt.py",
            "megatron/core/ssm/ops/gdp/solve_tril.py",
            "megatron/core/ssm/ops/gdp/wy_fast.py",
            "megatron/core/ssm/context_parallel/gdp.py",
        ),
        tests=(K + "test_ssm_kernels.py", K + "test_inference_triton_pdl.py"),
        kind="triton",
        notes="Gated Delta Product varlen chunk scan (drives cumsum/l2norm/kkt/solve_tril/wy_fast/chunk_h/chunk_o), "
        "fused recurrent decode, and the decode- and prefill-prepare kernels. The decode kernels are "
        "replayed both for one token per request and for a speculative step of several draft "
        "tokens, where the recurrence also writes per-draft-token state snapshots for rollback; "
        "prefill-prepare is replayed for a single token and for a full 4096-token step.",
    ),
    KernelEntry(
        name="gated_delta_net",
        sources=(
            "megatron/core/ssm/gated_delta_net/common.py",
            "megatron/core/ssm/gated_delta_net/gdn.py",
            "megatron/core/ssm/gated_delta_net/gdn2.py",
            "megatron/core/ssm/gated_delta_net/kda.py",
        ),
        tests=(
            K + "test_ssm_kernels.py",
            K + "test_gated_norm.py",
            C + "test_hybrid_model.py",
            R + 'test_ssm_replay.py',
        ),
        kind="torch.compile",
        notes="deterministic_mode selects torch_chunk_gated_delta_rule over FLA (recorded non-deterministic). "
        "Dynamic-inference decode runs the Megatron forks causal_conv1d_update and "
        "fused_recurrent_gated_delta_rule_update (in-kernel gate), both replayed in "
        "test_ssm_kernels.py. Dynamic-inference prefill runs the GDP chunk scan with a single "
        "Householder update, replayed with M=1 by test_chunk_gated_delta_product_varlen_replays. "
        "The GDN family pins SiLU for its convolution and output gate independently of the FFN "
        "activation; test_ssm_kernels.py replays a whole GatedDeltaNet built with a GELU "
        "activation_func under deterministic_mode (torch conv1d / L2 norm / chunk rule). The "
        "opt-in fused output norm (gdn_gated_output_norm_fusion; SiLU for GDN, sigmoid for KDA) "
        "is replayed through both _apply_gated_norm dispatchers in test_gated_norm.py.",
    ),
    KernelEntry(
        name="kimi_k3_kda",
        sources=("megatron/bridge/models/kimi/modeling_kimi_k3/ops.py",),
        tests=(K + "test_kimi_k3_kda.py",),
        kind="dispatch",
        notes="Dispatches FLA chunk_kda with in-kernel q/k L2 normalization and gate, the safe gate "
        "with K3's lower bound, the transposed state layout and packed cu_seqlens. On Hopper it "
        "first drops the BK=32, num_warps=4 config from the chunk_kda_bwd_kernel_wy_dqkg_fused "
        "autotuner. test_kimi_k3_kda.py replays the forward and every input gradient, batched and "
        "packed.",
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
        name="kda_pre_gated_delta_rule_fusion",
        sources=("megatron/core/fusions/fused_pre_kda.py",),
        kind="triton",
        exempt_reason="KDA pre-GDR fusion is explicitly rejected with deterministic_mode=True "
        "(KimiDeltaAttention._setup_variant_attrs). It reuses the pre-GDR module's timing-based "
        "autotuned convolution kernels and its backward's atomic boundary-gradient and "
        "causal_conv1d weight-gradient reductions; fused-vs-eager parity and the rejection guard "
        "are covered by tests/unit_tests/ssm/gated_delta_net/test_kda_fusion.py.",
    ),
    KernelEntry(
        name="gdn_gated_output_norm_fusion",
        sources=("megatron/core/fusions/fused_gated_norm.py",),
        tests=(K + "test_gated_norm.py",),
        kind="triton",
        notes="GatedDeltaNet._apply_gated_norm (SiLU) and KimiDeltaAttention._apply_gated_norm "
        "(sigmoid) dispatch the fused RMSNorm forward/backward with fixed launch configurations "
        "and ordered weight-gradient reduction; first-order replay of both module dispatchers "
        "and of both GATE_ACTIVATION kernel specialisations with BF16 and FP32 gates.",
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
            "megatron/core/optimizer/cpu_offloading/chunked_optimizer_state_offload.py",
            "megatron/core/optimizer/cpu_offloading/hybrid_optimizer.py",
            "megatron/training/utils/common_utils.py",
        ),
        tests=(
            K + "test_optimizer_kernels.py",
            "tests/unit_tests/optimizer/test_grad_norm_gtp_invariance.py",
            "tests/unit_tests/optimizer/test_muon_grouped_projection.py",
            "tests/unit_tests/determinism/kernels/test_optimizer_kernels.py",
            "tests/unit_tests/distributed/mfsdp_v2/test_mcore_muon.py",
        ),
        kind="external-lib",
        notes="multi_tensor l2norm / scale (TE, apex or local fallback) and fused Adam; "
        "optimizer.py (gradient unscaling) and training/utils/common_utils.py (param / grad norm "
        "logging) launch the same multi_tensor kernels through multi_tensor_applier. "
        "Hybrid CPU/GPU Adam replay also covers overlapped parameter and gradient copies. "
        "The opt-in per-head split-QKV Muon update (batched Newton-Schulz per head width) is "
        "replayed in test_optimizer_kernels.py. Precision-aware TE FusedAdam FP16 moments with "
        "chunked offload (prefetch, mixed BF16/FP32 store_param_remainders init, checkpoint "
        "restore, and resumed step) are also replayed in test_optimizer_kernels.py.",
    ),
    KernelEntry(
        name="param_norm_constraints",
        sources=("megatron/core/optimizer/param_norm_constraints.py",),
        tests=(K + "test_optimizer_kernels.py",),
        kind="torch-op",
        notes="Embedding row sums of squares and rescaling on flat FP32 optimizer shards.",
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
        sources=(
            "megatron/core/distributed/param_and_grad_buffer.py",
            "megatron/core/distributed/dense_owner_grad.py",
            "megatron/core/distributed/param_gather.py",
        ),
        tests=(
            "tests/unit_tests/distributed/test_dense_owner_reduce_coalescing.py",
            C + "test_gpt_model.py",
            "tests/unit_tests/distributed/test_param_storage_copyback.py",
            "tests/unit_tests/distributed/test_gradient_scaling.py",
            "tests/unit_tests/rl/test_rl_utils.py",
            "tests/unit_tests/test_layer_wise_optimizer.py",
        ),
        kind="external-lib",
        notes="NCCL reduce-scatter / all-gather; covered by the FSDP/DP cells of the model-level suite. "
        "Relocated parameter storage is checked exactly after all-gather and CUDA graph replay; "
        "the RL test checks exact classic-DDP reduce-scatter after gradient-buffer restoration. "
        "Token scaling is compared exactly with FP32 multiplication in eager and CUDA graph "
        "replay, including changing factors and low-precision gradient buffers. The LayerWise "
        "all-reduce grad collective (all-reduced LayerWise buckets next to reduce-scattered "
        "DistOpt buckets, uneven whole-param gathers with overlap) is replayed bit-exactly over "
        "three training steps.",
    ),
    KernelEntry(
        name="nccl_allocator",
        sources=("megatron/core/nccl_allocator.py",),
        kind="cuda-ext",
        exempt_reason="Pluggable allocator (ncclMemAlloc); allocation only, no compute kernel.",
    ),
    KernelEntry(
        name="vmm_symm_allocator",
        sources=(
            "megatron/core/allocator/vmm_symm_allocator.py",
            "megatron/core/allocator/csrc/vmm_symm_allocator.cpp",
        ),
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
        tests=(K + "test_inference_kernels.py", K + "test_inference_triton_pdl.py"),
        kind="triton",
        training_path=False,
    ),
    KernelEntry(
        name="inference_zero_padding_rows",
        sources=("megatron/core/inference/contexts/zero_padding_rows_kernel.py",),
        tests=(K + "test_inference_kernels.py", K + "test_inference_triton_pdl.py"),
        kind="triton",
        training_path=False,
    ),
    KernelEntry(
        name="inference_triton_pdl",
        sources=("megatron/core/inference/triton_pdl.py",),
        kind="triton",
        training_path=False,
        exempt_reason="Launch helper only (griddepcontrol.wait and the PDL launch option of the "
        "registered inference Triton kernels); its no-op fallback is never compiled.",
    ),
    KernelEntry(
        name="sigmoid_topk_router",
        sources=("megatron/core/inference/moe/sigmoid_topk.py",),
        tests=(
            K + "test_inference_kernels.py",
            K + "test_inference_triton_pdl.py",
            "tests/unit_tests/transformer/moe/test_moe_batch_invariant_router.py",
        ),
        kind="triton",
        notes="Inference router (inference_moe_router_backend='triton'); batch-invariant mode also "
        "runs it in training with a launch configuration independent of the token count.",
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
        tests=(
            "tests/unit_tests/transformer/moe/test_moe_ep_invariant_combine.py",
            "tests/unit_tests/inference/test_ep_invariant_ordered_rsv.py",
            "tests/unit_tests/inference/test_moe_dispatching_and_routing.py",
            K + "test_inference_kernels.py",
            K + "test_inference_triton_pdl.py",
            "tests/unit_tests/transformer/moe/test_moe_batch_invariant.py",
        ),
        kind="triton",
        training_path=False,
        notes="Batch-invariant paths replay bit-exactly; the atomic default unpermute is the negative control. "
        "Ordinary vLLM MoE also covers parallel alignment, tiled slot reduction, and decode/prefill hints. "
        "ordered_reduce_scatter_v (multi-rank) is not replayed here. The BF16 expert GEMM "
        "(torch grouped_mm) is checked row-invariant in test_moe_batch_invariant.py.",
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
        tests=(
            "tests/unit_tests/inference/text_generation_controllers/test_mtp_utils.py",
            K + "test_mtp_commit_metadata.py",
        ),
        kind="triton",
        training_path=False,
        notes="Integer bookkeeping and state copies checked for exact equality against the torch reference; "
        "the graphed commit-pass metadata kernel is also replayed bit-exactly.",
    ),
    KernelEntry(
        name="inference_integer_bookkeeping",
        sources=(
            "megatron/core/inference/contexts/dynamic_context.py",
            "megatron/core/inference/contexts/kv_block_allocator.py",
            "megatron/core/inference/contexts/prefix_cache_block_state.py",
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
        notes="test_inference_triton_pdl_collectives.py checks their PDL launches against the non-PDL launch on two or "
        "more NVLink ranks.",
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
    KernelEntry(
        name="nccl_m2n_expert_refit",
        sources=("megatron/core/resharding/copy_services/nccl_m2n_copy_service.py",),
        tests=(
            K + "test_refit_expert_staging.py",
            "tests/unit_tests/resharding/test_nccl_m2n_copy_service.py",
        ),
        kind="external-lib",
        training_path=False,
        notes="Expert stack views, staging, and foreach writeback replay bit-exactly under "
        "contention. Native M2N/MXFP8 parity runs in the dedicated GB200 integration bucket.",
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
            R + 'test_ssm_replay.py',
        ),
        kind="dispatch",
        notes="Selects the pip causal_conv1d / mamba_ssm kernels (causal_conv1d_fn, "
        "mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined, causal_conv1d_update_cuda) or "
        "the Megatron forks (ops/common, ops/mamba2: varlen scan, causal_conv1d_update, "
        "selective_state_update, ReplaySSM spec decode), or the cuDNN Mamba-2 training op "
        "(ops/mamba2/cudnn_ssd.py). Module-level replay, on both training backends: "
        "test_ssm_conv1d.py::TestMambaMixerDeterminism; "
        "kernels replayed piecewise in test_ssm_kernels.py. Runtime helper projections, "
        "convolution and CP collectives are replayed in runtime/test_ssm_replay.py.",
    ),
    KernelEntry(
        name="ssm_runtime_cp_collectives",
        sources=(
            "megatron/core/ssm/mamba_context_parallel.py",
            "megatron/core/ssm/gdp_context_parallel.py",
        ),
        tests=(R + "test_ssm_replay.py",),
        kind="dispatch",
        notes="Runtime CP1/2/4/1 helper views replay the actual head-exchange collectives, "
        "parameter-sliced convolution and backward without mutating the build-time helper.",
    ),
    KernelEntry(
        name="ssm_gated_delta_product",
        sources=(
            "megatron/core/ssm/gated_delta_product.py",
            "megatron/core/ssm/context_parallel/gdp_cudnn.py",
        ),
        tests=(K + "test_ssm_kernels.py", R + 'test_ssm_replay.py'),
        kind="dispatch",
        notes="Dispatches FLA chunk_gated_delta_product / l2_norm, causal_conv1d and the Megatron "
        "GDP forks (chunk_gated_delta_product_varlen, fused_recurrent_gated_delta_rule_update), all "
        "replayed in test_ssm_kernels.py. ssm_decode also drives the speculative-decoding path, "
        "where causal_conv1d_update and the fused recurrence take several draft tokens per step and "
        "fill the conv / SSM rollback snapshot buffers; both are replayed there with the snapshots "
        "as outputs. cuDNN GDP CP=1 and packed CP=4 replay the training output and all five input "
        "gradients through the real dispatch, including CP summaries and saved-context reuse. "
        "Runtime chunkwise full-head gating and headwise helper convolution/collectives "
        "are replayed in runtime/test_ssm_replay.py.",
    ),
    KernelEntry(
        name="rope_dispatch",
        sources=("megatron/core/models/common/embeddings/rope_utils.py",),
        tests=(K + "test_te_wrappers.py", R + 'test_mla_replay.py', R + 'test_indexer_replay.py'),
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
            K + "test_optimized_dsa.py",
            K + "test_fused_triton_kernels.py",
            K + "test_te_wrappers.py",
            K + "test_runtime_cp_attention.py",
            R + 'test_mla_replay.py',
        ),
        kind="dispatch",
        notes="Calls the Triton MLA YaRN RoPE kernels (fused_apply_mla_rope_for_q / _kv, replayed in "
        "test_fused_triton_kernels.py), TE fused RoPE and TE's fused MLA key/value RoPE + MXFP8 "
        "quantization (fused_mla_kv_rope_mxfp8, use_fused_mla_kv_rope_quant), both replayed in "
        "test_te_wrappers.py, as are TE's query RoPE + MXFP8 kernel, the key/value kernel writing "
        "attention's scale layout and the in-place query RoPE backward "
        "(the use_fused_mla_kv_rope_quant path when TE has them), and the RoPE backward kernels "
        "writing the up-projection gradients in MXFP8 (its up-projection gradient path). "
        "The TE attention replay there also covers the config-derived "
        "softmax_scale MultiLatentAttention hands to its core attention. The sink offset it hands "
        "to the dynamic-inference flash_decode_and_prefill is replayed on the FA2 prefill path in "
        "test_runtime_cp_attention.py; the FlashMLA decode branch (SM90 only) is not. Layers "
        "FlashMLA does not cover (every device but SM90, Blackwell included) decode unabsorbed: "
        "test_runtime_cp_attention.py replays such a co-batched decode-only step of the layer. In "
        "batch-invariant mode decode-only steps skip FlashMLA for the unabsorbed varlen kernel "
        "with one KV split; TestMLALatentCacheDecode in "
        "tests/unit_tests/transformer/test_multi_latent_attention.py checks that path bitwise "
        "across co-batches and against a prefill. NoPE layers (no_rope_freq) build no rotary "
        "embedding and bypass every RoPE kernel; such a layer's forward/backward is replayed in "
        "test_te_wrappers.py with the RoPE entry points stubbed out. The TE FusedMLAQUpProj GEMM "
        "path and mxfp8_quantize_only are not replayed.",
    ),
    KernelEntry(
        name="dsa_packed_rope",
        sources=("megatron/core/transformer/experimental_attention_variant/optimized_dsa/rope.py",),
        tests=(K + "test_optimized_dsa.py",),
        kind="triton",
        notes="Packed RoPE-first and RoPE-last forward and backward replay.",
    ),
    KernelEntry(
        name="dsa_kpool_native_selection",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/optimized_dsa/ops/kpool_select.py",
            "megatron/core/transformer/experimental_attention_variant/optimized_dsa/ops/kpool_select.cu",
        ),
        tests=(K + "test_optimized_dsa.py",),
        kind="cuda-ext",
        notes="Exact sampled-pivot top-k membership, stable ordering and token expansion.",
    ),
    KernelEntry(
        name="dsa_packed_key_compression",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/optimized_dsa/ops/kpool_compress.py",
        ),
        tests=(K + "test_optimized_dsa.py",),
        kind="triton",
        notes="Packed HF BF16 key compression, token offsets and visibility replay under contention.",
    ),
    KernelEntry(
        name="dsa_hf_kpool_scores",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/optimized_dsa/kpool.py",
            "megatron/core/transformer/experimental_attention_variant/optimized_dsa/ops/kpool_scores.py",
        ),
        tests=(K + "test_optimized_dsa.py",),
        kind="triton",
        notes="The tiled SM100 scorer preserves the HF head-reduction order. Replay covers "
        "projected head weights, ordered pool selection and causal token expansion under side-stream contention.",
    ),
    KernelEntry(
        name="dsa_kpool_attention_indices",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/optimized_dsa/ops/kpool_indices.py",
        ),
        tests=(K + "test_optimized_dsa.py",),
        kind="triton",
        notes="Canonical pool indices and row lengths match the cuDNN reference and replay "
        "under side-stream contention.",
    ),
    KernelEntry(
        name="dsa_indexer_weights_projection",
        sources=("megatron/core/transformer/experimental_attention_variant/dsa.py",),
        tests=(K + "test_optimized_dsa.py", K + "test_te_wrappers.py"),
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
            "megatron/core/distributed/fsdp/src/megatron_fsdp/mixed_precision.py",
        ),
        tests=(
            C + "test_fp8_determinism.py",
            K + "test_optimizer_kernels.py",
            K + "test_ordered_reduce_kernels.py",
            K + "test_te_wrappers.py",
        ),
        kind="dispatch",
        notes="TE cast_master_weights_to_fp8 / cast_to_fp8 (covered at model level by "
        "test_fp8_determinism.py), NVFP4 quantize_master_weights (needs TE>=2.7 + Blackwell, "
        "uncovered) and the apex multi_tensor_scale used by Megatron-FSDP mixed precision "
        "(kernel replayed in test_optimizer_kernels.py). TP forward ordered-reduction dispatch "
        "is replayed by test_ordered_reduce_kernels.py and the quantized TE row-linear tests. "
        "The whole-param BF16 -> MXFP8 / blockwise requantization of LayerWise gathers is "
        "replayed in test_optimizer_kernels.py (blockwise on Hopper, MXFP8 on Blackwell).",
    ),
    KernelEntry(
        name="fp8_inference_padding",
        sources=("megatron/core/fp8_utils.py",),
        tests=(K + "test_te_wrappers.py",),
        kind="dispatch",
        training_path=False,
        notes="prepare_model_for_fp8_inference pads TE linear inputs with TE's Fp8Padding / "
        "Fp8Unpadding; with sequence parallelism it pads each rank's chunk and leaves the "
        "all-gather (column) or reduce-scatter (row) to the TE module. Replayed at TP=2 with "
        "tensorwise FP8 by test_te_linear_fp8_inference_padding_sequence_parallel_replays.",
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
        "flashinfer on Blackwell. The clamped CUTLASS BF16/MXFP8 adapters are replayed "
        "by test_flashinfer_clamped_relu2_replays with top-k=1, including CUDA graphs; "
        "the default atomic top-k finalize and routed backend are not covered by that test.",
    ),
    KernelEntry(
        name="inference_flashinfer_nvfp4_moe",
        sources=("megatron/core/inference/moe/flashinfer_nvfp4.py",),
        tests=(
            K + "test_inference_kernels.py",
            K + "test_moe_kernels.py",
            "tests/unit_tests/inference/test_flashinfer_nvfp4.py",
        ),
        kind="dispatch",
        training_path=False,
        notes="FlashInfer nvfp4_quantize (per-expert weights and per-token activations) feeding "
        "CuteDslMoEWrapper (Relu2 or SwiGLU; two-stage finalize under deterministic algorithms or "
        "batch_invariant_mode). The quantizer and the MoE are replayed in "
        "test_inference_kernels.py (MoELayer level in "
        "test_inference_nvfp4_moe_layer_replays) and checked for batch invariance across batch "
        "sizes in test_flashinfer_nvfp4_moe_is_batch_invariant; all need FlashInfer >= 0.7.0 "
        "on Blackwell and are not replayed in CI.",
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
        tests=("tests/unit_tests/determinism/kernels/test_gtp_capture_collectives.py",),
        notes="Multi-rank bit-exact CUDA graph replay of repeated single/grouped TE weight "
        "gathers and gradient reduce-scatters, including automatic full-iteration GTP-stream dispatch.",
    ),
    KernelEntry(
        name="gtp_fp8_checkpoint_casts",
        sources=("megatron/core/tensor_parallel/generalized_tensor_parallelism.py",),
        tests=("tests/unit_tests/generalized_tensor_parallel/test_gtp_dcp.py",),
        kind="dispatch",
        notes="Native-FP8 checkpoint copy/dequantization, with legacy TE class compatibility.",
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
        sources=(
            "megatron/core/optimizer/layer_sharded_muon.py",
            "megatron/core/optimizer/emerging_optimizers.py",
        ),
        tests=(
            "tests/unit_tests/optimizer/test_layer_sharded_muon.py",
            "tests/unit_tests/optimizer/test_layer_sharded_e2e_parity.py",
            "tests/unit_tests/optimizer/test_muon_grouped_projection.py",
            K + "test_optimizer_kernels.py",
        ),
        kind="dispatch",
        notes="LayerShardedMuon._run_ns calls emerging-optimizers newton_schulz on the assembled "
        "full matrices; use_syrk selects its Triton SYRK kernels (tsyrk_ex, and batched_tsyrk_ex "
        "for 3-D chunks when ns_batch_size > 1, emerging-optimizers >= 0.5.0a0), otherwise the "
        "GEMM / baddbmm path. The kernels live outside this repository. Bitwise coverage: "
        "test_layer_sharded_muon.py (test_step_matches_duplicated_mode, "
        "test_batched_matches_unbatched, test_concurrent_groups_match_serial_bitwise, "
        "test_exchange_plan_cache_bitwise_and_reused) and the e2e parity module against "
        "TensorParallelMuon duplicated mode. test_muon_per_head_orthogonalize_replays covers "
        "per-head QKV and MLA splits. test_grouped_muon_replays also checks grouped "
        "weights and momentum under stream contention for both optimizer implementations. "
        "The CI container's emerging-optimizers runs the "
        "GEMM path; the SYRK paths are exercised only where the stack supports them.",
    ),
    KernelEntry(
        name="mfsdp_muon_dispatch",
        sources=("megatron/core/distributed/fsdp/src/megatron_fsdp/experimental/muon.py",),
        tests=("tests/unit_tests/distributed/mfsdp_v2/test_muon.py",),
        kind="dispatch",
        notes="FsdpMuon calls Emerging Optimizers Muon on matrices gathered to their owners. "
        "test_muon_matches_reference checks weights, momentum, and forward outputs bitwise "
        "against unsharded Muon across multiple steps, including an optimizer-state reload. "
        "Tests exercise the default GEMM path with FP32 and BF16 model weights.",
    ),
    KernelEntry(
        name="csa_deterministic_attention_and_indexer",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/csa.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/fused_sparse_attention.py",
        ),
        tests=(
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa_deterministic_indexer.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_csa_fused_sparse_attention.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_packed_cp.py",
        ),
        kind="dispatch",
        notes="Stable TopK and fixed-order sparse indexer dK/dW, with batch-local reference/replay; "
        "real non-CP attention replay exercises deterministic cuDNN backward independently. "
        "Deterministic learned-indexer SBHD forwards preserve key order and output bits across "
        "no-grad and training dispatch, including zero and positive sparse indexer loss.",
    ),
    KernelEntry(
        name="minimax_m3_vision_attention",
        sources=("megatron/bridge/models/minimax_m3/modeling_minimax_m3_vl/model.py",),
        tests=(K + "test_minimax_m3_vision_attention.py",),
        kind="dispatch",
        notes="The MiniMax-M3 vision tower calls F.scaled_dot_product_attention once per image or "
        "video segment (BF16, head width 80), which PyTorch dispatches to its flash or "
        "memory-efficient kernels. The replay covers two images and a two-frame video with the "
        "input and parameter gradients under torch.use_deterministic_algorithms(True), as "
        "--deterministic-mode sets it.",
    ),
    # ---------------------------------------------------------------- Compressed sparse attention teacher LSE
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
        name="csa_deterministic_packed_attention_and_indexer",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/csa.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/cp_utils.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/packed_sparse_attention.py",
        ),
        tests=(
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_packed_cp.py",
            K + "test_csa_packed_kernels.py",
            DSV4_ZIGZAG,
        ),
        kind="dispatch",
        notes="Packed CP2 strict BF16 full-width attention/indexer replay for ratios 0/4/128; "
        "CP1/2/4 no-grad/training parity with zero and positive indexer loss; direct-wrapper "
        "sink-only padding and deterministic compaction regressions. Uses the shared deterministic "
        "attention/indexer helpers. This is not full-model CP qualification.",
    ),
    KernelEntry(
        name="csa_packed_layout_and_loss",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/csa_utils/cp_utils.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/csa_indexer_loss_kernels.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/packed_sparse_attention.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/packed_layout.py",
            "megatron/core/transformer/experimental_attention_variant/csa_utils/packed_zigzag.py",
        ),
        tests=(
            K + "test_csa_packed_kernels.py",
            "tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_packed_cp.py",
            DSV4_ZIGZAG,
        ),
        kind="triton",
        notes="Tensor-based packed layout, index sanitation and compiled KL. "
        "Numerical CP parity and strict attention/indexer replay are covered by "
        "test_dsv4_packed_cp.py; see the separate packed deterministic dispatch entry.",
    ),
    KernelEntry(
        name="dsa_dispatch",
        sources=("megatron/core/transformer/experimental_attention_variant/dsa.py",),
        tests=(
            K + "test_optimized_dsa.py",
            K + "test_fused_triton_kernels.py",
            R + 'test_indexer_replay.py',
        ),
        kind="dispatch",
        notes="DSA weights projection dispatches Transformer Engine general_gemm when available; "
        "replay covers the selected GEMM, deterministic torch fallback, and chunked KPool top-k.",
    ),
    KernelEntry(
        name="dsa_triton_inference",
        sources=(
            "megatron/core/transformer/experimental_attention_variant/dsa_gqa.py",
            "megatron/core/transformer/experimental_attention_variant/dsa_gqa_inference.py",
            "megatron/core/transformer/experimental_attention_variant/dsa_gqa_inference_kernels.py",
        ),
        tests=(K + "test_inference_kernels.py",),
        kind="triton",
        training_path=False,
        notes="Deterministic mode routes decode rows, like prefill rows, through Triton scores "
        "and FlashInfer's deterministic ragged top-k; the replay covers decode, prefill and mixed steps with tied scores, "
        "windowed score buffers, eager and CUDA-graph replay. Native decode's FlashInfer GVR2 "
        "top-k can vary tied indices, so it runs only outside deterministic mode and rejects "
        "direct calls in it. Paged Triton prefill and Gluon/Triton decode have exact top-k and "
        "training/decode numerical parity coverage in "
        "tests/unit_tests/transformer/experimental_attention_variant/test_dsa_gqa_inference.py, "
        "including empty/ragged requests, causal masks, and graph page-table refresh.",
    ),
    KernelEntry(
        name="dsa_flashinfer_plan",
        sources=("megatron/core/inference/contexts/attention_context/dsa_flashinfer_plan.py",),
        tests=(K + "test_dsa_flashinfer_plan.py",),
        kind="torch-op",
        training_path=False,
        notes="Per-step FlashInfer DSA page-table fill (one torch.add over the block table); the "
        "rest of the step plan is built on the host.",
    ),
    # ---------------------------------------------------------------- DeepSeek sparse attention (TileLang)
    KernelEntry(
        name="dsa_tilelang_absorbed_shape_dispatch",
        sources=("megatron/core/transformer/experimental_attention_variant/ops/tilelang_dsa.py",),
        tests=(K + "test_dsa_tilelang_shapes.py",),
        kind="dispatch",
        notes="SparseMLA forward replay with NoPE channel padding and invalid top-k slot padding. "
        "Backward atomic accumulation remains covered by the DSA family exemption below; "
        "output and gradient parity are checked in test_dsa_tilelang_shapes under transformer/.",
    ),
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
    KernelEntry(
        name="mla_attention_output_gate_fusion",
        sources=("megatron/core/fusions/fused_attention_output_gate.py",),
        tests=(K + "test_attention_output_gate_fusion.py",),
        kind="triton",
        notes="Elementwise MLA output gate (core_attn_out * sigmoid(gate.float()) cast to the "
        "activation dtype before the multiply): the forward and backward Triton kernels are "
        "replayed bit-exactly for BF16 / FP16 / FP32 under serial and contended streams, and "
        "compared bitwise with the eager composition; the full eager-parity grid lives in "
        "tests/unit_tests/fusions/test_fused_attention_output_gate.py.",
    ),
    # ---------------------------------------------------------------- ERNIE 5.5 (megatron.bridge)
    KernelEntry(
        name="ernie55_fused_ops",
        sources=("megatron/bridge/models/ernie/modeling_ernie55/fused_ops.py",),
        tests=(K + "test_ernie55_kernels.py",),
        kind="triton",
        notes="The ERNIE 5.5 reference implementation's SiTU-GLU, multimax head and THD-CP local RoPE "
        "kernels. SiTU-GLU and RoPE are elementwise in forward and backward; the multimax backward "
        "writes one partial sum per block for the range and scale gradients, which the host sums in "
        "a fixed order. test_ernie55_kernels.py replays every forward and input gradient.",
    ),
    KernelEntry(
        name="ernie55_fused_dispatch",
        sources=("megatron/bridge/models/ernie/modeling_ernie55/fused_dispatch.py",),
        tests=(K + "test_ernie55_kernels.py",),
        kind="dispatch",
        notes="With ernie_fused_ops, routes Megatron Core's situ_glu (MLP, grouped experts, shared "
        "expert) and cp_utils.apply_thd_cp_local_rope_unfused, and the ERNIE multimax head, to the "
        "kernels in fused_ops.py for CUDA tensors in the layouts they take; everything else keeps "
        "the eager path. The kernels' replays are in test_ernie55_kernels.py.",
    ),
    KernelEntry(
        name="ernie55_router_scale",
        sources=("megatron/bridge/models/ernie/modeling_ernie55/moe.py",),
        tests=(K + "test_ernie55_kernels.py",),
        kind="torch-op",
        notes="ernie55_topk_routing reads the learned per-expert scale as rho[top_indices], so its "
        "backward is an accumulating index_put_ over every token that picked an expert. "
        "test_ernie55_kernels.py replays the routing with each expert picked by hundreds of tokens "
        "and non-uniform upstream gradients, and compares the scale gradient bitwise.",
    ),
    # ---------------------------------------------------------------- Inkling 2 (megatron.bridge)
    KernelEntry(
        name="inkling2_compiled_ops",
        sources=("megatron/bridge/models/inkling/modeling_inkling2/ops.py",),
        tests=(K + "test_inkling2_kernels.py",),
        kind="torch.compile",
        notes="With inkling2_compile_ops, the AttnRes mixture, FP32 residual add, static and dynamic "
        "short convolutions and L2 clip each run as one full-graph compile. Query, tap and "
        "clip-scale gradients reduce over every token. The experts' SiTU-GLU is fused_bias_swiglu.",
    ),
    KernelEntry(
        name="inkling2_flex_attention",
        sources=("megatron/bridge/models/inkling/modeling_inkling2/attention.py",),
        tests=(K + "test_inkling2_kernels.py",),
        kind="torch.compile",
        notes="Compiled FlexAttention with a relative-logit score_mod, sliding-window and document "
        "block masks, and the sink applied through the returned log-normalizer; with and without "
        "context parallelism. The backward also produces the relative-logit and sink gradients.",
    ),
    KernelEntry(
        name="inkling2_vision_attention",
        sources=("megatron/bridge/models/inkling/modeling_inkling2/vision.py",),
        tests=(K + "test_inkling2_kernels.py",),
        kind="dispatch",
        notes="The image encoder calls F.scaled_dot_product_attention once per image (BF16, head width "
        "64), which PyTorch dispatches to its flash or memory-efficient kernels. The replay covers "
        "several images with the input and parameter gradients under "
        "torch.use_deterministic_algorithms(True), as --deterministic-mode sets it.",
    ),
    # ---------------------------------------------------------------- Qwen4-Exp (megatron.bridge)
    KernelEntry(
        name="qwen4_exp_grouped_rmsnorm",
        sources=("megatron/bridge/models/qwen/modeling_qwen4_exp/norms.py",),
        tests=(K + "test_qwen4_exp_kernels.py",),
        kind="triton",
        notes="Zero-centered RMSNorm of each residual stream, adapted from Megatron-LM PR #7553: "
        "a fixed-tile forward kernel, a row-split backward that writes FP32 norm-gain partials, "
        "and a fixed-order reduction of those partials (no atomics). The replay covers BF16 and "
        "FP32 gains with the input and gain gradients.",
    ),
    KernelEntry(
        name="qwen4_exp_sparse_attention",
        sources=(
            "megatron/bridge/models/qwen/modeling_qwen4_exp/qsa.py",
            "megatron/bridge/models/qwen/modeling_qwen4_exp/qsa_selection.py",
        ),
        tests=(K + "test_qwen4_exp_kernels.py",),
        kind="torch.compile",
        notes="Qwen Sparse Attention runs compiled FlexAttention over the selected key blocks; the "
        "replay covers the output and the query, key and value gradients, batched and packed. The "
        "detached indexer mean-pools block keys with an FP32 index_add_ and packs the top-k blocks "
        "into bitsets with an integer scatter_add_; that replay runs under "
        "torch.use_deterministic_algorithms(True), as --deterministic-mode sets it.",
    ),
    KernelEntry(
        name="qwen4_exp_frozen_ep_ngram_lookup",
        sources=("megatron/bridge/models/qwen/modeling_qwen4_exp/ep_ngram_embedding.py",),
        kind="torch-op",
        exempt_reason="bincount counts integer owner ids; table rows move through all_to_all, "
        "index_select and index_copy_ without arithmetic: exact regardless of order.",
    ),
)


def entries_for(path: str) -> Tuple[KernelEntry, ...]:
    """Return the entries that list ``path`` among their sources."""
    return tuple(entry for entry in KERNELS if path in entry.sources)
