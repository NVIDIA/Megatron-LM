# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Precision handling inside chunk-wise CUDA graph captures: BF16 boundary layers must opt
out of the block-wide NVFP4 context the capture opens."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fp4_utils import (
    get_fp4_recipe,
    get_layer_fp4_context,
    get_layer_quantization_context,
)
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig

# Every test here reads private members of the chunk-graph and quantization helpers.
pytestmark = pytest.mark.internal


def _config(**overrides):
    kwargs = dict(
        num_layers=4, hidden_size=64, num_attention_heads=4, use_cpu_initialization=True, bf16=True
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


_CHUNK = dict(
    cuda_graph_impl="chunk_wise",
    cuda_graph_modules=[],
    cuda_graph_dynamic_microbatches=True,
    sequence_packing_scheduler="dp_balanced",
    pad_packed_seq_alignment="max",
    max_seqlen_per_dp_cp_rank=128,
    thd_max_packed_sequences=8,
)


def _skip_unless_nvfp4_is_available():
    """Skip with the accurate reason on a TE build or device that cannot run NVFP4."""
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

    is_nvfp4_available = getattr(FP8GlobalStateManager, "is_nvfp4_available", None)
    if is_nvfp4_available is None:
        pytest.skip("This Transformer Engine has no NVFP4 support")
    nvfp4_available, reason = is_nvfp4_available()
    if not nvfp4_available:
        pytest.skip(f"NVFP4 not available on this device: {reason}")


class TestChunkGraphPrecisionContexts:

    @pytest.mark.launch_on_gb200  # NVFP4 needs Blackwell: skipped everywhere else
    @pytest.mark.skipif(not (HAVE_TE and torch.cuda.is_available()), reason="TE and CUDA required")
    def test_layer_fp4_context_opts_bf16_boundary_layers_out_of_a_chunk_capture(self):
        """Inside an outer NVFP4 autocast (what the chunk
        capture applies to the whole block) the BF16 boundary layers' per-layer context must
        disable quantization, and inside a disabled one (how TE runs the MTP's inner stack during
        the capture) the MTP layers must re-enable it."""
        import transformer_engine.pytorch as te
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        _skip_unless_nvfp4_is_available()
        config = _config(
            fp4="e2m1",
            first_last_layers_bf16=True,
            num_layers_at_start_in_bf16=1,
            num_layers_at_end_in_bf16=1,
            **_CHUNK,
        )
        recipe = get_fp4_recipe(config)

        def quantization_enabled():
            # TE drives NVFP4 through the FP8 autocast state; the recipe tells the two apart.
            if not FP8GlobalStateManager.is_fp8_enabled():
                return False
            assert type(FP8GlobalStateManager.get_fp8_recipe()) is type(recipe)
            return True

        with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
            assert quantization_enabled()
            for layer_no, expect_fp4 in ((0, False), (1, True), (2, True), (3, False), (4, True)):
                with get_layer_fp4_context(config, layer_no):
                    assert quantization_enabled() is expect_fp4, layer_no
                with get_layer_quantization_context(config, layer_no):
                    assert quantization_enabled() is expect_fp4, layer_no
            with get_layer_fp4_context(config, 0, is_mtp_layer=True):
                assert quantization_enabled()
            block = object.__new__(TransformerBlock)
            object.__setattr__(block, "config", config)
            with block._get_inner_quantization_context(SimpleNamespace(layer_number=1)):
                assert not quantization_enabled()
            with block._get_inner_quantization_context(SimpleNamespace(layer_number=2)):
                assert quantization_enabled()
        # TE's wrapper runs the (non-graphed) MTP stack with quantization disabled during the
        # capture: its FP4 layers switch NVFP4 back on, a BF16 decoder layer stays off.
        with te.fp8_autocast(enabled=False, fp8_recipe=recipe):
            with get_layer_fp4_context(config, 0, is_mtp_layer=True):
                assert quantization_enabled()
            with get_layer_fp4_context(config, 1):
                assert quantization_enabled()
            with get_layer_fp4_context(config, 0):
                assert not quantization_enabled()
        # Eager: the boundary layer gets no context of its own, as before.
        config.cuda_graph_impl = "transformer_engine"
        with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
            with get_layer_fp4_context(config, 0):
                assert quantization_enabled()
        # A chunk graph replay runs under the block-wide NVFP4 autocast.
        config.cuda_graph_impl = "chunk_wise"
        assert not FP8GlobalStateManager.is_fp8_enabled()
        with block._chunk_graph_replay_quantization_context():
            assert quantization_enabled()
        assert not FP8GlobalStateManager.is_fp8_enabled()
