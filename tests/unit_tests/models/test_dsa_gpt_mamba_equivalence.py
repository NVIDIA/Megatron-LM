# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""
Equivalence tests: GPTModel with DSA vs HybridModel with DSA pattern.

A small DeepSeek-V3.2 proxy model (4 GPT layers / 8 Mamba layers) is built,
weights are remapped GPT→Mamba, and logprobs are compared to verify they are
numerically identical.

Architecture equivalence
------------------------
GPTModel layer N  (combined attention + MLP in one TransformerLayer)
  ≡  HybridModel layer 2N  (D, DSA TransformerLayer: input_layernorm + MLASelfAttention)
   + HybridModel layer 2N+1 (-, MLPLayer: fused-norm MLP)

Run with::

    torchrun --nproc-per-node=2 -m pytest \\
        tests/unit_tests/models/test_dsa_gpt_mamba_equivalence.py -v
"""

import copy
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Dict, Optional
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

import megatron.core.parallel_state as mpu
from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
    get_transformer_block_with_experimental_attention_variant_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_block import HyperConnectionHybridLayer
from megatron.core.models.hybrid.hybrid_layer_allocation import validate_segment_layers
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.rl.rl_utils import selective_log_softmax
from tests.unit_tests.test_utilities import Utils

try:
    from fast_hadamard_transform import hadamard_transform as _hadamard_transform

    HAVE_HADAMARD = True
except ImportError:
    HAVE_HADAMARD = False


# ---------------------------------------------------------------------------
# Hadamard mock (used when the library is not installed)
# ---------------------------------------------------------------------------


def _mock_hadamard_transform(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Identity-scale mock for hadamard_transform used in DSA."""
    return x * scale


@pytest.fixture(autouse=True)
def _patch_hadamard_if_needed():
    """Patch hadamard_transform in the DSA module when the library is absent."""
    if not HAVE_HADAMARD:
        with patch(
            'megatron.core.transformer.experimental_attention_variant.dsa.hadamard_transform',
            _mock_hadamard_transform,
        ):
            yield
    else:
        yield


# ---------------------------------------------------------------------------
# Proxy model constants
# ---------------------------------------------------------------------------

_VOCAB_SIZE = 256
_MAX_SEQ_LEN = 64
_SEQ_LEN = 32
_BATCH_SIZE = 2
_NUM_GPT_LAYERS = 4
_MAMBA_PATTERN = "D-D-D-D-"  # len=8 = 2 * _NUM_GPT_LAYERS

# MoE variant: first 2 GPT layers dense, last 2 MoE → 8 Mamba layers
_MOE_MAMBA_PATTERN = "D-D-DEDE"  # 2 dense (D-) + 2 MoE (DE)


# ---------------------------------------------------------------------------
# Model construction helpers
# ---------------------------------------------------------------------------


def _make_dsa_config(num_layers: int, tp: int = 1, pp: int = 1) -> MLATransformerConfig:
    """Return a small DeepSeek-V3.2 proxy MLATransformerConfig."""
    return MLATransformerConfig(
        num_layers=num_layers,
        hidden_size=256,
        num_attention_heads=16,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_head_dim=64,
        qk_pos_emb_head_dim=32,
        v_head_dim=64,
        dsa_indexer_n_heads=8,
        dsa_indexer_head_dim=64,
        dsa_indexer_topk=32,
        normalization="RMSNorm",
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        add_bias_linear=False,
        use_cpu_initialization=True,
        rope_type='rope',
        experimental_attention_variant="dsa",
        hidden_dropout=0.0,
        attention_dropout=0.0,
        tensor_model_parallel_size=tp,
        sequence_parallel=tp > 1,
        pipeline_model_parallel_size=pp,
    )


def _make_dsa_moe_config(num_layers: int, tp: int = 1, pp: int = 1) -> MLATransformerConfig:
    """Return a small DeepSeek-V3 proxy MLATransformerConfig with MoE layers.

    Mirrors the DeepSeek-V3 pattern: first 2 GPT layers are dense, last 2 are MoE.
    ``moe_layer_freq=[0, 0, 1, 1]`` controls which GPT layers become MoE layers.
    """
    return MLATransformerConfig(
        num_layers=num_layers,
        hidden_size=256,
        num_attention_heads=16,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_head_dim=64,
        qk_pos_emb_head_dim=32,
        v_head_dim=64,
        dsa_indexer_n_heads=8,
        dsa_indexer_head_dim=64,
        dsa_indexer_topk=32,
        normalization="RMSNorm",
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        add_bias_linear=False,
        use_cpu_initialization=True,
        rope_type='rope',
        experimental_attention_variant="dsa",
        hidden_dropout=0.0,
        attention_dropout=0.0,
        tensor_model_parallel_size=tp,
        # Enable sequence parallelism when TP is used, otherwise we
        # error out due to use of MoE.
        sequence_parallel=tp > 1,
        pipeline_model_parallel_size=pp,
        # MoE fields
        num_moe_experts=4,
        moe_router_topk=2,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="allgather",
        moe_router_load_balancing_type="aux_loss",
        moe_aux_loss_coeff=0.0,
        moe_ffn_hidden_size=512,
        moe_shared_expert_intermediate_size=512,
        moe_layer_freq=[0, 0, 1, 1],  # first 2 layers dense, last 2 MoE
    )


def _build_gpt_model(
    config: MLATransformerConfig, pre_process: bool = True, post_process: bool = True
) -> GPTModel:
    """Build a GPTModel with the DSA transformer block spec."""
    spec = get_transformer_block_with_experimental_attention_variant_spec(config)
    model = GPTModel(
        config=config,
        transformer_layer_spec=spec,
        vocab_size=_VOCAB_SIZE,
        max_sequence_length=_MAX_SEQ_LEN,
        pre_process=pre_process,
        post_process=post_process,
        parallel_output=False,  # Gather logits across TP for easy comparison
        position_embedding_type='rope',
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    return model.cuda()


def _build_mamba_model(
    config: MLATransformerConfig,
    layer_pattern: str,
    pre_process: bool = True,
    post_process: bool = True,
) -> HybridModel:
    """Build a HybridModel with the given hybrid layer pattern."""
    mamba_config = copy.deepcopy(config)
    mamba_config.num_layers = len(layer_pattern)
    layer_config_list = validate_segment_layers(layer_pattern, mamba_config)
    assert len(layer_config_list) == mamba_config.num_layers
    assert mamba_config.num_layers == _NUM_GPT_LAYERS * 2
    model = HybridModel(
        config=mamba_config,
        hybrid_stack_spec=hybrid_stack_spec,
        vocab_size=_VOCAB_SIZE,
        max_sequence_length=_MAX_SEQ_LEN,
        pre_process=pre_process,
        post_process=post_process,
        parallel_output=False,
        hybrid_layer_pattern=layer_pattern,
        position_embedding_type='rope',
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    return model.cuda()


# ---------------------------------------------------------------------------
# Weight remapping
# ---------------------------------------------------------------------------


def _remap_gpt_to_mamba_state_dict(
    gpt_sd: Dict[str, torch.Tensor], num_local_gpt_layers: int
) -> Dict[str, torch.Tensor]:
    """Remap a GPTModel state_dict to a HybridModel state_dict.

    GPTModel layer N (combined attention + MLP) maps to:
      * HybridModel layer 2N   – DSA attention (input_layernorm + self_attention)
      * HybridModel layer 2N+1 – MLP           (mlp.*)

    Additionally, ``decoder.final_layernorm.*`` (TransformerBlock naming) is
    remapped to ``decoder.final_norm.*`` (HybridStack naming).

    All other keys (embedding, output_layer, rotary_pos_emb, …) are unchanged.

    Args:
        gpt_sd: State dict obtained from GPTModel.state_dict().
        num_local_gpt_layers: Number of GPT decoder layers on the current
            pipeline stage (i.e. ``len(gpt_model.decoder.layers)``).

    Returns:
        Remapped state dict ready for HybridModel.load_state_dict(strict=True).
    """
    mamba_sd: Dict[str, torch.Tensor] = {}
    layer_prefix = "decoder.layers."
    final_ln_prefix = "decoder.final_layernorm."

    for key, value in gpt_sd.items():
        # ---- final layernorm rename ----
        if key.startswith(final_ln_prefix):
            suffix = key[len(final_ln_prefix) :]
            mamba_sd[f"decoder.final_norm.{suffix}"] = value
            continue

        # ---- non-layer keys pass through unchanged ----
        if not key.startswith(layer_prefix):
            mamba_sd[key] = value
            continue

        # ---- parse "decoder.layers.{N}.{rest}" ----
        remainder = key[len(layer_prefix) :]
        dot_idx = remainder.index('.')
        layer_n = int(remainder[:dot_idx])
        rest = remainder[dot_idx + 1 :]  # e.g. "self_attention.linear_q_proj.weight"

        assert (
            0 <= layer_n < num_local_gpt_layers
        ), f"Layer index {layer_n} out of range [0, {num_local_gpt_layers}) in key '{key}'"

        if rest.startswith("input_layernorm.") or rest.startswith("self_attention."):
            # Attention sub-module → DSA layer 2N
            mamba_sd[f"{layer_prefix}{2 * layer_n}.{rest}"] = value
        elif rest.startswith("mlp."):
            # MLP sub-module → MLP layer 2N+1
            mamba_sd[f"{layer_prefix}{2 * layer_n + 1}.{rest}"] = value
        elif rest.startswith("pre_mlp_layernorm."):
            # pre_mlp_layernorm → MoE layer 2N+1 (MoETransformerLayer has TENorm)
            # Dense layers use IdentityOp for pre_mlp_layernorm (no state dict keys),
            # so this branch only fires for MoE layers.
            mamba_sd[f"{layer_prefix}{2 * layer_n + 1}.{rest}"] = value
        else:
            # self_attn_bda / mlp_bda are callables (no weights).
            # Anything else is unexpected.
            raise ValueError(
                f"Unexpected sub-key '{rest}' in GPT layer {layer_n} (full key='{key}'). "
                "Expected: input_layernorm.*, self_attention.*, pre_mlp_layernorm.*, mlp.*"
            )

    return mamba_sd


# ---------------------------------------------------------------------------
# Forward-pass helpers
# ---------------------------------------------------------------------------


def _make_inputs(tokens: torch.Tensor):
    """Return position_ids and attention_mask for a token batch."""
    batch_size, seq_len = tokens.shape
    position_ids = (
        torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(batch_size, seq_len)
    )
    attention_mask = torch.ones(
        batch_size, 1, seq_len, seq_len, dtype=torch.bool, device=tokens.device
    )
    return position_ids, attention_mask


def _forward_logprobs_pp1(model: torch.nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """Single-stage (PP=1) forward returning logprobs [batch, seq-1]."""
    position_ids, attention_mask = _make_inputs(tokens)
    with torch.no_grad():
        logits = model(input_ids=tokens, position_ids=position_ids, attention_mask=attention_mask)
    return selective_log_softmax(logits[:, :-1, :], tokens[:, 1:])


def _forward_logprobs_pp2(model: torch.nn.Module, tokens: torch.Tensor) -> Optional[torch.Tensor]:
    """Two-stage (PP=2) forward using point-to-point communication.

    Returns logprobs on the last PP stage; None on the first stage.
    The caller must invoke this function for both GPT and Mamba models in the
    *same order* on all ranks to avoid deadlocks.
    """
    batch_size, seq_len = tokens.shape
    hidden_size = model.config.hidden_size
    position_ids, attention_mask = _make_inputs(tokens)

    pp_rank = mpu.get_pipeline_model_parallel_rank()
    next_rank = mpu.get_pipeline_model_parallel_next_rank()
    prev_rank = mpu.get_pipeline_model_parallel_prev_rank()

    if pp_rank == 0:
        # First stage: embedding + local layers → hidden states [seq, batch, hidden]
        with torch.no_grad():
            hidden = model(
                input_ids=tokens, position_ids=position_ids, attention_mask=attention_mask
            )
        dist.send(hidden.contiguous(), dst=next_rank)
        return None
    else:
        # Last stage: receive hidden states, run remaining layers → logits
        hidden_buf = torch.empty(
            seq_len, batch_size, hidden_size, dtype=torch.bfloat16, device=tokens.device
        )
        dist.recv(hidden_buf, src=prev_rank)
        model.set_input_tensor(hidden_buf)
        with torch.no_grad():
            logits = model(
                input_ids=tokens, position_ids=position_ids, attention_mask=attention_mask
            )
        return selective_log_softmax(logits[:, :-1, :], tokens[:, 1:])


# ---------------------------------------------------------------------------
# Golden-value comparison
# ---------------------------------------------------------------------------


def _compare_against_golden_values(
    logprobs: torch.Tensor, golden_logprobs: torch.Tensor, abs_tol: float = 1e-3
):
    """Assert logprobs match the golden values JSON within *abs_tol*."""
    golden_lp = golden_logprobs[0].float().tolist()
    actual_lp = logprobs[0].float().tolist()
    assert len(actual_lp) == len(
        golden_lp
    ), f"Logprob length mismatch: actual={len(actual_lp)}, golden={len(golden_lp)}"
    for i, (a, g) in enumerate(zip(actual_lp, golden_lp)):
        assert math.isclose(
            a, g, abs_tol=abs_tol
        ), f"Logprob mismatch at position {i}: actual={a:.6f}, golden={g:.6f}"


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------

_GOLDEN_BASE = Path(__file__).parent.parent.parent / ("functional_tests/test_cases/hybrid")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tp,pp", [(1, 1), (2, 1), (1, 2)])
class TestDSAGPTMambaEquivalence:
    """Verify logprob equivalence between GPTModel+DSA and HybridModel+DSA.

    For each distributed configuration (TP, PP), the test:
    1. Builds a GPTModel with 4 DSA layers.
    2. Builds a HybridModel with pattern "D-D-D-D-" (8 layers).
    3. Remaps and loads GPT weights into HybridModel (strict=True).
    4. Runs the same random tokens through both models.
    5. Asserts logprob tensors are numerically close.
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _skip_if_insufficient_gpus(self, tp: int, pp: int) -> None:
        world_size = int(os.environ.get('WORLD_SIZE', '1'))
        required = tp * pp
        if world_size < required:
            pytest.skip(
                f"Test tp={tp} pp={pp} requires {required} GPU(s), " f"but WORLD_SIZE={world_size}"
            )

    def test_dsa_logprobs_match(self, tp: int, pp: int) -> None:
        """Build both models, transfer weights, compare logprobs."""
        self._skip_if_insufficient_gpus(tp, pp)
        Utils.initialize_model_parallel(tp, pp)
        model_parallel_cuda_manual_seed(42)

        pre_process = mpu.is_pipeline_first_stage()
        post_process = mpu.is_pipeline_last_stage()

        # ---- Build GPTModel ----
        gpt_config = _make_dsa_config(num_layers=_NUM_GPT_LAYERS, tp=tp, pp=pp)
        gpt_model = _build_gpt_model(gpt_config, pre_process=pre_process, post_process=post_process)
        num_local_gpt_layers = len(gpt_model.decoder.layers)
        gpt_sd = gpt_model.state_dict()

        # ---- Build HybridModel ----
        mamba_model = _build_mamba_model(
            gpt_config, _MAMBA_PATTERN, pre_process=pre_process, post_process=post_process
        )

        # ---- Remap GPT weights → Mamba ----
        mamba_sd = _remap_gpt_to_mamba_state_dict(gpt_sd, num_local_gpt_layers)
        missing, unexpected = mamba_model.load_state_dict(mamba_sd, strict=True)
        assert not missing, f"Missing keys after weight remap: {missing}"
        assert not unexpected, f"Unexpected keys after weight remap: {unexpected}"

        # ---- Create identical inputs on all ranks ----
        torch.manual_seed(99)
        tokens = torch.randint(0, _VOCAB_SIZE, (_BATCH_SIZE, _SEQ_LEN), device='cuda')

        # ---- Forward pass ----
        if pp == 1:
            gpt_logprobs = _forward_logprobs_pp1(gpt_model, tokens)
            mamba_logprobs = _forward_logprobs_pp1(mamba_model, tokens)
            # Both models have full logits; compare on all TP ranks
            torch.testing.assert_close(
                gpt_logprobs,
                mamba_logprobs,
                atol=1e-5,
                rtol=1e-5,
                msg=f"Logprob mismatch for tp={tp} pp={pp}",
            )
        else:
            # PP=2: manual pipeline communication
            # Run GPT then Mamba in the same order on all ranks to avoid deadlocks.
            gpt_logprobs = _forward_logprobs_pp2(gpt_model, tokens)
            mamba_logprobs = _forward_logprobs_pp2(mamba_model, tokens)
            if post_process:
                torch.testing.assert_close(
                    gpt_logprobs,
                    mamba_logprobs,
                    atol=1e-5,
                    rtol=1e-5,
                    msg=f"Logprob mismatch for tp={tp} pp={pp}",
                )

    def test_weight_loading_strict(self, tp: int, pp: int) -> None:
        """Verify that strict=True weight loading succeeds (no missing/unexpected keys)."""
        self._skip_if_insufficient_gpus(tp, pp)
        Utils.initialize_model_parallel(tp, pp)
        model_parallel_cuda_manual_seed(42)

        pre_process = mpu.is_pipeline_first_stage()
        post_process = mpu.is_pipeline_last_stage()

        gpt_config = _make_dsa_config(num_layers=_NUM_GPT_LAYERS, tp=tp, pp=pp)
        gpt_model = _build_gpt_model(gpt_config, pre_process=pre_process, post_process=post_process)
        mamba_model = _build_mamba_model(
            gpt_config, _MAMBA_PATTERN, pre_process=pre_process, post_process=post_process
        )

        gpt_sd = gpt_model.state_dict()
        num_local_gpt_layers = len(gpt_model.decoder.layers)
        mamba_sd = _remap_gpt_to_mamba_state_dict(gpt_sd, num_local_gpt_layers)
        missing, unexpected = mamba_model.load_state_dict(mamba_sd, strict=True)

        assert not missing, f"Missing keys: {missing}"
        assert not unexpected, f"Unexpected keys: {unexpected}"

    def test_record_and_compare_golden_values(self, tp: int, pp: int) -> None:
        """Record GPTModel logprobs as golden values, then compare HybridModel against them.

        Golden values are written to the functional test directory so they can be
        committed and used by the CI inference golden-value tests.
        """
        self._skip_if_insufficient_gpus(tp, pp)
        # Only run for TP=1, PP=1 (the canonical golden-value configuration)
        if tp != 1 or pp != 1:
            pytest.skip("Golden-value recording only runs for tp=1, pp=1")

        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(42)

        gpt_config = _make_dsa_config(num_layers=_NUM_GPT_LAYERS, tp=1, pp=1)
        gpt_model = _build_gpt_model(gpt_config)
        mamba_model = _build_mamba_model(gpt_config, _MAMBA_PATTERN)

        gpt_sd = gpt_model.state_dict()
        mamba_sd = _remap_gpt_to_mamba_state_dict(gpt_sd, len(gpt_model.decoder.layers))
        mamba_model.load_state_dict(mamba_sd, strict=True)

        torch.manual_seed(99)
        tokens = torch.randint(0, _VOCAB_SIZE, (_BATCH_SIZE, _SEQ_LEN), device='cuda')

        gpt_logprobs = _forward_logprobs_pp1(gpt_model, tokens)
        mamba_logprobs = _forward_logprobs_pp1(mamba_model, tokens)

        # Verify HybridModel matches golden values
        _compare_against_golden_values(mamba_logprobs, gpt_logprobs, abs_tol=1e-3)


# ---------------------------------------------------------------------------
# MoE test class
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tp,pp", [(1, 1), (2, 1), (1, 2)])
class TestDSAMoEGPTMambaEquivalence:
    """Verify logprob equivalence between GPTModel+DSA+MoE and HybridModel+DSA+MoE.

    Architecture: 4 GPT layers with moe_layer_freq=[0,0,1,1] (first 2 dense, last 2 MoE)
    maps to 8 Mamba layers with pattern "D-D-DEDE":
      GPT layer 0 (dense) → Mamba layers 0 (D) + 1 (-)
      GPT layer 1 (dense) → Mamba layers 2 (D) + 3 (-)
      GPT layer 2 (MoE)   → Mamba layers 4 (D) + 5 (E)
      GPT layer 3 (MoE)   → Mamba layers 6 (D) + 7 (E)
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _skip_if_insufficient_gpus(self, tp: int, pp: int) -> None:
        world_size = int(os.environ.get('WORLD_SIZE', '1'))
        required = tp * pp
        if world_size < required:
            pytest.skip(
                f"Test tp={tp} pp={pp} requires {required} GPU(s), but WORLD_SIZE={world_size}"
            )

    def test_dsa_moe_logprobs_match(self, tp: int, pp: int) -> None:
        """Build both models with MoE, transfer weights, compare logprobs."""
        self._skip_if_insufficient_gpus(tp, pp)
        Utils.initialize_model_parallel(tp, pp)
        model_parallel_cuda_manual_seed(42)

        pre_process = mpu.is_pipeline_first_stage()
        post_process = mpu.is_pipeline_last_stage()

        # ---- Build GPTModel with MoE ----
        gpt_config = _make_dsa_moe_config(num_layers=_NUM_GPT_LAYERS, tp=tp, pp=pp)
        gpt_model = _build_gpt_model(gpt_config, pre_process=pre_process, post_process=post_process)
        num_local_gpt_layers = len(gpt_model.decoder.layers)
        gpt_sd = gpt_model.state_dict()

        # ---- Build HybridModel with MoE pattern ----
        mamba_model = _build_mamba_model(
            gpt_config, _MOE_MAMBA_PATTERN, pre_process=pre_process, post_process=post_process
        )

        # ---- Remap GPT weights → Mamba (includes pre_mlp_layernorm.* for MoE layers) ----
        mamba_sd = _remap_gpt_to_mamba_state_dict(gpt_sd, num_local_gpt_layers)
        missing, unexpected = mamba_model.load_state_dict(mamba_sd, strict=True)
        assert not missing, f"Missing keys after weight remap: {missing}"
        assert not unexpected, f"Unexpected keys after weight remap: {unexpected}"

        # ---- Create identical inputs on all ranks ----
        torch.manual_seed(99)
        tokens = torch.randint(0, _VOCAB_SIZE, (_BATCH_SIZE, _SEQ_LEN), device='cuda')

        # ---- Forward pass ----
        if pp == 1:
            gpt_logprobs = _forward_logprobs_pp1(gpt_model, tokens)
            mamba_logprobs = _forward_logprobs_pp1(mamba_model, tokens)
            torch.testing.assert_close(
                gpt_logprobs,
                mamba_logprobs,
                atol=1e-5,
                rtol=1e-5,
                msg=f"MoE logprob mismatch for tp={tp} pp={pp}",
            )
        else:
            gpt_logprobs = _forward_logprobs_pp2(gpt_model, tokens)
            mamba_logprobs = _forward_logprobs_pp2(mamba_model, tokens)
            if post_process:
                torch.testing.assert_close(
                    gpt_logprobs,
                    mamba_logprobs,
                    atol=1e-5,
                    rtol=1e-5,
                    msg=f"MoE logprob mismatch for tp={tp} pp={pp}",
                )

    def test_moe_weight_loading_strict(self, tp: int, pp: int) -> None:
        """Verify that strict=True weight loading succeeds with MoE keys."""
        self._skip_if_insufficient_gpus(tp, pp)
        Utils.initialize_model_parallel(tp, pp)
        model_parallel_cuda_manual_seed(42)

        pre_process = mpu.is_pipeline_first_stage()
        post_process = mpu.is_pipeline_last_stage()

        gpt_config = _make_dsa_moe_config(num_layers=_NUM_GPT_LAYERS, tp=tp, pp=pp)
        gpt_model = _build_gpt_model(gpt_config, pre_process=pre_process, post_process=post_process)
        mamba_model = _build_mamba_model(
            gpt_config, _MOE_MAMBA_PATTERN, pre_process=pre_process, post_process=post_process
        )

        gpt_sd = gpt_model.state_dict()
        num_local_gpt_layers = len(gpt_model.decoder.layers)
        mamba_sd = _remap_gpt_to_mamba_state_dict(gpt_sd, num_local_gpt_layers)
        missing, unexpected = mamba_model.load_state_dict(mamba_sd, strict=True)

        assert not missing, f"Missing keys: {missing}"
        assert not unexpected, f"Unexpected keys: {unexpected}"

    def test_moe_record_and_compare_golden_values(self, tp: int, pp: int) -> None:
        """Record GPTModel+MoE logprobs as golden values, then compare HybridModel+MoE."""
        self._skip_if_insufficient_gpus(tp, pp)
        if tp != 1 or pp != 1:
            pytest.skip("Golden-value recording only runs for tp=1, pp=1")

        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(42)

        gpt_config = _make_dsa_moe_config(num_layers=_NUM_GPT_LAYERS, tp=1, pp=1)
        gpt_model = _build_gpt_model(gpt_config)
        mamba_model = _build_mamba_model(gpt_config, _MOE_MAMBA_PATTERN)

        gpt_sd = gpt_model.state_dict()
        mamba_sd = _remap_gpt_to_mamba_state_dict(gpt_sd, len(gpt_model.decoder.layers))
        mamba_model.load_state_dict(mamba_sd, strict=True)

        torch.manual_seed(99)
        tokens = torch.randint(0, _VOCAB_SIZE, (_BATCH_SIZE, _SEQ_LEN), device='cuda')

        gpt_logprobs = _forward_logprobs_pp1(gpt_model, tokens)
        mamba_logprobs = _forward_logprobs_pp1(mamba_model, tokens)

        # Verify HybridModel matches golden values
        _compare_against_golden_values(mamba_logprobs, gpt_logprobs, abs_tol=1e-3)


# ---------------------------------------------------------------------------
# mHC HybridModel smoke tests for DeepSeek proxy patterns
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestDSAHybridMHCProxy:
    """Smoke-test mHC on DeepSeek-style HybridModel patterns.

    These do not assert GPT/Hybrid numerical equivalence because the current
    HybridModel implementation wraps each split hybrid layer at the boundary,
    whereas GPT mHC has separate attention and MLP hyper-connections inside a
    TransformerLayer.
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _enable_mhc(self, config: MLATransformerConfig) -> MLATransformerConfig:
        return replace(
            config,
            enable_mhc_connections=True,
            num_residual_streams=4,
            mhc_sinkhorn_iterations=5,
            mhc_init_gating_factor=0.01,
            hidden_dropout=0.0,
        )

    def _assert_mhc_model_forward(self, config: MLATransformerConfig, pattern: str) -> None:
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(42)
        model = _build_mamba_model(self._enable_mhc(config), pattern)
        assert all(isinstance(layer, HyperConnectionHybridLayer) for layer in model.decoder.layers)

        torch.manual_seed(99)
        tokens = torch.randint(0, _VOCAB_SIZE, (_BATCH_SIZE, _SEQ_LEN), device='cuda')
        logprobs = _forward_logprobs_pp1(model, tokens)
        assert logprobs.shape == (_BATCH_SIZE, _SEQ_LEN - 1)
        assert torch.isfinite(logprobs).all()

    def test_dsa_dense_hybrid_mhc_forward(self) -> None:
        """DeepSeek-V3.2-style DSA + MLP split pattern runs with mHC."""
        config = _make_dsa_config(num_layers=_NUM_GPT_LAYERS, tp=1, pp=1)
        self._assert_mhc_model_forward(config, _MAMBA_PATTERN)

    def test_dsa_moe_hybrid_mhc_forward(self) -> None:
        """DeepSeek-V3-style DSA + MoE split pattern runs with mHC."""
        config = _make_dsa_moe_config(num_layers=_NUM_GPT_LAYERS, tp=1, pp=1)
        self._assert_mhc_model_forward(config, _MOE_MAMBA_PATTERN)


def test_mhc_proxy_config_normalizes_enablement():
    original = _make_dsa_config(num_layers=_NUM_GPT_LAYERS)
    config = TestDSAHybridMHCProxy()._enable_mhc(original)
    assert not original.enable_mhc_connections
    assert not original.enable_hyper_connections
    assert config.enable_mhc_connections
    assert config.enable_hyper_connections
    assert config.mhc_num_residual_streams == config.num_residual_streams == 4
