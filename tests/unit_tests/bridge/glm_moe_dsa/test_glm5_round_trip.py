# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/tests/functional_tests/test_groups/models/glm_moe_dsa/test_glm5_conversion.py
# Source license: Apache-2.0.

"""HF -> Megatron -> HF weight round trips of toy GLM-5 checkpoints through the Hybrid builder."""

import pytest
import torch
from safetensors.torch import load_file
from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.glm_moe_dsa.glm5_bridge import GLM5Bridge
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

# GLM-5's widths, scaled down. The vocabulary is a multiple of the bridge's padding divisor (1280)
# times TP=2, so no rank pads it.
_GLM5_TOY_CONFIG = dict(
    architectures=["GlmMoeDsaForCausalLM"],
    hidden_size=1024,
    intermediate_size=2048,
    moe_intermediate_size=256,
    num_hidden_layers=2,
    num_attention_heads=16,
    # MLA expands latent keys to every attention head; there is no extra GQA repetition.
    num_key_value_heads=16,
    qk_nope_head_dim=96,
    qk_rope_head_dim=32,
    v_head_dim=128,
    index_head_dim=128,
    index_n_heads=8,
    index_topk=256,
    indexer_rope_interleave=True,
    q_lora_rank=256,
    kv_lora_rank=128,
    n_routed_experts=8,
    n_shared_experts=1,
    num_experts_per_tok=2,
    first_k_dense_replace=1,
    n_group=1,
    topk_group=1,
    norm_topk_prob=True,
    routed_scaling_factor=2.5,
    max_position_embeddings=8192,
    rope_interleave=True,
    rope_parameters={"rope_theta": 1_000_000, "rope_type": "default"},
    rms_norm_eps=1e-5,
    vocab_size=2560,
    bos_token_id=0,
    eos_token_id=1,
    pad_token_id=None,
    # Transformers does not instantiate the appended MTP layer.
    num_nextn_predict_layers=1,
    tie_word_embeddings=False,
    dtype="bfloat16",
)

# GLM-5.2's IndexShare schedule on four layers: the fourth layer reuses the third layer's top-k.
_GLM52_INDEXSHARE_TOY_CONFIG = dict(
    _GLM5_TOY_CONFIG,
    num_hidden_layers=4,
    index_topk_freq=4,
    index_skip_topk_offset=3,
    mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
    num_nextn_predict_layers=0,
)

_TOYS = {"glm5": _GLM5_TOY_CONFIG, "glm52_indexshare": _GLM52_INDEXSHARE_TOY_CONFIG}


def _save_toy_checkpoint(toy: str, path) -> None:
    """Save a randomly initialized toy model with GLM-5's dtypes: BF16 weights, FP32 router biases."""
    torch.manual_seed(0)
    model = GlmMoeDsaForCausalLM(GlmMoeDsaConfig(**_TOYS[toy])).bfloat16()
    for name, buffer in model.named_buffers():
        if name.endswith("e_score_correction_bias"):
            # Random, so that the FP32 bias round trip is not trivially zero.
            buffer.data = torch.randn(buffer.shape, dtype=torch.float32)
    model.save_pretrained(path)


def _read_checkpoint(path) -> dict[str, torch.Tensor]:
    tensors = {}
    for shard in sorted(path.glob("*.safetensors")):
        tensors.update(load_file(shard))
    return tensors


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestGLM5WeightRoundTrip:
    """Toy checkpoints with GLM-5's layout convert to Megatron and back exactly."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("toy", sorted(_TOYS))
    @pytest.mark.parametrize(
        ("tp", "pp", "ep"),
        [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)],
        ids=["tp1", "tp2", "pp2", "ep2"],
    )
    def test_checkpoint_round_trips_exactly(self, tmp_path_dist_ckpt, toy, tp, pp, ep):
        if Utils.world_size % (tp * pp) or (Utils.world_size // (tp * pp)) % ep:
            pytest.skip(f"TP{tp} x PP{pp} x EP{ep} does not fit {Utils.world_size} ranks.")
        Utils.initialize_model_parallel(tp, pp, expert_model_parallel_size=ep)

        with TempNamedDir(tmp_path_dist_ckpt / f"glm5_{toy}_tp{tp}_pp{pp}_ep{ep}") as hf_path:
            if torch.distributed.get_rank() == 0:
                _save_toy_checkpoint(toy, hf_path)
            torch.distributed.barrier()
            expected = _read_checkpoint(hf_path)
            bridge = AutoBridge.from_hf_pretrained(str(hf_path), torch_dtype=torch.bfloat16)
            model_config = bridge.get_model_config()
            model_config.tensor_model_parallel_size = tp
            model_config.pipeline_model_parallel_size = pp
            model_config.expert_model_parallel_size = ep
            models = bridge.get_model(model_config, wrap_with_ddp=False)
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()

        assert type(bridge._model_bridge) is GLM5Bridge
        assert models[0].model_config.hybrid_layer_pattern.count("|") == pp - 1
        assert set(exported) == set(expected)
        for name, tensor in exported.items():
            assert tensor.dtype == expected[name].dtype, name
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)
        # Layers that reuse a previous layer's top-k have no indexer weights on either side.
        indexer_layers = {
            int(name.split(".")[2]) for name in exported if ".self_attn.indexer." in name
        }
        expected_indexer_layers = {0, 1} if toy == "glm5" else {0, 1, 2}
        assert indexer_layers == expected_indexer_layers
        assert sum(".self_attn.indexer." in name for name in exported) == 5 * len(
            expected_indexer_layers
        )
