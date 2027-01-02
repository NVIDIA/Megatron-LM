# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Qwen4-35B-A3B release config builds the shared recipe layout and the image+text model."""

from copy import deepcopy
from pathlib import Path

import pytest
from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from megatron.bridge import AutoBridge
from megatron.bridge.conversion.checkpoint import get_hf_source_from_model_config
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import (
    Qwen4ExpModelConfig,
    Qwen4ExpVLModelConfig,
)
from megatron.bridge.models.qwen.qwen4_moe import Qwen4MoeBridge
from megatron.bridge.models.qwen.qwen4_moe.recipes.common import (
    REVISION,
    _frozen_ngram_pretrain_config,
)
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.training.config import PretrainConfigContainer, container

# Importing the bridge registers the qwen4_moe configs where Transformers has only Qwen4-Exp.
if "qwen4_moe" not in CONFIG_MAPPING:
    pytest.skip("Transformers does not provide the Qwen4 configs.", allow_module_level=True)

HF_ID = "Qwen/Qwen4-35B-A3B"
# config.json of HF_ID at REVISION.
RELEASE_CONFIG = Path(__file__).parent / "fixtures" / "qwen4_35b_a3b_c93e56b8_config.json"
WORLD_SIZE = 32


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch, tmp_path_factory):
    """Serve the release's Hugging Face config locally and record each read's path and options."""
    snapshot = tmp_path_factory.mktemp("qwen4_35b_a3b")
    (snapshot / "config.json").write_text(RELEASE_CONFIG.read_text())
    hf_config = AutoConfig.from_pretrained(snapshot)
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("revision"), kwargs.get("trust_remote_code")))
        return deepcopy(hf_config)

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the 32 GPUs the layout is written for, not this test's ranks."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: WORLD_SIZE)


@pytest.mark.parametrize(
    ("model_config", "text_only"), [(Qwen4ExpModelConfig, True), (Qwen4ExpVLModelConfig, False)]
)
def test_recipe_layout_validates_serializes_and_finalizes(
    model_config, text_only, hf_config_reads, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    cfg = _frozen_ngram_pretrain_config(HF_ID, text_only=text_only)
    # The config is read once, at the pinned revision; the release needs no remote code.
    assert hf_config_reads == [(HF_ID, REVISION, False)]
    assert get_hf_source_from_model_config(cfg.model) == (HF_ID, REVISION)
    # The text layout trains the text-only conversion config of the image+text release.
    assert type(cfg.model) is model_config
    assert bool(cfg.model.hf_model_text_only) is text_only
    assert cfg.model.transformer.qsa_sparse_backend == "cudnn"
    # The MoE bridge must not inherit Qwen4-Exp's alltoall override.
    assert cfg.model.transformer.moe_token_dispatcher_type is None
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before

    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert restored.to_dict() == before
    restored.finalize()
    assert restored.model.transformer.moe_token_dispatcher_type == "flex"
    assert restored.model.transformer.moe_flex_dispatcher_backend == "ncclep"
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.get_data_parallel_size() == WORLD_SIZE
    assert not (tmp_path / "megatron_experiments").exists()


def test_release_config_builds_the_image_text_model_config():
    bridge = AutoBridge.from_hf_pretrained(HF_ID, revision=REVISION)
    assert type(bridge._model_bridge) is Qwen4MoeBridge
    config = bridge.get_model_config()
    assert type(config) is Qwen4ExpVLModelConfig
    # Runs the Qwen4-Exp language and vision architecture checks on the release's values.
    config.finalize()
    # Three Gated DeltaNet layers, then one sparse-attention layer, ten times.
    assert config.linear_attention_freq == [1, 1, 1, 0] * 10
    # The release carries an MTP head that the bridge leaves out.
    assert config.mtp_num_layers is None


@pytest.mark.parametrize("muon", [False, True], ids=["adam", "muon"])
def test_gb300_text_uses_packed_rows(monkeypatch, tmp_path, muon):
    """Both optimizers train the same packs with a frozen, EP-sharded table."""
    from megatron.bridge.models.qwen.qwen4_moe.recipes.gb300.qwen4_35b_a3b import (
        qwen4_35b_a3b_text_128k_thd_sft_frozen_ngram_16gpu_gb300_bf16_config as adam_recipe,
    )
    from megatron.bridge.models.qwen.qwen4_moe.recipes.gb300.qwen4_35b_a3b_muon import (
        qwen4_35b_a3b_text_128k_thd_sft_frozen_ngram_16gpu_gb300_bf16_muon_config as muon_recipe,
    )

    monkeypatch.setenv("QWEN4_SFT_DATA", str(tmp_path))
    monkeypatch.setattr(container, "safe_get_world_size", lambda: 16)
    (tmp_path / "train.jsonl").touch()
    (tmp_path / "tokenizer_metadata.json").write_text("{}")
    cfg = (muon_recipe if muon else adam_recipe)()
    cfg = PretrainConfigContainer.from_dict(cfg.to_dict())
    cfg.finalize()
    transformer = cfg.model.transformer
    assert cfg.model.seq_length == cfg.data.dataset.sequence_length == 131072
    assert cfg.train.micro_batch_size == 1
    # Each rank gets a whole number of packed microbatches. CP ranks share them.
    assert cfg.train.global_batch_size % cfg.get_data_parallel_size() == 0
    assert cfg.get_data_parallel_size() * transformer.context_parallel_size == 16
    assert transformer.num_moe_experts % transformer.expert_model_parallel_size == 0
    if muon:
        assert not transformer.qwen4_recompute_local_experts
        assert transformer.qwen4_full_gdn_recompute_layers is None
        # Batch exactly one layer of local expert matrices in the optimizer.
        assert cfg.optimizer.muon_ns_batch_size == (
            transformer.num_moe_experts // transformer.expert_model_parallel_size
        )
    else:
        assert (
            0 < transformer.qwen4_full_gdn_recompute_layers < sum(cfg.model.linear_attention_freq)
        )
        assert (
            transformer.qwen4_recompute_local_experts and transformer.qwen4_recompute_residual_gates
        )
    assert transformer.ple_freeze_ngram_embeddings and transformer.ple_embedding_sharding == "ep"
    assert transformer.qsa_fused_indexer and transformer.gdn_fused_headwise_cp
    assert transformer.fused_gated_residual and transformer.moe_use_grouped_tensor
    assert transformer.moe_flex_dispatcher_backend == "ncclep"
    assert transformer.moe_single_grouped_weight is not muon
    assert (cfg.optimizer.optimizer == "muon") is muon


def test_text_selective_recompute_excludes_stateful_modules():
    """Replaying GDN and MoE does not require access to the model's PLE state."""
    cfg = _frozen_ngram_pretrain_config(HF_ID, text_only=True)
    cfg.model.transformer.recompute_granularity = "selective"
    cfg.model.transformer.recompute_modules = ["gdn", "moe"]
    cfg.model.finalize()
    cfg = _frozen_ngram_pretrain_config(HF_ID, text_only=True)
    cfg.model.transformer.recompute_granularity = "selective"
    cfg.model.transformer.recompute_modules = ["core_attn", "moe"]
    with pytest.raises(NotImplementedError, match="selective activation recomputation"):
        cfg.model.finalize()

    vl = _frozen_ngram_pretrain_config(HF_ID, text_only=False)
    vl.model.transformer.recompute_granularity = "selective"
    vl.model.transformer.recompute_modules = ["gdn", "moe"]
    with pytest.raises(NotImplementedError, match="selective activation recomputation"):
        vl.model.finalize()


def test_partial_gdn_recompute_counts_only_gdn_and_rejects_nested_expert_replay(
    monkeypatch, tmp_path
):
    """The 40-layer model has only 30 GDN layers and each expert may be replayed once."""
    from megatron.bridge.models.qwen.qwen4_moe.recipes.gb300.qwen4_35b_a3b import (
        qwen4_35b_a3b_text_128k_thd_sft_frozen_ngram_16gpu_gb300_bf16_config as recipe,
    )

    (tmp_path / "train.jsonl").touch()
    monkeypatch.setenv("QWEN4_SFT_DATA", str(tmp_path))
    config = recipe().model
    config.transformer.qwen4_full_gdn_recompute_layers = 31
    with pytest.raises(ValueError, match="between 0 and 30"):
        config.finalize()
    config = recipe().model
    config.transformer.recompute_modules = ["gdn", "moe"]
    with pytest.raises(ValueError, match="full MoE recomputation"):
        config.finalize()
