# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from megatron.bridge.models.qwen.modeling_qwen4_exp.context_parallel import ContextParallelLayout
from megatron.bridge.models.qwen.modeling_qwen4_exp.cp_config import (
    Qwen4ExpContextParallelVLModelConfig,
)
from megatron.bridge.models.qwen.modeling_qwen4_exp.vl_model import (
    Qwen4ExpVLModel,
    _supervised_token_loss,
)
from megatron.bridge.models.qwen.qwen4_exp_bridge import Qwen4ExpBridge
from megatron.core.packed_seq_params import PackedSeqParams
from tests.unit_tests.bridge.qwen.test_qwen4_exp_vlm import full_hf_config


class Group:
    def __init__(self, rank):
        self.rank_value = rank

    def size(self):
        return 2

    def rank(self):
        return self.rank_value


def test_release_config_selects_cp8_without_changing_release(full_hf_config):
    release = Qwen4ExpBridge().hf_config_to_model_config(full_hf_config)
    cp = Qwen4ExpContextParallelVLModelConfig.from_release(
        release, context_parallel_size=8, expert_model_parallel_size=8, seq_length=131072
    )
    restored = type(cp).from_dict(cp.as_dict())

    class PreWrapHook:
        def __deepcopy__(self, memo):
            raise AssertionError("Validating topology must not copy the checkpoint reader")

    restored.pre_wrap_hooks.append(PreWrapHook())
    restored.finalize()
    assert restored.context_parallel_size == restored.expert_model_parallel_size == 8
    assert restored.hybrid_layer_pattern == "GGG*GGG*"
    assert restored.transformer.qwen4_long_context and restored.ple_embedding_sharding == "ep"
    assert restored.vision_config == release.vision_config
    assert release.context_parallel_size == 1


class _Decoder(nn.Module):
    def embedding(self, input_ids, position_ids):
        return input_ids.transpose(0, 1).unsqueeze(-1).float()

    def forward(self, input_ids, position_ids, attention_mask, *, decoder_input, labels, **kwargs):
        self.ids, self.positions, self.labels = input_ids, position_ids, labels
        return decoder_input


class _Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.config = SimpleNamespace(in_channels=1, temporal_patch_size=1, patch_size=1)

    def forward(self, hidden_states, grid_thw):
        self.calls += 1
        assert not torch.is_grad_enabled()
        return hidden_states, []


@pytest.mark.parametrize("rank", (0, 1))
@pytest.mark.parametrize("with_image", (True, False))
def test_packed_media_and_supervision_use_decoder_ownership(rank, with_image):
    model = Qwen4ExpVLModel.__new__(Qwen4ExpVLModel)
    nn.Module.__init__(model)
    model.model_config = SimpleNamespace(
        transformer=SimpleNamespace(qwen4_long_context=True),
        vision_config={"spatial_merge_size": 1},
        image_token_id=20,
        video_token_id=21,
        vision_start_token_id=19,
        sequence_parallel=False,
    )
    model.pg_collection = SimpleNamespace(cp=Group(rank))
    model.language_model, model.vision_model = _Decoder(), _Tower()
    # A six-patch image crosses both CP owners in document two.
    ids = torch.arange(24).remainder(16).view(1, -1)
    visual = {}
    if with_image:
        ids[:, 9:15] = 20
        visual = dict(
            pixel_values=torch.arange(6).view(-1, 1).float() + 50,
            image_grid_thw=torch.tensor([[1, 2, 3]]),
        )
    cu = torch.tensor([0, 8, 24], dtype=torch.int32)
    packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_q_padded=cu)
    local = (
        [0, 1, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23],
        [2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18, 19],
    )[rank]
    positions = torch.arange(72).view(3, 1, 24)
    labels = ids + 4
    mask = torch.arange(24).view(1, -1) % 3 != 0
    output, owned_mask = model(
        ids, positions, labels=labels, loss_mask=mask, **visual, packed_seq_params=packed
    )
    expected = ids.clone()
    if with_image:
        expected[:, 9:15] = torch.arange(6) + 50
    torch.testing.assert_close(output[:, 0, 0], expected[0, local].float())
    torch.testing.assert_close(model.language_model.positions, positions[..., local])
    torch.testing.assert_close(model.language_model.labels, labels[:, local])
    torch.testing.assert_close(owned_mask, mask[:, local])
    torch.testing.assert_close(model.language_model.ids, ids)
    assert model.vision_model.calls == 1


def test_layout_rejects_unaligned_document_inside_an_aligned_pack():
    with pytest.raises(ValueError, match="physical CP document"):
        ContextParallelLayout.from_global(16, torch.tensor([0, 7, 16]), Group(0), "cpu")


@pytest.mark.parametrize("targets_present", (True, False))
def test_supervised_projection_matches_dense_sft_loss_and_gradients(targets_present):
    weight = torch.randn(23, 8, requires_grad=True)
    hidden = torch.randn(16, 2, 8, requires_grad=True)
    labels = torch.arange(32).view(2, 16) % 23
    mask = labels % 3 == 2 if targets_present else torch.zeros_like(labels, dtype=torch.bool)

    def loss_fn(labels, logits):
        per_token = nn.functional.cross_entropy(
            logits.flatten(0, 1), labels.t().reshape(-1), reduction="none"
        )
        return per_token.view(logits.shape[:2]).t()

    def project(x, weight, **kwargs):
        return nn.functional.linear(x, weight), None

    loss = _supervised_token_loss(
        hidden_states=hidden,
        output_layer=project,
        output_weight=weight,
        labels=labels,
        loss_mask=mask,
        compute_language_model_loss=loss_fn,
        scale_logits=lambda x: x,
        runtime_gather_output=None,
    )
    reference = loss_fn(labels, nn.functional.linear(hidden, weight)) * mask
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(
        torch.autograd.grad(loss.sum(), (hidden, weight)),
        torch.autograd.grad(reference.sum(), (hidden, weight)),
    )
