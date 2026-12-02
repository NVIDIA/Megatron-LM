# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.minicpmo.modeling_minicpmo.model import MiniCPMOPerception
from tests.unit_tests.test_utilities import Utils

HIDDEN = 4
MODULES = ("vpm", "resampler", "apm", "audio_projection_layer")


class _CheckpointClass:
    """Stand-in for the checkpoint's MiniCPMO class: each image runs through vpm, then resampler."""

    @staticmethod
    def subsequent_chunk_mask(*args, **kwargs):
        raise AssertionError("not used without audio")

    @staticmethod
    def _get_feat_extract_output_lengths(facade, lengths):
        raise AssertionError("not used without audio")

    @staticmethod
    def get_vision_embedding(facade, data):
        (image,) = data["pixel_values"][0]
        return [facade.resampler(facade.vpm(image)).unsqueeze(0)]


def _perception(*, frozen=()):
    torch.manual_seed(0)
    model = MiniCPMOPerception.__new__(MiniCPMOPerception)
    torch.nn.Module.__init__(model)
    model._hf_model_class = _CheckpointClass
    model.config = SimpleNamespace(audio_chunk_length=1.0)
    for name in MODULES:
        setattr(model, name, torch.nn.Linear(HIDDEN, HIDDEN))
    model.audio_avg_pooler = torch.nn.AvgPool1d(1)
    model.audio_encoder_layer = -1
    for name in frozen:
        getattr(model, name).requires_grad_(False)
    return model.train()


def _gradients(model):
    return {
        name: [parameter.grad for parameter in getattr(model, name).parameters()]
        for name in MODULES
    }


def _image_batch(device="cpu"):
    data = {
        "pixel_values": [[torch.randn(2, HIDDEN, device=device)], []],
        "tgt_sizes": [torch.tensor([[1, 2]]), []],
        "image_bound": [torch.tensor([[1, 3]]), torch.empty(0, 2, dtype=torch.long)],
    }
    return data


def test_text_only_batch_gives_trainable_encoders_zero_gradients():
    model = _perception()
    embeddings = torch.randn(2, 6, HIDDEN, requires_grad=True)

    output = model({}, embeddings)
    output.sum().backward()

    assert torch.equal(output, embeddings)
    for name, grads in _gradients(model).items():
        assert all(grad is not None and not grad.any() for grad in grads), name
    assert torch.equal(embeddings.grad, torch.ones_like(embeddings))


def test_image_only_batch_trains_vision_and_gives_audio_zero_gradients():
    model = _perception()
    embeddings = torch.randn(2, 6, HIDDEN, requires_grad=True)

    output = model(_image_batch(), embeddings)
    output.sum().backward()

    gradients = _gradients(model)
    assert all(
        grad is not None and grad.any() for grad in gradients["vpm"] + gradients["resampler"]
    )
    assert all(
        grad is not None and not grad.any()
        for grad in gradients["apm"] + gradients["audio_projection_layer"]
    )


def test_frozen_encoders_are_left_out_of_backward():
    model = _perception(frozen=MODULES)
    embeddings = torch.randn(2, 6, HIDDEN, requires_grad=True)

    output = model({}, embeddings)
    output.sum().backward()

    assert torch.equal(output, embeddings)
    assert all(grad is None for grads in _gradients(model).values() for grad in grads)


@pytest.mark.parametrize("mode", ["eval", "no_grad"])
def test_forwards_without_training_gradients_are_unchanged(mode):
    model = _perception()
    embeddings = torch.randn(2, 6, HIDDEN)
    if mode == "eval":
        model.eval()
        output = model({}, embeddings)
    else:
        with torch.no_grad():
            output = model({}, embeddings)

    assert torch.equal(output, embeddings)
    # No zero contribution ties the output to the encoders' trainable parameters.
    assert not output.requires_grad


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Wraps the perception in Megatron Core's DDP on GPU."
)
class TestOverlappedGradReduceWithAnAbsentModality:
    """Unfrozen encoders keep each bucket's reduction issued when their modality is absent."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_image_then_text_only_steps_finish_gradient_reduction(self):
        from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
        from megatron.core.transformer import TransformerConfig

        config = TransformerConfig(num_attention_heads=1, num_layers=1, hidden_size=HIDDEN)
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=False, overlap_grad_reduce=True
        )
        model = DistributedDataParallel(config, ddp_config, _perception().cuda())

        # The first step records each parameter's gradient count, which must cover every
        # parameter in the bucket; later steps must match it for the bucket to start its
        # reduction, which finish_grad_sync then requires.
        for data in (_image_batch("cuda"), {}, _image_batch("cuda"), {}):
            embeddings = torch.randn(2, 6, HIDDEN, device="cuda", requires_grad=True)
            model(data, embeddings).sum().backward()
            model.finish_grad_sync()
            model.zero_grad_buffer()
