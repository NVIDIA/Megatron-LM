# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Language models with ``cross_entropy_fusion_impl="linear"`` against the unfused loss.

The fused output layer returns the loss of the main head and of every MTP head without
materializing their logits; the losses and every parameter's gradient must match the model that
projects the logits and scores them.
"""

import copy

import pytest
import torch

from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_mtp_block_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.linear_cross_entropy import LinearCrossEntropyModule
from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

VOCAB, SEQ, BATCH, HIDDEN = 256, 16, 2, 64


@pytest.fixture(autouse=True)
def _teardown():
    yield
    Utils.destroy_model_parallel()
    MTPLossLoggingHelper.tracker = {}


def _config(tp, **kwargs):
    return TransformerConfig(
        num_layers=2,
        hidden_size=HIDDEN,
        num_attention_heads=4,
        use_cpu_initialization=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        # The local layers' torch LayerNorm has no sequence parallelism; the fused loss's own
        # tests cover it.
        tensor_model_parallel_size=tp,
        # muP scales the logits; the fused loss must scale the output layer's input instead.
        use_mup=True,
        mup_base_hidden_size=HIDDEN // 2,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="linear",
        **kwargs,
    )


def _unfused(config):
    config = copy.deepcopy(config)
    config.cross_entropy_loss_fusion = False
    config.cross_entropy_fusion_impl = "native"
    return config


def _batch():
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, VOCAB, (BATCH, SEQ), generator=generator).cuda()
    position_ids = torch.arange(SEQ, device="cuda").repeat(BATCH, 1)
    labels = torch.roll(tokens, -1, dims=-1)
    loss_mask = torch.ones(BATCH, SEQ, device="cuda")
    loss_mask[:, -3:] = 0
    return dict(
        input_ids=tokens,
        position_ids=position_ids,
        attention_mask=None,
        labels=labels,
        loss_mask=loss_mask,
    )


def _loss_and_grads(model, batch):
    model.zero_grad(set_to_none=True)
    loss = model(**batch)
    (loss * batch["loss_mask"]).sum().backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads


def _assert_same(fused, unfused):
    (fused_loss, fused_grads), (loss, grads) = fused, unfused
    torch.testing.assert_close(fused_loss, loss, rtol=1e-4, atol=1e-4)
    assert fused_grads.keys() == grads.keys()
    for name, grad in grads.items():
        torch.testing.assert_close(fused_grads[name], grad, rtol=1e-4, atol=1e-4, msg=name)


@pytest.mark.parametrize("tp", [1, 2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("mtp_num_layers", [None, 2], ids=["no_mtp", "mtp2"])
def test_gpt_model_matches_unfused_loss(tp, mtp_num_layers):
    if Utils.world_size % tp:
        pytest.skip(f"needs a world size divisible by TP={tp}")
    Utils.initialize_model_parallel(tensor_model_parallel_size=tp)
    model_parallel_cuda_manual_seed(123)
    config = _config(tp, mtp_num_layers=mtp_num_layers)
    layer_spec = get_gpt_layer_local_spec()

    def build(config):
        mtp_block_spec = (
            get_gpt_mtp_block_spec(config=config, spec=layer_spec, use_transformer_engine=False)
            if mtp_num_layers
            else None
        )
        return GPTModel(
            config=config,
            transformer_layer_spec=layer_spec,
            mtp_block_spec=mtp_block_spec,
            vocab_size=VOCAB,
            max_sequence_length=SEQ,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).cuda()

    fused = build(config)
    unfused = build(_unfused(config))
    unfused.load_state_dict(fused.state_dict())
    assert (
        isinstance(fused.output_layer, LinearCrossEntropyModule) and fused.fuse_linear_cross_entropy
    )
    assert not unfused.fuse_linear_cross_entropy

    batch = _batch()
    _assert_same(_loss_and_grads(fused, batch), _loss_and_grads(unfused, batch))


def test_hybrid_model_matches_unfused_loss():
    pytest.importorskip("transformer_engine")
    from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
    from megatron.core.models.hybrid.hybrid_model import HybridModel

    Utils.initialize_model_parallel(tensor_model_parallel_size=1)
    model_parallel_cuda_manual_seed(123)
    config = _config(1)

    def build(config):
        return HybridModel(
            config=config,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=VOCAB,
            max_sequence_length=SEQ,
            hybrid_layer_pattern="*-",
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).cuda()

    fused = build(config)
    unfused = build(_unfused(config))
    unfused.load_state_dict(fused.state_dict())
    assert isinstance(fused.output_layer, LinearCrossEntropyModule)

    batch = _batch()
    _assert_same(_loss_and_grads(fused, batch), _loss_and_grads(unfused, batch))
