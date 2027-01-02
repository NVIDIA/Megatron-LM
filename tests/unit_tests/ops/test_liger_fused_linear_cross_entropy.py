# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Liger fused linear cross entropy as a GPTModel and HybridModel output processor."""

import sys
from types import SimpleNamespace

import pytest
import torch

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.ops.loss.liger_fused_linear_cross_entropy import LigerFusedLinearCrossEntropy
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import PARAM_READY_CALLBACK_ATTR
from tests.unit_tests.test_utilities import Utils

VOCAB, SEQ, BATCH = 128, 16, 2


def test_requires_fused_linear_symbol(monkeypatch):
    monkeypatch.setitem(sys.modules, "liger_kernel.megatron", SimpleNamespace())
    with pytest.raises(ImportError, match="LigerMegatronFusedLinearCrossEntropy"):
        LigerFusedLinearCrossEntropy()


@pytest.mark.parametrize("chunk_size", [0, -1, True, 0.5])
def test_invalid_chunk_size(chunk_size):
    with pytest.raises(ValueError, match="chunk_size"):
        LigerFusedLinearCrossEntropy(chunk_size)


def _build(model_type, sequence_parallel, tied):
    config = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        tensor_model_parallel_size=2,
        sequence_parallel=sequence_parallel,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=True,
    )
    common = dict(
        config=config,
        vocab_size=VOCAB,
        max_sequence_length=SEQ,
        share_embeddings_and_output_weights=tied,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    if model_type == "gpt":
        spec = get_gpt_layer_with_transformer_engine_spec()
        return GPTModel(transformer_layer_spec=spec, **common).cuda()
    model = HybridModel(hybrid_stack_spec=hybrid_stack_spec, hybrid_layer_pattern="*-", **common)
    return model.cuda()


@pytest.mark.skipif(not torch.cuda.is_available() or Utils.world_size % 2, reason="requires TP2")
@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
@pytest.mark.parametrize("sequence_parallel", [False, True], ids=["no_sp", "sp"])
@pytest.mark.parametrize("model_type", ["gpt", "hybrid"])
def test_matches_native_loss_and_gradients(model_type, sequence_parallel, tied):
    if not hasattr(
        pytest.importorskip("liger_kernel.megatron"), "LigerMegatronFusedLinearCrossEntropy"
    ):
        pytest.skip("requires Liger fused linear cross entropy")

    Utils.initialize_model_parallel(2, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        model = _build(model_type, sequence_parallel, tied)
        generator = torch.Generator().manual_seed(7)
        input_ids = torch.randint(VOCAB, (BATCH, SEQ), generator=generator).cuda()
        labels = torch.randint(VOCAB, (BATCH, SEQ), generator=generator).cuda()
        weights = torch.rand(BATCH, SEQ, generator=generator).cuda()
        weights[weights < 0.25] = 0  # fractional upstream weights with masked-out tokens
        mask = weights > 0
        inputs = dict(
            input_ids=input_ids,
            position_ids=torch.arange(SEQ, device="cuda").expand(BATCH, -1),
            attention_mask=None,
            labels=labels,
            loss_mask=mask.float(),
        )
        embedding, output = model.embedding.word_embeddings.weight, model.output_layer.weight
        params = [embedding] if tied else [embedding, output]

        def run(**kwargs):
            model.zero_grad()
            loss = model(**inputs, **kwargs)
            (loss * weights).sum().backward()
            return loss.detach().float(), [param.grad.float().clone() for param in params]

        native_loss, native_grads = run()
        if not tied:
            # Simulate a separate DDP bucket whose weight is unavailable until its gather finishes.
            ready_weight = output.detach().clone()
            output.detach().fill_(float("nan"))
            setattr(output, PARAM_READY_CALLBACK_ATTR, lambda: output.detach().copy_(ready_weight))

        proc = LigerFusedLinearCrossEntropy(chunk_size=16 if tied else None)
        loss, grads = run(output_processor=proc)

        assert loss.dtype == torch.float32 and loss.is_contiguous()
        torch.testing.assert_close(loss, native_loss, atol=1e-2, rtol=1e-2)
        for grad, native in zip(grads, native_grads, strict=True):
            scale = native.abs().max().item()
            torch.testing.assert_close(grad, native, atol=2e-2 * scale, rtol=2e-2)
    finally:
        Utils.destroy_model_parallel()
