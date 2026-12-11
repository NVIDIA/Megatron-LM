# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Parts of this file are adapted from DeepSeek Engram (engram_demo_v1.py),
# https://github.com/deepseek-ai/Engram at revision fb7f84a21f91223715394a33a1dc24bbfb7f788e,
# licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

import math

import pytest
import torch
import torch.nn.functional as F

from megatron.core.models.engram.config import EngramConfig
from megatron.core.models.engram.engram import Engram, EngramGroupRMSNorm
from megatron.core.models.engram.hashing import build_ngram_hashes

from ._test_utils import make_module_config, make_pg_collection, write_tokenizer_map


def test_mxfp8_table_storage_respects_bf16_layers(tmp_path):
    layer_ids = (1, 2)
    config = EngramConfig(
        global_vocab_sizes=(17, 19),
        layer_ids=layer_ids,
        max_ngram_order=3,
        num_hash_heads=2,
        memory_dim=64,
        kernel_size=4,
        hash_seed=0,
        boundary_token_id=0,
        tokenizer_map_path=str(write_tokenizer_map(tmp_path / "map.json", layer_ids=layer_ids)),
        table_storage="mxfp8",
    )
    model = make_module_config(dtype=torch.bfloat16)
    model.fp8 = "e4m3"
    model.fp8_recipe = "mxfp8"
    model.fp8_param = False
    with pytest.raises(ValueError, match="FP8 primary parameters"):
        Engram(model, config, 1, make_pg_collection())
    model.fp8_param = True
    model.num_layers = 2
    model.first_last_layers_bf16 = True
    model.num_layers_at_start_in_bf16 = 1
    model.num_layers_at_end_in_bf16 = 0
    for layer in layer_ids:
        memory = Engram(model, config, layer, make_pg_collection())
        assert all(table.fp8_storage == (layer == 2) for table in memory.embedding.tables)


def _official_reference(module: Engram, hidden_states: torch.Tensor, input_ids: torch.Tensor):
    hashes = build_ngram_hashes(
        input_ids,
        module.tokenizer_remap,
        module.hash_multipliers,
        module.table_sizes,
        module.engram_config.max_ngram_order,
        module.engram_config.num_hash_heads,
        module.engram_config.hash_boundary_token_id,
    )
    embeddings = torch.cat(
        [
            F.embedding(hashes[..., table_id], table.weight)
            for table_id, table in enumerate(module.embedding.tables)
        ],
        dim=-1,
    )
    streams = hidden_states.transpose(0, 1).view(
        input_ids.shape[0], input_ids.shape[1], module.num_streams, module.hidden_size
    )

    def group_rms_norm(norm, tensor):
        # The paper applies an independent native RMSNorm to each residual stream.
        chunks = tensor.split(module.hidden_size, dim=-1)
        weights = norm.weight.split(module.hidden_size)
        return torch.cat(
            [
                F.rms_norm(chunk, (module.hidden_size,), weight, norm.eps)
                for chunk, weight in zip(chunks, weights)
            ],
            dim=-1,
        )

    key = group_rms_norm(module.key_norm, module.key_projection(embeddings)).view(
        input_ids.shape[0], input_ids.shape[1], module.num_streams, module.hidden_size
    )
    query = group_rms_norm(module.query_norm, streams.flatten(-2)).view_as(streams)
    score = (key * query).sum(dim=-1) / math.sqrt(module.hidden_size)
    score = score.abs().clamp_min(1e-6).sqrt() * score.sign()
    gate = score.sigmoid().unsqueeze(-1)
    value = gate * module.value_projection(embeddings).unsqueeze(2)
    normed = group_rms_norm(module.conv_norm, value.flatten(-2))
    # Official causal convolution: zero history of (kernel_size - 1) * dilation positions,
    # expressed as a symmetric-pad conv truncated to the sequence length.
    convolved = F.conv1d(
        normed.transpose(1, 2),
        module.short_conv.weight,
        padding=module.conv_history_length,
        dilation=module.short_conv.dilation,
        groups=module.short_conv.groups,
    )[..., : input_ids.shape[1]]
    output = value + F.silu(convolved).transpose(1, 2).view_as(value)
    return output.view(input_ids.shape[0], input_ids.shape[1], -1).transpose(0, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="checks CUDA FP32 gate gradients")
def test_paper_gate_gradient_near_orthogonal_inputs():
    """Small positive scores amplify differences in RMSNorm rounding through the square root."""
    key, query = torch.randint(-8, 9, (2, 8), generator=torch.Generator().manual_seed(4)).float()
    query = query - key * (key @ query) / (key @ key) + key * 2**-18
    pair = torch.stack((key, query)).cuda().requires_grad_()
    norm = EngramGroupRMSNorm(8, 8, 1e-5, zero_centered=False, device=pair.device)

    def gate(normalized):
        key, query = normalized.unbind()
        score = (key * query).sum() / math.sqrt(8)
        return (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid()

    expected = torch.stack([F.rms_norm(row, (8,), eps=1e-5) for row in pair])
    (actual_grad,) = torch.autograd.grad(gate(norm(pair)), pair)
    (expected_grad,) = torch.autograd.grad(gate(expected), pair)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=2e-6)


@pytest.mark.parametrize("deterministic_mode", [False, True])
@pytest.mark.parametrize("num_streams", [1, 4])
def test_official_forward_and_backward_math(tmp_path, num_streams, deterministic_mode):
    torch.manual_seed(123)
    artifact = write_tokenizer_map(tmp_path / "map.json", vocab_size=32, layer_ids=(1,))
    config = EngramConfig(
        global_vocab_sizes=(17, 19),
        layer_ids=(1,),
        max_ngram_order=3,
        num_hash_heads=2,
        memory_dim=8,
        kernel_size=4,
        hash_seed=0,
        boundary_token_id=0,
        tokenizer_map_path=str(artifact),
    )
    module = Engram(
        config=make_module_config(num_streams=num_streams, deterministic_mode=deterministic_mode),
        engram_config=config,
        layer_number=1,
        pg_collection=make_pg_collection(),
    )
    assert torch.count_nonzero(module.short_conv.weight) == 0
    with torch.no_grad():
        module.short_conv.weight.normal_(mean=0.0, std=0.03)

    input_ids = torch.tensor([[1, 4, 2, 7], [3, 5, 9, 2]], dtype=torch.int64)
    hidden = torch.randn(4, 2, 8 * num_streams, dtype=torch.float64, requires_grad=True)
    reference_hidden = hidden.detach().clone().requires_grad_(True)
    actual = module(hidden, input_ids)
    expected = _official_reference(module, reference_hidden, input_ids)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)

    parameters = [hidden, *module.parameters()]
    reference_parameters = [reference_hidden, *module.parameters()]
    projection = torch.randn_like(actual)
    actual_grads = torch.autograd.grad((actual * projection).sum(), parameters, retain_graph=True)
    expected_grads = torch.autograd.grad(
        (expected * projection).sum(), reference_parameters, retain_graph=True
    )
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-9, atol=1e-9)
    assert module.embedding.tables[0].weight.is_engram_embedding
    assert not module.embedding.tables[0].weight.allreduce


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(
    "hidden_dtype", [torch.bfloat16, torch.float32], ids=["bf16_hidden", "fp32_hidden"]
)
def test_bf16_parameters_fuse_bf16_and_fp32_hidden_states(tmp_path, hidden_dtype):
    """BF16 parameters take BF16 hidden states and the FP32 ones of fp32_residual_connection.

    The memory is computed in the parameter dtype either way, and the hidden states it is added
    to keep their own. Runs on GPU, where BF16 parameters train.
    """
    torch.manual_seed(123)
    artifact = write_tokenizer_map(tmp_path / "map.json", vocab_size=32, layer_ids=(1,))
    config = EngramConfig(
        global_vocab_sizes=(17, 19),
        layer_ids=(1,),
        max_ngram_order=3,
        num_hash_heads=2,
        memory_dim=8,
        kernel_size=4,
        hash_seed=0,
        boundary_token_id=0,
        tokenizer_map_path=str(artifact),
    )
    module = Engram(
        config=make_module_config(dtype=torch.bfloat16),
        engram_config=config,
        layer_number=1,
        pg_collection=make_pg_collection(),
    )
    with torch.no_grad():
        # A nonzero convolution branch, so the convolution takes part in the gradients.
        module.short_conv.weight.normal_(mean=0.0, std=0.03)
    module.cuda()

    input_ids = torch.tensor([[1, 4, 2, 7], [3, 5, 9, 2]], dtype=torch.int64, device="cuda")
    hidden = torch.randn(4, 2, 8, device="cuda", dtype=hidden_dtype, requires_grad=True)
    memory = module(hidden, input_ids)
    assert memory.dtype == torch.bfloat16
    # What the layers ask for: the hidden states with the memory added, in their own dtype.
    output = module(hidden, input_ids, add_to_hidden_states=True)
    assert output.dtype == hidden_dtype

    output.float().square().sum().backward()
    assert hidden.grad.dtype == hidden_dtype
    assert torch.isfinite(hidden.grad).all()
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_frozen_embedding_keeps_lookup_and_dense_gradients(tmp_path):
    artifact = write_tokenizer_map(tmp_path / "map.json", vocab_size=32, layer_ids=(1,))
    modules = []
    for freeze in (False, True):
        torch.manual_seed(123)
        config = EngramConfig(
            global_vocab_sizes=(17, 19),
            layer_ids=(1,),
            max_ngram_order=3,
            num_hash_heads=2,
            memory_dim=8,
            kernel_size=4,
            hash_seed=0,
            boundary_token_id=0,
            tokenizer_map_path=str(artifact),
            freeze_embedding=freeze,
        )
        module = Engram(
            config=make_module_config(),
            engram_config=config,
            layer_number=1,
            pg_collection=make_pg_collection(),
        )
        with torch.no_grad():
            module.short_conv.weight.normal_(mean=0.0, std=0.03)
        modules.append(module)
    trainable, frozen = modules

    assert all(table.weight.requires_grad for table in trainable.embedding.tables)
    assert not any(table.weight.requires_grad for table in frozen.embedding.tables)
    assert all(
        parameter.requires_grad
        for parameter in frozen.parameters()
        if not getattr(parameter, "is_engram_embedding", False)
    )

    input_ids = torch.tensor([[1, 4, 2, 7], [3, 5, 9, 2]], dtype=torch.int64)
    hidden = torch.randn(4, 2, 8, dtype=torch.float64)
    projection = torch.randn(4, 2, 8, dtype=torch.float64)
    outputs = []
    for module in modules:
        output = module(hidden, input_ids)
        (output * projection).sum().backward()
        outputs.append(output)
    torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)

    for table in frozen.embedding.tables:
        assert table.weight.grad is None
    dense = [
        (name, parameter)
        for name, parameter in trainable.named_parameters()
        if not getattr(parameter, "is_engram_embedding", False)
    ]
    frozen_parameters = dict(frozen.named_parameters())
    for name, parameter in dense:
        torch.testing.assert_close(frozen_parameters[name].grad, parameter.grad, rtol=0, atol=0)
