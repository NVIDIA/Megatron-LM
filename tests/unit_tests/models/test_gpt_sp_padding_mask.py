# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import MethodType, SimpleNamespace

import pytest
import torch

from megatron.core.models.gpt.gpt_model import GPTModel


class _RecordingDecoder:
    def __init__(self, input_tensor=None):
        self.input_tensor = input_tensor
        self.last_kwargs = None

    def __call__(self, **kwargs):
        self.last_kwargs = kwargs
        hidden = kwargs['hidden_states']
        return hidden if hidden is not None else self.input_tensor


class _RecordingMTP:
    def __init__(self):
        self.last_kwargs = None

    def __call__(self, **kwargs):
        self.last_kwargs = kwargs
        return kwargs['hidden_states']


def _make_model(*, pre_process: bool, tp_group, input_tensor=None, sharded_hidden=None):
    decoder = _RecordingDecoder(input_tensor=input_tensor)
    mtp = _RecordingMTP()
    model = SimpleNamespace(
        config=SimpleNamespace(
            fine_grained_activation_offloading=False,
            moe_paged_stash=False,
            sequence_parallel=True,
            multi_latent_attention=False,
            freeze_base_model_for_mtp=False,
            mtp_num_layers=1,
        ),
        pre_process=pre_process,
        post_process=False,
        mtp_process=True,
        position_embedding_type='none',
        share_embeddings_and_output_weights=False,
        pg_collection=SimpleNamespace(tp=tp_group),
        embedding=None,
        decoder=decoder,
        mtp=mtp,
    )
    if sharded_hidden is not None:
        model.embedding = lambda **_kwargs: sharded_hidden
        model.embedding.scatter_to_sequence_parallel = True
    model._preprocess = MethodType(GPTModel._preprocess, model)
    model._postprocess = MethodType(GPTModel._postprocess, model)
    return model, decoder, mtp


@pytest.mark.internal
@pytest.mark.single_rank
@pytest.mark.parametrize(
    'entry_mode', ['pre_process', 'later_pp_stage', 'precomputed_decoder_input']
)
@pytest.mark.parametrize('tp_rank', [0, 1])
def test_gpt_forward_shards_padding_mask_for_decoder_and_mtp(monkeypatch, entry_mode, tp_rank):
    tp_group = object()
    scattered_groups = []

    def fake_scatter(tensor, group=None):
        scattered_groups.append(group)
        return tensor.chunk(2, dim=0)[tp_rank].contiguous()

    monkeypatch.setattr(
        'megatron.core.models.gpt.gpt_model.tensor_parallel.scatter_to_sequence_parallel_region',
        fake_scatter,
    )

    sharded_hidden = torch.randn(4, 2, 8)
    model, decoder, mtp = _make_model(
        pre_process=(entry_mode == 'pre_process'),
        tp_group=tp_group,
        input_tensor=sharded_hidden if entry_mode == 'later_pp_stage' else None,
        sharded_hidden=sharded_hidden,
    )

    padding_mask = torch.tensor(
        [
            [False, False, False, True, False, True, True, True],
            [False, True, False, False, True, False, True, True],
        ],
        dtype=torch.bool,
    )

    GPTModel.forward(
        model,
        input_ids=torch.arange(16).reshape(2, 8),
        position_ids=torch.arange(8).unsqueeze(0).expand(2, -1),
        attention_mask=None,
        decoder_input=sharded_hidden if entry_mode == 'precomputed_decoder_input' else None,
        padding_mask=padding_mask,
    )

    expected_shard = padding_mask.chunk(2, dim=1)[tp_rank]
    assert scattered_groups == [tp_group]
    assert torch.equal(decoder.last_kwargs['padding_mask'], expected_shard)
    assert torch.equal(mtp.last_kwargs['padding_mask'], expected_shard)


@pytest.mark.internal
@pytest.mark.single_rank
@pytest.mark.parametrize('entry_mode', ['later_pp_stage', 'precomputed_decoder_input'])
def test_gpt_forward_preserves_presharded_padding_mask(monkeypatch, entry_mode):
    def fail_if_scattered(*_args, **_kwargs):
        raise AssertionError('scatter_to_sequence_parallel_region must not run on sharded mask')

    monkeypatch.setattr(
        'megatron.core.models.gpt.gpt_model.tensor_parallel.scatter_to_sequence_parallel_region',
        fail_if_scattered,
    )

    sharded_hidden = torch.randn(4, 1, 8)
    model, decoder, mtp = _make_model(
        pre_process=False,
        tp_group=object(),
        input_tensor=sharded_hidden if entry_mode == 'later_pp_stage' else None,
    )

    presharded_mask = torch.tensor([[False, False, True, True]], dtype=torch.bool)
    GPTModel.forward(
        model,
        input_ids=torch.arange(8).unsqueeze(0),
        position_ids=torch.arange(8).unsqueeze(0),
        attention_mask=None,
        decoder_input=sharded_hidden if entry_mode == 'precomputed_decoder_input' else None,
        padding_mask=presharded_mask,
    )

    assert decoder.last_kwargs['padding_mask'] is presharded_mask
    assert mtp.last_kwargs['padding_mask'] is presharded_mask
