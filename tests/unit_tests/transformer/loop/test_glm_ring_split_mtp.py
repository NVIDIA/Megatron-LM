# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionInputs
from megatron.core.transformer.transformer_config import TransformerConfig


class Projection(torch.nn.Linear):
    def forward(self, hidden, weight=None, **kwargs):
        return F.linear(hidden, self.weight if weight is None else weight), None


class RecurrentDraft(torch.nn.Linear):
    """Seven applications of one parameter, with the same detach boundary as GLM MTP."""

    @staticmethod
    def prepare_cp_layout(**kwargs):
        kwargs.pop("cp_batch")
        return MultiTokenPredictionInputs(**kwargs)

    def forward(self, hidden_states, **kwargs):
        states = [hidden_states]
        draft = hidden_states.detach()
        for _ in range(7):
            draft = F.linear(draft, self.weight).tanh()
            states.append(draft)
        return torch.cat(states)


@pytest.mark.parametrize("objective", ["cross_entropy", "e2e_tv"])
def test_split_heads_match_colocated_loss_and_gradients(objective):
    def run(split):
        torch.manual_seed(1234)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=4,
            num_attention_heads=1,
            mtp_num_layers=7,
            mtp_loss_type=objective,
            mtp_detach_heads=True,
            mtp_loss_scaling_factor=1.0,
            use_cpu_initialization=True,
        )
        singleton = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
        trunk = torch.randn(16, 1, 4, requires_grad=True)
        model = SimpleNamespace(
            call_mtp_process=True,
            call_post_process=not split,
            training=False,
            config=config,
            share_embeddings_and_output_weights=False,
            embedding=SimpleNamespace(add_position_embedding=False),
            mtp=RecurrentDraft(4, 4, bias=False),
            output_layer=Projection(4, 12, bias=False),
            pg_collection=SimpleNamespace(cp=singleton, dp_cp=singleton),
            tp_group=singleton,
            hybrid_layer_config_list=None,
            _scale_logits=lambda logits: logits,
            compute_language_model_loss=lambda labels, logits: F.cross_entropy(
                logits.transpose(0, 1).transpose(1, 2), labels, reduction="none"
            ),
        )
        labels = torch.randint(0, 12, (1, 16))
        args = dict(
            input_ids=labels,
            position_ids=torch.arange(16)[None],
            labels=labels,
            loss_mask=torch.ones_like(labels),
            attention_mask=None,
        )

        def main_ce(hidden_states, **kwargs):
            return model.compute_language_model_loss(labels, model.output_layer(hidden_states)[0])

        payload = HybridModel.head_loss(model, trunk, None, **args, output_processor=main_ce)
        if split:
            assert payload.shape == (8 * 16, 1, 4)
            edge = payload.detach().requires_grad_()
            model.decoder = SimpleNamespace(input_tensor=edge)
            model.decoder.set_input_tensor = lambda t: setattr(model.decoder, "input_tensor", t)
            model.call_mtp_process, model.call_post_process = False, True
            received = HybridModel._receive_mtp_heads(
                model,
                input_ids=None,
                position_ids=None,
                labels=labels,
                loss_mask=args["loss_mask"],
                mtp_input_mask=None,
                packed_seq_params=None,
                cp_batch=None,
            )
            loss = HybridModel.head_loss(
                model,
                model.decoder.input_tensor,
                None,
                **args,
                output_processor=main_ce,
                received_mtp=received,
            )
            loss.sum().backward()
            assert edge.grad.shape == payload.shape
            payload.backward(edge.grad)
        else:
            loss = payload
            loss.sum().backward()
        gradients = (trunk.grad, model.mtp.weight.grad, model.output_layer.weight.grad)
        assert all(grad.abs().sum() > 0 for grad in gradients)
        return loss, *gradients

    for actual, expected in zip(run(split=True), run(split=False)):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(("size", "flag"), [(4, "loop_ring_split_heads"), (7, "loop_ring_shifted_heads")])
def test_model_and_batch_ownership(monkeypatch, size, flag):
    from megatron.core.transformer import multi_token_prediction as mtp

    monkeypatch.setattr(mtp, "get_pg_rank", lambda group: group.rank())
    monkeypatch.setattr(mtp, "get_pg_size", lambda group: group.size())
    config = SimpleNamespace(
        **{flag: True},
        pipeline_model_parallel_layout=None,
        pipeline_model_parallel_size=size,
        virtual_pipeline_model_parallel_size=3,
        mtp_num_layers=7,
    )
    ranks = [3 + 4 * stage for stage in range(size)]
    assert mtp.get_mtp_ranks(ranks, config) == [ranks[-2]]
    for stage in range(size):
        group = SimpleNamespace(rank=lambda: stage, size=lambda: size)
        for chunk in range(3):
            query = dict(ignore_virtual=False, vp_stage=chunk, vp_size=3, pp_group=group)
            assert mtp.mtp_on_this_rank(config, **query) == ((stage, chunk) == (size - 2, 2))
            assert mtp.get_mtp_num_layers_to_build(config, chunk, stage) == (
                7 if (stage, chunk) == (size - 2, 2) else 0
            )
            assert mtp.mtp_on_this_rank(config, include_loss_stage=True, **query) == (
                stage >= size - 2 and chunk == 2
            )


@pytest.mark.parametrize(("size", "flag"), [(4, "loop_ring_split_heads"), (7, "loop_ring_shifted_heads")])
@pytest.mark.parametrize("role", ["embedding", "interior", "mtp", "loss"])
def test_packed_scheduler_keeps_data_for_split_mtp(size, flag, role, monkeypatch):
    from megatron.core.datasets import data_schedule
    from megatron.core.transformer import multi_token_prediction as mtp

    singleton = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    physical_rank = {"embedding": 0, "interior": size - 3, "mtp": size - 2, "loss": size - 1}[role]
    pipeline = SimpleNamespace(size=lambda: size, rank=lambda: physical_rank)
    monkeypatch.setattr(mtp, "get_pg_rank", lambda group: group.rank())
    monkeypatch.setattr(mtp, "get_pg_size", lambda group: group.size())
    # Run the production packing, stage-field pruning and VPP iterator builder.
    # Each pipeline rank gets the same local document with singleton TP/DP/CP.
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(data_schedule, "broadcast_scalars", lambda values, *args: values)
    monkeypatch.setattr(data_schedule, "get_global_real_seqlen_stats", lambda *args: (8, 64))
    monkeypatch.setattr(
        data_schedule,
        "get_batch_and_global_seqlens",
        lambda it, *args: ([next(it)], [(0, 8)], [0], [0], None),
    )
    monkeypatch.setattr(
        data_schedule, "reroute_samples_to_dcp_ranks", lambda batch, *args, **kwargs: {0: batch[0]}
    )
    tokens = torch.arange(8)
    sample = dict(
        tokens=tokens,
        labels=tokens + 10,
        position_ids=tokens + 20,
        loss_mask=torch.ones_like(tokens),
        padded_seq_len=torch.tensor(8),
        original_seq_len=torch.tensor(8),
    )
    cfg = SimpleNamespace(
        virtual_pipeline_model_parallel_size=3, mtp_num_layers=7, **{flag: True}
    )
    scheduler = data_schedule.DefaultDynamicCPScheduler(16, 1, 1, None)
    iterators, num_microbatches, *_ = scheduler.run(
        [iter([sample]), None, None], 1, singleton, singleton, pipeline, singleton, "cpu", cfg
    )
    assert num_microbatches == 1
    for vp, iterator in enumerate(iterators):
        packed = next(iterator.iterable)
        assert "cu_seqlens" in packed and int(packed["local_cp_size"]) == 1
        expect_tokens = (physical_rank == 0 and vp == 0) or (physical_rank >= size - 2 and vp == 2)
        expect_labels = physical_rank >= size - 2 and vp == 2
        for key in ("tokens", "position_ids"):
            assert (key in packed) is expect_tokens
        for key in ("labels", "loss_mask"):
            assert (key in packed) is expect_labels
        if expect_tokens:
            torch.testing.assert_close(packed["tokens"].flatten(), tokens)
        if expect_labels:
            torch.testing.assert_close(packed["labels"].flatten(), tokens + 10)
