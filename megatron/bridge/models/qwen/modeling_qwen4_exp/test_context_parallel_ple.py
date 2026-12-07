# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Qwen PLE dense/packed CP gradients, meta initialization and frozen EP checkpoint rows."""

from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp

from megatron.bridge.models.qwen.modeling_qwen4_exp.context_parallel import ContextParallelLayout
from megatron.bridge.models.qwen.modeling_qwen4_exp.gated_residual import (
    GatedResidualHyperConnection,
)
from megatron.bridge.models.qwen.modeling_qwen4_exp.per_layer_embedding import PerLayerEmbedding
from megatron.core.distributed.fsdp.mcore_adapter_v2 import _materialize_owned_meta_modules
from megatron.training.checkpointing import preprocess_fsdp_dtensor_state_dict


def _config():
    return SimpleNamespace(
        qwen4_long_context=True,
        ple_layer_ids=[1],
        hidden_size=4,
        mhc_num_residual_streams=2,
        mhc_gated_residual_rank=2,
        layernorm_epsilon=1e-6,
        ple_embed_dim=4,
        ple_ngram_size=3,
        ple_heads_per_ngram=1,
        ple_eos_token_id=0,
        ple_ngram_vocab_size_base=17,
        ple_ngram_vocab_divisible_by=4,
        ple_unigram_vocab_size=32,
        ple_seed=1234,
        ple_conv_kernel_size=4,
        params_dtype=torch.float32,
        ple_embedding_sharding="ep",
        ple_freeze_ngram_embeddings=True,
        sequence_parallel=False,
        init_method=torch.nn.init.zeros_,
        use_cpu_initialization=True,
        perform_initialization=True,
        init_method_std=0.1,
        expert_tensor_parallel_size=1,
        gated_linear_unit=False,
        num_moe_experts=None,
    )


def _compare_ple(single, parallel, group, cu):
    torch.manual_seed(19)
    tokens = torch.randint(1, 32, (1 if cu is not None else 2, 48))
    tokens[:, 11] = 0  # EOS inside an n-gram straddling a zigzag boundary.
    layout = ContextParallelLayout.from_global(tokens.shape[1], cu, group, tokens.device)
    single.prepare(tokens, cu)
    parallel.prepare(tokens, cu)
    torch.testing.assert_close(parallel._ngram_ids, single._ngram_ids[:, layout.indices])

    x = torch.randn(48, tokens.shape[0], 8).requires_grad_()
    local = x.detach()[layout.indices].requires_grad_()
    ref = single(x)
    actual = parallel(local)
    torch.testing.assert_close(actual, ref[layout.indices], rtol=2e-5, atol=2e-6)
    dy = torch.randn_like(ref)
    ref.backward(dy)
    actual.backward(dy[layout.indices])
    torch.testing.assert_close(local.grad, x.grad[layout.indices], rtol=2e-5, atol=2e-6)
    for name, param in parallel.named_parameters():
        dist.all_reduce(param.grad, group=group)
        torch.testing.assert_close(
            param.grad, single.get_parameter(name).grad, rtol=3e-5, atol=4e-6
        )
    single.zero_grad(set_to_none=True)
    parallel.zero_grad(set_to_none=True)


def _worker(rank, path):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{path}/init")
    try:
        singleton = [dist.new_group([r]) for r in range(2)][rank]
        world = dist.group.WORLD
        cfg = _config()
        own = SimpleNamespace(cp=singleton, tp=singleton, ep=singleton, expt_dp=world)
        both = SimpleNamespace(cp=world, tp=singleton, ep=world, expt_dp=singleton)
        torch.manual_seed(123)
        single = PerLayerEmbedding(cfg, 1, pg_collection=own)
        cfg.init_model_with_meta_device = True
        with torch.device("meta"):
            parallel = PerLayerEmbedding(cfg, 1, pg_collection=both)
        _materialize_owned_meta_modules(parallel, torch.device("cpu"))
        assert all(not buffer.is_meta for buffer in parallel.buffers())
        with torch.no_grad():
            single.conv1d.weight.normal_(std=0.3)
            for name, param in parallel.named_parameters():
                param.copy_(single.get_parameter(name))
            whole = single.ple_embedding.ngram_embedding
            part = parallel.ple_embedding.ngram_embedding
            rows = torch.arange(whole.weight.numel()).view_as(whole.weight).float() / 17
            whole.load_state_dict({"weight": rows})
            part.load_state_dict({"weight": rows})
        assert "weight" in dict(part.named_buffers()) and not list(part.parameters())
        _compare_ple(single, parallel, world, None)
        _compare_ple(single, parallel, world, torch.tensor([0, 8, 48], dtype=torch.int32))

        # Use the same model-side state dict and preprocessing as the training checkpoint writer.
        def dcp_state(module):
            return preprocess_fsdp_dtensor_state_dict(cfg, {"model": module.state_dict()}, module)

        ckpt = str(Path(path) / "checkpoint")
        dcp.save(dcp_state(part), checkpoint_id=ckpt)
        for module in (part, whole):  # Same EP, then reshard to EP=1 on each replica.
            module.weight.fill_(-1)
            state = dcp_state(module)
            dcp.load(state, checkpoint_id=ckpt)
            module.load_state_dict(state["model"], strict=True)
            torch.testing.assert_close(module.weight, rows[module.row_start : module.row_end])
    finally:
        dist.destroy_process_group()


def test_cp_ple_gradients_and_ep_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    mp.spawn(_worker, args=(str(tmp_path),), nprocs=2)


def test_gated_residual_materializes_zero_norm_and_finite_projections():
    with torch.device("meta"):
        owner = GatedResidualHyperConnection(_config())
    _materialize_owned_meta_modules(owner, torch.device("cpu"))
    assert owner.hc_norm.weight.count_nonzero() == 0
    assert all(torch.isfinite(p).all() for p in owner.parameters())
    assert owner.input_mix_weight_down.weight.count_nonzero() > 0
