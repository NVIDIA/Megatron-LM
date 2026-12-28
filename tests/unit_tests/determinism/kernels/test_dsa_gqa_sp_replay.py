# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay for DSA-over-GQA training with tensor and sequence parallelism."""

import pytest
import torch

from megatron.core.extensions.transformer_engine import TELinear
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnMaskType, AttnType
from megatron.core.transformer.experimental_attention_variant.dsa_gqa import (
    DSGQAAttentionSubmodules,
    DSGQACoreAttention,
    SimplifiedDSGQAIndexer,
    SimplifiedDSGQAIndexerSubmodules,
)
from megatron.core.transformer.experimental_attention_variant.dsa_min_memory import (
    dsa_dense_indexer_loss,
    dsa_min_memory_gqa_forward_only,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.determinism.kernels.harness import seeded
from tests.unit_tests.test_utilities import Utils


class _SingleRankGroup:
    def size(self) -> int:
        return 1


def _build_config(
    *, tp: int, sequence_parallel: bool, backend: str, sparse_loss: bool
) -> TransformerConfig:
    config = TransformerConfig(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=8,
        num_query_groups=1,
        kv_channels=64,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        bf16=True,
        normalization="RMSNorm",
        add_bias_linear=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        use_cpu_initialization=True,
        tensor_model_parallel_size=tp,
        sequence_parallel=tp > 1 and sequence_parallel,
        experimental_attention_variant="dsa",
        dsa_kernel_backend=backend,
        dsa_indexer_mode="simplified",
        dsa_indexer_n_heads=1,
        dsa_indexer_head_dim=64,
        dsa_indexer_topk=32,
        dsa_indexer_loss_coeff=0.1,
        dsa_indexer_use_sparse_loss=sparse_loss,
    )
    config.rope_type = "rope"
    config.rotary_base = 10000
    config.rotary_percent = 1.0
    return config


def _build_core(
    config: TransformerConfig, pg_collection: ProcessGroupCollection
) -> DSGQACoreAttention:
    submodules = DSGQAAttentionSubmodules(
        indexer=ModuleSpec(
            module=SimplifiedDSGQAIndexer,
            submodules=SimplifiedDSGQAIndexerSubmodules(
                linear_q=ModuleSpec(module=TELinear), linear_k=ModuleSpec(module=TELinear)
            ),
        )
    )
    core = DSGQACoreAttention(
        config=config,
        submodules=submodules,
        layer_number=1,
        attn_mask_type=AttnMaskType.causal,
        attention_type=AttnType.self_attn,
        pg_collection=pg_collection,
    )
    for param in core.parameters():
        param.data = param.data.to(torch.bfloat16)
    return core


@pytest.mark.single_rank
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_dsa_gqa_reference_rope_replays_with_cp_none():
    """Reference DSA-GQA with indexer RoPE works and replays bit-exactly when cp=None."""
    Utils.initialize_model_parallel(1, 1)
    try:
        seeded(19)
        config = _build_config(tp=1, sequence_parallel=False, backend="reference", sparse_loss=True)
        pg_collection = ProcessGroupCollection(tp=_SingleRankGroup(), cp=None)
        core = _build_core(config, pg_collection).cuda().train()

        seq_len, batch_size = 16, 2
        q0 = torch.randn(seq_len, batch_size, 8, 64, device="cuda", dtype=torch.bfloat16)
        k0 = torch.randn(seq_len, batch_size, 1, 64, device="cuda", dtype=torch.bfloat16)
        v0 = torch.randn(seq_len, batch_size, 1, 64, device="cuda", dtype=torch.bfloat16)
        h0 = torch.randn(seq_len, batch_size, 256, device="cuda", dtype=torch.bfloat16)
        grad_out = torch.randn(seq_len, batch_size, 8 * 64, device="cuda", dtype=torch.bfloat16)

        def _run_once():
            core.zero_grad(set_to_none=True)
            q = q0.clone().requires_grad_(True)
            k = k0.clone().requires_grad_(True)
            v = v0.clone().requires_grad_(True)
            out = core(
                q,
                k,
                v,
                attention_mask=None,
                hidden_states=h0,
                use_indexer_rope=True,
                attn_mask_type=AttnMaskType.causal,
            )
            out.backward(grad_out)
            return (
                out.detach().clone(),
                q.grad.detach().clone(),
                k.grad.detach().clone(),
                v.grad.detach().clone(),
                core.indexer.linear_q.weight.grad.detach().clone(),
                core.indexer.linear_k.weight.grad.detach().clone(),
            )

        first = _run_once()
        second = _run_once()
        for a, b in zip(first, second):
            assert torch.equal(a, b)

        # When sequence parallelism is off, forward_qk must not receive the gather_sp kwarg
        # so custom ModuleSpec indexers with the legacy 3-argument signature keep working.
        orig_forward_qk = core.indexer.forward_qk

        def _legacy_forward_qk(hidden_states, use_rope=False, packed_seq_params=None):
            return orig_forward_qk(
                hidden_states, use_rope=use_rope, packed_seq_params=packed_seq_params
            )

        core.indexer.forward_qk = _legacy_forward_qk
        assert torch.equal(_run_once()[0], first[0])
        core.eval()
        with torch.no_grad():
            eval_out = core(
                q0,
                k0,
                v0,
                attention_mask=None,
                hidden_states=h0,
                use_indexer_rope=True,
                attn_mask_type=AttnMaskType.causal,
            )
        assert torch.equal(eval_out, first[0])
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.skipif(Utils.world_size < 2, reason="TP+SP replay needs at least two ranks")
@pytest.mark.parametrize(
    "backend, sparse_loss",
    [
        pytest.param("reference", True, id="reference_sparse"),
        pytest.param("min-memory-torch", True, id="min_mem_torch_sparse"),
        pytest.param("min-memory-triton", True, id="min_mem_triton_sparse"),
        pytest.param("min-memory-triton", False, id="min_mem_triton_dense_loss"),
    ],
)
def test_dsa_gqa_sp_training_replays_bit_exact(backend, sparse_loss):
    """Repeated identical TP2+SP training calls replay outputs and indexer grads bit-exactly."""
    Utils.initialize_model_parallel(2, 1)
    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        if backend == "min-memory-torch":
            torch.use_deterministic_algorithms(True)
        seeded(31)
        model_parallel_cuda_manual_seed(31)
        config = _build_config(
            tp=2, sequence_parallel=True, backend=backend, sparse_loss=sparse_loss
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "cp"])
        core = _build_core(config, pg_collection).cuda().train()

        tp_group = pg_collection.tp
        tp_src = torch.distributed.get_process_group_ranks(tp_group)[0]
        for param in core.parameters():
            torch.distributed.broadcast(param.data, src=tp_src, group=tp_group)

        seq_len, batch_size = 64, 2
        gen = torch.Generator(device="cuda").manual_seed(101 + tp_group.rank())
        q0 = torch.randn(
            seq_len, batch_size, 4, 64, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        k0 = torch.randn(
            seq_len, batch_size, 1, 64, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        v0 = torch.randn(
            seq_len, batch_size, 1, 64, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        h_shard = torch.randn(
            seq_len // 2, batch_size, 256, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        grad_out = torch.randn(
            seq_len, batch_size, 4 * 64, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        torch.distributed.broadcast(k0, src=tp_src, group=tp_group)
        torch.distributed.broadcast(v0, src=tp_src, group=tp_group)

        def _run_once():
            core.zero_grad(set_to_none=True)
            q = q0.clone().requires_grad_(True)
            k = k0.clone().requires_grad_(True)
            v = v0.clone().requires_grad_(True)
            out = core(
                q,
                k,
                v,
                attention_mask=None,
                hidden_states=h_shard,
                use_indexer_rope=True,
                attn_mask_type=AttnMaskType.causal,
            )
            out.backward(grad_out)
            return {
                "out": out.detach().clone(),
                "dq": q.grad.detach().clone(),
                "dk": k.grad.detach().clone(),
                "dv": v.grad.detach().clone(),
                "dlinear_q": core.indexer.linear_q.weight.grad.detach().clone(),
                "dlinear_k": core.indexer.linear_k.weight.grad.detach().clone(),
            }

        first = _run_once()
        second = _run_once()

        # Forward output and query grad are bit-exact on every backend.
        for key in ("out", "dq"):
            assert torch.equal(first[key], second[key]), f"{backend} replay mismatch on {key}"

        if backend in ("reference", "min-memory-torch"):
            for key in ("dk", "dv", "dlinear_q", "dlinear_k"):
                assert torch.equal(first[key], second[key]), f"{backend} replay mismatch on {key}"
        elif not sparse_loss:
            # Dense indexer loss has no scatter atomics, so both indexer grads replay bit-exactly.
            for key in ("dlinear_q", "dlinear_k"):
                assert torch.equal(first[key], second[key]), f"{backend} replay mismatch on {key}"
            for key in ("dk", "dv"):
                torch.testing.assert_close(first[key], second[key], rtol=1e-2, atol=1e-3)
        else:
            # Sparse min-memory Triton accumulates teacher/selected-score/KV grads with atomic_add.
            for key in ("dk", "dv", "dlinear_q", "dlinear_k"):
                torch.testing.assert_close(first[key], second[key], rtol=1e-2, atol=1e-3)

        if backend == "min-memory-triton" and not sparse_loss:
            # Direct dense indexer loss + forward-only SP eval replay bit-exactly end-to-end.
            def _run_dense_loss():
                core.zero_grad(set_to_none=True)
                loss = dsa_dense_indexer_loss(
                    query=q0,
                    key=k0,
                    hidden_states=h_shard,
                    indexer=core.indexer,
                    softmax_scale=core.softmax_scale,
                    loss_coeff=0.1,
                    use_indexer_rope=True,
                    use_triton=True,
                    sequence_parallel=True,
                )
                loss.backward()
                return (
                    loss.detach().clone(),
                    core.indexer.linear_q.weight.grad.detach().clone(),
                    core.indexer.linear_k.weight.grad.detach().clone(),
                )

            for a, b in zip(_run_dense_loss(), _run_dense_loss()):
                assert torch.equal(a, b)

            with torch.no_grad():
                eval_a = dsa_min_memory_gqa_forward_only(
                    query=q0,
                    key=k0,
                    value=v0,
                    hidden_states=h_shard,
                    indexer=core.indexer,
                    softmax_scale=core.softmax_scale,
                    use_indexer_rope=True,
                    use_triton=True,
                    sequence_parallel=True,
                )
                eval_b = dsa_min_memory_gqa_forward_only(
                    query=q0,
                    key=k0,
                    value=v0,
                    hidden_states=h_shard,
                    indexer=core.indexer,
                    softmax_scale=core.softmax_scale,
                    use_indexer_rope=True,
                    use_triton=True,
                    sequence_parallel=True,
                )
            assert torch.equal(eval_a, eval_b)
    finally:
        torch.use_deterministic_algorithms(prev_det)
        Utils.destroy_model_parallel()
