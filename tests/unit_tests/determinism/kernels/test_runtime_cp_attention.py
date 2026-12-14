# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay attention across activation offload and runtime CP transitions.

Comparisons are bit-exact for repeated execution at the *same* CP size, including after
intervening microbatches with other CP sizes. Different reduction topologies are not
required to produce identical bits. The real RoPE, TE attention, and projection kernels
run here; no compute kernel is mocked. Offload replays also compare against resident
execution across warmup and steady state for supported Q/K input layouts.
"""

from contextlib import contextmanager

import pytest
import torch

from megatron.core.packed_seq_params import PackedSeqParams
from tests.unit_tests.context_parallel.runtime.replay_test_utils import _zigzag_shard
from tests.unit_tests.determinism.kernels.harness import (
    assert_module_replays_bit_exact,
    assert_replays_bit_exact,
    bytes_equal,
    seeded,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("backend", ["local", "te"])
def test_cross_attention_explicit_tp_replays_bit_exact(backend):
    """Replay Q/KV gathers and their backward on TP groups distinct from the MPU grid."""
    from megatron.core import parallel_state
    from megatron.core.hyper_comm_grid import HyperCommGrid
    from megatron.core.models.T5.t5_spec import (
        decoder_model_with_local_spec,
        decoder_model_with_transformer_engine_default_spec,
    )
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.attention import CrossAttention
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.transformer_config import TransformerConfig
    from tests.unit_tests.test_utilities import Utils

    if Utils.world_size < 4 or Utils.world_size % 2:
        pytest.skip("crossed TP2 groups require an even world size of at least four")
    if backend == "te":
        pytest.importorskip("transformer_engine")
        spec = decoder_model_with_transformer_engine_default_spec()
    else:
        spec = decoder_model_with_local_spec()

    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    grid = HyperCommGrid([Utils.world_size // 2, 2, 1], ["dp", "tp", "cp"])
    try:
        groups = ProcessGroupCollection(tp=grid.create_pg("tp"), cp=grid.create_pg("cp"))
        tp_ranks = torch.distributed.get_process_group_ranks(groups.tp)
        assert tp_ranks != torch.distributed.get_process_group_ranks(
            parallel_state.get_tensor_model_parallel_group()
        )
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            tensor_model_parallel_size=2,
            sequence_parallel=True,
            gradient_accumulation_fusion=False,
            add_bias_linear=False,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            deterministic_mode=True,
        )
        attention = CrossAttention(
            config,
            spec.submodules.cross_attention.submodules,
            layer_number=1,
            attn_mask_type=AttnMaskType.no_mask,
            pg_collection=groups,
        ).cuda()
        # Replicas carry different sequences; each TP rank receives its own sequence shard.
        seeded(1000 + min(tp_ranks))

        def local_input(sequence_length):
            full = torch.randn(sequence_length, 2, config.hidden_size, device="cuda")
            return full.chunk(2, dim=0)[groups.tp.rank()].contiguous().requires_grad_()

        _, gradients = assert_module_replays_bit_exact(
            attention,
            dict(
                hidden_states=local_input(64), key_value_states=local_input(96), attention_mask=None
            ),
            replays=3,
            contention=True,
            what=f"{backend} cross attention with explicit TP",
        )
        assert "in.hidden_states" in gradients and "in.key_value_states" in gradients
        assert any("linear_q.weight" in name for name in gradients)
        assert any("linear_kv.weight" in name for name in gradients)
    finally:
        torch.cuda.synchronize()
        grid.destroy()
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("cp_size", [1, 2, 4])
@pytest.mark.single_rank
def test_zigzag_shard_preserves_each_packed_sequence(cp_size):
    """CPU check of the test input layout, including unequal sequence lengths."""
    lengths = (16, 24)
    tokens = torch.arange(sum(lengths)).view(-1, 1, 1)
    shards = [_zigzag_shard(tokens, lengths, cp_size, rank) for rank in range(cp_size)]
    assert torch.equal(torch.cat(shards).flatten().sort().values, tokens.flatten())
    for rank, shard in enumerate(shards):
        offset = 0
        for length, local in zip(lengths, shard.split([n // cp_size for n in lengths])):
            chunk = length // (2 * cp_size)
            front = tokens[offset + rank * chunk : offset + (rank + 1) * chunk]
            back = tokens[offset + length - (rank + 1) * chunk : offset + length - rank * chunk]
            assert torch.equal(local, torch.cat((front, back)))
            offset += length


@contextmanager
def _runtime_cp_groups():
    """Create every subgroup in a consistent global order, then release local handles."""
    groups = {}
    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    try:
        for size in (1, 2, 4):
            for first in range(0, world_size, size):
                ranks = list(range(first, first + size))
                group = torch.distributed.new_group(ranks)
                if rank in ranks:
                    groups[size] = group
        yield groups
    finally:
        torch.cuda.synchronize()
        for group in reversed(list(groups.values())):
            torch.distributed.destroy_process_group(group)


def _assert_same_replay(reference, actual):
    """Compare outputs and all gradients, including their raw bit patterns."""
    for expected, observed in zip(reference, actual):
        assert expected.keys() == observed.keys()
        for name in expected:
            assert bytes_equal(expected[name], observed[name]), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Transformer Engine")
@pytest.mark.parametrize("fraction", [0.5, 1.0])
@pytest.mark.parametrize("input_layout", ["qk_norm", "rope"])
@pytest.mark.single_rank
def test_core_attention_offload_replays_bit_exact(input_layout, fraction, monkeypatch):
    """Unpacked attention inputs must replay across warmup and steady-state offload."""
    from megatron.core.extensions.transformer_engine import HAVE_TE

    if not HAVE_TE:
        pytest.skip("requires Transformer Engine")

    from transformer_engine.pytorch.attention.dot_product_attention import (
        dot_product_attention as te_dpa,
    )

    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
        FineGrainedActivationOffloadingInterface as off_interface,
    )
    from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
        PipelineOffloadManager,
    )
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.transformer_config import TransformerConfig
    from tests.unit_tests.test_utilities import Utils

    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    monkeypatch.setattr(
        te_dpa, "_attention_backends", dict(te_dpa._attention_backends, attention_params=None)
    )
    Utils.initialize_model_parallel()
    off_interface.reset_instance()
    try:
        model_parallel_cuda_manual_seed(123)
        seeded()
        qk_norm = input_layout == "qk_norm"

        def build_model(offload):
            config = TransformerConfig(
                num_layers=3,
                hidden_size=256,
                num_attention_heads=4,
                bf16=True,
                params_dtype=torch.bfloat16,
                attention_backend=AttnBackend.fused,
                attention_dropout=0.0,
                hidden_dropout=0.0,
                qk_layernorm=qk_norm,
                deterministic_mode=True,
                fine_grained_activation_offloading=offload,
                offload_modules=["core_attn", "attn_proj"] if offload else None,
                activation_offload_fraction=fraction,
                min_offloaded_tensor_size=1024,
            )
            return (
                GPTModel(
                    config,
                    get_gpt_layer_with_transformer_engine_spec(qk_layernorm=qk_norm),
                    vocab_size=512,
                    max_sequence_length=512,
                    position_embedding_type="learned_absolute" if qk_norm else "rope",
                )
                .cuda()
                .bfloat16()
            )

        inputs = dict(
            input_ids=torch.arange(512, device="cuda").unsqueeze(0),
            position_ids=torch.arange(512, device="cuda").unsqueeze(0),
            attention_mask=None,
        )
        baseline = build_model(False)
        reference = assert_module_replays_bit_exact(baseline, inputs, replays=2)
        model = build_model(True)
        model.load_state_dict(baseline.state_dict())
        del baseline
        # Each replay is a new iteration: the first discovers groups, subsequent
        # iterations apply the fraction and reserve the per-module margin groups.
        model.register_forward_pre_hook(lambda _module, _args: off_interface.reset())
        actual = assert_module_replays_bit_exact(
            model,
            inputs,
            replays=3,
            contention=True,
            what=f"core attention offload {input_layout}, fraction={fraction}",
        )
        _assert_same_replay(reference, actual)
        assert actual[1], "must compare parameter gradients as well as logits"
        assert te_dpa._attention_backends["use_fused_attention"]
        assert PipelineOffloadManager.get_instance().offload_summary_total_bytes > 0
    finally:
        torch.cuda.synchronize()
        off_interface.reset_instance()
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Transformer Engine")
@pytest.mark.parametrize("build_cp_size", [1, 2])
@pytest.mark.parametrize("fused_rope", [False, True])
def test_packed_attention_runtime_cp_replays(build_cp_size, fused_rope, monkeypatch):
    """Replay real CP1/2/4 forward/backward across topology changes and a failed forward."""
    from megatron.core.extensions.transformer_engine import HAVE_TE

    if not HAVE_TE:
        pytest.skip("requires Transformer Engine")

    from transformer_engine.pytorch.attention.dot_product_attention import (
        dot_product_attention as te_dpa,
    )

    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_submodules,
    )
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.attention import SelfAttention
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.transformer_config import TransformerConfig
    from tests.unit_tests.test_utilities import Utils

    if Utils.world_size < 4 or Utils.world_size % 4:
        pytest.skip("runtime CP4 replay requires a world size divisible by four")

    Utils.initialize_model_parallel(context_parallel_size=build_cp_size)
    try:
        model_parallel_cuda_manual_seed(123)
        seeded()
        monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
        monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
        monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        # TE caches backend selection; a preceding test may have chosen another backend.
        monkeypatch.setattr(
            te_dpa,
            "_attention_backends",
            {
                "attention_params": None,
                "use_flash_attention": None,
                "flash_attention_backend": None,
                "use_fused_attention": None,
                "fused_attention_backend": None,
                "use_unfused_attention": None,
                "backend_selection_requires_update": False,
            },
        )
        monkeypatch.setattr(TEDotProductAttention, "cp_stream", None)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=512,
            num_attention_heads=4,
            num_query_groups=2,
            kv_channels=128,
            context_parallel_size=build_cp_size,
            cp_comm_type="p2p",
            bf16=True,
            params_dtype=torch.bfloat16,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            add_bias_linear=False,
            apply_rope_fusion=fused_rope,
            deterministic_mode=True,
        )
        module = SelfAttention(
            config,
            get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp']),
        ).cuda()
        build_group = module.pg_collection.cp
        core = module.core_attention
        assert isinstance(core, TEDotProductAttention)
        original_te_group = core.cp_group
        original_te_ranks = core.cp_global_ranks

        def assert_restored():
            assert module.pg_collection.cp is build_group
            assert core.cp_group is original_te_group
            assert core.cp_global_ranks == original_te_ranks

        lengths = (1536, 2560)  # Both divisible by 2 * CP4; no padding ambiguity.
        hidden = torch.randn(
            sum(lengths), 1, config.hidden_size, device="cuda", dtype=torch.bfloat16
        )
        cu_seqlens = torch.tensor([0, lengths[0], sum(lengths)], device="cuda", dtype=torch.int32)
        rotary = RotaryEmbedding(
            kv_channels=config.kv_channels, rotary_percent=1.0, cp_group=build_group
        )(max(lengths), packed_seq=True)
        references = {}
        with _runtime_cp_groups() as groups:
            # None exercises the legacy build-time path before and after runtime overrides.
            for runtime_size in (None, 1, 2, 4, 2, 1, None):
                group = build_group if runtime_size is None else groups[runtime_size]
                packed = PackedSeqParams(
                    qkv_format="thd",
                    cu_seqlens_q=cu_seqlens,
                    cu_seqlens_kv=cu_seqlens,
                    cu_seqlens_q_padded=cu_seqlens,
                    cu_seqlens_kv_padded=cu_seqlens,
                    max_seqlen_q=max(lengths),
                    max_seqlen_kv=max(lengths),
                    local_cp_size=runtime_size,
                    cp_group=None if runtime_size is None else group,
                    tp_cp_group=None if runtime_size is None else group,
                )
                local = _zigzag_shard(hidden, lengths, group.size(), group.rank())
                inputs = dict(
                    hidden_states=local.detach().requires_grad_(True),
                    attention_mask=None,
                    rotary_pos_emb=rotary,
                    packed_seq_params=packed,
                )
                result = assert_module_replays_bit_exact(
                    module,
                    inputs,
                    replays=3,
                    contention=True,
                    what=f"packed attention build CP{build_cp_size}, runtime CP{runtime_size}",
                )
                assert_restored()
                assert packed.tp_cp_group is (None if runtime_size is None else group)
                assert "in.hidden_states" in result[1]
                assert any("linear_qkv" in name for name in result[1])
                assert any("linear_proj" in name for name in result[1])
                for tensors in result:
                    assert all(torch.isfinite(t).all() for t in tensors.values())
                if runtime_size in references:
                    _assert_same_replay(references[runtime_size], result)
                else:
                    references[runtime_size] = result

                if runtime_size == 4:
                    assert isinstance(TEDotProductAttention.cp_stream, torch.cuda.Stream)

                    def fail_after_binding(*args, **kwargs):
                        assert core.cp_group is group
                        raise RuntimeError("synthetic failure after runtime CP binding")

                    with monkeypatch.context() as patch:
                        patch.setattr(core, "_forward", fail_after_binding)
                        with pytest.raises(RuntimeError, match="synthetic failure"):
                            module(**inputs)
                    assert_restored()
                    recovered = assert_module_replays_bit_exact(
                        module, inputs, replays=2, contention=True, what="after CP forward failure"
                    )
                    _assert_same_replay(result, recovered)
                    assert_restored()
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and flash-attn")
@pytest.mark.parametrize("flash_attention_version", [2, 4])
@pytest.mark.parametrize("path", ["prefill", "decode"])
@pytest.mark.single_rank
def test_flash_decode_dispatch_config_softmax_scale_replays(path, flash_attention_version):
    """The dynamic-inference attention dispatch honors config.softmax_scale deterministically.

    The KV sequences are long enough for FlashAttention-4's split-KV heuristic to engage, which
    the dispatch must keep off where FA4 cannot split KV (Hopper).
    """
    from megatron.core.transformer import attention as attention_module

    if flash_attention_version == 2 and (
        attention_module.flash_attn_varlen_func is None
        or attention_module.flash_attn_with_kvcache is None
    ):
        pytest.skip("requires flash-attn")
    if flash_attention_version == 4 and not attention_module.HAVE_FA4:
        pytest.skip("requires FlashAttention-4")

    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_submodules,
    )
    from megatron.core.transformer.attention import SelfAttention
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.transformer_config import TransformerConfig
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel()
    try:
        seeded()
        heads, kv_heads, head_dim = 4, 2, 128
        config = TransformerConfig(
            num_layers=1,
            hidden_size=heads * head_dim,
            num_attention_heads=heads,
            num_query_groups=kv_heads,
            kv_channels=head_dim,
            bf16=True,
            params_dtype=torch.bfloat16,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            add_bias_linear=False,
            softmax_scale=0.25,  # Not 1/sqrt(head_dim): the choice must be observable.
            # Pin the version so every environment replays the same kernel.
            flash_attention_version=flash_attention_version,
        )
        submodules = get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules
        module = SelfAttention(
            config, submodules, layer_number=1, attn_mask_type=AttnMaskType.causal
        ).cuda()
        module.eval()
        scale_probe = torch.empty(1, heads, head_dim, device="cuda")
        assert module.get_softmax_scale(scale_probe) == 0.25

        # Paged KV cache: two requests with 600 and 700 cached tokens, past the four 128-token
        # tiles beyond which FlashAttention-4 splits the KV sequence. Flash-attn requires the
        # block size to be divisible by 256, so each request gets three 256-token pages.
        page_size, pages_per_request = 256, 3
        num_pages = 2 * pages_per_request
        lengths_k = (600, 700)
        inputs = dict(
            k=torch.randn(
                num_pages, page_size, kv_heads, head_dim, device="cuda", dtype=torch.bfloat16
            ),
            v=torch.randn(
                num_pages, page_size, kv_heads, head_dim, device="cuda", dtype=torch.bfloat16
            ),
            cu_seqlens_k=torch.tensor(
                [0, lengths_k[0], sum(lengths_k)], device="cuda", dtype=torch.int32
            ),
            seqlens_k=torch.tensor(lengths_k, device="cuda", dtype=torch.int32),
            block_table=torch.arange(num_pages, device="cuda", dtype=torch.int32).view(
                2, pages_per_request
            ),
            max_seqlen_k=max(lengths_k),
        )
        if path == "prefill":
            tokens_per_request = 8
            inputs.update(
                # q: [total_tokens, 1, heads, head_dim] — squeezed to [total, heads, head_dim].
                q=torch.randn(
                    2 * tokens_per_request, 1, heads, head_dim, device="cuda", dtype=torch.bfloat16
                ),
                cu_seqlens_q=torch.tensor(
                    [0, tokens_per_request, 2 * tokens_per_request],
                    device="cuda",
                    dtype=torch.int32,
                ),
                max_seqlen_q=tokens_per_request,
            )
            is_decode_only = False
        else:
            inputs.update(
                # q: [num_requests * tokens_per_request, 1, heads, head_dim] with one token each.
                q=torch.randn(2, 1, heads, head_dim, device="cuda", dtype=torch.bfloat16),
                cu_seqlens_q=torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32),
                max_seqlen_q=1,
            )
            is_decode_only = True

        def fn(**call):
            return module.flash_decode_and_prefill(**call, is_decode_only=is_decode_only)

        scaled = assert_replays_bit_exact(
            fn,
            inputs,
            replays=3,
            backward=False,
            contention=True,
            what=f"flash_decode_and_prefill[{path}, config softmax_scale]",
        )
        assert torch.isfinite(scaled[0]["out"]).all()

        # Drop back to the default scale; the kernel output must change, proving the config-driven
        # value actually reached the kernel.
        module.config.softmax_scale = None
        assert module.get_softmax_scale(scale_probe) == head_dim**-0.5
        default = assert_replays_bit_exact(
            fn,
            inputs,
            replays=2,
            backward=False,
            what=f"flash_decode_and_prefill[{path}, default softmax_scale]",
        )
        assert not bytes_equal(scaled[0]["out"], default[0]["out"])
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and flash-attn")
@pytest.mark.parametrize("softmax_type", ["off-by-one", "learnable"])
def test_mla_flash_prefill_dispatch_sink_offset_replays(softmax_type):
    """The sink offset MLA hands to the dynamic-inference dispatch is applied deterministically."""
    from megatron.core.transformer import attention as attention_module
    from megatron.core.utils import is_te_min_version

    if attention_module.flash_attn_varlen_func is None:
        pytest.skip("requires flash-attn")
    if not is_te_min_version("2.8.0"):
        pytest.skip("softmax_type requires Transformer Engine >= 2.8.0")

    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_submodules,
    )
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.multi_latent_attention import MLASelfAttention
    from megatron.core.transformer.transformer_config import MLATransformerConfig
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel()
    try:
        seeded()
        heads, head_dim = 4, 128
        config = MLATransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=heads,
            q_lora_rank=64,
            kv_lora_rank=64,
            qk_head_dim=64,
            qk_pos_emb_head_dim=64,  # q/k head dim 128 == v_head_dim, so v needs no padding.
            v_head_dim=head_dim,
            rope_type="rope",
            bf16=True,
            params_dtype=torch.bfloat16,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            add_bias_linear=False,
            softmax_type=softmax_type,
            flash_attention_version=2,  # Pin FA2 so every environment replays the same kernel.
        )
        submodules = get_gpt_layer_with_transformer_engine_submodules(
            multi_latent_attention=True
        ).self_attention.submodules
        module = MLASelfAttention(
            config, submodules, layer_number=1, attn_mask_type=AttnMaskType.causal
        ).cuda()
        module.eval()
        if softmax_type == "learnable":
            with torch.no_grad():
                module.core_attention.softmax_offset.copy_(torch.linspace(-1.0, 1.0, heads))

        # Unabsorbed prefill of two requests (8 new tokens each) over 24 and 32 cached tokens.
        # Flash-attn requires the block size to be divisible by 256: one 256-token page each.
        page_size, num_pages, tokens_per_request = 256, 2, 8
        lengths_k = (24, 32)
        inputs = dict(
            q=torch.randn(
                2 * tokens_per_request, 1, heads, head_dim, device="cuda", dtype=torch.bfloat16
            ),
            k=torch.randn(
                num_pages, page_size, heads, head_dim, device="cuda", dtype=torch.bfloat16
            ),
            v=torch.randn(
                num_pages, page_size, heads, head_dim, device="cuda", dtype=torch.bfloat16
            ),
            max_seqlen_q=tokens_per_request,
            max_seqlen_k=max(lengths_k),
            cu_seqlens_q=torch.tensor(
                [0, tokens_per_request, 2 * tokens_per_request], device="cuda", dtype=torch.int32
            ),
            cu_seqlens_k=torch.tensor(
                [0, lengths_k[0], sum(lengths_k)], device="cuda", dtype=torch.int32
            ),
            seqlens_k=torch.tensor(lengths_k, device="cuda", dtype=torch.int32),
            block_table=torch.tensor([[0], [1]], device="cuda", dtype=torch.int32),
        )

        def fn(**call):
            return module.flash_decode_and_prefill(
                **call, is_decode_only=False, softmax_offset=module._get_inference_softmax_offset()
            )

        sink = assert_replays_bit_exact(
            fn,
            inputs,
            replays=3,
            backward=False,
            contention=True,
            what=f"MLA flash_decode_and_prefill[prefill, {softmax_type} sink]",
        )
        assert torch.isfinite(sink[0]["out"]).all()

        # Without the offset the output must change, proving the sink correction was applied.
        vanilla = module.flash_decode_and_prefill(**inputs, is_decode_only=False)
        assert not bytes_equal(sink[0]["out"], vanilla)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.launch_on_gb200
@pytest.mark.single_rank
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and flash-attn")
def test_mla_decode_step_without_absorbed_kernel_replays():
    """A decode-only step of an MLA layer that caches latents but has no absorbed decode kernel
    (FlashMLA's covers only SM90, so Blackwell has none) up-projects the cached latents, runs the
    varlen kernel over them and replays bit-exactly, co-batched with three other requests."""
    from megatron.core.inference.config import InferenceConfig
    from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
    from megatron.core.inference.inference_request import DynamicInferenceRequest
    from megatron.core.inference.sampling_params import SamplingParams
    from megatron.core.inference.utils import InferenceMode
    from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_inference_stack_spec
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer import attention as attention_module
    from megatron.core.transformer.spec_utils import build_module
    from megatron.core.transformer.transformer_config import MLATransformerConfig
    from tests.unit_tests.test_utilities import Utils

    # The latent cache pages 64-token blocks, which FlashAttention 2 cannot read.
    flash_attention_version = (
        4 if attention_module.HAVE_FA4 else 3 if attention_module.HAVE_FA3 else None
    )
    if flash_attention_version is None:
        pytest.skip("requires FlashAttention 3 or 4")

    Utils.initialize_model_parallel()
    try:
        seeded()
        model_parallel_cuda_manual_seed(123)
        config = MLATransformerConfig(
            num_layers=1,
            hidden_size=512,
            num_attention_heads=16,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_head_dim=64,
            qk_pos_emb_head_dim=64,
            v_head_dim=128,
            qk_layernorm=True,
            normalization="RMSNorm",
            add_bias_linear=False,
            transformer_impl="inference_optimized",
            rope_type="rope",
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            cache_mla_latents=True,
            flash_attention_version=flash_attention_version,
        )
        spec = hybrid_inference_stack_spec.submodules.mla_layer.submodules.self_attention
        module = build_module(spec, config=config, layer_number=1, pp_layer_offset=0)
        module = module.cuda().eval()
        # As on a device without FlashMLA's dense decode, such as Blackwell.
        module.absorbed_decode_kernel = None

        context = DynamicInferenceContext(
            model_config=config,
            inference_config=InferenceConfig(
                max_sequence_length=256,
                buffer_size_gb=0.02,
                paused_buffer_size_gb=0.002,
                block_size_tokens=64,  # required with cache_mla_latents
                max_tokens=1024,
                max_requests=40,
                num_cuda_graphs=None,
                use_flashinfer_fused_rope=False,
                unified_memory_level=0,
            ),
        )
        prompt_lengths = (100, 9, 10, 11)
        for request_id, prompt_length in enumerate(prompt_lengths):
            context.add_request(
                DynamicInferenceRequest(
                    request_id=request_id,
                    prompt_tokens=torch.arange(1, prompt_length + 1, device="cpu"),
                    sampling_params=SamplingParams(num_tokens_to_generate=4, termination_id=-1),
                )
            )

        def fn(hidden_states):
            with torch.no_grad(), InferenceMode.active():
                output, _ = module(hidden_states, attention_mask=None, inference_context=context)
            # Rows past the active tokens are padding. The padded requests have no query tokens,
            # so the varlen kernel never writes those rows, and they keep whatever the caching
            # allocator left in that memory.
            return output[: context.active_token_count]

        def hidden_states():
            return torch.randn(
                context.padded_active_token_count,
                1,
                config.hidden_size,
                device="cuda",
                dtype=torch.bfloat16,
            )

        # Prefill the four prompts into the latent cache, then decode one token each.
        context.initialize_attention_state()
        fn(hidden_states())
        context.update_requests(
            active_requests_mask=torch.ones(len(prompt_lengths), dtype=torch.int32),
            new_tokens=torch.zeros(len(prompt_lengths), dtype=torch.int64),
        )
        context.initialize_attention_state()
        assert context.is_decode_only()
        assert not module._absorbs_cached_latents(context)

        out = assert_replays_bit_exact(
            fn,
            {"hidden_states": hidden_states()},
            replays=3,
            backward=False,
            contention=True,
            what="MLA decode-only step without an absorbed decode kernel",
        )
        assert out[0]["out"].shape[0] == len(prompt_lengths)
        assert torch.isfinite(out[0]["out"]).all()
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
# FlashInfer picks the kernel family, its head tile and how split-KV partials are reduced by head
# count, padding counts that are not a power of two.
@pytest.mark.parametrize("heads", [16, 24, 48, 64, 128, 192])
def test_mla_flashinfer_decode_dispatch_sink_offset_replays(heads):
    """The FlashInfer MLA decode that dynamic-inference MLA runs on SM100/SM103 replays
    bit-exactly, with the sink offset applied by the kernel."""
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_submodules,
    )
    from megatron.core.transformer.attention import resolve_absorbed_mla_decode_kernel
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.multi_latent_attention import MLASelfAttention
    from megatron.core.transformer.transformer_config import MLATransformerConfig
    from megatron.core.utils import is_te_min_version
    from tests.unit_tests.test_utilities import Utils

    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("FlashInfer's MLA decode runs on SM100 and SM103")
    if not is_te_min_version("2.8.0"):
        pytest.skip("softmax_type requires Transformer Engine >= 2.8.0")

    Utils.initialize_model_parallel()
    try:
        seeded()
        latent_dim = 512 + 64
        config = MLATransformerConfig(
            num_layers=1,
            hidden_size=512,
            num_attention_heads=heads,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_head_dim=64,
            qk_pos_emb_head_dim=64,  # FlashInfer's DeepSeek latent shape: 512 + 64.
            v_head_dim=128,
            rope_type="rope",
            bf16=True,
            params_dtype=torch.bfloat16,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            add_bias_linear=False,
            softmax_type="learnable",
            cache_mla_latents=True,
        )
        submodules = get_gpt_layer_with_transformer_engine_submodules(
            multi_latent_attention=True
        ).self_attention.submodules
        module = MLASelfAttention(
            config, submodules, layer_number=1, attn_mask_type=AttnMaskType.causal
        ).cuda()
        module.eval()
        assert module.absorbed_decode_kernel == "flashinfer", resolve_absorbed_mla_decode_kernel(
            config, heads
        )[1]
        with torch.no_grad():
            module.core_attention.softmax_offset.copy_(torch.linspace(0.0, 8.0, heads))

        # Absorbed decode of 64 requests, one token each, over 1 to 32 pages of 64 latents, long
        # enough for the kernel to split a request's KV across CTAs and reduce the partials.
        page_size, max_pages = 64, 32
        lengths_k = [(37 * request) % (max_pages * page_size) + 1 for request in range(64)]
        seqlens_k = torch.tensor(lengths_k, device="cuda", dtype=torch.int32)
        num_pages = len(lengths_k) * max_pages
        inputs = dict(
            q=torch.randn(len(lengths_k), 1, heads, latent_dim, device="cuda").bfloat16(),
            k=torch.randn(num_pages, page_size, latent_dim, device="cuda").bfloat16(),
            v=None,
            max_seqlen_q=1,
            max_seqlen_k=max(lengths_k),
            cu_seqlens_q=torch.arange(len(lengths_k) + 1, device="cuda", dtype=torch.int32),
            cu_seqlens_k=torch.nn.functional.pad(seqlens_k.cumsum(0, dtype=torch.int32), (1, 0)),
            seqlens_k=seqlens_k,
            block_table=torch.arange(num_pages, device="cuda", dtype=torch.int32).view(
                len(lengths_k), max_pages
            ),
        )

        def fn(**call):
            return module.flash_decode_and_prefill(
                **call, is_decode_only=True, softmax_offset=module._get_inference_softmax_offset()
            )

        sink = assert_replays_bit_exact(
            fn,
            inputs,
            replays=3,
            backward=False,
            contention=True,
            what="MLA flash_decode_and_prefill[FlashInfer decode, learnable sink]",
        )
        assert torch.isfinite(sink[0]["out"]).all()

        # Without the offset the output must change, proving the kernel applied the sink.
        vanilla = module.flash_decode_and_prefill(**inputs, is_decode_only=True)
        assert not bytes_equal(sink[0]["out"], vanilla)
    finally:
        Utils.destroy_model_parallel()
