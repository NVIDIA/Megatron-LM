# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from dataclasses import replace

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_te_min_version
from tests.unit_tests.process_group_test_utils import cleanup_process_groups
from tests.unit_tests.test_utilities import Utils


class _MockCPGroup:
    def __init__(self, size):
        self._size = size

    def size(self):
        return self._size


@pytest.mark.single_rank
@pytest.mark.parametrize("runtime_cp_size", [1, 2, 4])
def test_resolve_runtime_cp_group(runtime_cp_size):
    static_group = _MockCPGroup(8)
    runtime_group = _MockCPGroup(runtime_cp_size)
    packed_seq_params = PackedSeqParams(local_cp_size=runtime_cp_size, cp_group=runtime_group)

    assert resolve_cp_group(static_group, packed_seq_params) is runtime_group


@pytest.mark.single_rank
def test_resolve_runtime_cp_group_requires_matching_group():
    with pytest.raises(AssertionError, match="must be set"):
        resolve_cp_group(_MockCPGroup(4), PackedSeqParams(local_cp_size=1))

    with pytest.raises(AssertionError, match="must match"):
        resolve_cp_group(
            _MockCPGroup(4), PackedSeqParams(local_cp_size=2, cp_group=_MockCPGroup(1))
        )


def make_test_packed_seq_params(sequence_length):
    cu_seqlens = torch.IntTensor([0, 6, 19, 22, sequence_length]).cuda()
    seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
    max_seqlen = seqlens.max().item()
    packed_seq_params = PackedSeqParams(
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
        qkv_format='thd',
    )
    return packed_seq_params


def make_test_packed_padded_seq_params(sequence_length):
    cu_seqlens = torch.IntTensor([0, 18, 44, 52, 96, 118]).cuda()
    cu_seqlens_padded = torch.IntTensor([0, 20, 48, 56, 100, sequence_length]).cuda()
    seqlens = cu_seqlens_padded[1:] - cu_seqlens_padded[:-1]
    max_seqlen = seqlens.max().item()
    packed_seq_params = PackedSeqParams(
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens_padded,
        cu_seqlens_kv_padded=cu_seqlens_padded,
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
        qkv_format='thd',
    )
    return packed_seq_params


@pytest.mark.single_rank
class TestParallelAttentionWithPackedSequence:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        # use BF16 and a large enough hidden size to enable FlashAttention for thd format.
        self.transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            pipeline_dtype=torch.bfloat16,
            autocast_dtype=torch.bfloat16,
        )
        self.parallel_attention = SelfAttention(
            self.transformer_config,
            get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['tp', 'cp', 'dp']
            ),
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_cpu_forward(self):
        # we can't currently do this because the global memory buffer is on GPU
        pass

    def test_gpu_forward(self):

        config = self.parallel_attention.config
        sequence_length = 32
        micro_batch_size = 1

        self.parallel_attention.cuda()

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, self.parallel_attention.config.hidden_size)
        )
        hidden_states = hidden_states.cuda().to(torch.bfloat16)

        attention_mask = None

        packed_seq_params = make_test_packed_seq_params(sequence_length)
        output, bias = self.parallel_attention(
            hidden_states, attention_mask, packed_seq_params=packed_seq_params
        )

        assert config.recompute_granularity is None
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == config.hidden_size
        assert bias.shape[0] == config.hidden_size

    @pytest.mark.skipif(not is_te_min_version("1.4.0"), reason="Fused RoPE requires TE >= 1.4.0")
    def test_fused_rope_gpu_forward(self):
        self.parallel_attention.config.apply_rope_fusion = True
        config = self.parallel_attention.config
        sequence_length = 32
        micro_batch_size = 1

        self.parallel_attention.cuda()

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, self.parallel_attention.config.hidden_size)
        )
        hidden_states = hidden_states.cuda().to(torch.bfloat16)

        attention_mask = None
        rotary_pos_emb = torch.ones(
            sequence_length, 1, 1, self.parallel_attention.config.kv_channels
        ).cuda()

        packed_seq_params = make_test_packed_seq_params(sequence_length)
        output, bias = self.parallel_attention(
            hidden_states, attention_mask, packed_seq_params=packed_seq_params
        )

        assert config.recompute_granularity is None
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == config.hidden_size
        assert bias.shape[0] == config.hidden_size
        self.parallel_attention.config.apply_rope_fusion = False

    def test_checkpointed_gpu_forward(self):
        transformer_config = self.transformer_config
        transformer_config.recompute_granularity = 'selective'
        checkpointed_parallel_attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['tp', 'cp', 'dp']
            ),
        )
        config = checkpointed_parallel_attention.config

        sequence_length = 32
        micro_batch_size = 1

        checkpointed_parallel_attention.cuda()

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, checkpointed_parallel_attention.config.hidden_size)
        )
        hidden_states = hidden_states.cuda().to(torch.bfloat16)

        attention_mask = None

        packed_seq_params = make_test_packed_seq_params(sequence_length)
        output, bias = checkpointed_parallel_attention(
            hidden_states, attention_mask, packed_seq_params=packed_seq_params
        )

        assert config.recompute_granularity == 'selective'
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == config.hidden_size
        assert bias.shape[0] == config.hidden_size


# Note: this test requires TE >= 1.8 as well as cuDNN FusedAttention to run
@pytest.mark.single_rank
class TestParallelAttentionWithPackedPaddedSequence(TestParallelAttentionWithPackedSequence):

    def test_gpu_forward(self):

        config = self.parallel_attention.config
        sequence_length = 128
        micro_batch_size = 1

        self.parallel_attention.cuda()

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, self.parallel_attention.config.hidden_size)
        )
        hidden_states = hidden_states.cuda().to(torch.bfloat16)

        attention_mask = None

        packed_seq_params = make_test_packed_padded_seq_params(sequence_length)
        output, bias = self.parallel_attention(
            hidden_states, attention_mask, packed_seq_params=packed_seq_params
        )

        assert config.recompute_granularity is None
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == config.hidden_size


class TestAttentionDynamicContextParallel:
    """Regression tests for runtime dynamic CP.

    A model built with static context_parallel_size == 1 can be handed a
    per-microbatch CP group at runtime via PackedSeqParams.cp_group. Two
    contracts must hold: RoPE position math must use that runtime group (not
    the static one), and TEDotProductAttention must lazily create its
    auxiliary CP stream (the constructor only allocates it for static CP > 1)
    while restoring its build-time state on every exit path.
    """

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            pipeline_dtype=torch.bfloat16,
            autocast_dtype=torch.bfloat16,
        )
        self.parallel_attention = SelfAttention(
            self.transformer_config,
            get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['tp', 'cp', 'dp']
            ),
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _runtime_cp_group(self, size=2):
        world_size = torch.distributed.get_world_size()
        assert world_size % size == 0

        rank = torch.distributed.get_rank()
        local_group = None
        for first_rank in range(0, world_size, size):
            ranks = list(range(first_rank, first_rank + size))
            group = torch.distributed.new_group(ranks=ranks)
            if rank in ranks:
                local_group = group
        assert local_group is not None
        return local_group

    def test_rope_uses_runtime_cp_group(self, monkeypatch):
        import megatron.core.transformer.attention as attention_module
        from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding

        captured = []

        def spying_apply(t, freqs, **kwargs):
            captured.append(kwargs.get("cp_group"))
            return t

        monkeypatch.setattr(attention_module, "apply_rotary_pos_emb", spying_apply)

        # Bypass core attention: this test only checks RoPE's group selection.
        # (Patch the class forward: nn.Module.__setattr__ refuses to replace a
        # registered submodule with a plain callable.)
        hidden_size = self.transformer_config.hidden_size

        def fake_core_attention_forward(module_self, query, *args, **kwargs):
            return torch.zeros(
                (query.shape[0], hidden_size), dtype=torch.bfloat16, device=query.device
            )

        monkeypatch.setattr(
            type(self.parallel_attention.core_attention), "forward", fake_core_attention_forward
        )

        sequence_length = 32
        self.parallel_attention.cuda()
        hidden_states = torch.ones(
            (sequence_length, 1, self.transformer_config.hidden_size),
            dtype=torch.bfloat16,
            device="cuda",
        )
        build_time_group = self.parallel_attention.pg_collection.cp
        rotary_pos_emb = RotaryEmbedding(
            kv_channels=16, rotary_percent=1.0, cp_group=build_time_group
        )(sequence_length)

        # RoPE must use the runtime group without rebinding the shared
        # process-group collection.
        runtime_group = self._runtime_cp_group(size=2)
        packed_seq_params = make_test_packed_seq_params(sequence_length)
        packed_seq_params.cp_group = runtime_group
        packed_seq_params.local_cp_size = 2
        self.parallel_attention(
            hidden_states, None, rotary_pos_emb=rotary_pos_emb, packed_seq_params=packed_seq_params
        )
        assert captured and all(group is runtime_group for group in captured)
        assert self.parallel_attention.pg_collection.cp is build_time_group

        # A CP1 microbatch still carries its singleton group. RoPE sees that
        # group while the shared collection remains unchanged.
        captured.clear()
        singleton_group = self._runtime_cp_group(size=1)
        packed_seq_params = make_test_packed_seq_params(sequence_length)
        packed_seq_params.cp_group = singleton_group
        packed_seq_params.local_cp_size = 1
        self.parallel_attention(
            hidden_states, None, rotary_pos_emb=rotary_pos_emb, packed_seq_params=packed_seq_params
        )
        assert captured and all(group is singleton_group for group in captured)
        assert self.parallel_attention.pg_collection.cp is build_time_group

    def test_te_cp_stream_lazily_created_for_runtime_cp_group(self, monkeypatch):
        import transformer_engine.pytorch as te_pytorch

        from megatron.core.extensions.transformer_engine import TEDotProductAttention

        core_attention = self.parallel_attention.core_attention
        assert isinstance(core_attention, TEDotProductAttention)

        # Model built with context_parallel_size == 1: constructor allocated no stream.
        monkeypatch.setattr(TEDotProductAttention, "cp_stream", None)

        captured = []

        def fake_set_context_parallel_group(self, cp_group, ranks, stream, comm_type=None):
            captured.append((cp_group, ranks, stream))

        def fake_forward(self, query, *args, **kwargs):
            return torch.zeros(
                (query.shape[0], query.shape[-2] * query.shape[-1]),
                dtype=query.dtype,
                device=query.device,
            )

        monkeypatch.setattr(
            te_pytorch.DotProductAttention,
            "set_context_parallel_group",
            fake_set_context_parallel_group,
        )
        monkeypatch.setattr(te_pytorch.DotProductAttention, "forward", fake_forward)

        core_attention.cuda()
        query = torch.zeros(32, 4, 16, dtype=torch.bfloat16, device="cuda")
        key = torch.zeros_like(query)
        value = torch.zeros_like(query)
        packed_seq_params = make_test_packed_seq_params(32)
        runtime_group = self._runtime_cp_group(size=2)
        packed_seq_params.cp_group = runtime_group
        packed_seq_params.local_cp_size = 2

        core_attention(
            query,
            key,
            value,
            None,
            AttnMaskType.padding_causal,
            packed_seq_params=packed_seq_params,
        )

        assert captured[0][0] is runtime_group
        assert isinstance(captured[0][2], torch.cuda.Stream)
        assert captured[-1] == (None, None, None)
        assert isinstance(TEDotProductAttention.cp_stream, torch.cuda.Stream)

    @pytest.mark.single_rank
    @pytest.mark.parametrize("attention_type", ["self", "cross"])
    def test_te_contiguous_cp1_without_load_balancing_support(self, monkeypatch, attention_type):
        import transformer_engine.pytorch as te_pytorch

        from megatron.core.extensions import transformer_engine as te_module
        from megatron.core.process_groups_config import ProcessGroupCollection

        calls = []

        def legacy_set_context_parallel_group(self, group, ranks, stream, comm_type="p2p"):
            calls.append((group, ranks, stream, comm_type))

        monkeypatch.setattr(te_module, "_te_dpa_supports_no_load_balance", False)
        monkeypatch.delattr(te_pytorch, "CPLoadBalancingStrategy", raising=False)
        monkeypatch.setattr(
            te_pytorch.DotProductAttention,
            "set_context_parallel_group",
            legacy_set_context_parallel_group,
        )
        config = replace(self.transformer_config, attention_cp_layout="contiguous")
        module = te_module.TEDotProductAttention(
            config,
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            attention_type=attention_type,
            cp_comm_type="all_gather",
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        assert calls == [(None, None, module.cp_stream, "all_gather")]

        singleton = parallel_state.get_context_parallel_group()
        ranks = torch.distributed.get_process_group_ranks(singleton)
        module.set_context_parallel_group(singleton, ranks, None, "all_gather")
        assert calls[-1] == (singleton, ranks, None, "all_gather")

    @pytest.mark.single_rank
    def test_te_explicit_load_balancing_strategy(self):
        import transformer_engine.pytorch as te_pytorch

        from megatron.core.extensions.transformer_engine import _te_dpa_supports_no_load_balance

        if not _te_dpa_supports_no_load_balance:
            pytest.skip("requires TE load_balancing_strategy support")
        module = self.parallel_attention.core_attention
        strategy = te_pytorch.CPLoadBalancingStrategy.NO_LOAD_BALANCE
        module.set_context_parallel_group(None, None, None, load_balancing_strategy=strategy)
        assert module.load_balancing_strategy is strategy

    @pytest.mark.single_rank
    def test_te_disables_cp_communication_for_singleton_runtime_group(self, monkeypatch):
        import transformer_engine.pytorch as te_pytorch

        from megatron.core.extensions.transformer_engine import TEDotProductAttention

        core_attention = self.parallel_attention.core_attention
        assert isinstance(core_attention, TEDotProductAttention)
        monkeypatch.setattr(TEDotProductAttention, "cp_stream", None)

        captured = []

        def fake_set_context_parallel_group(self, cp_group, ranks, stream, comm_type=None):
            captured.append((cp_group, ranks, stream))

        def fake_forward(self, query, *args, **kwargs):
            return torch.zeros(
                (query.shape[0], query.shape[-2] * query.shape[-1]),
                dtype=query.dtype,
                device=query.device,
            )

        monkeypatch.setattr(
            te_pytorch.DotProductAttention,
            "set_context_parallel_group",
            fake_set_context_parallel_group,
        )
        monkeypatch.setattr(te_pytorch.DotProductAttention, "forward", fake_forward)

        core_attention.cuda()
        query = torch.zeros(32, 4, 16, dtype=torch.bfloat16, device="cuda")
        singleton_group = self._runtime_cp_group(size=1)
        packed_seq_params = make_test_packed_seq_params(32)
        packed_seq_params.cp_group = singleton_group
        packed_seq_params.local_cp_size = 1

        core_attention(
            query,
            torch.zeros_like(query),
            torch.zeros_like(query),
            None,
            AttnMaskType.padding_causal,
            packed_seq_params=packed_seq_params,
        )

        assert packed_seq_params.cp_group is singleton_group
        assert captured
        assert all(call == (None, None, None) for call in captured)
        assert TEDotProductAttention.cp_stream is None

    def test_te_restores_build_time_cp_state_when_forward_raises(self, monkeypatch):
        import transformer_engine.pytorch as te_pytorch

        from megatron.core.extensions.transformer_engine import TEDotProductAttention

        core_attention = self.parallel_attention.core_attention
        assert isinstance(core_attention, TEDotProductAttention)
        monkeypatch.setattr(TEDotProductAttention, "cp_stream", None)

        captured = []

        def fake_set_context_parallel_group(self, cp_group, ranks, stream, comm_type=None):
            captured.append((cp_group, ranks, stream))

        def failing_forward(self, query, *args, **kwargs):
            raise RuntimeError("synthetic TE failure")

        monkeypatch.setattr(
            te_pytorch.DotProductAttention,
            "set_context_parallel_group",
            fake_set_context_parallel_group,
        )
        monkeypatch.setattr(te_pytorch.DotProductAttention, "forward", failing_forward)

        core_attention.cuda()
        query = torch.zeros(32, 4, 16, dtype=torch.bfloat16, device="cuda")
        runtime_group = self._runtime_cp_group(size=2)
        packed_seq_params = make_test_packed_seq_params(32)
        packed_seq_params.cp_group = runtime_group
        packed_seq_params.local_cp_size = 2

        with pytest.raises(RuntimeError, match="synthetic TE failure"):
            core_attention(
                query,
                torch.zeros_like(query),
                torch.zeros_like(query),
                None,
                AttnMaskType.padding_causal,
                packed_seq_params=packed_seq_params,
            )

        assert captured[0][0] is runtime_group
        assert captured[-1] == (None, None, None)


def _contiguous_causal_reference(query, key, value):
    """Use PyTorch's FP32 math backend as the full-sequence reference."""
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        output = torch.nn.functional.scaled_dot_product_attention(
            query.float().transpose(0, 1),
            key.float().transpose(0, 1),
            value.float().transpose(0, 1),
            is_causal=True,
            enable_gqa=True,
        )
    return output.transpose(0, 1).flatten(1)


@pytest.fixture
def contiguous_cp_groups(cp_size, backend, layout, monkeypatch):
    pytest.importorskip("transformer_engine.pytorch")
    from megatron.core.extensions.transformer_engine import _te_dpa_supports_no_load_balance

    if not _te_dpa_supports_no_load_balance:
        pytest.skip("requires TE NO_LOAD_BALANCE support")
    if Utils.world_size < cp_size or Utils.world_size % cp_size:
        pytest.skip(f"requires a world size divisible by CP{cp_size}")
    if layout == "padded" and backend == "flash":
        pytest.skip("TE no-load-balance FlashAttention requires unpadded sequences")
    if backend == "fused" and torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("FusedAttention THD requires SM90+")
    from transformer_engine.pytorch.attention.dot_product_attention import (
        dot_product_attention as te_dpa,
    )

    Utils.initialize_model_parallel(context_parallel_size=cp_size)
    monkeypatch.setenv("NVTE_FLASH_ATTN", "1" if backend == "flash" else "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1" if backend == "fused" else "0")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
    monkeypatch.setattr(
        te_dpa, "_attention_backends", {**te_dpa._attention_backends, "attention_params": None}
    )
    yield (
        parallel_state.get_context_parallel_group(),
        parallel_state.get_tensor_model_parallel_group(),
    )
    Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cp_size", [2, 4])
@pytest.mark.parametrize("backend", ["flash", "fused"])
@pytest.mark.parametrize("layout", ["dense1", "dense2", "packed", "padded"])
def test_contiguous_cp_forward_backward(cp_size, backend, layout, contiguous_cp_groups):
    """Compare contiguous CP outputs and Q/K/V gradients with full-sequence attention."""
    te = pytest.importorskip("transformer_engine.pytorch")

    from transformer_engine.pytorch.attention.dot_product_attention import (
        dot_product_attention as te_dpa,
    )

    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.core.process_groups_config import ProcessGroupCollection

    cp_group, tp_group = contiguous_cp_groups
    config = TransformerConfig(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=4,
        num_query_groups=1,
        kv_channels=64,
        context_parallel_size=cp_size,
        cp_comm_type="all_gather",
        linear_cp_layout="contiguous",
        attention_cp_layout="contiguous",
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
    )
    module = TEDotProductAttention(
        config,
        layer_number=1,
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",
        cp_comm_type="all_gather",
        pg_collection=ProcessGroupCollection(tp=tp_group, cp=cp_group),
    ).cuda()
    backend_grad_contiguous = []

    def record_backend_gradient(_module, _inputs, output):
        output.register_hook(lambda grad: backend_grad_contiguous.append(grad.is_contiguous()))

    getattr(module, f"{backend}_attention").register_forward_hook(record_backend_gradient)
    # External rebindings must retain the strategy selected by the config.
    for kwargs in ({}, {"load_balancing_strategy": te.CPLoadBalancingStrategy.DUAL_CHUNK_SWAP}):
        module.set_context_parallel_group(
            cp_group,
            torch.distributed.get_process_group_ranks(cp_group),
            module.cp_stream,
            "all_gather",
            **kwargs,
        )
        assert module.load_balancing_strategy is te.CPLoadBalancingStrategy.NO_LOAD_BALANCE

    length = 1024
    batch = 2 if layout == "dense2" else 1
    generator = torch.Generator(device="cuda").manual_seed(123)
    global_inputs = [
        torch.randn(
            length, batch, heads, 64, device="cuda", dtype=torch.bfloat16, generator=generator
        ).requires_grad_()
        for heads in (4, 1, 1)
    ]
    params = None
    if layout.startswith("dense"):
        reference = torch.stack(
            [
                _contiguous_causal_reference(*(x[:, sample] for x in global_inputs))
                for sample in range(batch)
            ],
            dim=1,
        )
    else:
        physical = [0, 197, 621, length]
        lengths = [193, 415, 399] if layout == "padded" else [197, 424, 403]
        pieces = []
        for start, end, valid in zip(physical[:-1], physical[1:], lengths):
            result = _contiguous_causal_reference(
                *(x[start : start + valid, 0] for x in global_inputs)
            )
            pieces.extend((result, result.new_zeros(end - start - valid, 256)))
        reference = torch.cat(pieces).unsqueeze(1)
        cu = torch.tensor(
            [0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32
        )
        padded = (
            torch.tensor(physical, device="cuda", dtype=torch.int32) if layout == "padded" else cu
        )
        params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            cu_seqlens_q_padded=padded,
            cu_seqlens_kv_padded=padded,
            max_seqlen_q=max(lengths),
            max_seqlen_kv=max(lengths),
            pad_between_seqs=layout == "padded",
            cp_group=cp_group,
            local_cp_size=cp_size,
        )

    dout = torch.randn(reference.shape, generator=generator, device="cuda", dtype=torch.bfloat16)
    reference.backward(dout.float())
    rank = cp_group.rank()
    expected_output = reference.detach().chunk(cp_size)[rank]
    expected_grads = [x.grad.chunk(cp_size)[rank] for x in global_inputs]
    local = [x.detach().chunk(cp_size)[rank].clone().requires_grad_() for x in global_inputs]
    output = module(
        *(x.squeeze(1) if params is not None else x for x in local),
        None,
        AttnMaskType.causal,
        packed_seq_params=params,
    )
    assert te_dpa._attention_backends[f"use_{backend}_attention"]
    if params is not None:
        output = output.unsqueeze(1)
    output.backward(dout.chunk(cp_size)[rank].contiguous())
    if layout == "dense2":
        # Only fused attention needs the strided batch gradients materialized.
        assert backend_grad_contiguous == [backend == "fused"] * batch
    assert module.cp_group is cp_group
    assert module.load_balancing_strategy is te.CPLoadBalancingStrategy.NO_LOAD_BALANCE
    observed = [output.detach(), *(x.grad for x in local)]
    for actual, expected in zip(observed, [expected_output, *expected_grads]):
        torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)
