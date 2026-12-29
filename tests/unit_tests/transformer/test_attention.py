# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import contextlib
import copy
from unittest import mock

import einops
import pytest
import torch
from packaging import version
from torch.nn import functional as F

import megatron.core.parallel_state as parallel_state
from megatron.core.datasets.data_schedule_utils import get_cp_slice_for_thd
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.attention import (
    Attention,
    SelfAttention,
    SelfAttentionSubmodules,
    _fa4_can_split_kv,
)
from megatron.core.transformer.dot_product_attention_context_parallel import (
    AttentionFuncionWithContextParallel,
    to_zz_mask_attn_bias,
)
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.utils import is_te_min_version, unwrap_model
from megatron.training.arguments import parse_args
from megatron.training.checkpointing import load_checkpoint, save_checkpoint
from megatron.training.global_vars import set_args
from megatron.training.training import get_model
from tests.unit_tests.dist_checkpointing import (
    TempNamedDir,
    init_basic_mock_args,
    init_checkpointing_mock_args,
)
from tests.unit_tests.test_utilities import Utils, sync_checkpoint_config
from tests.unit_tests.transformer.packed_seq_test_utils import make_test_packed_seq_params

pytestmark = pytest.mark.usefixtures("run_config")

try:
    from transformer_engine.pytorch.attention.rope import apply_fused_qkv_rotary_pos_emb

    HAVE_FUSED_QKV_ROPE = True
except ImportError:
    HAVE_FUSED_QKV_ROPE = False


@pytest.mark.single_rank
@pytest.mark.parametrize("output_gate", [False, True])
@pytest.mark.parametrize(
    ("transformer_impl", "fallback_to_eager_attn"),
    [("transformer_engine", False), ("transformer_engine", True), ("native", False)],
)
class TestParallelAttention:

    @pytest.fixture(scope='function', autouse=True)
    def setup_method(self, output_gate, transformer_impl, fallback_to_eager_attn):
        if output_gate:
            if transformer_impl == "native":
                pytest.skip("Native implementation does not support output gate.")
            if fallback_to_eager_attn:
                pytest.skip("No need to test output gate for fallback_to_eager_attn = True.")
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            attention_output_gate=output_gate,
            transformer_impl=transformer_impl,
            fallback_to_eager_attn=fallback_to_eager_attn,
        )
        if transformer_impl == "transformer_engine":
            attn_layer_spec = (
                get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules
            )
        else:
            attn_layer_spec = get_gpt_layer_local_spec().submodules.self_attention.submodules
        self.parallel_attention = SelfAttention(
            self.transformer_config,
            attn_layer_spec,
            layer_number=1,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['tp', 'cp', 'dp']
            ),
        )

    def teardown_method(self):
        Utils.destroy_model_parallel()

    def test_constructor(self):
        assert isinstance(self.parallel_attention, SelfAttention)
        assert self.parallel_attention.layer_number == 1

        num_weights = sum([p.numel() for p in self.parallel_attention.parameters()])

        hidden_size = self.transformer_config.hidden_size
        standard_num_weights = (
            hidden_size * hidden_size * 4 + hidden_size * 4  # QKVO weight  # QKVO bias
        )
        if self.transformer_config.attention_output_gate:
            standard_num_weights += hidden_size * hidden_size + hidden_size  # Gate weight and bias
        if self.transformer_config.transformer_impl == "transformer_engine":
            standard_num_weights += hidden_size * 2  # fused pre layernorm weight and bias

        assert (
            num_weights == standard_num_weights
        ), f"{num_weights=} does not match {standard_num_weights=}."

    @pytest.mark.parametrize('missing_group', ['tp', 'cp'])
    def test_constructor_rejects_omitted_process_group(self, missing_group):
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])
        delattr(pg_collection, missing_group)
        with pytest.raises(ValueError, match=f'must have {missing_group} process group'):
            SelfAttention(
                self.transformer_config,
                get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
                layer_number=1,
                pg_collection=pg_collection,
            )

    def test_constructor_rejects_none_process_groups(self):
        """A group that is present but None is as unusable as an omitted one."""
        submodules = get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules

        pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])
        pg_collection.tp = None
        with pytest.raises(ValueError, match='non-None tp process group'):
            SelfAttention(
                self.transformer_config, submodules, layer_number=1, pg_collection=pg_collection
            )

        # cp may be None only while context parallelism is off for the module.
        context_parallel_config = copy.copy(self.transformer_config)
        context_parallel_config.context_parallel_size = 2
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])
        pg_collection.cp = None
        with pytest.raises(ValueError, match='non-None cp process group'):
            SelfAttention(
                context_parallel_config, submodules, layer_number=1, pg_collection=pg_collection
            )

    def test_constructor_requires_dp_group_for_test_mode_qk_layernorm(self):
        """The realtime consistency check reads the DP group; fail at build, not on first forward."""
        test_mode_config = copy.copy(self.transformer_config)
        test_mode_config.test_mode = True
        test_mode_config.qk_layernorm = True
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])
        with pytest.raises(ValueError, match='requires a dp process group'):
            SelfAttention(
                test_mode_config,
                get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
                layer_number=1,
                pg_collection=pg_collection,
            )

    def test_cpu_forward(self):
        # we can't currently do this because the global memory buffer is on GPU
        pass

    def test_gpu_forward(self):

        config = self.parallel_attention.config
        sequence_length = 32
        micro_batch_size = 2

        self.parallel_attention.cuda()

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, self.parallel_attention.config.hidden_size),
            dtype=torch.bfloat16,
        )
        hidden_states = hidden_states.cuda()

        attention_mask = torch.ones((micro_batch_size, 1, 1, sequence_length), dtype=bool).cuda()

        self.parallel_attention.eval()
        output, bias = self.parallel_attention(hidden_states, attention_mask)

        assert config.recompute_granularity is None
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == config.hidden_size
        assert bias.shape[0] == config.hidden_size

    @pytest.mark.skipif(not is_te_min_version("1.4.0"), reason="Fused RoPE requires TE >= 1.4.0")
    @pytest.mark.parametrize("rotary_interleaved", [True, False])
    @pytest.mark.parametrize("fused_qkv_rope", [True, False])
    def test_fused_rope_gpu_forward(self, rotary_interleaved, fused_qkv_rope):
        if self.transformer_config.fallback_to_eager_attn:
            pytest.skip("No need to test fused RoPE for fallback_to_eager_attn = True.")
        self.parallel_attention.config.apply_rope_fusion = True
        if rotary_interleaved and not is_te_min_version("2.3.0"):
            pytest.skip("Only TE >= 2.3.0 supports interleaved fused RoPE.")
        if fused_qkv_rope and self.parallel_attention.config.attention_output_gate:
            pytest.skip("Fused QKV RoPE does not support gated attention for now.")
        if fused_qkv_rope and not HAVE_FUSED_QKV_ROPE:
            pytest.skip("Fused QKV RoPE not available.")
        self.parallel_attention.config.rotary_interleaved = rotary_interleaved
        self.parallel_attention.config.fused_single_qkv_rope = fused_qkv_rope
        config = self.parallel_attention.config
        sequence_length = 32
        micro_batch_size = 2

        self.parallel_attention.cuda()

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, self.parallel_attention.config.hidden_size),
            dtype=torch.bfloat16,
        )
        hidden_states = hidden_states.cuda()

        attention_mask = torch.ones((micro_batch_size, 1, 1, sequence_length), dtype=bool).cuda()
        rotary_pos_emb = torch.ones(
            sequence_length, 1, 1, self.parallel_attention.config.kv_channels
        ).cuda()
        output, bias = self.parallel_attention(
            hidden_states, attention_mask, rotary_pos_emb=rotary_pos_emb
        )

        assert config.recompute_granularity is None
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == config.hidden_size
        assert bias.shape[0] == config.hidden_size
        self.parallel_attention.config.apply_rope_fusion = False
        self.parallel_attention.config.rotary_interleaved = False

    def test_checkpointed_gpu_forward(self):
        transformer_config = self.transformer_config
        transformer_config.recompute_granularity = 'selective'
        checkpointed_parallel_attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
            layer_number=1,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['tp', 'cp', 'dp']
            ),
        )
        config = checkpointed_parallel_attention.config

        sequence_length = 32
        micro_batch_size = 2

        checkpointed_parallel_attention.cuda()

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, checkpointed_parallel_attention.config.hidden_size),
            dtype=torch.bfloat16,
        )
        hidden_states = hidden_states.cuda()

        attention_mask = torch.ones((micro_batch_size, 1, 1, sequence_length), dtype=bool).cuda()

        output, bias = checkpointed_parallel_attention(hidden_states, attention_mask)

        assert config.recompute_granularity == 'selective'
        assert "core_attn" in config.recompute_modules
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == config.hidden_size
        assert bias.shape[0] == config.hidden_size


@pytest.mark.single_rank
@pytest.mark.skipif(not is_te_min_version("2.9.0"), reason="QK clipping requires TE >= 2.9.0")
class TestClipQK:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_clip_qk_disabled_raises_error(self):
        """Test that clip_qk raises ValueError when qk_clip is not enabled."""
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            qk_clip=False,
        )
        attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
            layer_number=1,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['tp', 'cp', 'dp']
            ),
        )

        with pytest.raises(ValueError, match="qk_clip option needs to be enabled"):
            attention.clip_qk()

    def test_clip_qk_none_logits_raises_error(self):
        """Test that clip_qk raises ValueError when current_max_attn_logits is None."""
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            qk_clip=True,
            qk_clip_threshold=100.0,
            qk_clip_alpha=0.5,
        )
        attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
            layer_number=1,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['tp', 'cp', 'dp']
            ),
        )

        with pytest.raises(ValueError, match="current_max_attn_logits is None"):
            attention.clip_qk()

    def test_clip_qk_below_threshold_no_update(self):
        """Test that weights are not updated when max logits are below threshold."""
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            qk_clip=True,
            qk_clip_threshold=100.0,
            qk_clip_alpha=0.5,
        )
        attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
            layer_number=1,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['tp', 'cp', 'dp']
            ),
        )
        attention.cuda()

        # Save original weights
        original_weight = attention.linear_qkv.weight.data.clone()

        # Set current_max_attn_logits below threshold
        attention.core_attention.current_max_attn_logits = torch.tensor(
            [50.0, 60.0, 70.0, 80.0], device='cuda'
        )

        # Call clip_qk
        attention.clip_qk()

        # Weights should not be updated
        assert torch.equal(attention.linear_qkv.weight.data, original_weight)
        # current_max_attn_logits should be reset
        assert attention.core_attention.current_max_attn_logits is None

    def test_clip_qk_above_threshold_updates_weights(self):
        """Test that weights are updated when max logits exceed threshold."""
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            qk_clip=True,
            qk_clip_threshold=100.0,
            qk_clip_alpha=0.5,
        )
        attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
            layer_number=1,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['tp', 'cp', 'dp']
            ),
        )
        attention.cuda()

        # Save original weights
        original_weight = attention.linear_qkv.weight.data.clone()

        # Set current_max_attn_logits above threshold
        attention.core_attention.current_max_attn_logits = torch.tensor(
            [150.0, 160.0, 170.0, 180.0], device='cuda'
        )

        # Call clip_qk
        attention.clip_qk()

        # Weights should be updated
        assert not torch.equal(attention.linear_qkv.weight.data, original_weight)
        # current_max_attn_logits should be reset
        assert attention.core_attention.current_max_attn_logits is None

    def test_clip_qk_gqa_configuration(self):
        """Test clip_qk with GQA (Grouped Query Attention) configuration."""
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=8,
            num_query_groups=4,  # GQA with 2 heads per group
            use_cpu_initialization=True,
            qk_clip=True,
            qk_clip_threshold=100.0,
            qk_clip_alpha=0.5,
        )
        attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
            layer_number=1,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['tp', 'cp', 'dp']
            ),
        )
        attention.cuda()

        # Save original weights
        original_weight = attention.linear_qkv.weight.data.clone()

        # Set current_max_attn_logits for all heads (8 heads)
        attention.core_attention.current_max_attn_logits = torch.tensor(
            [150.0, 160.0, 170.0, 180.0, 190.0, 200.0, 210.0, 220.0], device='cuda'
        )

        # Call clip_qk
        attention.clip_qk()

        # Weights should be updated
        assert not torch.equal(attention.linear_qkv.weight.data, original_weight)
        # current_max_attn_logits should be reset
        assert attention.core_attention.current_max_attn_logits is None

    def test_clip_qk_mixed_logits(self):
        """Test clip_qk with mixed logits (some above, some below threshold)."""
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            qk_clip=True,
            qk_clip_threshold=100.0,
            qk_clip_alpha=0.5,
        )
        attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
            layer_number=1,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['tp', 'cp', 'dp']
            ),
        )
        attention.cuda()

        # Save original weights
        original_weight = attention.linear_qkv.weight.data.clone()

        # Set mixed current_max_attn_logits (some above, some below threshold)
        attention.core_attention.current_max_attn_logits = torch.tensor(
            [80.0, 150.0, 90.0, 200.0], device='cuda'
        )

        # Call clip_qk
        attention.clip_qk()

        # Weights should be updated since at least one head exceeds threshold
        assert not torch.equal(attention.linear_qkv.weight.data, original_weight)
        # current_max_attn_logits should be reset
        assert attention.core_attention.current_max_attn_logits is None


@pytest.mark.parametrize("output_gate", [False, True])
class TestSelfAttentionQKClipping:

    @pytest.fixture(scope='function', autouse=True)
    def setup_method(self, output_gate):
        self.output_gate = output_gate
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self):
        Utils.destroy_model_parallel()

    def test_clip_qk_disabled_raises_error(self):
        """Test that clip_qk raises ValueError when qk_clip is not enabled."""
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            qk_clip=False,
        )
        attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_spec().submodules.self_attention.submodules,
            layer_number=1,
        )

        with pytest.raises(ValueError, match="qk_clip option needs to be enabled"):
            attention.clip_qk()

    def test_clip_qk_none_logits_raises_error(self):
        """Test that clip_qk raises ValueError when current_max_attn_logits is None."""
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            qk_clip=True,
            qk_clip_threshold=100.0,
            qk_clip_alpha=0.5,
        )
        attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_spec().submodules.self_attention.submodules,
            layer_number=1,
        )

        with pytest.raises(ValueError, match="current_max_attn_logits is None"):
            attention.clip_qk()

    def test_clip_qk_below_threshold_no_update(self):
        """Test that weights are not updated when max logits are below threshold."""
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            qk_clip=True,
            qk_clip_threshold=100.0,
            qk_clip_alpha=0.5,
        )
        attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_spec().submodules.self_attention.submodules,
            layer_number=1,
        )
        attention.cuda()

        # Save original weights
        original_weight = attention.linear_qkv.weight.data.clone()

        # Set current_max_attn_logits below threshold
        attention.core_attention.current_max_attn_logits = torch.tensor(
            [50.0, 60.0, 70.0, 80.0], device='cuda'
        )

        # Call clip_qk
        attention.clip_qk()

        # Weights should not be updated
        assert torch.equal(attention.linear_qkv.weight.data, original_weight)
        # current_max_attn_logits should be reset
        assert attention.core_attention.current_max_attn_logits is None

    def test_clip_qk_above_threshold_updates_weights(self):
        """Test that weights are updated when max logits exceed threshold."""
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            qk_clip=True,
            qk_clip_threshold=100.0,
            qk_clip_alpha=0.5,
        )
        attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_spec().submodules.self_attention.submodules,
            layer_number=1,
        )
        attention.cuda()

        # Save original weights
        original_weight = attention.linear_qkv.weight.data.clone()

        # Set current_max_attn_logits above threshold
        attention.core_attention.current_max_attn_logits = torch.tensor(
            [150.0, 160.0, 170.0, 180.0], device='cuda'
        )

        # Call clip_qk
        attention.clip_qk()

        # Weights should be updated
        assert not torch.equal(attention.linear_qkv.weight.data, original_weight)
        # current_max_attn_logits should be reset
        assert attention.core_attention.current_max_attn_logits is None

    def test_clip_qk_gqa_configuration(self):
        """Test clip_qk with GQA (Grouped Query Attention) configuration."""
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=8,
            num_query_groups=4,  # GQA with 2 heads per group
            use_cpu_initialization=True,
            qk_clip=True,
            qk_clip_threshold=100.0,
            qk_clip_alpha=0.5,
        )
        attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_spec().submodules.self_attention.submodules,
            layer_number=1,
        )
        attention.cuda()

        # Save original weights
        original_weight = attention.linear_qkv.weight.data.clone()

        # Set current_max_attn_logits for all heads (8 heads)
        attention.core_attention.current_max_attn_logits = torch.tensor(
            [150.0, 160.0, 170.0, 180.0, 190.0, 200.0, 210.0, 220.0], device='cuda'
        )

        # Call clip_qk
        attention.clip_qk()

        # Weights should be updated
        assert not torch.equal(attention.linear_qkv.weight.data, original_weight)
        # current_max_attn_logits should be reset
        assert attention.core_attention.current_max_attn_logits is None

    def test_clip_qk_mixed_logits(self):
        """Test clip_qk with mixed logits (some above, some below threshold)."""
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            qk_clip=True,
            qk_clip_threshold=100.0,
            qk_clip_alpha=0.5,
        )
        attention = SelfAttention(
            transformer_config,
            get_gpt_layer_with_transformer_engine_spec().submodules.self_attention.submodules,
            layer_number=1,
        )
        attention.cuda()

        # Save original weights
        original_weight = attention.linear_qkv.weight.data.clone()

        # Set mixed current_max_attn_logits (some above, some below threshold)
        attention.core_attention.current_max_attn_logits = torch.tensor(
            [80.0, 150.0, 90.0, 200.0], device='cuda'
        )

        # Call clip_qk
        attention.clip_qk()

        # Weights should be updated since at least one head exceeds threshold
        assert not torch.equal(attention.linear_qkv.weight.data, original_weight)
        # current_max_attn_logits should be reset
        assert attention.core_attention.current_max_attn_logits is None


@pytest.mark.parametrize("output_gate", [False, True])
@pytest.mark.parametrize("transformer_impl", ["transformer_engine", "native"])
class TestSelfAttention:

    @pytest.fixture(scope='function', autouse=True)
    def setup_method(self, output_gate, transformer_impl):
        if transformer_impl == "native":
            if output_gate:
                pytest.skip("Native implementation does not support output gate.")
        self.transformer_impl = transformer_impl
        self.output_gate = output_gate
        Utils.destroy_model_parallel()

    def teardown_method(self):
        Utils.destroy_model_parallel()

    def run_self_attention(self, pg_collection):
        tensor_model_parallel_size = torch.distributed.get_world_size(pg_collection.tp)
        self.transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            attention_output_gate=self.output_gate,
            tensor_model_parallel_size=tensor_model_parallel_size,
            use_cpu_initialization=False,
            transformer_impl=self.transformer_impl,
        )
        if self.transformer_impl == "transformer_engine":
            attn_layer_spec = (
                get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules
            )
        else:
            attn_layer_spec = get_gpt_layer_local_spec().submodules.self_attention.submodules
        self.self_attention = SelfAttention(
            self.transformer_config,
            attn_layer_spec,
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=pg_collection,
        )

        config = self.self_attention.config
        sequence_length = 127
        micro_batch_size = 2

        self.self_attention.cuda()

        # [sequence length, batch size, hidden size]
        hidden_states = torch.ones(
            (sequence_length, micro_batch_size, self.self_attention.config.hidden_size),
            device='cuda',
        )
        hidden_states_ref = copy.deepcopy(hidden_states)

        output, bias = self.self_attention(hidden_states, None)
        assert config.recompute_granularity is None
        # Check if output and bias have the correct shape
        assert output.shape[0] == sequence_length
        assert output.shape[1] == micro_batch_size
        assert output.shape[2] == config.hidden_size
        assert bias.shape[0] == config.hidden_size

    @pytest.mark.internal
    def test_self_attention_mpu(self):

        tp_size = 4
        cp_size = 2
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size, context_parallel_size=cp_size
        )
        model_parallel_cuda_manual_seed(123)

        # Get TP and CP process groups from device mesh
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()

        pg_collection = ProcessGroupCollection(tp=tp_group, cp=cp_group)

        self.run_self_attention(pg_collection)

    @pytest.mark.skipif(
        version.parse(torch.__version__) < version.parse('2.3.0'),
        reason="Device mesh feature requires PyTorch 2.3 or later",
    )
    @pytest.mark.internal
    def test_self_attention_independent_pg_smoke(self):

        tp_size = 4
        cp_size = 2
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size, context_parallel_size=cp_size
        )
        model_parallel_cuda_manual_seed(123)

        # Initialize torch.distributed if not already initialized
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend='nccl')

        # Create HyperCommGrid with dimensions cp, tp (reversed from device mesh order)
        grid = HyperCommGrid([cp_size, tp_size], ["cp", "tp"])

        # Get TP and CP process groups from HyperCommGrid
        tp_group = grid.create_pg("tp")
        cp_group = grid.create_pg("cp")

        pg_collection = ProcessGroupCollection(tp=tp_group, cp=cp_group)

        self.run_self_attention(pg_collection)


def _test_parallel_attention_correctness(
    transformer_config,
    transformer_layer_spec,
    tmp_path_dist_ckpt,
    atol,
    rtol,
    cosine_similarity_threshold=None,
    relative_l2_threshold=0.1,
    tp=1,
    sp=False,
    cp=1,
    seed=123,
    sequence_length=256,
    micro_batch_size=4,
    sequence_packing=False,
    cp_partition_mode="zigzag",
    compare_param_grads=False,
    input_grad_atol=None,
    input_grad_rtol=None,
):
    # Model initialization function
    def initialize_gpt_model(
        config, pre_process=True, post_process=True, vp_stage=None, pg_collection=None
    ):
        gpt_model = GPTModel(
            config=config,
            transformer_layer_spec=transformer_layer_spec,
            vocab_size=128,
            max_sequence_length=sequence_length,
            pre_process=pre_process,
            post_process=post_process,
            vp_stage=vp_stage,
            pg_collection=pg_collection,
        )
        return gpt_model

    # Initialize baseline parallel state
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1
    )

    # Initialize input hidden states
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    input_hidden_states = (
        torch.rand((sequence_length, micro_batch_size, transformer_config.hidden_size))
        .cuda()
        .bfloat16()
        .requires_grad_(True)
    )

    with TempNamedDir(tmp_path_dist_ckpt / 'test_parallel_attn', sync=True) as ckpt_dir:
        # Set argument
        mock_args = parse_args(ignore_unknown_args=True)
        mock_args.save_tokenizer_assets = False
        set_args(mock_args)

        # Initialize baseline model
        init_basic_mock_args(mock_args, 1, 1, bf16=True)
        mock_args.context_parallel_size = 1
        mock_args.sequence_parallel = 1
        gpt_model = unwrap_model(get_model(initialize_gpt_model, config=transformer_config))

        # Initialize args and save checkpoint
        init_checkpointing_mock_args(mock_args, ckpt_dir, False)
        mock_args.no_save_optim = True
        mock_args.no_save_rng = True
        mock_args.no_load_optim = True
        mock_args.no_load_rng = True
        sync_checkpoint_config(mock_args)
        save_checkpoint(10, gpt_model, None, None, 0)

        def get_param_grad(param):
            grad = param.grad
            if grad is None:
                grad = getattr(param, "main_grad", None)
            if grad is None:
                return torch.zeros_like(param, dtype=torch.float32)
            return grad

        def zero_param_grads(module):
            for param in module.parameters():
                param.grad = None
                main_grad = getattr(param, "main_grad", None)
                if main_grad is not None:
                    main_grad.zero_()

        # Calculate baseline output
        attention = gpt_model[0].decoder.layers[0].self_attention
        zero_param_grads(attention)
        output_hidden_states_baseline, bias_hidden_states_baseline = attention(
            input_hidden_states, attention_mask=None
        )
        output_hidden_states_baseline.sum().backward()

        # Save baseline output
        input_grad_baseline = input_hidden_states.grad.detach()
        param_grads_baseline = None
        if compare_param_grads:
            param_grads_baseline = {
                name: get_param_grad(param).detach().float().clone()
                for name, param in attention.named_parameters()
                if param.requires_grad
            }
        output_hidden_states_baseline = output_hidden_states_baseline.detach()
        bias_hidden_states_baseline = bias_hidden_states_baseline
        if bias_hidden_states_baseline is not None:
            bias_hidden_states_baseline = bias_hidden_states_baseline.detach()
            has_bias = True
        else:
            has_bias = False

        # Initialize parallel model
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp, pipeline_model_parallel_size=1, context_parallel_size=cp
        )
        torch.manual_seed(seed)
        model_parallel_cuda_manual_seed(seed)
        transformer_config.context_parallel_size = cp
        transformer_config.tensor_model_parallel_size = tp
        transformer_config.sequence_parallel = sp
        transformer_config.cp_partition_mode = cp_partition_mode
        init_basic_mock_args(mock_args, tp, 1, bf16=True)
        mock_args.context_parallel_size = cp
        mock_args.sequence_parallel = sp
        mock_args.cp_partition_mode = cp_partition_mode
        gpt_model = unwrap_model(get_model(initialize_gpt_model, config=transformer_config))
        with mock.patch('megatron.training.checkpointing.check_checkpoint_args'):
            sync_checkpoint_config(mock_args)
            load_checkpoint(gpt_model, None, None)

        # Function to get tensor on this tp and cp rank
        cp_group = parallel_state.get_context_parallel_group()
        tp_rank = parallel_state.get_tensor_model_parallel_rank()

        def get_tensor_on_this_rank(tensor):
            if sequence_packing:
                tensor = tensor.transpose(0, 1).contiguous().view(-1, 1, *tensor.shape[2:])
                if cp > 1:
                    cu_seqlens_tensor = torch.tensor(
                        [i * sequence_length for i in range(micro_batch_size + 1)],
                        device=tensor.device,
                    )
                    batch = {"hidden_states": tensor, "cu_seqlens_padded": cu_seqlens_tensor}
                    get_cp_slice_for_thd(
                        batch,
                        cp_group,
                        keys=("hidden_states",),
                        cp_partition_mode=cp_partition_mode,
                    )
                    tensor = batch["hidden_states"]
            elif cp > 1:
                cp_rank = torch.distributed.get_rank(cp_group)
                if cp_partition_mode == "zigzag":
                    cp_idx = torch.tensor([cp_rank, 2 * cp - cp_rank - 1], device=tensor.device)
                elif cp_partition_mode == "contiguous":
                    cp_idx = torch.tensor([2 * cp_rank, 2 * cp_rank + 1], device=tensor.device)
                else:
                    raise ValueError(f"Unsupported test CP partition mode {cp_partition_mode!r}.")
                tensor = tensor.view(2 * cp, -1, *tensor.shape[1:])
                tensor = tensor.index_select(0, cp_idx).view(-1, *tensor.shape[2:])
            if tp > 1 and sp:
                sp_seg = tensor.shape[0] // tp
                tensor = tensor[tp_rank * sp_seg : (tp_rank + 1) * sp_seg]
            return tensor

        # Calculate parallel model output
        if sequence_packing:
            cu_seqlens = [i * sequence_length for i in range(micro_batch_size + 1)]
            packed_seq_params = make_test_packed_seq_params(cu_seqlens=cu_seqlens)
            packed_seq_params.cp_partition_mode = cp_partition_mode
        else:
            packed_seq_params = None
        input_hidden_states = get_tensor_on_this_rank(input_hidden_states)
        input_hidden_states = input_hidden_states.detach().requires_grad_(True)
        parallel_attention = gpt_model[0].decoder.layers[0].self_attention
        zero_param_grads(parallel_attention)
        output_hidden_states_parallel, bias_hidden_states_parallel = parallel_attention(
            input_hidden_states, attention_mask=None, packed_seq_params=packed_seq_params
        )
        output_hidden_states_parallel.sum().backward()
        param_grads_parallel = None
        if compare_param_grads:
            assert tp == 1, "Parameter gradient parity only supports unsharded parameters."
            param_grads_parallel = {}
            for name, param in parallel_attention.named_parameters():
                if param.requires_grad:
                    grad = get_param_grad(param)
                    if cp > 1:
                        torch.distributed.all_reduce(grad, group=cp_group)
                    param_grads_parallel[name] = grad.detach().float().clone()
        input_grad_parallel = input_hidden_states.grad.detach()

        # Check if the output is close
        output_hidden_states_baseline = get_tensor_on_this_rank(output_hidden_states_baseline)
        input_grad_baseline = get_tensor_on_this_rank(input_grad_baseline)

        assert torch.all(
            ~torch.isnan(output_hidden_states_baseline)
        ), "output_hidden_states_baseline contains nan"
        assert torch.all(
            ~torch.isinf(output_hidden_states_baseline)
        ), "output_hidden_states_baseline contains inf"
        assert torch.all(~torch.isnan(input_grad_baseline)), "input_grad_baseline contains nan"
        assert torch.all(~torch.isinf(input_grad_baseline)), "input_grad_baseline contains inf"
        assert torch.all(
            ~torch.isnan(output_hidden_states_parallel)
        ), "output_hidden_states_parallel contains nan"
        assert torch.all(
            ~torch.isinf(output_hidden_states_parallel)
        ), "output_hidden_states_parallel contains inf"
        assert torch.all(~torch.isnan(input_grad_parallel)), "input_grad_parallel contains nan"
        assert torch.all(~torch.isinf(input_grad_parallel)), "input_grad_parallel contains inf"
        if has_bias:
            assert torch.all(
                ~torch.isnan(bias_hidden_states_baseline)
            ), "bias_hidden_states_baseline contains nan"
            assert torch.all(
                ~torch.isinf(bias_hidden_states_baseline)
            ), "bias_hidden_states_baseline contains inf"
            assert torch.all(
                ~torch.isnan(bias_hidden_states_parallel)
            ), "bias_hidden_states_parallel contains nan"
            assert torch.all(
                ~torch.isinf(bias_hidden_states_parallel)
            ), "bias_hidden_states_parallel contains inf"

        def assert_close_or_cosine_similarity(
            baseline, parallel, tensor_name, tensor_atol=atol, tensor_rtol=rtol
        ):
            try:
                torch.testing.assert_close(
                    baseline,
                    parallel,
                    atol=tensor_atol,
                    rtol=tensor_rtol,
                    msg=lambda msg: f"Mismatch in {tensor_name}: {msg}",
                )
                return
            except AssertionError as close_error:
                if cosine_similarity_threshold is None:
                    raise close_error
                baseline_flat = baseline.flatten().float()
                parallel_flat = parallel.flatten().float()
                cosine_sim = torch.nn.functional.cosine_similarity(
                    baseline_flat.unsqueeze(0), parallel_flat.unsqueeze(0)
                ).item()
                diff_norm = torch.linalg.vector_norm((parallel_flat - baseline_flat).float())
                baseline_norm = torch.linalg.vector_norm(baseline_flat.float()).clamp_min(1e-12)
                relative_l2 = (diff_norm / baseline_norm).item()
                assert cosine_sim >= cosine_similarity_threshold, (
                    f"Mismatch in {tensor_name}: cosine similarity "
                    f"{cosine_sim} < {cosine_similarity_threshold}, "
                    f"while assert_close failed: {close_error}"
                )
                assert relative_l2 <= relative_l2_threshold, (
                    f"Mismatch in {tensor_name}: relative L2 "
                    f"{relative_l2} > {relative_l2_threshold}, "
                    f"while assert_close failed: {close_error}"
                )

        assert_close_or_cosine_similarity(
            output_hidden_states_baseline, output_hidden_states_parallel, "output_hidden_states"
        )
        assert_close_or_cosine_similarity(
            input_grad_baseline,
            input_grad_parallel,
            "input_grad",
            tensor_atol=atol if input_grad_atol is None else input_grad_atol,
            tensor_rtol=rtol if input_grad_rtol is None else input_grad_rtol,
        )
        if has_bias:
            assert_close_or_cosine_similarity(
                bias_hidden_states_baseline, bias_hidden_states_parallel, "bias_hidden_states"
            )
        if compare_param_grads:
            assert param_grads_baseline.keys() == param_grads_parallel.keys()
            for name, grad_baseline in param_grads_baseline.items():
                assert_close_or_cosine_similarity(
                    grad_baseline, param_grads_parallel[name], f"param_grad[{name}]"
                )

        Utils.destroy_model_parallel()


# TODO(yuzhongw): Add test case for fallback_to_eager_attn
@pytest.mark.parametrize("sequence_packing", [False, True])
@pytest.mark.parametrize("apply_rope_fusion", [False, True])
@pytest.mark.parametrize(
    ("tp", "sp", "cp"),
    [
        (4, False, 1),  # TP w/o SP
        (4, True, 1),  # TP w/ SP
        (1, False, 4),  # CP
        (2, False, 2),  # CP + TP w/o SP
        (2, True, 2),  # CP + TP w/ SP
    ],
)
@pytest.mark.parametrize("qk_layernorm", [False, True])
@pytest.mark.parametrize("output_gate", [False, True])
def test_parallel_attention_correctness(
    tmp_path_dist_ckpt,
    sequence_packing,
    apply_rope_fusion,
    tp,
    sp,
    cp,
    qk_layernorm,
    output_gate,
    run_config,
):
    transformer_config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        normalization="RMSNorm",
        bf16=True,
        qk_layernorm=qk_layernorm,
        apply_rope_fusion=apply_rope_fusion,
        attention_output_gate=output_gate,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )

    transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(qk_layernorm=qk_layernorm)
    atol, rtol = 1e-2, 1e-2

    _test_parallel_attention_correctness(
        transformer_config,
        transformer_layer_spec,
        tmp_path_dist_ckpt,
        atol=atol,
        rtol=rtol,
        tp=tp,
        sp=sp,
        cp=cp,
        seed=123,
        sequence_length=256,
        sequence_packing=sequence_packing,
    )


@pytest.mark.parametrize("sp", [True, False])
@pytest.mark.parametrize("output_gate", [False, True])
def test_parallel_attention_correctness_num_query_groups_less_than_tp_size(
    tmp_path_dist_ckpt, sp, output_gate, run_config
):
    transformer_config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=8,
        num_query_groups=2,
        normalization="RMSNorm",
        bf16=True,
        attention_output_gate=output_gate,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )

    transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec()
    atol, rtol = 1e-2, 1e-2

    _test_parallel_attention_correctness(
        transformer_config,
        transformer_layer_spec,
        tmp_path_dist_ckpt,
        atol=atol,
        rtol=rtol,
        tp=4,
        sp=sp,
        seed=123,
        sequence_length=256,
    )


@pytest.mark.single_rank
def test_qk_layernorm_from_config_fallback():
    """config.qk_layernorm=True with spec q/k_layernorm=None builds TENorm."""
    te_pytorch = pytest.importorskip("transformer_engine.pytorch")
    from dataclasses import replace

    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    try:
        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            qk_layernorm=True,
        )
        base = get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules
        submodules = replace(base, q_layernorm=None, k_layernorm=None)
        attn = SelfAttention(
            config,
            submodules,
            layer_number=1,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['tp', 'cp', 'dp']
            ),
        )
        assert isinstance(attn.q_layernorm, te_pytorch.LayerNorm)
        assert isinstance(attn.k_layernorm, te_pytorch.LayerNorm)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.single_rank
def test_qk_l2_norm_from_config_fallback():
    """config.qk_l2_norm=True with spec q/k_layernorm=None builds L2Norm."""
    pytest.importorskip("transformer_engine.pytorch")
    from dataclasses import replace

    from megatron.core.ops.norm.torch_norm import L2Norm

    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    try:
        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=True,
            qk_l2_norm=True,
        )
        base = get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules
        submodules = replace(base, q_layernorm=None, k_layernorm=None)
        attn = SelfAttention(
            config,
            submodules,
            layer_number=1,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=['tp', 'cp', 'dp']
            ),
        )
        assert isinstance(attn.q_layernorm, L2Norm)
        assert isinstance(attn.k_layernorm, L2Norm)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.single_rank
def test_qk_layernorm_spec_config_mismatch_raises():
    """Spec sets a concrete norm but config disables qk_layernorm/qk_l2_norm -> ValueError."""
    pytest.importorskip("transformer_engine")
    from dataclasses import replace

    from megatron.core.ops.norm.torch_norm import L2Norm

    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    try:
        config = TransformerConfig(
            num_layers=1, hidden_size=128, num_attention_heads=4, use_cpu_initialization=True
        )
        base = get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules
        submodules = replace(base, q_layernorm=L2Norm, k_layernorm=L2Norm)
        with pytest.raises(ValueError, match="qk_layernorm"):
            SelfAttention(
                config,
                submodules,
                layer_number=1,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                    required_pgs=['tp', 'cp', 'dp']
                ),
            )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.single_rank
class TestFlashDecodeSoftcapPlumbing:
    """The direct flash-attention paths bypass core_attention, so the cap must be passed there.

    Asserted by interception rather than by numerics: what matters is that the kwarg carries the
    configured value, and that it is absent entirely when softcapping is off, so runs that do not
    use it keep working against flash-attn builds that predate the kwarg.
    """

    def _call_flash_decode(self, softcap, kernel):
        """Invoke Attention.flash_decode with a stub self, returning the kernel's kwargs."""
        attn = mock.Mock()
        attn.config.attn_logit_softcapping = softcap
        attn._get_inference_softmax_offset.return_value = None
        t = torch.zeros(2, 1, 4, 8)
        with (
            mock.patch("megatron.core.transformer.attention.flash_attn_with_kvcache", kernel),
            mock.patch("megatron.core.transformer.attention.is_fa_min_version", return_value=True),
        ):
            Attention.flash_decode(
                attn,
                sequence_len_offset=torch.tensor([1]),
                query_layer=t,
                key_layer=t,
                value_layer=t,
                inference_key_memory=t,
                inference_value_memory=t,
                rotary_cos=None,
                rotary_sin=None,
            )
        return kernel.call_args.kwargs

    def test_softcap_is_passed_when_configured(self):
        kernel = mock.Mock(return_value=torch.zeros(2, 1, 4, 8))
        kwargs = self._call_flash_decode(50.0, kernel)
        assert kwargs["softcap"] == 50.0

    def test_softcap_kwarg_is_absent_when_disabled(self):
        """Omitted, not passed as 0.0, so older flash-attn builds are unaffected."""
        kernel = mock.Mock(return_value=torch.zeros(2, 1, 4, 8))
        kwargs = self._call_flash_decode(None, kernel)
        assert "softcap" not in kwargs


@pytest.mark.single_rank
class TestFlashAttention3SoftcapWrapper:
    """The FA3 wrapper filters kwargs against the runtime signature, which can drop the cap.

    That filtering exists because FA3 build signatures vary, so a build without `softcap`
    would discard it silently and run uncapped. Every other call site fails loudly instead,
    so this one is asserted rather than left to the filter.
    """

    def _wrapper(self, softcap, fake_forward):
        attn = mock.Mock()
        attn.config.attn_logit_softcapping = softcap
        attn.batch_invariant_mode = False
        t = torch.zeros(2, 4, 8)
        with mock.patch(
            "megatron.core.transformer.attention._flash_attn_forward", fake_forward, create=True
        ):
            return Attention._flash_attention_3_forward_wrapper(
                attn,
                q=t,
                k=t,
                v=t,
                max_seqlen_q=2,
                max_seqlen_k=2,
                cu_seqlens_q=None,
                seqlens_k=None,
                block_table=None,
                softmax_scale=1.0,
            )

    def test_cap_reaches_a_softcap_capable_build(self):
        seen = {}

        def fake_forward(q, k, v, softmax_scale, causal, softcap):
            seen["softcap"] = softcap
            return torch.zeros_like(q)

        self._wrapper(50.0, fake_forward)
        assert seen["softcap"] == 50.0

    def test_build_without_softcap_raises_instead_of_dropping_the_cap(self):
        def fake_forward(q, k, v, softmax_scale, causal):
            return torch.zeros_like(q)

        with pytest.raises(AssertionError, match="does not accept softcap"):
            self._wrapper(50.0, fake_forward)

    def test_build_without_softcap_is_fine_when_no_cap_is_configured(self):
        """Only the combination is rejected, so existing users are unaffected."""

        def fake_forward(q, k, v, softmax_scale, causal):
            return torch.zeros_like(q)

        self._wrapper(None, fake_forward)


@pytest.mark.single_rank
class TestFlashDecodeAndPrefillSoftcap:
    """The cap must reach every kernel flash_decode_and_prefill can dispatch to.

    There are four such call sites, reached by crossing prefill/decode with the FA4 and
    non-FA4 branches, and each passes the cap separately. Deleting it from any one of them
    leaves the other three passing, so each site is driven independently here.
    """

    # site -> (is_decode_only, (use_fa4, use_fa3), patched kernel, returns a tuple)
    _SITES = {
        "prefill_fa4": (False, (True, False), "flash_attn4_varlen_func", True),
        "prefill_fa2": (False, (False, False), "flash_attn_varlen_func", False),
        "decode_fa4": (True, (True, False), "flash_attn4_varlen_func", True),
        "decode_kvcache": (True, (False, False), "flash_attn_with_kvcache", False),
    }

    def _drive(self, site, softcap):
        """Run flash_decode_and_prefill down one branch, returning the kernel's kwargs."""
        is_decode_only, flash_version, kernel_name, returns_tuple = self._SITES[site]

        config = TransformerConfig(
            num_layers=1, hidden_size=128, num_attention_heads=4, attn_logit_softcapping=softcap
        )
        attn = mock.Mock()
        attn.config = config
        attn.layer_number = 1
        attn.batch_invariant_mode = False
        attn.softmax_scale = 1.0
        attn.training = False  # the function asserts this before dispatching
        attn._resolve_flash_version.return_value = flash_version

        # (num_requests * tokens_per_request, 1, heads, head_dim), which both branches accept:
        # prefill squeezes dim 1, decode reshapes on seqlens_k.shape[0] requests.
        q = torch.zeros(2, 1, 4, 8)
        kv = torch.zeros(2, 4, 8)
        out = torch.zeros(2, 4, 8) if not is_decode_only else torch.zeros(2, 1, 4, 8)
        if is_decode_only and returns_tuple:
            out = torch.zeros(2, 4, 8)  # FA4 decode reshapes the varlen output itself

        kernel = mock.Mock(return_value=(out, torch.zeros(4, 2)) if returns_tuple else out)
        with mock.patch(f"megatron.core.transformer.attention.{kernel_name}", kernel):
            Attention.flash_decode_and_prefill(
                attn,
                q=q,
                k=kv,
                v=kv,
                max_seqlen_q=1,
                max_seqlen_k=2,
                cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
                cu_seqlens_k=torch.tensor([0, 2, 4], dtype=torch.int32),
                seqlens_k=torch.tensor([2, 2], dtype=torch.int32),
                block_table=torch.zeros(2, 4, dtype=torch.int32),
                is_decode_only=is_decode_only,
            )
        return kernel.call_args.kwargs

    @pytest.mark.parametrize("site", list(_SITES))
    def test_cap_reaches_every_dispatch_site(self, site):
        assert self._drive(site, 50.0)["softcap"] == 50.0

    @pytest.mark.parametrize("site", list(_SITES))
    def test_cap_kwarg_is_omitted_at_every_site_when_disabled(self, site):
        """Omitted rather than passed as 0.0, so older flash-attn builds still work."""
        assert "softcap" not in self._drive(site, None)


@pytest.mark.single_rank
class TestFlashMLASoftcapRejected:
    """FlashMLA has no softcap support, so the combination must fail rather than half-apply.

    Without this the cap would be applied in prefill, which shares the non-MLA path, and
    silently dropped in decode, inside a single forward.
    """

    def test_mla_decode_rejects_a_configured_cap(self):
        from megatron.core.transformer.transformer_config import MLATransformerConfig

        attn = mock.Mock()
        attn.config = MLATransformerConfig(
            num_layers=1, hidden_size=128, num_attention_heads=4, attn_logit_softcapping=50.0
        )
        attn.layer_number = 1
        attn.batch_invariant_mode = False
        attn.softmax_scale = 1.0
        attn.training = False
        attn._resolve_flash_version.return_value = (False, False)

        with pytest.raises(AssertionError, match="does not support attention logit softcapping"):
            Attention.flash_decode_and_prefill(
                attn,
                q=torch.zeros(2, 1, 4, 8),
                k=torch.zeros(2, 4, 8),
                v=torch.zeros(2, 4, 8),
                max_seqlen_q=1,
                max_seqlen_k=2,
                cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
                cu_seqlens_k=torch.tensor([0, 2, 4], dtype=torch.int32),
                seqlens_k=torch.tensor([2, 2], dtype=torch.int32),
                block_table=torch.zeros(2, 4, dtype=torch.int32),
                is_decode_only=True,
            )


@pytest.mark.single_rank
class TestFlashAttention4NumSplits:
    """FA4 is asked to split the KV sequence only where it can.

    As of flash-attn-4 4.0.0b36, FA4 splits KV only on SM100/SM110; its Hopper forward asserts
    against split-KV, which dynamic inference triggers past ~512 KV tokens, or at any length
    under CUDA graphs.
    """

    @classmethod
    def setup_class(cls):
        # Attention needs real tensor- and context-parallel groups; a single rank's suffice.
        Utils.initialize_model_parallel(1, 1)

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    @pytest.fixture(autouse=True)
    def _fresh_device_cache(self):
        _fa4_can_split_kv.cache_clear()
        yield
        _fa4_can_split_kv.cache_clear()

    def test_cpu_initialization_does_not_query_the_device(self):
        """A layer built under CPU initialization leaves the CUDA device alone."""
        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            flash_attention_version=4,
            use_cpu_initialization=True,
        )
        submodules = SelfAttentionSubmodules(
            linear_qkv=IdentityOp, core_attention=IdentityOp, linear_proj=IdentityOp
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "cp"])
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch(
                "torch.cuda.current_device",
                side_effect=AssertionError("CPU initialization queried the CUDA device"),
            ),
        ):
            SelfAttention(
                config,
                submodules,
                layer_number=1,
                attn_mask_type=AttnMaskType.causal,
                pg_collection=pg_collection,
            )

    @pytest.mark.parametrize("is_decode_only", [False, True], ids=["prefill", "decode"])
    @pytest.mark.parametrize("batch_invariant_mode", [False, True])
    @pytest.mark.parametrize(
        "capability",
        [(8, 0), (9, 0), (10, 0), (11, 0), (12, 0)],
        ids=["sm80", "sm90", "sm100", "sm110", "sm120"],
    )
    def test_fa4_num_splits(self, capability, batch_invariant_mode, is_decode_only):
        """FA4's split heuristic (num_splits=0) runs only on SM100/SM110 and not batch-invariant."""
        config = TransformerConfig(
            num_layers=1, hidden_size=128, num_attention_heads=4, flash_attention_version=4
        )
        submodules = SelfAttentionSubmodules(
            linear_qkv=IdentityOp, core_attention=IdentityOp, linear_proj=IdentityOp
        )
        attn = SelfAttention(
            config,
            submodules,
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "cp"]),
        ).eval()
        attn.batch_invariant_mode = batch_invariant_mode
        kernel = mock.Mock(return_value=(torch.zeros(2, 4, 8), torch.zeros(4, 2)))
        with contextlib.ExitStack() as stack:
            # Fake the compute capability of the device the (CPU) test tensors stand for.
            stack.enter_context(mock.patch("torch.cuda.is_available", return_value=True))
            stack.enter_context(
                mock.patch("torch.cuda.get_device_capability", return_value=capability)
            )
            stack.enter_context(mock.patch("megatron.core.transformer.attention.HAVE_FA4", True))
            stack.enter_context(
                mock.patch("megatron.core.transformer.attention.flash_attn4_varlen_func", kernel)
            )
            attn.flash_decode_and_prefill(
                q=torch.zeros(2, 1, 4, 8),
                k=torch.zeros(2, 256, 4, 8),
                v=torch.zeros(2, 256, 4, 8),
                max_seqlen_q=1 if is_decode_only else 2,
                max_seqlen_k=1024,
                cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
                cu_seqlens_k=torch.tensor([0, 2, 4], dtype=torch.int32),
                seqlens_k=torch.tensor([2, 2], dtype=torch.int32),
                block_table=torch.zeros(2, 4, dtype=torch.int32),
                is_decode_only=is_decode_only,
            )
        kernel.assert_called_once()
        can_split = capability[0] in (10, 11) and not batch_invariant_mode
        assert kernel.call_args.kwargs["num_splits"] == (0 if can_split else 1)
