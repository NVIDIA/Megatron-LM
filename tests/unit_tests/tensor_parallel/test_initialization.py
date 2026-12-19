# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from functools import partial

import pytest
import torch
import torch.nn as nn

import megatron.core.parallel_state as ps
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TERowParallelLinear
from megatron.core.muon_h_initialization import initialize_muon_h_parameters
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import (
    ColumnParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.models.dist_utils import (
    prepare_existing_model_chunks_for_distributed_training,
)
from tests.unit_tests.test_utilities import Utils


def _model_process_groups() -> ProcessGroupCollection:
    """Build the explicit groups consumed by the model-initialization lifecycle."""
    return ProcessGroupCollection(
        tp=ps.get_tensor_model_parallel_group(),
        pp=ps.get_pipeline_model_parallel_group(),
        dp=ps.get_data_parallel_group(with_gtp_remat=False),
        cp=ps.get_context_parallel_group(),
        gtp_remat=ps.get_gtp_weight_remat_group(check_initialized=False),
        expt_tp=ps.get_expert_tensor_parallel_group(check_initialized=False),
        expt_gtp_remat=ps.get_expert_gtp_weight_remat_group(check_initialized=False),
    )


class Test:

    transformer_config = TransformerConfig(
        num_layers=1, hidden_size=12, num_attention_heads=4, use_cpu_initialization=True
    )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "enabled,perform_initialization", [(True, True), (False, True), (True, False)]
    )
    def test_default_hyperball_initialization_uses_fan_in_only_when_enabled(
        self, enabled, perform_initialization
    ):
        """The model lifecycle uses Gaussian draws, not projection to sqrt(d_out)."""
        Utils.initialize_model_parallel(1, 1)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            perform_initialization=perform_initialization,
        )
        model = nn.Linear(12, 8, bias=True)
        before = model.weight.detach().clone()
        bias_before = model.bias.detach().clone()
        torch.manual_seed(123)
        expected = torch.empty_like(model.weight).normal_(std=12**-0.5)
        torch.manual_seed(123)
        initializer = partial(initialize_muon_h_parameters, radius=None, eps=1e-15)
        result = prepare_existing_model_chunks_for_distributed_training(
            [model],
            config,
            _model_process_groups(),
            wrap_with_ddp=False,
            mixed_precision_wrapper=None,
            model_initializer=initializer if enabled else None,
        )
        torch.testing.assert_close(
            result[0].weight,
            expected if enabled and perform_initialization else before,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(result[0].bias, bias_before, rtol=0, atol=0)

    def test_fan_in_initialization_skips_excluded_and_shared_parameters(self):
        """Only managed matrices are sampled, and tied parameters consume one RNG draw."""
        model = nn.Module()
        model.weight = nn.Parameter(torch.empty(8, 16))
        model.tied = model.weight
        model.excluded = nn.Parameter(torch.ones(5, 4))
        model.excluded.use_muon = False
        model.embedding = nn.Parameter(torch.ones(5, 4))
        model.embedding.is_embedding_or_output_parameter = True
        model.frozen = nn.Parameter(torch.ones(5, 4), requires_grad=False)
        groups = ProcessGroupCollection(tp=None, expt_tp=None, gtp_remat=None, expt_gtp_remat=None)
        torch.manual_seed(111)
        expected = torch.empty(8, 16).normal_(std=16**-0.5)
        next_draw = torch.randn(3)
        torch.manual_seed(111)
        initialize_muon_h_parameters([model, model], groups, radius=None, eps=1e-15)
        torch.testing.assert_close(model.weight, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.randn(3), next_draw, rtol=0, atol=0)
        for param in (model.excluded, model.embedding, model.frozen):
            torch.testing.assert_close(param, torch.ones_like(param), rtol=0, atol=0)

    @pytest.mark.parametrize("eps,radius", [(0.0, None), (1e-3, 1e-4), (1e-3, float("nan"))])
    def test_invalid_hyperball_settings_leave_weights_unchanged(self, eps, radius):
        """Reject invalid settings before sampling or scaling any matrix."""
        model = nn.Linear(4, 3, bias=False, device="cpu")
        before = model.weight.detach().clone()
        with pytest.raises(ValueError, match="hyperball_(eps|radius)"):
            initialize_muon_h_parameters([model], ProcessGroupCollection(), radius=radius, eps=eps)
        torch.testing.assert_close(model.weight, before, rtol=0, atol=0)

    @pytest.mark.parametrize("explicit_replica", [False, True])
    def test_hyperball_ignores_partition_dim_on_replicated_weights(self, explicit_replica):
        """A stray partition dimension must not trigger TP slicing or a norm reduction."""
        model = nn.Linear(8, 4, bias=False, device="cpu")
        model.weight.partition_dim = 0
        if explicit_replica:
            model.weight.tensor_model_parallel = False
        groups = ProcessGroupCollection(tp=None, expt_tp=None, gtp_remat=None, expt_gtp_remat=None)
        torch.manual_seed(123)
        expected = torch.empty_like(model.weight).normal_(std=8**-0.5)
        torch.manual_seed(123)
        initialize_muon_h_parameters([model], groups, radius=None, eps=1e-15)
        torch.testing.assert_close(model.weight, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("radius", [None, 2.5])
    def test_hyperball_initialization_refreshes_master_weight_snapshot(self, radius):
        model = nn.Linear(8, 4, bias=False, device="cpu")
        snapshot = torch.full_like(model.weight, float("nan"))
        model.weight._high_precision_init_val = snapshot
        groups = ProcessGroupCollection(tp=None, expt_tp=None, gtp_remat=None, expt_gtp_remat=None)

        initialize_muon_h_parameters([model], groups, radius=radius, eps=1e-15)

        torch.testing.assert_close(snapshot, model.weight, rtol=0, atol=0)

    @pytest.mark.parametrize("fsdp_flag", ["use_torch_fsdp2", "use_megatron_fsdp"])
    def test_hyperball_meta_fsdp_init_is_rejected_instead_of_silently_skipped(self, fsdp_flag):
        """A deferred FSDP materializer cannot bypass the model initialization contract."""
        config = TransformerConfig(
            num_layers=1, hidden_size=12, num_attention_heads=4, init_model_with_meta_device=True
        )
        groups = ProcessGroupCollection(tp=None, expt_tp=None, gtp_remat=None, expt_gtp_remat=None)
        with pytest.raises(ValueError, match="materialized parameters before FSDP"):
            prepare_existing_model_chunks_for_distributed_training(
                [nn.Linear(12, 8, device="meta")],
                config,
                groups,
                wrap_with_ddp=False,
                model_initializer=partial(initialize_muon_h_parameters, radius=None, eps=1e-15),
                **{fsdp_flag: True},
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_muon_h_init_runs_before_distributed_wrapping(self):
        """The model initialization lifecycle should enforce a configured Hyperball radius."""
        Utils.initialize_model_parallel(1, 1)
        config = TransformerConfig(num_layers=1, hidden_size=12, num_attention_heads=4)
        model = nn.Linear(12, 12, bias=True, device="cuda")

        result = prepare_existing_model_chunks_for_distributed_training(
            [model],
            config,
            _model_process_groups(),
            wrap_with_ddp=False,
            mixed_precision_wrapper=None,
            model_initializer=partial(initialize_muon_h_parameters, radius=2.5, eps=1e-15),
        )

        torch.testing.assert_close(result[0].weight.norm(), torch.tensor(2.5, device="cuda"))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_muon_h_init_respects_disabled_parameter_initialization(self):
        """Checkpoint-oriented model construction should not modify uninitialized parameters."""
        Utils.initialize_model_parallel(1, 1)
        config = TransformerConfig(
            num_layers=1, hidden_size=12, num_attention_heads=4, perform_initialization=False
        )
        model = nn.Linear(12, 12, bias=False, device="cuda")
        weight_before = model.weight.detach().clone()

        result = prepare_existing_model_chunks_for_distributed_training(
            [model],
            config,
            _model_process_groups(),
            wrap_with_ddp=False,
            mixed_precision_wrapper=None,
            model_initializer=partial(initialize_muon_h_parameters, radius=2.5, eps=1e-15),
        )

        torch.testing.assert_close(result[0].weight, weight_before, rtol=0.0, atol=0.0)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_embedding_init(self):

        Utils.initialize_model_parallel(1, 1)
        torch.manual_seed(42)
        model_parallel_cuda_manual_seed(42)

        tp1 = VocabParallelEmbedding(
            num_embeddings=16,
            embedding_dim=4,
            init_method=self.transformer_config.init_method,
            config=self.transformer_config,
        ).weight
        Utils.destroy_model_parallel()

        Utils.initialize_model_parallel(4, 1)
        torch.manual_seed(42)
        model_parallel_cuda_manual_seed(41)  # intentionally different.
        tp4 = VocabParallelEmbedding(
            num_embeddings=16,
            embedding_dim=4,
            init_method=self.transformer_config.init_method,
            config=self.transformer_config,
        ).weight

        rank = ps.get_tensor_model_parallel_rank()
        assert tp4.shape[0] * 4 == tp1.shape[0]
        assert torch.equal(tp1[rank * 4 : (rank + 1) * 4], tp4)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_row_init(self):

        Utils.initialize_model_parallel(1, 1)
        torch.manual_seed(42)
        model_parallel_cuda_manual_seed(42)

        tp1 = RowParallelLinear(
            input_size=16,
            output_size=16,
            init_method=self.transformer_config.init_method,
            bias=True,
            input_is_parallel=False,
            config=self.transformer_config,
            skip_bias_add=False,
        ).weight
        Utils.destroy_model_parallel()

        Utils.initialize_model_parallel(4, 1)
        torch.manual_seed(42)
        model_parallel_cuda_manual_seed(41)  # intentionally different.
        tp4 = RowParallelLinear(
            input_size=16,
            output_size=16,
            init_method=self.transformer_config.init_method,
            bias=True,
            input_is_parallel=False,
            config=self.transformer_config,
            skip_bias_add=False,
        ).weight

        rank = ps.get_tensor_model_parallel_rank()
        assert tp4.shape[1] * 4 == tp1.shape[1]
        assert torch.equal(tp1[:, rank * 4 : (rank + 1) * 4], tp4)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_col_init(self):

        Utils.initialize_model_parallel(1, 1)
        torch.manual_seed(42)
        model_parallel_cuda_manual_seed(42)

        tp1 = ColumnParallelLinear(
            input_size=16,
            output_size=16,
            init_method=self.transformer_config.init_method,
            bias=True,
            config=self.transformer_config,
            skip_bias_add=False,
        ).weight
        Utils.destroy_model_parallel()

        Utils.initialize_model_parallel(4, 1)
        torch.manual_seed(42)
        model_parallel_cuda_manual_seed(41)  # intentionally different.
        tp4 = ColumnParallelLinear(
            input_size=16,
            output_size=16,
            init_method=self.transformer_config.init_method,
            bias=True,
            config=self.transformer_config,
            skip_bias_add=False,
        ).weight

        rank = ps.get_tensor_model_parallel_rank()
        assert tp4.shape[0] * 4 == tp1.shape[0]
        assert torch.equal(tp1[rank * 4 : (rank + 1) * 4], tp4)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.timeout(100)
    def test_te_col_init(self):

        Utils.initialize_model_parallel(1, 1)
        torch.manual_seed(42)
        model_parallel_cuda_manual_seed(42)

        tp1 = TEColumnParallelLinear(
            input_size=16,
            output_size=16,
            init_method=self.transformer_config.init_method,
            bias=True,
            config=self.transformer_config,
            skip_bias_add=False,
            gather_output=False,
            is_expert=False,
        ).weight
        Utils.destroy_model_parallel()

        Utils.initialize_model_parallel(4, 1)
        torch.manual_seed(42)
        model_parallel_cuda_manual_seed(41)  # intentionally different.
        tp4 = TEColumnParallelLinear(
            input_size=16,
            output_size=16,
            init_method=self.transformer_config.init_method,
            bias=True,
            config=self.transformer_config,
            skip_bias_add=False,
            gather_output=False,
            is_expert=False,
        ).weight

        if torch.distributed.get_rank() == 0:
            assert tp4.shape[0] * 4 == tp1.shape[0]
            assert torch.allclose(tp1[:4], tp4)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.timeout(100)
    def test_te_row_init(self):

        Utils.initialize_model_parallel(1, 1)
        torch.manual_seed(42)
        model_parallel_cuda_manual_seed(42)

        tp1 = TERowParallelLinear(
            input_size=16,
            output_size=16,
            init_method=self.transformer_config.init_method,
            bias=True,
            input_is_parallel=True,
            config=self.transformer_config,
            skip_bias_add=False,
            is_expert=False,
        ).weight
        Utils.destroy_model_parallel()

        Utils.initialize_model_parallel(4, 1)
        torch.manual_seed(42)
        model_parallel_cuda_manual_seed(41)  # intentionally different.
        tp4 = TERowParallelLinear(
            input_size=16,
            output_size=16,
            init_method=self.transformer_config.init_method,
            bias=True,
            input_is_parallel=True,
            config=self.transformer_config,
            skip_bias_add=False,
            is_expert=False,
        ).weight

        if torch.distributed.get_rank() == 0:
            assert tp4.shape[1] * 4 == tp1.shape[1]
            assert torch.allclose(tp1[:, :4], tp4)
