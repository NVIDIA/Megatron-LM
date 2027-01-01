# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import inspect
import logging
import os
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F
from packaging import version
from pytest import approx
from transformer_engine.pytorch.fp8 import check_fp8_support

from megatron.core import parallel_state
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.contexts import StaticInferenceContext
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.common.embeddings import rope_utils
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_spec,
    get_mlp_module_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.post_training.modelopt.gpt.model_specs import get_gpt_modelopt_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention import Attention
from megatron.core.transformer.cuda_graphs import delete_cuda_graphs
from megatron.core.transformer.enums import InferenceCudaGraphScope
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_fa_min_version, is_te_min_version
from tests.unit_tests.test_utilities import Utils


class TestGPTModel:

    def setup_method(self, method):
        os.environ.pop('NVTE_FUSED_ATTN', None)
        os.environ.pop('NVTE_FLASH_ATTN', None)
        os.environ.pop('NVTE_UNFUSED_ATTN', None)
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            embedding_init_method_std=1.0,  # Test that we can initialize the embedding weights to something else.
        )
        with patch('megatron.core.models.gpt.gpt_model.log_single_rank') as mock_log_single_rank:
            self.gpt_model = GPTModel(
                config=transformer_config,
                transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
                vocab_size=100,
                max_sequence_length=4,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
        self.mock_log_single_rank = mock_log_single_rank

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    def test_constructor(self):
        self.mock_log_single_rank.assert_called_once()
        _, level, message = self.mock_log_single_rank.call_args.args
        assert level == logging.WARNING
        assert message == (
            "GPTModel IS DEPRECATED. GPTModel is only accepting critical bug fixes, no new "
            "features. Please reference the migration guide "
            "`docs/user-guide/hybrid-model-migration.md` for details on how to use `HybridModel`"
        )

        assert isinstance(self.gpt_model, GPTModel)

        assert self.gpt_model.max_sequence_length == 4

        # Semantic names are stable even before a quantization recipe is selected.
        assert self.gpt_model.decoder.name == "decoder"

        num_weights = sum([p.numel() for p in self.gpt_model.parameters()])
        assert num_weights == 6240

    def test_constructor_rejects_hash_routed_moe(self):
        config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            num_moe_experts=4,
            moe_num_hash_layers=1,
            hash_moe_vocab_size=100,
            moe_token_dispatcher_type="alltoall",
            use_cpu_initialization=True,
        )

        with pytest.raises(ValueError, match="supported only by HybridModel"):
            GPTModel(
                config=config,
                transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
                vocab_size=100,
                max_sequence_length=4,
            )

    @pytest.mark.parametrize("mtp_num_layers", [None, 0, 1])
    def test_hsm_requires_two_mtp_layers(self, mtp_num_layers):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            mtp_num_layers=mtp_num_layers,
            mtp_hsm=True,
        )
        with pytest.raises(ValueError, match="mtp_hsm=True requires mtp_num_layers >= 2"):
            GPTModel(
                config=config,
                transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
                vocab_size=100,
                max_sequence_length=4,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )

        assert config.mtp_hsm is True

    def test_rejects_hybrid_mtp_override(self):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            mtp_hybrid_override_pattern="*",
        )
        with pytest.raises(
            ValueError, match="mtp_hybrid_override_pattern is not supported by GPTModel"
        ):
            GPTModel(
                config=config,
                transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
                vocab_size=100,
                max_sequence_length=4,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )

    @pytest.mark.internal
    def test_set_input_tensor(self):
        config: TransformerConfig = self.gpt_model.config
        sequence_length = self.gpt_model.max_sequence_length
        micro_batch_size = 2

        # [sequence length, batch size, hidden size]
        input_tensor = torch.ones((sequence_length, micro_batch_size, config.hidden_size))

        self.gpt_model.set_input_tensor(input_tensor)

        assert self.gpt_model.decoder.input_tensor.shape[0] == sequence_length
        assert self.gpt_model.decoder.input_tensor.shape[1] == micro_batch_size
        assert self.gpt_model.decoder.input_tensor.shape[2] == config.hidden_size

    def test_embedding_init(self):
        """Test that we can initialize the embedding weights to something else. This test could be added to any model."""
        config: TransformerConfig = self.gpt_model.config
        assert self.gpt_model.embedding.word_embeddings.weight.std().cpu().item() == approx(
            config.embedding_init_method_std, abs=1e-1
        )
        assert self.gpt_model.embedding.word_embeddings.weight.mean().cpu().item() == approx(
            0.0, abs=1e-1
        )

    @pytest.mark.internal
    def test_post_process_forward(self):
        _ = self.gpt_model.config
        sequence_length = self.gpt_model.max_sequence_length
        micro_batch_size = 2

        self.gpt_model.cuda()

        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        ).cuda()

        logits = self.gpt_model.forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )

        assert logits.shape[0] == micro_batch_size
        assert logits.shape[1] == sequence_length
        assert logits.shape[2] == self.gpt_model.vocab_size

    @pytest.mark.internal
    def test_output_processor_forward(self):
        config: TransformerConfig = self.gpt_model.config
        sequence_length = self.gpt_model.max_sequence_length
        micro_batch_size = 2

        self.gpt_model.cuda()
        self.gpt_model.eval()

        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        labels = (input_ids + 1) % self.gpt_model.vocab_size
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        ).cuda()

        context = {"selected_token_positions": torch.tensor([0, 2], device="cuda")}
        created = {}
        seen = {}

        def output_processor(**kwargs):
            seen.update(kwargs)
            logits, _ = kwargs["output_layer"](
                kwargs["hidden_states"],
                weight=kwargs["output_weight"],
                runtime_gather_output=kwargs["runtime_gather_output"],
            )
            logits = kwargs["scale_logits"](logits).transpose(0, 1).contiguous().float()
            token_logprobs = F.log_softmax(logits, dim=-1).gather(
                dim=-1, index=kwargs["labels"].unsqueeze(-1)
            )
            token_logprobs = token_logprobs.squeeze(-1)
            result = {
                "payload": token_logprobs.index_select(
                    1, kwargs["context"]["selected_token_positions"]
                ),
                "tag": "structured",
            }
            created["result"] = result
            return result

        with torch.no_grad():
            logits = self.gpt_model.forward(
                input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
            ).float()
            expected = F.log_softmax(logits, dim=-1).gather(dim=-1, index=labels.unsqueeze(-1))
            expected = expected.squeeze(-1).index_select(1, context["selected_token_positions"])

            output = self.gpt_model.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                labels=labels,
                output_processor=output_processor,
                output_processor_context=context,
            )

        assert output is created["result"]
        assert isinstance(output, dict)
        assert torch.allclose(output["payload"], expected)
        assert output["tag"] == "structured"
        assert seen["context"] is context
        assert seen["output_layer"] is self.gpt_model.output_layer
        assert seen["output_weight"] is None
        assert seen["output_layer"].weight is not None
        assert seen["labels"] is labels
        assert seen["runtime_gather_output"] is None
        assert seen["config"] is config
        assert seen["compute_language_model_loss"].__self__ is self.gpt_model
        assert seen["scale_logits"].__self__ is self.gpt_model

    @pytest.mark.internal
    def test_build_schedule_plan_threads_output_processor(self):
        sequence_length = self.gpt_model.max_sequence_length
        micro_batch_size = 2

        self.gpt_model.cuda()

        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        labels = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        ).cuda()

        context = {"loss_mask": torch.ones_like(labels)}

        seen = {}

        def output_processor(**kwargs):
            seen.update(kwargs)
            return kwargs["hidden_states"].sum()

        schedule_plan = self.gpt_model.build_schedule_plan(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_processor=output_processor,
            output_processor_context=context,
        )

        assert schedule_plan.state.output_processor is output_processor
        assert schedule_plan.state.output_processor_context is context

        schedule_plan.state.decoder_input = None
        schedule_plan.state.rotary_pos_emb = None
        schedule_plan.state.rotary_pos_cos = None
        schedule_plan.state.rotary_pos_sin = None
        schedule_plan.state.sequence_len_offset = None

        hidden_states = torch.randn(
            sequence_length,
            micro_batch_size,
            self.gpt_model.config.hidden_size,
            device="cuda",
            requires_grad=True,
        )
        output = schedule_plan.post_process.forward(hidden_states)

        assert output.item() == pytest.approx(hidden_states.sum().item())
        assert seen["context"] is context
        assert seen["labels"] is labels
        assert seen["output_layer"] is self.gpt_model.output_layer


def test_get_mlp_module_spec_interface():
    # Get the function signature
    sig = inspect.signature(get_mlp_module_spec)

    # Define the expected signature
    expected_params = {
        "use_te": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "num_experts": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "moe_grouped_gemm": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "fp8": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "use_te_op_fuser": inspect.Parameter.POSITIONAL_OR_KEYWORD,
    }

    expected_defaults = {
        "use_te": True,
        "num_experts": None,
        "moe_grouped_gemm": True,
        "fp8": None,
        "use_te_op_fuser": False,
    }

    # Check expected parameters are in function signature
    for param_name, param_kind in expected_params.items():
        assert param_name in sig.parameters, f"Unexpected parameter: {param_name}"
        assert (
            param_kind is sig.parameters[param_name].kind
        ), f"Wrong kind for parameter: {param_name}"

    # Check default values
    sig_defaults = {
        k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty
    }
    for k, v in expected_defaults.items():
        assert (
            k in sig_defaults and v == sig_defaults[k]
        ), f"Default value of {sig_defaults[k]} does not match the expected value of {v} for parameter {k}."


@pytest.mark.skipif(
    not is_te_min_version("1.13.0"), reason="TEFusedMLP is only supported with TE 1.13+."
)
class TestGPTWithFusedOps:
    """GPT model with Transformer Engine operation-based API"""

    def setup_method(self, method) -> None:
        os.environ.pop('NVTE_FUSED_ATTN', None)
        os.environ.pop('NVTE_FLASH_ATTN', None)
        os.environ.pop('NVTE_UNFUSED_ATTN', None)
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        transformer_config = TransformerConfig(
            num_layers=2, hidden_size=12, num_attention_heads=4, use_cpu_initialization=True
        )
        self.gpt_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(use_te_op_fuser=True),
            vocab_size=100,
            max_sequence_length=4,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def teardown_method(self, method) -> None:
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    def test_forward(self) -> None:
        _ = self.gpt_model.config
        sequence_length = self.gpt_model.max_sequence_length
        micro_batch_size = 2

        self.gpt_model.cuda()

        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
        ).cuda()

        logits = self.gpt_model.forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
        )

        assert logits.shape[0] == micro_batch_size
        assert logits.shape[1] == sequence_length
        assert logits.shape[2] == self.gpt_model.vocab_size


@pytest.mark.skipif(
    not is_te_min_version("1.13.0"), reason="TEFusedMLP is only supported with TE 1.13+."
)
@pytest.mark.parametrize("num_experts", [None, 4])
@pytest.mark.parametrize("gated_linear_unit", [True, False])
def test_gpt_with_te_activation_func(num_experts, gated_linear_unit):
    """Test GPT model with Transformer Engine activation function"""

    # setup
    os.environ.pop('NVTE_FUSED_ATTN', None)
    os.environ.pop('NVTE_FLASH_ATTN', None)
    os.environ.pop('NVTE_UNFUSED_ATTN', None)
    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    transformer_config = TransformerConfig(
        num_layers=2,
        hidden_size=512,
        num_attention_heads=4,
        use_cpu_initialization=True,
        add_bias_linear=False,
        use_te_activation_func=True,
        bias_activation_fusion=False,
        gated_linear_unit=gated_linear_unit,
        num_moe_experts=num_experts,
        moe_grouped_gemm=(num_experts is not None),
        moe_token_dispatcher_type="alltoall",
    )
    gpt_model = GPTModel(
        config=transformer_config,
        transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(
            num_experts=num_experts, use_te_activation_func=True
        ),
        vocab_size=128,
        max_sequence_length=128,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )

    # test
    sequence_length = gpt_model.max_sequence_length
    micro_batch_size = 2

    gpt_model.cuda()

    data = list(range(sequence_length))
    input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
    position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
    attention_mask = torch.ones(
        (micro_batch_size, 1, sequence_length, sequence_length), dtype=bool
    ).cuda()

    logits = gpt_model.forward(
        input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask
    )

    assert logits.shape[0] == micro_batch_size
    assert logits.shape[1] == sequence_length
    assert logits.shape[2] == gpt_model.vocab_size

    # teardown
    Utils.destroy_model_parallel()


class TestGPTModelWithCustomPG:
    def setup_method(self, method):
        Utils.destroy_model_parallel()
        Utils.initialize_distributed()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(
        version.parse(torch.__version__) < version.parse('2.3.0'),
        reason="Device mesh feature requires PyTorch 2.3 or later",
    )
    @pytest.mark.parametrize(
        "tp_size, dp_size, cp_size", [(1, 8, 1), (2, 4, 1)]  # TP 1, DP 8, CP 1  # TP 2, DP 4, CP 1
    )
    def test_gpt_model_with_custom_pg(self, tp_size, dp_size, cp_size):

        # Create HyperCommGrid with dimensions tp, cp, ep, pp, dp (reversed from device mesh order)
        grid = HyperCommGrid([tp_size, cp_size, 1, 1, dp_size], ["tp", "cp", "ep", "pp", "dp"])

        tp_group = grid.create_pg("tp")
        cp_group = grid.create_pg("cp")
        pp_group = grid.create_pg("pp")
        ep_group = grid.create_pg("ep")
        embd_group_ranks = parallel_state.default_embedding_ranks(
            torch.distributed.get_process_group_ranks(pp_group)
        )
        embd_group = torch.distributed.new_group(
            ranks=embd_group_ranks, timeout=timedelta(minutes=30)
        )
        pg_collection = ProcessGroupCollection(
            tp=tp_group, cp=cp_group, pp=pp_group, ep=ep_group, embd=embd_group
        )

        model_parallel_cuda_manual_seed(
            1234, tp_rank=tp_group.rank(), ep_rank=ep_group.rank(), etp_rank=tp_group.rank()
        )
        transformer_config = TransformerConfig(
            num_layers=2, hidden_size=1024, num_attention_heads=16, use_cpu_initialization=False
        )
        self.gpt_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=512,
            pg_collection=pg_collection,
            post_process=False,
        )

        # Check that model weights are distributed as expected when using TP
        assert (
            self.gpt_model.decoder.layers[0].self_attention.linear_qkv.weight.shape[0]
            == (1024 * 3) / tp_size
        )
        assert self.gpt_model.decoder.layers[0].self_attention.linear_qkv.weight.shape[1] == 1024
        assert self.gpt_model.decoder.layers[0].self_attention.linear_proj.weight.shape[0] == 1024
        assert (
            self.gpt_model.decoder.layers[0].self_attention.linear_proj.weight.shape[1]
            == 1024 / tp_size
        )

        # Check that the logits output shape is correct
        sequence_length = self.gpt_model.max_sequence_length
        micro_batch_size = 2

        self.gpt_model.cuda()

        input_ids = torch.ones(micro_batch_size, sequence_length, dtype=torch.int64, device="cuda")
        position_ids = torch.ones(
            micro_batch_size, sequence_length, dtype=torch.int64, device="cuda"
        )

        logits = self.gpt_model.forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=None
        )

        assert logits.shape[0] == sequence_length
        assert logits.shape[1] == micro_batch_size
        assert logits.shape[2] == self.gpt_model.config.hidden_size


class TestGPTWithDynamicInference:
    """Tests GPTModel with dynamic inference."""

    @torch.inference_mode()
    def setup_method(self, method):
        fp8_available, reason_for_no_fp8 = check_fp8_support()
        if not fp8_available:
            pytest.skip(reason_for_no_fp8)

        os.environ.pop('NVTE_FUSED_ATTN', None)
        os.environ.pop('NVTE_FLASH_ATTN', None)
        os.environ.pop('NVTE_UNFUSED_ATTN', None)
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

        transformer_config = TransformerConfig(
            num_layers=8,
            hidden_size=256,
            num_attention_heads=8,
            use_cpu_initialization=True,
            params_dtype=torch.bfloat16,
            bf16=True,
            fp8="hybrid",
            fp8_recipe="tensorwise",
        )

        self.gpt_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=128,
            max_sequence_length=DynamicInferenceContext.TOKEN_ROUNDER,
            parallel_output=True,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        self.gpt_model = Float16Module(self.gpt_model.config, self.gpt_model)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @torch.inference_mode()
    def test_dynamic_inference_padding_with_fp8(self):
        """
        Tests that logits for padded tokens are zeroed out for fp8 inference.
        """
        self.gpt_model.cuda()
        self.gpt_model.eval()
        config = self.gpt_model.config

        inference_context = DynamicInferenceContext(
            model_config=TransformerConfig(
                params_dtype=config.params_dtype,
                num_layers=config.num_layers,
                kv_channels=config.hidden_size // config.num_attention_heads,
                num_attention_heads=config.num_attention_heads,
            ),
            inference_config=InferenceConfig(
                max_sequence_length=self.gpt_model.module.max_sequence_length,
                buffer_size_gb=1.0,
                block_size_tokens=256,
                materialize_only_last_token_logits=False,
            ),
        )

        # Add a request with 10 tokens. Since 10 is not a multiple of 64,
        # this will create padding up to the padded length of 64.
        active_token_count = 10
        request = DynamicInferenceRequest(
            request_id=0,
            prompt_tokens=torch.arange(0, active_token_count, dtype=torch.long, device='cuda'),
            sampling_params=SamplingParams(num_tokens_to_generate=1),
        )
        inference_context.add_request(request)

        # Prepares the context, including calculating the padded token count.
        inference_context.initialize_attention_state()

        assert inference_context.active_token_count == active_token_count
        assert inference_context.padded_active_token_count == DynamicInferenceContext.TOKEN_ROUNDER

        # Prepare inputs for the forward pass.
        padded_token_count = inference_context.padded_active_token_count
        input_ids, position_ids = inference_context.current_input_and_position_ids()

        # Run the forward pass with inference parameters.
        with InferenceMode.active():
            logits = self.gpt_model.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=None,
                inference_context=inference_context,
                runtime_gather_output=True,
            )

        # Verify the output shape.
        assert logits.shape[0] == 1
        assert logits.shape[1] == padded_token_count
        assert logits.shape[2] == self.gpt_model.module.vocab_size

        # Extract the logits corresponding to the padding tokens (from index 10 to 63).
        padding_start_idx = inference_context.active_token_count
        padding_end_idx = inference_context.padded_active_token_count
        padding_logits = logits[0, padding_start_idx:padding_end_idx, :]

        # Assert that all padding logits are zero.
        assert torch.all(padding_logits == 0.0), "Logits for padding tokens are not all zero."


class TestGPTDynamicInferencePaddingWithCudaGraphs:
    """Padding-token zeroing must hold when a forward is replayed from a CUDA graph.

    The zeroing only runs for FP8/FP4 models, so these BF16 tests patch
    `is_using_quantization_scales` to exercise it without FP8 hardware.
    """

    def setup_method(self, method):
        os.environ.pop('NVTE_FUSED_ATTN', None)
        os.environ.pop('NVTE_FLASH_ATTN', None)
        os.environ.pop('NVTE_UNFUSED_ATTN', None)
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123, inference_rng_tracker=True, force_reset_rng=True)

    def teardown_method(self, method):
        delete_cuda_graphs()
        model_parallel_cuda_manual_seed(123, force_reset_rng=True)
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_fa_min_version("2.7.3"), reason="need latest flash attn for dynamic batching"
    )
    @pytest.mark.parametrize(
        "inference_cuda_graph_scope", [InferenceCudaGraphScope.layer, InferenceCudaGraphScope.block]
    )
    @torch.inference_mode()
    def test_padding_logits_are_zero_after_cuda_graph_replay(self, inference_cuda_graph_scope):
        """Replaying a graph with fewer real tokens than it holds still zeroes the padding rows.

        Graphs are captured the way the engine captures them, with dummy requests that fill
        the graph. Prefill attention never writes the rows of padding tokens, so the test
        poisons those rows to stand in for stale memory.
        """
        config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            use_cpu_initialization=True,
            params_dtype=torch.bfloat16,
            bf16=True,
            cuda_graph_impl="local",
            inference_cuda_graph_scope=inference_cuda_graph_scope,
            inference_rng_tracker=True,
        )
        model = GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=128,
            max_sequence_length=DynamicInferenceContext.TOKEN_ROUNDER,
            parallel_output=True,
        )
        model = Float16Module(config, model).cuda().eval()

        context = DynamicInferenceContext(
            model_config=TransformerConfig(
                params_dtype=config.params_dtype,
                num_layers=config.num_layers,
                kv_channels=config.hidden_size // config.num_attention_heads,
                num_attention_heads=config.num_attention_heads,
            ),
            # Prefill steps only have 64-token graphs.
            inference_config=InferenceConfig(
                max_sequence_length=DynamicInferenceContext.TOKEN_ROUNDER,
                buffer_size_gb=1.0,
                block_size_tokens=256,
                max_tokens=DynamicInferenceContext.TOKEN_ROUNDER,
                max_requests=4,
                materialize_only_last_token_logits=False,
                num_cuda_graphs=1,
                use_cuda_graphs_for_non_decode_steps=True,
            ),
        )

        # Rows of the attention kernel output at or past this index get a stale value.
        stale_from = torch.zeros(1, dtype=torch.int32, device="cuda")
        flash_decode_and_prefill = Attention.flash_decode_and_prefill

        def flash_decode_and_prefill_with_stale_rows(self, *args, **kwargs):
            output = flash_decode_and_prefill(self, *args, **kwargs)
            rows = torch.arange(output.shape[0], dtype=torch.int32, device=output.device)
            is_stale = (rows >= stale_from).view(-1, *([1] * (output.dim() - 1)))
            return output.masked_fill(is_stale, 1.0e4)

        def forward():
            input_ids, position_ids = context.current_input_and_position_ids()
            with InferenceMode.active():
                return model.forward(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    attention_mask=None,
                    inference_context=context,
                    runtime_gather_output=True,
                )

        with (
            patch.object(
                Attention, "flash_decode_and_prefill", flash_decode_and_prefill_with_stale_rows
            ),
            patch(
                "megatron.core.transformer.attention.is_using_quantization_scales",
                return_value=True,
            ),
            patch(
                "megatron.core.models.gpt.gpt_model.is_using_quantization_scales", return_value=True
            ),
        ):
            for graph_batch_dimensions in context.cuda_graph_batch_dimensions_list:
                context.initialize_attention_state(
                    construct_graph_dimensions=graph_batch_dimensions
                )
                stale_from.fill_(context.padded_active_token_count)
                forward()
                context.reset()

            active_token_count = 10
            context.add_request(
                DynamicInferenceRequest(
                    request_id=0,
                    prompt_tokens=torch.arange(active_token_count, dtype=torch.long, device='cuda'),
                    sampling_params=SamplingParams(num_tokens_to_generate=1),
                )
            )
            context.initialize_attention_state()
            assert context.using_cuda_graph_this_step()
            stale_from.fill_(active_token_count)
            logits = forward()

        padding_logits = logits[0, active_token_count : context.padded_active_token_count, :]
        assert padding_logits.numel() > 0
        assert torch.all(padding_logits == 0.0), "Logits for padding tokens are not all zero."


def _yarn_gpt_model(apply_rope_fusion, rotary_fraction):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        use_cpu_initialization=True,
        params_dtype=torch.bfloat16,
        bf16=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        apply_rope_fusion=apply_rope_fusion,
        # Peaked attention, so a wrong power of the YaRN factor in the logits shows in the output.
        init_method_std=0.1,
    )
    # YaRN settings are attributes on the config, not TransformerConfig fields. Concentration
    # factor 0.1 * ln(32) + 1, as in gpt-oss.
    config.yarn_rotary_scaling_factor = 32.0
    config.yarn_original_max_position_embeddings = 4096
    config.yarn_beta_fast = 32.0
    config.yarn_beta_slow = 1.0
    config.yarn_mscale = 1.0
    config.yarn_mscale_all_dim = 0.0
    config.yarn_correction_range_round_to_int = True
    model = GPTModel(
        config=config,
        transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
        vocab_size=128,
        max_sequence_length=DynamicInferenceContext.TOKEN_ROUNDER,
        position_embedding_type="yarn",
        parallel_output=True,
    )
    if rotary_fraction < 1.0:
        # YarnRotaryEmbedding covers the whole head whatever rotary_percent is. Narrow its table,
        # as a model with its own partial RoPE table would pass it.
        yarn_forward = model.rotary_pos_emb.forward

        def partial_yarn_forward(*args, **kwargs):
            emb, mscale = yarn_forward(*args, **kwargs)
            freqs = emb[..., : emb.shape[-1] // 2]
            freqs = freqs[..., : int(freqs.shape[-1] * rotary_fraction)]
            return torch.cat((freqs, freqs), dim=-1), mscale

        model.rotary_pos_emb.forward = partial_yarn_forward
    return model


def _drop_rotary_pos_emb(module, args, kwargs):
    kwargs["rotary_pos_emb"] = None
    return args, kwargs


def _yarn_dynamic_logits(model, prompt, next_token, decode_model=None, decode_rope=True):
    """Logits of a prefill step and one decode step with dynamic batching. The decode step runs
    `decode_model` (default `model`) on the KV cache the prefill wrote, and passes
    rotary_pos_emb=None to attention if `decode_rope` is False."""
    config = model.config
    context = DynamicInferenceContext(
        model_config=TransformerConfig(
            params_dtype=config.params_dtype,
            num_layers=config.num_layers,
            kv_channels=config.kv_channels,
            num_attention_heads=config.num_attention_heads,
        ),
        inference_config=InferenceConfig(
            max_sequence_length=DynamicInferenceContext.TOKEN_ROUNDER,
            buffer_size_gb=1.0,
            block_size_tokens=256,
            materialize_only_last_token_logits=False,
        ),
    )
    context.add_request(
        DynamicInferenceRequest(
            request_id=0,
            prompt_tokens=prompt,
            sampling_params=SamplingParams(num_tokens_to_generate=2),
        )
    )
    logits = []
    for step in range(2):
        step_model = decode_model if step == 1 and decode_model is not None else model
        hooks = []
        if step == 1 and not decode_rope:
            hooks = [
                module.register_forward_pre_hook(_drop_rotary_pos_emb, with_kwargs=True)
                for module in step_model.modules()
                if isinstance(module, Attention)
            ]
        context.initialize_attention_state()
        input_ids, position_ids = context.current_input_and_position_ids()
        with InferenceMode.active():
            out = step_model.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=None,
                inference_context=context,
                runtime_gather_output=True,
            )
        for hook in hooks:
            hook.remove()
        logits.append(out[0, : context.active_token_count].float())
        if step == 0:
            context.update_requests(
                active_requests_mask=torch.ones(1, dtype=torch.int32, device="cuda"),
                new_tokens=next_token,
            )
    return logits


def _yarn_static_logits(model, prompt, next_token):
    """Last-token logits of a prefill step and one decode step with static batching."""
    context = StaticInferenceContext(
        max_batch_size=1, max_sequence_length=DynamicInferenceContext.TOKEN_ROUNDER
    )
    logits = []
    offset = 0
    for tokens in (prompt, next_token):
        if offset > 0:
            context.enable_decode_mode()
        context.sequence_len_offset = offset
        position_ids = torch.arange(offset, offset + tokens.numel(), device="cuda")
        with InferenceMode.active():
            out = model.forward(
                input_ids=tokens.unsqueeze(0),
                position_ids=position_ids.unsqueeze(0),
                attention_mask=None,
                inference_context=context,
                runtime_gather_output=True,
            )
        logits.append(out[0].float())
        offset += tokens.numel()
    return logits


class TestYarnRopeFusionInference:
    """YaRN with RoPE fusion puts the concentration factor squared in the softmax scale. With an
    inference context, RoPE keeps the factor (as without RoPE fusion) and q gives the square back,
    so keys cached after RoPE are the same with or without RoPE fusion. The logits must match the
    path without RoPE fusion, also when one path reads a KV cache that the other wrote."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("rotary_fraction", [1.0, 0.5])
    @pytest.mark.parametrize("batching", ["dynamic", "static"])
    @torch.inference_mode()
    def test_prefill_and_decode_match_unfused(self, batching, rotary_fraction):
        if batching == "dynamic" and not is_fa_min_version("2.7.3"):
            pytest.skip("need latest flash attn for dynamic batching")
        unfused = _yarn_gpt_model(False, rotary_fraction)
        fused = _yarn_gpt_model(True, rotary_fraction)
        fused.load_state_dict(unfused.state_dict())
        attention = fused.decoder.layers[0].self_attention
        assert attention._yarn_factor_in_softmax_scale
        unfused = Float16Module(unfused.config, unfused).cuda().eval()
        fused = Float16Module(fused.config, fused).cuda().eval()

        prompt = torch.arange(1, 11, dtype=torch.long, device="cuda")
        next_token = torch.tensor([7], device="cuda")
        run = _yarn_dynamic_logits if batching == "dynamic" else _yarn_static_logits
        ref_steps = run(unfused, prompt, next_token)
        with patch.object(
            rope_utils, "fused_apply_rotary_pos_emb", wraps=rope_utils.fused_apply_rotary_pos_emb
        ) as fused_rope:
            got_steps = run(fused, prompt, next_token)
        # Inference keeps the factor in RoPE, so TE's fused RoPE doesn't run.
        assert fused_rope.call_count == 0
        for got, ref in zip(got_steps, ref_steps):
            # The paths round differently in BF16; one wrong power of the factor is off by 8e-2 or
            # more.
            torch.testing.assert_close(got, ref, rtol=0, atol=4e-2 * ref.abs().max().item())

    @pytest.mark.parametrize(
        "prefill_fused, decode_fused, decode_rope",
        [(True, False, True), (False, True, True), (True, True, False)],
        ids=["fused_prefill_unfused_decode", "unfused_prefill_fused_decode", "decode_without_rope"],
    )
    @torch.inference_mode()
    def test_kv_cache_transition_matches_unfused(self, prefill_fused, decode_fused, decode_rope):
        """A KV cache written with RoPE fusion is read without it and the other way around, as when
        a prefill worker hands its cache to a decode worker. A decode step without RoPE reads prompt
        keys cached with RoPE. Each must give the logits of the path without RoPE fusion."""
        if not is_fa_min_version("2.7.3"):
            pytest.skip("need latest flash attn for dynamic batching")
        unfused = _yarn_gpt_model(False, 1.0)
        fused = _yarn_gpt_model(True, 1.0)
        fused.load_state_dict(unfused.state_dict())
        assert fused.decoder.layers[0].self_attention._yarn_factor_in_softmax_scale
        unfused = Float16Module(unfused.config, unfused).cuda().eval()
        fused = Float16Module(fused.config, fused).cuda().eval()

        prompt = torch.arange(1, 11, dtype=torch.long, device="cuda")
        next_token = torch.tensor([7], device="cuda")
        ref_steps = _yarn_dynamic_logits(unfused, prompt, next_token, decode_rope=decode_rope)
        got_steps = _yarn_dynamic_logits(
            fused if prefill_fused else unfused,
            prompt,
            next_token,
            decode_model=fused if decode_fused else unfused,
            decode_rope=decode_rope,
        )
        for got, ref in zip(got_steps, ref_steps):
            torch.testing.assert_close(got, ref, rtol=0, atol=4e-2 * ref.abs().max().item())


def test_get_transformer_layer_spec_forwards_use_te_activation_func():
    """Test that _get_transformer_layer_spec forwards use_te_activation_func.

    Regression test for https://github.com/NVIDIA/Megatron-LM/issues/2770
    The --use-te-activation-func flag was silently ignored for non-MoE GPT
    models because _get_transformer_layer_spec did not forward the parameter
    to get_gpt_layer_with_transformer_engine_spec.
    """
    mock_config = MagicMock()
    mock_config.use_te_activation_func = True
    mock_config.use_kitchen = False
    mock_config.use_kitchen_attention = False
    mock_config.kitchen_attention_backend = "sdpa"

    mock_args = MagicMock()
    mock_args.num_experts = None
    mock_args.moe_grouped_gemm = False
    mock_args.qk_layernorm = False
    mock_args.multi_latent_attention = False
    mock_args.experimental_attention_variant = None
    mock_args.moe_use_legacy_grouped_gemm = False
    mock_args.qk_l2_norm = False

    with (
        patch('gpt_builders.get_args', return_value=mock_args),
        patch('gpt_builders.get_gpt_layer_with_transformer_engine_spec') as mock_spec_fn,
    ):
        from gpt_builders import _get_transformer_layer_spec

        _get_transformer_layer_spec(use_te=True, config=mock_config)

        mock_spec_fn.assert_called_once()
        _, call_kwargs = mock_spec_fn.call_args
        assert (
            call_kwargs.get('use_te_activation_func') is True
        ), "use_te_activation_func must be forwarded from config"


def test_gpt_builder_forwards_rope_scaling_factor(run_config):
    """Test that gpt_builder forwards rope_scaling_factor to GPTModel.

    Regression test for https://github.com/NVIDIA/Megatron-LM/issues/6305
    The --rope-scaling-factor flag was silently ignored because gpt_builder
    passed rope_scaling but not rope_scaling_factor, so GPTModel always fell
    back to its default factor of 8.0.
    """
    run_config.tokenizer.padded_vocab_size = 512
    mock_config = MagicMock()

    mock_args = MagicMock()
    mock_args.spec = None
    mock_args.transformer_impl = "transformer_engine"
    mock_args.experimental_attention_variant = None
    mock_args.num_experts = None
    mock_args.heterogeneous_layers_config_path = None
    mock_args.mtp_num_layers = None
    mock_args.use_rope_scaling = True
    mock_args.rope_scaling_factor = 32.0

    with (
        patch('gpt_builders.GPTModel') as mock_gpt_model,
        patch('gpt_builders._get_transformer_layer_spec'),
    ):
        from gpt_builders import gpt_builder

        gpt_builder(mock_args, pre_process=True, post_process=True, config=mock_config)

        mock_gpt_model.assert_called_once()
        _, call_kwargs = mock_gpt_model.call_args
        assert call_kwargs["vocab_size"] == 512
        assert (
            call_kwargs.get('rope_scaling_factor') == 32.0
        ), "rope_scaling_factor must be forwarded from args"


@pytest.mark.parametrize(
    ("init_model_with_meta_device", "use_cpu_initialization", "fp8_output_proj"),
    [
        pytest.param(False, False, False, id="eager"),
        pytest.param(True, False, False, id="meta"),
        pytest.param(True, True, False, id="meta_cpu_init"),
        pytest.param(
            True,
            False,
            True,
            id="meta_te_lm_head",
            marks=pytest.mark.skipif(
                not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10),
                reason="MXFP8 output projection requires Blackwell (SM >= 10)",
            ),
        ),
    ],
)
def test_tied_embedding_copies_match_across_pipeline_stages(
    init_model_with_meta_device, use_cpu_initialization, fp8_output_proj
):
    """The last-stage copy of a tied embedding equals the first-stage embedding at construction,
    also when the model is built on the meta device (the TE LM head is a tied copy that is meta)."""
    Utils.initialize_model_parallel(pipeline_model_parallel_size=2)
    model_parallel_cuda_manual_seed(123)
    params_dtype = torch.bfloat16 if fp8_output_proj else torch.float32
    fp8_kwargs = (
        dict(bf16=True, fp8="hybrid", fp8_recipe="mxfp8", fp8_output_proj=True)
        if fp8_output_proj
        else {}
    )
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        pipeline_model_parallel_size=2,
        pipeline_dtype=params_dtype,
        params_dtype=params_dtype,
        # Distinct init distributions, so the copies cannot already match before the sync.
        embedding_init_method_std=1.0,
        init_model_with_meta_device=init_model_with_meta_device,
        use_cpu_initialization=use_cpu_initialization,
        **fp8_kwargs,
    )
    # CPU initialization under meta-device initialization is the ModelOpt checkpoint-load flow,
    # which builds with the ModelOpt spec; TE linear layers cannot be CPU-initialized on meta.
    transformer_layer_spec = (
        get_gpt_modelopt_spec(config)
        if use_cpu_initialization
        else get_gpt_layer_with_transformer_engine_spec()
    )
    with torch.device("meta") if init_model_with_meta_device else nullcontext():
        model = GPTModel(
            config=config,
            transformer_layer_spec=transformer_layer_spec,
            vocab_size=128,
            max_sequence_length=8,
            pre_process=parallel_state.is_pipeline_first_stage(),
            post_process=parallel_state.is_pipeline_last_stage(),
            share_embeddings_and_output_weights=True,
        )

    # The decoder keeps the production device placement (ModelOpt materializes it after
    # construction), so the cases above exercise the real layers rather than a stand-in.
    assert any(p.is_meta for p in model.decoder.parameters()) == init_model_with_meta_device
    weight = model.shared_embedding_or_output_weight()
    assert not weight.is_meta
    embd_group = parallel_state.get_embedding_group()
    reference = weight.detach().clone()
    torch.distributed.broadcast(
        reference, src=torch.distributed.get_process_group_ranks(embd_group)[0], group=embd_group
    )
    assert torch.equal(weight, reference)

    Utils.destroy_model_parallel()


@pytest.mark.parametrize("share_embeddings_and_output_weights", [True, False])
def test_word_embedding_marker_reaches_tied_copies_only(share_embeddings_and_output_weights):
    """Input-embedding transforms reach a tied output copy, but not an untied output head."""
    Utils.initialize_model_parallel(pipeline_model_parallel_size=2)
    model_parallel_cuda_manual_seed(123)
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
    )
    model = GPTModel(
        config=config,
        transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
        vocab_size=128,
        max_sequence_length=8,
        pre_process=parallel_state.is_pipeline_first_stage(),
        post_process=parallel_state.is_pipeline_last_stage(),
        share_embeddings_and_output_weights=share_embeddings_and_output_weights,
    )

    if parallel_state.is_pipeline_first_stage():
        assert model.embedding.word_embeddings.weight.is_word_embedding_parameter
    if parallel_state.is_pipeline_last_stage():
        marked = getattr(model.output_layer.weight, "is_word_embedding_parameter", False)
        assert marked == share_embeddings_and_output_weights

    Utils.destroy_model_parallel()


class _FakeProcessGroup:
    """Process group stand-in exposing only the rank and size that a sequence split reads."""

    def __init__(self, rank, size) -> None:
        self._rank = rank
        self._size = size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


@pytest.mark.parametrize("embedding_scatters", [True, False])
def test_preprocess_splits_padding_mask_over_model_tp_group(monkeypatch, embedding_scatters):
    """Under sequence parallelism the padding mask is split over ``pg_collection.tp``.

    Regression test for https://github.com/NVIDIA/Megatron-LM/issues/7452 (finding 5): the
    decoder input was split over the model's TP group but the MoE padding mask over the global
    TP group, so a rank whose rank differs between the two groups masked tokens it does not hold.
    """
    sequence_length, batch_size, hidden_size = 8, 2, 4
    model_tp_group = _FakeProcessGroup(rank=1, size=2)
    # Stands in for the global TP group that an omitted ``group`` falls back to.
    global_tp_group = _FakeProcessGroup(rank=0, size=2)
    scatter_groups = []

    def fake_scatter(tensor, group=None):
        group = global_tp_group if group is None else group
        scatter_groups.append(group)
        chunk = tensor.shape[0] // group.size()
        return tensor[group.rank() * chunk : (group.rank() + 1) * chunk]

    monkeypatch.setattr(
        "megatron.core.models.gpt.gpt_model.tensor_parallel.scatter_to_sequence_parallel_region",
        fake_scatter,
    )
    # Each hidden state holds its token position, so the output shows which tokens a rank holds.
    embeddings = (
        torch.arange(sequence_length, dtype=torch.float32)
        .view(sequence_length, 1, 1)
        .expand(sequence_length, batch_size, hidden_size)
    )
    chunk = sequence_length // model_tp_group.size()
    local_tokens = torch.arange(sequence_length)[
        model_tp_group.rank() * chunk : (model_tp_group.rank() + 1) * chunk
    ]
    # The embedding either splits over its own tp_group (pg_collection.tp) or leaves it to GPTModel.
    embedding = MagicMock(
        return_value=embeddings[local_tokens] if embedding_scatters else embeddings
    )
    embedding.scatter_to_sequence_parallel = embedding_scatters
    model = SimpleNamespace(
        pre_process=True,
        embedding=embedding,
        config=SimpleNamespace(sequence_parallel=True, multi_latent_attention=False),
        pg_collection=SimpleNamespace(tp=model_tp_group),
        position_embedding_type="none",
    )
    padding_mask = torch.zeros(batch_size, sequence_length, dtype=torch.bool)
    padding_mask[0, 3:] = True
    padding_mask[1, 6:] = True

    output = GPTModel._preprocess(
        model,
        input_ids=torch.zeros(batch_size, sequence_length, dtype=torch.long),
        position_ids=torch.arange(sequence_length).repeat(batch_size, 1),
        padding_mask=padding_mask,
    )
    decoder_input, local_padding_mask = output[0], output[5]

    assert torch.equal(decoder_input[:, 0, 0].long(), local_tokens)
    assert torch.equal(local_padding_mask, padding_mask[:, local_tokens])
    # Every split, the padding mask included, uses the model's TP group.
    assert all(group is model_tp_group for group in scatter_groups)
