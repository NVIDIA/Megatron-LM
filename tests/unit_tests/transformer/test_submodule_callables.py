# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
import pytest
import torch

from megatron.core.models.common import fine_grained_callables as common_callables
from megatron.core.models.common.fine_grained_callables import build_layer_callables
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.transformer.moe.fused_a2a import reset_hybrid_ep_buffer
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.utils import is_te_min_version
from tests.unit_tests.a2a_overlap.utils import (
    DummyNode,
    DummyState,
    build_data,
    compare_captures,
    deterministic_mode,
    get_test_config,
    get_valid_flex_dispatcher_backend,
    get_valid_token_dispatcher_types,
    reset_model,
)
from tests.unit_tests.test_utilities import Utils


def run_model_ref_with_capture(model, input_tensors, iterations):
    """
    Runs the model in reference mode and captures outputs and gradients.

    Args:
        model: The transformer model to run.
        input_tensors: List of input tensors for each iteration.
        iterations: Number of iterations to run the model.

    Returns:
        dict: A dictionary containing model outputs and parameter gradients.
    """

    output_tensors = []
    for i in range(iterations):
        output = model(input_tensors[i].clone())[0]
        output_tensors.append(output)
        output.backward(torch.ones_like(output))

    capture = {"outputs": output_tensors}
    for name, param in model.named_parameters():
        capture[name] = param.grad

    return capture


def run_model_submodules_with_capture(model, input_tensors, microbatches):
    """
    Runs the model with all-to-all overlap optimization and captures outputs and gradients.

    Args:
        model: The transformer model to run.
        input_tensors: List of input tensors for each microbatch.
        microbatches: Number of microbatches to process.

    Returns:
        dict: A dictionary containing model outputs and parameter gradients.
    """

    for i in range(len(input_tensors)):
        input_tensors[i] = input_tensors[i].clone()

    output_tensors = []
    # get callables
    callables, dw = build_layer_callables(model)
    attn, dispatch, moe, combine, post_process = callables
    assert post_process is None
    dummy_model = DummyState()
    dummy_model.decoder = DummyState()
    dummy_model.decoder.final_layernorm = None
    for i in range(microbatches):
        # build mock func/state
        node = DummyNode()
        node.is_mtp = False
        node.chunk_state.model = dummy_model

        # attn fwd
        local_tokens, probs = attn(node, input_tensors[i])

        # dispatch fwd
        dispatched_tokens = dispatch(node, local_tokens, probs)

        # moe fwd
        expert_output = moe(node, dispatched_tokens)

        # combine fwd
        hidden_states = combine(node, expert_output)

        # loss
        output_tensors.append(hidden_states)
        hidden_states.backward(torch.ones_like(hidden_states))

    capture = {"outputs": output_tensors}
    for name, param in model.named_parameters():
        capture[name] = param.grad

    return capture


@pytest.mark.single_rank
@pytest.mark.parametrize("mtp_offset", [0, 1])
def test_mtp_pre_dispatch_applies_hybrid_empty_decoder_final_norm(monkeypatch, mtp_offset):
    """MTP slot boundaries preserve final-norm values and gradients."""

    from megatron.core.models.common.utils import TransformerLayerNode
    from megatron.core.models.hybrid.hybrid_model import HybridModel

    def inner_pre_dispatch(_node, hidden_states):
        return hidden_states

    def unused_forward(*_args, **_kwargs):
        raise AssertionError("only MTP pre-dispatch should run in this test")

    def fake_build_layer_callables(_layer):
        return (
            [inner_pre_dispatch, unused_forward, unused_forward, unused_forward, None],
            {"pre_dispatch_computation": object()},
        )

    class FakeMTPConfig:
        sequence_parallel = False
        attention_cp_layout = "zigzag"
        mtp_detach_heads = False

    class FakeMTPLayer:
        config = FakeMTPConfig()
        eh_proj = object()
        mtp_model_layer = object()
        cp_group = None
        _shift_and_embed = common_callables.MultiTokenPredictionLayer._shift_and_embed

        def _concat_embeddings(self, hidden_states, decoder_input):
            return hidden_states

        def _postprocess(self, hidden_states):
            return hidden_states

    monkeypatch.setattr(common_callables, "build_layer_callables", fake_build_layer_callables)
    monkeypatch.setattr(common_callables, "get_layer_moe_metadata", lambda _layer: (True, 1))
    monkeypatch.setattr(
        common_callables,
        "get_mtp_layer_offset",
        lambda _config, _vp_stage, pp_rank=None: mtp_offset,
    )

    model = HybridModel.__new__(HybridModel)
    torch.nn.Module.__init__(model)
    model.decoder = DummyState()
    model.decoder.layers = []
    model.decoder.final_norm = torch.nn.LayerNorm(3)
    reference_norm = torch.nn.LayerNorm(3)
    reference_norm.load_state_dict(model.decoder.final_norm.state_dict())
    model.embedding = lambda input_ids, position_ids: input_ids.T.unsqueeze(-1).float()
    model.vp_stage = None
    model.pg_collection = DummyState()
    model.pg_collection.pp = DummyState()
    model.pg_collection.pp.rank = lambda: 0

    node = TransformerLayerNode.__new__(TransformerLayerNode)
    node.before_detached = ()
    node.detached = ()
    node.default_backward_func = torch.autograd.backward
    node.chunk_state = DummyState()
    node.chunk_state.model = model
    node.chunk_state.input_ids = torch.tensor([[1, 2, 3]])
    node.chunk_state.position_ids = torch.tensor([[0, 1, 2]])
    node.chunk_state.padding_mask = torch.tensor([[False, False, True]])
    node.chunk_state.mtp_input_mask = torch.tensor([[True, False, True]])
    node.chunk_state.context = None
    node.chunk_state.packed_seq_params = None
    node.is_first_layer = True

    hidden_states = torch.arange(12, dtype=torch.float32).reshape(4, 1, 3).requires_grad_()
    reference_input = hidden_states.detach().clone().requires_grad_()
    reference_chunks = list(torch.chunk(reference_norm(reference_input), 1 + mtp_offset, dim=0))
    forward_funcs, _ = common_callables.build_mtp_layer_callables(FakeMTPLayer())

    output = forward_funcs[0](node, hidden_states)
    torch.testing.assert_close(output, reference_chunks[mtp_offset])
    for actual, expected in zip(node.chunk_state.mtp_hidden_states, reference_chunks):
        torch.testing.assert_close(actual, expected)
        assert actual.is_leaf

    torch.testing.assert_close(node.chunk_state.input_ids, torch.tensor([[2, 3, 0]]))
    torch.testing.assert_close(node.chunk_state.position_ids, torch.tensor([[1, 2, 0]]))
    torch.testing.assert_close(node.chunk_state.padding_mask, torch.tensor([[False, True, True]]))
    torch.testing.assert_close(
        node.chunk_state.mtp_input_mask, torch.tensor([[False, True, False]])
    )

    # MTP post-process runs its backward before pre-dispatch. Its copy of the
    # pre-dispatch output is detached by ScheduleNode at the slot boundary.
    scheduled_output = output.detach().requires_grad_()
    node.is_last_layer = True
    combined = forward_funcs[4](node, scheduled_output)
    coefficients = torch.arange(1, combined.numel() + 1, dtype=combined.dtype).reshape_as(combined)
    (combined * coefficients).square().sum().backward()
    node.backward_impl((output,), (scheduled_output.grad,))

    reference_combined = torch.cat(reference_chunks + [reference_chunks[mtp_offset]], dim=0)
    (reference_combined * coefficients).square().sum().backward()
    torch.testing.assert_close(hidden_states.grad, reference_input.grad)
    torch.testing.assert_close(model.decoder.final_norm.weight.grad, reference_norm.weight.grad)
    torch.testing.assert_close(model.decoder.final_norm.bias.grad, reference_norm.bias.grad)


@pytest.mark.single_rank
def test_mtp_pre_dispatch_shifts_hybrid_aux_padding_mask():
    """Each Hybrid MTP depth's inner layer routes with that depth's shifted padding mask."""

    from megatron.core.models.common.utils import TransformerLayerNode
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.core.transformer.layer_interface import AuxInputs

    seen_masks = []

    def inner_pre_dispatch(node, hidden_states):
        seen_masks.append(node.chunk_state.aux_inputs.padding_mask)
        return hidden_states

    def unused_forward(*_args, **_kwargs):
        raise AssertionError("only MTP pre-dispatch and post-process should run in this test")

    class FakeMTPConfig:
        sequence_parallel = False
        attention_cp_layout = "zigzag"
        mtp_detach_heads = False
        delay_wgrad_compute = False
        pipeline_model_parallel_size = 1

    class FakeMTPLayer:
        config = FakeMTPConfig()
        eh_proj = object()
        cp_group = None
        _shift_and_embed = common_callables.MultiTokenPredictionLayer._shift_and_embed

        def _concat_embeddings(self, hidden_states, decoder_input):
            return hidden_states

        def _postprocess(self, hidden_states):
            return hidden_states

    model = HybridModel.__new__(HybridModel)
    torch.nn.Module.__init__(model)
    model.decoder = DummyState()
    model.decoder.final_norm = None
    model.embedding = lambda input_ids, position_ids: input_ids.T.unsqueeze(-1).float()
    model.vp_stage = None
    model.pg_collection = DummyState()
    model.pg_collection.pp = DummyState()
    model.pg_collection.pp.rank = lambda: 0

    padding_mask = torch.tensor([[False, False, False, True]])
    aux_inputs = AuxInputs(padding_mask=padding_mask)
    state = DummyState()
    state.model = model
    state.input_ids = torch.tensor([[1, 2, 3, 4]])
    state.position_ids = torch.tensor([[0, 1, 2, 3]])
    state.padding_mask = padding_mask
    state.mtp_input_mask = None
    state.aux_inputs = aux_inputs
    state.context = None
    state.packed_seq_params = None

    forward_funcs, _ = common_callables.wrap_mtp_layer_callables(
        FakeMTPLayer(), [inner_pre_dispatch] + [unused_forward] * 3 + [None], {}
    )
    hidden_states = torch.arange(12, dtype=torch.float32).reshape(4, 1, 3)
    for depth in range(2):
        node = TransformerLayerNode.__new__(TransformerLayerNode)
        node.before_detached = ()
        node.detached = ()
        node.chunk_state = state
        node.is_first_layer = depth == 0
        node.is_last_layer = depth == 1
        hidden_states = forward_funcs[0](node, hidden_states)

    torch.testing.assert_close(seen_masks[0], torch.tensor([[False, False, True, True]]))
    torch.testing.assert_close(seen_masks[1], torch.tensor([[False, True, True, True]]))
    assert state.padding_mask is padding_mask

    forward_funcs[4](node, hidden_states)
    assert state.aux_inputs is aux_inputs
    torch.testing.assert_close(state.input_ids, torch.tensor([[1, 2, 3, 4]]))


class TestTransformerLayerSubmoduleCallables:
    """
    Test class for transformer layer submodule callables.

    This class contains tests to verify that the transformer layer submodule callables
    provide the same results as the reference implementation.
    """

    def setup_method(self, method):
        pass

    def teardown_method(self, method):
        reset_hybrid_ep_buffer()

    @pytest.mark.skipif(not is_te_min_version("1.9.0.dev0"), reason="Requires TE >= 1.9.0.dev0")
    @pytest.mark.parametrize(
        "grouped_gemm, dispatcher_type",
        [
            pytest.param(
                grouped_gemm,
                dispatcher_type,
                # All-to-all crashes (#7744) and grouped-GEMM hangs in dev:
                # https://github.com/NVIDIA/Megatron-LM/actions/runs/38128757991/job/114439165065
                marks=pytest.mark.flaky_in_dev if dispatcher_type == "alltoall" else (),
            )
            for grouped_gemm in [True, False]
            for dispatcher_type in get_valid_token_dispatcher_types()
        ],
    )
    @pytest.mark.parametrize("permute_fusion", [True, False])
    def test_1f1b_overlap(self, dispatcher_type, grouped_gemm, permute_fusion):
        """
        Tests the 1-forward-1-backward overlap optimization.

        This test verifies that the all-to-all overlap optimization produces
        the same results as the reference implementation.
        """

        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=4,
            expert_model_parallel_size=2,
            virtual_pipeline_model_parallel_size=2,
        )
        qk_layernorm = True
        extra_kwargs = {
            "moe_token_dispatcher_type": dispatcher_type,
            "moe_permute_fusion": permute_fusion,
            "qk_layernorm": qk_layernorm,
        }
        if dispatcher_type == "flex":
            extra_kwargs["moe_flex_dispatcher_backend"] = get_valid_flex_dispatcher_backend()
        config = get_test_config(extra_kwargs=extra_kwargs, moe_grouped_gemm=grouped_gemm)
        microbatches = 4
        with deterministic_mode():
            transformer_layer_submodules = get_gpt_layer_with_transformer_engine_submodules(
                num_experts=8,
                moe_grouped_gemm=grouped_gemm,
                qk_layernorm=qk_layernorm,
                multi_latent_attention=True,
            )
            model = TransformerLayer(config, transformer_layer_submodules)

            params = reset_model(model)
            input_tensors = [build_data() for _ in range(microbatches)]

            capture_ref = run_model_ref_with_capture(model, input_tensors, microbatches)
            reset_model(model, params)
            capture_callables = run_model_submodules_with_capture(
                model, input_tensors, microbatches
            )
            comp_res = compare_captures(capture_ref, capture_callables, True)
            assert comp_res[0], f"[rank {torch.distributed.get_rank()}] {comp_res[1]}"
            Utils.destroy_model_parallel()
