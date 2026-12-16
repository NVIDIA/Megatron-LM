# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Megatron-FSDP with EP overlap for HybridModel layer groups.

A bracketed pattern such as ``[M*E][M*E]`` keeps ``decoder.layers`` flat. The brackets set
only ``HybridStack.schedule_group_sizes``: the EP-overlap schedule runs each group as one
schedule layer, and it releases and completes the FSDP unit of each physical layer. This test
trains the same model in two ways and requires the same loss at every step and the same final
weights:

- reference: Megatron-FSDP forward and backward, without EP overlap;
- test: ``combined_1f1b_schedule_for_no_pipelining`` with ``overlap_moe_expert_parallel_comm``.

Both models use the default FSDP units, so every physical layer is its own unit.
"""

import gc

import pytest
import torch

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
from megatron.core.distributed.fsdp.src.megatron_fsdp.fully_shard import fully_shard_optimizer
from megatron.core.models.hybrid.hybrid_layer_allocation import HybridLayerPattern
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.ops.ssm.mamba2.mixer import HAVE_MAMBA_SSM
from megatron.core.pipeline_parallel.utils import set_streams
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from megatron.core.utils import is_causal_conv1d_min_version, is_te_min_version
from tests.unit_tests.a2a_overlap.utils import (
    apply_flex_backend_kwargs,
    assert_models_equal,
    build_input_data,
    deterministic_mode,
    fsdp_train_step,
    get_valid_dispatcher_configs,
    overlap_train_step,
    reset_model,
)

try:
    import causal_conv1d  # noqa: F401

    HAVE_CAUSAL_CONV1D = True
except ImportError:
    HAVE_CAUSAL_CONV1D = False

SEQ_LEN = 32
VOCAB_SIZE = 128
NUM_STEPS = 3
LR = 0.01


def _hybrid_config(hybrid_layer_pattern, extra_kwargs):
    """Return a TransformerConfig for a small HybridModel with EP=4."""
    return TransformerConfig(
        # deterministic_mode() sets NVTE_FUSED_ATTN=0, which the "auto" backend rejects.
        attention_backend="unfused",
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=4,
        deterministic_mode=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        num_layers=HybridLayerPattern.parse(hybrid_layer_pattern).num_layers(),
        hidden_size=512,
        num_attention_heads=8,
        num_query_groups=8,
        ffn_hidden_size=512,
        kv_channels=64,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        add_bias_linear=False,
        num_moe_experts=8,
        moe_grouped_gemm=True,
        moe_router_dtype="fp32",
        **extra_kwargs,
    )


def _wrap_hybrid_model(config, hybrid_layer_pattern, init_params=None):
    """Build a HybridModel, optionally load ``init_params``, and wrap it in Megatron-FSDP.

    Returns the wrapper, an SGD optimizer over its parameters, and the initial parameters.
    """
    model = HybridModel(
        config=config,
        hybrid_stack_spec=hybrid_stack_spec,
        vocab_size=VOCAB_SIZE,
        max_sequence_length=SEQ_LEN,
        hybrid_layer_pattern=hybrid_layer_pattern,
        pre_process=True,
        post_process=True,
    ).cuda()
    if init_params is None:
        init_params = reset_model(model)
    else:
        reset_model(model, init_params)
    wrapper = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            data_parallel_sharding_strategy="optim_grads_params",
            overlap_grad_reduce=True,
            overlap_param_gather=True,
            megatron_fsdp_main_params_dtype=None,
            # The model is not wrapped in Float16Module, so MambaMixer keeps A_log and D in
            # FP32 next to BF16 weights in one FSDP unit. Fused reduce/division rejects mixed
            # gradient dtypes in one coalesced bucket group.
            gradient_reduce_div_fusion=False,
        ),
        module=model,
    )
    optimizer = fully_shard_optimizer(optimizer=torch.optim.SGD(wrapper.parameters(), lr=LR))
    return wrapper, optimizer, init_params


def _assert_one_fsdp_unit_per_layer(wrapper, expected_group_sizes):
    """Check that each physical decoder layer is its own FSDP unit.

    The EP-overlap schedule releases parameters and completes gradients per physical layer, so
    bucketing must use the same units. A unit that spans several layers, such as the whole
    decoder, would let the schedule release parameters that a later layer of the same
    microbatch still needs.
    """
    fsdp = wrapper.module
    decoder = fsdp.module.decoder
    assert decoder.schedule_group_sizes == expected_group_sizes
    assert len(decoder.layers) == sum(expected_group_sizes)

    buffer = fsdp.param_and_grad_buffer
    unit_ids = []
    for index, layer in enumerate(decoder.layers):
        # Outside forward and backward, FSDP exposes optimizer DTensors. The bucket map keys
        # each one by its orig_param.
        layer_unit_ids = {
            buffer.parameter_groups[
                buffer.param_to_param_group[getattr(param, "orig_param", param)]
            ].fsdp_unit_id
            for param in layer.parameters()
        }
        assert len(layer_unit_ids) == 1 and None not in layer_unit_ids, (
            f"decoder.layers.{index} ({type(layer).__name__}) has FSDP unit ids "
            f"{layer_unit_ids}; expected one unit."
        )
        unit_ids.extend(layer_unit_ids)
    assert len(set(unit_ids)) == len(unit_ids), f"Layers share FSDP units: {unit_ids}"


class TestFSDPHybridOverlap:
    """Megatron-FSDP training of grouped HybridModel patterns with and without EP overlap."""

    @pytest.fixture(autouse=True)
    def model_parallel(self, shared_model_parallel):
        shared_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=4,
        )
        set_streams()
        # MoEAuxLossAutoScaler keeps the aux-loss scale in a class attribute. A plain backward
        # earlier in the process leaves a 0-dim tensor there, and the schedule's
        # set_loss_scale() cannot copy_ its size-1 scale into it.
        MoEAuxLossAutoScaler.main_loss_backward_scale = None
        yield
        MoEAuxLossAutoScaler.main_loss_backward_scale = None

    @pytest.mark.skipif(not is_te_min_version("2.3.0"), reason="Requires TE >= 2.3.0")
    @pytest.mark.parametrize("dispatcher_type,flex_backend", get_valid_dispatcher_configs())
    @pytest.mark.parametrize("shared_expert_intermediate_size", [None, 512])
    @pytest.mark.parametrize(
        "hybrid_layer_pattern,expected_group_sizes",
        [("[*E][*E]", (2, 2)), ("[M*E][M*E]", (3, 3)), ("[+E][+E]", (2, 2))],
    )
    def test_fsdp_hybrid_overlap_training_step(
        self,
        monkeypatch,
        dispatcher_type,
        flex_backend,
        shared_expert_intermediate_size,
        hybrid_layer_pattern,
        expected_group_sizes,
    ):
        """Per-step loss and final weights match bit for bit with and without EP overlap."""
        if "M" in hybrid_layer_pattern:
            if not (HAVE_MAMBA_SSM and HAVE_CAUSAL_CONV1D):
                pytest.skip("Mamba layers need mamba-ssm and causal-conv1d.")
            # deterministic_mode=True makes MambaMixer require the deterministic causal_conv1d
            # backward (causal-conv1d >= 1.6.0), which the environment opts into.
            if not is_causal_conv1d_min_version("1.6.0"):
                pytest.skip("Deterministic Mamba layers need causal-conv1d >= 1.6.0.")
            monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")
            monkeypatch.setenv("MAMBA_DETERMINISTIC", "1")

        extra_kwargs = apply_flex_backend_kwargs({}, dispatcher_type, flex_backend)
        if shared_expert_intermediate_size is not None:
            extra_kwargs["moe_shared_expert_intermediate_size"] = shared_expert_intermediate_size

        with deterministic_mode():
            data = build_input_data(seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE)

            ref_config = _hybrid_config(hybrid_layer_pattern, extra_kwargs)
            ref_fsdp, ref_opt, init_params = _wrap_hybrid_model(ref_config, hybrid_layer_pattern)

            test_config = _hybrid_config(
                hybrid_layer_pattern, {**extra_kwargs, "overlap_moe_expert_parallel_comm": True}
            )
            test_fsdp, test_opt, _ = _wrap_hybrid_model(
                test_config, hybrid_layer_pattern, init_params
            )

            for wrapper in (ref_fsdp, test_fsdp):
                _assert_one_fsdp_unit_per_layer(wrapper, expected_group_sizes)

            # Record the modules that the overlap schedule passes to the release callbacks.
            # The leftover buckets are freed at finish_grad_sync anyway, so a missed release
            # would not change the loss or the weights.
            test_mfsdp = test_fsdp.module
            released = {"forward": [], "backward": []}
            for direction, calls in released.items():
                attr = f"post_{direction}_release_module"

                def record(module, *args, _release=getattr(test_mfsdp, attr), _calls=calls):
                    _calls.append(module)
                    return _release(module, *args)

                monkeypatch.setattr(test_mfsdp, attr, record)
            decoder_layers = list(test_mfsdp.module.decoder.layers)

            rank = torch.distributed.get_rank()
            for step in range(NUM_STEPS):
                if hasattr(ref_fsdp, "set_is_first_microbatch"):
                    ref_fsdp.set_is_first_microbatch()
                ref_loss = fsdp_train_step(ref_fsdp, ref_opt, data)
                for calls in released.values():
                    calls.clear()
                test_loss = overlap_train_step(test_fsdp, test_opt, test_config, data)
                assert torch.equal(ref_loss, test_loss), (
                    f"[rank {rank}] Loss mismatch at step {step}: "
                    f"ref={ref_loss.item()}, test={test_loss.item()}"
                )
                # Each physical layer is released once per pass, also inside a group:
                # forward in layer order, backward in reverse layer order.
                assert released["forward"] == decoder_layers
                assert released["backward"] == decoder_layers[::-1]

            assert_models_equal(ref_fsdp, test_fsdp)

            del ref_fsdp, test_fsdp, ref_opt, test_opt
            gc.collect()
            torch.cuda.empty_cache()
