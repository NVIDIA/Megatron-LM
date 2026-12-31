# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DistributedDataParallelConfig.skip_grad_zero_single_microbatch: with one micro-batch per
iteration the grad buffers are not zero-filled and every main_grad producer overwrites instead.

The buffers are poisoned with NaN before the backward pass, so any producer that accumulates,
or leaves an element unwritten (an expert without tokens), shows up as NaN or as a bitwise
difference from the zero-filled reference.
"""

import os

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed import distributed_data_parallel as ddp_module
from megatron.core.distributed.distributed_data_parallel import SKIP_GRAD_ZERO_MIN_TE_VERSION
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    init_num_microbatches_calculator,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.enums import AttnBackend
from megatron.core.utils import is_te_min_version
from tests.unit_tests.test_utilities import Utils

try:
    import fused_weight_gradient_mlp_cuda  # noqa: F401

    HAVE_WGRAD_FUSION = True
except ImportError:
    HAVE_WGRAD_FUSION = False

try:
    from transformer_engine.pytorch.fp8 import check_mxfp8_support

    HAVE_MXFP8, _ = check_mxfp8_support()
except ImportError:
    HAVE_MXFP8 = False

SEQ_LENGTH = 64
MICRO_BATCH_SIZE = 2
VOCAB_SIZE = 512
NUM_EXPERTS = 4
EMPTY_EXPERT = 1


def _init_microbatches(num_microbatches):
    destroy_num_microbatches_calculator()
    dp_size = Utils.world_size
    init_num_microbatches_calculator(
        rank=Utils.rank,
        rampup_batch_size=None,
        global_batch_size=MICRO_BATCH_SIZE * dp_size * num_microbatches,
        micro_batch_size=MICRO_BATCH_SIZE,
        data_parallel_size=dp_size,
    )


def _gpt_model(fused_grouped_mlp):
    """Two MoE layers covering every main_grad producer kind: TE fused wgrad GEMMs (QKV, proj,
    experts), Megatron's fused LM-head wgrad and embedding wgrad (apex / gradient accumulation
    fusion), and autograd gradients the DDP hook writes (norms, q/k-norms, router)."""
    model_parallel_cuda_manual_seed(123)
    kwargs = {}
    if fused_grouped_mlp:
        kwargs = dict(
            fp8="e4m3",
            fp8_recipe="mxfp8",
            use_transformer_engine_op_fuser=True,
            moe_mlp_glu_interleave_size=32,
        )
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        ffn_hidden_size=256,
        num_moe_experts=NUM_EXPERTS,
        moe_ffn_hidden_size=128,
        moe_router_topk=1,
        moe_router_pre_softmax=True,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        normalization="RMSNorm",
        qk_layernorm=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_backend=AttnBackend.unfused,
        bf16=True,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=HAVE_WGRAD_FUSION,
        **kwargs,
    )
    model = GPTModel(
        config=config,
        transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(
            num_experts=NUM_EXPERTS, moe_grouped_gemm=True, qk_layernorm=True
        ),
        vocab_size=VOCAB_SIZE,
        max_sequence_length=SEQ_LENGTH,
        share_embeddings_and_output_weights=False,
        position_embedding_type="rope",
    ).cuda()
    # Expert EMPTY_EXPERT never wins the top-1 choice, so it receives no tokens.
    for layer in model.decoder.layers:
        layer.mlp.router.gating = _without_expert(layer.mlp.router.gating, EMPTY_EXPERT)
    return config, model


def _without_expert(gating, expert):
    offset = torch.zeros(NUM_EXPERTS, device="cuda")
    offset[expert] = 1.0e4

    def masked_gating(input):
        logits = gating(input)
        return logits - offset.to(logits.dtype)

    return masked_gating


def _batch():
    generator = torch.Generator(device="cuda").manual_seed(1234 + Utils.rank)
    tokens = torch.randint(
        0, VOCAB_SIZE, (MICRO_BATCH_SIZE, SEQ_LENGTH), device="cuda", generator=generator
    )
    position_ids = torch.arange(SEQ_LENGTH, device="cuda").expand(MICRO_BATCH_SIZE, -1)
    return tokens, position_ids, torch.roll(tokens, -1, dims=1)


def _uses_cutedsl_grouped_mlp(model):
    """Whether the experts run Transformer Engine's CuTe-DSL fused grouped MLP (whose weight
    gradients come from the cuDNN frontend grouped wgrad kernel)."""
    from transformer_engine.pytorch.ops.fused import GroupedMLP_CuTeGEMMGLU

    for layer in model.decoder.layers:
        for sequential in getattr(layer.mlp.experts, "_fused_ops", None) or ():
            for group in getattr(sequential, "_module_groups", None) or []:
                for entry in getattr(group, "_backward_ops", None) or []:
                    op = entry[0] if isinstance(entry, tuple) else entry
                    if isinstance(op, GroupedMLP_CuTeGEMMGLU):
                        return True
    return False


def _grad_buffers(ddp):
    return ddp.buffers + ddp.expert_parallel_buffers


def _iteration(ddp, batch, poison=False):
    """zero_grad_buffer, one forward/backward, finish_grad_sync; returns the grad buffers."""
    ddp.zero_grad_buffer()
    if poison:
        for buffer in _grad_buffers(ddp):
            for param, (start, end, _) in buffer.param_index_map.items():
                buffer.grad_data[start:end].fill_(float("nan"))
    tokens, position_ids, labels = batch
    loss = ddp(tokens, position_ids, None, labels=labels)
    loss.float().sum().backward()
    ddp.finish_grad_sync()
    torch.cuda.synchronize()
    return [buffer.grad_data.clone() for buffer in _grad_buffers(ddp)]


def _assert_bitwise_equal(actual, expected):
    for a, e in zip(actual, expected, strict=True):
        assert not torch.isnan(a).any()
        assert torch.equal(a.view(torch.int16), e.view(torch.int16))


def _param_grads(ddp, buffers):
    """Each parameter's slice of grad buffers returned by `_iteration`, by parameter name."""
    names = {param: name for name, param in ddp.module.named_parameters()}
    grads = {}
    for buffer, data in zip(_grad_buffers(ddp), buffers, strict=True):
        for param, (start, end, _) in buffer.param_index_map.items():
            grads[names[param]] = data[start:end]
    return grads


def _assert_within_reference_spread(ddp, actual, reference, repeat):
    """Gradients the reference reproduces bit for bit must match it bit for bit. The others
    (downstream of a nondeterministic kernel) must be finite and differ from the reference by at
    most twice its own run-to-run difference, which a stale or NaN main_grad would exceed.
    Returns the names of the parameters compared bit for bit."""
    actual, reference, repeat = (_param_grads(ddp, b) for b in (actual, reference, repeat))
    exact = []
    for name, e in reference.items():
        a = actual[name]
        assert torch.isfinite(a).all(), name
        if torch.equal(e, repeat[name]):
            assert torch.equal(a.view(torch.int16), e.view(torch.int16)), name
            exact.append(name)
        else:
            spread = (repeat[name].float() - e.float()).abs().max()
            assert (a.float() - e.float()).abs().max() <= 2 * spread, name
    return exact


@pytest.mark.skipif(
    not is_te_min_version(SKIP_GRAD_ZERO_MIN_TE_VERSION),
    reason=f"needs Transformer Engine >= {SKIP_GRAD_ZERO_MIN_TE_VERSION}",
)
class TestSkipGradZeroSingleMicrobatch:

    def setup_method(self, method):
        self._saved_nondeterministic = os.environ.get("NVTE_ALLOW_NONDETERMINISTIC_ALGO")
        os.environ["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] = "0"
        Utils.initialize_model_parallel()

    def teardown_method(self, method):
        destroy_num_microbatches_calculator()
        Utils.destroy_model_parallel()
        if self._saved_nondeterministic is None:
            os.environ.pop("NVTE_ALLOW_NONDETERMINISTIC_ALGO", None)
        else:
            os.environ["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] = self._saved_nondeterministic

    @pytest.mark.parametrize(
        "fused_grouped_mlp",
        [
            False,
            pytest.param(
                True, marks=pytest.mark.skipif(not HAVE_MXFP8, reason="needs MXFP8 (Blackwell)")
            ),
        ],
    )
    @pytest.mark.parametrize(
        "use_distributed_optimizer, overlap_grad_reduce", [(True, True), (False, False)]
    )
    def test_overwrite_matches_zero_fill(
        self, fused_grouped_mlp, use_distributed_optimizer, overlap_grad_reduce, monkeypatch
    ):
        """NaN-poisoned grad buffers end bitwise equal to the zero-filled ones. The CuTe-DSL
        fused grouped MLP accumulates the routing-probability gradient with atomics and refuses
        deterministic mode, so there only the gradients the zero-filled reference reproduces bit
        for bit (the last layer's experts included) are compared bit for bit, and the others
        within the reference's run-to-run spread."""
        if fused_grouped_mlp:
            monkeypatch.setenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", "1")
            monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
        _init_microbatches(1)
        config, model = _gpt_model(fused_grouped_mlp)
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=use_distributed_optimizer,
            overlap_grad_reduce=overlap_grad_reduce,
            bucket_size=200_000,
            skip_grad_zero_single_microbatch=False,
        )
        ddp = DistributedDataParallel(config, ddp_config, model)
        batch = _batch()

        reference = _iteration(ddp, batch)
        repeat = _iteration(ddp, batch)
        if not fused_grouped_mlp:
            assert torch.equal(torch.cat(reference), torch.cat(repeat))
        assert _uses_cutedsl_grouped_mlp(model) == fused_grouped_mlp

        ddp.ddp_config.skip_grad_zero_single_microbatch = True
        # The first iteration with the flag still zero-fills (padding starts at zero).
        for poison in (False, True, True):
            actual = _iteration(ddp, batch, poison=poison)
            if not fused_grouped_mlp:
                _assert_bitwise_equal(actual, reference)
                continue
            exact = _assert_within_reference_spread(ddp, actual, reference, repeat)
            last_experts = [
                name
                for name, _ in model.named_parameters()
                if name.startswith(f"decoder.layers.{config.num_layers - 1}.mlp.experts.")
            ]
            assert last_experts and set(last_experts) <= set(exact)
        assert all(getattr(p, "overwrite_main_grad", False) for p in ddp.params_with_grad)

        # Expert EMPTY_EXPERT received no tokens, so its gradients are exactly zero.
        empty_expert_weights = [
            (name, param)
            for name, param in model.named_parameters()
            if "experts" in name and name.endswith(f"weight{EMPTY_EXPERT}")
        ]
        assert len(empty_expert_weights) == 2 * config.num_layers  # fc1 and fc2 per layer
        for name, param in empty_expert_weights:
            assert torch.count_nonzero(param.main_grad) == 0, name

        # Disengaging restores the zero fill and the parameters' attributes.
        ddp.ddp_config.skip_grad_zero_single_microbatch = False
        _iteration(ddp, batch)
        assert not any(hasattr(p, "overwrite_main_grad") for p in ddp.params_with_grad)

    def test_several_microbatches_keep_zero_fill(self):
        """With gradient accumulation the buffers are zero-filled and producers accumulate."""
        _init_microbatches(2)
        model = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16, device="cuda")
        config = TransformerConfig(num_attention_heads=1, num_layers=1)
        ddp_config = DistributedDataParallelConfig(skip_grad_zero_single_microbatch=True)
        ddp = DistributedDataParallel(config, ddp_config, model)
        for buffer in _grad_buffers(ddp):
            buffer.grad_data.fill_(float("nan"))
        ddp.zero_grad_buffer()
        assert not ddp._overwrite_main_grad
        assert not hasattr(model.weight, "overwrite_main_grad")
        for buffer in _grad_buffers(ddp):
            assert torch.count_nonzero(buffer.grad_data) == 0

    def test_hook_overwrites_first_and_adds_later(self):
        """For a gradient autograd produces, the first one of an iteration overwrites main_grad
        and later ones add to it (see test_second_fused_write_raises for fused producers)."""
        _init_microbatches(1)
        model = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16, device="cuda")
        config = TransformerConfig(num_attention_heads=1, num_layers=1)
        ddp_config = DistributedDataParallelConfig(skip_grad_zero_single_microbatch=True)
        ddp = DistributedDataParallel(config, ddp_config, model)
        inputs = [torch.randn(8, 64, dtype=torch.bfloat16, device="cuda") for _ in range(2)]

        def iteration(poison):
            ddp.zero_grad_buffer()
            if poison:
                model.weight.main_grad.fill_(float("nan"))
            for x in inputs:  # two backward passes reach the hook twice
                ddp(x).float().square().sum().backward()
            return model.weight.main_grad.clone()

        ddp.ddp_config.skip_grad_zero_single_microbatch = False
        expected = iteration(poison=False)
        ddp.ddp_config.skip_grad_zero_single_microbatch = True
        assert torch.equal(iteration(poison=False), expected)
        for _ in range(2):  # these iterations skip the zero fill
            actual = iteration(poison=True)
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

        # Once engaged, zero_grad_buffer leaves the grad buffer alone.
        model.weight.main_grad.fill_(float("nan"))
        ddp.zero_grad_buffer()
        assert torch.isnan(model.weight.main_grad).all()

    def test_second_fused_write_raises(self):
        """A fused weight-gradient GEMM overwrites main_grad on every write: a second backward
        pass that reaches its parameter in one iteration raises instead of dropping a gradient."""
        import transformer_engine.pytorch as te_pytorch

        _init_microbatches(1)
        model = te_pytorch.Linear(
            64, 64, bias=False, params_dtype=torch.bfloat16, fuse_wgrad_accumulation=True
        )
        config = TransformerConfig(num_attention_heads=1, num_layers=1)
        ddp_config = DistributedDataParallelConfig(skip_grad_zero_single_microbatch=True)
        ddp = DistributedDataParallel(config, ddp_config, model)
        x = torch.randn(8, 64, dtype=torch.bfloat16, device="cuda")
        for _ in range(2):  # the first iteration engages, the second skips the zero fill
            ddp.zero_grad_buffer()
            ddp(x).float().sum().backward()
            ddp.finish_grad_sync()
        assert ddp._overwrite_main_grad
        assert model.weight.grad_added_to_main_grad
        ddp.zero_grad_buffer()
        ddp(x).float().sum().backward()
        with pytest.raises(RuntimeError, match="second backward pass"):
            ddp(x).float().sum().backward()

    def test_shared_weight_keeps_zero_fill(self):
        """A weight owned by two modules gets one gradient write per use, which overwriting
        GEMMs would drop: the zero fill stays."""
        _init_microbatches(1)
        model = torch.nn.Sequential(
            torch.nn.Linear(64, 64, bias=False), torch.nn.Linear(64, 64, bias=False)
        ).to(device="cuda", dtype=torch.bfloat16)
        model[1].weight = model[0].weight
        config = TransformerConfig(num_attention_heads=1, num_layers=1)
        ddp_config = DistributedDataParallelConfig(skip_grad_zero_single_microbatch=True)
        ddp = DistributedDataParallel(config, ddp_config, model)
        for _ in range(2):
            model[0].weight.main_grad.fill_(float("nan"))
            ddp.zero_grad_buffer()
            assert not ddp._overwrite_main_grad
            assert torch.count_nonzero(model[0].weight.main_grad) == 0
        assert "owned by several modules" in ddp._overwrite_main_grad_config_reason

    def test_te_fusible_op_alias_engages(self):
        """A Transformer Engine fusible op that aliases a module's weight (as the MoE fused
        grouped MLP does) runs in its place: the weight is not shared and the option engages."""
        import transformer_engine.pytorch as te_pytorch

        _init_microbatches(1)
        linear = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16, device="cuda")
        op = te_pytorch.ops.BasicLinear(64, 64, device="cuda", dtype=torch.bfloat16)
        op.register_parameter("weight", linear.weight)
        model = torch.nn.ModuleDict({"linear": linear, "fused": te_pytorch.ops.Sequential(op)})
        config = TransformerConfig(num_attention_heads=1, num_layers=1)
        ddp_config = DistributedDataParallelConfig(skip_grad_zero_single_microbatch=True)
        ddp = DistributedDataParallel(config, ddp_config, model)
        assert ddp._shared_params_with_grad() == []
        ddp.zero_grad_buffer()
        assert ddp._overwrite_main_grad

    def test_missing_gradient_raises(self):
        """A parameter without a gradient would keep a stale main_grad: finish_grad_sync raises."""
        _init_microbatches(1)
        model = torch.nn.Sequential(
            torch.nn.Linear(64, 64, bias=False), torch.nn.Linear(64, 64, bias=False)
        ).to(device="cuda", dtype=torch.bfloat16)
        config = TransformerConfig(num_attention_heads=1, num_layers=1)
        ddp_config = DistributedDataParallelConfig(skip_grad_zero_single_microbatch=True)
        ddp = DistributedDataParallel(config, ddp_config, model)
        x = torch.randn(8, 64, dtype=torch.bfloat16, device="cuda")
        ddp.zero_grad_buffer()
        model(x).float().sum().backward()
        ddp.finish_grad_sync()
        ddp.zero_grad_buffer()
        model[0](x).float().sum().backward()  # model[1] gets no gradient
        with pytest.raises(RuntimeError, match="no gradient was written"):
            ddp.finish_grad_sync()

    @pytest.mark.parametrize(
        "setting",
        [
            "sequence_packing",
            "hybrid_cp",
            "dynamic_cp",
            "pipeline_parallel",
            "delayed_expert_wgrad",
            "moe_megakernel",
            "mtp_early_backward",
        ],
    )
    def test_uncovered_schedules_keep_zero_fill(self, setting):
        """Schedules that may run several backward passes per iteration although the calculator
        says one micro-batch (or that are not validated) keep the zero fill."""
        if setting == "pipeline_parallel":
            Utils.destroy_model_parallel()
            Utils.initialize_model_parallel(1, 2)
        _init_microbatches(1)
        model = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16, device="cuda")
        config = TransformerConfig(num_attention_heads=1, num_layers=1)
        if setting == "sequence_packing":
            config.sequence_packing_scheduler = "dp_balanced"
        elif setting == "hybrid_cp":
            config.hybrid_context_parallel = True
        elif setting == "dynamic_cp":
            config.dynamic_context_parallel = True
        elif setting == "moe_megakernel":
            config.moe_megakernel_backend = "mok"
        elif setting == "mtp_early_backward":
            config.mtp_loss_early_backward = True
        elif setting == "delayed_expert_wgrad":
            config.overlap_dispatch_backward_with_experts_wgrad = True
        ddp_config = DistributedDataParallelConfig(skip_grad_zero_single_microbatch=True)
        ddp = DistributedDataParallel(config, ddp_config, model)
        for _ in range(2):
            model.weight.main_grad.fill_(float("nan"))
            ddp.zero_grad_buffer()
            assert not ddp._overwrite_main_grad
            assert torch.count_nonzero(model.weight.main_grad) == 0

    def test_old_transformer_engine_keeps_zero_fill(self, monkeypatch):
        """An older Transformer Engine's grouped weight-gradient paths may accumulate into
        main_grad: the zero fill stays."""
        monkeypatch.setattr(ddp_module, "is_te_min_version", lambda version: False)
        _init_microbatches(1)
        model = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16, device="cuda")
        config = TransformerConfig(num_attention_heads=1, num_layers=1)
        ddp_config = DistributedDataParallelConfig(skip_grad_zero_single_microbatch=True)
        ddp = DistributedDataParallel(config, ddp_config, model)
        for _ in range(2):
            model.weight.main_grad.fill_(float("nan"))
            ddp.zero_grad_buffer()
            assert not ddp._overwrite_main_grad
            assert torch.count_nonzero(model.weight.main_grad) == 0
        assert ddp._overwrite_main_grad_config_reason.startswith("Transformer Engine ")

    def test_backward_inside_no_sync_raises(self):
        """A backward pass inside no_sync() means several micro-batches although the calculator
        says one: overwriting would drop all but the last micro-batch's fused weight gradients."""
        _init_microbatches(1)
        model = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16, device="cuda")
        config = TransformerConfig(num_attention_heads=1, num_layers=1)
        ddp_config = DistributedDataParallelConfig(skip_grad_zero_single_microbatch=True)
        ddp = DistributedDataParallel(config, ddp_config, model)
        x = torch.randn(8, 64, dtype=torch.bfloat16, device="cuda")
        ddp.zero_grad_buffer()
        with ddp.no_sync():  # an empty no_sync block, as a one-micro-batch schedule runs it
            pass
        ddp(x).float().sum().backward()
        ddp.finish_grad_sync()
        ddp.zero_grad_buffer()
        with pytest.raises(RuntimeError, match="inside no_sync"):
            with ddp.no_sync():
                ddp(x).float().sum().backward()

    def test_full_iteration_cuda_graph(self, mocker):
        """A full-iteration CUDA graph captured while engaged replays the overwriting writes:
        NaN-poisoned grad buffers end bitwise equal to the zero-filled ones. Changing the
        micro-batch count after the capture raises instead of replaying the captured writes."""
        import transformer_engine.pytorch as te_pytorch

        from megatron.core.full_cuda_graph import FullCudaGraphWrapper
        from megatron.core.rerun_state_machine import RerunMode, RerunStateMachine

        mocker.patch("megatron.core.full_cuda_graph.get_all_rng_states", return_value={})
        mocker.patch(
            "megatron.core.full_cuda_graph.get_rerun_state_machine",
            return_value=RerunStateMachine(mode=RerunMode.DISABLED),
        )
        _init_microbatches(1)
        # The norm's gradient reaches main_grad through the DDP hook, the linear's through
        # Transformer Engine's fused weight-gradient GEMM.
        model = torch.nn.Sequential(
            te_pytorch.LayerNorm(64, params_dtype=torch.bfloat16),
            te_pytorch.Linear(
                64, 64, bias=False, params_dtype=torch.bfloat16, fuse_wgrad_accumulation=True
            ),
        )
        config = TransformerConfig(num_attention_heads=1, num_layers=1)
        ddp_config = DistributedDataParallelConfig(skip_grad_zero_single_microbatch=False)
        ddp = DistributedDataParallel(config, ddp_config, model)
        x = torch.randn(8, 64, dtype=torch.bfloat16, device="cuda")

        def forward_backward(**_):
            ddp(x).float().sum().backward()
            ddp.finish_grad_sync()

        def iteration(step, poison):
            ddp.zero_grad_buffer()
            if poison:
                for buffer in _grad_buffers(ddp):
                    for start, end, _ in buffer.param_index_map.values():
                        buffer.grad_data[start:end].fill_(float("nan"))
            step(
                model=[model],
                data_iterator=None,
                num_microbatches=1,
                seq_length=8,
                forward_only=False,
            )
            torch.cuda.synchronize()
            return [buffer.grad_data.clone() for buffer in _grad_buffers(ddp)]

        reference = iteration(forward_backward, poison=False)
        ddp.ddp_config.skip_grad_zero_single_microbatch = True
        wrapper = FullCudaGraphWrapper(forward_backward, cuda_graph_warmup_steps=1)
        wrapper.reset_cuda_graph()
        try:
            # Step 0 warms up and engages (one last zero fill), step 1 captures, then replays.
            for step in range(4):
                _assert_bitwise_equal(iteration(wrapper, poison=step > 0), reference)
            assert wrapper.cuda_graph["training"] is not None
            assert ddp._overwrite_main_grad

            _init_microbatches(2)
            with pytest.raises(RuntimeError, match="full-iteration CUDA graph was captured"):
                ddp.zero_grad_buffer()
        finally:
            wrapper.reset_cuda_graph()
            # The wrapper turns this process-wide override on at capture.
            if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
                torch.autograd.graph.set_override_stale_capture_stream(False)
        # Without a captured graph the change is allowed and the zero fill returns.
        model[1].weight.main_grad.fill_(float("nan"))
        ddp.zero_grad_buffer()
        assert not ddp._overwrite_main_grad
        assert torch.count_nonzero(model[1].weight.main_grad) == 0
