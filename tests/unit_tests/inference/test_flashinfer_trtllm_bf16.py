# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.activations import squared_relu
from megatron.core.inference.moe import InferenceFlashInferBF16Backend, InferenceGroupedGemmBackend
from megatron.core.inference.moe import flashinfer_trtllm_bf16 as trtllm_bf16_module
from megatron.core.inference.moe.flashinfer_mxfp8 import HAVE_TRITON
from megatron.core.inference.moe.flashinfer_trtllm_bf16 import (
    HAVE_FLASHINFER_TRTLLM_BF16,
    FlashInferTrtllmBF16Weight,
    flashinfer_trtllm_bf16_moe,
    prepare_trtllm_bf16_weights,
    require_flashinfer_trtllm_bf16,
)
from megatron.core.inference.utils import InferenceMode
from megatron.core.resharding.copy_services.base import CopyService
from megatron.core.resharding.execution import execute_reshard_plan
from megatron.core.resharding.utils import ReshardPlan, TransferOp
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_config import TransformerConfig

requires_cuda_triton = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TRITON), reason="CUDA and triton required"
)
TRTLLM, CUTLASS = InferenceFlashInferBF16Backend.TRTLLM, InferenceFlashInferBF16Backend.CUTLASS


@pytest.fixture(autouse=True)
def reset_inference_mode():
    InferenceMode.unset_active()
    yield
    InferenceMode.unset_active()


# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

_CONFIG = dict(
    num_layers=1,
    hidden_size=128,
    num_attention_heads=4,
    num_moe_experts=2,
    # Not a multiple of 128: the expert FFN dimension is zero-padded.
    moe_ffn_hidden_size=96,
    moe_grouped_gemm=True,
    moe_router_dtype="fp32",
    transformer_impl="inference_optimized",
    normalization="RMSNorm",
    add_bias_linear=False,
    params_dtype=torch.bfloat16,
    inference_grouped_gemm_backend="flashinfer",
    inference_flashinfer_bf16_backend="trtllm",
    activation_func=squared_relu,
)
_EP = dict(
    inference_moe_token_dispatcher_type="nvls",
    expert_model_parallel_size=2,
    expert_tensor_parallel_size=1,
)
_BOUNDED = dict(_EP, inference_flashinfer_mxfp8_token_capacity=64)
_BATCH_INVARIANT = dict(
    _EP,
    batch_invariant_mode=True,
    attention_backend=AttnBackend.flash,
    flash_attention_version=4,
    attention_dropout=0.0,
)
_CUTLASS = {"inference_flashinfer_bf16_backend": "cutlass"}


# What a rejected configuration is told, and the overrides that are told it.
_REJECTED_CONFIGS = {
    "requires.*FP8 enabled": [{**_BOUNDED, **_CUTLASS}],
    "requires inference_grouped_gemm_backend='flashinfer'": [
        {"inference_grouped_gemm_backend": "vllm"},
        {"inference_grouped_gemm_backend": "torch"},
    ],
    "applies to BF16 expert weights": [
        {"fp8": "hybrid", "fp8_recipe": "mxfp8", "fp8_param": True},
        {"inference_moe_nvfp4_recipe": "per_token"},
    ],
    "BF16 expert parameters only": [
        {"params_dtype": torch.float32},
        {"params_dtype": torch.float16},
    ],
    "only non-gated squared-ReLU": [
        {"activation_func": F.silu, "gated_linear_unit": True},
        {"activation_func": F.gelu},
    ],
    "does not support activation_func_tanh_clamp_scale": [
        {"activation_func_tanh_clamp_scale": 16.0}
    ],
    "requires add_bias_linear=False": [{"add_bias_linear": True}],
    "hidden size divisible by 128": [{"hidden_size": 192}, {"moe_latent_size": 192}],
    "does not support batch_invariant_mode": [_BATCH_INVARIANT],
    "requires transformer_impl='inference_optimized'": [{"transformer_impl": "transformer_engine"}],
    "must be one of 'cutlass', 'trtllm'": [{"inference_flashinfer_bf16_backend": "cutlass_moe"}],
}


@pytest.mark.parametrize(
    ("overrides", "match"),
    [(overrides, None) for overrides in ({}, _CUTLASS, _BOUNDED)]
    + [
        (overrides, match)
        for match, rejected in _REJECTED_CONFIGS.items()
        for overrides in rejected
    ],
)
def test_flashinfer_bf16_backend_config(overrides, match):
    """A valid configuration normalizes the backend to its enum; an invalid one says why."""
    kwargs = {**_CONFIG, **overrides}
    if match is not None:
        with pytest.raises(ValueError, match=match):
            TransformerConfig(**kwargs)
        return
    config = TransformerConfig(**kwargs)
    assert config.inference_flashinfer_bf16_backend is InferenceFlashInferBF16Backend(
        kwargs["inference_flashinfer_bf16_backend"]
    )
    assert config.inference_grouped_gemm_backend is InferenceGroupedGemmBackend.FLASHINFER
    assert config.inference_flashinfer_mxfp8_token_capacity == kwargs.get(
        "inference_flashinfer_mxfp8_token_capacity"
    )


# ──────────────────────────────────────────────────────────────────────
# Stand-ins and references
# ──────────────────────────────────────────────────────────────────────

# FlashInfer's srcToDstBlk32RowMap: the 32-row block shuffle of a 128-row epilogue tile.
_BLOCK32_ROW_MAP = [
    0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27,
    4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31,
]  # fmt: skip


def _shuffle_row_indices(rows: int) -> torch.Tensor:
    """row_indices[new_row] = old_row, as flashinfer.utils.get_shuffle_matrix_a_row_indices."""
    old_rows = torch.arange(rows)
    new_rows = (old_rows // 32) * 32 + torch.tensor(_BLOCK32_ROW_MAP)[old_rows % 32]
    row_indices = torch.empty(rows, dtype=torch.long)
    row_indices[new_rows] = old_rows
    return row_indices


@pytest.fixture
def fake_flashinfer(monkeypatch):
    """Stand-ins for the FlashInfer symbols the module imports.

    The row-shuffle index helper is FlashInfer's own when it is installed, else a copy of it;
    either way the calls are recorded in the returned list of row counts. The kernel must be
    replaced by any test that launches it.
    """
    calls = []
    real_indices = (
        trtllm_bf16_module.get_shuffle_matrix_a_row_indices if HAVE_FLASHINFER_TRTLLM_BF16 else None
    )

    def shuffle_indices(input_tensor, epilogue_tile_m):
        assert input_tensor.dim() == 2 and epilogue_tile_m == 128
        calls.append(input_tensor.shape[0])
        if real_indices is not None:
            return real_indices(input_tensor, epilogue_tile_m)
        return _shuffle_row_indices(input_tensor.shape[0])

    def kernel(**kwargs):
        pytest.fail("the test must replace trtllm_bf16_routed_moe before launching it")

    monkeypatch.setattr(trtllm_bf16_module, "HAVE_FLASHINFER_TRTLLM_BF16", True)
    monkeypatch.setattr(
        trtllm_bf16_module, "get_shuffle_matrix_a_row_indices", shuffle_indices, raising=False
    )
    monkeypatch.setattr(
        trtllm_bf16_module,
        "WeightLayout",
        SimpleNamespace(BlockMajorK=SimpleNamespace(value=2)),
        raising=False,
    )
    monkeypatch.setattr(trtllm_bf16_module, "trtllm_bf16_routed_moe", kernel, raising=False)
    monkeypatch.setattr(trtllm_bf16_module, "_ROW_SHUFFLE_INDICES", {})
    return calls


def _kernel_layout(expert: torch.Tensor) -> torch.Tensor:
    """FlashInfer's per-expert recipe for one [M, K] bf16 weight: zero-pad M and K to 128,
    shuffle_matrix_a on the uint8 view, then convert_to_block_layout with 128-byte blocks."""
    rows, cols = expert.shape
    padded = torch.zeros(-(-rows // 128) * 128, -(-cols // 128) * 128, dtype=torch.bfloat16)
    padded[:rows, :cols] = expert
    padded_u8 = padded.view(torch.uint8)
    shuffled = padded_u8[trtllm_bf16_module.get_shuffle_matrix_a_row_indices(padded_u8, 128)]
    blocks = shuffled.view(shuffled.shape[0], -1, 128).permute(1, 0, 2).contiguous()
    return blocks.view(torch.bfloat16)


def _reference_pack(routing_map, probabilities, valid_tokens):
    """pack_routed_mxfp8_routing in torch: (expert id << 16) | bf16 weight bits, and expert -1
    with weight 0 in every row at or beyond the count."""
    live = torch.arange(routing_map.shape[0], device=routing_map.device)[:, None] < valid_tokens
    weight_bits = probabilities.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where(live, (routing_map.to(torch.int32) << 16) | weight_bits, -1 << 16)


def _weight(logical_rows, logical_cols, experts=2):
    padded_rows, padded_cols = -(-logical_rows // 128) * 128, -(-logical_cols // 128) * 128
    return FlashInferTrtllmBF16Weight(
        data=torch.empty(experts, padded_cols // 64, padded_rows, 64, dtype=torch.bfloat16),
        logical_rows=logical_rows,
        logical_cols=logical_cols,
        padded_rows=padded_rows,
        padded_cols=padded_cols,
    )


def _grouped_mlp(bf16_backend, intermediate, device="cpu", experts=2, hidden=128):
    """An InferenceGroupedMLP holding only what its weight build, forward, refit and state dicts
    read: TE-free grouped linears of two local experts, EP rank 3 of 4, the NVLS dispatcher."""
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    module = InferenceGroupedMLP.__new__(InferenceGroupedMLP)
    torch.nn.Module.__init__(module)
    for name, shape in (("fc1", (intermediate, hidden)), ("fc2", (hidden, intermediate))):
        linear = torch.nn.Module()
        for i in range(experts):
            weight = torch.randn(shape, device=device).bfloat16()
            linear.register_parameter(f"weight{i}", torch.nn.Parameter(weight))
        module.add_module(f"linear_{name}", linear)
    module.num_local_experts = experts
    module.inference_grouped_gemm_backend = InferenceGroupedGemmBackend.FLASHINFER
    module._flashinfer_bf16_backend = bf16_backend
    module._concatenated_weights_built = False
    module._nvfp4_weights = None
    module._activation_clamp_scale = None
    module._flashinfer_activation_type = SimpleNamespace(value=6)
    module._nvls_dispatcher = True
    module.config = SimpleNamespace(gated_linear_unit=False)
    module.ep_group = SimpleNamespace(size=lambda: 4, rank=lambda: 3)
    module.tp_group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    return module


def _expert_params(module, name):
    linear = getattr(module, f"linear_{name}")
    return [getattr(linear, f"weight{i}") for i in range(module.num_local_experts)]


def _expert_holder(values, device):
    """A plain module holding `values` under an InferenceGroupedMLP's expert parameter names."""
    holder = torch.nn.Module()
    for name, weights in values.items():
        linear = torch.nn.Module()
        for i, weight in enumerate(weights):
            parameter = torch.nn.Parameter(weight.to(device), requires_grad=False)
            linear.register_parameter(f"weight{i}", parameter)
        holder.add_module(f"linear_{name}", linear)
    return holder


class _Loopback(CopyService):
    """A copy service that hands every send to the receive with its task id."""

    requires_process_group_barrier = False
    supports_multiple_runs_per_plan = True

    def __init__(self):
        self.sends, self.recvs = {}, []

    def submit_send(self, src_tensor, dest_rank, task_id=None):
        self.sends[task_id] = src_tensor.clone()

    def submit_recv(self, dest_tensor, src_rank, task_id=None):
        self.recvs.append((dest_tensor, task_id))

    def run(self):
        for dest, task_id in self.recvs:
            dest.copy_(self.sends[task_id])
        self.sends.clear()
        self.recvs.clear()


def _run_refit(src, dst):
    """Refit every expert weight of `src` into `dst` through the executor, in two row slices a
    weight and two execution batches."""
    send_ops, recv_ops = [], []
    for index, (name, param) in enumerate(src.named_parameters()):
        half = param.shape[0] // 2
        for rows in (slice(0, half), slice(half, None)):
            slices, task_id = (rows, slice(None)), len(send_ops)
            for ops, is_send in ((send_ops, True), (recv_ops, False)):
                ops.append(
                    TransferOp(
                        name, 0, is_send, slices, slices, task_id=task_id, batch_id=index % 2
                    )
                )
    plan = ReshardPlan(send_ops=send_ops, recv_ops=recv_ops, num_batches=2)
    execute_reshard_plan(plan, src, dst, _Loopback())


@pytest.fixture
def refit_streams(monkeypatch):
    """Stand-ins for the stream calls of the refit executor on a host without CUDA."""
    if torch.cuda.is_available():
        return
    stream = SimpleNamespace(wait_stream=lambda other: None, wait_event=lambda event: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda *args: nullcontext())


# ──────────────────────────────────────────────────────────────────────
# Weight build, kernel launch and refit
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "case",  # device, expert FFN size, buffer rows, token capacity, bounded rows, NVLS buffer, count
    [
        pytest.param(("cpu", 96, 16, None, False, True, True), id="no-host-bound"),
        pytest.param(("cpu", 96, 256, 64, False, True, True), id="host-bound-inactive"),
        pytest.param(("cpu", 96, 16, 8, True, True, True), id="host-bound-active"),
        pytest.param(
            ("cpu", 128, 8, None, False, False, False), id="aligned-fresh-buffer-no-count"
        ),
        pytest.param(
            ("cuda", 96, 16, 8, True, True, True),
            id="real-routing-pack",
            marks=requires_cuda_triton,
        ),
    ],
)
def test_trtllm_bf16_experts_build_launch_refit_and_train(
    fake_flashinfer, refit_streams, monkeypatch, case
):
    """End to end on an InferenceGroupedMLP: the weight build derives the kernel's stores by
    FlashInfer's recipe and releases the parameters to them, the forward launches the kernel on
    the host-bounded prefix with the packed live rows and the device count, a refit through the
    executor writes each expert into its store in place and reads it back out, and a training
    phase turns each slot of the stores into its parameter's storage and back."""
    from megatron.core.transformer.moe import experts

    device, intermediate, rows, token_capacity, bounded, has_rsv, has_count = case
    hidden, topk, valid = 128, 2, 6
    torch.manual_seed(0)
    module = _grouped_mlp(TRTLLM, intermediate, device)
    model = torch.nn.Sequential(module)
    params = {name: _expert_params(module, name) for name in ("fc1", "fc2")}
    values = {name: [param.detach().clone().cpu() for param in params[name]] for name in params}
    syncs = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: syncs.append(True))
    # Nothing is built yet: the residency transitions do nothing.
    assert experts.materialize_expert_params(model) == experts.release_expert_params(model) == 0
    assert syncs == []

    # Build: the kernel's padded, row-shuffled BlockMajorK stores, which share one shuffle
    # index, are the only resident copy.
    module._build_concatenated_weights()
    module._concatenated_weights_built = True
    stores = {"fc1": module._fc1_weight, "fc2": module._fc2_weight}
    addresses = [store.data.data_ptr() for store in stores.values()]
    assert not dict(module.named_buffers()) and module._uses_mxfp8_weights is False
    assert fake_flashinfer == [128]
    for name, logical in (("fc1", (intermediate, hidden)), ("fc2", (hidden, intermediate))):
        assert (stores[name].logical_rows, stores[name].logical_cols) == logical
        assert (stores[name].padded_rows, stores[name].padded_cols) == (128, 128)

    def assert_released(expected):
        """The stores hold `expected` at their first addresses; every parameter is a one-element
        placeholder bound to its slot, and the state dicts carry the canonical weights."""
        assert [store.data.data_ptr() for store in stores.values()] == addresses
        state = module.state_dict()
        sharded = module.sharded_state_dict(
            prefix="experts.",
            sharded_offsets=((0, 1, 4),),
            metadata={"dp_cp_group": module.tp_group},
        )
        for name, store in stores.items():
            for i, (param, value) in enumerate(zip(params[name], expected[name])):
                assert param.writeback.func == store.commit_expert
                assert param.writeback.args == param.readback.args == (i,)
                assert param.data.untyped_storage().nbytes() == torch.bfloat16.itemsize
                assert torch.equal(store.data[i].cpu(), _kernel_layout(value))
                key = f"linear_{name}.weight{i}"
                for saved in (param.readback(), state[key], sharded[f"experts.{key}"].data):
                    assert torch.equal(saved.cpu(), value)

    assert_released(values)

    # Launch, with the kernel replaced and, without a GPU, the routing pack too.
    x = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
    routing_map = torch.randint(0, 8, (rows, topk), device=device, dtype=torch.int64)
    probs = torch.rand(rows, topk, device=device)
    valid_tokens = torch.tensor([valid], dtype=torch.int32, device=device) if has_count else None
    rsv = torch.full((rows, hidden), 7.0, device=device) if has_rsv else None
    seen = {}

    def kernel(**kwargs):
        seen.update(kwargs)
        kwargs["output"][:valid] = 1.0

    monkeypatch.setattr(trtllm_bf16_module, "trtllm_bf16_routed_moe", kernel)
    if device == "cpu":
        monkeypatch.setattr(trtllm_bf16_module, "pack_routed_mxfp8_routing", _reference_pack)
    monkeypatch.setattr(experts, "HAVE_FLASHINFER", True)
    monkeypatch.setattr(
        experts.InferenceAllGatherDispatcherBase,
        "_valid_tokens",
        classmethod(lambda cls: valid_tokens),
    )
    monkeypatch.setattr(
        experts.NVLSAllGatherVDispatcher, "_get_rsv_tensor", classmethod(lambda cls: rsv)
    )
    monkeypatch.setattr(InferenceMode, "_use_bounded_mxfp8_rows", bounded)
    module._flashinfer_mxfp8_token_capacity = token_capacity

    output, bias = module._flashinfer_forward(x, routing_map, probs)

    launched = min(rows, token_capacity) if bounded else rows
    assert bias is None and output.shape == (rows, hidden) and output.dtype == torch.float32
    assert rsv is None or output is rsv
    # The kernel launches on the host-bounded prefix of every buffer ...
    assert seen["hidden_states"].shape == seen["output"].shape == (launched, hidden)
    assert seen["hidden_states"].data_ptr() == x.data_ptr()
    assert seen["output"].data_ptr() == output.data_ptr()
    assert (seen["output"] is output) == (launched == rows)
    assert seen["tune_max_num_tokens"] == max(launched, 128)
    # ... with the device count (every launched row without one), the packed live rows ...
    count = seen["num_active_tokens"]
    if has_count:
        assert count is valid_tokens
    else:
        assert count.dtype == torch.int32 and count.item() == launched
    packed = _reference_pack(routing_map[:launched], probs[:launched], count)
    assert torch.equal(seen["topk_ids"], packed)
    # ... and the derived weights of this rank's experts, finalizing in place.
    assert seen["gemm1_weights"] is stores["fc1"].data
    assert seen["gemm2_weights"] is stores["fc2"].data
    assert seen["num_experts"] == 8 and seen["top_k"] == topk
    assert seen["local_expert_offset"] == 6 and seen["local_num_experts"] == 2
    assert seen["intermediate_size"] == 128 and seen["activation_type"] == 6
    assert seen["routing_method_type"] == 0 and seen["use_shuffled_weight"] is True
    assert seen["weight_layout"] == 2 and seen["do_finalize"] is True
    assert seen["n_group"] is None and seen["topk_group"] is None
    assert seen["routed_scaling_factor"] is None and "enable_pdl" not in seen
    assert torch.all(output[:valid] == 1.0) and (rsv is None or torch.all(output[valid:] == 7.0))

    # Refit into the released layer: the executor assembles the slices of each weight and writes
    # it back to its slot once, so the stores change in place.
    refit = {name: [-value for value in values[name]] for name in values}
    _run_refit(_expert_holder(refit, device), module)
    assert_released(refit)
    # Refit out of it: what is sent is each weight's reconstruction, never its placeholder.
    received = _expert_holder(
        {name: [torch.zeros_like(value) for value in refit[name]] for name in refit}, device
    )
    _run_refit(module, received)
    for name, values_sent in refit.items():
        for param, value in zip(getattr(received, f"linear_{name}").parameters(), values_sent):
            assert torch.equal(param.detach().cpu(), value)
    assert_released(refit)
    syncs.clear()

    # Training: each parameter becomes a view of its own slot holding its canonical weight, so
    # no second copy exists and the kernel is refused; the step's write-back lands in the slot,
    # and the release puts the slot back in kernel layout.
    assert experts.materialize_expert_params(model) == 1 and not module.materialize_expert_params()
    trained = {name: [torch.randn_like(value) for value in values[name]] for name in values}
    for name, store in stores.items():
        for i, param in enumerate(params[name]):
            assert not hasattr(param, "writeback") and not hasattr(param, "readback")
            assert param.data.data_ptr() == store.data[i].data_ptr()
            assert torch.equal(param.detach().cpu(), refit[name][i])
            param.data.copy_(trained[name][i])
    with pytest.raises(RuntimeError, match="materialized for training"):
        module._flashinfer_forward(x, routing_map, probs)
    assert experts.release_expert_params(model) == 1 and not module.release_expert_params()
    # One synchronize before the slots are overwritten, one after they are derived again.
    assert syncs == ([True, True] if device == "cuda" else [])
    assert_released(trained)


def test_cutlass_bf16_experts_keep_the_shared_stacks(fake_flashinfer):
    """The default backend registers the stacks themselves: nothing to derive, release or
    materialize."""
    module = _grouped_mlp(CUTLASS, 96)
    params = _expert_params(module, "fc1")
    values = torch.stack([param.detach().clone() for param in params])

    module._build_concatenated_weights()
    module._concatenated_weights_built = True

    assert set(dict(module.named_buffers())) == {"_fc1_weight", "_fc2_weight"}
    assert torch.equal(module._fc1_weight, values) and fake_flashinfer == []
    for i, param in enumerate(params):
        assert param.data.data_ptr() == module._fc1_weight[i].data_ptr()
        assert not hasattr(param, "writeback")
    assert not module.materialize_expert_params() and not module.release_expert_params()


# ──────────────────────────────────────────────────────────────────────
# Rejections
# ──────────────────────────────────────────────────────────────────────

_STACK = torch.randn(2, 96, 160).bfloat16()


def _moe(**overrides):
    """The kernel glue on 8 rows of valid input, with `overrides`."""
    arguments = dict(
        hidden_states=torch.randn(8, 128).bfloat16(),
        routing_map=torch.zeros(8, 2, dtype=torch.int64),
        probabilities=torch.rand(8, 2),
        fc1_weight=_weight(96, 128),
        fc2_weight=_weight(128, 96),
        num_experts=4,
        local_expert_offset=0,
        activation_type=6,
        out=torch.empty(8, 128),
    )
    return flashinfer_trtllm_bf16_moe(**{**arguments, **overrides})


def _forward_mixed_weight_formats():
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    grouped_mlp = SimpleNamespace(
        _uses_mxfp8_weights=False,
        _nvfp4_weights=None,
        _fc1_weight=_weight(96, 128),
        _fc2_weight=torch.empty(2, 128, 96, dtype=torch.bfloat16),
        _activation_clamp_scale=None,
    )
    return InferenceGroupedMLP._flashinfer_forward(
        grouped_mlp,
        torch.empty(4, 128, dtype=torch.bfloat16),
        torch.zeros(4, 1, dtype=torch.int64),
        torch.zeros(4, 1),
    )


_REJECTED_CALLS = {
    "fp32-stack": (lambda: prepare_trtllm_bf16_weights(_STACK.float()), TypeError, "expects bf16"),
    "2d-stack": (
        lambda: prepare_trtllm_bf16_weights(_STACK[0]),
        ValueError,
        r"expected \[experts, M, K\]",
    ),
    "commit-fp32": (
        lambda: prepare_trtllm_bf16_weights(_STACK).commit_expert(0, _STACK[0].float()),
        ValueError,
        "expected a bf16",
    ),
    "commit-short": (
        lambda: prepare_trtllm_bf16_weights(_STACK).commit_expert(0, _STACK[0, :-1]),
        ValueError,
        "expected a bf16",
    ),
    "commit-third-expert": (
        lambda: prepare_trtllm_bf16_weights(_STACK).commit_expert(2, _STACK[0]),
        IndexError,
        "out of range",
    ),
    "bf16-out": (lambda: _moe(out=torch.empty(8, 128).bfloat16()), ValueError, "contiguous fp32"),
    "short-out": (lambda: _moe(out=torch.empty(4, 128)), ValueError, "contiguous fp32"),
    "strided-out": (lambda: _moe(out=torch.empty(128, 8).t()), ValueError, "contiguous fp32"),
    "hidden": (
        lambda: _moe(hidden_states=torch.randn(8, 64).bfloat16()),
        ValueError,
        "does not match FC1 K",
    ),
    "fp32-input": (
        lambda: _moe(hidden_states=torch.randn(8, 128)),
        TypeError,
        "expects BF16 activations",
    ),
    "probs": (
        lambda: _moe(probabilities=torch.rand(8, 2).bfloat16()),
        TypeError,
        "FP32 probabilities",
    ),
    "fc2": (lambda: _moe(fc2_weight=_weight(128, 64)), ValueError, "FC2 K size must match"),
    "192": (
        lambda: _moe(
            hidden_states=torch.randn(8, 192).bfloat16(),
            fc1_weight=_weight(96, 192),
            fc2_weight=_weight(192, 96),
        ),
        ValueError,
        "multiple of 128",
    ),
    "mixed-weight-formats": (
        _forward_mixed_weight_formats,
        TypeError,
        "same FlashInfer BF16 format",
    ),
}


@pytest.mark.parametrize("case", list(_REJECTED_CALLS))
def test_trtllm_bf16_rejects_unexpected_input(fake_flashinfer, monkeypatch, case):
    from megatron.core.transformer.moe import experts

    call, error, match = _REJECTED_CALLS[case]
    monkeypatch.setattr(experts, "HAVE_FLASHINFER", True)
    with pytest.raises(error, match=match):
        call()


def test_missing_trtllm_bf16_capability_has_precise_error(monkeypatch):
    monkeypatch.setattr(trtllm_bf16_module, "HAVE_FLASHINFER_TRTLLM_BF16", False)
    monkeypatch.setattr(
        trtllm_bf16_module,
        "_FLASHINFER_TRTLLM_BF16_IMPORT_ERROR",
        ImportError("no trtllm_bf16_routed_moe"),
    )

    with pytest.raises(RuntimeError, match="requires flashinfer.fused_moe.trtllm_bf16") as info:
        require_flashinfer_trtllm_bf16()
    assert isinstance(info.value.__cause__, ImportError)
