# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Mamba and gated delta product (GDP) on shared-prefix packs.

A mixer test runs one mixer on a shared pack and on the flat pack of the same sequences; the
output of every row, the input gradient and the gradient of every parameter must agree. A model
test does the same through a tiny hybrid model (shared_prefix_test_utils).
"""

from itertools import accumulate

import pytest
import torch

from megatron.core.models.hybrid.hybrid_layer_specs import gdp_stack_spec, hybrid_stack_spec
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net import GatedDeltaNet
from megatron.core.ssm.gated_delta_product import HAVE_FLA, GatedDeltaProductMixer
from megatron.core.ssm.mamba_mixer import (
    CudnnMambaSplitConv1dScan,
    MambaMixer,
    TritonMambaSplitConv1dScan,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig, cuda_graphs
from tests.unit_tests.shared_prefix.shared_prefix_test_utils import (
    GRADS_TOLERANCE,
    LOGITS_TOLERANCE,
    MIXED_GRADS_TOLERANCE,
    MIXED_LOGITS_TOLERANCE,
    SIZES,
    assert_parity,
    requires_gathered_call,
)
from tests.unit_tests.test_utilities import Utils

pytest.importorskip("mamba_ssm")
pytest.importorskip("causal_conv1d")

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

# The shared pack of the mixer tests: (tokens a segment stores, segment it continues or -1, head
# tokens it reuses). Segment 0 has two fork points, the second past the first scan chunk of 128
# tokens. Its first fork has dependents of unequal length, one shorter than the conv window of 4.
# Segment 5 is a head shorter than that window, and segment 7 shares nothing.
SEGMENTS = (
    (150, -1, 0),
    (40, 0, 97),
    (2, 0, 97),
    (75, 0, 97),
    (30, 0, 141),
    (9, -1, 0),
    (20, 5, 2),
    (33, -1, 0),
)

# Mixer class, stack spec and config of each mixer. The Mamba mixer has the geometry of the tiny
# model's Mamba layers: the scan kernels tune themselves once per head count, head dim, state
# dim and dtype, and that takes most of the time of a first Mamba case.
TINY = SIZES["tiny"]
MIXERS = {
    "mamba": (
        MambaMixer,
        hybrid_stack_spec,
        dict(
            hidden_size=TINY["hidden"],
            mamba_head_dim=TINY["mamba_head_dim"],
            mamba_state_dim=TINY["mamba_state_dim"],
            mamba_num_groups=TINY["mamba_groups"],
            use_cpu_initialization=True,
        ),
    ),
    "gdp": (
        GatedDeltaProductMixer,
        gdp_stack_spec,
        dict(num_attention_heads=4, mamba_num_heads=4, mamba_num_groups=2, gdp_backend="fla"),
    ),
}
requires_fla = pytest.mark.skipif(not HAVE_FLA, reason="GDP needs flash-linear-attention")
# The FLA kernel of GDP does not run in fp32. Mamba runs in bf16 in one model case.
MIXER_CASES = [
    pytest.param("mamba", torch.float32, id="mamba-fp32"),
    pytest.param("gdp", torch.bfloat16, id="gdp-bf16", marks=requires_fla),
]


def _packs():
    """PackedSeqParams of the shared pack, with slots padded to a multiple of 4, and of the flat
    pack of the same sequences, and the shared-pack row of every flat-pack row."""
    slots = [stored + -stored % 4 for stored, _, _ in SEGMENTS]
    starts = [0, *accumulate(slots)]
    rows = []
    for start, (stored, holder, head) in zip(starts, SEGMENTS):
        # `head` is 0 for a segment that continues nothing.
        rows += [*range(starts[holder], starts[holder] + head), *range(start, start + stored)]

    def tensor(values):
        return torch.tensor(list(values), dtype=torch.int32, device="cuda")

    real = tensor(accumulate((stored for stored, _, _ in SEGMENTS), initial=0))
    padded = tensor(starts)
    flat = tensor(accumulate((head + stored for stored, _, head in SEGMENTS), initial=0))
    shared_params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=real,
        cu_seqlens_kv=real,
        cu_seqlens_q_padded=padded,
        cu_seqlens_kv_padded=padded,
        total_tokens=starts[-1],
        seq_prefix=tensor(holder for _, holder, _ in SEGMENTS),
        seq_prefix_len=tensor(head for _, _, head in SEGMENTS),
        seq_prefix_halo=1,
    )
    flat_params = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=flat, cu_seqlens_kv=flat, total_tokens=len(rows)
    )
    return shared_params, flat_params, tensor(rows).long()


def _mixer(kind, dtype=torch.float32, **overrides):
    """One mixer on new model-parallel groups."""
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123)
    mixer_class, stack_spec, config = MIXERS[kind]
    precision = dict(params_dtype=dtype, bf16=dtype == torch.bfloat16)
    defaults = dict(hidden_size=256, num_layers=1, num_attention_heads=1)
    config = TransformerConfig(**(defaults | precision | config | overrides))
    mixer = mixer_class(
        config,
        stack_spec.submodules.mamba_layer.submodules.mixer.submodules,
        config.hidden_size,
        layer_number=1,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(
            required_pgs=["tp", "cp", "dp_cp"]
        ),
    )
    return mixer.cuda()


def _run(mixer, hidden, cotangent, packed_seq_params):
    """Output, input gradient and parameter gradients of one forward and backward."""
    mixer.zero_grad(set_to_none=True)
    hidden = hidden.detach().requires_grad_()
    output, _ = mixer(hidden, packed_seq_params=packed_seq_params)
    output.backward(cotangent)
    grads = {
        name: param.grad.float()
        for name, param in mixer.named_parameters()
        if param.grad is not None
    }
    return output.detach().float(), hidden.grad.float(), grads


def _assert_matches_flat_pack(mixer):
    """Run the shared pack and the flat pack through ``mixer`` and compare every flat row."""
    shared_params, flat_params, rows = _packs()
    dtype, hidden_size = mixer.config.params_dtype, mixer.config.hidden_size
    mixed = dtype != torch.float32
    output_tolerance = MIXED_LOGITS_TOLERANCE if mixed else LOGITS_TOLERANCE
    grad_tolerance = MIXED_GRADS_TOLERANCE if mixed else GRADS_TOLERANCE

    def on_shared_rows(flat_rows):
        """Sum over the flat rows that one shared row stands for."""
        shape = (shared_params.total_tokens, *flat_rows.shape[1:])
        return flat_rows.new_zeros(shape).index_add_(0, rows, flat_rows)

    # The same values on every rank. The cotangents are multiples of 1/8, so that their sums
    # over the rows of one prompt are exact in bf16.
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(shared_params.total_tokens, 1, hidden_size, generator=generator)
    cotangent = torch.randint(-8, 9, (len(rows), 1, hidden_size), generator=generator) / 8
    hidden, cotangent = hidden.to("cuda", dtype), cotangent.cuda()
    flat_output, flat_input_grad, flat_grads = _run(
        mixer, hidden[rows], cotangent.to(dtype), flat_params
    )
    output, input_grad, grads = _run(
        mixer, hidden, on_shared_rows(cotangent).to(dtype), shared_params
    )

    def error(actual, expected):
        return ((actual - expected).norm() / expected.norm()).item()

    output_error = ((output[rows] - flat_output).abs().max() / flat_output.abs().max()).item()
    assert output_error < output_tolerance, f"outputs differ by {output_error:.3e}"
    input_error = error(input_grad, on_shared_rows(flat_input_grad))
    assert input_error < grad_tolerance, f"input gradients differ by {input_error:.3e}"
    assert grads.keys() == flat_grads.keys() and "A_log" in grads
    for name, flat_grad in flat_grads.items():
        # In bf16 the kernels' own gradients of the per-head parameters are up to 15% off.
        tolerance = 0.5 if mixed and name in ("A_log", "dt_bias", "D") else grad_tolerance
        assert error(grads[name], flat_grad) < tolerance, name


class _ScanWithoutSupport(torch.nn.Module):
    """A scan module that declares no support."""

    supports_shared_prefix = False

    def forward(self, zxBCdt, *args, **kwargs):
        raise AssertionError("called with a shared-prefix pack")


# What a refusal case changes on the built mixer. Each returns the message it expects.
def _graph_warmup(monkeypatch, mixer):
    monkeypatch.setattr(cuda_graphs, "is_graph_warmup", lambda: True)
    return "CUDA graphs"


def _captured_stream(monkeypatch, mixer):
    # The capture of a whole iteration sets no flag of cuda_graphs.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    return "CUDA graphs"


def _scan_without_support(monkeypatch, mixer):
    mixer.split_conv1d_scan = _ScanWithoutSupport()
    return "the scan module _ScanWithoutSupport"


def _cudnn_backend(monkeypatch, mixer):
    # The mixer states the backend of its config. The refusal comes before the kernel.
    monkeypatch.setattr(mixer.config, "gdp_backend", "cudnn")
    return "the cuDNN gated delta product backend"


@requires_cuda
class TestSharedPrefixMixer:

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("kind, dtype", MIXER_CASES)
    def test_matches_flat_pack(self, kind, dtype):
        """Two fork points on one head, dependents of unequal length, short heads and
        dependents, padded slots."""
        _assert_matches_flat_pack(_mixer(kind, dtype))

    def test_projection_width_not_a_multiple_of_8(self):
        """The conv kernel needs the rows of the whole pack a multiple of 8 apart. Half of the
        tiny model's Mamba heads and groups, which is what one of two ranks holds, give a
        projection width of 388."""
        mixer = _mixer(
            "mamba", hidden_size=TINY["hidden"] // 2, mamba_num_groups=TINY["mamba_groups"] // 2
        )
        assert mixer.in_proj.weight.shape[0] % 8 != 0
        _assert_matches_flat_pack(mixer)

    @pytest.mark.parametrize(
        "kind, change",
        [
            ("mamba", _graph_warmup),
            ("mamba", _captured_stream),
            ("mamba", _scan_without_support),
            pytest.param("gdp", _captured_stream, marks=requires_fla),
            pytest.param("gdp", _cudnn_backend, marks=requires_fla),
        ],
    )
    def test_refuses(self, monkeypatch, kind, change):
        """A CUDA graph, which would replay the plan of the pack it was captured with, a scan
        module that does not declare support, which the mixer never calls, and the cuDNN
        backend of GDP, which is the default and gets no initial state."""
        mixer = _mixer(kind, torch.bfloat16)
        message = change(monkeypatch, mixer)
        shared_params, _, _ = _packs()
        hidden = torch.zeros(shared_params.total_tokens, 1, mixer.config.hidden_size)
        with pytest.raises(NotImplementedError, match=message):
            mixer(hidden.to("cuda", torch.bfloat16), packed_seq_params=shared_params)


def test_only_the_triton_scan_module_declares_support():
    """The mixer refuses the cuDNN backend as it refuses any scan module without
    ``supports_shared_prefix``: its kernels take sequence boundaries only."""
    assert TritonMambaSplitConv1dScan.supports_shared_prefix
    assert not getattr(CudnnMambaSplitConv1dScan, "supports_shared_prefix", False)


_CONTEXT = dict(inference_context=object())


@pytest.mark.parametrize(
    "forward, arguments, consumer",
    [
        (MambaMixer.forward, _CONTEXT, "MambaMixer inference"),
        (GatedDeltaProductMixer.forward, _CONTEXT, "GatedDeltaProduct inference"),
        (GatedDeltaNet.forward, _CONTEXT | dict(attention_mask=None), "GatedDeltaNet inference"),
    ],
    ids=["mamba_inference", "gdp_inference", "gdn_inference"],
)
def test_refuses_on_entry(forward, arguments, consumer):
    """A mixer with an inference context, whose decode and dynamic-batching branches never read
    the pack, refuses before it uses anything else. So the call needs no module, no tensor and
    no GPU."""
    shared_params = PackedSeqParams(qkv_format="thd", seq_prefix=torch.tensor([-1, 0]))
    with pytest.raises(NotImplementedError, match=f"{consumer} does not yet"):
        forward(None, None, packed_seq_params=shared_params, **arguments)


@pytest.mark.launch_on_gb200
@requires_gathered_call
@pytest.mark.parametrize(
    "model_name, batch_name, mode",
    [
        ("hybrid", "two_prompts_interleaved", "fp32"),
        ("hybrid_mtp2", "one_prompt_unequal", "fp32"),
        ("hybrid", "two_prompts", "bf16_params"),
    ],
)
def test_model_parity(model_name, batch_name, mode):
    """One rank: Mamba and attention layers, alone and under two MTP depths, and in bf16."""
    assert_parity(f"{mode}-{model_name}-{batch_name}", model_name, batch_name, mode)


@pytest.mark.launch_on_gb200
@requires_cuda
def test_model_parity_context_parallel():
    """Context parallel size 2 on a model without attention, where a rank scans every token for
    half of the Mamba heads. The local projection width is 388."""
    if Utils.world_size % 2:
        pytest.skip("needs a world size divisible by 2")
    assert_parity("cp2-mamba", "mamba", "cp_padded", "fp32", cp=2)
