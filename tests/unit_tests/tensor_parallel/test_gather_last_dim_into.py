# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The vocab-parallel output all-gather written straight into a destination tensor.

`ColumnParallelLinear.gather_tensor_parallel_output(out=...)` (used by the LM head to fill the
controller's persistent logits buffer) must give exactly ``out.copy_(<gathered output>)`` on the
multimem (NVLS) path, the inference NCCL fallback and the default NCCL path, eagerly and replayed
from a CUDA graph, while copying the logits once instead of concatenating them first. The GPT and
hybrid models' LM heads must return the same logits with and without the persistent buffer.
"""

from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from megatron.core.inference.communication.torch_symm_triton import is_device_nvls_capable
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import inference_layers, mappings
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

VOCAB = 512
HIDDEN = 64
BUFFER_ROWS = 24


class _LogitsWrites(TorchDispatchMode):
    """Record the ops that write the gathered logits' element count (views and allocations,
    which move no data, are not recorded)."""

    def __init__(self, numel):
        super().__init__()
        self.numel = numel
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.overloadpacket.__name__
        if (
            isinstance(out, torch.Tensor)
            and out.numel() == self.numel
            and not func.is_view
            and not name.startswith(("empty", "alias"))
        ):
            self.ops.append(name)
        return out


@pytest.fixture(params=[2, 4], ids=lambda tp: f"tp{tp}")
def tp_group(request):
    tp = request.param
    if Utils.world_size < tp or Utils.world_size % tp:
        pytest.skip(f"{Utils.world_size} ranks do not split into TP={tp}")
    Utils.initialize_model_parallel(tensor_model_parallel_size=tp)
    group = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp"]).tp
    nvls = is_device_nvls_capable(torch.device("cuda", torch.cuda.current_device()))
    if nvls:
        SymmetricMemoryManager.get_buffer("tp", process_group=group, size_mb=8)
    yield group, nvls
    torch.cuda.synchronize()
    SymmetricMemoryManager.destroy()
    InferenceMode.unset_active()
    Utils.destroy_model_parallel()


@pytest.fixture
def collective_calls(monkeypatch):
    """Record which all-gather ran: "multimem" or "nccl"."""
    calls = []
    multimem, nccl = inference_layers.multimem_all_gather, mappings.dist_all_gather_func

    def record_multimem(*args, **kwargs):
        calls.append("multimem")
        return multimem(*args, **kwargs)

    def record_nccl(*args, **kwargs):
        calls.append("nccl")
        return nccl(*args, **kwargs)

    monkeypatch.setattr(inference_layers, "multimem_all_gather", record_multimem)
    monkeypatch.setattr(mappings, "dist_all_gather_func", record_nccl)
    return calls


def _lm_head(group, path):
    model_parallel_cuda_manual_seed(123)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=4,
        use_cpu_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        tensor_model_parallel_size=group.size(),
    )
    head = ColumnParallelLinear(
        HIDDEN,
        VOCAB,
        config=config,
        init_method=torch.nn.init.normal_,
        bias=False,
        gather_output=True,
        tp_group=group,
    )
    # As built with transformer_impl="inference_optimized" (default path: the training gather);
    # "nccl" disables the NVLS kernels, so the inference gather falls back to NCCL.
    head.use_inference_optimized_all_gather = path != "default"
    config.inference_disable_triton_nvls_kernels = path == "nccl"
    return head.cuda().eval()


def _rank_randn(rows, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed + torch.distributed.get_rank())
    return torch.randn(rows, 1, HIDDEN, generator=generator, device="cuda", dtype=torch.bfloat16)


@pytest.mark.parametrize("output_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("rows", [7])
@pytest.mark.parametrize("path", ["multimem", "nccl", "default"])
@torch.inference_mode()
def test_gather_into_buffer_matches_gather_then_copy(
    tp_group, collective_calls, path, rows, output_dtype
):
    group, nvls = tp_group
    if path == "multimem" and not nvls:
        pytest.skip("needs NVLS (multicast) capable devices")
    head = _lm_head(group, path)
    expected_call = "multimem" if path == "multimem" else "nccl"
    # The controller's persistent fp32 logits buffer; the rows past this step's stay untouched.
    buffer = torch.full((1, BUFFER_ROWS, VOCAB), -7.0, device="cuda")
    inputs = [_rank_randn(rows, seed) for seed in (1, 2)]

    # Back-to-back all-gathers on the shared symmetric buffer: each barriers first (as the LM
    # head's does after the hidden-state gather), so no rank overwrites a peer's unread result.
    def old(x):
        logits, _ = head(x, output_dtype=output_dtype, inference_tp_ag_barrier=True)
        buffer[0, :rows].copy_(logits.squeeze(1).float())
        return buffer[0, :rows].unsqueeze(1)

    def new(x):
        dst = buffer[0, :rows].unsqueeze(1)
        logits, _ = head(
            x, output_dtype=output_dtype, inference_tp_ag_barrier=True, gather_output_into=dst
        )
        assert logits.data_ptr() == buffer.data_ptr()
        return logits

    with InferenceMode.active() if path != "default" else torch.inference_mode():
        reference = []
        for x in inputs:
            reference.append(old(x).clone())
        assert collective_calls == [expected_call] * len(inputs)

        # Eager: the same logits, written once (no intermediate tensor, no second copy).
        collective_calls.clear()
        buffer.fill_(-7.0)
        with _LogitsWrites(rows * VOCAB) as writes:
            out = new(inputs[0])
        assert collective_calls == [expected_call]
        # In place: the concatenation kernel into the buffer, or a casting copy into it.
        assert writes.ops == (["cat"] if output_dtype == buffer.dtype else ["copy_"])
        assert torch.equal(out, reference[0])
        assert torch.all(buffer[0, rows:] == -7.0)
        with _LogitsWrites(rows * VOCAB) as writes:
            old(inputs[0])
        assert writes.ops.count("copy_") + writes.ops.count("cat") == 2

        # CUDA graph replay on new inputs.
        static = torch.zeros_like(inputs[0])
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            new(static)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = new(static)
        for x, ref in zip(inputs, reference):
            buffer.fill_(-7.0)
            static.copy_(x)
            graph.replay()
            assert torch.equal(static_out, ref)
            assert torch.all(buffer[0, rows:] == -7.0)


def test_copy_first_dim_gather_to_last_dim_matches_cat():
    """Beyond the head test: casting and non-contiguous destinations equal cat-then-copy."""
    for world_size, lead, n, src, dst, pad in (
        (2, (5, 1), 8, torch.float32, torch.float32, 0),
        (4, (3, 2), 12, torch.float32, torch.float32, 4),  # rows of a wider tensor
        (4, (3, 2), 12, torch.bfloat16, torch.float32, 0),
        (8, (1,), 4, torch.float32, torch.bfloat16, 0),
    ):
        gathered = torch.randn(world_size * lead[0], *lead[1:], n, device="cuda").to(src)
        expected = torch.cat(gathered.chunk(world_size, dim=0), dim=-1).to(dst)
        wide = torch.zeros(*lead, world_size * n + pad, device="cuda", dtype=dst)
        out = wide[..., : world_size * n]
        assert mappings.copy_first_dim_gather_to_last_dim(gathered, world_size, out) is out
        assert torch.equal(out, expected)
        assert not wide[..., world_size * n :].any()


class _PassThroughDecoder(torch.nn.Module):
    """Stands in for the decoder: returns its (sequence-parallel) input as the hidden states.

    Like a real decoder's tensor-parallel collectives, a small all-reduce orders the ranks between
    consecutive forwards, so no rank's next multimem gather overwrites the symmetric buffer
    while a peer still reads the previous one (the LM-head gather does not barrier first).
    """

    input_tensor = None

    def __init__(self, group):
        super().__init__()
        self.group = group
        self.sync = torch.zeros(1, device="cuda")

    def forward(self, hidden_states, **kwargs):
        torch.distributed.all_reduce(self.sync, group=self.group)
        return hidden_states.unwrap() if hasattr(hidden_states, "unwrap") else hidden_states


class _InferenceContext:
    """The parts of a dynamic inference context the LM head reads."""

    num_speculative_tokens = 0
    logits_output_buffer = None

    def __init__(self, padded_token_count, last_token_rows, materialize_only_last_token_logits):
        self.config = SimpleNamespace(
            materialize_only_last_token_logits=materialize_only_last_token_logits
        )
        self.padded_active_token_count = padded_token_count
        self.last_token_rows = last_token_rows

    def is_static_batching(self):
        return False

    def is_dynamic_batching(self):
        return True

    def last_token_logits(self, logits):
        return logits.squeeze(0)[self.last_token_rows]


def _model(kind, group, sequence_parallel):
    clear_nvte_env_vars()
    model_parallel_cuda_manual_seed(123)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=4,
        use_cpu_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        tensor_model_parallel_size=group.size(),
        sequence_parallel=sequence_parallel,
    )
    common = dict(
        config=config,
        vocab_size=VOCAB,
        max_sequence_length=64,
        position_embedding_type="none",
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    if kind == "hybrid":
        model = HybridModel(hybrid_stack_spec=hybrid_stack_spec, hybrid_layer_pattern="-", **common)
    else:
        model = GPTModel(
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(), **common
        )
    model = model.cuda().eval()
    model.decoder = _PassThroughDecoder(group)
    return model


@pytest.mark.parametrize("mup", [False, True], ids=["no_mup", "mup"])
@pytest.mark.parametrize("path", ["multimem", "nccl", "default"])
@pytest.mark.parametrize(
    "sequence_parallel, last_token_logits",
    [(False, True), (True, True), (True, False)],
    ids=["sp_off", "sp_on_last_tokens", "sp_on_all_tokens"],
)
@pytest.mark.parametrize("kind", ["hybrid", "gpt"])
@torch.inference_mode()
def test_lm_head_gathers_logits_into_the_persistent_buffer(
    tp_group, collective_calls, kind, sequence_parallel, last_token_logits, path, mup
):
    """With ``logits_output_buffer`` set (dynamic inference under CUDA graphs), the model's LM
    head gathers the logits straight into the buffer rows: the same logits as gathering into a
    new tensor and copying it in, the rows past this step's untouched, eagerly and replayed."""
    group, nvls = tp_group
    if path == "multimem" and not nvls:
        pytest.skip("needs NVLS (multicast) capable devices")
    model = _model(kind, group, sequence_parallel)
    model.output_layer.use_inference_optimized_all_gather = path != "default"
    model.config.inference_disable_triton_nvls_kernels = path == "nccl"
    if mup:
        # MuP output scaling runs in place on the buffer when the head emits fp32 logits.
        model.config.use_mup = True
        model.config.mup_output_mult = 0.375
    assert model.lm_head_can_emit_fp32

    padded_tokens = 16
    context = _InferenceContext(
        padded_tokens, torch.tensor([3, 9, 15], device="cuda"), last_token_logits
    )
    rows = 3 if last_token_logits else padded_tokens
    local_tokens = padded_tokens // group.size() if sequence_parallel else padded_tokens
    # Without sequence parallelism every TP rank holds the same hidden states.
    rank_seed = torch.distributed.get_rank() if sequence_parallel else 0

    def decoder_input(seed):
        generator = torch.Generator(device="cuda").manual_seed(seed + rank_seed)
        return torch.randn(
            local_tokens, 1, HIDDEN, generator=generator, device="cuda", dtype=torch.bfloat16
        )

    inputs = [decoder_input(seed) for seed in (5, 6)]
    buffer = torch.full((1, BUFFER_ROWS, VOCAB), -7.0, device="cuda")

    def forward(x):
        return model(
            input_ids=None,
            position_ids=None,
            attention_mask=None,
            decoder_input=x,
            inference_context=context,
            runtime_gather_output=True,
        )

    # "default": the head's training all-gather (not built inference-optimized), in inference.
    with InferenceMode.active():
        # Reference: no persistent buffer, so the gathered logits are a new tensor.
        reference = [forward(x).clone() for x in inputs]
        assert reference[0].shape == (1, rows, VOCAB)
        assert reference[0].dtype == torch.float32
        assert collective_calls[-1] == ("multimem" if path == "multimem" else "nccl")

        context.logits_output_buffer = buffer
        with _LogitsWrites(rows * VOCAB) as writes:
            logits = forward(inputs[0])
        # One write of the gathered logits into the buffer (plus the in-place MuP scaling)
        # instead of a concatenation and a copy.
        assert writes.ops == (["cat", "mul_"] if mup else ["cat"])
        assert logits.data_ptr() == buffer.data_ptr()
        assert torch.equal(logits, reference[0])
        assert torch.all(buffer[0, rows:] == -7.0)

        # CUDA graph replay on new inputs.
        static = torch.zeros_like(inputs[0])
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward(static)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = forward(static)
        for x, ref in zip(inputs, reference):
            buffer.fill_(-7.0)
            static.copy_(x)
            graph.replay()
            assert torch.equal(static_out, ref)
            assert torch.all(buffer[0, rows:] == -7.0)
