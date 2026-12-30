# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/cce825743d2c6f0ae46ea9cf3dce1811d90e4d6d/tests/unit_tests/models/ernie/ernie55_test_utils.py
# Source license: Apache-2.0.
# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/ernie55_test_utils.py
# Source license: Apache-2.0.

# Graph prerequisites and CP harness adapted from:
# https://github.com/jingqiny-99/Megatron-Bridge/tree/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie
# Sources: test_ernie55_cuda_graph_gpu.py, test_ernie55_d_cuda_graph_gpu.py, test_ernie55_cp_model.py.
# Also adapted from test_ernie55_step.py and test_ernie55_step_cp.py at the same revision.
# Source license: Apache-2.0.

"""Shared fixtures and numerical checks for ERNIE 5.5 tests."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import os
import sys
import types
from typing import Any

import pytest
import torch

_REAL_CURRENT_DEVICE = torch.cuda.current_device

# Test modules written for a single process: they build ERNIE 5.5 layers on CPU in a single-process gloo world, or
# check the files that an HF checkpoint save writes.
SINGLE_PROCESS_MODULES = (
    "test_ernie55_batched_muon.py",
    "test_ernie55_builder.py",
    "test_ernie55_cuda_graph.py",
    "test_ernie55_d_cuda_graph.py",
    "test_ernie55_expert_load.py",
    "test_ernie55_force_balance.py",
    "test_ernie55_fused_situ_prob.py",
    "test_ernie55_hca.py",
    "test_ernie55_latent_mqa.py",
    "test_ernie55_mappings.py",
    "test_ernie55_mhc_mtp.py",
    "test_ernie55_moe.py",
    "test_ernie55_multimax.py",
    "test_ernie55_step.py",
)
# Set by test_ernie55_single_process.py for the single-process pytest it runs those modules in.
SINGLE_PROCESS_ENV = "ERNIE55_SINGLE_PROCESS"


def single_process_runs_here() -> bool:
    """Whether the single-process test modules (:data:`SINGLE_PROCESS_MODULES`) run in this process.

    Their fixtures create a single-process gloo world when no default process group exists; their CPU collectives
    and checkpoints need one, and their HF checkpoint saves write files only on global rank 0 of a distributed
    world. Under a ``torch.distributed`` launch, as Megatron-LM's CI runs the unit tests, the ranks share a world,
    and on a GPU host the GPU tests leave an NCCL-only default process group in place (NCCL cannot be set up twice
    in one process). These modules then skip, and ``test_ernie55_single_process.py`` runs them in a separate
    single-process pytest.
    """
    if os.environ.get(SINGLE_PROCESS_ENV) == "1":
        return True
    launched = "TORCHELASTIC_RUN_ID" in os.environ or int(os.environ.get("WORLD_SIZE", "1")) > 1
    return not launched and not torch.cuda.is_available()


SINGLE_PROCESS_SKIP = pytest.mark.skipif(
    not single_process_runs_here(),
    reason="runs in a single-process pytest of its own (test_ernie55_single_process.py)",
)


def consume_pending_cuda_error(device: torch.device | int | str) -> None:
    """Report, and so clear, a CUDA error that a failed kernel probe left pending on ``device``.

    A FlashMLA launch without a kernel image for the GPU (its sparse kernels on H100 in some builds) raises, but
    leaves the error pending: the next PyTorch launch reports it again, in whichever test runs next. Probes that
    catch a failed launch call this, so one throwaway launch reports it here instead.
    """
    try:
        torch.zeros(1, device=device).add_(1)
        torch.cuda.synchronize(device)
    except Exception:  # the pending error itself; the launch after it runs normally
        pass


# The released FP8 checkpoints' quantization_config.
FP8_QUANTIZATION = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "scale_fmt": "ue8m0",
    "weight_block_size": [128, 128],
}


def fp8_quantize(
    tensors: dict[str, torch.Tensor], names: list[str], block_size: int
) -> dict[str, torch.Tensor]:
    """``tensors`` with ``names`` stored as the released FP8 checkpoints store their linear weights.

    Each tensor becomes e4m3 with one power-of-two inverse scale per ``block_size`` x ``block_size`` block,
    stored in F32 under ``<name>_scale_inv`` (the ``ue8m0`` scale format); partial blocks at the edges are
    allowed, as in :func:`fp8_reference`.
    """
    quantized = dict(tensors)
    for name in names:
        weight = tensors[name].float()
        blocks = tuple(-(-size // block_size) for size in weight.shape)
        scale_inv = torch.empty(blocks, dtype=torch.float32)
        scaled = torch.empty_like(weight)
        for row in range(blocks[0]):
            for col in range(blocks[1]):
                rows, cols = (
                    slice(row * block_size, (row + 1) * block_size),
                    slice(col * block_size, (col + 1) * block_size),
                )
                amax = weight[rows, cols].abs().amax().clamp(min=2.0**-120)
                scale_inv[row, col] = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
                scaled[rows, cols] = weight[rows, cols] / scale_inv[row, col]
        quantized[name] = scaled.to(torch.float8_e4m3fn)
        quantized[f"{name}_scale_inv"] = scale_inv
    return quantized


def fp8_reference(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """What an FP8 checkpoint tensor stands for: each block times its inverse scale, in ``dtype``."""
    rows, cols = weight.shape
    scales = scale_inv.repeat_interleave(block_size, 0)[:rows].repeat_interleave(block_size, 1)[
        :, :cols
    ]
    return (weight.float() * scales).to(dtype)


# Callers that must see the real device: torch itself and the Triton runtime it drives.
_DEVICE_AWARE_PACKAGES = ("torch", "triton")


class CPURotaryTorch:
    """Adapt the RoPE cache's explicit CUDA device constructor to this CPU fixture."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def device(*args, **kwargs):
        # The fixture returns "cpu" for direct allocations as well as the current-device index.
        if args == ("cuda", "cpu") and not kwargs:
            return torch.device("cpu")
        return torch.device(*args, **kwargs)


def cpu_current_device() -> int | str:
    """``torch.cuda.current_device`` for CPU tests: ``"cpu"`` for model code, the real index for torch.

    Megatron-Core allocates router buffers, RoPE tables, the compressor APE and the DSA loss tracker
    on ``torch.cuda.current_device()``. The ERNIE 5.5 CPU tests therefore patch it to return ``"cpu"``,
    so they run on CPU even when a GPU is visible. Callers inside torch and Triton get the real device
    index instead. With a visible GPU, the first ``torch.compile`` call checks the device's Triton
    and TMA support through ``current_device()`` and uses the answer as a list index or compares it
    with integers. A blanket ``"cpu"`` would make every compiled Megatron-Core helper fail to trace.
    Without CUDA, those checks never call ``current_device()``.

    Use as ``monkeypatch.setattr(torch.cuda, "current_device", cpu_current_device)``.

    Returns:
        ``"cpu"``, or the real current CUDA device index when the caller is in torch or Triton.
    """
    caller = sys._getframe(1).f_globals.get("__name__", "")
    if caller.partition(".")[0] in _DEVICE_AWARE_PACKAGES:
        return _REAL_CURRENT_DEVICE()
    return "cpu"


class _ModuleProxy:
    """Override selected module attributes without changing the shared module."""

    def __init__(self, module: types.ModuleType, **overrides: Any) -> None:
        self._module = module
        self._overrides = overrides

    def __getattr__(self, name: str) -> Any:
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._module, name)


def patch_cpu_rotary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adapt rotary CUDA device queries alongside :func:`cpu_current_device` in CPU tests.

    Newer Core builds a CUDA device from the patched current-device result and probes stream
    capture while caching embeddings. Override only the rotary module's device/capture bindings: retain
    Core's eager cache and embedding math, without claiming CUDA graph coverage or changing
    torch's process-wide device constructor. The caller's monkeypatch restores the binding.
    """
    from megatron.core.models.common.embeddings import rotary_pos_embedding

    def device(*args: Any, **kwargs: Any) -> torch.device:
        if args == ("cuda", "cpu") and not kwargs:
            return torch.device("cpu")
        return torch.device(*args, **kwargs)

    cuda = _ModuleProxy(torch.cuda, is_current_stream_capturing=lambda: False)
    monkeypatch.setattr(
        rotary_pos_embedding, "torch", _ModuleProxy(torch, device=device, cuda=cuda)
    )
    register_constant = getattr(rotary_pos_embedding, "register_capture_constant", None)
    if register_constant is not None:

        def register_capture_constant(tensor: torch.Tensor) -> None:
            # CPU constants have no CUDA graph owner; preserve registration for CUDA tensors.
            if tensor.is_cuda:
                register_constant(tensor)

        monkeypatch.setattr(
            rotary_pos_embedding, "register_capture_constant", register_capture_constant
        )


def mtp_row_loss_oracle(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    cu_seqlens: list[int],
    *,
    depth: int = 1,
) -> float:
    """fp64 per-row loss of MTP ``depth`` (1-based) of a packed ``b = 1`` row, written from the MTP definition.

    Depth ``k`` predicts the target ``k`` positions ahead inside the same document: labels and mask move ``k``
    positions left within each document of ``cu_seqlens``, and the last ``k`` positions of a document get no target.
    The row loss is the masked mean of the token cross entropies.

    Args:
        logits: ``[s, 1, vocab]`` logits of the depth.
        labels: ``[1, s]`` targets aligned with the inputs (``-100`` or any id where ``loss_mask`` is 0).
        loss_mask: ``[1, s]`` 1 for supervised tokens.
        cu_seqlens: Document boundaries of the row.
        depth: MTP depth, 1-based.

    Returns:
        The row's mean MTP cross entropy.
    """
    rolled_labels, rolled_mask = labels.clone(), loss_mask.clone()
    for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]):
        tail = min(depth, end - start)
        rolled_labels[0, start:end] = torch.cat(
            [labels[0, start + depth : end], labels.new_zeros(tail)]
        )
        rolled_mask[0, start:end] = torch.cat(
            [loss_mask[0, start + depth : end], loss_mask.new_zeros(tail)]
        )
    log_probs = torch.log_softmax(logits.double()[:, 0], dim=-1)
    nll = -log_probs.gather(-1, rolled_labels[0].clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return float((nll * rolled_mask[0].double()).sum() / rolled_mask.double().sum().clamp(min=1))


def mtp_tracked_losses() -> torch.Tensor | None:
    """Every MTP depth's loss in Megatron-Core's MTP tracker (``loss_sums`` on dev, ``loss_values`` on main)."""
    from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

    tracker = MTPLossLoggingHelper.tracker
    return tracker.get("loss_sums", tracker.get("loss_values"))


# Rows of the routed SiTU-GLU x probability (fused_situ_prob) whose products are fp32 subnormals: they tell PyTorch's
# IEEE multiply from libdevice's flush-to-zero mul_rn. (gate, up, probability, output gradient; None = a spread of
# O(1) values.) a = round(situ(gate, up)) at beta 4 (beta 1 in brackets), with any linear beta:
SITU_PROB_SUBNORMAL_ROWS: tuple[tuple[float, float, float, float | None], ...] = (
    # a ~ -1.8e-37 (-4.5e-38), normal; a * p ~ -9e-39 (-2e-39), subnormal: the forward product.
    (-86.0, 1.0, 0.05, None),
    # a ~ -1.1e-38 (-2.7e-39), a bf16 subnormal; a * p ~ -2.7e-38 (-6.7e-39): a subnormal factor.
    (-86.0, 0.06, 2.5, None),
    # dy * p = 2^-126 - 2^-135, subnormal, whose bf16 rounding is the normal 2^-126: the activation gradient. It
    # reaches the input gradient at beta 4.
    (2.0, 4.0, (1 - 2**-9) * 2**-6, 2.0**-120),
    # The same activation gradient, negative, at a gate and up whose input gradient stays normal at every beta and
    # linear beta.
    (0.25, 8.0, (1 - 2**-9) * 2**-6, -(2.0**-120)),
)


def situ_prob_subnormal_rows(
    width: int, *, dtype: torch.dtype = torch.bfloat16, device: str | torch.device = "cpu"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The rows of :data:`SITU_PROB_SUBNORMAL_ROWS` as inputs of the routed activation.

    Args:
        width: Columns of the activation (half the fc1 output).
        dtype: Dtype of the fc1 output and the output gradient.
        device: Device of the tensors.

    Returns:
        ``x`` ``[rows, 2 * width]`` (gate half, then up half), fp32 ``probs`` ``[rows, 1]`` and the output gradient
        ``[rows, width]``. Rows without a gradient value get ``linspace(-0.5, 2, width)``: small values give subnormal
        probability-gradient products, and the asymmetric spread keeps their sum from cancelling.
    """
    gate = (
        torch.tensor([row[0] for row in SITU_PROB_SUBNORMAL_ROWS]).unsqueeze(-1).expand(-1, width)
    )
    up = torch.tensor([row[1] for row in SITU_PROB_SUBNORMAL_ROWS]).unsqueeze(-1).expand(-1, width)
    probs = torch.tensor([[row[2]] for row in SITU_PROB_SUBNORMAL_ROWS], dtype=torch.float32)
    spread = torch.linspace(-0.5, 2.0, width)
    out_grad = torch.stack(
        [
            spread if row[3] is None else torch.full((width,), row[3])
            for row in SITU_PROB_SUBNORMAL_ROWS
        ]
    )
    x = torch.cat([gate, up], dim=-1)
    return (
        x.to(device=device, dtype=dtype),
        probs.to(device),
        out_grad.to(device=device, dtype=dtype),
    )


class CallRecorder:
    """Stand-in for a kernel entry point: records every call and returns ``result(*args, **kwargs)``."""

    def __init__(self, result) -> None:
        self.calls: list[tuple[tuple, dict]] = []
        self.result = result

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result(*args, **kwargs)


def isolate_fused_dispatch(monkeypatch) -> types.ModuleType:
    """Give a test a clean ERNIE 5.5 fused-op dispatch; ``monkeypatch`` restores the process state afterwards.

    Megatron-Core's ``situ_glu`` bindings and ``cp_utils.apply_thd_cp_local_rope_unfused`` go back to the
    Megatron-Core functions (unwrapped), and the recorded SiTU-GLU scales, the one-time log keys and
    ``FUSED_OP_CALLS`` start empty. Building an ERNIE 5.5 model installs the dispatchers process-wide; without this, a test would
    see the dispatchers and counts of the tests before it.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.

    Returns:
        The ``fused_dispatch`` module.
    """
    import collections

    from megatron.bridge.models.ernie.modeling_ernie55 import fused_dispatch

    for site in fused_dispatch.SITU_GLU_SITES:
        module = importlib.import_module(site)
        current = module.situ_glu
        monkeypatch.setattr(module, "situ_glu", getattr(current, "ernie55_eager", current))
    cp_utils = importlib.import_module(fused_dispatch.CP_UTILS_MODULE)
    current = cp_utils.apply_thd_cp_local_rope_unfused
    monkeypatch.setattr(
        cp_utils, "apply_thd_cp_local_rope_unfused", getattr(current, "ernie55_unfused", current)
    )
    monkeypatch.setattr(fused_dispatch, "_STATE", fused_dispatch._DispatchState())
    monkeypatch.setattr(fused_dispatch, "FUSED_OP_CALLS", collections.Counter())
    return fused_dispatch


def record_batched_vha_mixes(monkeypatch) -> list[tuple[int, ...]]:
    """Observe dispatch during forward and capture. Both paths can produce identical outputs."""
    from megatron.bridge.models.ernie.modeling_ernie55 import ops

    calls: list[tuple[int, ...]] = []
    apply = ops._TokenBatchedHeadMix.apply

    def recording_apply(mix, rows):
        calls.append(tuple(rows.shape))
        return apply(mix, rows)

    monkeypatch.setattr(ops._TokenBatchedHeadMix, "apply", recording_apply)
    return calls


def assert_lazy_triton_import(module_path: str) -> None:
    """Isolate the kernel module's Triton imports from PyTorch's own import-time probes."""
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent("""
        import importlib.abc
        import importlib.util
        import sys

        # Torch may probe or import Triton during its own initialization. Test the ERNIE
        # module's lazy dependency separately from Torch's optional-dependency handling.
        import torch

        for name in tuple(sys.modules):
            if name == "triton" or name.startswith("triton."):
                del sys.modules[name]


        class BlockTriton(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "triton" or name.startswith("triton."):
                    raise ImportError(f"{name} is blocked")
                return None


        sys.meta_path.insert(0, BlockTriton())
        spec = importlib.util.spec_from_file_location("ernie55_kernel_without_triton", sys.argv[1])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        loaded = sorted(name for name in sys.modules if name == "triton" or name.startswith("triton."))
        assert not loaded, loaded
        assert module.triton is None and not module._KERNELS_LOADED
        try:
            module._load_kernels()
        except ImportError:
            pass
        else:
            raise AssertionError("defining the kernels must import Triton")
        """)
    result = subprocess.run(
        [sys.executable, "-c", code, module_path], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-4000:]


def compare_mhc_graph_tensors(
    candidate,
    reference,
    rerun,
    *,
    run_candidate,
    run_reference,
    cp_group,
    label,
    report,
    bitwise=("output",),
):
    """Check every tensor, comparing scalar mHC gates locally and after CP reduction.

    The sparse backward uses atomic reductions on Hopper. A nearly cancelled
    one-element gradient can cross the relative gate even for two eager runs.
    Use a fixed, balanced sample count on both paths. Other gradients, outputs
    and the deterministic MTP comparisons keep their original one-shot checks.
    """
    names = (
        "hyper_connection.alpha_pre",
        "hyper_connection.alpha_post",
        "hyper_connection.alpha_res",
    )

    def gates(tensors):
        return torch.stack([tensors[name].detach().reshape(()) for name in names])

    pairs = [torch.stack((gates(candidate), gates(reference)))]
    for index in range(1, 8):
        if index % 2:
            y = gates(run_reference())
            x = gates(run_candidate())
        else:
            x = gates(run_candidate())
            y = gates(run_reference())
        pairs.append(torch.stack((x, y)))

    samples = torch.stack(pairs)
    summed = samples.clone()
    torch.distributed.all_reduce(summed, group=cp_group)
    failures = []
    for column, name in enumerate(names):
        x, y = samples[:, :, column].double().unbind(1)
        gx, gy = summed[:, :, column].double().unbind(1)
        report(
            f"{label} {name}",
            samples=x.tolist(),
            eager=y.tolist(),
            local_delta=(x.mean() - y.mean()).abs().item(),
            cp_delta=(gx - gy).abs().max().item(),
        )
        if (
            not torch.isfinite(samples[:, :, column]).all()
            or not torch.isfinite(summed[:, :, column]).all()
        ):
            failures.append(f"{name} has a nonfinite mHC gate gradient")
        # Every CP-reduced sample must agree. A bad replay cannot be hidden by averaging.
        if ((gx - gy).abs() > 1e-2 * gy.abs()).any():
            failures.append(f"{name} CP sums differ: {gx.tolist()} vs {gy.tolist()}")
        if (x.mean() - y.mean()).abs() > 1e-2 * y.mean().abs():
            failures.append(f"{name} local means differ: {x.mean().item()} vs {y.mean().item()}")
    for sample in (candidate, reference, rerun):
        for name in names:
            sample.pop(name)
    return failures + compare_graph_tensors(candidate, reference, rerun, label, bitwise=bitwise)


def graph_row(setup, wrapper, *, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a reproducible global fp32 row and return this CP rank's slice."""
    local_rows = wrapper.config.max_seqlen_per_dp_cp_rank
    shape = (
        local_rows * setup.cp,
        1,
        wrapper.config.mhc_num_residual_streams * wrapper.config.hidden_size,
    )
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(seed)
    hidden = 0.02 * torch.randn(shape, device=device, generator=generator)
    grad_output = torch.randn(shape, device=device, generator=generator)
    rows = slice(setup.cp_rank * local_rows, (setup.cp_rank + 1) * local_rows)
    return hidden[rows].contiguous(), grad_output[rows].contiguous()


def run_graph_wrapper(wrapper, hidden, grad_output, params):
    """Copy outputs and gradients before another replay overwrites the graph buffers."""
    wrapper.zero_grad(set_to_none=True)
    inputs = hidden.detach().clone().requires_grad_(True)
    output, context = wrapper(hidden_states=inputs, attention_mask=None, packed_seq_params=params)
    assert context is None
    output.backward(grad_output)
    # Clone everything: a replay's output and gradients live in the graph's static buffers.
    tensors = {"output": output.detach().clone(), "input": inputs.grad.detach().clone()}
    tensors.update(
        {
            name: param.grad.detach().float().clone()
            for name, param in wrapper.named_parameters()
            if param.grad is not None
        }
    )

    return tensors


@contextlib.contextmanager
def eager_wrappers(*wrappers):
    """Run the wrappers eagerly while they have graphs (Megatron-Core replays whenever ``te_cuda_graphs`` is set)."""
    graphs = [wrapper.te_cuda_graphs for wrapper in wrappers]
    for wrapper in wrappers:
        wrapper.te_cuda_graphs = []
    try:
        yield
    finally:
        for wrapper, graph in zip(wrappers, graphs):
            wrapper.te_cuda_graphs = graph


@dataclasses.dataclass
class GraphRecord:
    graph: object
    replays: list[int]


def capture_graphs(setup, wrappers, *, wrap=None, track_indexer=False) -> list[GraphRecord]:
    """Capture the TE callables as at PP1. Count replays, including optional contribution hooks."""
    from transformer_engine.pytorch.graph import make_graphed_callables

    from megatron.core.transformer import cuda_graphs

    sample_args, sample_kwargs = [], []
    for wrapper in wrappers:
        static_inputs = wrapper.get_layer_static_inputs(
            wrapper.config.max_seqlen_per_dp_cp_rank * setup.cp, 1
        )
        sample_args.append((static_inputs.pop("hidden_states"),))
        sample_kwargs.append(static_inputs)
    torch.cuda.synchronize()
    cuda_graphs._set_capture_start()
    try:
        graphs = make_graphed_callables(
            tuple(wrappers),
            sample_args,
            num_warmup_iters=2,
            allow_unused_input=True,
            sample_kwargs=sample_kwargs,
            fp8_enabled=False,
            _order=[1, -1],
            _num_layers_per_chunk=[len(wrappers)],
            _reuse_graph_input_output_buffers=True,
        )
    finally:
        cuda_graphs._set_capture_end()
    torch.cuda.synchronize()
    if track_indexer:
        from megatron.core.transformer.experimental_attention_variant import dsa

        # Discard capture warmups, preserving the reduction groups.
        dsa.DSAIndexerLossLoggingHelper.clean_loss_in_tracker(preserve_groups=True)
    captured = []
    for wrapper, graph in zip(wrappers, graphs):
        record = GraphRecord(graph=graph, replays=[])
        target = wrap(wrapper, graph) if wrap is not None else graph

        def replay(*args, _record=record, _target=target, **kwargs):
            _record.replays.append(1)
            return _target(*args, **kwargs)

        wrapper.te_cuda_graphs = [replay]
        captured.append(record)
    return captured


def release_graphs(wrappers: list, captured: list[GraphRecord]) -> None:
    """Drop the graphs as Megatron-Core's ``delete_cuda_graphs`` does: reset them, then release what they kept."""
    for wrapper, record in zip(wrappers, captured):
        wrapper.te_cuda_graphs = []
        reset = getattr(record.graph, "reset", None)
        if callable(reset):
            reset()
        wrapper.clear_te_cuda_graph_static_hidden_inputs()
    torch.cuda.synchronize()


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().double().flatten(), b.detach().double().flatten()
    denominator = a.norm() * b.norm()
    if denominator == 0:
        return 1.0 if torch.equal(a, b) else 0.0
    return (a @ b / denominator).item()


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual, expected = actual.detach().double(), expected.detach().double()
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-300)).item()


def compare_graph_tensors(graph, eager, rerun, label, *, bitwise=("output",)) -> list[str]:
    """Gate replay errors against repeated eager runs, including reproducible exact outputs."""
    failures = []
    if set(graph) != set(eager):
        failures.append(f"{label} tensors differ in presence: {sorted(set(graph) ^ set(eager))}")
    for run, kind in ((graph, "graph"), (eager, "eager")):
        if any(run[key].dtype != torch.float32 for key in ("input", "output") if key in run):
            failures.append(f"{label} {kind}: output and input gradient must be fp32")
    for name in sorted(set(graph) & set(eager)):
        actual, expected = graph[name], eager[name]
        if name not in rerun:
            failures.append(f"{label} {name}: missing in the second eager run")
            continue
        if not all(torch.isfinite(t).all() for t in (actual, expected, rerun[name])):
            failures.append(f"{label} {name}: non-finite graph or eager value")
            continue
        if name in bitwise and torch.equal(expected, rerun[name]):
            if not torch.equal(actual, expected):
                failures.append(f"{label} {name}: eager runs agree bitwise, the graph differs")
            continue
        if expected.abs().max() == 0:
            if actual.abs().max() != 0:
                failures.append(f"{label} {name}: eager gives exactly zero, the graph does not")
            continue
        cosine, rel_err = _cosine(actual, expected), _rel_err(actual, expected)
        cosine_noise = max(0.0, 1.0 - _cosine(rerun[name], expected))
        rel_noise = _rel_err(rerun[name], expected)
        min_cosine = min(0.9999, 1.0 - 3.0 * cosine_noise)
        max_rel_err = max(1e-2, 3.0 * rel_noise)
        if cosine < min_cosine or rel_err > max_rel_err:
            failures.append(
                f"{label} {name}: cosine {cosine:.7f} (bar {min_cosine:.7f}), relative L2 {rel_err:.3e} "
                f"(bar {max_rel_err:.3e}, eager run-to-run {rel_noise:.3e})"
            )
    return failures


def graph_model_config(*, local_rows: int, streams: int) -> dict[str, Any]:
    """Build a fresh graph configuration with the same H and D geometry in both GPU suites."""
    return dict(
        normalization="RMSNorm",
        layernorm_epsilon=1e-06,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        add_bias_linear=False,
        experimental_attention_variant="dsv4_hybrid",
        apply_rope_fusion=False,
        bias_activation_fusion=False,
        gradient_accumulation_fusion=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        init_method_std=0.02,
        cp_partition_mode="contiguous",
        cp_comm_type="all_gather",
        dsa_kernel_backend="cudnn",
        dsa_indexer_loss_coeff=0.01,
        dsa_indexer_use_sparse_loss=True,
        dsa_indexer_k_norm_fp32=True,
        gated_linear_unit=True,
        ffn_hidden_size=2048,
        enable_mhc_connections=True,
        mhc_num_residual_streams=streams,
        ernie_fused_mhc=True,
        recompute_granularity="selective",
        recompute_modules=["layernorm"],
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=["attn"],
        use_te_rng_tracker=True,
        max_seqlen_per_dp_cp_rank=local_rows,
        # H layers use 64 heads of width 512.
        hidden_size=1024,
        num_attention_heads=64,
        q_lora_rank=512,
        v_head_dim=512,
        qk_pos_emb_head_dim=64,
        output_projection_groups=8,
        output_projection_lora_rank=512,
        csa_window_size=128,
        csa_compress_rotary_base=160000.0,
        ernie_vha_rank=16,
        # D layers use absorbed MLA and a cuDNN indexer.
        ernie_d_num_attention_heads=64,
        ernie_d_q_lora_rank=1024,
        ernie_d_kv_lora_rank=512,
        ernie_d_qk_head_dim=448,
        ernie_d_qk_pos_emb_head_dim=64,
        ernie_d_v_head_dim=256,
        ernie_d_rotary_base=10000.0,
        dsa_indexer_n_heads=64,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=2048,
    )


def skip_unavailable_gpu(reason: str) -> None:
    """A missing dependency must fail strict GPU jobs."""
    if os.environ.get("ERNIE55_GPU_STRICT") == "1":
        pytest.fail(
            f"{reason} (ERNIE55_GPU_STRICT=1 turns this skip into a failure)", pytrace=False
        )
    pytest.skip(reason)


def missing_graph_dependencies(world_size: int, *, require_hadamard: bool) -> tuple[str, ...]:
    """Check all graph prerequisites, including the D layer's Hadamard transform."""
    if not torch.cuda.is_available():
        return ("CUDA devices",)
    missing = []
    if (
        torch.cuda.device_count() < world_size
        or int(os.environ.get("WORLD_SIZE", "1")) != world_size
    ):
        missing.append(
            f"{world_size} GPUs and a {world_size}-rank launch "
            f"(torch.distributed.run --nproc-per-node {world_size})"
        )
    expandable = [
        name
        for name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
        if "expandable_segments:True" in os.environ.get(name, "")
    ]
    if expandable and os.environ.get("NCCL_GRAPH_REGISTER") != "0":
        missing.append(
            f"NCCL_GRAPH_REGISTER=0 ({expandable[0]} enables expandable segments, as Ernie55TECudaGraphHelper checks)"
        )
    packages = [("transformer_engine.pytorch", "Transformer Engine"), ("triton", "Triton")]
    if require_hadamard:
        packages.append(("fast_hadamard_transform", "fast_hadamard_transform"))
    for module_name, label in packages:
        try:
            importlib.import_module(module_name)
        except Exception as error:
            missing.append(f"{label} ({type(error).__name__}: {error})")
    major, minor = torch.cuda.get_device_capability()
    if major < 9:
        missing.append(f"an SM90+ GPU (found sm_{major}{minor})")
    try:
        from flash_mla import flash_mla_sparse_fwd  # noqa: F401
    except Exception as error:
        missing.append(f"FlashMLA flash_mla_sparse_fwd ({type(error).__name__}: {error})")
    try:
        from cudnn import DSA  # noqa: F401
    except Exception as error:
        missing.append(f"cudnn-frontend DSA ({type(error).__name__}: {error})")
    from megatron.bridge.models.ernie.modeling_ernie55 import context_parallel
    from megatron.core.transformer.experimental_attention_variant.csa_utils import (
        thd_layout_kernels,
    )
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        DSv4HybridAttention,
    )

    if not getattr(thd_layout_kernels, "_CUTE_AVAILABLE", False):
        missing.append("CuTe DSL (nvidia-cutlass-dsl) for DSv4's THD CP kernels")
    if not callable(getattr(DSv4HybridAttention, "_post_o_group_proj", None)):
        missing.append("Megatron-Core's DSv4 _post_o_group_proj hook (dev f78809f6d or later)")
    if context_parallel.load_cp_layout_api() is None:
        missing.append("Megatron-Core's CP partition converter (dev)")
    return tuple(missing)


def assert_all_ranks(failures: list[str], label: str) -> None:
    """Fail on every rank if any rank failed, so no rank waits in a later collective."""
    import torch.distributed as dist

    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, failures)
    problems = [
        f"rank {rank}: {failure}" for rank, items in enumerate(gathered) for failure in items
    ]
    assert not problems, f"{label}:\n" + "\n".join(problems[:40])


@pytest.fixture(scope="module", params=[2, 4], ids=["cp2", "cp4"])
def cp_results(request, tmp_path_factory):
    """Run a module's CASES together under one Gloo launch per CP size."""
    from megatron.bridge.models.ernie.modeling_ernie55 import context_parallel
    from tests.unit_tests.bridge.ernie.ernie55_cp_harness import run_cases

    if context_parallel.load_cp_layout_api() is None:
        pytest.skip("ERNIE 5.5 requires the CP partition converter for CP > 1")
    return run_cases(
        world_size=request.param,
        module_name=request.module.__name__,
        setup_name="setup_rank",
        case_names=request.module.CASES,
        workdir=tmp_path_factory.mktemp(f"ernie55_cp{request.param}"),
    )


def assert_cp_case(results: dict) -> None:
    """Report every failed rank of a distributed comparison."""
    assert len(results) > 1, "no rank reported"
    failures = [
        f"--- rank {rank} ---\n{result['error']}"
        for rank, result in results.items()
        if not result["ok"]
    ]
    assert not failures, "\n".join(failures)


def install_step_context(monkeypatch, record_lengths):
    """Supply timers and mutable iteration state to the real forward step in CPU tests."""
    from unittest.mock import MagicMock

    from megatron.bridge.models.ernie import ernie55_step
    from megatron.training import training
    from megatron.training.config import RerunStateMachineConfig

    state = types.SimpleNamespace(iteration=0)
    cfg = types.SimpleNamespace(
        profiling=None,
        rerun_state_machine=RerunStateMachineConfig(
            check_for_nan_in_loss=True, check_for_spiky_loss=False, spiky_loss_factor=10.0
        ),
    )
    monkeypatch.setattr(training, "update_seqlen_stats_from_cu_seqlens", record_lengths)
    monkeypatch.setattr(ernie55_step, "get_run_config", lambda: cfg)
    monkeypatch.setattr(ernie55_step, "get_train_state", lambda: state)
    monkeypatch.setattr(ernie55_step, "get_timers", MagicMock())
    monkeypatch.setattr(ernie55_step, "_stimer", MagicMock())
    return state
