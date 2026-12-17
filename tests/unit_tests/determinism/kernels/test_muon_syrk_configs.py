# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of Emerging-Optimizers' SYRK kernels with the fixed launch configurations of
``MCORE_MUON_SYRK_FIXED_CONFIGS`` (``muon_syrk_configs``)."""

import pytest
import torch

from megatron.core.optimizer import emerging_optimizers as eo_mod
from megatron.core.optimizer import muon_fused, muon_syrk_configs
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

try:
    from emerging_optimizers.triton_kernels import batched_syrk, syrk

    HAVE_SYRK = bool(syrk.HAS_TRITON_340) and len(syrk.syrk_kernel_bf16.configs) > 1
except ImportError:
    HAVE_SYRK = False

TABLE = (
    muon_syrk_configs.TABLES.get(torch.cuda.get_device_capability())
    if torch.cuda.is_available()
    else None
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not HAVE_SYRK
    or TABLE is None
    or not eo_mod.HAVE_EMERGING_OPTIMIZERS,
    reason="requires CUDA, Emerging-Optimizers' SYRK kernels and a SYRK table for this GPU",
)


@pytest.fixture(autouse=True)
def fixed_configs(monkeypatch):
    """The device table installed, and no autotuner may time a candidate."""
    kernels = (syrk.syrk_kernel_bf16, batched_syrk.batched_syrk_kernel_bf16)
    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_FIXED_CONFIGS", True)
    monkeypatch.setattr(muon_syrk_configs, "_installed", None)

    def _bench(self, *args, config, **meta):
        raise AssertionError(f"autotune timed {config} of {self.base_fn.__name__}")

    monkeypatch.setattr(type(syrk.syrk_kernel_bf16), "_bench", _bench)
    assert muon_syrk_configs.maybe_install() == sum(len(entries) for entries in TABLE.values())
    yield
    for kernel in kernels:
        muon_syrk_configs.uninstall(kernel)


# (kernel, batch, N, K, transposed input, A A^T): the proxy's heaviest keys (expert fc1 and fc2,
# the latter's transposed first step), the N >= 5000 tiles (output projection), and the per-head
# query batch.
CASES = [
    ("syrk_kernel_bf16", 1, 4608, 5120, False, False),
    ("syrk_kernel_bf16", 1, 4608, 5120, False, True),
    ("syrk_kernel_bf16", 1, 2304, 5120, True, False),
    ("syrk_kernel_bf16", 1, 5120, 8192, False, False),
    ("batched_syrk_kernel_bf16", 64, 512, 1280, False, False),
    ("batched_syrk_kernel_bf16", 64, 512, 1280, False, True),
]


@pytest.mark.parametrize(
    "case", CASES, ids=lambda c: f"{c[0]}-B{c[1]}-N{c[2]}-K{c[3]}-T{c[4]}-aat{c[5]}"
)
def test_fixed_syrk_replays(case):
    """One SYRK call (X X^T, or A A^T with the deepseekv4 alpha and beta) with its fixed
    configuration, replayed under side-stream GEMM contention: every element of the symmetric
    output (both triangles) must match bit for bit."""
    name, batch, n, k, trans, aat = case
    seeded()
    shape = (n, k) if name == "syrk_kernel_bf16" else (batch, n, k)
    x = (torch.randn(shape, device="cuda") / k**0.5).to(torch.bfloat16)
    if trans:
        x = x.mT.contiguous().mT
    fn = syrk.tsyrk_ex if name == "syrk_kernel_bf16" else batched_syrk.batched_tsyrk_ex
    if aat:
        a = (x @ x.mT).contiguous()

        def run(a):
            return fn(a, a, alpha=2.0315, beta=-4.7750)

        inputs = (a,)
    else:

        def run(x):
            return fn(x)

        inputs = (x,)
    outputs, _ = assert_replays_bit_exact(
        run, inputs, replays=3, backward=False, contention=True, what=f"SYRK {case}"
    )
    out = outputs["out"]
    assert torch.equal(out, out.mT), "SYRK output is not symmetric"


def test_fixed_syrk_muon_step_replays(monkeypatch):
    """Two TensorParallelMuon steps with SYRK Newton-Schulz on the fixed configurations (fused
    elementwise path) for expert fc2 (transposed) and a per-head batch, replayed bit for bit."""
    monkeypatch.setattr(muon_fused, "MUON_FUSED_ELEMENTWISE", True)
    seeded()
    shapes = [(5120, 2304), (4, 512, 1280)]
    params = [torch.randn(s, device="cuda") for s in shapes]
    grads = [torch.randn(s, device="cuda") for s in shapes]

    def step(*tensors):
        params = [torch.nn.Parameter(t) for t in tensors[: len(shapes)]]
        optimizer = eo_mod.TensorParallelMuon(
            params,
            lr=2e-4,
            momentum=0.95,
            nesterov=True,
            weight_decay=0.1,
            fp32_matmul_prec="medium",
            coefficient_type="deepseekv4",
            num_ns_steps=10,
            scale_mode="rms",
            extra_scale_factor=0.18,
            use_syrk=True,
        )
        for _ in range(2):
            for param, grad in zip(params, tensors[len(shapes) :]):
                param.grad = grad.clone()
            optimizer.step()
        return [p.detach() for p in params]

    assert_replays_bit_exact(
        step,
        (*params, *grads),
        replays=3,
        backward=False,
        contention=True,
        what="Muon step with fixed SYRK configs",
    )
