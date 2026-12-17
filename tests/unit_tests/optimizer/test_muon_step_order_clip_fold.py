# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""``MCORE_MUON_STEP_REORDER`` and ``MCORE_MUON_CLIP_FOLD`` against today's step, bit for bit.

Both switches must leave training unchanged, not close: a missed or doubled clip multiply, or an
update that reads another matrix's state, would change training silently. Every comparison
checks the bit patterns of every parameter (FP32 masters and BF16 model weights), every Muon and
Sinkhorn momentum buffer and every Adam state after several consecutive steps, run with the
switches off (the reference) and on, from the same state, with the clip active (coefficient
below 1) and inactive (clamped to 1, with subnormal gradients present, which TE's multiply
flushes to zero also at a coefficient of 1).

* ``test_clip_coefficient_matches_clip``: ``clip_grads.clip_coefficient`` (which repeats the
  clip's operations for the fold) is the factor ``clip_grad_by_total_norm_fp32`` multiplies the
  gradients by, bit for bit;
* ``test_momentum_fold_matches_te_clip``: the momentum pass with the folded multiply against
  TE's clip kernel followed by the plain pass, over every FP32 bit pattern around the
  subnormal/normal boundary, random values and specials, for several coefficients;
* ``test_chain_bit_identical``: the production nesting (an outer ChainedOptimizer around a
  LayerWise-like chain of a TensorParallelMuon, a Sinkhorn and an Adam, plus an Adam of its own),
  FP32 and BF16 (Float16) wrappers, two Muon groups with their own learning rates, matrices that
  take the fused step and matrices that fall back to Emerging-Optimizers' step (uneven per-head
  split, non-contiguous gradient), a parameter without gradient, a separate grad-norm group, and
  every combination of the two switches;
* ``test_each_gradient_multiplied_once``: per step, every Muon gradient is multiplied exactly
  once (by TE in the clip, in the momentum pass, or by TE right before EO's step);
* ``test_standalone_optimizer``: MegatronOptimizer.clip_grad_norm (a Float16 optimizer stepped
  on its own);
* ``test_fold_exclusions``: --log-num-zeros-in-grad, a finite skip threshold, decoupled
  gradients, a host-float norm, the fused path off, a subclass: today's clip;
* ``test_fused_switch_off_after_clip``: deferred multiplies still happen when the fused path is
  off at the step;
* ``test_reorder_order`` / ``test_spread`` / ``test_reorder_keeps_order_with_tp``: the update
  order (``spread`` of the estimated GPU times), cached, and kept with TP or GTP sharding;
* ``test_cuda_graph_capture``: the folded clip and the reordered step capture in a CUDA graph.
"""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from megatron.core.optimizer import clip_grads
from megatron.core.optimizer import emerging_optimizers as eo_mod
from megatron.core.optimizer import muon_clip_fold, muon_fused, muon_step_order, sinkhorn_fused
from megatron.core.optimizer.optimizer import (
    ChainedOptimizer,
    Float16OptimizerWithFloat16Params,
    FP32Optimizer,
)
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from tests.unit_tests.test_utilities import Utils

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.skipif(not muon_fused.HAVE_TRITON, reason="needs Triton"),
    pytest.mark.skipif(
        not eo_mod.HAVE_EMERGING_OPTIMIZERS, reason="emerging_optimizers is not installed"
    ),
    pytest.mark.skipif(
        clip_grads.multi_tensor_scale_tensor_impl is None,
        reason="needs TE's multi_tensor_scale_tensor (the device clip coefficient)",
    ),
]


@pytest.fixture(autouse=True)
def _model_parallel():
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    yield
    Utils.destroy_model_parallel()


@contextlib.contextmanager
def _switches(reorder=False, fold=False, fused=True, sinkhorn=True):
    saved = (
        muon_step_order.MUON_STEP_REORDER,
        muon_clip_fold.MUON_CLIP_FOLD,
        muon_fused.MUON_FUSED_ELEMENTWISE,
        sinkhorn_fused.SINKHORN_FUSED,
    )
    muon_step_order.MUON_STEP_REORDER = reorder
    muon_clip_fold.MUON_CLIP_FOLD = fold
    muon_fused.MUON_FUSED_ELEMENTWISE = fused
    sinkhorn_fused.SINKHORN_FUSED = sinkhorn
    try:
        yield
    finally:
        (
            muon_step_order.MUON_STEP_REORDER,
            muon_clip_fold.MUON_CLIP_FOLD,
            muon_fused.MUON_FUSED_ELEMENTWISE,
            sinkhorn_fused.SINKHORN_FUSED,
        ) = saved


def _bits(t):
    return t.view(torch.int32) if t.element_size() == 4 else t.view(torch.int16)


def _assert_bitwise(actual, expected, what):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, what
    differ = _bits(actual.contiguous()) != _bits(expected.contiguous())
    if differ.any():
        diff = (actual.double() - expected.double()).abs().max().item()
        raise AssertionError(
            f"{what}: {int(differ.sum())}/{actual.numel()} differ (max {diff:.3e})"
        )


def _te_clip(tensors, clip_coeff):
    """TE's clip multiply, as clip_grad_by_total_norm_fp32 launches it."""
    overflow = torch.zeros(1, dtype=torch.int, device="cuda")
    clip_grads.multi_tensor_applier(
        clip_grads.multi_tensor_scale_tensor_impl, overflow, [tensors, tensors], clip_coeff
    )


def _boundary_values():
    """Every FP32 bit pattern in bands around the subnormal/normal boundary (both signs), random
    values over many magnitudes, zeros and specials."""

    def bits(lo, hi):
        return (
            torch.arange(lo, hi, dtype=torch.int64, device="cuda")
            .to(torch.int32)
            .view(torch.float32)
        )

    gen = torch.Generator(device="cuda").manual_seed(0)
    magnitudes = torch.pow(
        10.0, torch.randint(-44, 38, (1 << 18,), device="cuda", generator=gen).float()
    )
    return torch.cat(
        [
            bits(0x00000000, 0x00080000),  # +0 and the smallest subnormals
            bits(0x00780000, 0x00880000),  # around 2^-126
            bits(0x01000000, 0x01080000),  # around 2^-125 (halved to the boundary)
            bits(-0x7FF80000 - 1, -0x7FF00000),  # negative subnormals near -0
            bits(-0x7F800000 - 0x80000, -0x7F780000),  # around -2^-126
            torch.randn(1 << 18, device="cuda", generator=gen) * magnitudes,
            torch.tensor([0.0, -0.0, float("inf"), -float("inf"), 3e38, -3e38], device="cuda"),
        ]
    )


def test_switches_default_off():
    """Off unless MCORE_MUON_STEP_REORDER / MCORE_MUON_CLIP_FOLD are set."""
    import os

    for name, value in (
        ("MCORE_MUON_STEP_REORDER", muon_step_order.MUON_STEP_REORDER),
        ("MCORE_MUON_CLIP_FOLD", muon_clip_fold.MUON_CLIP_FOLD),
    ):
        if name not in os.environ:
            assert value is False, name


def test_clip_coefficient_matches_clip():
    """clip_grads.clip_coefficient is, bit for bit, the factor clip_grad_by_total_norm_fp32
    multiplies the gradients by (a device total norm; coefficients below 1 and clamped to 1)."""
    for max_norm in (1.0, 0.7):
        for norm in (0.5, 1.0, 2.0 - 1e-6, 1.0 / 0.37, 3.0, 1e3, 1e30):
            total_norm = torch.tensor([norm], dtype=torch.float32, device="cuda")
            params = [torch.nn.Parameter(torch.zeros(n, device="cuda")) for n in (1, 33, 4096)]
            for param in params:
                param.grad = torch.ones_like(param)
            clip_grads.clip_grad_by_total_norm_fp32(params, max_norm, total_norm.clone())
            coeff = clip_grads.clip_coefficient(max_norm, total_norm.clone())
            assert isinstance(coeff, torch.Tensor) and coeff.shape == (1,), coeff
            assert coeff.item() <= 1.0 and coeff.abs().item() >= torch.finfo(torch.float32).tiny
            what = f"max_norm {max_norm} norm {norm!r}"
            for param in params:
                _assert_bitwise(param.grad, coeff.expand_as(param.grad), what)


@pytest.mark.parametrize("nesterov", [True, False])
def test_momentum_fold_matches_te_clip(nesterov):
    """m and G from the momentum pass with the folded multiply equal TE's clip multiply in memory
    followed by the plain pass, bit for bit (FMUL.FTZ, also at a coefficient of 1); the
    gradient is not written."""
    grad = _boundary_values()
    gen = torch.Generator(device="cuda").manual_seed(1)
    momentum = torch.randn(grad.shape, device="cuda", generator=gen) * 1e-3
    momentum.view(-1)[::7] = 0.0
    momentum.view(-1)[1::7] = 1e-40
    norms = [0.5, 2.0 - 1e-6, 10.0, 1.0 / 0.37, 3.0, 1e30]
    for norm in norms:
        clip_coeff = clip_grads.clip_coefficient(
            1.0, torch.tensor([norm], dtype=torch.float32, device="cuda")
        )
        for beta in (0.95, 0.3):
            clipped = grad.clone()
            _te_clip([clipped], clip_coeff)
            ref_m = momentum.clone()
            ref_g = muon_fused.momentum_update(clipped, ref_m, beta, nesterov)
            m = momentum.clone()
            g_in = grad.clone()
            g = muon_fused.momentum_update(g_in, m, beta, nesterov, grad_scale=clip_coeff)
            what = f"coefficient {clip_coeff.item()!r} beta {beta}"
            _assert_bitwise(m, ref_m, f"momentum, {what}")
            if nesterov:
                _assert_bitwise(g, ref_g, f"Nesterov, {what}")
            _assert_bitwise(g_in, grad, f"gradient untouched, {what}")
    # A plain (IEEE) multiply would keep subnormal gradients at a coefficient of 1: the test
    # data must be able to tell.
    one = clip_grads.clip_coefficient(1.0, torch.tensor([0.5], device="cuda"))
    clipped = grad.clone()
    _te_clip([clipped], one)
    assert not torch.equal(_bits(clipped), _bits(grad * one)), "no subnormal in the test data"


def test_momentum_fold_rejects_bad_coefficient():
    grad = torch.randn(64, device="cuda")
    with pytest.raises(ValueError):
        muon_fused.momentum_update(
            grad, torch.zeros_like(grad), 0.95, True, grad_scale=torch.ones(2, device="cuda")
        )
    with pytest.raises(ValueError):
        muon_fused.momentum_update(
            grad,
            torch.zeros_like(grad),
            0.95,
            True,
            grad_scale=torch.ones(1, dtype=torch.float64, device="cuda"),
        )


# ------------------------------------------------------------------------------- optimizer chains
# (shape, kind): "fused" takes the fused step; "qkv" a uniform per-head split (fused, batched);
# "uneven" an uneven per-head split (EO's step); "strided" a non-contiguous gradient (EO's step);
# "nograd" no gradient; "mtp" a separate grad-norm group.
MUON = [
    ((256, 192), "fused"),
    ((320, 128), "fused"),  # Newton-Schulz on the transpose
    ((4 * 64, 80), "qkv"),
    ((96, 64), "uneven"),
    ((128, 96), "strided"),
    ((24, 512), "fused"),
    ((64, 64), "nograd"),
    ((160, 96), "mtp"),
    ((512, 384), "fused"),
    ((48, 256), "fused"),
]
SINKHORN = [(512, 64)]
INNER_ADAM = [(64,), (32, 16)]
OUTER_ADAM = [(128,), (16, 16)]


def _grad_values(shape, step, gen):
    """Step 0 and 2: large gradients (clip active); 1 and 3: small ones (coefficient clamped to
    1); every step with subnormals."""
    scale = (3.0, 1e-5, 1.0, 1e-4)[step % 4]
    g = torch.randn(shape, device="cuda", generator=gen) * scale
    flat = g.view(-1)
    flat[::53] = 1e-40
    flat[1::53] = -3e-42
    flat[2::53] = 0.0
    return g


class _Model:
    """Parameters, main_grad buffers and the optimizer chain of one trajectory."""

    def __init__(self, bf16, mtp=True, use_syrk=False, shapes=None):
        gen = torch.Generator(device="cuda").manual_seed(1234)
        dtype = torch.bfloat16 if bf16 else torch.float32
        self.bf16 = bf16

        def param(shape):
            values = torch.randn(shape, device="cuda", generator=gen) * 0.02
            return torch.nn.Parameter(values.to(dtype))

        self.muon_params, self.kinds = [], []
        for shape, kind in shapes or MUON:
            p = param(shape)
            if kind == "qkv":
                p.is_qkv, p.qkv_split_shapes = True, [shape[0] // 4] * 4
            if kind == "uneven":
                p.is_qkv, p.qkv_split_shapes = True, [32, 32, 16, 16]
            if kind == "mtp" and mtp:
                p.grad_norm_group = "mtp"
            if kind == "strided":
                p.main_grad = torch.zeros(shape[::-1], device="cuda").t()
            elif kind != "nograd":
                p.main_grad = torch.zeros(shape, device="cuda")
            self.muon_params.append(p)
            self.kinds.append(kind)
        self.sinkhorn_params = [param(s) for s in SINKHORN]
        self.inner_adam_params = [param(s) for s in INNER_ADAM]
        self.outer_adam_params = [param(s) for s in OUTER_ADAM]
        for p in self.sinkhorn_params + self.inner_adam_params + self.outer_adam_params:
            p.main_grad = torch.zeros(p.shape, device="cuda")
        self.config = OptimizerConfig(clip_grad=1.0, bf16=bf16, lr=1e-3)
        half = len(self.muon_params) // 2
        muon = eo_mod.TensorParallelMuon(
            [
                {"params": self.muon_params[:half], "lr": 3e-3},
                {"params": self.muon_params[half:], "lr": 2e-4, "weight_decay": 0.05},
            ],
            lr=2e-4,
            momentum=0.95,
            nesterov=True,
            weight_decay=0.1,
            use_decoupled_weight_decay=True,
            split_qkv=True,
            split_qkv_per_head=True,
            is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
            fp32_matmul_prec="medium",
            coefficient_type="deepseekv4",
            num_ns_steps=10,
            scale_mode="rms",
            extra_scale_factor=0.18,
            use_syrk=use_syrk,
        )
        sinkhorn = eo_mod.Sinkhorn(self.sinkhorn_params, lr=2e-4, momentum=0.95)
        inner_adam = torch.optim.AdamW(self.inner_adam_params, lr=1e-3, weight_decay=0.1)
        outer_adam = torch.optim.AdamW(self.outer_adam_params, lr=1e-3, weight_decay=0.1)

        def wrap(optimizer):
            if bf16:
                return Float16OptimizerWithFloat16Params(
                    optimizer, self.config, None, lambda o: None
                )
            return FP32Optimizer(optimizer, self.config, lambda o: None)

        self.muon, self.sinkhorn = muon, sinkhorn
        self.adams = [inner_adam, outer_adam]
        self.inner = ChainedOptimizer([wrap(muon), wrap(sinkhorn), wrap(inner_adam)])
        self.chain = ChainedOptimizer([self.inner, wrap(outer_adam)])
        self.model_params = (
            self.muon_params
            + self.sinkhorn_params
            + self.inner_adam_params
            + self.outer_adam_params
        )

    def set_grads(self, step):
        gen = torch.Generator(device="cuda").manual_seed(100 + step)
        for p in self.model_params:
            if hasattr(p, "main_grad"):
                p.main_grad.copy_(_grad_values(p.shape, step, gen))

    def snapshot(self):
        """Bit-exact copies of every parameter, master and optimizer state tensor."""
        out = {}
        for i, p in enumerate(self.model_params):
            out[f"param{i}"] = p.detach().clone()
            main = getattr(p, "main_param", None)
            if main is not None:
                out[f"master{i}"] = main.detach().clone()
        for name, opt in (("muon", self.muon), ("sinkhorn", self.sinkhorn)):
            for gi, group in enumerate(opt.param_groups):
                for pi, p in enumerate(group["params"]):
                    for key, value in opt.state.get(p, {}).items():
                        if torch.is_tensor(value):
                            out[f"{name}{gi}.{pi}.{key}"] = value.clone()
        for ai, opt in enumerate(self.adams):
            for pi, p in enumerate(opt.param_groups[0]["params"]):
                for key, value in sorted(opt.state.get(p, {}).items()):
                    if torch.is_tensor(value):
                        out[f"adam{ai}.{pi}.{key}"] = value.clone()
        return out


def _trajectory(
    bf16,
    steps=4,
    reorder=False,
    fold=False,
    fused=True,
    sinkhorn=True,
    spy=None,
    use_syrk=False,
    shapes=None,
    **config,
):
    with _switches(reorder=reorder, fold=fold, fused=fused, sinkhorn=sinkhorn):
        model = _Model(bf16, use_syrk=use_syrk, shapes=shapes)
        for key, value in config.items():
            setattr(model.config, key, value)
        history = []
        for step in range(steps):
            model.set_grads(step)
            if spy is not None:
                spy.begin(model)
            ok, grad_norm, _ = model.chain.step()
            assert ok
            if spy is not None:
                spy.end(model)
            history.append((float(grad_norm), model.snapshot()))
        return history


def _compare(reference, got, label):
    for step, ((ref_norm, ref), (norm, snap)) in enumerate(zip(reference, got)):
        assert norm == ref_norm, f"{label} step {step}: grad norm {norm} != {ref_norm}"
        assert snap.keys() == ref.keys(), f"{label} step {step}: state keys"
        for key in ref:
            _assert_bitwise(snap[key], ref[key], f"{label} step {step} {key}")


class _MultiplySpy:
    """Counts, per Muon gradient and step, TE clip multiplies and folded momentum multiplies."""

    def __init__(self, monkeypatch):
        self.counts = None  # None outside begin() / end(): calls are not counted
        self.by_ptr = {}
        self.steps = []
        self.fused_order = []
        spy = self

        def applier(op, overflow, lists, *args):
            if op is clip_grads.multi_tensor_scale_tensor_impl and spy.counts is not None:
                for t in lists[0]:
                    key = spy.by_ptr.get(t.data_ptr())
                    if key is not None:
                        spy.counts[key][0] += 1
            return real_applier(op, overflow, lists, *args)

        real_applier = clip_grads.multi_tensor_applier
        monkeypatch.setattr(clip_grads, "multi_tensor_applier", applier)
        monkeypatch.setattr(muon_clip_fold, "multi_tensor_applier", applier)
        real_momentum = muon_fused.momentum_update

        def momentum(grad, momentum_buffer, beta, nesterov, grad_scale=None):
            key = spy.by_ptr.get(grad.data_ptr()) if spy.counts is not None else None
            if key is not None:
                spy.fused_order.append(key)
                if grad_scale is not None:
                    spy.counts[key][1] += 1
            return real_momentum(grad, momentum_buffer, beta, nesterov, grad_scale=grad_scale)

        monkeypatch.setattr(muon_fused, "momentum_update", momentum)

    def begin(self, model):
        self.by_ptr = {
            p.main_grad.data_ptr(): i
            for i, p in enumerate(model.muon_params)
            if hasattr(p, "main_grad")
        }
        self.counts = {i: [0, 0] for i in self.by_ptr.values()}
        self.fused_order = []

    def end(self, model):
        self.steps.append((self.counts, list(self.fused_order)))
        self.counts = None


@pytest.mark.parametrize("sinkhorn", [True, False], ids=["sinkhorn_fused", "sinkhorn_eo"])
@pytest.mark.parametrize("bf16", [False, True], ids=["fp32", "bf16"])
def test_chain_bit_identical(bf16, sinkhorn):
    """Every switch combination against the reference, four steps (clip active, clamped to 1,
    active, clamped), FP32 and Float16 wrappers, MCORE_SINKHORN_FUSED on and off."""
    reference = _trajectory(bf16, sinkhorn=sinkhorn)
    assert reference[0][0] > 1.0 > reference[1][0], "expected the clip active, then inactive"
    for reorder, fold in ((True, False), (False, True), (True, True)):
        got = _trajectory(bf16, reorder=reorder, fold=fold, sinkhorn=sinkhorn)
        _compare(reference, got, f"reorder={reorder} fold={fold}")


@pytest.mark.parametrize("by_shape", [False, True], ids=["syrk", "syrk-by-shape"])
def test_chain_bit_identical_syrk(by_shape, monkeypatch):
    """The same with SYRK Newton-Schulz steps (``--muon-use-syrk``) launched with the fixed GB300
    configurations (``MCORE_MUON_SYRK_FIXED_CONFIGS``: proxy shapes, nothing autotunes), with
    ``MCORE_MUON_SYRK_BY_SHAPE`` off (SYRK for every input) and on (cuBLAS for these)."""
    from megatron.core.optimizer import muon_syrk_configs
    from megatron.core.optimizer.emerging_optimizers import _SYRK_MIN_EO_VERSION
    from megatron.core.utils import is_emerging_optimizers_min_version

    if not is_emerging_optimizers_min_version(_SYRK_MIN_EO_VERSION):
        pytest.skip("SYRK Newton-Schulz needs a newer emerging_optimizers")
    if muon_syrk_configs.TABLES.get(torch.cuda.get_device_capability()) is None:
        pytest.skip("no SYRK table for this GPU")
    from emerging_optimizers.triton_kernels import batched_syrk, syrk

    kernels = [syrk.syrk_kernel_bf16, batched_syrk.batched_syrk_kernel_bf16]
    runs = [vars(kernel).get("run") for kernel in kernels]

    def no_bench(self, *args, config, **meta):
        raise AssertionError(f"autotune timed {config} of {self.base_fn.__name__}")

    monkeypatch.setattr(type(kernels[0]), "_bench", no_bench)
    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_FIXED_CONFIGS", True)
    monkeypatch.setattr(muon_syrk_configs, "_installed", None)
    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_BY_SHAPE", by_shape)
    monkeypatch.setattr(muon_syrk_configs, "_cublas_shapes_by_device", {})
    # Expert fc2 (transposed), attention down projection, mHC projection, a per-head batch,
    # and a matrix with a transposed gradient (EO's step; its first SYRK step has the expert
    # fc2's tabled key (2304, 5120, TRANS)).
    shapes = [
        ((5120, 2304), "fused"),
        ((1280, 5120), "fused"),
        ((4 * 512, 1280), "qkv"),
        ((2304, 5120), "strided"),
        ((24, 20480), "fused"),
    ]
    try:
        reference = _trajectory(False, steps=3, use_syrk=True, shapes=shapes)
        got = _trajectory(False, steps=3, reorder=True, fold=True, use_syrk=True, shapes=shapes)
    finally:
        for kernel, run in zip(kernels, runs):
            if run is None:
                muon_syrk_configs.uninstall(kernel)
            else:
                vars(kernel)["run"] = run
    _compare(reference, got, f"syrk by_shape={by_shape} reorder+fold")


@pytest.mark.parametrize("reorder", [False, True])
def test_each_gradient_multiplied_once(reorder, monkeypatch):
    """With the fold, every Muon gradient is multiplied exactly once per step: the fused matrices
    in the momentum pass, the fallback matrices and the separate grad-norm group by TE; the
    matrix without a gradient never. Without the fold, all by TE in the clip."""
    spy = _MultiplySpy(monkeypatch)
    _trajectory(False, steps=2, reorder=reorder, fold=True, spy=spy)
    kinds = dict(enumerate(kind for _, kind in MUON))
    for counts, _ in spy.steps:
        for index, (te, folded) in counts.items():
            kind = kinds[index]
            assert te + folded == 1, (kind, te, folded)
            assert folded == (kind in ("fused", "qkv")), (kind, te, folded)
    spy.steps.clear()
    _trajectory(False, steps=1, reorder=reorder, fold=False, spy=spy)
    for counts, _ in spy.steps:
        assert all(te == 1 and folded == 0 for te, folded in counts.values()), counts


def test_standalone_optimizer():
    """MegatronOptimizer.clip_grad_norm: a Float16 Muon optimizer stepped on its own."""

    def run(fold):
        with _switches(fold=fold):
            gen = torch.Generator(device="cuda").manual_seed(7)
            params = [
                torch.nn.Parameter(torch.randn(s, device="cuda", generator=gen).bfloat16())
                for s in ((256, 192), (320, 128), (96, 64))
            ]
            params[2].is_qkv, params[2].qkv_split_shapes = True, [32, 32, 16, 16]
            for p in params:
                p.main_grad = torch.zeros(p.shape, device="cuda")
            muon = eo_mod.TensorParallelMuon(
                params,
                lr=2e-4,
                split_qkv=True,
                split_qkv_per_head=True,
                is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
                scale_mode="rms",
                extra_scale_factor=0.18,
                coefficient_type="deepseekv4",
                num_ns_steps=10,
            )
            config = OptimizerConfig(clip_grad=1.0, bf16=True)
            optimizer = Float16OptimizerWithFloat16Params(muon, config, None, lambda o: None)
            out = []
            for step in range(4):
                g = torch.Generator(device="cuda").manual_seed(step)
                for p in params:
                    p.main_grad.copy_(_grad_values(p.shape, step, g))
                ok, norm, _ = optimizer.step()
                assert ok
                out.append(
                    [p.detach().clone() for p in params]
                    + [p.main_param.detach().clone() for p in params]
                    + [muon.state[p.main_param]["momentum_buffer"].clone() for p in params]
                )
            return out

    for step, (ref, got) in enumerate(zip(run(False), run(True))):
        for i, (a, b) in enumerate(zip(got, ref)):
            _assert_bitwise(a, b, f"standalone step {step} tensor {i}")


@pytest.mark.parametrize(
    "case", ["log_num_zeros", "skip_threshold", "fused_off", "float_norm", "decoupled", "subclass"]
)
def test_fold_exclusions(case, monkeypatch):
    """Cases that keep today's clip: no coefficient is handed to the optimizer, TE multiplies
    every gradient in the clip, and the result is the reference's."""
    spy = _MultiplySpy(monkeypatch)
    if case in ("log_num_zeros", "skip_threshold", "fused_off"):
        config = {
            "log_num_zeros": dict(log_num_zeros_in_grad=True),
            "skip_threshold": dict(grad_norm_skip_threshold=1e30),
            "fused_off": {},
        }[case]
        fused = case != "fused_off"
        reference = _trajectory(False, steps=2, fused=fused, **config)
        got = _trajectory(False, steps=2, fold=True, fused=fused, spy=spy, **config)
        _compare(reference, got, case)
        for counts, _ in spy.steps:
            assert all(folded == 0 for _, folded in counts.values()), counts
            assert sum(te for te, _ in counts.values()) == len(counts), counts
        return
    # The wrapper itself, for one optimizer.
    with _switches(fold=True):
        p = torch.nn.Parameter(torch.randn(64, 48, device="cuda"))
        p.grad = torch.randn(64, 48, device="cuda") * 5
        cls = eo_mod.TensorParallelMuon
        if case == "subclass":

            class Subclass(eo_mod.TensorParallelMuon):
                pass

            cls = Subclass
        muon = cls([p], scale_mode="rms", extra_scale_factor=0.18)
        owner = FP32Optimizer(muon, OptimizerConfig(clip_grad=1.0), lambda o: None)
        expected = p.grad.clone()
        if case == "float_norm":
            norm = 25.0
            clip_grads.clip_grad_by_total_norm_fp32([SimpleNamespace(grad=expected)], 1.0, norm)
        else:
            norm = torch.tensor([25.0], device="cuda")
            _te_clip([expected], clip_grads.clip_coefficient(1.0, norm))
        if case == "decoupled":
            p.decoupled_grad = p.grad
            expected = p.grad.clone()
            _te_clip([expected], clip_grads.clip_coefficient(1.0, norm))
        muon_clip_fold.clip_grad_by_total_norm_fp32(
            owner, [p], 1.0, norm, use_decoupled_grad=case == "decoupled"
        )
        grad = p.decoupled_grad if case == "decoupled" else p.grad
        _assert_bitwise(grad, expected, f"{case}: clipped in place by TE")
        assert muon_clip_fold.take(muon, p) is None, case


def _pair(seed, shapes=((64, 48), (40, 72), (96, 64))):
    """A small TensorParallelMuon (one uneven per-head split: EO's step) and its FP32 owner."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    params = [torch.nn.Parameter(torch.randn(s, device="cuda", generator=gen)) for s in shapes]
    params[-1].is_qkv, params[-1].qkv_split_shapes = True, [32, 32, 16, 16]
    muon = eo_mod.TensorParallelMuon(
        params,
        split_qkv=True,
        split_qkv_per_head=True,
        is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
        scale_mode="rms",
        extra_scale_factor=0.18,
    )
    return params, muon, FP32Optimizer(muon, OptimizerConfig(clip_grad=1.0), lambda o: None)


def _state(params, muon):
    return [p.detach().clone() for p in params] + [
        muon.state[p]["momentum_buffer"].clone() for p in params if p in muon.state
    ]


def test_fused_switch_off_after_clip():
    """A clip folded while the fused path was on, then a step with it off: the step multiplies
    the deferred gradients with TE first, since EO's step reads them from memory."""
    gen = torch.Generator(device="cuda").manual_seed(3)
    grads = [
        torch.randn(s, device="cuda", generator=gen) * 5 for s in ((64, 48), (40, 72), (96, 64))
    ]
    norm = torch.tensor([25.0], device="cuda")
    results = []
    for fold in (False, True):
        with _switches(fold=fold):
            params, muon, owner = _pair(4)
            for p, g in zip(params, grads):
                p.grad = g.clone()
            muon_clip_fold.clip_grad_by_total_norm_fp32(owner, params, 1.0, norm)
            pending = muon.__dict__.get(muon_clip_fold._PENDING, {})
            assert set(pending) == (set(params) if fold else set()), "fold not registered"
            muon_fused.MUON_FUSED_ELEMENTWISE = False
            muon.step()
            assert muon_clip_fold._PENDING not in muon.__dict__
            results.append(_state(params, muon))
    for i, (a, b) in enumerate(zip(results[1], results[0])):
        _assert_bitwise(a, b, f"tensor {i}")


def test_pending_does_not_carry_over():
    """A new clip replaces the pending coefficients (a clip whose step was skipped leaves none
    behind), a coefficient the step did not take (no gradient at the step) is dropped, and a
    later step with fresh gradients and no clip applies none. Against today's clip."""
    gen = torch.Generator(device="cuda").manual_seed(5)
    shapes = ((64, 48), (40, 72), (96, 64))
    grads = [torch.randn(s, device="cuda", generator=gen) * 5 for s in shapes]
    fresh = [torch.randn(s, device="cuda", generator=gen) for s in shapes]
    norm = torch.tensor([9.0], device="cuda")
    results = []
    for fold in (False, True):
        with _switches(fold=fold):
            params, muon, owner = _pair(6)
            for p, g in zip(params, grads):
                p.grad = g.clone()
            if fold:  # A clip whose step never ran (skipped): replaced by the next one.
                muon_clip_fold.clip_grad_by_total_norm_fp32(owner, params[1:], 1.0, norm)
                assert set(muon.__dict__[muon_clip_fold._PENDING]) == set(params[1:])
            muon_clip_fold.clip_grad_by_total_norm_fp32(owner, params, 1.0, norm)
            if fold:
                assert set(muon.__dict__[muon_clip_fold._PENDING]) == set(params)
            params[0].grad = None  # no gradient at the step: its coefficient is dropped
            muon.step()
            assert muon_clip_fold._PENDING not in muon.__dict__
            for p, g in zip(params, fresh):
                p.grad = g.clone()
            muon.step()  # fresh gradients, no clip: nothing deferred may apply
            results.append(_state(params, muon))
    for i, (a, b) in enumerate(zip(results[1], results[0])):
        _assert_bitwise(a, b, f"tensor {i}")


def _orders(reorder, monkeypatch, pg_collection=None):
    """Update order of a step: (parameter shape, "fused" or "eo") per matrix."""
    order = []
    original = muon_fused.newton_schulz_rms_update

    def spy(param, x, **kwargs):
        order.append((tuple(param.shape), "fused"))
        return original(param, x, **kwargs)

    eo_step = eo_mod.OrthogonalizedOptimizer.step

    def reference_step(self, closure=None):
        order.extend((tuple(p.shape), "eo") for g in self.param_groups for p in g["params"])
        return eo_step(self, closure)

    monkeypatch.setattr(muon_fused, "newton_schulz_rms_update", spy)
    monkeypatch.setattr(eo_mod.OrthogonalizedOptimizer, "step", reference_step)
    with _switches(reorder=reorder):
        gen = torch.Generator(device="cuda").manual_seed(5)
        specs = [(24, 512), (512, 384), (96, 64), (4 * 64, 80), (256, 192), (48, 256)]
        params = [torch.nn.Parameter(torch.randn(s, device="cuda", generator=gen)) for s in specs]
        params[2].is_qkv, params[2].qkv_split_shapes = True, [32, 32, 16, 16]  # EO's step
        params[3].is_qkv, params[3].qkv_split_shapes = True, [64] * 4
        for p in params:
            p.grad = torch.randn(p.shape, device="cuda", generator=gen)
        muon = eo_mod.TensorParallelMuon(
            [{"params": params[:3]}, {"params": params[3:], "lr": 1e-3}],
            split_qkv=True,
            split_qkv_per_head=True,
            is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
            scale_mode="rms",
            extra_scale_factor=0.18,
            pg_collection=pg_collection,
        )
        muon.step()
        return order, muon, params


def test_reorder_order(monkeypatch):
    """The ``spread`` order of the estimated GPU times across the groups, the fallback matrix
    included; the order is cached and recomputed when the parameters change."""
    order, muon, params = _orders(False, monkeypatch)
    kinds = ["fused", "fused", "eo", "fused", "fused", "fused"]
    assert order == [(tuple(p.shape), kind) for p, kind in zip(params, kinds)]
    order, muon, params = _orders(True, monkeypatch)
    costs = [muon_step_order.estimated_gpu_us(muon, p) for p in params]
    expected = muon_step_order.spread(costs)
    assert order == [(tuple(params[i].shape), kinds[i]) for i in expected], order
    # The heaviest matrix first, then the cheap ones behind it (the groups mixed).
    assert order[:3] == [((512, 384), "fused"), ((96, 64), "eo"), ((24, 512), "fused")], order
    cached = muon.__dict__[muon_step_order._CACHE]
    with _switches(reorder=True):
        muon.step()
    assert muon.__dict__[muon_step_order._CACHE] is cached, "order recomputed for the same params"
    muon.param_groups[1]["params"] = muon.param_groups[1]["params"][::-1]
    with _switches(reorder=True):
        muon.step()
    assert muon.__dict__[muon_step_order._CACHE] is not cached, "stale order kept"


def test_spread():
    """``spread``: a permutation with the heaviest item first and cheap items right behind it,
    whose running sum stays within one item of the straight line to the total (behind the line
    the remaining items average more than the line's slope, ahead of it less), on a 16-GPU rank's
    mix of Muon matrices (estimated ms: Engram wkv, attention output and group projections,
    expert fc1, per-head q_up, expert fc2, kv, q_down, router and mHC projections)."""
    assert muon_step_order.spread([]) == []
    assert muon_step_order.spread([3.0]) == [0]
    assert muon_step_order.spread([1.0, 1.0, 1.0]) == [0, 1, 2]
    costs = (
        [0.01] * 10
        + [0.3] * 6
        + [1.0] * 122
        + [1.4] * 3
        + [3.6] * 122
        + [4.3] * 2
        + [6.8] * 3
        + [25.0]
    )
    order = muon_step_order.spread(costs)
    assert sorted(order) == list(range(len(costs)))
    assert costs[order[0]] == max(costs)
    assert all(costs[i] == 0.01 for i in order[1:10]), "cheap matrices behind the heaviest"
    total, running, worst = sum(costs), 0.0, 0.0
    for position, index in enumerate(order):
        running += costs[index]
        worst = max(worst, abs(running - total * (position + 1) / len(costs)))
    assert worst <= max(costs) + 1e-9, worst
    # After the start, fc1 (3.6) and fc2 (1.0) matrices alternate: no long run of either.
    kinds = [costs[i] for i in order[20:-20]]
    runs = [len(list(group)) for _, group in __import__("itertools").groupby(kinds)]
    assert max(runs) <= 3, runs


def test_reorder_keeps_order_with_tp(monkeypatch):
    """With a TP or GTP group of more than one rank the order stays (collectives must line up)."""

    class _Group:
        def __init__(self, size):
            self._size = size

        def size(self):
            return self._size

    for name in ("tp", "expt_tp", "gtp_remat", "expt_gtp_remat"):
        pg = SimpleNamespace(**{name: _Group(2)})
        assert not muon_step_order._reorder_supported(SimpleNamespace(pg_collection=pg)), name
    assert muon_step_order._reorder_supported(
        SimpleNamespace(pg_collection=SimpleNamespace(tp=_Group(1)))
    )
    assert muon_step_order._reorder_supported(SimpleNamespace(pg_collection=None))
    with _switches(reorder=True):
        groups = [{"params": [torch.nn.Parameter(torch.randn(8, 8, device="cuda"))]}]
        fake = SimpleNamespace(
            pg_collection=SimpleNamespace(tp=_Group(2)),
            param_groups=groups,
            _init_group=lambda g: None,
        )
        assert [p for _, p in muon_step_order.step_order(fake)] == groups[0]["params"]


def test_estimated_gpu_us_ranks_proxy_shapes():
    """The estimate orders the proxy's matrix kinds as their GPU times on GB300 do."""
    muon = SimpleNamespace(
        split_qkv=True,
        split_qkv_per_head=True,
        is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
        qkv_split_shapes=None,
        num_ns_steps=10,
    )

    def cost(shape, split=None):
        p = torch.empty(shape, device="meta")
        if split:
            p.is_qkv, p.qkv_split_shapes = True, split
        return muon_step_order.estimated_gpu_us(muon, p)

    wkv, linear_proj, o_group = cost((25600, 6144)), cost((5120, 8192)), cost((8192, 4096))
    fc1, fc2, q_up = cost((4608, 5120)), cost((5120, 2304)), cost((32768, 1280), [512] * 64)
    q_down, router, mhc = cost((1280, 5120)), cost((48, 5120)), cost((24, 20480))
    assert wkv > linear_proj > o_group > fc1 > q_up > fc2 > q_down > max(router, mhc)
    assert 3000 < fc1 < 5000 and 700 < fc2 < 1300


def test_cuda_graph_capture():
    """The folded clip and the reordered fused step synchronize nothing with the host: they
    capture in a CUDA graph, and replays reproduce eager steps bit for bit."""
    shapes = [(256, 192), (320, 128), (96, 64)]
    gen = torch.Generator(device="cuda").manual_seed(11)
    grads = [torch.randn(s, device="cuda", generator=gen) * 4 for s in shapes]

    def make():
        g = torch.Generator(device="cuda").manual_seed(12)
        params = [torch.nn.Parameter(torch.randn(s, device="cuda", generator=g)) for s in shapes]
        params[2].is_qkv, params[2].qkv_split_shapes = True, [32, 32, 16, 16]
        muon = eo_mod.TensorParallelMuon(
            params,
            split_qkv=True,
            split_qkv_per_head=True,
            is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
            scale_mode="rms",
            extra_scale_factor=0.18,
        )
        owner = FP32Optimizer(muon, OptimizerConfig(clip_grad=1.0), lambda o: None)
        return params, muon, owner

    norm = torch.tensor([7.0], device="cuda")

    def step(params, muon, owner):
        for p, g in zip(params, grads):
            p.grad.copy_(g)
        muon_clip_fold.clip_grad_by_total_norm_fp32(owner, params, 1.0, norm)
        muon.step()

    with _switches(reorder=True, fold=False):
        ref_params, ref_muon, ref_owner = make()
        for p, g in zip(ref_params, grads):
            p.grad = g.clone()
        for _ in range(3):
            step(ref_params, ref_muon, ref_owner)
    with _switches(reorder=True, fold=True):
        params, muon, owner = make()
        for p, g in zip(params, grads):
            p.grad = g.clone()
        step(params, muon, owner)  # compiles, creates the momentum buffers
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            step(params, muon, owner)
        torch.cuda.current_stream().wait_stream(stream)
        for _ in range(2):
            graph.replay()
        torch.cuda.synchronize()
    for i, (got, expected) in enumerate(zip(params, ref_params)):
        _assert_bitwise(got.detach(), expected.detach(), f"graph replay param {i}")
        _assert_bitwise(
            muon.state[got]["momentum_buffer"],
            ref_muon.state[expected]["momentum_buffer"],
            f"momentum {i}",
        )
