# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fixed SYRK launch configurations (``MCORE_MUON_SYRK_FIXED_CONFIGS``).

* ``test_table_entries_are_candidates``: every GB300 table entry is one of Emerging-Optimizers'
  candidates and survives the kernel's pruning for its key (so the autotune could pick it), and
  the table covers every SYRK key of the DeepSeek-V4.1 proxy's Muon matrices;
* ``test_fixed_matches_autotuned``: a tabled key launches its configuration without timing, bit
  for bit like the autotuned kernel that picked the same configuration (2-D and batched kernels,
  X X^T and A A^T, transposed input);
* ``test_candidates_give_the_same_bits``: on GB300, other candidates of proxy keys give the bits
  of the configuration the table fixes, so the switch is bit-identical to the autotune of a
  ``--muon-use-syrk`` run whichever candidate that autotune picks;
* ``test_untabled_key_autotunes`` / ``test_unmatched_entry_keeps_autotune``: other keys, and
  entries that match no candidate, keep the autotune;
* ``test_maybe_install``: the switch, the device table, installing once;
* ``test_muon_steps_match_autotune``: TensorParallelMuon steps with SYRK, with the fused
  elementwise path (``MCORE_MUON_FUSED_ELEMENTWISE``) on and off, are bit-identical with fixed
  configurations and with an autotune that picks the same configurations; the fixed run times
  nothing.

Per-shape SYRK use (``MCORE_MUON_SYRK_BY_SHAPE``):

* ``test_use_syrk_for``: listed inputs in either orientation, batches by their batch size, the
  switch off, CPU tensors, listed inputs kept on SYRK (``KEEP_SYRK_SHAPES``);
* ``test_cublas_shapes_partition_proxy``: on GB300, the listed inputs and the four that keep SYRK
  are exactly the proxy's Newton-Schulz inputs, and the listed inputs kept on SYRK are the three
  with N <= 48;
* ``test_by_shape_steps``: with the switch, TensorParallelMuon (fused elementwise path on and off)
  steps a listed input bit for bit like ``use_syrk=False``, and an unlisted input and a listed one
  kept on SYRK like ``use_syrk=True``; only the latter two launch SYRK steps;
* ``test_routed_inputs_match_syrk_steps``: on GB300, the inputs that the switch routes to the
  cuBLAS steps step bit for bit like the SYRK steps of ``--muon-use-syrk`` alone (this depends on
  cuBLAS's kernel choice: re-run after a cuBLAS upgrade).
"""

import pytest
import torch

from megatron.core.optimizer import emerging_optimizers as eo_mod
from megatron.core.optimizer import muon_fused, muon_syrk_configs

try:
    from emerging_optimizers.triton_kernels import batched_syrk, syrk

    # Emerging-Optimizers keeps one candidate when absl.testing is loaded: nothing to tune.
    HAVE_SYRK = bool(syrk.HAS_TRITON_340) and len(syrk.syrk_kernel_bf16.configs) > 1
except ImportError:
    HAVE_SYRK = False

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.skipif(not HAVE_SYRK, reason="needs Emerging-Optimizers' SYRK kernels"),
    pytest.mark.skipif(
        not eo_mod.HAVE_EMERGING_OPTIMIZERS, reason="emerging_optimizers is not installed"
    ),
]

# Every SYRK autotune key (kernel, N, K, TRANS) of the proxy's Muon matrices on its 16 ranks.
PROXY_KEYS = {
    "syrk_kernel_bf16": [
        (24, 24, False),
        (24, 20480, False),
        (32, 32, False),
        (32, 5120, False),
        (48, 48, False),
        (48, 5120, False),
        (512, 512, False),
        (512, 5120, False),
        (1280, 1280, False),
        (1280, 5120, False),
        (2304, 2304, False),
        (2304, 5120, False),
        (2304, 5120, True),
        (4096, 4096, False),
        (4096, 8192, False),
        (4096, 8192, True),
        (4608, 4608, False),
        (4608, 5120, False),
        (5120, 5120, False),
        (5120, 8192, False),
        (6144, 6144, False),
        (6144, 25600, False),
        (6144, 25600, True),
    ],
    "batched_syrk_kernel_bf16": [
        (128, 128, False),
        (128, 512, False),
        (128, 1280, False),
        (512, 512, False),
        (512, 1280, False),
        (512, 5120, False),
    ],
}
# The deepseekv4 coefficients of the A A^T call (alpha c, beta b).
ALPHA, BETA = 2.0315, -4.7750


def _kernels():
    return {
        "syrk_kernel_bf16": syrk.syrk_kernel_bf16,
        "batched_syrk_kernel_bf16": batched_syrk.batched_syrk_kernel_bf16,
    }


def _prune(name, configs, n, k):
    if name == "syrk_kernel_bf16":
        return syrk.prune_invalid_configs(configs, {"N": n, "K": k})
    return batched_syrk.prune_invalid_batched_configs(configs, {"N": n, "K": k})


def _spec(config):
    return dict(config.kwargs), config.num_warps, config.num_stages


@pytest.fixture(autouse=True)
def _restore_kernels(monkeypatch):
    """Each test starts and ends with the kernels' own run, candidates and tuning cache."""
    kernels = _kernels()
    saved = {name: (kernel.configs, dict(kernel.cache)) for name, kernel in kernels.items()}
    for kernel in kernels.values():
        muon_syrk_configs.uninstall(kernel)
    monkeypatch.setattr(muon_syrk_configs, "_installed", None)
    yield
    for name, kernel in kernels.items():
        muon_syrk_configs.uninstall(kernel)
        kernel.configs = saved[name][0]
        kernel.cache.clear()
        kernel.cache.update(saved[name][1])


def _bitwise(actual, expected, what):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, what
    bits = lambda t: t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)
    differ = bits(actual) != bits(expected)
    assert not differ.any(), f"{what}: {int(differ.sum())}/{actual.numel()} elements differ"


def test_table_entries_are_candidates():
    table = muon_syrk_configs.TABLES[(10, 3)]
    kernels = _kernels()
    for name, keys in PROXY_KEYS.items():
        assert sorted(table[name]) == sorted(keys), f"{name}: table keys != proxy keys"
    for name, entries in table.items():
        kernel = kernels[name]
        for (n, k, trans), spec in entries.items():
            config = muon_syrk_configs._match(kernel.configs, spec)
            assert config is not None, f"{name} {(n, k, trans)}: {spec} is not a candidate"
            pruned = _prune(name, kernel.configs, n, k)
            assert any(c is config for c in pruned), f"{name} {(n, k, trans)}: {spec} is pruned"


def _case(name, batch, n, k, trans, aat):
    gen = torch.Generator(device="cuda").manual_seed(n * 31 + k)
    shape = (n, k) if name == "syrk_kernel_bf16" else (batch, n, k)
    x = torch.randn(shape, device="cuda", generator=gen).div_(k**0.5).to(torch.bfloat16)
    if trans:
        x = x.mT.contiguous().mT  # a transposed view, like the first Newton-Schulz step's input
    if name == "syrk_kernel_bf16":
        fn = syrk.tsyrk_ex
    else:
        fn = batched_syrk.batched_tsyrk_ex
    if aat:
        a = (x @ x.mT).contiguous()
        return (n, n, False), lambda: fn(a, a, alpha=ALPHA, beta=BETA)
    return (n, k, trans), lambda: fn(x)


CASES = [
    ("syrk_kernel_bf16", 1, 256, 512, False, False),
    ("syrk_kernel_bf16", 1, 256, 512, True, False),
    ("syrk_kernel_bf16", 1, 192, 384, False, True),
    ("batched_syrk_kernel_bf16", 4, 128, 256, False, False),
    ("batched_syrk_kernel_bf16", 3, 128, 256, False, True),
]


@pytest.mark.parametrize(
    "case", CASES, ids=lambda c: f"{c[0]}-B{c[1]}-N{c[2]}-K{c[3]}-T{c[4]}-aat{c[5]}"
)
def test_fixed_matches_autotuned(case, monkeypatch):
    name, batch, n, k, trans, aat = case
    kernel = _kernels()[name]
    key, call = _case(name, batch, n, k, trans, aat)
    # Today's autotune, timed for real among three of the key's candidates.
    candidates = _prune(name, kernel.configs, key[0], key[1])
    subset = [candidates[0], candidates[len(candidates) // 2], candidates[-1]]
    kernel.configs = subset
    kernel.cache.clear()
    autotuned = call()
    chosen = kernel.best_config
    assert any(chosen is c for c in subset)
    # The same configuration from the table: launched without timing.
    assert muon_syrk_configs.install(kernel, {key: _spec(chosen)}) == 1
    kernel.cache.clear()

    def _bench(self, *args, config, **meta):
        raise AssertionError("a tabled key was timed")

    monkeypatch.setattr(type(kernel), "_bench", _bench)
    fixed = call()
    assert kernel.best_config is chosen
    assert kernel.configs is subset, "the candidate list was not restored"
    assert not kernel.cache, "a tabled key went through the tuning cache"
    _bitwise(fixed, autotuned, f"{name} {key}")


# Proxy keys for test_candidates_give_the_same_bits: the 2-D kernel's X X^T with N = 24 (the mHC
# projection: rows and K tiles padded), its A A^T (alpha and beta epilogue) and a transposed input,
# and the batched kernel's X X^T and A A^T.
INVARIANCE_CASES = [
    ("syrk_kernel_bf16", 1, 24, 20480, False, False),
    ("syrk_kernel_bf16", 1, 48, 5120, False, True),
    ("syrk_kernel_bf16", 1, 2304, 5120, True, False),
    ("batched_syrk_kernel_bf16", 4, 512, 1280, False, False),
    ("batched_syrk_kernel_bf16", 4, 128, 1280, False, True),
]


@pytest.mark.parametrize(
    "case", INVARIANCE_CASES, ids=lambda c: f"{c[0]}-B{c[1]}-N{c[2]}-K{c[3]}-T{c[4]}-aat{c[5]}"
)
def test_candidates_give_the_same_bits(case):
    """A ``--muon-use-syrk`` run without the switch autotunes every key and may launch any pruned
    candidate (ranks of one run picked different ones). The fixed configuration gives the same bits
    as the others: each output element is one FP32 accumulator over K in one order whatever the
    tile (no split-K), with the same epilogue."""
    capability = torch.cuda.get_device_capability()
    if capability not in muon_syrk_configs.TABLES:
        pytest.skip("no SYRK table for this GPU")
    name, batch, n, k, trans, aat = case
    kernel = _kernels()[name]
    key, call = _case(name, batch, n, k, trans, aat)
    candidates = _prune(name, kernel.configs, key[0], key[1])
    fixed = muon_syrk_configs._match(candidates, muon_syrk_configs.TABLES[capability][name][key])
    assert fixed is not None, f"{name} {key}: the table's configuration is pruned"
    others = [c for c in candidates[:: max(1, len(candidates) // 6)] if c is not fixed]
    assert others, f"{name} {key}: no other candidate"
    outputs = []
    for config in [fixed] + others:
        # One candidate: launched without pruning or timing.
        kernel.configs = [config]
        kernel.cache.clear()
        outputs.append((config, call()))
    for config, output in outputs[1:]:
        _bitwise(output, outputs[0][1], f"{name} {key}: {_spec(config)} vs {_spec(fixed)}")


def test_untabled_key_autotunes(monkeypatch):
    kernel = syrk.syrk_kernel_bf16
    key, call = _case("syrk_kernel_bf16", 1, 128, 256, False, False)
    candidates = _prune("syrk_kernel_bf16", kernel.configs, 128, 256)
    kernel.configs = candidates[:2]
    kernel.cache.clear()
    other = (128, 512, False)
    assert muon_syrk_configs.install(kernel, {other: _spec(candidates[0])}) == 1
    timed = []
    original = type(kernel)._bench

    def _bench(self, *args, config, **meta):
        timed.append(config)
        return original(self, *args, config=config, **meta)

    monkeypatch.setattr(type(kernel), "_bench", _bench)
    call()
    assert len(timed) == 2, "an untabled key must keep the autotune"


def test_unmatched_entry_keeps_autotune(monkeypatch):
    kernel = syrk.syrk_kernel_bf16
    key, call = _case("syrk_kernel_bf16", 1, 128, 256, False, False)
    bogus = ({"TILE_M": 48, "TILE_N": 48, "TILE_K": 48, "GROUP_SIZE_M": 3}, 4, 2)
    assert muon_syrk_configs.install(kernel, {key: bogus}) == 0
    candidates = _prune("syrk_kernel_bf16", kernel.configs, 128, 256)
    kernel.configs = candidates[:2]
    kernel.cache.clear()
    timed = []
    original = type(kernel)._bench

    def _bench(self, *args, config, **meta):
        timed.append(config)
        return original(self, *args, config=config, **meta)

    monkeypatch.setattr(type(kernel), "_bench", _bench)
    call()
    assert len(timed) == 2


def test_maybe_install(monkeypatch):
    kernels = _kernels()
    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_FIXED_CONFIGS", False)
    assert muon_syrk_configs.maybe_install() == 0
    assert all("run" not in vars(kernel) for kernel in kernels.values())
    table = muon_syrk_configs.TABLES.get(torch.cuda.get_device_capability())
    if table is None:
        pytest.skip("no SYRK table for this GPU")
    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_FIXED_CONFIGS", True)
    expected = sum(len(entries) for entries in table.values())
    assert muon_syrk_configs.maybe_install() == expected
    runs = {name: vars(kernel)["run"] for name, kernel in kernels.items()}
    assert all(isinstance(run, muon_syrk_configs._FixedConfigRun) for run in runs.values())
    assert muon_syrk_configs.maybe_install() == expected
    assert all(vars(kernel)["run"] is runs[name] for name, kernel in kernels.items())


# Proxy matrices whose Newton-Schulz uses tabled keys: the expert fc2 (transposed: N=2304 with a
# TRANS first step), the attention down projection, the mHC projection, and a batch of per-head
# query matrices (the batched kernel; its tuning key does not include the batch size).
STEP_SHAPES = [(5120, 2304), (1280, 5120), (24, 20480), (4, 512, 1280)]


def _muon_steps(shapes, fused, grads, use_syrk=True):
    with torch.no_grad():
        gen = torch.Generator(device="cuda").manual_seed(7)
        params = [torch.nn.Parameter(torch.randn(s, device="cuda", generator=gen)) for s in shapes]
    saved = muon_fused.MUON_FUSED_ELEMENTWISE
    muon_fused.MUON_FUSED_ELEMENTWISE = fused
    try:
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
            use_syrk=use_syrk,
        )
        for step_grads in grads:
            for param, grad in zip(params, step_grads):
                param.grad = grad.clone()
            optimizer.step()
    finally:
        muon_fused.MUON_FUSED_ELEMENTWISE = saved
    return [(p.detach().clone(), optimizer.state[p]["momentum_buffer"].clone()) for p in params]


@pytest.mark.parametrize("fused", [False, True], ids=["eo-step", "fused-elementwise"])
def test_muon_steps_match_autotune(fused, monkeypatch):
    capability = torch.cuda.get_device_capability()
    table = muon_syrk_configs.TABLES.get(capability)
    if table is None:
        pytest.skip("no SYRK table for this GPU")
    kernels = _kernels()
    gen = torch.Generator(device="cuda").manual_seed(11)
    grads = [[torch.randn(s, device="cuda", generator=gen) for s in STEP_SHAPES] for _ in range(2)]
    autotuner_class = type(syrk.syrk_kernel_bf16)

    # Fixed configurations (the switch, installed by TensorParallelMuon.__init__); nothing timed.
    def _no_bench(self, *args, config, **meta):
        raise AssertionError(f"autotune timed {config} of {self.base_fn.__name__}")

    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_FIXED_CONFIGS", True)
    monkeypatch.setattr(autotuner_class, "_bench", _no_bench)
    for kernel in kernels.values():
        kernel.cache.clear()
    fixed = _muon_steps(STEP_SHAPES, fused, grads)
    assert all(
        isinstance(vars(kernel).get("run"), muon_syrk_configs._FixedConfigRun)
        for kernel in kernels.values()
    )

    # Today's autotune (switch off), with timings that make the table's configuration win.
    for kernel in kernels.values():
        muon_syrk_configs.uninstall(kernel)
        kernel.cache.clear()
    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_FIXED_CONFIGS", False)
    monkeypatch.setattr(muon_syrk_configs, "_installed", None)
    timed = []

    def _rigged_bench(self, *args, config, **meta):
        name = self.base_fn.__name__
        key = (self.nargs["N"], self.nargs["K"], bool(self.nargs["TRANS"]))
        winner = table[name][key]
        timed.append((name, key))
        return [0.0, 0.0, 0.0] if _spec(config) == winner else [1.0, 1.0, 1.0]

    monkeypatch.setattr(autotuner_class, "_bench", _rigged_bench)
    autotuned = _muon_steps(STEP_SHAPES, fused, grads)
    assert timed, "the reference run did not autotune"
    assert all("run" not in vars(kernel) for kernel in kernels.values())
    for index, ((fp, fm), (ap, am)) in enumerate(zip(fixed, autotuned)):
        _bitwise(fm, am, f"momentum {STEP_SHAPES[index]}")
        _bitwise(fp, ap, f"parameter {STEP_SHAPES[index]}")


# The proxy's Newton-Schulz inputs (N <= K; (B, N, K) for per-head batches) and those whose SYRK
# steps measured faster on GB300.
PROXY_NS_INPUTS = {
    (24, 20480),
    (32, 5120),
    (48, 5120),
    (512, 5120),
    (1280, 5120),
    (2304, 5120),
    (4096, 8192),
    (4608, 5120),
    (5120, 8192),
    (6144, 25600),
    (1, 128, 512),
    (32, 128, 1280),
    (1, 512, 5120),
    (64, 512, 1280),
}
SYRK_FASTER = {(4096, 8192), (4608, 5120), (5120, 8192), (6144, 25600)}


def test_use_syrk_for(monkeypatch):
    use = muon_syrk_configs.use_syrk_for

    def x(*shape):
        return torch.empty(shape, device="cuda")

    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_BY_SHAPE", False)
    monkeypatch.setattr(muon_syrk_configs, "_cublas_shapes_by_device", {})
    monkeypatch.setattr(muon_syrk_configs, "KEEP_SYRK_SHAPES", {})
    listed = frozenset({(2304, 5120), (64, 512, 1280)})
    monkeypatch.setattr(
        muon_syrk_configs, "CUBLAS_SHAPES", {torch.cuda.get_device_capability(): listed}
    )
    assert use(x(2304, 5120)) and use(x(64, 512, 1280))
    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_BY_SHAPE", True)
    assert not use(x(2304, 5120)) and not use(x(5120, 2304))
    assert not use(x(64, 512, 1280)) and not use(x(64, 1280, 512))
    assert use(x(4608, 5120))
    assert use(x(4, 512, 1280)), "another batch size is another input"
    assert use(x(1, 2304, 5120)), "a batch of one is not the matrix"
    assert use(torch.empty(2304, 5120)), "CPU tensors are never routed"
    monkeypatch.setattr(muon_syrk_configs, "_cublas_shapes_by_device", {})
    monkeypatch.setattr(
        muon_syrk_configs,
        "KEEP_SYRK_SHAPES",
        {torch.cuda.get_device_capability(): frozenset({(2304, 5120)})},
    )
    assert use(x(2304, 5120)) and use(x(5120, 2304)), "a kept input keeps SYRK"
    assert not use(x(64, 512, 1280)), "only the kept input"
    monkeypatch.setattr(muon_syrk_configs, "_cublas_shapes_by_device", {})
    monkeypatch.setattr(muon_syrk_configs, "CUBLAS_SHAPES", {})
    assert use(x(2304, 5120)), "a GPU without a list keeps SYRK"


def test_cublas_shapes_partition_proxy():
    listed = muon_syrk_configs.CUBLAS_SHAPES[(10, 3)]
    assert listed | SYRK_FASTER == PROXY_NS_INPUTS
    assert not listed & SYRK_FASTER
    # With --muon-use-syrk as the baseline, the switch stays bit-identical: the inputs whose
    # cuBLAS steps differ from the SYRK steps on GB300 (N <= 48) keep SYRK.
    assert muon_syrk_configs.KEEP_SYRK_SHAPES[(10, 3)] == {(24, 20480), (32, 5120), (48, 5120)}
    assert muon_syrk_configs.KEEP_SYRK_SHAPES[(10, 3)] <= listed


@pytest.mark.parametrize("fused", [False, True], ids=["eo-step", "fused-elementwise"])
def test_by_shape_steps(fused, monkeypatch):
    capability = torch.cuda.get_device_capability()
    if capability not in muon_syrk_configs.TABLES:
        pytest.skip("no SYRK table for this GPU (the SYRK input would autotune)")
    from emerging_optimizers.orthogonalized_optimizers import muon_utils

    # Expert fc2 (NS input [2304, 5120], listed), fc1 ([4608, 5120], not listed) and the router
    # ([48, 5120], listed but kept on SYRK).
    shapes = [(5120, 2304), (4608, 5120), (48, 5120)]
    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_FIXED_CONFIGS", True)
    monkeypatch.setattr(muon_syrk_configs, "_cublas_shapes_by_device", {})
    monkeypatch.setattr(
        muon_syrk_configs, "CUBLAS_SHAPES", {capability: frozenset({(2304, 5120), (48, 5120)})}
    )
    monkeypatch.setattr(
        muon_syrk_configs, "KEEP_SYRK_SHAPES", {capability: frozenset({(48, 5120)})}
    )
    gen = torch.Generator(device="cuda").manual_seed(3)
    grads = [[torch.randn(s, device="cuda", generator=gen) for s in shapes] for _ in range(2)]
    syrk_inputs = []
    original = muon_utils.newton_schulz_step_tsyrk

    def spy(X, *args, **kwargs):
        syrk_inputs.append(tuple(sorted(X.shape)))
        return original(X, *args, **kwargs)

    monkeypatch.setattr(muon_utils, "newton_schulz_step_tsyrk", spy)
    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_BY_SHAPE", True)
    by_shape = _muon_steps(shapes, fused, grads, use_syrk=True)
    assert set(syrk_inputs) == {(4608, 5120), (48, 5120)}, set(syrk_inputs)
    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_BY_SHAPE", False)
    cublas = _muon_steps(shapes, fused, grads, use_syrk=False)
    syrk_all = _muon_steps(shapes, fused, grads, use_syrk=True)
    for (bp, bm), (rp, rm), what in (
        (by_shape[0], cublas[0], "listed input vs cuBLAS steps"),
        (by_shape[1], syrk_all[1], "unlisted input vs SYRK steps"),
        (by_shape[2], syrk_all[2], "kept input vs SYRK steps"),
    ):
        _bitwise(bm, rm, f"momentum, {what}")
        _bitwise(bp, rp, f"parameter, {what}")


# The proxy orientation of each Newton-Schulz input that MCORE_MUON_SYRK_BY_SHAPE routes to the
# cuBLAS steps on GB300 (the listed inputs other than the kept ones).
ROUTED_PARAMETERS = {
    (512, 5120): (512, 5120),  # compressor wkv / wgate
    (1280, 5120): (1280, 5120),  # q_down_proj
    (2304, 5120): (5120, 2304),  # expert / shared fc2
    (1, 128, 512): (1, 128, 512),  # indexer wk
    (32, 128, 1280): (32, 128, 1280),  # indexer wq_b heads
    (1, 512, 5120): (1, 512, 5120),  # kv_proj
    (64, 512, 1280): (64, 512, 1280),  # q_up_proj heads
}


@pytest.mark.parametrize("fused", [False, True], ids=["eo-step", "fused-elementwise"])
def test_routed_inputs_match_syrk_steps(fused, monkeypatch):
    """With ``--muon-use-syrk`` as the baseline, the switch changes the step time only: on GB300,
    the cuBLAS steps of every routed input give the SYRK steps' bits (N >= 128: both accumulate K
    in one order without split-K). The bits depend on cuBLAS's kernel choice."""
    capability = torch.cuda.get_device_capability()
    if capability != (10, 3):
        pytest.skip("the routed inputs are listed for GB300")
    routed = (
        muon_syrk_configs.CUBLAS_SHAPES[capability] - muon_syrk_configs.KEEP_SYRK_SHAPES[capability]
    )
    assert set(ROUTED_PARAMETERS) == routed
    from emerging_optimizers.orthogonalized_optimizers import muon_utils

    shapes = list(ROUTED_PARAMETERS.values())
    gen = torch.Generator(device="cuda").manual_seed(5)
    grads = [[torch.randn(s, device="cuda", generator=gen) for s in shapes] for _ in range(2)]
    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_FIXED_CONFIGS", True)
    monkeypatch.setattr(muon_syrk_configs, "_cublas_shapes_by_device", {})
    syrk_inputs = []

    def spy(name):
        original = getattr(muon_utils, name)

        def step(X, *args, **kwargs):
            syrk_inputs.append(tuple(X.shape))
            return original(X, *args, **kwargs)

        return step

    for name in ("newton_schulz_step_tsyrk", "batched_newton_schulz_step_tsyrk"):
        monkeypatch.setattr(muon_utils, name, spy(name))
    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_BY_SHAPE", True)
    by_shape = _muon_steps(shapes, fused, grads, use_syrk=True)
    assert not syrk_inputs, f"routed inputs took SYRK steps: {set(syrk_inputs)}"
    monkeypatch.setattr(muon_syrk_configs, "MUON_SYRK_BY_SHAPE", False)
    syrk_steps = _muon_steps(shapes, fused, grads, use_syrk=True)
    assert syrk_inputs, "the reference took no SYRK steps"
    for shape, (bp, bm), (sp, sm) in zip(shapes, by_shape, syrk_steps):
        _bitwise(bm, sm, f"momentum {shape}")
        _bitwise(bp, sp, f"parameter {shape}")
