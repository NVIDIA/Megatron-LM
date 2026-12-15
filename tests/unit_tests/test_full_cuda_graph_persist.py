# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU-only tests for megatron.core.full_cuda_graph_persist: the recorder of library constructors,
memory by name, results and static inputs as flat tensor lists, and the fingerprint. No GPU."""

import json
import sys
import types

import pytest

from megatron.core import full_cuda_graph_persist as P


@pytest.fixture
def fake_backend(monkeypatch):
    """A module with a DeepEP-style get_buffer() that reuses its singleton when it fits."""
    mod = types.ModuleType("fake_a2a_backend")
    mod._buffer = None

    def get_buffer(group_size: int, hidden_bytes: int):
        if mod._buffer is None or mod._buffer[1] < hidden_bytes:
            mod._buffer = (group_size, hidden_bytes)
        return mod._buffer

    mod.get_buffer = get_buffer
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(P, "EAGER_INIT_TARGETS", ((mod.__name__, "get_buffer", "_buffer"),))
    return mod


def test_eager_init_recorder_records_only_creating_calls(fake_backend):
    rec = P.EagerInitRecorder()
    rec.install()
    try:
        fake_backend.get_buffer(8, 4096)  # creates
        for _ in range(5):  # every dispatch calls get_buffer; these reuse the buffer
            fake_backend.get_buffer(8, 4096)
        fake_backend.get_buffer(8, 8192)  # grows -> re-created
    finally:
        rec.uninstall()
    assert [c["kwargs"] for c in rec.calls] == [
        {"group_size": 8, "hidden_bytes": 4096},
        {"group_size": 8, "hidden_bytes": 8192},
    ]

    # Replaying the recipe goes through the unwrapped constructor and recreates the buffer.
    fake_backend._buffer = None
    assert P.apply_eager_init_recipe({"calls": rec.calls}) == 2
    assert fake_backend._buffer == (8, 8192)


def test_eager_init_recorder_records_buffer_regrowth(monkeypatch):
    """HybridEP-style: the constructor is called lazily once, and a later per-call config update
    re-allocates the buffers when it needs more; both are recorded and replayed in order."""
    mod = types.ModuleType("fake_hybrid_backend")
    mod._hybrid_ep_buffer = None

    class Runtime:
        def __init__(self, tokens):
            self.tokens = tokens
            self.reallocations = 0

        def update_buffer(self, tokens):
            if tokens <= self.tokens:
                return False
            self.tokens = tokens
            self.reallocations += 1
            return True

    class Buffer:
        def __init__(self, tokens):
            self.runtime = Runtime(tokens)

        def update_template_config(self, num_of_tokens_per_rank=None, **kwargs):
            self.runtime.update_buffer(num_of_tokens_per_rank * kwargs.get("factor", 1))
            return self.runtime.tokens

    def init_buffer(tokens: int):
        mod._hybrid_ep_buffer = Buffer(tokens)

    mod.Buffer, mod.init_buffer = Buffer, init_buffer
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(
        P, "EAGER_INIT_TARGETS", ((mod.__name__, "init_buffer", "_hybrid_ep_buffer"),)
    )
    monkeypatch.setattr(
        P,
        "EAGER_GROW_TARGETS",
        (
            (
                mod.__name__,
                "Buffer",
                "update_template_config",
                (mod.__name__, "_hybrid_ep_buffer"),
                "runtime",
                "update_buffer",
            ),
        ),
    )
    rec = P.EagerInitRecorder()
    rec.install()
    try:
        mod.init_buffer(64)
        assert (
            mod._hybrid_ep_buffer.update_template_config(num_of_tokens_per_rank=64, factor=2) == 128
        )
        for _ in range(3):  # every dispatch calls it; no growth -> nothing recorded
            mod._hybrid_ep_buffer.update_template_config(num_of_tokens_per_rank=64, factor=2)
        stray = Buffer(1)  # not the singleton: a re-allocation LOAD could not reproduce
        stray.update_template_config(num_of_tokens_per_rank=8)
    finally:
        rec.uninstall()
    assert [(c.get("function"), c.get("method")) for c in rec.calls] == [
        ("init_buffer", None),
        (None, "update_template_config"),
    ]
    assert rec.calls[1]["kwargs"] == {"num_of_tokens_per_rank": 64, "factor": 2}
    assert len(rec.errors) == 1 and "other than" in rec.errors[0]
    assert "update_template_config" in Buffer.__dict__ and not hasattr(
        Buffer.__dict__["update_template_config"], "__wrapped__"
    )

    mod._hybrid_ep_buffer = None
    assert P.apply_eager_init_recipe({"calls": rec.calls}) == 2
    assert mod._hybrid_ep_buffer.runtime.tokens == 128
    assert mod._hybrid_ep_buffer.runtime.reallocations == 1


def test_eager_init_recipe_names_only_library_constructors(fake_backend):
    call = {"module": "os", "function": "system", "kwargs": {"command": "true"}}
    assert P.eager_init_recipe_problems({"calls": [call]})
    with pytest.raises(P.PersistError):
        P.apply_eager_init_recipe({"calls": [call]})


def test_eager_init_args_name_process_groups(tmp_path):
    """A library constructor's process group is recorded by its name in torch's registry, and
    restored as the very same group. Two groups of the same ranks have names of their own: each
    has its own communicator."""
    import torch.distributed as dist

    created = not dist.is_initialized()
    if created:
        dist.init_process_group(
            "gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1
        )
    try:
        ranks = list(range(dist.get_world_size()))
        first, second = dist.new_group(ranks, backend="gloo"), dist.new_group(ranks, backend="gloo")
        recorded = [P._jsonable_arg(g) for g in (first, second)]
        assert recorded[0] != recorded[1]
        assert all(P._recorded_arg(r) for r in recorded)
        assert [P._restore_arg(r) for r in recorded] == [first, second]
        assert not P._recorded_arg({"__group__": 1})  # an archive names a group, nothing else
        assert not P._recorded_arg({"__group__": "destroy_model_parallel"})  # not a group
        with pytest.raises(P.PersistError):
            P._restore_arg({"__group__": "no such group"})
    finally:
        if created:
            dist.destroy_process_group()


class _Optimizer:
    def __init__(self, torch):
        self.state = {"exp_avg": torch.zeros(1024)}

    def scale_loss(self, loss):
        return loss


class _Scaler:
    scale = None  # a class attribute tensor, like MoEAuxLossAutoScaler.main_loss_backward_scale


def _named_model(torch):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)
            self.register_buffer("rope", torch.arange(8.0))
            self.cache = torch.zeros(3)  # a plain tensor attribute

    model = torch.nn.Sequential(Block(), Block())
    for p in model.parameters():
        p.main_grad = torch.zeros_like(p)  # what DDP attaches
    optimizer = _Optimizer(torch)
    model.grad_scale_func = optimizer.scale_loss  # reached through a bound method
    _Scaler.scale = torch.ones(1)
    return model, {"model": model, "_Scaler": _Scaler}


def test_named_tensor_storages_names_memory_deterministically(monkeypatch):
    import torch

    # The walk follows plain objects of known packages only (megatron, torch.optim, ...).
    monkeypatch.setattr(
        P, "_NAMED_WALK_PACKAGES", P._NAMED_WALK_PACKAGES + (_Optimizer.__module__,)
    )
    names = []
    for _ in range(2):
        model, roots = _named_model(torch)
        storages = P.named_tensor_storages(roots, device_only=False)
        by_name = {name: ptr for ptr, (name, _) in storages.items()}
        assert by_name["model.0.linear._parameters[weight]"] == model[0].linear.weight.data_ptr()
        assert by_name["model.0._buffers[rope]"] == model[0].rope.data_ptr()
        assert by_name["model.1.cache"] == model[1].cache.data_ptr()
        assert "model.0.linear._parameters[weight].main_grad" in by_name
        assert by_name["model.grad_scale_func.__self__.state[exp_avg]"] == (
            model.grad_scale_func.__self__.state["exp_avg"].data_ptr()
        )
        assert by_name["_Scaler.scale"] == _Scaler.scale.data_ptr()
        names.append(sorted(by_name))
    assert names[0] == names[1]  # same names in a second, identically built process


def test_named_tensor_storages_view_keeps_first_name():
    import torch

    flat = torch.zeros(16)
    roots = {"buffer": flat, "views": [flat[:8], flat[8:]]}
    storages = P.named_tensor_storages(roots, device_only=False)
    assert storages == {flat.data_ptr(): ("buffer", 64)}


def test_named_tensor_storages_keep_holds_the_memory():
    import torch

    cache = torch.arange(16, dtype=torch.float32)
    ptr = cache.data_ptr()
    roots = {"rope": {"cos_cached": cache, "view": cache[4:]}}
    keep = []
    assert P.named_tensor_storages(roots, device_only=False, keep=keep) == {
        ptr: ("rope[cos_cached]", 64)
    }
    assert len(keep) == 1  # one storage, however many tensors share it
    del roots, cache  # the owner rebuilds its cache during warmup
    assert keep[0].data_ptr() == ptr and keep[0].nbytes() == 64  # still allocated


class FakeTensor:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"FakeTensor({self.name})"


def _is_tensor(x):
    return isinstance(x, FakeTensor)


def test_flatten_unflatten_roundtrip_nested():
    a, b, c = FakeTensor("a"), FakeTensor("b"), FakeTensor("c")
    obj = [
        {"lm loss": a, "num_tokens": 17, "flag": True, "ratio": 0.5, "name": "x", "nothing": None},
        {"lm loss": b, "aux": (c, 3)},
    ]
    schema, tensors = P.flatten_struct(obj, _is_tensor)
    assert tensors == [a, b, c]
    assert P.count_tensors(schema) == 3
    # schema must be JSON serializable
    json.dumps(schema)
    rebuilt = P.unflatten_struct(schema, tensors)
    assert rebuilt[0]["lm loss"] is a
    assert rebuilt[0]["num_tokens"] == 17 and isinstance(rebuilt[0]["num_tokens"], int)
    assert rebuilt[0]["flag"] is True
    assert rebuilt[0]["ratio"] == 0.5
    assert rebuilt[0]["nothing"] is None
    assert rebuilt[1]["aux"] == (c, 3) and isinstance(rebuilt[1]["aux"], tuple)


def test_flatten_rejects_unknown_objects():
    with pytest.raises(TypeError):
        P.flatten_struct([object()], _is_tensor)


def test_flatten_rejects_non_str_keys():
    with pytest.raises(TypeError):
        P.flatten_struct({1: FakeTensor("a")}, _is_tensor)


def test_result_and_static_buffers_share_one_flat_list():
    # SAVE: result tensors first, static buffers appended (indices continue); LOAD gets one list.
    r0, r1, s0, s1 = (FakeTensor(n) for n in ("r0", "r1", "s0", "s1"))
    result_schema, flat = P.flatten_struct([{"lm loss": r0}, {"lm loss": r1}], _is_tensor)
    static_schema, flat = P.flatten_struct([{"tokens": s0, "labels": s1}], _is_tensor, flat)
    assert flat == [r0, r1, s0, s1]
    loaded = list(flat)  # what a LOAD hands back, in the same order
    assert P.unflatten_struct(result_schema, loaded)[1]["lm loss"] is r1
    assert P.unflatten_struct(static_schema, loaded)[0]["labels"] is s1


def test_fingerprint_filters_volatile_keys():
    args = {
        "seq_length": 4096,
        "micro_batch_size": 1,
        "rank": 3,
        "load": "/ckpt/x",
        "save_interval": 100,
        "tensorboard_dir": "/tb",
        "seed": 1234,
        "num_layers": 61,
        "some_list": [1, "a", None],
        "some_obj": object(),
        "_private": 1,
    }
    args["moe_router_load_balancing_type"] = "aux_loss"
    args["lr"] = 1e-4
    args["train_iters"] = 100
    fields = P.select_fingerprint_fields(args)
    assert "rank" not in fields and "load" not in fields and "seed" not in fields
    assert "seq_length" in fields and "num_layers" in fields
    assert "_private" not in fields
    # whole names: model-structure keys containing "load" are kept, schedule keys are not
    assert "moe_router_load_balancing_type" in fields
    assert "lr" not in fields and "train_iters" not in fields and "save_interval" not in fields
    assert P.is_fingerprint_denied("tensorboard_dir") and not P.is_fingerprint_denied("hidden_size")
    json.dumps(fields)
    assert P.select_fingerprint_fields(dict(args, rank=7, load="/other", seed=99)) == fields
    other = P.select_fingerprint_fields(dict(args, seq_length=8192))
    assert any(d.startswith("seq_length") for d in P.diff_fingerprint_fields(fields, other))


def test_fingerprint_comparison_refilters_saved_fields():
    # An archive written before a field was excluded must still load: both sides are
    # re-filtered with the current exclusions (checkpoint flags here).
    saved = {"num_layers": 8, "no_save_optim": True, "no_load_rng": False, "hidden_size": 4096}
    current = {"num_layers": 8, "no_save_optim": False, "no_load_rng": True, "hidden_size": 4096}
    assert P.fingerprint_matches(saved, current) == []
    current["hidden_size"] = 2048
    diffs = P.fingerprint_matches(saved, current)
    assert len(diffs) == 1 and diffs[0].startswith("hidden_size")
    # Graph-relevant names that merely contain "load"/"save" are kept.
    assert not P.is_fingerprint_denied("moe_router_load_balancing_type")


def test_fingerprint_keeps_every_argument_not_declared_bookkeeping():
    # Arguments that change the captured graph while their names look like logging, a backend, a
    # path or checkpointing: a difference in any of them refuses the archive.
    base = {
        "num_layers": 2,
        "attn_logit_softcapping": 10.0,
        "mtp_kd_logit_temperature": 1.0,
        "gdn_kernel_backend": "fla",
        "output_logit_dtype": "fp32",
        "log_max_attention_logit": False,
        "data_parallel_sharding_strategy": "optim_grads_params",
        "heterogeneous_layers_config_path": None,
        "te_precision_config_file": None,
        "nccl_communicator_config_path": None,
        "use_mamba_mem_eff_path": True,
        "num_microbatches_with_partial_activation_checkpoints": None,
        "rerun_mode": "validate_results",
        "a_new_argument": 0,
    }
    changed = {
        "attn_logit_softcapping": 50.0,
        "mtp_kd_logit_temperature": 2.0,
        "gdn_kernel_backend": "torch",
        "output_logit_dtype": "bf16",
        "log_max_attention_logit": True,
        "data_parallel_sharding_strategy": "no_shard",
        "heterogeneous_layers_config_path": "/cfg/layers.json",
        "te_precision_config_file": "/cfg/te.yaml",
        "nccl_communicator_config_path": "/cfg/nccl.yaml",
        "use_mamba_mem_eff_path": False,
        "num_microbatches_with_partial_activation_checkpoints": 2,
        "rerun_mode": "disabled",
        "a_new_argument": 1,
    }
    saved = P.select_fingerprint_fields(base)
    for key, value in changed.items():
        diffs = P.fingerprint_matches(saved, dict(base, **{key: value}))
        assert len(diffs) == 1 and diffs[0].startswith(key), (key, diffs)
    # What jobs of one configuration set differently: no difference.
    bookkeeping = {
        "load": "/ckpt/a",
        "save": "/ckpt/b",
        "tensorboard_dir": "/tb",
        "wandb_project": "p",
        "lr": 1e-3,
        "lr_warmup_iters": 7,
        "seed": 7,
        "train_iters": 99,
        "exit_interval": 5,
        "rank": 3,
        "ckpt_format": "torch",
        "cuda_graph_persist_mode": "load",
        "cuda_graph_archive_dir": "/cache",
    }
    assert P.fingerprint_matches(saved, dict(base, **bookkeeping)) == []
