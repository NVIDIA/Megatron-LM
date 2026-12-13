# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Checks of the journal (megatron/core/full_cuda_graph_journal.py) in one process, on one GPU.

A tracker module under megatron.core and a small model; "warmup" adds what Megatron's features add
(tracker entries with tensors and process groups, a new object, a list that grows, a gradient
attached to a parameter, a CUDA event, a cache attribute). SAVE records the journal; a second set
of the same objects stands for a LOAD process, which checks, applies and verifies the journal,
then undoes it. Also checked:

- values the journal cannot carry are refused, transient ones left out, and a replaced parameter
  refused; the walks have no depth limit (a deeply nested module, a long chain of objects);
- a library's singleton that LOAD makes again before the journal (HybridEP's buffer) is referred
  to by its path;
- checkpoint state that warmup moves to other memory (a float32 copy of a bf16 buffer, as MoE's
  router makes of its expert bias) gets LOAD's own values there; pointed at another checkpoint
  storage, it just points there; at memory of another shape, the archive is refused;
- a storage warmup frees is not state, even when another one gets its address;
- a dict that two attributes share, and a cycle back to the model, are checked as aliases;
- two buffers moved into disjoint halves of one buffer carry their own values, while two moved
  into the same memory, or one moved into a storage LOAD keeps as its own, are refused;
- a defaultdict keeps its factory, while a Counter (another dict subclass) and a Partial DTensor
  are refused;
- a module global and a class attribute that warmup sets to code (a lazily loaded extension, a
  function) are left out, not deleted: LOAD keeps its own;
- on disk, the journal goes through its file (cgreuse's data format, no pickle) and LOAD applies
  what it reads back: dtypes and enum members as dict keys, str enums, a strided CPU tensor, NaN,
  complex and bytes values, and a tensor made by warmup whose gradient is in graph memory (a
  pipeline stage's received activation);
- a crafted journal or library recipe is refused without calling what it names (a dict,
  namedtuple or enum class that is a function, a factory for a plain dict, a dtype that is no
  dtype, a path from outside megatron.core or into the items of a class), and an object is made
  without running its class's code.

Passes when the last line reads "journal: all checks passed".
"""

import collections
import dataclasses
import os
import sys
import tempfile
import types

import torch
import torch.distributed as dist

CGREUSE = os.environ.get("CGREUSE_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "cgreuse"
)
sys.path.insert(0, os.path.join(CGREUSE, "python"))  # the runtime: the journal's file

from megatron.core import full_cuda_graph_journal as J  # noqa: E402
from megatron.core.enums import Fp8Recipe, ModelType  # noqa: E402

NAME = "megatron.core.journal_test_tracker"


class Buffer:
    """A library's buffer: its constructor runs again at LOAD (the library replay)."""

    def __init__(self):
        self.runtime = lambda: None  # what the journal cannot carry


@dataclasses.dataclass
class Entry:
    values: torch.Tensor
    group: object
    needs_avg: bool


Point = collections.namedtuple("Point", "x y")
TRAPS = []  # calls of what a crafted journal names: none may happen


def trap(*args, **kwargs):
    TRAPS.append(("trap", args, kwargs))


class Trap:
    def __new__(cls, *args, **kwargs):
        TRAPS.append("Trap.__new__")
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        TRAPS.append("Trap.__init__")

    def __setattr__(self, name, value):
        TRAPS.append("Trap.__setattr__")


def build():
    """The objects as init makes them (in SAVE and in LOAD alike)."""
    mod = types.ModuleType(NAME)

    class Helper:
        tracker = {}
        schedule = []

    class Slot:
        pass

    Helper.__module__ = Slot.__module__ = NAME
    mod.Helper, mod.Slot = Helper, Slot
    mod._TRACKER = None
    mod._buffer = None  # made by a library constructor in the first forward
    mod._ext = None  # an extension loaded on first use (tensor_parallel.random's)
    Helper.make = None  # a class attribute set to a function on first use
    mod.status = "init"
    mod.slot_a, mod.slot_b = Slot(), Slot()  # existing objects; warmup swaps them
    sys.modules[NAME] = mod
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8)).cuda()
    model.grad_buffer = torch.zeros(64, device="cuda")  # state: a named storage
    model.register_buffer("packed", torch.zeros(8, device="cuda"))  # checkpoint state
    model.register_buffer("bias16", torch.ones(4, device="cuda", dtype=torch.bfloat16))  # too
    model.register_buffer("r1", torch.zeros(4, device="cuda"))  # and these two
    model.register_buffer("r2", torch.zeros(4, device="cuda"))
    model.a = {"t": model.grad_buffer[:4]}  # a dict that leads to state; warmup shares it
    model.ready_counts = {}  # keyed by parameters, as DDP's bucket groups keep them
    model.flat = torch.zeros(16, device="cuda")  # warmup points it at other memory (.data)
    model[0]._fused_ops = None  # a cache only forward builds and reads (TEGroupedMLP's)
    inner = torch.nn.Linear(4, 4).cuda()  # 12 modules down: 2 + 24 steps below the model
    for _ in range(12):
        outer = torch.nn.Module()
        outer.inner = inner
        inner = outer
    model.nest = inner
    mod.chain = Slot()  # a chain of 20 objects with a tensor at its end
    end = mod.chain
    for _ in range(20):
        end.next = Slot()
        end = end.next
    end.value = torch.zeros(4, device="cuda")
    return mod, model


def deepest(model):
    m = model.nest
    while not isinstance(m, torch.nn.Linear):
        m = m.inner
    return m


def main():
    import socket

    with socket.socket() as sock:  # a free port for this one-process group
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    pg = dist.new_group([0])

    # SAVE
    mod, model = build()
    rec = J.Recorder([model], owned_objects=(), replayed=[(NAME, "_buffer")])
    rec.begin()
    graph = torch.arange(6.0, device="cuda")  # memory the graph uses, made by warmup
    mod.Helper.tracker["loss_values"] = graph[:3]
    mod.Helper.tracker["reduce_group"] = pg
    mod.Helper.schedule.extend([3, 1, 2])
    mod._TRACKER = Entry(values=graph[3:], group=pg, needs_avg=True)
    mod.status = "captured"
    weight = model[0].weight
    weight.grad = model.grad_buffer[:64].view(8, 8)  # a view of state, attached by warmup
    model[0].cache = graph[1:2]
    model[0].event = torch.cuda.Event()  # transient: left out
    model.ready_counts[weight] = 2  # a dict keyed by a parameter: changed whole
    mod.slot_a, mod.slot_b = mod.slot_b, mod.slot_a  # two existing objects swapped
    model.second_path = model.grad_buffer  # a second path to an existing tensor
    flat_before = model.flat
    model.flat.data = graph[:2]  # the same tensor object, other memory (Megatron-FSDP's param.data)
    model.handles = {model[0]: model[0].register_forward_pre_hook(lambda m, x: None)}  # transient
    assert model.flat is flat_before
    deepest(model).calls = 3  # a change deep in the module tree
    model.linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]  # existing ones
    fused = torch.nn.Sequential(torch.nn.Identity())  # made by forward, with a closure as its hook
    fused.register_forward_pre_hook(lambda m, x: None)
    model[0]._fused_ops = (fused,)
    mod._buffer = Buffer()
    model.dispatch_buffer = mod._buffer  # a second reference to the library's buffer
    model[0].bias.data = model.packed  # a parameter pointed at another checkpoint storage
    model.bias16.data = model.bias16.data.to(torch.float32)  # moved: MoE's expert bias
    model.bias16.add_(1)  # trained by warmup: SAVE's value is 2
    flat = torch.empty(8, device="cuda")  # two buffers moved into the halves of one
    flat[:4].copy_(model.r1)
    model.r1.data = flat[:4]
    flat[4:].copy_(model.r2)
    model.r2.data = flat[4:]
    mod.Helper.tracker["counts"] = collections.defaultdict(list, a=[1])  # with its factory
    mod._ext = types.ModuleType("journal_test_ext")  # code: left out, not deleted
    mod.Helper.make = staticmethod(len)
    model.b = model.a  # the dict that leads to state, under a second name
    model.loop = model  # a cycle back to the model (a submodule: in _modules)
    mod.Helper.tracker[("buffer", torch.bfloat16)] = 1  # a dtype in a key (GlobalMemoryBuffer's)
    mod.Helper.tracker[ModelType.encoder_or_decoder] = Fp8Recipe.mxfp8  # an enum key, a str enum
    cpu = torch.arange(6, dtype=torch.bfloat16).view(2, 3).t()  # strided, on the CPU
    mod.Helper.tracker["cpu"] = cpu
    mod.Helper.tracker["plain"] = (1 + 2j, float("nan"), b"\x00\xff", None, -0.0, 2**70)
    mod.Helper.tracker["point"] = Point(1, [2])
    received = torch.zeros(2, device="cuda", requires_grad=True)  # a pipeline stage's input
    received.grad = graph[4:6]  # with the gradient it sends back, in graph memory
    mod.Helper.tracker["input"] = received
    state_names = {
        int(model.grad_buffer.untyped_storage().data_ptr()): "grad_buffer",
        int(weight.untyped_storage().data_ptr()): "weight",
        int(model.packed.untyped_storage().data_ptr()): "packed",
    }
    in_window = lambda t: t.is_cuda  # noqa: E731
    journal = rec.record(in_window, state_names, checkpoint={"weight", "packed"})
    archived = {int(graph.untyped_storage().data_ptr())}
    graph_memory = lambda t: int(t.untyped_storage().data_ptr()) in archived  # noqa: E731
    journal["references"], journal["aliases"] = rec.references(graph_memory, state_names)
    tensors = journal.pop("tensors")
    print(
        "entries:",
        len(journal["entries"]),
        "references:",
        len(journal["references"]),
        "aliases:",
        len(journal["aliases"]),
        "left out:",
        journal["left_out"],
        "problems:",
        journal["problems"],
    )
    assert not journal["problems"], journal["problems"]
    assert journal["left_out"] == {"transient": 4, "ignored": 0, "replayed": 1}, journal["left_out"]
    assert not [e for e in journal["entries"] if e[0] == "del"], "code set by warmup is no deletion"
    assert len(tensors) >= 2  # the tracker's views of graph memory
    aliases = {(J.path_str(q), J.path_str(p)) for q, p in journal["aliases"]}
    assert ("model[0].b", "model[0].a") in aliases, aliases
    assert ("model[0]._modules['loop']", "model[0]") in aliases, aliases
    assert not any(q.startswith("model[0].dispatch_buffer") for q, _ in aliases), aliases
    kinds = {J.path_str(e[1]): e[0] for e in journal["entries"] if e[0] in ("data", "move")}
    assert kinds["model[0]._buffers['bias16']"] == "move", kinds
    assert kinds["model[0]._modules['0']._parameters['bias']"] == "data", kinds
    assert kinds["model[0]._buffers['r1']"] == kinds["model[0]._buffers['r2']"] == "move", kinds

    # On disk: cgreuse's data format; LOAD applies the journal as it reads it back.
    from cgreuse import codec
    from megatron.core.full_cuda_graph_cgreuse import _read_journal, _write_journal

    with tempfile.TemporaryDirectory() as d:
        record = _write_journal(d, dict(journal, tensors=tensors))
        with open(os.path.join(d, record["file"]), "rb") as f:
            assert f.read(8) == codec.MAGIC
        back = _read_journal(d, record)
    assert back.pop("tensors") == len(tensors)
    assert repr(back) == repr(journal), "the journal read back differs"
    journal = back
    print("the journal's file:", record["bytes"], "bytes, read back unchanged")

    # LOAD: the same objects as init makes them, the journal applied
    saved_mod, saved_model = mod, model  # SAVE's objects stay alive: no id of theirs is reused
    mod, model = build()
    a, b = mod.slot_a, mod.slot_b
    state = {
        "grad_buffer": model.grad_buffer.untyped_storage(),
        "weight": model[0].weight.untyped_storage(),
        "packed": model.packed.untyped_storage(),
    }
    applier = J.Applier(journal, [model], state)
    problems = applier.check()
    assert not problems, problems
    mod._buffer = Buffer()  # the library replay, before the journal
    model.bias16.fill_(9)  # this process's checkpoint
    model.r1.fill_(5)
    model.r2.fill_(6)
    applier.apply(lambda k: tensors[k])
    names = {int(st.data_ptr()): n for n, st in state.items()}
    diffs = applier.verify(graph_memory, names)
    assert not diffs, diffs
    t = mod.Helper.tracker
    assert t["loss_values"].data_ptr() == graph.data_ptr() and t["reduce_group"] is pg
    assert mod.Helper.schedule == [3, 1, 2] and mod.status == "captured"
    assert isinstance(mod._TRACKER, Entry) and mod._TRACKER.group is pg and mod._TRACKER.needs_avg
    assert mod._TRACKER.values.data_ptr() == graph[3:].data_ptr()
    w = model[0].weight
    assert w.grad is not None and w.grad.data_ptr() == model.grad_buffer.data_ptr()
    assert "event" not in model[0].__dict__ and model[0].cache.data_ptr() == graph[1:2].data_ptr()
    assert model.ready_counts == {w: 2}
    assert mod.slot_a is b and mod.slot_b is a, "the swap keeps both objects"
    assert model.flat.data_ptr() == graph.data_ptr() and model.flat.numel() == 2, "the .data entry"
    assert model.second_path is model.grad_buffer
    assert deepest(model).calls == 3, "a change 26 steps below the model"
    assert model.linears == [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    assert all(a is b for a, b in zip(model.linears, (model[0], deepest(model))))
    assert model[0]._fused_ops is None, "a forward-only cache: LOAD keeps its own"
    assert model.dispatch_buffer is mod._buffer, "the replayed buffer, by its path"
    assert model[0].bias.data_ptr() == model.packed.data_ptr(), "pointed at checkpoint state"
    moved = next(e[3] for e in journal["entries"] if e[0] == "move")
    assert model.bias16.data_ptr() == tensors[moved[1]].data_ptr(), "moved where SAVE's was"
    assert model.bias16.dtype == torch.float32 and bool(
        (model.bias16 == 9).all()
    ), "the checkpoint's values (9) moved there, not SAVE's (2)"
    assert model.r2.data_ptr() == model.r1.data_ptr() + 16, "the halves of one buffer"
    assert bool((model.r1 == 5).all()) and bool((model.r2 == 6).all()), "each its own values"
    assert "_ext" in vars(mod) and mod._ext is None, "LOAD's own: its lazy init loads it"
    assert "make" in vars(mod.Helper) and mod.Helper.make is None
    counts = mod.Helper.tracker["counts"]
    assert counts.default_factory is list and counts["new"] == [] and counts["a"] == [1]
    assert model.b is model.a and model.loop is model, "the aliases"
    t = mod.Helper.tracker
    assert t[("buffer", torch.bfloat16)] == 1 and t[ModelType.encoder_or_decoder] is Fp8Recipe.mxfp8
    assert t["cpu"].stride() == cpu.stride() and torch.equal(t["cpu"], cpu) and not t["cpu"].is_cuda
    assert repr(t["plain"]) == repr((1 + 2j, float("nan"), b"\x00\xff", None, -0.0, 2**70))
    assert type(t["point"]) is Point and t["point"] == (1, [2])
    assert t["input"].grad is not None and t["input"].grad.data_ptr() == graph[4:6].data_ptr()
    print("applied: trackers, a new object, a list, a gradient on state, a cache; references equal")

    # A missing reference is found: take the gradient away again, and the second path; a copy
    # of the shared dict in place of the dict, and no cycle.
    w.grad = None
    del model.__dict__["second_path"]
    model.__dict__["b"] = dict(model.a)
    del model._modules["loop"]
    diffs = applier.verify(graph_memory, names)
    assert any("['weight'].grad" in d for d in diffs), diffs
    assert any("second_path" in d for d in diffs), diffs
    assert any(d.startswith("model[0].b:") for d in diffs), diffs
    assert any(d.startswith("model[0]._modules['loop']:") for d in diffs), diffs
    model.__dict__["second_path"], model.__dict__["b"] = model.grad_buffer, model.a
    applier.undo()
    assert mod._TRACKER is None and mod.status == "init" and mod.Helper.schedule == []
    assert "loss_values" not in mod.Helper.tracker and "cache" not in model[0].__dict__
    assert model.ready_counts == {}
    assert mod.slot_a is a and mod.slot_b is b
    assert model.flat.numel() == 16, "undone .data"
    assert "calls" not in deepest(model).__dict__ and "linears" not in model.__dict__
    assert "dispatch_buffer" not in model.__dict__ and isinstance(mod._buffer, Buffer)
    assert model[0].bias.data_ptr() != model.packed.data_ptr() and "b" not in model.__dict__
    assert model.bias16.dtype == torch.bfloat16 and bool((model.bias16 == 9).all())
    print("undone: the objects are as init made them")

    # State naming reaches as far as the journal's walk: the end of the chain, past any depth limit.
    from megatron.core.full_cuda_graph_persist import named_tensor_storages

    end = mod.chain
    while not hasattr(end, "value"):
        end = end.next
    ptr = int(end.value.untyped_storage().data_ptr())
    roots = {"model": [model], "tracker": mod.__dict__}
    assert ptr not in named_tensor_storages(roots, max_depth=8), "the chain is longer than 8 steps"
    assert ptr in named_tensor_storages(roots)
    print("named without a depth limit:", named_tensor_storages(roots)[ptr][0][:60])

    # What the journal cannot carry, and a replaced parameter
    mod, model = build()
    rec = J.Recorder([model], owned_objects=())
    rec.begin()
    mod.Helper.tracker["fn"] = lambda x: x
    model[0]._parameters["bias"] = torch.nn.Parameter(torch.zeros(8, device="cuda"))
    model[0].weight.data = torch.zeros(4, device="cuda")  # checkpoint state, another shape
    shared = model.r1.data.clone()  # two buffers moved into the same memory
    model.r1.data = shared
    model.r2.data = shared
    model.packed.data = model.grad_buffer[:8]  # into a storage LOAD keeps as its own
    mod.Helper.tracker["counter"] = collections.Counter(a=1)  # a dict subclass of its own
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Partial

    mesh = DeviceMesh("cpu", [0])
    mod.Helper.tracker["partial"] = DTensor.from_local(
        torch.ones(2), mesh, [Partial()], run_check=False
    )  # a pending reduction
    names = {int(model.grad_buffer.untyped_storage().data_ptr()): "grad_buffer"}
    journal = rec.record(in_window, names, checkpoint=set())
    print("problems:", journal["problems"])
    problems = journal["problems"]
    assert any("tracker['fn']" in p for p in problems)
    assert any("_parameters['bias']" in p and "checkpoint" in p for p in problems)
    assert any("['weight'].data" in p and "another shape" in p for p in problems)
    assert any("['r1'].data" in p and "['r2'].data" in p and "same memory" in p for p in problems)
    assert any("['packed'].data" in p and "keeps as its own" in p for p in problems)
    assert any("tracker['counter']" in p and "Counter" in p for p in problems)
    assert any("tracker['partial']" in p and "Partial" in p for p in problems)

    # State is the same storage objects: one that warmup frees is not, even at its old address.
    # (SAVE also keeps only those the roots still lead to: the journal's snapshot keeps the
    # tensors it walked alive, so a storage warmup let go of can outlive it.)
    from megatron.core.full_cuda_graph_cgreuse import _same_storages, _storage_refs

    n = 3 << 18  # 3 MiB of float32: a block size nothing else in this test uses
    param = torch.nn.Parameter(torch.ones(n, device="cuda"))
    other = torch.zeros(8, device="cuda")
    refs = _storage_refs({"param": param.untyped_storage(), "other": other.untyped_storage()})
    old = param.untyped_storage().data_ptr()
    param.data = param.data.clone()  # the old storage is freed
    new = torch.full((n,), 9.0, device="cuda")  # the allocator hands it the freed block
    assert new.untyped_storage().data_ptr() == old, "the address was not reused here"
    now = {
        "param": param.untyped_storage(),
        "other": other.untyped_storage(),
        "new": new.untyped_storage(),
    }  # what the roots lead to at the end of the capture
    same = _same_storages(refs, now)
    assert list(same) == ["other"] and same["other"] is other.untyped_storage(), same
    print("a freed storage is not state at its old address")

    # A crafted journal: what it names is looked up, never called; an object is made without its
    # class's code. Each is refused by check() before anything is mapped, or by apply().
    mod, model = build()
    tracker = (("root", f"module:{NAME}"), ("a", "Helper"), ("a", "tracker"))
    crafted = {
        "a dict class that is a function": ("made", 0, ("dict", "__main__.trap", [], None)),
        "a factory for a plain dict": (
            "made",
            0,
            ("dict", "builtins.dict", [], ("function", "__main__", "trap")),
        ),
        "a namedtuple class that is a function": (
            "made",
            0,
            ("namedtuple", "__main__", "trap", [("v", 1)]),
        ),
        "an enum class that is a function": ("enum", "__main__", "trap", "x"),
        "a dtype that is a function": ("dtype", "load"),
    }
    for what, value in crafted.items():
        applier = J.Applier(
            {"entries": [("set", tracker, "builtins.dict", ("i", "x"), value)]}, [model], {}
        )
        found = applier.check()
        try:
            applier.apply(lambda k: None)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"{what}: applied")
        assert found or what == "a factory for a plain dict", what
        assert not TRAPS, (what, TRAPS)
    paths = {
        "a root outside megatron.core": ((("root", "module:os"),), ("a", "system")),
        "the items of a class": (
            (("root", f"module:{NAME}"), ("a", "Helper"), ("i", 0)),
            ("a", "x"),
        ),
    }
    for what, (path, step) in paths.items():
        applier = J.Applier(
            {"entries": [("set", path, "builtins.type", step, ("v", 1))]}, [model], {}
        )
        assert applier.check(), what
    applier = J.Applier(
        {"entries": [("set", tracker[:2], "builtins.type", ("i", "x"), ("v", 1))]}, [model], {}
    )
    assert not applier.check()
    try:
        applier.apply(lambda k: None)  # an item written into a class
    except TypeError:
        pass
    else:
        raise AssertionError("an item written into a class")
    obj = ("made", 0, ("object", "__main__", "Trap", [("field", ("v", 1))]))
    applier = J.Applier(
        {"entries": [("set", tracker, "builtins.dict", ("i", "x"), obj)]}, [model], {}
    )
    assert not applier.check()
    applier.apply(lambda k: None)
    made = mod.Helper.tracker["x"]
    assert type(made) is Trap and vars(made) == {"field": 1} and not TRAPS, TRAPS
    for kind, payload in (("dtype", "load"), ("enum", ["__main__", "trap", "x"]), ("code", "x")):
        try:
            J.from_data(kind, payload)
        except ValueError:
            continue
        raise AssertionError(f"from_data({kind!r}, {payload!r})")
    print("crafted journals refused; an object made without its class's code")

    # A library recipe calls only the declared constructors, with recorded arguments.
    from megatron.core.full_cuda_graph_persist import (
        PersistError,
        _process_group_name,
        apply_eager_init_recipe,
        eager_init_recipe_problems,
    )

    fn = {"module": "megatron.core.transformer.moe.fused_a2a", "function": "init_hybrid_ep_buffer"}
    grow = {
        "module": "megatron.core.transformer.moe.fused_a2a",
        "object": "_hybrid_ep_buffer",
        "method": "update_template_config",
        "kwargs": {"hidden_dim": 4},
    }
    good = [
        dict(
            fn,
            kwargs={
                "group": {"__group__": _process_group_name(pg)},  # a group of this job, by name
                "dtype": {"__dtype__": "torch.bfloat16"},
                "num_tokens": 8,
            },
        ),
        grow,
    ]
    assert not eager_init_recipe_problems({"calls": good})
    bad = [
        {"module": "__main__", "function": "trap", "kwargs": {}},
        dict(fn, kwargs={"group": {"__group__": "destroy_model_parallel"}}),  # no group's name
        dict(fn, kwargs={"x": {"__dtype__": "load"}}),
        dict(grow, method="__init__"),
        dict(fn, kwargs={"x": [1]}),
    ]
    for call in bad:
        assert eager_init_recipe_problems({"calls": [call]}), call
        try:
            apply_eager_init_recipe({"calls": [call]})
        except PersistError:
            continue
        raise AssertionError(f"replayed {call}")
    assert not TRAPS, TRAPS
    print("library recipes: only declared constructors, with recorded arguments")
    print("journal: all checks passed")


if __name__ == "__main__":
    main()
