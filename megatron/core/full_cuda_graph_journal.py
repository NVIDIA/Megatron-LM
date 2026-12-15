# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The journal: Python state that warmup creates, recorded at SAVE and applied at LOAD, with one
handler per type of value, not one per feature.

LOAD skips warmup, so every Python-side effect of warmup that the program uses afterwards has to
come from the archive: the trackers the logging reads (MoE metrics, MTP and indexer losses), the
paged stash's state, Megatron-FSDP's gradients as the optimizer sees them, and whatever a new
feature adds.

* **Roots.** The model chunks, and the module-level state of ``megatron.core``: each module's
  globals and the attributes of the classes it defines (where trackers and singletons live).
* **SAVE** takes a snapshot at the stage entry of every container reachable from the roots (an
  object's attributes, a dict's entries, a list's or a set's items, by identity; breadth first,
  without a depth limit), and compares it with the end of the capture. Attributes that only
  Python's forward and backward use are not walked (_SKIP_ATTRS: hooks, TEGroupedMLP's fused
  implementation), nor is code: a module's imports and functions, a class's methods. Every
  attribute set, entry added, replaced or removed, list or set changed in place, and tensor
  pointed at other memory (its .data) is an entry of the journal: a path and a value. A global
  that warmup set to code (an extension module loaded on first use) is left out, not deleted:
  LOAD keeps its own, and loads it again when it needs it.
* **What a checkpoint restores is left out**, and never written: the optimizer and everything only
  it holds (master weights, moments, the grad scaler), the RNG trackers, the model's parameters
  and persistent buffers. LOAD's values of these come from its checkpoint. Warmup replacing one of
  them refuses the archive. Warmup pointing one at other memory (its .data) is an entry: LOAD
  points it at a state storage a checkpoint restores as it is; into memory the archive maps (a
  copy, or the float32 copy MoE's router makes of its bf16 expert bias) LOAD moves its own
  values, its checkpoint's, never SAVE's bytes. Refused: memory of another shape, a storage LOAD
  keeps as its own (a LOAD given up could not restore what the move overwrote there), and two
  moves into the same memory (whose values belong there is unknown). (Megatron-FSDP points its
  unsharded parameters at the all-gather's buckets, which the checkpoint does not hold: it holds
  the sharded ones.)
* **Values**, by handler: None, numbers, strings, bytes, dtypes, devices, sizes; tuples, lists,
  sets and dicts of values (OrderedDicts, and defaultdicts with their factory; other subclasses
  of these refuse the archive, as they would come back as their base); objects that existed at
  the stage entry, by their path there (modules, parameters, meshes, the trackers themselves),
  and the library replay's singletons, which LOAD makes again before the journal (HybridEP's and
  DeepEP's buffers), by theirs; process groups by name; tensors in graph memory, as views of a
  named state storage or of archived graph memory, and empty ones by shape; small CPU tensors by
  value (every tensor with its attributes, and a leaf with its gradient: the pipeline's received
  activation keeps the gradient it sends back); enums; functions and classes by name, bound
  methods by their object; DTensors as their
  local tensor, mesh and placements (Shard or Replicate; a Partial one, whose reduction is
  pending, refuses); objects that warmup created, as their class and fields. Values of transient
  types (CUDA events and streams, graphs, communication handles, locks, threads, hook handles,
  weak references, and containers of nothing else) are left out: LOAD keeps its own. Anything
  else refuses the archive and names its path, as does a path named in
  MCORE_FULLCG_JOURNAL_IGNORE (fnmatch patterns, comma separated) the other way: left out on
  purpose, as are caches that warmup fills and LOAD fills again (_CACHES: the rotary embeddings'
  positional embeddings).
* **On disk** the journal is plain data (cgreuse's data format: JSON and raw bytes, never pickle;
  to_data() and from_data() write the dtypes and enum members that dict keys on a path can be).
  LOAD builds its values without running code the journal names: dicts only of the three kinds
  above, namedtuples and objects without calling their class (and an object's fields go into its
  dict), enum members from their class's members; a path starts at a module of megatron.core, and
  its items are those of dicts, lists and tuples.
* **LOAD** checks before mapping anything that every path the journal writes to, or refers to,
  exists here with the same type. After mapping, it resolves all those paths first, then applies
  the entries in order: an entry may replace what another entry's path leads to.
* **The reference check.** For every path from the roots to a tensor in graph memory (a named
  state storage, or memory the archive holds), a second path to the same tensor included, SAVE
  notes what it refers to at the end of the capture; LOAD, after the journal, must refer to the
  same, or it undoes the journal and refuses.
  (Megatron-FSDP's ``param.grad``: without it, the optimizer would see no gradient.) The walk
  enters each object once, so every other path to an object that leads to graph memory (a dict
  two attributes share, a module in a list, a cycle) is noted as an alias of its first path:
  LOAD must reach the same object both ways.
"""

import collections
import collections.abc
import enum
import fnmatch
import importlib
import os
import sys
import time
import types
from typing import Optional

import torch

# Modules whose state is persistence's own (the wrapper's graphs, results, iteration counts).
_OWN_MODULES = (
    "megatron.core.full_cuda_graph",
    "megatron.core.full_cuda_graph_persist",
    "megatron.core.full_cuda_graph_cgreuse",
    "megatron.core.full_cuda_graph_journal",
)
# Plain objects the walk enters (by the module of their class), as named_tensor_storages does.
_WALK_PACKAGES = ("megatron", "transformer_engine", "apex", "torch.optim")
# Attributes that only Python's forward and backward use: nn.Module's hooks, and TEGroupedMLP's
# fused implementation (_fused_ops, which its first forward builds). Replays do not call them, and
# a native capture after a refused LOAD makes them again.
_SKIP_ATTRS = frozenset(
    {
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_non_persistent_buffers_set",
        "_is_full_backward_hook",
        "__dict__",
        "__weakref__",
        "_fused_ops",
    }
)
_MAX_ITEMS = 10000  # longer lists and dicts are values, not walked
# Objects the walk does not enter, by class: Megatron's rerun state machine (its checkpoint holds
# it; the backend saves the result checks a capture records in it) and its timers (measurements of
# this process).
_STOP_TYPES = ("megatron.core.rerun_state_machine.RerunStateMachine", "megatron.core.timers.Timers")
# Caches that warmup fills and LOAD leaves empty: the positional embeddings of the rotary
# embeddings, by class (keyed by a weak reference to their module, which no journal can carry). A
# capture reads the embedding that warmup cached, which the archive holds by content; an eager
# forward of the LOAD process computes and caches its own.
_CACHES = ("module:megatron.core.models.common.embeddings.*._embedding_cache",)


class Unsupported(Exception):
    """A value or an object that the journal cannot carry."""


def _transient_types() -> tuple:
    import concurrent.futures
    import queue
    import threading
    import weakref

    from torch.utils.hooks import RemovableHandle

    out = (
        torch.cuda.Event,
        torch.cuda.Stream,
        torch.cuda.CUDAGraph,
        torch.Generator,
        types.GeneratorType,
        threading.Thread,
        type(threading.Lock()),
        type(threading.RLock()),
        threading.Condition,
        threading.Event,
        queue.Queue,
        concurrent.futures.Future,
        RemovableHandle,
        weakref.ReferenceType,
        weakref.WeakKeyDictionary,
        weakref.WeakValueDictionary,
        weakref.WeakSet,
    )
    try:
        from torch.distributed import Work  # communication handles

        out += (Work,)
    except ImportError:
        pass
    return out


def _transient(v) -> bool:
    """Values LOAD keeps its own of: per-process handles that a saved value cannot stand for
    (streams, events, graphs, communication handles, threads, locks, futures), hook handles
    (replays do not call hooks; a native capture registers them again) and weak references. A
    dict, list or tuple of nothing else is one too."""
    global _TRANSIENT
    if _TRANSIENT is None:
        _TRANSIENT = _transient_types()
    if isinstance(v, _TRANSIENT):
        return True
    if isinstance(v, (dict, list, tuple)) and 0 < len(v) <= _MAX_ITEMS:
        return all(_transient(x) for x in (v.values() if isinstance(v, dict) else v))
    return False


_TRANSIENT = None
_CODE = ("code",)  # the token of a module's or a class's code attributes (Snapshot)


def _plain(v) -> bool:
    return v is None or isinstance(v, (bool, int, float, complex, str, bytes))


def _simple_key(k) -> bool:
    if _plain(k) or isinstance(k, (torch.dtype, enum.Enum)):
        return True
    return isinstance(k, tuple) and all(_simple_key(x) for x in k)


def path_str(path) -> str:
    """A path of the journal as readable text."""
    out = ""
    for kind, x in path:
        if kind == "root":
            out += x
        elif kind == "a":
            out += f".{x}"
        else:
            out += f"[{x!r}]"
    return out


# ---------------------------------------------------------------- roots and paths
def roots(model) -> dict:
    """{root name: object}: the model chunks, and megatron.core's modules (persistence's own left
    out), in a fixed order."""
    out = {}
    if model is not None:
        out["model"] = list(model) if isinstance(model, (list, tuple)) else [model]
    for name in sorted(sys.modules):
        if name.startswith("megatron.core") and not name.startswith(_OWN_MODULES):
            mod = sys.modules[name]
            if isinstance(mod, types.ModuleType):
                out[f"module:{name}"] = mod
    return out


def resolve(path, the_roots):
    """The object at `path`; raises LookupError when it is not there."""
    kind, name = path[0]
    if name not in the_roots:
        module = name[len("module:") :] if name.startswith("module:") else ""
        if not module.startswith("megatron.core") or module.startswith(_OWN_MODULES):
            raise LookupError(f"no root {name}")  # roots() has no other ones
        try:
            obj = importlib.import_module(module)
        except ImportError as e:
            raise LookupError(f"{name}: {e}") from None
    else:
        obj = the_roots[name]
    for kind, x in path[1:]:
        obj = _step(obj, kind, x)
    return obj


def _step(obj, kind, x):
    if kind == "i":
        if not isinstance(obj, (dict, list, tuple)):  # the walk's items: no __getitem__ of others
            raise LookupError(f"a {type(obj).__qualname__} has no items")
        try:
            return obj[x]
        except (KeyError, IndexError, TypeError):
            raise LookupError(f"no item {x!r}") from None
    if x == "grad" and isinstance(obj, torch.Tensor):
        return obj.grad
    d = _attrs(obj)
    if d is None or x not in d:
        raise LookupError(f"no attribute {x}")
    return d[x]


def _attrs(obj) -> Optional[dict]:
    """The attributes the walk follows: a module's globals, a class's own attributes, an object's
    instance dict."""
    if isinstance(obj, (types.ModuleType, type)):
        return vars(obj)
    return getattr(obj, "__dict__", None)


def _set(parent, kind, x, value):
    if kind == "i":
        _items_of(parent)[x] = value
    elif x == "grad" and isinstance(parent, torch.Tensor):
        parent.grad = value
    elif isinstance(parent, (types.ModuleType, type)):
        setattr(parent, x, value)
    else:
        parent.__dict__[x] = value  # the instance dict as SAVE had it (no __setattr__ routing)


def _get_or_absent(parent, kind, x):
    try:
        return _step(parent, kind, x)
    except LookupError:
        return _ABSENT


def _at(path, the_roots):
    try:
        return resolve(path, the_roots)
    except LookupError:
        return _ABSENT


def _items_of(obj, kinds=(dict, list)):
    """`obj`, whose items an entry writes: a dict or a list (a set, filled whole), nothing else."""
    if not isinstance(obj, kinds):
        raise TypeError(f"the journal writes no items of a {type(obj).__qualname__}")
    return obj


def _delete(parent, kind, x):
    if kind == "i":
        del _items_of(parent)[x]
    elif x == "grad" and isinstance(parent, torch.Tensor):
        parent.grad = None
    elif isinstance(parent, (types.ModuleType, type)):
        delattr(parent, x)
    else:
        del parent.__dict__[x]


_ABSENT = object()


# ---------------------------------------------------------------- the walk
class Snapshot:
    """The containers reachable from the roots: for each, its shortest path from the roots (the
    walk is breadth first, roots and contents in a fixed order; it has no depth limit), and what
    it holds, by identity (plain values by value). It keeps the containers alive, so that an
    identity cannot be reused before the comparison. Each object is entered once: every other
    path to it is an alias (a shared dict, a module in a list, a cycle)."""

    def __init__(self, the_roots: dict, stop: set):
        self.path = {}  # id -> path
        self.held = {}  # id -> {step: id or ("v", value)} (dicts, objects) / ids (list, set)
        self.objs = {}  # id -> object
        self.edges = []  # (path, tensor) for every path to a tensor (the reference check)
        self.aliases = []  # (path, id) for every other path to an object entered
        self.nonpersistent = {}  # id of a module's _buffers -> its non-persistent buffer names
        self.checkpointed = set()  # ids of the model's parameters and persistent buffers
        t0 = time.perf_counter()
        queue = collections.deque((root, (("root", name),)) for name, root in the_roots.items())
        while queue:
            obj, path = queue.popleft()
            if isinstance(obj, torch.Tensor):
                self.edges.append((path, obj))  # a second path to a tensor is an edge of its own
            if id(obj) in self.held:
                self.aliases.append((path, id(obj)))
            if id(obj) in self.path or id(obj) in stop:
                continue
            queue.extend(
                (child, path + (step,))
                for step, child in self._enter(obj, path)
                if child is not None and not _plain(child)
            )
        self.seconds = time.perf_counter() - t0

    def _token(self, v):
        if _plain(v) or isinstance(v, (torch.dtype, torch.device)):
            return ("v", v if not isinstance(v, float) or v == v else "nan")
        return id(v)

    def _hold(self, obj, path, held, children=()) -> list:
        oid = id(obj)
        self.path[oid], self.objs[oid] = path, obj
        if held is not None:
            self.held[oid] = held
        return list(children)

    def _code_or_state(self, obj, path, is_code) -> list:
        """Notes a module's or a class's attributes: state by value or identity, code (what
        is_code says) by a token of its own, so that a global that warmup set to code (a lazily
        loaded extension module, a function) is a change LOAD leaves out, not a deletion. Only
        state is walked."""
        items = [(("a", k), v) for k, v in list(vars(obj).items()) if not k.startswith("__")]
        code = {s for s, v in items if is_code(v)}
        held = {s: _CODE if s in code else self._token(v) for s, v in items}
        return self._hold(obj, path, held, [(s, v) for s, v in items if s not in code])

    def _enter(self, obj, path) -> list:
        """Notes `obj` (its path, what it holds); returns the (step, object) pairs it leads to."""
        if f"{type(obj).__module__}.{type(obj).__qualname__}" in _STOP_TYPES:
            return self._hold(obj, path, None)  # a value may refer to it, by this path
        if isinstance(obj, torch.Tensor):
            items = [(("a", k), v) for k, v in (getattr(obj, "__dict__", None) or {}).items()]
            if obj.is_leaf:
                items.insert(0, (("a", "grad"), obj.grad))
            held = {("d", "data"): ("v", _view(obj))}  # the memory it views (param.data = ...)
            held.update((step, self._token(v)) for step, v in items)
            return self._hold(obj, path, held, items)
        if isinstance(obj, dict):
            if len(obj) > _MAX_ITEMS:
                return []
            items = list(obj.items())
            if all(_simple_key(k) for k, _ in items):
                items = [(("i", k), v) for k, v in items]
                return self._hold(obj, path, {s: self._token(v) for s, v in items}, items)
            # keys that are objects (parameters): a path cannot name an entry; held whole
            return self._hold(obj, path, [(self._token(k), self._token(v)) for k, v in items])
        if isinstance(obj, (list, tuple, set, frozenset)):
            if len(obj) > _MAX_ITEMS:
                return []
            items = list(obj)
            walk = isinstance(obj, (list, tuple))
            return self._hold(
                obj,
                path,
                [self._token(v) for v in items],
                [(("i", i), v) for i, v in enumerate(items)] if walk else (),
            )
        if isinstance(obj, types.ModuleType):  # its globals; code (imports, functions) not walked
            name = obj.__name__
            return self._code_or_state(
                obj,
                path,
                lambda v: isinstance(
                    v, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType)
                )
                or (isinstance(v, type) and v.__module__ != name),
            )
        if isinstance(obj, type):  # a megatron class's attributes; its methods not walked
            if not (obj.__module__ or "").startswith("megatron"):
                return self._hold(obj, path, None)
            return self._code_or_state(
                obj,
                path,
                lambda v: callable(v) or isinstance(v, (staticmethod, classmethod, property)),
            )
        module = getattr(type(obj), "__module__", "") or ""
        d = getattr(obj, "__dict__", None)
        if d is None or not (isinstance(obj, torch.nn.Module) or module.startswith(_WALK_PACKAGES)):
            return self._hold(obj, path, None)  # a value can refer to it by this path
        if isinstance(obj, torch.nn.Module):  # what a checkpoint restores: its state dict
            nonpersistent = d.get("_non_persistent_buffers_set", set())
            self.nonpersistent[id(d.get("_buffers"))] = nonpersistent
            self.checkpointed.update(id(t) for t in d.get("_parameters", {}).values())
            self.checkpointed.update(
                id(t) for k, t in d.get("_buffers", {}).items() if k not in nonpersistent
            )
        items = [(("a", k), v) for k, v in list(d.items()) if k not in _SKIP_ATTRS]
        return self._hold(obj, path, {s: self._token(v) for s, v in items}, items)


# ---------------------------------------------------------------- recording (SAVE)
class Recorder:
    """SAVE: snapshot at the stage entry (begin), journal at the end of the capture (record).
    replayed: (module, attribute) of the module globals that LOAD makes again before it applies
    the journal (the library replay's singletons: HybridEP's and DeepEP's buffers). Their own
    entries are left out, and a value that is one of them is referred to by that path."""

    def __init__(self, model, owned_objects=(), replayed=()):
        self.model = model
        self.stop = {id(o) for o in owned_objects}
        self.replayed = {(("root", f"module:{m}"), ("a", a)): (m, a) for m, a in replayed}
        self.before = None

    def begin(self):
        """Take the snapshot of the state before the stage's warmup."""
        self.before = Snapshot(roots(self.model), self.stop)

    def record(self, in_window, state_names, checkpoint=frozenset()):
        """The journal: {"entries": [...], "tensors": [device tensors among the values, which the
        archive must keep], "problems": [...], "left_out": {...}}. in_window(t): whether `t` lies
        in the window (so the archive can keep it); state_names: {storage address: state name};
        checkpoint: the names of the state storages a checkpoint restores (at LOAD, they hold
        its checkpoint's values). The snapshot of the end of the capture stays for
        references()."""
        after = self.after = Snapshot(roots(self.model), self.stop)
        enc = _Encoder(self.before, in_window, state_names)
        for path, (m, a) in self.replayed.items():
            obj = getattr(sys.modules.get(m), a, None)
            if obj is not None:
                enc.replayed[id(obj)] = path
        ignore = [
            p.strip()
            for p in os.environ.get("MCORE_FULLCG_JOURNAL_IGNORE", "").split(",")
            if p.strip()
        ] + list(_CACHES)
        entries, moves = [], []  # moves: (first byte, past the last byte, path) of each move
        for oid, held in after.held.items():
            old = self.before.held.get(oid)
            if old is None or self.before.objs.get(oid) is not after.objs.get(oid):
                continue  # made by warmup: part of a value
            obj, path = after.objs[oid], self.before.path[oid]
            if old == held:
                continue
            ptype = f"{type(obj).__module__}.{type(obj).__qualname__}"
            if isinstance(held, list):  # a list, set or object-keyed dict changed in place
                if isinstance(obj, (tuple, frozenset)):
                    continue
                where = path_str(path)
                if any(fnmatch.fnmatchcase(where, p) for p in ignore):
                    enc.left_out["ignored"] += 1
                    continue
                if _transient(obj):  # hook handles, say: LOAD keeps its own
                    enc.left_out["transient"] += 1
                    continue
                content = dict(obj) if isinstance(obj, dict) else list(obj)
                entries.append(("fill", path, ptype, enc.value(content, path)))
                continue
            for step in list(held) + [x for x in old if x not in held]:  # insertion order
                if old.get(step) == held.get(step):
                    continue
                if step == ("d", "data"):  # warmup pointed this tensor at other memory
                    v, kind = enc.view(obj, path), "data"
                    mem = v[1] if v[0] == "dtensor" else v  # (a DTensor: its local tensor's)
                    if (
                        oid in self.before.checkpointed
                        and v[0] != "unsupported"
                        and not (mem[0] == "state" and mem[1] in checkpoint)
                    ):
                        # Checkpoint state moved to memory no checkpoint restores (a copy, or a
                        # float32 copy of a bf16 buffer: MoE's expert bias): LOAD moves its own
                        # values, its checkpoint's, there, not SAVE's bytes. Only into memory
                        # the archive maps, of the same shape: a storage LOAD keeps as its own
                        # would lose what the move overwrote if the LOAD were given up.
                        was, now = old[step][1], held[step][1]  # (address, offset, shape, ...)
                        if mem[0] == "state" or was is None or now is None or was[2] != now[2]:
                            enc.problems.append(
                                f"{path_str(path)}.data: warmup moved checkpoint state into "
                                + (
                                    "a storage LOAD keeps as its own"
                                    if mem[0] == "state"
                                    else "memory of another shape"
                                )
                                + ", which no checkpoint restores"
                            )
                        kind = "move"
                        moves.append(_span(obj) + (path,))
                    entries.append((kind, path, ptype, v))
                    continue
                where = path_str(path + (step,))
                if path + (step,) in self.replayed:
                    enc.left_out["replayed"] += 1
                    continue
                if any(fnmatch.fnmatchcase(where, p) for p in ignore):
                    enc.left_out["ignored"] += 1
                    continue
                if path[-1:] == (("a", "_parameters"),) or (
                    path[-1:] == (("a", "_buffers"),)
                    and step[1] not in after.nonpersistent.get(oid, ())
                ):
                    enc.problems.append(f"{where}: warmup replaced checkpoint state")
                    continue
                if step not in held:
                    entries.append(("del", path, ptype, step))
                    continue
                v = _step(obj, *step)
                if _transient(v) or held[step] == _CODE:  # LOAD keeps its own (code: lazy init)
                    enc.left_out["transient"] += 1
                    continue
                entries.append(("set", path, ptype, step, enc.value(v, path + (step,))))
        end, last = 0, None
        for lo, hi, path in sorted((m for m in moves if m[1] > m[0]), key=lambda m: m[0]):
            if lo < end:  # whose values belong in shared memory, LOAD cannot know
                enc.problems.append(
                    f"{path_str(last)}.data, {path_str(path)}.data: warmup "
                    f"moved checkpoint state into the same memory"
                )
            if hi > end:
                end, last = hi, path
        return {
            "entries": entries,
            "tensors": enc.tensors,
            "problems": enc.problems,
            "left_out": dict(enc.left_out),
        }

    def references(self, graph_memory, state_names):
        """The reference check, from the end of the capture: {path: what the tensor there refers
        to} for every path to a tensor in graph memory (graph_memory(t): in memory the archive
        holds; state by name), and [(path, first path)] for every other path to an object that
        leads to one, which must reach the same object at LOAD. An object is walked from its
        first path only, so a second path to a holder of graph memory (shared, or a cycle back
        to it) is checked as an alias of the first, not walked again."""
        snap = self.after
        others = collections.defaultdict(list)  # first path of an object -> its other paths
        for p, oid in snap.aliases:
            others[snap.path[oid]].append(p)
        refs, aliases, holders, todo = {}, [], set(), []
        for p, t in snap.edges:
            d = _describe(t, graph_memory, state_names)
            if d is not None:
                refs[path_str(p)] = d
                todo.append(p[:-1])  # the first path of the object that holds it
        while todo:  # holders lead to graph memory, and so do theirs (prefixes) and their aliases
            p = todo.pop()
            while p and p not in holders:
                holders.add(p)
                for q in others.pop(p, ()):
                    aliases.append((q, p))
                    todo.append(q[:-1])
                p = p[:-1]
        return refs, aliases


def _local(t):
    return getattr(t, "_local_tensor", t)  # a DTensor's local part


def _span(t) -> tuple:
    """(first byte, past the last byte) of the memory a tensor views."""
    t = _local(t)
    n = 1 + sum((s - 1) * st for s, st in zip(t.shape, t.stride())) if t.numel() else 0
    return t.data_ptr(), t.data_ptr() + n * t.element_size()


def _view(t):
    """(storage address, offset, shape, stride, dtype) of a tensor: the memory it views."""
    try:
        t = _local(t)
        return (
            int(t.untyped_storage().data_ptr()),
            int(t.storage_offset()),
            tuple(t.shape),
            tuple(t.stride()),
            str(t.dtype),
        )
    except Exception:  # noqa: BLE001 - tensors without a plain storage
        return None


def _describe(t, graph_tensor, state_names):
    """What a tensor refers to in graph memory: ("state", name, offset, shape, stride, dtype) or
    ("graph", address, shape, stride, dtype); None outside graph memory."""
    try:
        if not t.is_cuda:
            return None
        t = _local(t)
        st = t.untyped_storage()
        name = state_names.get(int(st.data_ptr()))
        meta = (tuple(t.shape), tuple(t.stride()), str(t.dtype))
        if name is not None:
            return ("state", name, int(t.storage_offset())) + meta
        if graph_tensor(t):
            return ("graph", int(t.data_ptr())) + meta
    except Exception:  # noqa: BLE001 - tensors without a plain storage
        return None
    return None


class _Encoder:
    def __init__(self, before, in_window, state_names):
        self.before, self.in_window, self.state_names = before, in_window, state_names
        self.memo = {}  # id -> ("new", k): an object warmup made, encoded once
        self.made = 0
        self.tensors = []  # graph tensors the archive keeps, by position ("journal.<k>")
        self.problems = []
        self.left_out = {"transient": 0, "ignored": 0, "replayed": 0}
        self.replayed = {}  # id -> path: objects LOAD makes again before the journal
        self._keep = []  # objects whose identity the memo uses

    def value(self, v, path):
        """`v` at `path` as journal data; a value it cannot carry is a problem."""
        try:
            return self._enc(v, path, 0)
        except Unsupported as e:
            self.problems.append(f"{path_str(path)}: {e}")
            return ("unsupported",)

    def view(self, t, path):
        """The memory tensor `t` views now, as a tensor value (for its .data)."""
        try:
            return self._tensor(t.detach(), path)
        except Unsupported as e:
            self.problems.append(f"{path_str(path)}.data: {e}")
            return ("unsupported",)

    def _enc(self, v, path, depth):
        if depth > 32:
            raise Unsupported("nested too deep")
        if _plain(v):
            return ("v", v)
        if isinstance(v, torch.dtype):
            return ("dtype", str(v).removeprefix("torch."))
        if isinstance(v, torch.device):
            return ("device", str(v))
        oid = id(v)
        old = self.before.path.get(oid)
        if old is not None and self.before.objs.get(oid) is v:
            return ("ref", old)  # existed at the stage entry: the same object, by its path
        if oid in self.replayed:
            return ("ref", self.replayed[oid])  # made again at LOAD (the library replay)
        if oid in self.memo:
            return self.memo[oid]
        if _transient(v):
            raise Unsupported(f"a {type(v).__qualname__} made by warmup")
        pg = _pg_name(v)
        if pg is not None:
            return ("pg", pg)
        if isinstance(v, (types.FunctionType, types.BuiltinFunctionType, type)):
            if "<" in v.__qualname__:
                raise Unsupported(
                    f"a closure, lambda or local class {v.__qualname__} made by " f"warmup"
                )
            return ("function", v.__module__, v.__qualname__)  # a function or a class, by name
        if isinstance(v, enum.Enum) or (hasattr(type(v), "__members__") and hasattr(v, "name")):
            return ("enum", type(v).__module__, type(v).__qualname__, v.name)  # pybind11's too
        if isinstance(v, torch.Size):
            return ("size", list(v))
        if isinstance(v, types.MethodType):
            return ("method", self._enc(v.__self__, path, depth + 1), v.__func__.__name__)
        if type(v).__module__ == "builtins" and not isinstance(
            v, (tuple, list, set, frozenset, dict)
        ):
            raise Unsupported(f"a {type(v).__qualname__} made by warmup")
        k = self.made
        self.made += 1
        self.memo[oid] = ("new", k)
        self._keep.append(v)
        if isinstance(v, torch.Tensor):
            return ("made", k, self._tensor(v, path))
        cls = type(v)
        if cls is tuple:
            return ("made", k, ("tuple", [self._enc(x, path, depth + 1) for x in v]))
        if cls is list:
            return ("made", k, ("list", [self._enc(x, path, depth + 1) for x in v]))
        if cls in (set, frozenset):
            return ("made", k, (cls.__name__, [self._enc(x, path, depth + 1) for x in v]))
        if cls in (dict, collections.OrderedDict, collections.defaultdict):
            # keys by value, or objects (parameters) by their path; a defaultdict's factory too
            factory = getattr(v, "default_factory", None)
            items = [
                (self._enc(key, path, depth + 1), self._enc(x, path, depth + 1))
                for key, x in v.items()
            ]
            return (
                "made",
                k,
                (
                    "dict",
                    f"{cls.__module__}.{cls.__qualname__}",
                    items,
                    None if factory is None else self._enc(factory, path, depth + 1),
                ),
            )
        if hasattr(v, "_fields") and isinstance(v, tuple):  # a namedtuple
            return (
                "made",
                k,
                (
                    "namedtuple",
                    cls.__module__,
                    cls.__qualname__,
                    [self._enc(x, path, depth + 1) for x in v],
                ),
            )
        if isinstance(v, (tuple, list, set, frozenset, dict)):  # would come back as its base
            raise Unsupported(f"a {cls.__module__}.{cls.__qualname__} made by warmup")
        d = getattr(v, "__dict__", None)
        if d is None or getattr(cls, "__slots__", None) or "<" in cls.__qualname__:
            raise Unsupported(f"a {cls.__module__}.{cls.__qualname__} made by warmup")
        fields = [
            (name, self._enc(x, path + (("a", name),), depth + 1))
            for name, x in d.items()
            if not _transient(x)
        ]
        return ("made", k, ("object", cls.__module__, cls.__qualname__, fields))

    def _tensor(self, t, path):
        if type(t).__name__ == "DTensor":
            from torch.distributed.tensor import Replicate, Shard

            odd = [p for p in t.placements if type(p) not in (Shard, Replicate)]
            if odd:  # Partial holds a pending reduction, which Replicate would drop
                raise Unsupported(f"a DTensor placed as {odd[0]!r}, made by warmup")
            mesh = t.device_mesh
            old = self.before.path.get(id(mesh))
            if old is None:
                raise Unsupported("a DTensor whose mesh is not reachable from the roots")
            attrs = [
                (name, self._enc(x, path + (("a", name),), 1))
                for name, x in _tensor_fields(t)
                if not _transient(x)
            ]
            return (
                "dtensor",
                self._tensor(t._local_tensor, path),
                ("ref", old),
                [(type(p).__name__, getattr(p, "dim", None)) for p in t.placements],
                tuple(t.shape),
                tuple(t.stride()),
                t.requires_grad,
                attrs,
            )
        if type(t) not in (torch.Tensor, torch.nn.Parameter):
            raise Unsupported(f"a tensor of type {type(t).__qualname__} made by warmup")
        attrs = [
            (name, self._enc(x, path + (("a", name),), 1))
            for name, x in _tensor_fields(t)
            if not _transient(x)
        ]
        meta = (
            tuple(t.shape),
            tuple(t.stride()),
            str(t.dtype).removeprefix("torch."),
            isinstance(t, torch.nn.Parameter),
            t.requires_grad,
            attrs,
        )
        if t.numel() == 0:  # no memory to keep (a rank's empty shard)
            return ("empty", str(t.device)) + meta
        if not t.is_cuda:
            if t.numel() * t.element_size() > (1 << 20):
                raise Unsupported("a CPU tensor over 1 MiB made by warmup")
            dense = t.detach().clone()  # its values, laid out as t's are where t is dense
            data = torch.empty(0, dtype=torch.uint8).set_(dense.untyped_storage()).numpy()
            return ("cpu", data.tobytes(), tuple(dense.stride())) + meta
        name = self.state_names.get(int(t.untyped_storage().data_ptr()))
        if name is not None:
            return ("state", name, int(t.storage_offset())) + meta
        if self.in_window(t):
            self.tensors.append(t.detach())
            return ("graph", len(self.tensors) - 1) + meta
        raise Unsupported("a device tensor outside the window made by warmup")


def _tensor_fields(t) -> list:
    """A tensor's fields, as the walk sees them: its attributes, and a leaf's gradient (the
    pipeline's received activation keeps the gradient it sends back)."""
    out = list((getattr(t, "__dict__", None) or {}).items())
    if t.is_leaf and t.grad is not None:
        out.append(("grad", t.grad))
    return out


def _set_tensor_field(t, name, value):
    """The inverse of _tensor_fields(): an attribute goes into the tensor's dict (no setattr, so
    no property of the tensor's class runs), its gradient through `.grad`."""
    if name == "grad":
        t.grad = value
    else:
        vars(t)[name] = value


def _pg_name(v) -> Optional[str]:
    try:
        from torch.distributed import distributed_c10d as c10d

        if isinstance(v, c10d.ProcessGroup):
            return str(c10d._world.pg_names[v])
    except (ImportError, KeyError):
        pass
    return None


# ---------------------------------------------------------------- applying (LOAD)
class Applier:
    """LOAD: check the journal's paths before anything is mapped (check), then apply it (apply)
    and compare the references (verify), undoing it on a difference (undo)."""

    def __init__(self, journal: dict, model, state: dict):
        self.journal = journal
        self.model = model
        self.state = state  # {state name: this process's storage}
        self.undo_log = []

    def check(self) -> list:
        """Problems that keep the journal from being applied here, found without changing
        anything: a path it writes to or refers to that is missing or of another type, a process
        group, a class or a state storage that does not exist."""
        the_roots = roots(self.model)
        out = []
        for entry in self.journal["entries"]:
            path, ptype = entry[1], entry[2]
            try:
                obj = resolve(path, the_roots)
            except LookupError as e:
                out.append(f"{path_str(path)}: {e}")
                continue
            have = f"{type(obj).__module__}.{type(obj).__qualname__}"
            if have != ptype:
                out.append(f"{path_str(path)} is a {have}, SAVE's was a {ptype}")
                continue
            value = _written(entry)
            if value is not None:
                out += [
                    f"{path_str(path)}: {p}" for p in _check_value(value, the_roots, self.state)
                ]
        return out[:20]

    def apply(self, graph_tensor_at):
        """Apply the entries in order. graph_tensor_at(k): the k-th archived graph tensor (a view
        of the memory LOAD mapped). Every path the journal names, written to or referred to, is
        resolved first, before anything changes: an entry may replace what another entry's path
        leads to (warmup swapped two objects)."""
        the_roots = roots(self.model)
        bound = {p: resolve(p, the_roots) for p in self._paths()}
        dec = _Decoder(bound, graph_tensor_at, self.state)
        for entry in self.journal["entries"]:
            kind, path = entry[0], entry[1]
            obj = bound[path]
            if kind in ("data", "move"):
                self.undo_log.append(("data", obj, obj.data))
                new = dec._tensor(entry[3])
                if kind == "move":  # this process's own values (its checkpoint's) go along
                    _local(new).detach().copy_(_local(obj.data))
                obj.data = new
            elif kind == "fill":
                _items_of(obj, (dict, list, set))
                old = dict(obj) if isinstance(obj, dict) else list(obj)
                new = dec.value(entry[3])
                self.undo_log.append(("fill", obj, old))
                if isinstance(obj, list):
                    obj[:] = new
                else:
                    obj.clear()
                    obj.update(new)
            elif kind == "del":
                step = entry[3]
                self.undo_log.append(("set", obj, step, _get_or_absent(obj, *step)))
                _delete(obj, *step)
            else:
                step = entry[3]
                self.undo_log.append(("set", obj, step, _get_or_absent(obj, *step)))
                _set(obj, step[0], step[1], dec.value(entry[4]))

    def _paths(self) -> set:
        """Every path the entries write to or refer to."""
        out = set()

        def refs(v):
            if isinstance(v, tuple) and v and v[0] == "ref":
                out.add(v[1])
            elif isinstance(v, (tuple, list)):
                for x in v:
                    refs(x)

        for entry in self.journal["entries"]:
            out.add(entry[1])
            refs(_written(entry) or ())
        return out

    def undo(self):
        """Undo what apply() changed, in reverse order."""
        for rec in reversed(self.undo_log):
            if rec[0] == "data":
                rec[1].data = rec[2]
            elif rec[0] == "fill":
                obj, old = rec[1], rec[2]
                if isinstance(obj, list):
                    obj[:] = old
                else:
                    obj.clear()
                    obj.update(old)
            else:
                obj, step, old = rec[1], rec[2], rec[3]
                if old is _ABSENT:
                    try:
                        _delete(obj, *step)
                    except (KeyError, AttributeError):
                        pass
                else:
                    _set(obj, step[0], step[1], old)
        self.undo_log = []

    def verify(self, graph_tensor, state_names) -> list:
        """The reference check: every path that refers to graph memory at SAVE's end of the
        capture refers to the same here, and every alias reaches the same object as its first
        path. Differences, at most 10."""
        the_roots = roots(self.model)
        snap = Snapshot(the_roots, set())
        here = {
            path_str(p): d
            for p, t in snap.edges
            for d in [_describe(t, graph_tensor, state_names)]
            if d is not None
        }
        out = []
        for path, want in self.journal["references"].items():
            have = here.get(path)
            if have != tuple(want):
                out.append(f"{path}: refers to {have}, at SAVE to {tuple(want)}")
        for path, first in self.journal["aliases"]:
            obj = _at(path, the_roots)
            if obj is _ABSENT or obj is not _at(first, the_roots):
                out.append(f"{path_str(path)}: not the object at {path_str(first)}, as at SAVE")
        return out[:10]


def _written(entry):
    """The value an entry writes: (kind, path, type, step, value) for "set", (kind, path, type,
    value) for "fill", "data" and "move"; a "del" writes none."""
    return entry[4] if entry[0] == "set" else None if entry[0] == "del" else entry[3]


def _check_value(v, the_roots, state) -> list:
    kind = v[0]
    if kind == "ref":
        try:
            resolve(v[1], the_roots)
        except LookupError as e:
            return [f"refers to {path_str(v[1])}: {e}"]
        return []
    if kind == "pg":
        from megatron.core.full_cuda_graph_persist import _process_groups_by_name

        return [] if v[1] in _process_groups_by_name() else [f"no process group {v[1]!r}"]
    if kind in ("enum", "function", "dtype"):
        try:
            if kind == "enum":
                _enum_member(v[1], v[2], v[3])
            elif kind == "function":
                _named(v[1], v[2], kind)
            else:
                _dtype(v[1])
        except (ImportError, AttributeError, ValueError) as e:
            return [f"{kind} {v[1:]}: {e}"]
        return []
    if kind == "method":
        return _check_value(v[1], the_roots, state)
    if kind == "made":
        return _check_value(v[2], the_roots, state)
    if kind in ("tuple", "list", "set", "frozenset"):
        return [p for x in v[1] for p in _check_value(x, the_roots, state)]
    if kind == "dict":  # its keys and values, and a defaultdict's factory
        out = [] if v[1] in _DICT_TYPES else [f"a dict of type {v[1]}: the journal makes none"]
        values = [x for item in v[2] for x in item] + ([v[3]] if v[3] is not None else [])
        return out + [p for x in values for p in _check_value(x, the_roots, state)]
    if kind in ("namedtuple", "object"):
        out = []
        try:
            _named(v[1], v[2], kind)
        except (ImportError, AttributeError, ValueError) as e:
            out.append(f"{v[1]}.{v[2]}: {e}")
        items = v[3] if kind == "namedtuple" else [x for _, x in v[3]]
        return out + [p for x in items for p in _check_value(x, the_roots, state)]
    if kind == "dtensor":
        return _check_value(v[1], the_roots, state) + _check_value(v[2], the_roots, state)
    if kind == "state" and v[1] not in state:
        return [f"no state storage {v[1]!r}"]
    return []


def _import_name(module, qualname):
    obj = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


# The dict types the journal makes (_Encoder: other subclasses refuse the archive).
_DICT_TYPES = {
    "builtins.dict": dict,
    "collections.OrderedDict": collections.OrderedDict,
    "collections.defaultdict": collections.defaultdict,
}


def _named(module, qualname, kind):
    """The function or class `module`.`qualname`, if it is what the journal records of a value of
    this kind: "function" (anything callable), "namedtuple" (a namedtuple class), "object" or
    "enum" (a class; an enum's has members). Looking it up imports its module; nothing it names
    is called."""
    obj = _import_name(module, qualname)
    if kind == "function":
        ok = callable(obj)
    elif kind == "namedtuple":
        ok = isinstance(obj, type) and issubclass(obj, tuple) and hasattr(obj, "_fields")
    elif kind == "enum":
        ok = isinstance(obj, type) and isinstance(
            getattr(obj, "__members__", None), collections.abc.Mapping
        )
    else:
        ok = isinstance(obj, type)
    if not ok:
        raise ValueError(f"{module}.{qualname} is not what a journal value of kind {kind} names")
    return obj


def _enum_member(module, qualname, name):
    members = _named(module, qualname, "enum").__members__
    if name not in members:
        raise ValueError(f"{module}.{qualname} has no member {name!r}")
    return members[name]


def _dtype(name):
    dtype = getattr(torch, name, None) if isinstance(name, str) else None
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"torch has no dtype {name!r}")
    return dtype


def to_data(value):
    """(kind, payload) for cgreuse's codec (its `other`) of a value of the journal that plain data
    does not have: a dtype or an enum member, as a dict key on a path."""
    if isinstance(value, torch.dtype):
        return "dtype", str(value).removeprefix("torch.")
    if isinstance(value, enum.Enum):
        return "enum", [type(value).__module__, type(value).__qualname__, value.name]
    raise TypeError(f"the journal has no plain data for a {type(value).__qualname__}")


def from_data(kind, payload):
    """The value that to_data() wrote as (kind, payload)."""
    if kind == "dtype":
        return _dtype(payload)
    if kind == "enum" and isinstance(payload, list) and len(payload) == 3:
        return _enum_member(*payload)
    raise ValueError(f"no journal value of kind {kind!r}")


class _Decoder:
    def __init__(self, bound, graph_tensor_at, state):
        self.bound, self.graph_tensor_at, self.state = bound, graph_tensor_at, state
        self.made = {}

    def value(self, v):
        """The value that journal data `v` stands for."""
        kind = v[0]
        if kind == "v":
            return v[1]
        if kind == "dtype":
            return _dtype(v[1])
        if kind == "device":
            return torch.device(v[1])
        if kind == "size":
            return torch.Size(v[1])
        if kind == "ref":
            return self.bound[v[1]]  # resolved before any entry was applied
        if kind == "new":
            return self.made[v[1]]
        if kind == "pg":
            from megatron.core.full_cuda_graph_persist import _pg_by_name

            return _pg_by_name(v[1])
        if kind == "enum":
            return _enum_member(v[1], v[2], v[3])
        if kind == "function":
            return _named(v[1], v[2], "function")
        if kind == "method":
            return getattr(self.value(v[1]), v[2])
        if kind == "made":
            return self._made(v[1], v[2])
        if kind == "tuple":
            return tuple(self.value(x) for x in v[1])
        if kind == "list":
            return [self.value(x) for x in v[1]]
        if kind in ("set", "frozenset"):
            return (set if kind == "set" else frozenset)(self.value(x) for x in v[1])
        raise ValueError(f"cannot decode a journal value of kind {kind!r}")

    def _made(self, k, body):
        kind = body[0]
        if kind == "dict":  # a dict, an OrderedDict or a defaultdict (with its factory)
            cls = _DICT_TYPES.get(body[1])
            if cls is None or (body[3] is not None and cls is not collections.defaultdict):
                raise ValueError(f"the journal makes no dict of type {body[1]}")
            out = cls() if body[3] is None else cls(self.value(body[3]))
            self.made[k] = out
            for a, b in body[2]:
                out[self.value(a)] = self.value(b)
            return out
        if kind == "list":
            out = []
            self.made[k] = out
            out.extend(self.value(x) for x in body[1])
            return out
        if kind in ("set", "frozenset"):
            out = set(self.value(x) for x in body[1])
            out = out if kind == "set" else frozenset(out)
            self.made[k] = out
            return out
        if kind == "tuple":
            out = tuple(self.value(x) for x in body[1])
            self.made[k] = out
            return out
        if kind == "namedtuple":  # its class is not called
            cls = _named(body[1], body[2], "namedtuple")
            out = tuple.__new__(cls, [self.value(x) for x in body[3]])
            self.made[k] = out
            return out
        if kind == "object":  # made without calling its class, its fields put in its dict
            out = object.__new__(_named(body[1], body[2], "object"))
            self.made[k] = out
            for name, x in body[3]:
                vars(out)[name] = self.value(x)
            return out
        out = self._tensor(body)
        self.made[k] = out
        return out

    def _tensor(self, body):
        kind = body[0]
        if kind == "dtensor":
            from torch.distributed.tensor import DTensor, Replicate, Shard

            local = self._tensor(body[1])
            mesh = self.value(body[2])
            placements = [Shard(d) if name == "Shard" else Replicate() for name, d in body[3]]
            out = DTensor.from_local(
                local, mesh, placements, run_check=False, shape=body[4], stride=body[5]
            )
            out.requires_grad_(body[6])
            for name, x in body[7]:
                _set_tensor_field(out, name, self.value(x))
            return out
        sizes, strides, dtype, is_param, requires_grad, attrs = body[-6:]
        dtype = _dtype(dtype)
        if kind == "empty":
            t = torch.empty_strided(sizes, strides, dtype=dtype, device=body[1])
        elif kind == "cpu":  # its bytes, laid out with these strides (body[2])
            t = torch.frombuffer(bytearray(body[1]), dtype=torch.uint8).view(dtype)
            t = t.as_strided(sizes, body[2]).clone()
        elif kind == "state":
            st = self.state[body[1]]
            t = torch.empty(0, dtype=dtype, device=st.device).set_(st, body[2], sizes, strides)
        else:
            t = self.graph_tensor_at(body[1])  # the archived view: these sizes and strides
        if is_param:
            t = torch.nn.Parameter(t, requires_grad=requires_grad)
        elif requires_grad:
            t.requires_grad_(True)
        for name, x in attrs:
            _set_tensor_field(t, name, self.value(x))
        return t
