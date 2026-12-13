# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Persistence (SAVE/LOAD) of full-iteration CUDA graphs: the calls Megatron makes, and what the
backend (full_cuda_graph_cgreuse.py) shares with the rest of Megatron.

``--cuda-graph-impl full_iteration`` captures one CUDA graph per rank for the whole
forward-backward iteration, after ``cuda_graph_warmup_steps`` eager iterations. With
``--cuda-graph-persist-mode save`` a job also archives the graph; with ``load`` a later job skips
warmup and capture and runs the archived graph; ``auto`` loads a matching archive if there is one
and else captures and saves. The cgreuse runtime (``cgreuse/``) saves and rebuilds the graphs.

This module holds:

* the entry points: init_persistence(), get_persistence(), note_checkpoint(), note_step() and
  reference_pending();
* what decides whether an archive matches: the fingerprint fields (select_fingerprint_fields(),
  fingerprint_matches()), env_info() and the source digest;
* names for memory and state that do not depend on where they live: named_tensor_storages(),
  named_generator_states() and the process groups by name;
* the recorder of the library constructors that warmup runs (EagerInitRecorder), and their replay;
* flatten_struct() and unflatten_struct(), for graph results and static inputs.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import logging
import os
import platform
import re
import sys
import threading
import types
from typing import Any, Callable, Iterable, Optional

import torch

logger = logging.getLogger(__name__)


class PersistError(RuntimeError):
    """Persistence cannot be used for this job or stage."""


_PERSISTENCE = None


# ------------------------------------------------------------------------------- entry points


def init_persistence(args):
    """Create the singleton from parsed args (idempotent)."""
    global _PERSISTENCE
    if _PERSISTENCE is None:
        from megatron.core.full_cuda_graph_cgreuse import CgreusePersistence

        _PERSISTENCE = CgreusePersistence(args)
        if _PERSISTENCE.enabled:  # the fingerprint's code digest, read while the model is built
            threading.Thread(target=_source_digest, name="fullcg-digest", daemon=True).start()
    return _PERSISTENCE


def get_persistence():
    """Return the singleton if persistence is enabled, else None."""
    if _PERSISTENCE is not None and _PERSISTENCE.enabled:
        return _PERSISTENCE
    return None


def note_checkpoint(iteration: int, save_dir: Optional[str]) -> None:
    """Megatron's training loop saved a checkpoint of `iteration` into `save_dir` (the backend
    writes the next step's loss and grad norm next to it, for the first-step check)."""
    persist = get_persistence()
    if persist is not None:
        persist.on_checkpoint(iteration, save_dir)


def note_step(iteration: int, losses: Optional[dict], grad_norm) -> None:
    """Megatron's training loop, after each step (`iteration` steps done): the first-step check."""
    persist = get_persistence()
    if persist is not None:
        persist.after_step(iteration, losses, grad_norm)


def reference_pending(iteration: int) -> bool:
    """Whether the backend waits for the step after the checkpoint of `iteration`, its first-step
    reference: a training loop that stops right after saving it runs that step."""
    persist = get_persistence()
    return persist is not None and persist.reference_pending(iteration)


# ---------------------------------------------------------------- what an archive must match


def env_info() -> dict:
    """The software, the GPU and the code: part of the fingerprint."""
    info = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
    }
    try:
        info["nccl"] = ".".join(str(x) for x in torch.cuda.nccl.version())
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(torch.cuda.current_device())
            info["gpu"] = f"{p.name} sm{p.major}{p.minor}"
    except Exception:
        pass
    for mod in ("transformer_engine", "megatron.core"):
        try:
            m = __import__(mod, fromlist=["__version__"])
            info[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            pass
    info["code"] = _source_digest()
    return info


@functools.lru_cache(maxsize=1)
def _source_digest() -> str:
    """A digest of the code a graph comes from: megatron/core and megatron/training, the entry
    script, and the cgreuse runtime where it can be imported (its Python and C++ sources). Part of
    the fingerprint, since a local edit changes no version string: an archive of other code never
    matches. Paths count relative to their source tree, so another checkout of the same code
    matches (and an installed cgreuse package, whose C++ sources are in its csrc/, matches its
    source tree). Read once per process."""
    import importlib.util

    import megatron.core

    pkg = os.path.dirname(os.path.dirname(os.path.abspath(megatron.core.__file__)))
    trees = [("core", os.path.join(pkg, "core")), ("training", os.path.join(pkg, "training"))]
    csrc = None
    spec = importlib.util.find_spec("cgreuse")
    if spec is not None and spec.origin:  # .../cgreuse/__init__.py
        cg = os.path.dirname(os.path.abspath(spec.origin))
        csrc = os.path.join(cg, "csrc")  # installed; else <cgreuse>/csrc next to python/cgreuse
        if not os.path.isdir(csrc):
            csrc = os.path.normpath(os.path.join(cg, "..", "..", "csrc"))
        trees += [("python/cgreuse", cg), ("csrc", csrc)]
    files = []
    for name, tree in trees:
        for d, dirs, names in os.walk(tree):
            dirs[:] = sorted(x for x in dirs if os.path.join(d, x) != csrc)
            files += [
                (os.path.join(name, os.path.relpath(os.path.join(d, n), tree)), os.path.join(d, n))
                for n in sorted(names)
                if n.endswith((".py", ".cpp", ".cu", ".h"))
            ]
    main = getattr(sys.modules.get("__main__"), "__file__", None)
    if main:
        files.append((os.path.basename(main), main))
    h = hashlib.sha256()
    for name, path in files:
        with open(path, "rb") as f:
            h.update(name.encode() + b"\0" + f.read())
    return h.hexdigest()[:16]


# Anything whose value legitimately differs between SAVE and LOAD runs of the *same* job config
# must be excluded: paths, ranks/addresses, timing, logging, checkpoint bookkeeping, seeds
# (seeds affect RNG contents, not graph structure; RNG is rebound at LOAD), and optimizer
# hyper-parameters / schedules (applied outside the captured graph). Whole-key regexes rather than
# substrings so that e.g. ``moe_router_load_balancing_type`` (contains "load") is kept.
FINGERPRINT_DENY_REGEXES = (
    (
        r"^(load|save|pretrained_checkpoint|finetune|no_load_.*|no_save_.*|load_.*|save_.*"
        r"|ckpt_.*|.*_ckpt.*|.*checkpoint.*)$"
    ),
    (
        r"^(.*_dir|.*_path|.*_paths|.*_file|split|data_.*|.*_data_.*|mock_data|tokenizer_model"
        r"|.*_tokenizer)$"
    ),
    (
        r"^(tensorboard.*|wandb.*|log_.*|.*_log.*|one_logger.*|timing_.*|.*_timer.*|profile.*"
        r"|nsys.*|use_pytorch_profiler|record_memory_history|memory_snapshot_path)$"
    ),
    (
        r"^(rank|local_rank|world_size|node_rank|master_.*|.*_port|.*_addr|.*_backend"
        r"|.*_timeout.*|.*_timeout)$"
    ),
    (
        r"^(.*_interval|exit_.*|iteration|curr_iteration|consumed_.*|skipped_.*|train_iters"
        r"|train_samples|eval_iters|eval_interval|.*_warmup_samples|.*_warmup_iters"
        r"|.*_warmup_fraction|.*_warmup_init|num_floating_point_operations_.*)$"
    ),
    r"^(seed|.*_seed|data_parallel_random_init)$",
    (
        r"^(lr|min_lr|lr_.*|weight_decay.*|start_weight_decay|end_weight_decay|clip_grad"
        r"|adam_.*|sgd_momentum|.*_lr_mult|loss_scale.*|initial_loss_scale|min_loss_scale"
        r"|hysteresis)$"
    ),
    (
        r"^(num_workers|straggler.*|.*_signal.*|async_.*|yaml_cfg|app_tag_run_.*|job_name"
        r"|rerun_.*|error_injection.*|kill_switch_file)$"
    ),
    r"^(cuda_graph_persist_.*|cuda_graph_archive_dir|inprocess_.*|enable_.*_restart)$",
    r"^(override_opt_param_scheduler|use_checkpoint_opt_param_scheduler)$",
)
_FINGERPRINT_DENY = tuple(re.compile(r) for r in FINGERPRINT_DENY_REGEXES)

# Kept even if a deny regex matches (they change graph structure / allocation sizes).
FINGERPRINT_FORCE_INCLUDE = (
    "seq_length",
    "micro_batch_size",
    "global_batch_size",
    "tensor_model_parallel_size",
    "pipeline_model_parallel_size",
    "virtual_pipeline_model_parallel_size",
    "context_parallel_size",
    "expert_model_parallel_size",
    "expert_tensor_parallel_size",
    "data_parallel_size",
    "num_layers",
    "hidden_size",
    "num_attention_heads",
    "num_experts",
    "moe_router_topk",
    "moe_router_load_balancing_type",
    "moe_token_dispatcher_type",
    "moe_flex_dispatcher_backend",
    "attention_backend",
    "fp8",
    "fp8_recipe",
    "fp8_format",
    "fp4",
    "bf16",
    "fp16",
    "optimizer",
    "use_distributed_optimizer",
    "cuda_graph_impl",
    "cuda_graph_warmup_steps",
    "deterministic_mode",
    "attention_dropout",
    "hidden_dropout",
)


def _is_json_scalar(v: Any) -> bool:
    return v is None or isinstance(v, (bool, int, float, str))


def is_fingerprint_denied(key: str) -> bool:
    """Whether the argument `key` is left out of the fingerprint."""
    return any(r.match(key) for r in _FINGERPRINT_DENY)


def select_fingerprint_fields(
    args_dict: dict, force_include: Iterable[str] = FINGERPRINT_FORCE_INCLUDE
) -> dict:
    """Pick the subset of ``vars(args)`` that determines graph structure/addresses.

    Values are coerced to JSON-friendly representations (``repr`` for anything exotic).
    """
    force = set(force_include)
    out = {}
    for k in sorted(args_dict):
        if k.startswith("_"):
            continue
        if k not in force and is_fingerprint_denied(k):
            continue
        v = args_dict[k]
        if _is_json_scalar(v):
            out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = [x if _is_json_scalar(x) else repr(x) for x in v]
        elif isinstance(v, dict):
            out[k] = {str(kk): (vv if _is_json_scalar(vv) else repr(vv)) for kk, vv in v.items()}
        else:
            out[k] = repr(v)
    return out


def fingerprint_matches(saved_fields: dict, current_fields: dict) -> list[str]:
    """Differences between an archive's recorded fingerprint fields and the current ones.

    Both sides are re-filtered with the *current* deny list, so excluding another
    run-dependent field later does not invalidate archives written before the change.
    """
    a = select_fingerprint_fields(saved_fields)
    b = select_fingerprint_fields(current_fields)
    return diff_fingerprint_fields(a, b) if a != b else []


def diff_fingerprint_fields(saved: dict, current: dict, max_items: int = 20) -> list[str]:
    """Human-readable list of differing keys (for fail-open diagnostics)."""
    diffs = []
    for k in sorted(set(saved) | set(current)):
        if saved.get(k, "<missing>") != current.get(k, "<missing>"):
            diffs.append(
                f"{k}: saved={saved.get(k, '<missing>')!r} current={current.get(k, '<missing>')!r}"
            )
            if len(diffs) >= max_items:
                diffs.append("...")
                break
    return diffs


# ------------------------------------------------------------ results and static inputs

_SCALAR_TYPES = (bool, int, float, str)


def flatten_struct(obj: Any, is_tensor: Callable[[Any], bool], tensors: Optional[list] = None):
    """Flatten a nested (list/tuple/dict) structure into a JSON schema plus a flat tensor list.

    The forward_backward_func result and StaticBufferLoader buffers are nested containers of
    CUDA tensors and plain Python scalars: the archive keeps the container layout in ``schema``
    and the tensors as a flat list.

    Returns:
        (schema, tensors) where ``schema`` is JSON-serializable and ``tensors`` is the flat list
        (appended to if provided).
    """
    if tensors is None:
        tensors = []
    if is_tensor(obj):
        idx = len(tensors)
        tensors.append(obj)
        return {"t": "tensor", "i": idx}, tensors
    if obj is None:
        return {"t": "none"}, tensors
    if isinstance(obj, _SCALAR_TYPES):
        return {"t": "scalar", "v": obj, "py": type(obj).__name__}, tensors
    if isinstance(obj, (list, tuple)):
        items = []
        for item in obj:
            sch, tensors = flatten_struct(item, is_tensor, tensors)
            items.append(sch)
        return {"t": "list" if isinstance(obj, list) else "tuple", "items": items}, tensors
    if isinstance(obj, dict):
        keys, items = [], []
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Only str dict keys are supported in graph results, got {type(k)}")
            sch, tensors = flatten_struct(v, is_tensor, tensors)
            keys.append(k)
            items.append(sch)
        return {"t": "dict", "keys": keys, "items": items}, tensors
    raise TypeError(
        f"Unsupported object of type {type(obj)} in CUDA graph result/static buffers. "
        "Only tensors, None, bool/int/float/str and list/tuple/dict containers can be persisted."
    )


def unflatten_struct(schema: dict, tensors: list) -> Any:
    """Inverse of :func:`flatten_struct`."""
    kind = schema["t"]
    if kind == "tensor":
        return tensors[schema["i"]]
    if kind == "none":
        return None
    if kind == "scalar":
        v = schema["v"]
        py = schema.get("py")
        if py == "bool":
            return bool(v)
        if py == "int":
            return int(v)
        if py == "float":
            return float(v)
        return v
    if kind in ("list", "tuple"):
        items = [unflatten_struct(s, tensors) for s in schema["items"]]
        return items if kind == "list" else tuple(items)
    if kind == "dict":
        return {k: unflatten_struct(s, tensors) for k, s in zip(schema["keys"], schema["items"])}
    raise ValueError(f"Unknown schema node type {kind!r}")


def count_tensors(schema: dict) -> int:
    """Number of tensor leaves referenced by a schema."""
    kind = schema["t"]
    if kind == "tensor":
        return 1
    if kind in ("list", "tuple", "dict"):
        return sum(count_tensors(s) for s in schema["items"])
    return 0


# ------------------------------------------------------- memory and state by name

# Plain objects whose attributes named_tensor_storages() follows (by the module of their class).
_NAMED_WALK_PACKAGES = ("megatron", "transformer_engine", "torch.optim", "apex")


def named_tensor_storages(
    roots: dict,
    device_only: bool = True,
    max_depth: Optional[int] = None,
    keep: Optional[list] = None,
    dtensor_local: bool = False,
) -> dict[int, tuple[str, int]]:
    """{storage address: (name, nbytes)} of the tensors reachable from ``roots`` ({name: object}).

    Names identify memory independently of where the allocator put it: SAVE records them for
    the blocks its graph references, LOAD finds the same buffers by name in its own layout
    (pointer relocation). Deterministic: roots in the given order, nn.Module trees by
    named_modules(), attribute dicts, dicts and lists in insertion order (depth first); a storage
    keeps the first name it is reached by. Follows Python attributes of tensors (main_grad on
    parameters), bound methods (``__self__``: the optimizer behind ``config.grad_scale_func``),
    tensor class attributes of classes given as roots, and plain objects from megatron /
    transformer_engine / torch.optim / apex; nothing else (no sets, functions, process groups,
    foreign objects). ``max_depth``: steps from a root (a module's whole tree is one), None for no
    limit. ``keep``: a list that receives each named storage, which keeps its memory allocated as
    long as the list holds it. ``dtensor_local``: a DTensor (Megatron-FSDP's sharded parameters
    and buffers) names the storage of its local tensor (a DTensor has no plain storage of its own).
    """
    out: dict[int, tuple[str, int]] = {}
    seen: set[int] = set()

    def record(t, name):
        try:
            if dtensor_local:
                t = getattr(t, "_local_tensor", t)
            if device_only and not t.is_cuda:
                return
            storage = t.untyped_storage()
            ptr = int(storage.data_ptr())
            if ptr and ptr not in out:
                out[ptr] = (name, int(storage.nbytes()))
                if keep is not None:
                    keep.append(storage)
        except Exception:  # noqa: BLE001 - tensors without a plain storage
            pass

    def children(obj, name, depth):
        """What `obj` leads to, as (object, name, depth), lazily: a module's submodules are
        claimed only when reached, as a recursive walk would."""
        if isinstance(obj, torch.Tensor):
            record(obj, name)
            for key, value in (getattr(obj, "__dict__", None) or {}).items():
                yield value, f"{name}.{key}", depth + 1
            if isinstance(obj, torch.nn.Parameter):
                yield obj.grad, f"{name}.grad", depth + 1
        elif isinstance(obj, torch.nn.Module):
            for mname, mod in obj.named_modules():
                if mod is not obj:
                    if id(mod) in seen:
                        continue
                    seen.add(id(mod))
                prefix = f"{name}.{mname}" if mname else name
                for key, value in vars(mod).items():
                    if key != "_modules":
                        yield value, f"{prefix}.{key}", depth + 1
        elif isinstance(obj, types.MethodType):
            yield obj.__self__, f"{name}.__self__", depth + 1
        elif isinstance(obj, dict):
            for i, (key, value) in enumerate(list(obj.items())):
                label = key if isinstance(key, (str, int)) else f"#{i}"
                yield value, f"{name}[{label}]", depth + 1
        elif isinstance(obj, (list, tuple)):
            for i, value in enumerate(obj):
                yield value, f"{name}[{i}]", depth + 1
        elif isinstance(obj, type):
            for key, value in list(vars(obj).items()):
                if isinstance(value, torch.Tensor):
                    yield value, f"{name}.{key}", depth + 1
        else:
            module = getattr(type(obj), "__module__", "") or ""
            if module.startswith(_NAMED_WALK_PACKAGES) and hasattr(obj, "__dict__"):
                for key, value in list(vars(obj).items()):
                    yield value, f"{name}.{key}", depth + 1

    # Depth first without recursion (a long chain of objects cannot exceed Python's stack).
    stack = [iter([(root, root_name, 0) for root_name, root in roots.items()])]
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
            continue
        obj, name, depth = item
        if (
            obj is None
            or (max_depth is not None and depth > max_depth)
            or isinstance(obj, (str, bytes, int, float, bool))
        ):
            continue
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        stack.append(children(obj, name, depth))
    return out


def named_generator_states() -> dict[str, Any]:
    """{name: generator} for everything FullCudaGraphWrapper registers with the graph."""
    states: dict[str, Any] = {}
    try:
        dev = torch.cuda.current_device()
        states["default"] = torch.cuda.default_generators[dev]
    except Exception:
        pass
    try:
        from megatron.core.tensor_parallel.random import get_all_rng_states

        for name, st in get_all_rng_states().items():
            states[str(name)] = st
    except Exception:
        pass
    return states


def _process_groups_by_name() -> dict:
    """{group name: ProcessGroup} for every process group of this rank. Names are assigned in
    creation order, which is the same in SAVE and LOAD runs of one configuration."""
    import torch.distributed.distributed_c10d as c10d

    world = c10d._world
    return {name: pg for pg, name in world.pg_names.items() if pg in world.pg_map}


def _process_group_name(group) -> Optional[str]:
    """The name of ``group`` in torch's registry (see _process_groups_by_name()), or None. Each
    group has its own name, also groups with the same ranks (such as the expert-parallel and
    data-parallel groups of a run with EP = DP), which have communicators of their own."""
    import torch.distributed.distributed_c10d as c10d

    return c10d._world.pg_names.get(group)


def _pg_by_name(name: Optional[str]):
    if name is None:
        return None
    group = _process_groups_by_name().get(name)
    if group is None:
        raise PersistError(f"this run has no process group named {name!r}")
    return group


# ------------------------------------------------- library constructors that warmup runs

# (module path, function name, module-level singleton the function (re)creates). Constructors of
# comm buffers that are created lazily on the first dispatch. A call is recorded only when it
# actually replaced the singleton: get_buffer() runs on every DeepEP dispatch/combine. Extend
# when a new backend appears.
EAGER_INIT_TARGETS = (
    ("megatron.core.transformer.moe.fused_a2a", "init_hybrid_ep_buffer", "_hybrid_ep_buffer"),
    ("megatron.core.transformer.moe.fused_a2a", "get_buffer", "_buffer"),
)

# Methods that can free and re-create a comm buffer after its constructor ran: HybridEP's
# dispatch calls update_template_config() every time, and when the per-call kernel config needs
# more than the constructor sized, runtime.update_buffer() re-allocates every buffer and
# re-exchanges the fabric handles with the peers. (class module, class, method, (module,
# attribute) of the singleton the method is called on, attribute of the object whose method
# reports a re-allocation by returning True, that method). A recorded call is replayed on the
# singleton right after the constructor, so the warmup dispatches find the buffers grown.
EAGER_GROW_TARGETS = (
    (
        "deep_ep.hybrid_ep_buffer",
        "HybridEPBuffer",
        "update_template_config",
        ("megatron.core.transformer.moe.fused_a2a", "_hybrid_ep_buffer"),
        "runtime",
        "update_buffer",
    ),
)


def _jsonable_arg(v):
    if isinstance(v, torch.distributed.ProcessGroup):
        name = _process_group_name(v)
        if name is None:
            raise PersistError("a library constructor's process group has no name")
        return {"__group__": name}
    if isinstance(v, torch.dtype):
        return {"__dtype__": str(v)}
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    raise PersistError(f"cannot record eager-init argument of type {type(v)}")


def _restore_arg(v):
    if isinstance(v, dict) and "__group__" in v:
        return _pg_by_name(v["__group__"])
    if isinstance(v, dict) and "__dtype__" in v:
        return getattr(torch, v["__dtype__"].split(".")[-1])
    return v


def _bound_kwargs(sig: inspect.Signature, args, kwargs, skip_first: bool = False) -> dict:
    """Arguments of a call as one keyword dict (``**kwargs`` of the callee merged in)."""
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    out = {}
    for i, (name, value) in enumerate(bound.arguments.items()):
        kind = sig.parameters[name].kind
        if skip_first and i == 0:
            continue
        if kind is inspect.Parameter.VAR_KEYWORD:
            out.update(value)
        elif kind is inspect.Parameter.VAR_POSITIONAL:
            if value:
                raise PersistError("cannot record positional *args")
        else:
            out[name] = value
    return out


class EagerInitRecorder:
    """Wrap lazily-called comm-buffer constructors and record the calls that create a buffer
    (and the calls that later re-allocate it, see ``EAGER_GROW_TARGETS``)."""

    def __init__(self):
        self.calls: list[dict] = []
        # A buffer (re-)allocation that could not be recorded: LOAD could not reproduce it.
        self.errors: list[str] = []
        self._installed: list[tuple[Any, str, Any]] = []

    def install(self):
        """Wrap the library constructors that warmup runs, to record their calls."""
        for mod_name, fn_name, singleton in EAGER_INIT_TARGETS:
            try:
                mod = importlib.import_module(mod_name)
            except Exception:  # noqa: BLE001
                continue
            orig = getattr(mod, fn_name, None)
            if orig is None:
                continue
            setattr(mod, fn_name, self._wrap(mod, mod_name, fn_name, singleton, orig))
            self._installed.append((mod, fn_name, orig))
        for cls_mod, cls_name, method, singleton, probe_attr, probe_method in EAGER_GROW_TARGETS:
            try:
                cls = getattr(importlib.import_module(cls_mod), cls_name)
            except Exception:  # noqa: BLE001
                continue
            orig = cls.__dict__.get(method)
            if orig is None:
                continue
            wrapped = self._wrap_grow(cls_name, method, singleton, probe_attr, probe_method, orig)
            setattr(cls, method, wrapped)
            self._installed.append((cls, method, orig))

    def _wrap_grow(self, cls_name, method, singleton, probe_attr, probe_method, orig):
        sig = inspect.signature(orig)
        recorder = self

        @functools.wraps(orig)
        def wrapper(obj, *args, **kwargs):
            target = getattr(obj, probe_attr)
            grew = []

            class _Probe:  # forwards everything; notes whether probe_method re-allocated
                def __getattr__(self, name):
                    return getattr(target, name)

            def probe(*a, **kw):
                r = getattr(target, probe_method)(*a, **kw)
                grew.append(bool(r))
                return r

            proxy = _Probe()
            setattr(proxy, probe_method, probe)
            setattr(obj, probe_attr, proxy)
            try:
                out = orig(obj, *args, **kwargs)
            finally:
                setattr(obj, probe_attr, target)
            if not any(grew):
                return out
            what = f"{cls_name}.{method}"
            mod_name, attr = singleton
            try:
                if getattr(importlib.import_module(mod_name), attr, None) is not obj:
                    raise PersistError(f"called on an object other than {mod_name}.{attr}")
                recorder.calls.append(
                    {
                        "module": mod_name,
                        "object": attr,
                        "method": method,
                        "kwargs": {
                            k: _jsonable_arg(v)
                            for k, v in _bound_kwargs(sig, (obj, *args), kwargs, True).items()
                        },
                    }
                )
                logger.info("[fullcg-persist] %s re-allocated the comm buffers; recorded", what)
            except Exception as e:  # noqa: BLE001
                recorder.errors.append(f"{what} re-allocated comm buffers, not recordable: {e}")
                logger.warning("[fullcg-persist] %s", recorder.errors[-1])
            return out

        return wrapper

    def _wrap(self, mod, mod_name, fn_name, singleton, orig):
        sig = inspect.signature(orig)
        recorder = self

        @functools.wraps(orig)
        def wrapper(*args, **kwargs):
            before = getattr(mod, singleton, None)
            out = orig(*args, **kwargs)
            if getattr(mod, singleton, None) is before:
                return out  # singleton reused: nothing was allocated
            try:
                recorder.calls.append(
                    {
                        "module": mod_name,
                        "function": fn_name,
                        "kwargs": {
                            k: _jsonable_arg(v) for k, v in _bound_kwargs(sig, args, kwargs).items()
                        },
                    }
                )
            except Exception as e:  # noqa: BLE001
                recorder.errors.append(f"could not record {mod_name}.{fn_name}: {e}")
                logger.warning("[fullcg-persist] %s", recorder.errors[-1])
            return out

        return wrapper

    def uninstall(self):
        """Restore the wrapped constructors."""
        for mod, fn_name, orig in self._installed:
            setattr(mod, fn_name, orig)
        self._installed.clear()


def _recorded_arg(v) -> bool:
    """Whether `v` is an argument as _jsonable_arg records it: for one, _restore_arg calls
    nothing, it only looks up a process group of this job by its name."""
    if isinstance(v, dict):
        if set(v) == {"__group__"}:
            return isinstance(v["__group__"], str) and v["__group__"] in _process_groups_by_name()
        if set(v) == {"__dtype__"}:
            return isinstance(getattr(torch, str(v["__dtype__"]).split(".")[-1], None), torch.dtype)
        return False
    return v is None or isinstance(v, (bool, int, float, str))


def eager_init_recipe_problems(recipe: dict) -> list:
    """Why the recorded calls of `recipe` (from an archive) are not replayed: each must call one of
    the constructors of EAGER_INIT_TARGETS or the methods of EAGER_GROW_TARGETS, with arguments
    as the recorder writes them. An archive cannot name another function to call."""
    functions = {(m, f) for m, f, _ in EAGER_INIT_TARGETS}
    methods = {(s[0], s[1], method) for _, _, method, s, _, _ in EAGER_GROW_TARGETS}
    out = []
    for call in recipe.get("calls") or []:
        if not isinstance(call, dict) or not isinstance(call.get("kwargs"), dict):
            out.append(f"a malformed call {str(call)[:80]}")
        elif (
            (call.get("module"), call.get("object"), call.get("method")) not in methods
            if "object" in call
            else (call.get("module"), call.get("function")) not in functions
        ):
            out.append(
                f"{call.get('module')}.{call.get('object', call.get('function'))} is not "
                "a library constructor"
            )
        elif not all(map(_recorded_arg, call["kwargs"].values())):
            out.append(f"an argument of {call.get('module')} that the recorder does not write")
    return out


def apply_eager_init_recipe(recipe: dict) -> int:
    """Replay recorded constructor calls (idempotent: constructors keep module-level singletons)
    and the re-allocating method calls on the objects they created, in recorded order: only
    those that eager_init_recipe_problems() finds no fault with."""
    problems = eager_init_recipe_problems(recipe)
    if problems:
        raise PersistError(f"the eager-init recipe is not replayed: {problems[:3]}")
    n = 0
    for call in recipe.get("calls", []):
        mod = importlib.import_module(call["module"])
        kwargs = {k: _restore_arg(v) for k, v in call["kwargs"].items()}
        if "object" in call:
            obj = getattr(mod, call["object"], None)
            if obj is None:
                raise PersistError(f"{call['module']}.{call['object']} does not exist")
            fn = getattr(type(obj), call["method"])
            # unwrap a still-installed recorder wrapper so the replay itself is not re-recorded
            fn = getattr(fn, "__wrapped__", fn)
            fn(obj, **kwargs)
        else:
            fn = getattr(mod, call["function"])
            fn = getattr(fn, "__wrapped__", fn)
            fn(**kwargs)
        n += 1
    return n
