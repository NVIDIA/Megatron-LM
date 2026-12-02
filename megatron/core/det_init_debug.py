# DEBUG ONLY: sharding-independent parameter initialization for comparing MFSDP v1 and v2.
#
# With MCORE_DBG_DET_INIT=1, every parameter that was just initialized is overwritten with
# values that depend only on its global name and shape, so v1 and v2 start from identical
# weights however they create, shard, or order parameters. Expert weights are keyed by their
# global expert index (MCORE_DBG_DET_INIT_NUM_EXPERTS gives the total expert count).
#
# Values are N(0, std) with std taken from the original initialization and rounded to two
# significant digits, so both versions draw from the same distribution. Constant tensors
# (layer-norm weights) are left as they are. FP8/MXFP8 parameters get their preserved
# high-precision init value overwritten and are re-quantized from it.

import hashlib
import os
import re

import torch

ENABLED = os.environ.get("MCORE_DBG_DET_INIT", "0") == "1"
_NUM_EXPERTS = int(os.environ.get("MCORE_DBG_DET_INIT_NUM_EXPERTS", "0"))
_GROUPED_EXPERT = re.compile(r"^(.*\.experts\..*\.weight)(\d+)$")
_SEQUENTIAL_EXPERT = re.compile(r"^(.*\.experts\.local_experts\.)(\d+)(\..*)$")
_SKIP = re.compile(os.environ["MCORE_DBG_DET_INIT_SKIP"]) if os.environ.get("MCORE_DBG_DET_INIT_SKIP") else None
_done = set()
_stats = {"count": 0, "constant": 0, "checksum": 0.0}
_module_prefix = {}


def register_root(root):
    """Record submodule names and overwrite parameters that are already materialized.

    Call before any fully_shard(): parameters that are not on the meta device (for example
    an embedding built on the GPU) never pass through meta materialization.
    """
    if ENABLED:
        for name, module in root.named_modules():
            _module_prefix[id(module)] = name
        for name, param in root.named_parameters():
            if not param.is_meta:
                apply(name, param)


def module_prefix(module):
    return _module_prefix.get(id(module))


def _normalize(name):
    while name.startswith("module."):
        name = name[len("module.") :]
    return name


def _global_name(name):
    name = _normalize(name)
    match = _GROUPED_EXPERT.match(name) or _SEQUENTIAL_EXPERT.match(name)
    if match is None:
        return name
    from megatron.core import parallel_state

    ep_size = parallel_state.get_expert_model_parallel_world_size()
    ep_rank = parallel_state.get_expert_model_parallel_rank()
    assert _NUM_EXPERTS % ep_size == 0, (_NUM_EXPERTS, ep_size)
    expert = ep_rank * (_NUM_EXPERTS // ep_size) + int(match.group(2))
    if match.re is _GROUPED_EXPERT:
        return f"{match.group(1)}{expert}"
    return f"{match.group(1)}{expert}{match.group(3)}"


def _seed(name):
    return int(hashlib.sha256(name.encode()).hexdigest()[:15], 16)


@torch.no_grad()
def apply(name, param):
    """Overwrite one freshly initialized parameter with name-determined values."""
    if not ENABLED or id(param) in _done:
        return
    _done.add(id(param))
    if _SKIP is not None and _SKIP.search(_normalize(name)):
        return
    if hasattr(param, "get_high_precision_init_val"):
        reference = param.get_high_precision_init_val()
    else:
        reference = param.data
    assert reference is not None, name
    std = reference.float().std().item()
    if not std > 0:
        _stats["constant"] += 1
        return
    global_name = _global_name(name)
    if _SKIP is not None and _SKIP.search(global_name):
        _stats["skipped"] = _stats.get("skipped", 0) + 1
        return
    std = float(f"{std:.1e}")
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(_seed(global_name))
    values = torch.empty(reference.shape, dtype=torch.float32, device=device)
    values.normal_(0.0, std, generator=generator)
    if hasattr(param, "get_high_precision_init_val"):
        reference.copy_(values.to(reference.dtype))
        source = values.to(reference.dtype)
        if hasattr(param, "quantize_"):
            param.quantize_(source)
        else:
            param.copy_(source)
    else:
        param.data.copy_(values.to(param.dtype))
    _stats["count"] += 1
    _stats["checksum"] += values.double().sum().item()
    if os.environ.get("MCORE_DBG_DET_INIT_VERBOSE") == "1" and torch.distributed.get_rank() == 0:
        print(f"[det-init] {global_name} std={std:g} sum={values.double().sum().item():.6e}", flush=True)


def report(tag):
    if ENABLED and torch.distributed.get_rank() == 0:
        print(
            f"[det-init] {tag}: overwrote {_stats['count']} params "
            f"(kept {_stats['constant']} constant, skipped {_stats.get('skipped', 0)}), rank-0 checksum {_stats['checksum']:.9e}",
            flush=True,
        )


def report_router_buffers(root, tag):
    """DEBUG ONLY (MCORE_DBG_ROUTER_BUF=1): print router buffer statistics after FSDP init."""
    if os.environ.get("MCORE_DBG_ROUTER_BUF") != "1" or torch.distributed.get_rank() != 0:
        return
    for name, module in root.named_modules():
        for buffer_name in ("expert_bias", "local_tokens_per_expert"):
            buffer = getattr(module, buffer_name, None)
            if isinstance(buffer, torch.Tensor) and buffer.numel() > 0 and buffer.device.type != "meta":
                values = buffer.float()
                print(
                    f"[router-buf] {tag} {name}.{buffer_name} dtype={buffer.dtype} "
                    f"min={values.min().item():.6g} max={values.max().item():.6g} "
                    f"absmax={values.abs().max().item():.6g} nonzero={int((values != 0).sum())}/{values.numel()}",
                    flush=True,
                )
