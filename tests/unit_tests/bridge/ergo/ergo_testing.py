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
"""Shared helpers for the Ergo tests; transformers' ``ErgoForCausalLM`` is the reference."""

from __future__ import annotations

import contextlib
import copy
import json
import tempfile
from pathlib import Path
from typing import Iterator

import pytest
import torch

# The first Transformers release that ships Ergo; megatron.bridge registers Ergo from it on.
TRANSFORMERS_MIN_VERSION = "5.25"

# Megatron-Core builds Transformer Engine modules and model-parallel state on CUDA only.
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Builds a Megatron model on GPU."
)

# transformers' Ergo trains without load balancing: frozen expert bias, no auxiliary or z-loss.
HF_LOAD_BALANCING = {
    "moe_router_load_balancing_type": "none",
    "moe_router_bias_update_rate": 0.0,
    "moe_aux_loss_coeff": 0.0,
    "moe_z_loss_coeff": None,
}

# What ErgoBridge registers for: ``register_bridge(source="ErgoForCausalLM", model_type="ergo")``.
ERGO_IDENTITY = {"architectures": ["ErgoForCausalLM"], "model_type": "ergo"}

# Toy sizes. Tensor dimensions all differ, so a wrong config field or transpose fails on shape.
TOY_OVERRIDES = {
    "hidden_size": 48,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 12,
    # Sliding window on layers 0-2 and 4-6, full attention without RoPE on 3 and 7, dense MLP on 0.
    "num_hidden_layers": 8,
    "first_dense_intermediate_size": 40,
    "moe_intermediate_size": 16,
    "shared_intermediate_size": 28,
    # Unused by Ergo; the default CONFIG_MAPPING would map it to ffn_hidden_size.
    "intermediate_size": 20,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    # Not a multiple of 128, used unpadded: the bridge does not pad the vocabulary.
    "vocab_size": 97,
    "local_attention_window": 4,
    # Not ErgoConfig.default_theta, to catch a fallback to the default.
    "rope_theta": 10_000.0,
    # Neither ErgoConfig's default nor 1, to catch a hard-coded factor.
    "moe_routed_scaling_factor": 1.7,
    # Neither ErgoConfig's default nor ErgoNorm's (1e-5), to catch a dropped epsilon.
    "rms_norm_eps": 1e-3,
    "max_position_embeddings": 4096,
}


def toy_config_dict(**overrides) -> dict:
    """A toy ``config.json``; the keys it leaves out take ``ErgoConfig``'s defaults at run time."""
    # torch_dtype: the dtype ``write_toy_checkpoint`` stores the projection matrices in.
    return {**ERGO_IDENTITY, "torch_dtype": "bfloat16", **TOY_OVERRIDES, **overrides}


def skip_without_hf_ergo() -> None:
    """Skip the calling test below ``TRANSFORMERS_MIN_VERSION`` (no transformers' Ergo)."""
    pytest.importorskip("transformers", minversion=TRANSFORMERS_MIN_VERSION)


def default_config_dict() -> dict:
    """A ``config.json`` of transformers' full-size ``ErgoConfig`` defaults, read at run time.

    It has the toy's two keys that ``ErgoConfig`` does not declare, so that either config can be
    the other's export reference.
    """
    skip_without_hf_ergo()
    from transformers import ErgoConfig

    defaults = ErgoConfig()
    return {
        **ERGO_IDENTITY,
        "head_dim": defaults.hidden_size // defaults.num_attention_heads,
        "intermediate_size": 2 * TOY_OVERRIDES["intermediate_size"],  # unused by Ergo
    }


def hf_config_from_dict(config: dict):
    """Build ``ErgoConfig`` from a dict, as ``from_pretrained`` does after reading the file.

    The config has no source directory; tests of raw keys and tensors use ``toy_checkpoint``.
    """
    skip_without_hf_ergo()
    from transformers import ErgoConfig

    return ErgoConfig.from_dict(copy.deepcopy(config))


def standard_fill(name: str, tensor: torch.Tensor, generator: torch.Generator) -> None:
    """Fill one HF state-dict tensor by role, so every component changes the outputs."""
    if "residual_gate" in name:
        tensor.uniform_(-4.0, 4.0, generator=generator)  # gate logits of both signs
    elif "e_score_correction_bias" in name:
        tensor.normal_(0.0, 0.5, generator=generator)  # large enough to change the selection
    elif "norm" in name:
        tensor.normal_(1.0, 0.25, generator=generator)  # a lost or misplaced scale shows
    else:
        tensor.normal_(0.0, 0.25, generator=generator)


@contextlib.contextmanager
def rank_local_save() -> Iterator[None]:
    """Let each process write its own temporary files in a multi-rank test run."""
    # Testmon can run single_rank tests with a process group already initialized.
    # Transformers and AutoBridge would then write only on rank 0.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.distributed, "is_initialized", lambda: False)
        yield


def write_toy_checkpoint(path, config: dict | None = None, seed: int = 1234, fill=standard_fill):
    """Write a random Ergo checkpoint as transformers saves a BF16 model, with a BF16 router kernel.

    transformers writes the raw key names and keeps the tensors of its
    ``ErgoPreTrainedModel._keep_in_fp32_modules_strict`` in FP32.
    """
    skip_without_hf_ergo()
    from safetensors.torch import save_file
    from transformers import ErgoForCausalLM

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    config = toy_config_dict() if config is None else config
    torch.manual_seed(seed)
    model = ErgoForCausalLM(hf_config_from_dict(config)).float()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, tensor in sorted(model.state_dict().items()):
            fill(name, tensor, generator)
    with tempfile.TemporaryDirectory() as fp32, tempfile.TemporaryDirectory() as bf16:
        with rank_local_save():
            model.save_pretrained(fp32)
            ErgoForCausalLM.from_pretrained(fp32, dtype=torch.bfloat16).save_pretrained(bf16)
        raw = read_checkpoint(bf16)
    # transformers' FP32 list holds the router kernel. ErgoBridge imports it into the BF16 router
    # weight and warns when that rounds it (``_warn_if_router_kernel_is_rounded``); the toy stores
    # it in BF16, so the import is exact.
    tensors = {
        key: (tensor.bfloat16() if key.endswith(".gate_kernel") else tensor).contiguous()
        for key, tensor in raw.items()
    }
    save_file(tensors, str(path / "model.safetensors"), metadata={"format": "pt"})
    (path / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return path


def well_conditioned_fill(name: str, tensor: torch.Tensor, generator: torch.Generator) -> None:
    """Small weights, near-unit norms and a fixed expert selection, so BF16 stays close to FP32."""
    if "e_score_correction_bias" in name:
        tensor.fill_(-8.0)
        tensor[torch.randperm(tensor.numel(), generator=generator)[:2]] = 8.0  # the toy's top 2
    elif "residual_gate" in name:
        tensor.uniform_(-2.0, 2.0, generator=generator)
    elif "norm" in name:
        tensor.uniform_(0.95, 1.05, generator=generator)
    else:
        tensor.normal_(0.0, 0.05, generator=generator)


def read_checkpoint(path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    tensors = {}
    for shard in sorted(Path(path).glob("*.safetensors")):
        tensors.update(load_file(str(shard)))
    return tensors


def load_hf_reference(path, dtype: torch.dtype = torch.float32):
    """transformers' ``ErgoForCausalLM`` with eager attention and eager experts, in eval mode."""
    skip_without_hf_ergo()
    from transformers import ErgoForCausalLM

    model = ErgoForCausalLM.from_pretrained(
        str(path), dtype=dtype, attn_implementation="eager", experts_implementation="eager"
    )
    return model.eval()


def toy_input_ids(vocab_size: int, length: int = 13, batch: int = 2, seed: int = 0):
    """Token ids long enough to cross several attention windows (the toy window is 4)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab_size, (batch, length), generator=generator)


def hf_qkv_to_megatron(wqkv: torch.Tensor, heads: int, kv_heads: int, head_dim: int):
    """Regroup Ergo's fused [Q | K | V] rows into Megatron's per-KV-group [q heads, k, v] rows."""
    q, k, v = wqkv.split([heads * head_dim, kv_heads * head_dim, kv_heads * head_dim], dim=0)
    q = q.reshape(kv_heads, heads // kv_heads * head_dim, -1)
    k, v = k.reshape(kv_heads, head_dim, -1), v.reshape(kv_heads, head_dim, -1)
    return torch.cat([q, k, v], dim=1).reshape(-1, wqkv.shape[-1])


def rope_angles_fp64(positions: torch.Tensor, head_dim: int, theta: float) -> torch.Tensor:
    """FP64 RoPE angles from FP32 inverse frequencies, as transformers' ``ErgoRotaryEmbedding``."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))
    return positions.double()[..., None] * inv_freq.double()


def hf_rope(t_sbhd: torch.Tensor, theta: float, positions: torch.Tensor | None = None):
    """Rotate Megatron's [seq, batch, heads, head_dim] q or k as transformers' Ergo does."""
    skip_without_hf_ergo()
    from transformers.models.ergo.modeling_ergo import apply_rotary_pos_emb

    positions = torch.arange(t_sbhd.shape[0]) if positions is None else positions
    angles = torch.repeat_interleave(rope_angles_fp64(positions, t_sbhd.shape[-1], theta), 2, -1)
    t_bhsd = t_sbhd.permute(1, 2, 0, 3)
    rotated, _ = apply_rotary_pos_emb(
        t_bhsd, t_bhsd, angles.cos().float()[None], angles.sin().float()[None]
    )
    return rotated.permute(2, 0, 1, 3)


def rope_bar_violation(actual: torch.Tensor, expected: torch.Tensor, reference: torch.Tensor):
    """None if rotated ``actual`` matches transformers' ``expected``, else why.

    FP32: within 4 x 2^-24 x max|reference|. BF16: >= 99.9% bitwise and none more than one ulp off
    beyond that FP32 floor.
    """
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        return f"{actual.dtype} {tuple(actual.shape)} vs {expected.dtype} {tuple(expected.shape)}"
    floor = 4 * 2.0**-24 * reference.float().abs().max().item()
    error = (actual.float() - expected.float()).abs()
    if actual.dtype == torch.float32:
        return None if error.max() <= floor else f"FP32 max abs {error.max():.3e} > {floor:.3e}"
    ulps = bf16_ulps(actual, expected)
    equal, off = (ulps == 0).float().mean().item(), int(((ulps > 1) & (error > floor)).sum())
    return None if equal >= 0.999 and off == 0 else f"BF16 {equal:.5f} equal, {off} off > 1 ulp"


def bf16_ulps(actual: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """Elementwise distance between two BF16 tensors in BF16 ulps, counting across zero."""

    def ordered(x):
        bits = x.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    return (ordered(actual) - ordered(expected)).abs()


def max_relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """max |actual - expected| / max |expected|."""
    a, e = actual.double(), expected.double()
    return ((a - e).abs().max() / e.abs().max().clamp_min(1e-300)).item()


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Same dtype, shape and bit patterns (``-0.0 != +0.0``, NaN payloads compared)."""
    # Not harness.bytes_equal: importing the determinism package turns on deterministic mode.
    if (a.dtype, a.shape) != (b.dtype, b.shape):
        return False
    a, b = (t.detach().cpu().contiguous().reshape(-1).view(torch.uint8) for t in (a, b))
    return torch.equal(a, b)


def assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor, message: str = "") -> None:
    assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape), (
        f"{message}: {actual.dtype} {tuple(actual.shape)} != {expected.dtype} "
        f"{tuple(expected.shape)}"
    )
    if not same_bits(actual, expected):
        diff = (actual.float() - expected.float()).abs()
        raise AssertionError(
            f"{message}: {int((diff > 0).sum())} of {diff.numel()} differ, max {diff.max():.3e}"
        )


def logits_report(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    a, e = actual.float().flatten(), expected.float().flatten()
    return {
        "cosine": torch.nn.functional.cosine_similarity(a, e, dim=0).item(),
        "max_abs": (a - e).abs().max().item(),
        "next_token_match": torch.equal(
            actual[..., -1, :].float().argmax(-1), expected[..., -1, :].float().argmax(-1)
        ),
    }


# Megatron models run on CUDA, module tests on either; HF references and comparisons stay on CPU.


def import_transformer_engine_or_skip(purpose: str) -> None:
    """Import ``transformer_engine.pytorch``; if it fails, skip on CPU and fail on CUDA."""
    try:
        import transformer_engine.pytorch  # noqa: F401
    except Exception as error:  # ImportError, or TE failing to load its libraries
        message = f"{purpose} needs Transformer Engine ({type(error).__name__}: {error})"
        if torch.cuda.is_available():
            pytest.fail(f"{message}; CUDA is available, so it must import", pytrace=False)
        pytest.skip(message)


def device() -> torch.device:
    """The current CUDA device, else the CPU (for the module tests that run on either)."""
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def module_device(module) -> torch.device:
    for tensor in [*module.parameters(), *module.buffers()]:
        return tensor.device
    return device()


def to_device(value, target):
    """Move the tensors in ``value`` (nested tuples, lists) to ``target``, differentiably."""
    if torch.is_tensor(value):
        return value.to(target)
    if isinstance(value, (tuple, list)):
        return type(value)(to_device(v, target) for v in value)
    return value


def call_on_device(module, *args):
    """Run ``module`` on its device with CPU arguments; outputs come back on CPU."""
    return to_device(module(*to_device(args, module_device(module))), torch.device("cpu"))
