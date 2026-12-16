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

"""Generate a small random Qwen4-MoE checkpoint with the structure of Qwen4-35B-A3B.

Layout, context-parallel and resume checks need gradients of every parameter and several
saved checkpoints, which the 35B release does not allow on one node. The proxy keeps what
those checks depend on and shrinks the rest:

* the release's layer pattern (three Gated DeltaNet layers, then one Qwen Sparse Attention
  layer), two periods of it, with the per-layer embedding at layer 2;
* four residual streams with gated residual connections, grouped-query attention with two
  key/value heads, routed experts with a gated shared expert, and the vision tower;
* an indexer budget of 64 tokens, so sequences of a few hundred tokens already select
  blocks, and a 4,096-token vocabulary with the special token IDs at the release's
  offsets from its end.

Every other setting is read from the release's ``config.json``. Parameters are drawn
explicitly from a seeded generator: matrices, expert tensors and embedding tables as
``N(0, 0.05)``; gains and biases, which the model classes create as zeros or ones, with a
``N(0, 0.1)`` perturbation so that no normalization or gate is the identity. The Gated
DeltaNet decay parameters keep the values their constructor gives them.

Run from the repository root; write the proxy outside the source tree::

    python megatron/bridge/models/qwen/qwen4_moe/validation/proxy.py \\
        --hf-path $HF --output $RUN/proxy

``--hf-path`` is a directory holding the release's ``config.json``, or that file. The
output is a Hugging Face checkpoint (``config.json``, ``model.safetensors``), a word-level
``tokenizer-compat/`` tokenizer for the proxy vocabulary, and ``proxy.json`` with the
settings used. It needs Transformers with the Qwen4-MoE or the Qwen4-Exp model classes;
with the latter the saved config is renamed to ``qwen4_moe``, as the release names it.
The release's MTP head has no counterpart in those classes and is absent from the proxy.

:func:`proxy_text_pretrain_config` is the H100 text recipe at the proxy's scale, for
native training on a generated proxy.
"""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any

import torch

PROXY_ENV = "QWEN4_MOE_PROXY"
VOCAB_SIZE = 4096
LAYERS = 8
TEXT_OVERRIDES: dict[str, Any] = {
    "vocab_size": VOCAB_SIZE,
    "hidden_size": 128,
    "num_hidden_layers": LAYERS,
    # heads * head_dim stays twice the hidden size, with two key/value heads.
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 32,
    # Gated DeltaNet: key heads span the hidden size, value heads twice that.
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 8,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "num_experts": 16,
    "num_experts_per_tok": 4,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64,
    "hc_lowrank": 16,
    "ple_embed_dim": 128,
    "heads_per_ngram": 4,
    "ngram_vocab_size_base": 997,
    "make_ngram_vocab_size_divisible_by": 8,
    "split_ngram_parts": 4,
    "indexer_n_heads": 2,
    "indexer_head_dim": 32,
    "indexer_budget": 64,
}
# A quarter of the 32 head dimensions rotate: four frequency pairs over (t, h, w).
MROPE_SECTION = [2, 1, 1]
VISION_OVERRIDES: dict[str, Any] = {
    "depth": 2,
    "hidden_size": 64,
    "intermediate_size": 240,
    "num_heads": 4,
    "num_position_embeddings": 64,
    "out_hidden_size": TEXT_OVERRIDES["hidden_size"],
}
_TOKEN_IDS = ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")


def proxy_config(release: dict[str, Any]) -> dict[str, Any]:
    """Shrink the release's config; every key not overridden keeps its released value."""
    text, vision = dict(release["text_config"]), dict(release["vision_config"])
    # Special tokens keep their distance from the end of the vocabulary.
    shift = text["vocab_size"] - VOCAB_SIZE
    config = {key: value for key, value in release.items() if key not in _TOKEN_IDS}
    for key in _TOKEN_IDS:
        config[key] = release[key] - shift
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if text.get(key) is not None:
            text[key] = text[key] - shift
    text.update(TEXT_OVERRIDES, layer_types=text["layer_types"][:LAYERS])
    text["rope_parameters"] = dict(text["rope_parameters"], mrope_section=MROPE_SECTION)
    vision.update(VISION_OVERRIDES)
    if min(config[key] for key in _TOKEN_IDS) < 0 or set(text["layer_types"]) != set(
        release["text_config"]["layer_types"]
    ):
        raise ValueError("The proxy must keep every special token and layer type of the release")
    return dict(config, text_config=text, vision_config=vision)


def _model_classes() -> tuple[str, type, type]:
    import transformers

    for family in ("Qwen4Moe", "Qwen4Exp"):
        model = getattr(transformers, f"{family}ForConditionalGeneration", None)
        if model is not None:
            return family, getattr(transformers, f"{family}Config"), model
    raise RuntimeError(
        f"transformers {transformers.__version__} has neither the Qwen4-MoE nor the "
        "Qwen4-Exp model classes"
    )


def initialize(model: torch.nn.Module, seed: int) -> dict[str, int]:
    """Draw every parameter from a seeded generator; return how many got which rule."""
    generator = torch.Generator().manual_seed(seed)
    counts = {"matrix": 0, "zero_based": 0, "one_based": 0, "kept": 0}

    def normal(parameter: torch.Tensor, std: float) -> torch.Tensor:
        return torch.randn(parameter.shape, generator=generator) * std

    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "A_log" in name or "dt_bias" in name:
                rule = "kept"
            elif parameter.ndim >= 2:
                rule = "matrix"
                # The per-layer embedding's convolution starts at zero in the model classes.
                parameter.copy_(normal(parameter, 0.3 if "ple.conv1d" in name else 0.05))
            elif (parameter == 1).all():
                rule = "one_based"
                parameter.copy_(1 + normal(parameter, 0.1))
            elif (parameter == 0).all():
                rule = "zero_based"
                parameter.copy_(normal(parameter, 0.1))
            else:
                rule = "kept"
            counts[rule] += 1
            if not torch.isfinite(parameter).all():
                raise ValueError(f"{name} is not finite after initialization")
    return counts


def _write_tokenizer(directory: Path, eos_token_id: int) -> None:
    """A word-level tokenizer over ``<0>`` ... ``<4095>``, in the release's tokenizer folder."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(
        models.WordLevel({f"<{i}>": i for i in range(VOCAB_SIZE)}, unk_token="<0>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    eos = f"<{eos_token_id}>"
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token=eos, eos_token=eos, unk_token="<0>"
    ).save_pretrained(directory)


def generate(hf_path: Path, output: Path, seed: int) -> dict[str, Any]:
    """Write the proxy checkpoint to ``output`` (which must not exist) and return its record."""
    source = hf_path / "config.json" if hf_path.is_dir() else hf_path
    config = proxy_config(json.loads(source.read_text()))
    family, config_class, model_class = _model_classes()
    drop = ("model_type", "architectures", "transformers_version")
    arguments = {key: value for key, value in config.items() if key not in drop}
    for part in ("text_config", "vision_config"):
        arguments[part] = {k: v for k, v in config[part].items() if k not in drop}
    torch.manual_seed(seed)
    model = model_class(config_class(**arguments))
    rules = initialize(model, seed)
    output.mkdir(parents=True, exist_ok=False)
    model.to(torch.bfloat16).save_pretrained(output, safe_serialization=True)
    if family != "Qwen4Moe":
        # The same model under the names the release uses for it.
        saved = json.loads((output / "config.json").read_text())
        saved.update(architectures=["Qwen4MoeForConditionalGeneration"], model_type="qwen4_moe")
        saved["text_config"]["model_type"] = "qwen4_moe_text"
        saved["vision_config"]["model_type"] = "qwen4_moe_vision"
        (output / "config.json").write_text(json.dumps(saved, indent=2) + "\n")
    _write_tokenizer(output / "tokenizer-compat", config["text_config"]["eos_token_id"])
    record = {
        "source_config": str(source),
        "seed": seed,
        "model_classes": family,
        "versions": {
            package: importlib.metadata.version(package) for package in ("torch", "transformers")
        },
        "parameters": sum(p.numel() for p in model.parameters()),
        "tensors": len(list(model.parameters())),
        "initialization_rules": rules,
        "dtype": "bfloat16",
        "text_overrides": TEXT_OVERRIDES,
        "vision_overrides": VISION_OVERRIDES,
        "mrope_section": MROPE_SECTION,
        "token_ids": {key: config[key] for key in _TOKEN_IDS},
        "eos_token_id": config["text_config"]["eos_token_id"],
    }
    (output / "proxy.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def proxy_text_pretrain_config():
    """Return the H100 text recipe at proxy scale, for MLM's native training entrypoint.

    Resume and parallelism checks train for a few steps and keep several checkpoints, which
    the 35B recipe does not allow on one node. Everything but scale is that recipe: frozen
    n-gram tables sharded over expert-parallel ranks, mock token IDs, AdamW and its
    schedule. The proxy has 16 experts, so EP is 4 on 8 GPUs, and sequences are 256 tokens:
    past the proxy's 64-token indexer budget, so the sparse attention selects blocks.

    Set ``QWEN4_MOE_PROXY`` to a directory written by :func:`generate`. Checkpoint paths,
    the horizon and other parallel sizes are launch overrides, for example
    ``checkpoint.pretrained_checkpoint=<imported proxy>``, ``checkpoint.save=<directory>``
    and ``train.train_iters=8``.

    Returns:
        Text-only training configuration for the proxy.
    """
    from megatron.bridge.models.qwen.qwen4_moe.recipes.h100.qwen4_35b_a3b import (
        _frozen_ngram_pretrain_config,
    )

    proxy = os.environ.get(PROXY_ENV)
    if not proxy or not (Path(proxy) / "proxy.json").is_file():
        raise ValueError(f"Set {PROXY_ENV} to a proxy directory written by this module.")
    cfg = _frozen_ngram_pretrain_config(proxy, text_only=True)
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    cfg.data.dataset.sequence_length = 256
    cfg.model.transformer.expert_model_parallel_size = 4
    cfg.train.global_batch_size = 8
    return cfg


def main() -> None:
    """Generate the proxy checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hf-path", type=Path, required=True, help="Release config.json or dir")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the proxy")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    print(json.dumps(generate(args.hf_path, args.output, args.seed), indent=2))


if __name__ == "__main__":
    main()
