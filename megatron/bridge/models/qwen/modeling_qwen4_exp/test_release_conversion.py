# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Four-GPU HF vision-language import and strict MFSDPv2 checkpoint restore."""

import os
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.qwen.modeling_qwen4_exp.cp_config import (
    Qwen4ExpContextParallelVLModelConfig,
)
from megatron.bridge.models.qwen.modeling_qwen4_exp.per_layer_embedding import NGramEmbedding
from megatron.bridge.models.qwen.modeling_qwen4_exp.prepare import _verify_source
from megatron.bridge.models.qwen.modeling_qwen4_exp.test_distributed_sft import _checkpoint
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.bridge.qwen.test_qwen4_exp_conversion import _save_vl_checkpoint
from tests.unit_tests.test_utilities import Utils

_HASH_FIELDS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
_REPRESENTATIVE_WEIGHTS = {
    "language_model.embedding.word_embeddings.weight": "model.language_model.embed_tokens.weight",
    "vision_model.pos_embed.weight": "model.visual.pos_embed.weight",
    "vision_model.patch_embed.proj.weight": "model.visual.patch_embed.proj.weight",
}


def _write_source(directory):
    _save_vl_checkpoint(str(directory), dtype=torch.bfloat16)
    # Deliberately use a different, valid hash layout from the initialized defaults.
    # The three replicated tensors must be copied even though their owner has only buffers.
    path = directory / "model.safetensors"
    state = load_file(str(path))
    (prefix,) = [k.removesuffix(_HASH_FIELDS[0]) for k in state if k.endswith(_HASH_FIELDS[0])]
    state[prefix + "layer_multipliers"] += 2
    sizes = state[prefix + "ngram_heads_vocab_sizes"].roll(1)
    assert not torch.equal(sizes, state[prefix + "ngram_heads_vocab_sizes"])
    state[prefix + "ngram_heads_vocab_sizes"] = sizes
    state[prefix + "ngram_heads_offsets"] = sizes.cumsum(0) - sizes
    # Some Transformers versions write the toy table as one weight. Match the
    # released checkpoint's row-split tensor naming on every supported version.
    table = state.pop(prefix + "ngram_embedding.weight", None)
    if table is not None:
        for index, part in enumerate(table.chunk(4)):
            state[prefix + f"ngram_embedding.shard_{index}.weight"] = part.clone()
    updated = path.with_suffix(".tmp")
    save_file(state, str(updated), metadata={"format": "pt"})
    updated.replace(path)


def _check_import(source, ep_group, models):
    (model,) = models
    (owner,) = [m for m in model.modules() if isinstance(m, NGramEmbedding)]
    (prefix,) = [k.removesuffix(_HASH_FIELDS[0]) for k in source if k.endswith(_HASH_FIELDS[0])]
    for name in _HASH_FIELDS:
        assert torch.equal(getattr(owner, name).cpu(), source[prefix + name]), name

    parts = sorted(
        (k for k in source if k.startswith(prefix + "ngram_embedding.shard_")),
        key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]),
    )
    assert len(parts) == 4
    global_table = torch.cat([source[k] for k in parts])
    rows = global_table.chunk(ep_group.size())[ep_group.rank()]
    assert torch.equal(owner.ngram_embedding.weight.cpu(), rows)
    for name, hf_name in _REPRESENTATIVE_WEIGHTS.items():
        weight = model.get_parameter(name)
        torch.testing.assert_close(weight.cpu(), source[hf_name], rtol=0, atol=0)
    return models


def _checkpoint_samples(wrapped):
    suffixes = (*_REPRESENTATIVE_WEIGHTS, *_HASH_FIELDS, ".ngram_embedding.weight")
    result = {}
    for key, value in wrapped.state_dict_for_save_checkpoint().items():
        if key.endswith(suffixes):
            result[key] = (value.to_local() if hasattr(value, "to_local") else value).cpu().clone()
    assert len(result) == len(suffixes), sorted(result)
    return result


@pytest.mark.skipif(
    not torch.cuda.is_available() or int(os.getenv("WORLD_SIZE", 1)) != 4,
    reason="requires four GPUs launched with torchrun",
)
def test_long_context_hf_release_import_and_restore(tmp_path):
    Utils.initialize_model_parallel(1, 1, context_parallel_size=2, expert_model_parallel_size=2)
    try:
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        paths = [str(tmp_path) if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(paths)
        root = Path(paths[0])
        hf = root / "hf"
        if dist.get_rank() == 0:
            _write_source(hf)
        dist.barrier()

        bridge = AutoBridge.from_hf_pretrained(str(hf), text_only=False)
        cfg = Qwen4ExpContextParallelVLModelConfig.from_release(
            bridge.get_model_config(),
            context_parallel_size=2,
            expert_model_parallel_size=2,
            seq_length=256,
        )
        cfg.init_model_with_meta_device = False
        cfg.use_cpu_initialization = False
        cfg.gradient_accumulation_fusion = False
        source = load_file(str(hf / "model.safetensors"))
        cfg.pre_wrap_hooks.extend(
            [partial(_verify_source, bridge, groups.ep), partial(_check_import, source, groups.ep)]
        )
        options = dict(
            pg_collection=groups,
            wrap_with_ddp=True,
            use_megatron_fsdp=True,
            ddp_config=DistributedDataParallelConfig(
                use_megatron_fsdp=True,
                megatron_fsdp_version=2,
                data_parallel_sharding_strategy="optim_grads_params",
                fsdp_all_gather_in_start_param_sync=False,
            ),
        )
        (imported,) = bridge.get_model(cfg, **options)
        expected = _checkpoint_samples(imported)
        _checkpoint(root / "release-dcp", imported)
        del imported
        cfg.pre_wrap_hooks.clear()
        cfg.init_model_with_meta_device = True
        (restored,) = bridge.get_model(cfg, load_weights=False, **options)
        _checkpoint(root / "release-dcp", restored, load=True)
        torch.testing.assert_close(_checkpoint_samples(restored), expected, rtol=0, atol=0)
    finally:
        Utils.destroy_model_parallel()
