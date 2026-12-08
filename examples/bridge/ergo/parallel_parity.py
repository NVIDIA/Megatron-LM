# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Compare a post-wrap MXFP4 import at CP2/EP2 to its independently decoded BF16 twin."""

import argparse
import gc
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from examples.bridge.ergo.parallel_fixture import write_fixture
from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.model_bridge import _megatron_local_name_to_global
from megatron.core import parallel_state as mpu
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import GradientFinalizationMode
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.uneven_dtensor import (
    chunk_metadata_by_fqn,
)
from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.utils import unwrap_model

SEQ_LEN = 1024
FAMILIES = ("embedding", "attention", "dense", "router", "routed", "shared", "gate", "norm", "head")


def model_from(path, *, sharded):
    bridge = AutoBridge.from_hf_pretrained(path)
    config = bridge.get_model_config()
    config.seq_length = SEQ_LEN
    config.context_parallel_size = config.expert_model_parallel_size = 2 if sharded else 1
    config.init_model_with_meta_device = sharded
    config.gradient_accumulation_fusion = False
    config.calculate_per_token_loss = True
    kwargs = {}
    if sharded:
        kwargs["ddp_config"] = DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            data_parallel_sharding_strategy="optim_grads_params",
            megatron_fsdp_main_grads_dtype=torch.float32,
        )
    (model,) = bridge.get_model(
        config, load_weights=True, use_megatron_fsdp=sharded, wrap_with_ddp=sharded, **kwargs
    )
    core_model = unwrap_model(model)
    assert isinstance(core_model, HybridModel) and isinstance(core_model.decoder, HybridStack)
    assert len(core_model.decoder.layers) == 8 and config.hybrid_layer_pattern == "*-*E*E*E"
    model.train()
    return model


def forward(model, positions):
    # The same document is repeated on both data replicas. Each CP rank receives its two
    # causal zigzag slices and backpropagates its share of the full-document mean loss.
    vocab = unwrap_model(model).vocab_size
    tokens = (73 * positions + positions.square() // 17) % (vocab - 3) + 3
    targets = (29 * positions + 11) % vocab
    logits = model(tokens[None], positions[None], None)[0].float()
    loss = F.cross_entropy(logits, targets, reduction="sum") / SEQ_LEN
    return logits, loss


def baseline(path, positions):
    model = model_from(path, sharded=False)
    logits, loss = forward(model, positions)
    loss.backward()
    values = {}
    gradients = {}
    for name, param in unwrap_model(model).named_parameters():
        values[name] = param.detach().cpu()
        if param.requires_grad and param.grad is not None:
            gradients[name] = param.grad.detach().cpu()
    return logits.detach().cpu(), values, gradients


def family(name):
    if "word_embeddings" in name:
        return "embedding"
    if "output_layer" in name:
        return "head"
    if "shared_experts" in name:
        return "shared"
    if ".experts." in name:
        return "routed"
    if ".router." in name:
        return "router"
    if name.endswith(("_bda.scale",)):
        return "gate"
    if "norm" in name:
        return "norm"
    if "self_attention" in name:
        return "attention"
    return "dense"


def reference_slice(reference, metadata):
    index = tuple(
        slice(start, start + size)
        for start, size in zip(metadata.offsets, metadata.sizes, strict=True)
    )
    return reference[index]


def check_shards(model, values, gradients=None):
    core_model = unwrap_model(model)
    # The outer FSDP unit owns the embeddings, final norm and head. Its module
    # tree includes all parameter groups, while the unwrapped HybridModel starts below it.
    metadata = chunk_metadata_by_fqn(model)
    geometry_by_parameter = {param: metadata[name] for name, param in model.named_parameters()}
    # MFSDP's uneven buffer layout can give a rank a partial row set or an empty shard.
    # Compare the actual views and require the union of shards to cover every original element.
    errors = torch.zeros((len(FAMILIES), 2), dtype=torch.float64)
    elements = 0
    for name, param in core_model.named_parameters():
        global_name = _megatron_local_name_to_global(core_model, core_model.config, name)
        assert isinstance(param, DTensor), f"Expected an MFSDPv2 main-weight shard for {name}"
        geometry = geometry_by_parameter[param]
        reference = reference_slice(values[global_name], geometry)
        if gradients is None:
            local = param.to_local().detach().cpu()
            torch.testing.assert_close(local.float(), reference.float(), rtol=0, atol=0, msg=name)
            elements += local.numel()
            continue
        if not param.requires_grad:
            continue
        actual = param.grad
        if isinstance(actual, DTensor):
            actual = actual.to_local()
        actual = torch.zeros_like(reference) if actual is None else actual.detach().cpu()
        if global_name in gradients:
            expected = reference_slice(gradients[global_name], geometry)
        else:
            expected = torch.zeros_like(reference)
        assert actual.shape == expected.shape, name
        delta = actual.double() - expected.double()
        k = FAMILIES.index(family(name))
        errors[k, 0] += delta.square().sum()
        errors[k, 1] += expected.double().square().sum()
    if gradients is None:
        count = torch.tensor(elements, dtype=torch.int64, device="cuda")
        dist.all_reduce(count)
        assert count.item() == sum(weight.numel() for weight in values.values())
        return
    errors = errors.cuda()
    dist.all_reduce(errors)
    assert torch.isfinite(errors).all()
    assert (errors[:, 1] > 0).all(), f"Missing reference gradient in {FAMILIES}: {errors}"
    ratios = (errors[:, 0] / errors[:, 1]).sqrt().tolist()
    result = dict(zip(FAMILIES, ratios, strict=True))
    assert max(ratios) <= 0.08, f"Relative gradient L2 error exceeds 0.08: {result}"
    return result


def check_parallel(work):
    rank = dist.get_rank()
    if rank == 0:
        work.mkdir(parents=True, exist_ok=True)
        write_fixture(work)
    dist.barrier()
    positions = torch.arange(SEQ_LEN, device="cuda")
    logits, values, gradients = baseline(work / "bf16", positions)
    gc.collect()
    torch.cuda.synchronize()
    mpu.destroy_model_parallel()
    torch.cuda.empty_cache()

    model = model_from(work / "packed", sharded=True)
    assert isinstance(model, FullyShardedDataParallelV2)
    assert mpu.get_context_parallel_world_size() == mpu.get_expert_model_parallel_world_size() == 2
    check_shards(model, values)
    # Exercise the on-disk distributed export with actual uneven FSDP shards
    # and EP ranks, comparing every value to the independently generated BF16 file.
    export_dir = work / "sharded-export"
    AutoBridge.from_hf_pretrained(work / "packed").save_hf_pretrained(
        [model], export_dir, strict=True, distributed_save=True
    )
    if rank == 0:
        index = json.loads((export_dir / "model.safetensors.index.json").read_text())
        expected_weights = load_file(work / "bf16" / "model.safetensors")
        assert set(index["weight_map"]) == set(expected_weights)
        for file in set(index["weight_map"].values()):
            for name, weight in load_file(export_dir / file).items():
                torch.testing.assert_close(
                    weight, expected_weights.pop(name), rtol=0, atol=0, msg=name
                )
        assert not expected_weights
    dist.barrier()
    cp_rank = mpu.get_context_parallel_rank()
    slices = positions.chunk(4)
    local_positions = torch.cat((slices[cp_rank], slices[3 - cp_rank]))
    with model.module.context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER):
        local_logits, loss = forward(model, local_positions)
        # calculate_per_token_loss=True makes MFSDP sum across ranks. The two DP replicas
        # have identical documents; divide by their count to match the baseline gradient.
        (loss / mpu.get_data_parallel_world_size()).backward()
    model.finish_grad_sync()
    expected = logits[local_positions.cpu()]
    actual = local_logits.detach().cpu()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.035)
    max_logit_error = (actual - expected).abs().max().cuda()
    dist.all_reduce(max_logit_error, op=dist.ReduceOp.MAX)
    relative_errors = check_shards(model, values, gradients)
    if rank == 0:
        result = {
            "sequence_length": SEQ_LEN,
            "model_class": type(unwrap_model(model)).__name__,
            "attention_window": 512,
            "context_parallel_size": 2,
            "expert_model_parallel_size": 2,
            "max_absolute_logit_error": max_logit_error.item(),
            "relative_gradient_l2_error": relative_errors,
        }
        (work / "parity.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    if dist.get_world_size() != 4:
        raise ValueError("Run this parity check with four GB200 ranks on one node.")
    try:
        check_parallel(args.work_dir)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
