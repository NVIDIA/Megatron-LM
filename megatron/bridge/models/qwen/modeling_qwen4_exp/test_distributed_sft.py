# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Four-GPU parity and resume test. Launch this file with torchrun -m pytest."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from megatron.bridge.models.qwen.modeling_qwen4_exp import vl_model
from megatron.bridge.models.qwen.modeling_qwen4_exp.context_parallel import ContextParallelLayout
from megatron.bridge.models.qwen.modeling_qwen4_exp.cp_config import (
    Qwen4ExpContextParallelVLModelConfig,
)
from megatron.bridge.models.qwen.qwen4_exp_bridge import Qwen4ExpBridge
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.training.checkpointing import preprocess_fsdp_dtensor_state_dict
from tests.unit_tests.bridge.qwen.test_qwen4_exp_vlm import full_hf_config
from tests.unit_tests.distributed.mfsdp_v2.mcore_training_utils import (
    run_forward_backward_on_microbatches,
)
from tests.unit_tests.test_utilities import Utils


def _build(hf, groups, seed, *, init_on_meta=False):
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    text = hf.text_config
    text.num_hidden_layers = 2
    text.layer_types = ["linear_attention", "qwen_sparse_attention"]
    text.hidden_size = text.head_dim = text.linear_key_head_dim = text.linear_value_head_dim = 128
    text.num_attention_heads = text.linear_num_key_heads = text.linear_num_value_heads = 4
    text.num_key_value_heads = 2
    text.num_experts, text.num_experts_per_tok = 4, 2
    text.moe_intermediate_size = text.shared_expert_intermediate_size = 128
    text.ple_layer_ids, text.ple_embed_dim, text.ngram_vocab_size_base = [1], 128, 257
    text.hc_count, text.hc_lowrank = 2, 16
    text.indexer_budget = 16
    text.rope_parameters = dict(text.rope_parameters, mrope_section=[6, 5, 5])
    text.vocab_size = 512
    text.eos_token_id = 1
    hf.image_token_id, hf.video_token_id, hf.vision_start_token_id, hf.vision_end_token_id = range(
        490, 494
    )
    hf.vision_config.out_hidden_size = text.hidden_size
    hf.vision_config.depth = 1
    release = Qwen4ExpBridge().hf_config_to_model_config(hf)
    cfg = Qwen4ExpContextParallelVLModelConfig.from_release(
        release,
        context_parallel_size=groups.cp.size(),
        expert_model_parallel_size=2,
        seq_length=256,
    )
    cfg.init_model_with_meta_device = init_on_meta
    cfg.gradient_accumulation_fusion = False
    cfg.moe_aux_loss_coeff = 0.0
    cfg.moe_grouped_gemm = True
    (wrapped,) = cfg.get_builder_cls()(cfg).build_distributed_models(
        pg_collection=groups,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            data_parallel_sharding_strategy="optim_grads_params",
            fsdp_all_gather_in_start_param_sync=False,
        ),
        use_megatron_fsdp=True,
    )
    for name, buf in wrapped.named_buffers():
        if name.endswith("ngram_embedding.weight"):
            # Every owner has different rows, including across a strict restart.
            buf.fill_((groups.ep.rank() + 1) * 0.03125)
    optim = get_megatron_optimizer(
        OptimizerConfig(
            lr=1e-3,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_distributed_optimizer=False,
            clip_grad=0.0,
        ),
        [wrapped],
        use_gloo_process_groups=False,
    )
    return wrapped, optim


def _checkpoint(path, model, optim=None, *, load=False):
    raw = {"model": model.state_dict_for_save_checkpoint()}
    if optim is not None:
        raw["optimizer"] = optim.sharded_state_dict({}, is_loading=load)
    # The checkpoint representation drops TE extra-state keys and splits fused
    # tensors. The live module still expects its original keys when reloading.
    state = preprocess_fsdp_dtensor_state_dict(
        model.config, {key: value.copy() for key, value in raw.items()}, model.module
    )
    if load:
        dcp.load(state, checkpoint_id=path)
        model.load_state_dict(raw["model"], strict=True)
        if optim is not None:
            optim.load_state_dict(raw["optimizer"])
    else:
        dcp.save(state, checkpoint_id=path)


def _step(model, optim, groups, hf):
    # Every DP replica sees this same fixture so both topologies have identical
    # mean loss and gradients. The two documents have unequal supervision.
    ids = (torch.arange(256, device="cuda") % 127 + 2).view(1, -1)
    ids[:, 29:32] = ids.new_tensor(
        [hf.vision_start_token_id, hf.image_token_id, hf.vision_end_token_id]
    )
    ids[:, 61] = hf.text_config.eos_token_id
    cu = ids.new_tensor([0, 64, 256], dtype=torch.int32)
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_padded=cu,
        cu_seqlens_kv_padded=cu,
        max_seqlen_q=192,
        max_seqlen_kv=192,
        total_tokens=256,
    )
    labels = ids.roll(-1, dims=1)
    mask = ids % 3 != 0
    mask[:, [29, 30, 63, 255]] = False
    vision = hf.vision_config
    width = vision.temporal_patch_size * vision.in_channels * vision.patch_size**2
    pixels = (torch.arange(4 * width, device="cuda").view(4, width) % 17 / 16).bfloat16()
    common = dict(
        input_ids=ids,
        packed_seq_params=packed,
        pixel_values=pixels,
        image_grid_thw=ids.new_tensor([[1, 2, 2]]),
    )
    layout = ContextParallelLayout.from_global(256, cu, groups.cp, ids.device)
    logits = None
    supervised_loss = vl_model._supervised_token_loss

    def capture_logits(**kwargs):
        # Inspect every position on the same forward that computes the supervised
        # loss, while the head's unsharded weights are still available.
        nonlocal logits
        with torch.no_grad():
            projected, _ = kwargs["output_layer"](
                kwargs["hidden_states"],
                weight=kwargs["output_weight"],
                runtime_gather_output=kwargs["runtime_gather_output"],
            )
            logits = layout.gather(kwargs["scale_logits"](projected)).cpu()
        return supervised_loss(**kwargs)

    def forward():
        losses, local_mask = model(**common, labels=labels, loss_mask=mask)
        return (losses.float() * local_mask).sum() / (mask.sum() * groups.dp.size())

    model.zero_grad_buffer()
    optim.zero_grad()
    with patch.object(vl_model, "_supervised_token_loss", capture_logits):
        (loss,) = run_forward_backward_on_microbatches(model, forward)
    assert logits is not None
    dist.all_reduce(loss)
    grads = {
        name: value.grad.to_local().float().cpu().clone()
        for name, value in model.module.named_parameters()
        if value.grad is not None
    }
    assert grads and any(".experts." in name for name in grads)
    assert any(".per_layer_embedding." in name for name in grads)
    assert all("vision_model." not in name and ".indexer." not in name for name in grads)
    assert optim.step()[0]
    return logits, loss.cpu(), grads


@pytest.mark.skipif(
    not torch.cuda.is_available() or int(os.getenv("WORLD_SIZE", 1)) != 4,
    reason="requires four GPUs launched with torchrun",
)
def test_mfsdp2_cp_ep_parity_and_resume(full_hf_config, tmp_path):
    """Load common initial weights, compare CP2 to CP1, and repeat a checkpointed step."""
    Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=2)
    paths = [str(tmp_path) if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(paths)
    path = Path(paths[0])
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        ref, ref_optim = _build(full_hf_config, groups, 123)
        _checkpoint(path / "initial", ref)
        ref_logits, ref_loss, ref_grads = _step(ref, ref_optim, groups, full_hf_config)
        del ref, ref_optim
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(1, 1, context_parallel_size=2, expert_model_parallel_size=2)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        model, optim = _build(full_hf_config, groups, 987)
        _checkpoint(path / "initial", model, load=True)
        logits, loss, grads = _step(model, optim, groups, full_hf_config)
        torch.testing.assert_close(logits.float(), ref_logits.float(), rtol=0.07, atol=0.03)
        torch.testing.assert_close(loss, ref_loss, rtol=0.01, atol=0.01)
        assert grads.keys() == ref_grads.keys()
        for name, grad in grads.items():
            torch.testing.assert_close(
                grad, ref_grads[name], rtol=0.1, atol=0.003, msg=lambda detail: f"{name}: {detail}"
            )
        _checkpoint(path / "step1", model, optim)
        expected = _step(model, optim, groups, full_hf_config)
        del model, optim
        resumed, resumed_optim = _build(full_hf_config, groups, 456, init_on_meta=True)
        for name, buf in resumed.module.named_buffers():
            if name.endswith("ngram_embedding.weight"):
                buf.zero_()
        _checkpoint(path / "step1", resumed, resumed_optim, load=True)
        for name, buf in resumed.module.named_buffers():
            if name.endswith("ngram_embedding.weight"):
                assert (buf == (groups.ep.rank() + 1) * 0.03125).all()
        actual = _step(resumed, resumed_optim, groups, full_hf_config)
        torch.testing.assert_close(actual, expected, rtol=0.002, atol=1e-4)
    finally:
        Utils.destroy_model_parallel()
