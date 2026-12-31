# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Real two-rank tensor/sequence parallel Mini conversion and training checks."""

import pytest
import torch
from safetensors.torch import load_file, save_file

pytest.importorskip("transformers", minversion="5.24")

from transformers import Inkling2LoopForConditionalGeneration

from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.core.distributed import (
    DistributedDataParallel,
    DistributedDataParallelConfig,
    finalize_model_grads,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.bridge.inkling.test_inkling2_loop_execution import (
    assert_execution_close,
    build_random,
    export,
    input_ids,
    loss,
    tiny_config,
)
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or Utils.world_size % 2,
    reason="Needs CUDA and a multiple of two ranks",
)


@pytest.fixture(autouse=True)
def model_parallel():
    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(1234)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = old_tf32
    Utils.destroy_model_parallel()


@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_tensor_parallel_weights_logits_and_gradients(tmp_path_dist_ckpt, sequence_parallel):
    bridge, _, module = build_random()
    weights = export(bridge, module)
    source = tmp_path_dist_ckpt / f"mini_tp_source_sp{sequence_parallel}"
    if torch.distributed.get_rank() == 0:
        source.mkdir()
        tiny_config().save_pretrained(source)
        save_file(weights, source / "model.safetensors")
    torch.distributed.barrier()
    Utils.destroy_model_parallel()
    Utils.initialize_model_parallel(2, 1)
    model_parallel_cuda_manual_seed(1234)
    bridge = AutoBridge.from_hf_pretrained(source)
    config = bridge.get_model_config()
    config.seq_length = 16
    transformer = config.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = sequence_parallel
    transformer.gradient_accumulation_fusion = False
    module = bridge.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)[0]
    actual_weights = export(bridge, module)
    assert actual_weights.keys() == weights.keys()
    for name, weight in actual_weights.items():
        assert weight.dtype == weights[name].dtype
        torch.testing.assert_close(weight, weights[name], rtol=0, atol=0, msg=name)
    module.vision.requires_grad_(False)
    model = DistributedDataParallel(
        transformer,
        DistributedDataParallelConfig(overlap_grad_reduce=False),
        module,
        pg_collection=module.pg_collection,
    )
    native = Inkling2LoopForConditionalGeneration.from_pretrained(
        source, dtype=torch.float32, use_kernels=False
    ).cuda()
    # Core MoE requires SP for TP training. TP without SP is checked in eval mode.
    model.train(sequence_parallel)
    native.train(sequence_parallel)
    ids = input_ids()
    with torch.set_grad_enabled(sequence_parallel):
        actual = model(input_ids=ids, runtime_gather_output=True)
        expected = native(input_ids=ids, use_cache=False).logits
        assert_execution_close(actual, expected, atol=2e-5, rtol=2e-4, name="TP logits")
        if not sequence_parallel:
            return
        loss(actual, ids).backward()
        loss(expected, ids).backward()
    finalize_model_grads([model], pg_collection=module.pg_collection)
    with torch.no_grad():
        for parameter in native.parameters():
            parameter.copy_(
                parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
            )
        for parameter in module.parameters():
            parameter.copy_(
                parameter.main_grad if parameter.requires_grad else torch.zeros_like(parameter)
            )
    native.save_pretrained(
        tmp_path_dist_ckpt / "gradients", is_main_process=torch.distributed.get_rank() == 0
    )
    torch.distributed.barrier()
    expected_grads = load_file(tmp_path_dist_ckpt / "gradients" / "model.safetensors")
    actual_grads = export(bridge, module)
    assert actual_grads.keys() == expected_grads.keys()
    for name, gradient in actual_grads.items():
        if not name.endswith(".mlp.gate.bias"):
            assert_execution_close(gradient, expected_grads[name], atol=5e-5, rtol=5e-3, name=name)
