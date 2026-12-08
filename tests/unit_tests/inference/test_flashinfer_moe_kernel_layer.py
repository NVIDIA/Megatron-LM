# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""FlashInfer CUTLASS and TRT-LLM routed MXFP8 ClampedRelu2 through a whole inference MoE layer.

Runs a tanh-clamped squared-ReLU MXFP8 MoE layer over the NVLS dispatcher with an idle EP rank
and padded rows, once per kernel (inference_flashinfer_moe_kernel 'cutlass' and 'trtllm') on
identical weights. Checks that CUDA-graph replay matches eager, that padding never reaches the
output, and that the two kernels agree within the MXFP8 noise floor.
"""

import dataclasses

import pytest
import torch

from megatron.core.activations import squared_relu
from megatron.core.inference.moe.flashinfer_mxfp8 import (
    FlashInferCutlassMXFP8Weight,
    FlashInferRoutedMXFP8Weight,
)
from megatron.core.inference.utils import InferenceMode
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

_ROWS = 16  # fixed per-rank rows, as in a CUDA graph bucket
_MAX_TOKENS = 64


def _routed_clamped_relu2_available() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        return False
    from megatron.core.inference.moe.flashinfer_mxfp8 import (
        flashinfer_routed_mxfp8_supports_clamped_relu2,
    )

    return flashinfer_routed_mxfp8_supports_clamped_relu2()


pytestmark = pytest.mark.skipif(
    not _routed_clamped_relu2_available(),
    reason="TRT-LLM routed ClampedRelu2 needs SM10x and FlashInfer >= 0.7.7rc1",
)


@pytest.mark.parametrize(
    ("tp", "etp", "sequence_parallel"),
    [pytest.param(1, 1, False, id="tp1-ep"), pytest.param(2, 2, True, id="tp2-etp2-sp")],
)
def test_moe_kernels_agree_through_nvls_layer(tp, etp, sequence_parallel):
    from megatron.core.fp8_utils import get_fp8_context
    from megatron.core.inference.quantization.utils import quantize_model_to_mxfp8
    from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
    from megatron.core.models.gpt.moe_module_specs import get_inference_optimized_moe_spec
    from megatron.core.parallel_state import get_expert_tensor_and_model_parallel_group
    from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher

    world = Utils.world_size
    if world < 2 or world % tp or world & (world - 1):
        pytest.skip("needs a power-of-two world size divisible by TP")
    ep = world // etp
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp,
        expert_model_parallel_size=ep,
        expert_tensor_parallel_size=etp,
    )
    try:
        torch.manual_seed(31)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            num_moe_experts=8,
            moe_ffn_hidden_size=256,
            moe_router_topk=2,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_dtype="fp32",
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            activation_func=squared_relu,
            activation_func_tanh_clamp_scale=0.5,
            normalization="RMSNorm",
            add_bias_linear=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            transformer_impl="inference_optimized",
            tensor_model_parallel_size=tp,
            expert_model_parallel_size=ep,
            expert_tensor_parallel_size=etp,
            sequence_parallel=sequence_parallel,
            attention_backend=AttnBackend.local,
            inference_grouped_gemm_backend="flashinfer",
            inference_moe_token_dispatcher_type="nvls",
            fp8="hybrid",
            fp8_recipe="mxfp8",
            fp8_param=True,
        )
        tp_ep_group = get_expert_tensor_and_model_parallel_group()
        NVLSAllGatherVDispatcher._delete_buffers()
        NVLSAllGatherVDispatcher.allocate_buffers(
            per_rank_worst_case_token_count=_MAX_TOKENS,
            topk=config.moe_router_topk,
            hidden_size=config.hidden_size,
            tp_ep_group=tp_ep_group,
        )
        layers = {}
        for kernel in ("cutlass", "trtllm"):
            kernel_config = dataclasses.replace(config, inference_flashinfer_moe_kernel=kernel)
            with get_fp8_context(kernel_config, 0, is_init=True):
                layers[kernel] = get_inference_optimized_moe_spec()(config=kernel_config)
                layers[kernel] = layers[kernel].cuda().eval()
        layers["trtllm"].load_state_dict(layers["cutlass"].state_dict())
        for layer in layers.values():
            quantize_model_to_mxfp8(layer, backend="triton")

        rank = torch.distributed.get_rank()
        tp_rank = rank % tp
        # Rank 0's token group is idle (zero real tokens, all padding); the others hold a
        # partial bucket, so padded rows sit after the real ones.
        group = rank // tp
        real = 0 if group == 0 else min(_ROWS, 3 + 5 * group)
        live_count = torch.full((1,), real, dtype=torch.int32, device="cuda")
        NVLSAllGatherVDispatcher.set_real_token_count_tensor(live_count)
        generator = torch.Generator(device="cuda").manual_seed(100 + group)
        full = torch.randn(_ROWS, 1, config.hidden_size, device="cuda", generator=generator)
        full = (full * 4).to(torch.bfloat16)  # push pre-activations past the clamp scale
        local_rows = _ROWS // tp if sequence_parallel else _ROWS
        hidden = full[tp_rank * local_rows : (tp_rank + 1) * local_rows].clone().contiguous()

        eager, outputs = {}, {}
        with torch.no_grad(), InferenceMode.active():
            for kernel, layer in layers.items():
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(2):
                        eager[kernel] = layer(hidden)[0].clone()
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    outputs[kernel] = layer(hidden)[0]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(outputs[kernel], eager[kernel]), kernel
            assert isinstance(layers["cutlass"].experts._fc1_weight, FlashInferCutlassMXFP8Weight)
            assert isinstance(layers["trtllm"].experts._fc1_weight, FlashInferRoutedMXFP8Weight)

        first_real = tp_rank * local_rows
        real_rows = max(0, min(local_rows, real - first_real))
        for kernel in layers:
            assert torch.isfinite(eager[kernel]).all()
            # Padding rows never reach the output.
            assert torch.count_nonzero(eager[kernel][real_rows:]) == 0
        if real_rows:
            cutlass, trtllm = (eager[k][:real_rows].float() for k in ("cutlass", "trtllm"))
            assert torch.count_nonzero(cutlass) > 0
            relative_l2 = torch.linalg.vector_norm(trtllm - cutlass) / torch.linalg.vector_norm(
                cutlass
            )
            assert relative_l2 < 0.02, relative_l2.item()
    finally:
        NVLSAllGatherVDispatcher._delete_buffers()
        NVLSAllGatherVDispatcher.set_real_token_count_tensor(None)
        SymmetricMemoryManager.destroy()
        Utils.destroy_model_parallel()
