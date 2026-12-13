# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pipeline-parallel context-sharing test for MFSDP v2.

``virtual_pipeline_model_parallel_size > 1`` manifests as multiple model chunks
on a rank, and ``wrap_model_chunks_with_ddp`` wraps each chunk in its own
``FullyShardedDataParallelV2``. For MFSDP v2 the helper opens one ambient
``fully_shard_context`` around the whole per-chunk loop; each chunk's adapter
joins it through ``current_fully_shard_context()`` instead of opening a second
context, and the helper finalizes the shared context exactly once after the
loop. This test drives the helper directly and asserts that all wrapped chunks
share the same ``FsdpContext``.
"""

from contextlib import nullcontext

import pytest
import torch
import torch.nn as nn

from megatron.core.distributed import DistributedDataParallelConfig, FullyShardedDataParallel
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallelV2
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    GradientFinalizationMode,
    PrefetchOrder,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.execution_order import (
    ExecutionEvent,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.fully_shard import (
    current_fully_shard_context,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from megatron.training.training import wrap_model_chunks_with_ddp
from tests.unit_tests.distributed.mfsdp_v2.mcore_utils import destroy_model_parallel
from tests.unit_tests.test_utilities import Utils


class _VirtualPipelineChunk(nn.Module):
    """One virtual-pipeline stage: a tiny dense block with its own parameters."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        # finalize_model_grads reads the model config and embedding-sharing contract.
        self.config = config
        # This dense chunk has no input embeddings. The finalizer also uses this
        # attribute to locate the underlying MCore model through its wrappers.
        self.pre_process = False
        self.share_embeddings_and_output_weights = False
        self.fc = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _mfsdp_v2_ddp_config() -> DistributedDataParallelConfig:
    """A DistributedDataParallelConfig accepted by MFSDP v2 validation."""
    return DistributedDataParallelConfig(
        use_megatron_fsdp=True,
        megatron_fsdp_version=2,
        data_parallel_sharding_strategy="optim_grads_params",
    )


@pytest.fixture
def process_group_collection(distributed_setup):
    """Reset model-parallel state before distributed_setup tears down the groups."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=2)
    yield ProcessGroupCollection.use_mpu_process_groups()
    destroy_model_parallel()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires at least 2 CUDA devices.")
def test_shared_context_across_virtual_pipeline_chunks(distributed_setup, process_group_collection):
    """Shared chunks record their complete execution across separate backward calls."""
    device = distributed_setup.device

    # The ambient context is shared for both ordinary PP and VPP wrapping.
    config = TransformerConfig(
        num_layers=4,
        hidden_size=16,
        num_attention_heads=1,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=2,
    )

    chunks = [
        _VirtualPipelineChunk(config).to(device=device, dtype=torch.bfloat16) for _ in range(2)
    ]
    wrapped_chunks = wrap_model_chunks_with_ddp(
        chunks,
        config,
        _mfsdp_v2_ddp_config(),
        DP=FullyShardedDataParallel,
        pg_collection=process_group_collection,
        disable_bucketing_per_chunk=[False] * len(chunks),
    )

    # Every chunk is an MFSDP v2 wrapper whose root is an FsdpModule.
    assert len(wrapped_chunks) == len(chunks)
    for wrapped_chunk in wrapped_chunks:
        assert isinstance(wrapped_chunk, FullyShardedDataParallelV2)
        assert isinstance(wrapped_chunk.module, FsdpModule)

    # The whole point of the feature: all chunks share ONE context, so each chunk
    # must report the same context object as the first one.
    context = wrapped_chunks[0].module.context
    for wrapped_chunk in wrapped_chunks:
        assert wrapped_chunk.module.context is context

    # The shared context was finalized exactly once after the loop, so it is
    # ready to drive forward/backward without an extra finalize.
    context.ensure_finalized()

    # The helper left no ambient context behind: the chunks joined its scope and
    # that scope, which owned the only finalize call, has since exited.
    assert current_fully_shard_context() is None

    assert context.prefetch_order is PrefetchOrder.RECORDED
    inputs = torch.ones(2, 16, device=device, dtype=torch.bfloat16)
    backward_events = []
    for chunk in reversed(wrapped_chunks):
        backward_events.append(ExecutionEvent(chunk.module, ExecutionEvent.Kind.PRE_BACKWARD))
        backward_events.append(
            ExecutionEvent(chunk.module, ExecutionEvent.Kind.POST_ACCUMULATE_GRAD)
        )
    expected = (
        [ExecutionEvent(chunk.module, ExecutionEvent.Kind.PRE_FORWARD) for chunk in wrapped_chunks]
        + backward_events
    ) * 2
    with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER):
        for _ in range(2):
            for chunk in wrapped_chunks:
                chunk.zero_grad(set_to_none=True)
            for microbatch in range(2):
                with wrapped_chunks[0].no_sync() if microbatch == 0 else nullcontext():
                    outputs = [chunk(inputs) for chunk in wrapped_chunks]
                    for output in reversed(outputs):
                        output.float().sum().backward()
            # Exercise production schedule completion so a missing context.post_backward()
            # in finalize_model_grads cannot be hidden by calling it directly in the test.
            finalize_model_grads(wrapped_chunks, pg_collection=process_group_collection)
            assert not context.is_recording_execution_order
            assert list(context.execution_order) == expected
            assert context.execution_order.position == 0
            # Each of two microbatches contributes two to every weight gradient.
            for chunk in wrapped_chunks:
                for parameter in chunk.parameters():
                    torch.testing.assert_close(
                        parameter.grad, torch.full_like(parameter.grad, 4), rtol=0, atol=0
                    )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires at least 2 CUDA devices.")
def test_tied_embedding_shared_attribute_and_grad_stats(
    distributed_setup, process_group_collection
):
    """MFSDP v2 must preserve .shared on PP>=2 tied embeddings and count grad stats once."""
    from megatron.core import parallel_state
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
    from megatron.core.optimizer.fully_sharded_optimizer import count_replication
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    device = distributed_setup.device
    model_parallel_cuda_manual_seed(42)
    pp_rank = parallel_state.get_pipeline_model_parallel_rank()
    pre_process = pp_rank == 0
    post_process = pp_rank == 1

    config = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        pipeline_model_parallel_size=2,
        bf16=False,
        params_dtype=torch.float32,
        pipeline_dtype=torch.float32,
    )
    model = GPTModel(
        config=config,
        transformer_layer_spec=get_gpt_layer_local_spec(),
        vocab_size=128,
        max_sequence_length=16,
        pre_process=pre_process,
        post_process=post_process,
        share_embeddings_and_output_weights=True,
        pg_collection=process_group_collection,
    ).to(device)

    fsdp_model = FullyShardedDataParallel(
        config=config,
        ddp_config=_mfsdp_v2_ddp_config(),
        module=model,
        pg_collection=process_group_collection,
    )
    if post_process:
        assert getattr(fsdp_model.module.output_layer.weight, "shared", False) is True

    opt_cfg = OptimizerConfig(
        optimizer="adam", lr=1e-3, bf16=False, use_distributed_optimizer=False, clip_grad=1.0
    )
    optimizer = get_megatron_optimizer(opt_cfg, [fsdp_model])

    torch.manual_seed(100 + torch.distributed.get_rank())
    input_ids = torch.randint(0, 64, (2, 8), device=device)
    pos_ids = torch.arange(8, device=device).unsqueeze(0).expand(2, 8)
    if pre_process:
        hidden = fsdp_model(input_ids=input_ids, position_ids=pos_ids, attention_mask=None)
        hidden.float().pow(2).mean().backward()
    else:
        hidden_in = torch.randn(8, 2, 64, device=device, dtype=torch.float32, requires_grad=True)
        fsdp_model.module.set_input_tensor(hidden_in)
        logits = fsdp_model(input_ids=input_ids, position_ids=pos_ids, attention_mask=None)
        # Keep the top half of vocab rows at exact zero grad to verify count_zeros too.
        logits[:, :, :64].float().pow(2).mean().backward()

    finalize_model_grads([fsdp_model], pg_collection=process_group_collection)

    expected_norm_sq = torch.zeros((), dtype=torch.float32, device=device)
    expected_zeros = torch.zeros((), dtype=torch.float32, device=device)
    out_weight = fsdp_model.module.output_layer.weight if post_process else None
    for param in optimizer.get_parameters():
        if param.grad is None or (post_process and param is out_weight):
            continue
        rep = count_replication(param.grad)
        local_grad = param.grad.to_local()
        if local_grad.numel() > 0:
            expected_norm_sq += local_grad.float().pow(2).sum() / rep
            expected_zeros += (local_grad.numel() - torch.count_nonzero(local_grad)).float() / rep

    torch.distributed.all_reduce(expected_norm_sq, op=torch.distributed.ReduceOp.SUM)
    torch.distributed.all_reduce(expected_zeros, op=torch.distributed.ReduceOp.SUM)

    torch.testing.assert_close(
        optimizer.get_grad_norm(), expected_norm_sq.sqrt(), rtol=1e-5, atol=1e-6
    )
    assert optimizer.count_zeros() == pytest.approx(expected_zeros.item(), abs=1e-3)
