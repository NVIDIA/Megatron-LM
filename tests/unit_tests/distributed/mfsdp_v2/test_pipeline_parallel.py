# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pipeline-parallel tests for MFSDP v2.

``virtual_pipeline_model_parallel_size > 1`` manifests as multiple model chunks
on a rank, and ``wrap_model_chunks_with_ddp`` wraps each chunk in its own
``FullyShardedDataParallelV2``. For MFSDP v2 the helper opens one ambient
``fully_shard_context`` around the whole per-chunk loop; each chunk's adapter
joins it through ``current_fully_shard_context()`` instead of opening a second
context, and the helper finalizes the shared context exactly once after the
loop. ``test_shared_context_across_virtual_pipeline_chunks`` drives the helper
directly and asserts that all wrapped chunks share the same ``FsdpContext``.

The first and last stages each hold a copy of a tied embedding/output weight, and
``finalize_model_grads`` all-reduces its gradient across them.
``test_tied_embedding_gradients_sum_across_stages`` checks that sum when the two
stages pack the weight differently.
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
    gradient_to_full_tensor,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.execution_order import (
    ExecutionEvent,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.fully_shard import (
    current_fully_shard_context,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.fully_sharded_optimizer import FullyShardedOptimizer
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


class _SharedEmbeddingChunk(LanguageModule):
    """One pipeline stage with either the canonical embedding or its output copy."""

    def __init__(
        self, config: TransformerConfig, pg_collection: ProcessGroupCollection, device: torch.device
    ) -> None:
        super().__init__(config, pg_collection)
        self.pre_process = self.pp_group.rank() == 0
        self.post_process = not self.pre_process
        self.share_embeddings_and_output_weights = True
        self.device = device
        if self.pre_process:
            self.embedding = nn.Module()
            self.embedding.word_embeddings = nn.Embedding(8, 4, device=device)
        else:
            self.output_layer = nn.Linear(4, 8, bias=False, device=device)
        self.setup_embeddings_and_output_layer()

    def forward(self) -> torch.Tensor:
        """Produce known gradients for the embedding and output weights."""
        if self.pre_process:
            return self.embedding.word_embeddings(torch.arange(8, device=self.device)).sum()
        return self.output_layer(torch.full((1, 4), 4.0, device=self.device)).sum()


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
def test_shared_parameters_are_excluded_from_grad_norm(distributed_setup, process_group_collection):
    """Count a shared embedding gradient once across its two pipeline stages."""
    device = distributed_setup.device
    config = TransformerConfig(
        num_layers=2,
        hidden_size=4,
        num_attention_heads=1,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
    )
    chunk = _SharedEmbeddingChunk(config, process_group_collection, device)
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=_mfsdp_v2_ddp_config(),
        module=chunk,
        pg_collection=process_group_collection,
    )
    optimizer = get_megatron_optimizer(
        OptimizerConfig(optimizer="sgd", lr=1.0e-3), [model], pg_collection=process_group_collection
    )
    assert isinstance(optimizer, FullyShardedOptimizer)

    model().backward()
    finalize_model_grads([model], pg_collection=process_group_collection)

    # The embedding all-reduce sums contributions of 1 and 4 at each of 32 entries.
    torch.testing.assert_close(optimizer.get_grad_norm(), torch.tensor(800.0, device=device).sqrt())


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


_VOCAB_SIZE = 10
_HIDDEN_SIZE = 8
_BATCH_SIZE = 4
# With 4 data-parallel ranks, the 16-row group splits into 4 rows per rank, so rank 0 holds rows
# 0-3 of the tied weight on the first stage and none of it on the last.
_LAYER_ROWS = 6


class _TiedEmbeddingStage(nn.Module):
    """A first or last pipeline stage holding a copy of the tied embedding/output weight.

    Like a GPT model, the first stage starts with the embedding and the last stage ends with the
    output layer. The tied weight therefore lands at a different offset of each stage's parameter
    group, and a data-parallel rank holds different rows of it on each stage.
    """

    def __init__(self, config: TransformerConfig, first_stage: bool) -> None:
        super().__init__()
        self.config = config
        self.pre_process = first_stage
        self.share_embeddings_and_output_weights = True
        if first_stage:
            self.embedding = nn.Embedding(_VOCAB_SIZE, _HIDDEN_SIZE)
            self.layer = nn.Linear(_HIDDEN_SIZE, _LAYER_ROWS, bias=False)
        else:
            self.layer = nn.Linear(_HIDDEN_SIZE, _LAYER_ROWS, bias=False)
            self.output_layer = nn.Linear(_HIDDEN_SIZE, _VOCAB_SIZE, bias=False)

    def shared_embedding_or_output_weight(self) -> nn.Parameter:
        return (self.embedding if self.pre_process else self.output_layer).weight

    def forward(self, inputs: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
        # Weighting the outputs gives every row of the tied weight a different gradient. The layer
        # is there only to shift the tied weight within the parameter group, so on the first stage
        # it reads the coefficients rather than adding to the embedding gradient.
        if self.pre_process:
            return (self.embedding(inputs) * coefficients).sum() + self.layer(coefficients).sum()
        return (self.output_layer(inputs) * coefficients).sum() + self.layer(inputs).sum()


def _tied_stage_inputs(first_stage: bool, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Inputs for one stage, the same on every data-parallel rank.

    The first stage takes token ids and weights the embeddings; the last stage takes hidden
    states and weights the logits.
    """
    generator = torch.Generator().manual_seed(0 if first_stage else 1)
    if first_stage:
        inputs = torch.randint(_VOCAB_SIZE, (_BATCH_SIZE,), generator=generator)
        coefficients = torch.randn(_BATCH_SIZE, _HIDDEN_SIZE, generator=generator)
    else:
        inputs = torch.randn(_BATCH_SIZE, _HIDDEN_SIZE, generator=generator)
        coefficients = torch.randn(_BATCH_SIZE, _VOCAB_SIZE, generator=generator)
    return inputs.to(device), coefficients.to(device)


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires at least 4 CUDA devices.")
def test_tied_embedding_gradients_sum_across_stages(distributed_setup, process_group_collection):
    """Both pipeline stages end up with the sum of the tied weight's per-stage gradients."""
    device = distributed_setup.device
    first_stage = process_group_collection.pp.rank() == 0
    config = TransformerConfig(
        num_layers=2,
        hidden_size=_HIDDEN_SIZE,
        num_attention_heads=1,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
    )
    torch.manual_seed(0)
    model = FullyShardedDataParallel(
        config,
        _mfsdp_v2_ddp_config(),
        _TiedEmbeddingStage(config, first_stage).to(device),
        fsdp_unit_modules=[_TiedEmbeddingStage],
        pg_collection=process_group_collection,
    )

    with model.module.context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER):
        model(*_tied_stage_inputs(first_stage, device)).backward()
    finalize_model_grads([model], pg_collection=process_group_collection)

    # The embedding gradient adds each token's coefficients to its row, and the output layer's
    # is c.T @ x. Every data-parallel rank sees the same inputs, so averaging over them leaves
    # each stage's dense gradient, and the stages' gradients sum.
    token_ids, embedding_coefficients = _tied_stage_inputs(True, device)
    hidden, logit_coefficients = _tied_stage_inputs(False, device)
    expected = torch.zeros(_VOCAB_SIZE, _HIDDEN_SIZE, device=device)
    expected.index_add_(0, token_ids, embedding_coefficients)
    expected += logit_coefficients.t() @ hidden
    weight = model.module.shared_embedding_or_output_weight()
    torch.testing.assert_close(gradient_to_full_tensor(weight), expected)
