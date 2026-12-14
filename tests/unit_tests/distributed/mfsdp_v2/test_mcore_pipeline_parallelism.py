# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pipeline-parallel MCore model tests for MFSDP v2."""

import pytest
import torch

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import gradient_to_full_tensor
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.utils import get_attr_wrapped_model
from tests.unit_tests.distributed.mfsdp_v2.mcore_training_utils import (
    run_forward_backward_on_microbatches,
)
from tests.unit_tests.distributed.mfsdp_v2.mcore_utils import destroy_model_parallel
from tests.unit_tests.test_utilities import Utils


@pytest.fixture
def process_group_collection(distributed_setup):
    """Set up two pipeline stages and clean up their process groups afterward."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=2)
    yield ProcessGroupCollection.use_mpu_process_groups()
    destroy_model_parallel()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires at least 4 CUDA devices.")
def test_tied_embedding_gradients_sum_across_stages(process_group_collection):
    """Both pipeline stages end up with the sum of the tied embedding's per-stage gradients.

    The first stage's root parameter group starts with the word embedding, but the last stage's
    starts with the final layernorm and only then the output layer. The tied weight therefore lands
    at different offsets, so a data-parallel rank holds different rows of it on each stage.
    """
    first_stage = process_group_collection.pp.rank() == 0
    sequence_length, batch_size = 16, 2
    config = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )

    def build_stage() -> GPTModel:
        return GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=128,
            max_sequence_length=sequence_length,
            pre_process=first_stage,
            post_process=not first_stage,
            share_embeddings_and_output_weights=True,
            pg_collection=process_group_collection,
        ).cuda()

    model_parallel_cuda_manual_seed(1234)
    reference = build_stage()
    stage = build_stage()
    stage.load_state_dict(reference.state_dict())
    model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            data_parallel_sharding_strategy="optim_grads_params",
        ),
        module=stage,
        fsdp_unit_modules=[TransformerLayer],
        pg_collection=process_group_collection,
    )

    # Every rank draws the same data. The last stage takes random hidden states in place of the
    # first stage's output, and the first stage takes a random gradient in place of the last's.
    torch.manual_seed(0)
    input_ids = torch.randint(128, (batch_size, sequence_length), device="cuda")
    position_ids = torch.arange(sequence_length, device="cuda").expand(batch_size, -1)
    hidden_states = torch.randn(sequence_length, batch_size, config.hidden_size, device="cuda")
    output_grad = torch.randn(sequence_length, batch_size, config.hidden_size, device="cuda")

    def forward_backward(stage: torch.nn.Module) -> torch.Tensor:
        if first_stage:
            output = stage(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
            return (output * output_grad).sum()
        # As Megatron's pipeline schedules do, feed the input through the innermost model.
        get_attr_wrapped_model(stage, "set_input_tensor")(hidden_states)
        return stage(
            input_ids=input_ids, position_ids=position_ids, attention_mask=None, labels=input_ids
        ).sum()

    forward_backward(reference).backward()
    run_forward_backward_on_microbatches(model, lambda: forward_backward(model))
    finalize_model_grads([model], pg_collection=process_group_collection)

    # Every data-parallel rank saw the same data, so averaging over them leaves each stage's
    # dense gradient, and the two stages' gradients sum.
    expected = reference.shared_embedding_or_output_weight().grad
    torch.distributed.all_reduce(expected, group=process_group_collection.embd)
    weight = model.module.shared_embedding_or_output_weight()
    torch.testing.assert_close(gradient_to_full_tensor(weight), expected)
