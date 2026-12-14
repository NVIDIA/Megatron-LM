# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pipeline-parallel MCore model tests for MFSDP v2."""

import copy

import pytest
import torch

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import gradient_to_full_tensor
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.distributed.mfsdp_v2.mcore_utils import destroy_model_parallel
from tests.unit_tests.test_utilities import Utils


@pytest.fixture
def process_group_collection(distributed_setup):
    """Set up two pipeline stages and clean up their process groups afterward."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=2)
    yield ProcessGroupCollection.use_mpu_process_groups()
    destroy_model_parallel()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires at least 4 CUDA devices.")
def test_tied_embedding_gradients_allreduced(process_group_collection):
    """Pipelined training gives the tied embedding the same gradient as an unpipelined model.

    The first stage's root parameter group starts with the word embedding, but the last stage's
    starts with the final norm and only then the output layer. The tied weight therefore lands
    at different offsets, so a data-parallel rank holds different rows of it on each stage.
    """
    pg_collection = process_group_collection
    first_stage = pg_collection.pp.rank() == 0
    vocab_size, sequence_length, micro_batch_size, num_microbatches = 128, 16, 2, 2
    config = TransformerConfig(
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )

    # The reference holds all four layers on every rank, with a single tied weight that both the
    # embedding and the output layer use, so autograd sums the two uses' gradients.
    reference_config = copy.copy(config)
    reference_config.pipeline_model_parallel_size = 1
    reference_pg_collection = copy.copy(pg_collection)
    reference_pg_collection.pp, _ = torch.distributed.new_subgroups(group_size=1)
    reference_pg_collection.embd = reference_pg_collection.pp
    model_parallel_cuda_manual_seed(1234)
    reference = HybridModel(
        config=reference_config,
        hybrid_stack_spec=hybrid_stack_spec,
        vocab_size=vocab_size,
        max_sequence_length=sequence_length,
        hybrid_layer_pattern="*-*-",
        share_embeddings_and_output_weights=True,
        pg_collection=reference_pg_collection,
    ).cuda()
    pp_model = HybridModel(
        config=config,
        hybrid_stack_spec=hybrid_stack_spec,
        vocab_size=vocab_size,
        max_sequence_length=sequence_length,
        # An attention and an MLP layer on each of the two stages.
        hybrid_layer_pattern="*-|*-",
        pre_process=first_stage,
        post_process=not first_stage,
        share_embeddings_and_output_weights=True,
        pg_collection=pg_collection,
    ).cuda()
    # Start this rank's stage from the reference's weights. The first stage holds the embedding
    # and layers 0-1; the last stage holds layers 2-3, the final norm and its copy of the tied
    # weight.
    reference_layers = reference.decoder.layers[:2] if first_stage else reference.decoder.layers[2:]
    for pp_layer, reference_layer in zip(pp_model.decoder.layers, reference_layers, strict=True):
        pp_layer.load_state_dict(reference_layer.state_dict())
    if first_stage:
        pp_model.embedding.load_state_dict(reference.embedding.state_dict())
    else:
        pp_model.decoder.final_norm.load_state_dict(reference.decoder.final_norm.state_dict())
        with torch.no_grad():
            pp_model.output_layer.weight.copy_(reference.shared_embedding_or_output_weight())

    pp_fsdp_model = FullyShardedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            data_parallel_sharding_strategy="optim_grads_params",
        ),
        module=pp_model,
        pg_collection=pg_collection,
    )
    # As the training loop does, defer the outer reduction to the last microbatch and finish
    # gradient synchronization through finalize_model_grads.
    config.no_sync_func = pp_fsdp_model.no_sync
    config.finalize_model_grads_func = finalize_model_grads

    # Each data-parallel rank trains on its own microbatches, as in real training.
    def make_microbatches(data_parallel_rank: int) -> list[dict[str, torch.Tensor]]:
        generator = torch.Generator(device="cuda").manual_seed(data_parallel_rank)
        microbatches = []
        for _ in range(num_microbatches):
            tokens = torch.randint(
                vocab_size,
                (micro_batch_size, sequence_length + 1),
                generator=generator,
                device="cuda",
            )
            microbatches.append({"input_ids": tokens[:, :-1], "labels": tokens[:, 1:]})
        return microbatches

    position_ids = torch.arange(sequence_length, device="cuda").expand(micro_batch_size, -1)

    def forward_step(data_iterator, model):
        microbatch = next(data_iterator)
        output = model(
            input_ids=microbatch["input_ids"],
            position_ids=position_ids,
            attention_mask=None,
            labels=microbatch["labels"],
        )

        def loss_func(per_token_loss: torch.Tensor):
            loss = per_token_loss.mean()
            return loss, {"loss": loss.detach()}

        return output, loss_func

    get_forward_backward_func()(
        forward_step_func=forward_step,
        data_iterator=iter(make_microbatches(pg_collection.dp.rank())),
        model=[pp_fsdp_model],
        num_microbatches=num_microbatches,
        seq_length=sequence_length,
        micro_batch_size=micro_batch_size,
        p2p_communicator=P2PCommunicator(pp_group=pg_collection.pp, config=config),
        pg_collection=pg_collection,
    )

    # The pipeline averages over microbatches and data-parallel ranks, so the reference does too.
    data_parallel_size = pg_collection.dp.size()
    for data_parallel_rank in range(data_parallel_size):
        for microbatch in make_microbatches(data_parallel_rank):
            loss = reference(
                input_ids=microbatch["input_ids"],
                position_ids=position_ids,
                attention_mask=None,
                labels=microbatch["labels"],
            ).mean()
            (loss / (num_microbatches * data_parallel_size)).backward()

    weight = pp_fsdp_model.module.shared_embedding_or_output_weight()
    torch.testing.assert_close(
        gradient_to_full_tensor(weight), reference.shared_embedding_or_output_weight().grad
    )
