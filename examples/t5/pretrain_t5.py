# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.

"""Pretrain T5"""

from copy import deepcopy
from functools import partial
from typing import Optional, Union

import torch

import megatron
from megatron.core import tensor_parallel
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.t5_dataset import (
    T5MaskedWordPieceDataset,
    T5MaskedWordPieceDatasetConfig,
)
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.enums import ModelType
from megatron.core.models.T5 import T5Model
from megatron.core.models.T5.t5_spec import (
    get_t5_decoder_with_local_block_spec,
    get_t5_decoder_with_transformer_engine_block_spec,
    get_t5_encoder_with_local_block_spec,
    get_t5_encoder_with_transformer_engine_block_spec,
)
from megatron.core.process_groups_config import (
    ProcessGroupCollection,
    global_process_group_fallback,
)
from megatron.core.utils import get_attr_wrapped_model, get_pg_rank
from megatron.training import get_args, get_timers, pretrain, print_rank_0
from megatron.training.argument_utils import pretrain_cfg_container_from_args
from megatron.training.arguments import parse_and_validate_args
from megatron.training.global_vars import get_run_config, get_tokenizer, set_run_config
from megatron.training.losses import build_loss_func, language_model_loss
from megatron.training.vocab_utils import model_vocab_size

"""
Pipeline parallelism for T5

T5 is a model architecture with both encoder and decoder blocks.
Consequently, pipeline parallelism is implemented slightly differently
compared to architectures like GPT and BERT.

In particular, when pipeline_model_parallel_world_size > 1, each stage
either executes an encoder block or a decoder block. The
--pipeline-model-parallel-split-rank argument controls the rank at which
the split happens: all ranks lower than this argument execute the
encoder block, and all ranks equal to or higher than this argument value
execute the decoder block.

In the encoder section of the model, only one tensor is sent downstream:
the intermediate encoder_hidden_state. In the decoder section of the
model, two tensors are sent downstream in the forward pass: the fully
computed encoder_hidden_state, and the intermediate decoder_hidden_state.

In particular, these are the shapes of the tensors sent between
different workers:
    If rank is in decoder section:
        intermediate decoder_hidden_state (pre-transpose),
        complete encoder_hidden_state (post-transpose).
    If rank is at boundary between encoder and decoder sections:
        complete encoder_hidden_state (post-transpose).
    If rank is in encoder section:
        intermediate encoder_hidden_state (pre-transpose).

Additionally, we have code in the backward_step function in schedules.py
to accumulate the encoder_hidden_state gradient across skip connections
(encoder_hidden_state fed in as input to each layer in the decoder).
"""


def model_provider(
    pre_process=True,
    post_process=True,
    add_encoder=True,
    add_decoder=True,
    config=None,
    pg_collection=None,
) -> T5Model:
    """Builds the model.

    Args:
        pre_process (bool, optional): Set to true if you need to
            compute embedings. Defaults to True.
        post_process (bool, optional): Set to true if you need to want to
            compute output logits/loss. Defaults to True.
        add_encoder (bool, optional): Defaults to True
        add_decoder (bool, optional): Defaults to True
        config (TransformerConfig, optional): Transformer configuration of the model. Defaults
            to the one of the run config.
        pg_collection (ProcessGroupCollection, optional): Process groups the model is built on;
            get_model() passes the run's. Omitting it is deprecated: the groups are then built
            from the global parallel state, with a ProcessGroupFallbackWarning.
    Returns:
        T5Model: The returned T5 model
    """
    if pg_collection is None:
        with global_process_group_fallback(
            "pretrain_t5.model_provider", deprecated_in="0.21", removed_in="0.23"
        ):
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()

    cfg = get_run_config()

    if config is None:
        config = cfg.model.transformer

    encoder_config = deepcopy(config)
    encoder_config.num_layers = cfg.model.encoder_num_layers

    if config.pipeline_model_parallel_size > 1:
        raise ValueError("Pipeline parallelism is not supported for T5.")

    encoder_layers_per_pipeline = (
        encoder_config.num_layers // encoder_config.pipeline_model_parallel_size
    )
    decoder_layers_per_pipeline = config.num_layers // config.pipeline_model_parallel_size

    if config.transformer_impl == "local":
        en_block_spec = get_t5_encoder_with_local_block_spec(encoder_layers_per_pipeline)
        de_block_spec = get_t5_decoder_with_local_block_spec(decoder_layers_per_pipeline)
    elif config.transformer_impl == "transformer_engine":
        en_block_spec = get_t5_encoder_with_transformer_engine_block_spec(
            encoder_layers_per_pipeline
        )
        de_block_spec = get_t5_decoder_with_transformer_engine_block_spec(
            decoder_layers_per_pipeline
        )

    print_rank_0('building T5 model ...')
    model = T5Model(
        config=config,
        encoder_config=encoder_config,
        transformer_encoder_layer_spec=en_block_spec,
        transformer_decoder_layer_spec=de_block_spec,
        vocab_size=model_vocab_size(
            cfg.model.vocab_size,
            should_pad_vocab=cfg.model.should_pad_vocab,
            make_vocab_size_divisible_by=cfg.model.make_vocab_size_divisible_by,
            tensor_model_parallel_size=cfg.model.transformer.tensor_model_parallel_size,
        ),
        max_sequence_length=cfg.model.seq_length,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=cfg.model.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=cfg.model.share_embeddings_and_output_weights,
        position_embedding_type=cfg.model.position_embedding_type,
        rotary_percent=cfg.model.rotary_percent,
        seq_len_interpolation_factor=cfg.model.seq_len_interpolation_factor,
        relative_attention_num_buckets=cfg.model.relative_attention_num_buckets,
        relative_attention_max_distance=cfg.model.relative_attention_max_distance,
        add_encoder=add_encoder,
        add_decoder=add_decoder,
        pg_collection=pg_collection,
    )

    return model


def get_batch(data_iterator, use_local, tp_group=None):
    """Build the batch.

    Args:
        data_iterator: Iterator over the samples, None on ranks that do not read them.
        use_local: Whether the model uses the local transformer implementation.
        tp_group: Tensor-parallel group of the model, from whose first rank the batch is
            broadcast. Omitting it is deprecated: the group is then taken from the global
            parallel state, with a ProcessGroupFallbackWarning.
    """

    keys = ['text_enc', 'text_dec', 'labels', 'loss_mask', 'enc_mask', 'dec_mask']
    datatype = torch.int64

    # Broadcast data.
    if data_iterator is not None:
        data = next(data_iterator)
    else:
        data = None
    data_b = tensor_parallel.broadcast_data(keys, data, datatype, tp_group=tp_group)

    # Unpack.
    tokens_enc = data_b['text_enc'].long()
    tokens_dec = data_b['text_dec'].long()
    labels = data_b['labels'].long()
    loss_mask = data_b['loss_mask'].float()
    enc_mask = data_b['enc_mask'] < 0.5
    dec_mask = data_b['dec_mask'] < 0.5

    # Configure attention mask based on different conditions
    # (e.g., transformer-impl, TE versions, TE backends)
    enc_mask, dec_mask, enc_dec_mask = T5MaskedWordPieceDataset.config_attention_mask(
        tokens_enc, tokens_dec, enc_mask, dec_mask, use_local
    )

    return tokens_enc, tokens_dec, loss_mask, labels, enc_mask, dec_mask, enc_dec_mask


def forward_step(data_iterator, model: T5Model, *, loss_func=language_model_loss):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model (T5Model): The T5 Model
    """

    args = get_args()
    timers = get_timers()

    # Get the batch.
    timers('batch generator', log_level=2).start()
    use_local = args.transformer_impl == "local"
    tokens_enc, tokens_dec, loss_mask, lm_labels, enc_mask, dec_mask, enc_dec_mask = get_batch(
        data_iterator, use_local, tp_group=get_attr_wrapped_model(model, "pg_collection").tp
    )
    timers('batch generator').stop()

    # Forward model lm_labels
    output_tensor = model(
        tokens_enc, tokens_dec, enc_mask, dec_mask, enc_dec_mask, lm_labels=lm_labels
    )

    return output_tensor, partial(loss_func, loss_mask, model=model)


def train_valid_test_datasets_provider(
    train_val_test_num_samples: int, pg_collection: Optional[ProcessGroupCollection] = None
):
    """Build the train test and validation datasets.

    Args:
        train_val_test_num_samples : A list containing the number of samples
            in train test and validation.
        pg_collection: Process groups of the run. The first rank of its tensor-parallel group
            builds the datasets. Omitting it is deprecated: the groups are then built from the
            global parallel state, with a ProcessGroupFallbackWarning.
    """
    if pg_collection is None:
        with global_process_group_fallback(
            "pretrain_t5.train_valid_test_datasets_provider",
            deprecated_in="0.21",
            removed_in="0.23",
        ):
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp"])
    if pg_collection.tp is None:
        raise ValueError("train_valid_test_datasets_provider requires pg_collection.tp")
    tp_group = pg_collection.tp

    cfg = get_run_config()
    args = get_args()
    tokenizer = get_tokenizer()

    config = T5MaskedWordPieceDatasetConfig(
        random_seed=cfg.rng.seed,
        sequence_length=cfg.model.encoder_seq_length,
        sequence_length_decoder=cfg.model.decoder_seq_length,
        blend=get_blend_from_list(args.data_path),
        blend_per_split=[
            get_blend_from_list(args.train_data_path),
            get_blend_from_list(args.valid_data_path),
            get_blend_from_list(args.test_data_path),
        ],
        split=args.split,
        path_to_cache=args.data_cache_path,
        tokenizer=tokenizer,
        masking_probability=args.mask_prob,
        short_sequence_probability=args.short_seq_prob,
        masking_max_ngram=10,
        masking_do_full_word=True,
        masking_do_permutation=False,
        masking_use_longer_ngrams=False,
        masking_use_geometric_distribution=True,
        mid_level_dataset_surplus=args.mid_level_dataset_surplus,
        allow_ambiguous_pad_tokens=args.allow_ambiguous_pad_tokens,
    )

    print_rank_0('> building train, validation, and test datasets for T5 ...')

    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        T5MaskedWordPieceDataset,
        train_val_test_num_samples,
        lambda: get_pg_rank(tp_group) == 0,
        config,
    ).build()

    print_rank_0("> finished creating T5 datasets ...")

    return train_ds, valid_ds, test_ds


def t5_embedding_ranks(pp_ranks):
    """T5's embedding ranks consist of the first and last ranks of the pipeline.
    Args:
        pp_ranks: A list of global ranks that constitute a pipeline group.
    """
    first_rank = pp_ranks[0]
    last_rank = pp_ranks[-1]

    if len(pp_ranks) == 1:
        return [first_rank]
    else:
        return [first_rank, last_rank]


def t5_position_embedding_ranks(pp_ranks):
    """T5's positional embeddings are on the first rank stage
    Args:
        pp_ranks: A list of global ranks that constitute a pipeline group.
    """
    return [pp_ranks[0]]


if __name__ == "__main__":

    # Temporary for transition to core datasets
    train_valid_test_datasets_provider.is_distributed = True

    args = parse_and_validate_args(args_defaults={'tokenizer_type': 'BertWordPieceLowerCase'})
    from megatron.training.argument_utils import model_config_from_args
    from megatron.training.models import T5ModelConfig

    model_cfg = model_config_from_args(args, model_config_cls=T5ModelConfig)
    full_config = pretrain_cfg_container_from_args(args, model_cfg)
    set_run_config(full_config)
    pretrain(
        full_config,
        train_valid_test_datasets_provider,
        ModelType.encoder_or_decoder,
        partial(forward_step, loss_func=build_loss_func(full_config)),
        model_provider,
        get_embedding_ranks=t5_embedding_ranks,
        get_position_embedding_ranks=t5_position_embedding_ranks,
    )
