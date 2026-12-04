# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.

"""Pretrain BERT"""

from functools import partial

import torch
import torch.nn.functional as F

from megatron.core import tensor_parallel
from megatron.core.datasets.bert_dataset import (
    BERTMaskedWordPieceDataset,
    BERTMaskedWordPieceDatasetConfig,
)
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.enums import ModelType
from megatron.core.models.bert.bert_layer_specs import bert_layer_with_transformer_engine_spec
from megatron.core.models.bert.bert_model import BertModel
from megatron.core.process_groups_config import (
    ProcessGroupCollection,
    global_process_group_fallback,
)
from megatron.core.utils import get_attr_wrapped_model, get_pg_rank
from megatron.training import get_args, get_timers, pretrain, print_rank_0
from megatron.training.argument_utils import (
    model_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_and_validate_args
from megatron.training.global_vars import (
    get_run_config,
    get_tokenizer,
    set_run_config,
)
from megatron.training.models import BertModelConfig
from megatron.training.utils import average_losses_across_data_parallel_group
from megatron.training.vocab_utils import model_vocab_size


def model_provider(pre_process=True, post_process=True, vp_stage=None, config=None, pg_collection=None):
    """Build the model.

    Args:
        pre_process: Whether the model chunk embeds its input.
        post_process: Whether the model chunk computes the output and the losses.
        vp_stage: Virtual pipeline stage of the model chunk.
        config: Transformer configuration of the model. Defaults to the one of the run config.
        pg_collection: Process groups the model is built on; get_model() passes the run's.
            Omitting it is deprecated: the groups are then built from the global parallel
            state, with a ProcessGroupFallbackWarning.
    """
    if pg_collection is None:
        with global_process_group_fallback(
            "pretrain_bert.model_provider", deprecated_in="0.21", removed_in="0.23"
        ):
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()

    print_rank_0('building BERT model ...')

    cfg = get_run_config()
    if config is None:
        config = cfg.model.transformer
    num_tokentypes = 2 if cfg.model.bert_binary_head else 0

    transformer_layer_spec = cfg.model.transformer_layer_spec
    if transformer_layer_spec is None:
        transformer_layer_spec = bert_layer_with_transformer_engine_spec

    model = BertModel(
        config=config,
        transformer_layer_spec=transformer_layer_spec,
        vocab_size=model_vocab_size(
            cfg.model.vocab_size,
            should_pad_vocab=cfg.model.should_pad_vocab,
            make_vocab_size_divisible_by=cfg.model.make_vocab_size_divisible_by,
            tensor_model_parallel_size=cfg.model.transformer.tensor_model_parallel_size,
        ),
        max_sequence_length=cfg.model.seq_length,
        num_tokentypes=num_tokentypes,
        add_binary_head=cfg.model.bert_binary_head,
        share_embeddings_and_output_weights=cfg.model.share_embeddings_and_output_weights,
        parallel_output=True,
        pre_process=pre_process,
        post_process=post_process,
        vp_stage=vp_stage,
        pg_collection=pg_collection,
    )

    return model


def get_batch(data_iterator, tp_group=None):
    """Build the batch.

    Args:
        data_iterator: Iterator over the samples, None on ranks that do not read them.
        tp_group: Tensor-parallel group of the model, from whose first rank the batch is
            broadcast. Omitting it is deprecated: the group is then taken from the global
            parallel state, with a ProcessGroupFallbackWarning.
    """

    # Items and their type.
    keys = ['text', 'types', 'labels',
            'is_random', 'loss_mask', 'padding_mask']
    datatype = torch.int64

    # Broadcast data.
    if data_iterator is not None:
        data = next(data_iterator)
    else:
        data = None
    data_b = tensor_parallel.broadcast_data(keys, data, datatype, tp_group=tp_group)

    # Unpack.
    tokens = data_b['text'].long()
    types = data_b['types'].long()
    sentence_order = data_b['is_random'].long()
    loss_mask = data_b['loss_mask'].float()
    lm_labels = data_b['labels'].long()
    padding_mask = data_b['padding_mask'].long()

    return tokens, types, sentence_order, loss_mask, lm_labels, padding_mask


def loss_func(loss_mask, sentence_order, output_tensor, dp_group=None):
    """Loss function.

    Args:
        loss_mask: Mask of the tokens that count towards the masked-LM loss.
        sentence_order: Sentence-order labels of the samples.
        output_tensor: The masked-LM losses and the sentence-order logits of the model.
        dp_group: Data-parallel group over which the reported losses are averaged. Omitting it
            is deprecated: the group is then taken from the global parallel state, with a
            ProcessGroupFallbackWarning.
    """
    lm_loss_, sop_logits = output_tensor

    lm_loss_ = lm_loss_.float()
    loss_mask = loss_mask.float()
    lm_loss = torch.sum(
        lm_loss_.view(-1) * loss_mask.reshape(-1)) / loss_mask.sum()

    if sop_logits is not None:
        sop_loss = F.cross_entropy(sop_logits.view(-1, 2).float(),
                                   sentence_order.view(-1),
                                   ignore_index=-1)
        sop_loss = sop_loss.float()
        loss = lm_loss + sop_loss
        averaged_losses = average_losses_across_data_parallel_group(
            [lm_loss, sop_loss], group=dp_group
        )
        return loss, {'lm loss': averaged_losses[0],
                      'sop loss': averaged_losses[1]}
    else:
        loss = lm_loss
        averaged_losses = average_losses_across_data_parallel_group([lm_loss], group=dp_group)
        return loss, {'lm loss': averaged_losses[0]}


def forward_step(data_iterator, model):
    """Forward step."""
    cfg = get_run_config()
    timers = get_timers()
    pg_collection = get_attr_wrapped_model(model, "pg_collection")

    # Get the batch.
    timers('batch-generator', log_level=2).start()
    tokens, types, sentence_order, loss_mask, lm_labels, padding_mask = get_batch(
        data_iterator, tp_group=pg_collection.tp
    )
    timers('batch-generator').stop()

    if not cfg.model.bert_binary_head:
        types = None

    # Forward pass through the model.
    output_tensor = model(tokens, padding_mask,
                          tokentype_ids=types, lm_labels=lm_labels)

    # The losses are averaged over the data-parallel group that holds distinct samples.
    return output_tensor, partial(
        loss_func, loss_mask, sentence_order, dp_group=pg_collection.dp_gtp_remat
    )


def train_valid_test_datasets_provider(
    train_val_test_num_samples, vp_stage=None, pg_collection=None, *, sequence_length
):
    """Build train, valid, and test datasets.

    Args:
        train_val_test_num_samples: Target sizes of the train, validation and test datasets.
        vp_stage: Virtual pipeline stage of the model chunk the datasets feed.
        pg_collection: Process groups of the run. The first rank of its tensor-parallel group
            builds the datasets. Omitting it is deprecated: the groups are then built from the
            global parallel state, with a ProcessGroupFallbackWarning.
    """
    if pg_collection is None:
        with global_process_group_fallback(
            "pretrain_bert.train_valid_test_datasets_provider",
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

    config = BERTMaskedWordPieceDatasetConfig(
        random_seed=cfg.rng.seed,
        sequence_length=sequence_length,
        blend=get_blend_from_list(args.data_path),
        blend_per_split=[
            get_blend_from_list(args.train_data_path),
            get_blend_from_list(args.valid_data_path),
            get_blend_from_list(args.test_data_path)
        ],
        split=args.split,
        path_to_cache=args.data_cache_path,
        tokenizer=tokenizer,
        masking_probability=args.mask_prob,
        short_sequence_probability=args.short_seq_prob,
        masking_max_ngram=3,
        masking_do_full_word=True,
        masking_do_permutation=False,
        masking_use_longer_ngrams=False,
        masking_use_geometric_distribution=False,
        classification_head=cfg.model.bert_binary_head,
        mid_level_dataset_surplus=args.mid_level_dataset_surplus,
        allow_ambiguous_pad_tokens=args.allow_ambiguous_pad_tokens,
    )

    print_rank_0('> building train, validation, and test datasets '
                 'for BERT ...')

    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        BERTMaskedWordPieceDataset,
        train_val_test_num_samples,
        lambda: get_pg_rank(tp_group) == 0,
        config,
    ).build()

    print_rank_0("> finished creating BERT datasets ...")

    return train_ds, valid_ds, test_ds


if __name__ == "__main__":

    args = parse_and_validate_args(args_defaults={'tokenizer_type': 'BertWordPieceLowerCase'})
    model_cfg = model_config_from_args(args, model_config_cls=BertModelConfig)
    train_valid_test_datasets_provider = partial(
        train_valid_test_datasets_provider, sequence_length=args.seq_length
    )
    # Temporary for transition to core datasets
    train_valid_test_datasets_provider.is_distributed = True
    full_config = pretrain_cfg_container_from_args(args, model_cfg)
    set_run_config(full_config)
    pretrain(full_config, train_valid_test_datasets_provider,
             ModelType.encoder_or_decoder,
             forward_step, model_provider)
