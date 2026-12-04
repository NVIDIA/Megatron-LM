# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
"""Pretrain or SFT multimodal."""
import math
import os
import sys
from functools import partial

import torch

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir, os.path.pardir))
)

from dataloader_provider import is_first_or_last_stage, train_valid_test_dataloaders_provider
from model import model_provider, resolve_multimodal_sequence_lengths
from multimodal_args import add_multimodal_extra_args

from megatron.core import tensor_parallel
from megatron.core.distributed import TorchFullyShardedDataParallelConfig
from megatron.core.enums import ModelType
from megatron.core.models.multimodal.llava_model import IGNORE_INDEX, LLaVAModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.pipeline_parallel.utils import is_pp_last_stage
from megatron.core.process_groups_config import resolve_process_groups
from megatron.core.utils import get_attr_wrapped_model, nvtx_range_pop, nvtx_range_push
from megatron.training import get_args, get_run_config, get_timers, get_tokenizer, pretrain
from megatron.training.argument_utils import (
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_and_validate_args
from megatron.training.global_vars import set_run_config
from megatron.training.models import LLaVAModelConfig
from megatron.training.training import (
    update_packed_sequence_stats,
    update_seqlen_stats_from_cu_seqlens,
)


def _deduplicates_dataloader_across_context_parallel(args):
    """Whether one rank of each TP x CP group reads the batch for the whole group.

    Otherwise each tensor-parallel group reads its own batch.
    """
    return (
        getattr(args, "deduplicate_dataloader_across_context_parallel", False)
        and args.context_parallel_size > 1
    )


def get_batch(data_iterator, image_token_index, img_seq_len, pg_collection=None):
    """Generate a batch

    Note: attn_mask_type in layer_specs.py sets the attention mask. Attention mask is None here.

    Args:
        data_iterator: Iterator over this rank's micro-batches, or None on ranks without a
            dataloader.
        image_token_index: Token id of the image placeholder.
        img_seq_len: Number of image embeddings per image.
        pg_collection: Process groups of the model. The batch is read on the first rank of
            its tensor-parallel group (or of its TP x CP group with a dataloader deduplicated
            across context parallelism) and broadcast over that group; its pipeline-parallel
            group gives the stage. With --log-packed-sequence-stats, the batch is counted on
            the last pipeline stage at tensor- and context-parallel rank 0 of the collection.
            None falls back to the global parallel state with a ProcessGroupFallbackWarning;
            that fallback is deprecated.
    """
    args = get_args()
    deduplicate_across_context_parallel = _deduplicates_dataloader_across_context_parallel(args)
    required = ("tp", "pp")
    # The TP x CP group carries the batch only when the dataloader is deduplicated across CP.
    if deduplicate_across_context_parallel:
        required += ("tp_cp",)
    # The packed-sequence statistics count the batch only on context-parallel rank 0.
    if args.log_packed_sequence_stats:
        required += ("cp",)
    pg_collection = resolve_process_groups(
        pg_collection,
        owner="examples.multimodal.train.get_batch",
        required=required,
        deprecated_in="0.21",
        removed_in="0.23",
    )
    cfg = get_run_config()
    if not isinstance(cfg.model, LLaVAModelConfig):
        raise TypeError(
            f"Expected cfg.model to be LLaVAModelConfig, got {type(cfg.model).__name__}"
        )
    imgs = None
    tokens = None
    labels = None
    loss_mask = None
    attention_mask = None
    position_ids = None
    num_tiles = None
    num_frames = None
    packed_seq_params = None
    imgs_sizes = None
    vision_packed_seq_params = None
    has_pad_img = None
    samples_seen = None
    sample_lengths = None

    batch_broadcast_group = (
        pg_collection.tp_cp if deduplicate_across_context_parallel else pg_collection.tp
    )

    def broadcast(keys, dtype):
        return tensor_parallel.broadcast_data(keys, data, dtype, tp_group=batch_broadcast_group)

    # Dataloader doesn't run on the middle stages in a pipeline parallel model.
    pp_size = pg_collection.pp.size()
    if not is_first_or_last_stage(
        pp_size,
        getattr(args, "encoder_pipeline_model_parallel_size", 0),
        pg_collection=pg_collection,
    ):
        # Note these are all set to None above.
        return (
            tokens,
            labels,
            loss_mask,
            attention_mask,
            position_ids,
            imgs,
            num_tiles,
            num_frames,
            packed_seq_params,
            imgs_sizes,
            vision_packed_seq_params,
            has_pad_img,
            samples_seen,
        )

    # Broadcast data.
    nvtx_range_push("get_data")
    if data_iterator is not None and pg_collection.tp.rank() == 0:
        timers = get_timers()
        timers('dataloader-next', log_level=1).start()
        try:
            data = next(data_iterator)
        finally:
            timers('dataloader-next').stop()
    else:
        data = None

    if deduplicate_across_context_parallel:
        group_is_source = batch_broadcast_group.rank() == 0
        if (data is not None) != group_is_source:
            raise RuntimeError(
                "CP-deduplicated dataloader ownership does not match the TP x CP "
                "batch-broadcast source rank"
            )

    data_text = broadcast(["tokens"], torch.int64)["tokens"]
    labels = broadcast(["labels"], torch.int64)["labels"]
    imgs = broadcast(["imgs"], torch.float32)["imgs"]

    # Older image-only datasets do not provide frame counts.
    if data is not None and "num_frames" not in data:
        if "num_tiles" in data:
            data["num_frames"] = torch.ones_like(data["num_tiles"], dtype=torch.int32)
        else:
            data["num_frames"] = torch.tensor([], dtype=torch.int32)

    tile_metadata = broadcast(["num_tiles", "num_frames"], torch.int32)
    num_tiles = tile_metadata["num_tiles"]
    num_frames = tile_metadata["num_frames"]

    cu_lengths = broadcast(["cu_lengths"], torch.int32)["cu_lengths"]
    cu_lengths_padded = broadcast(["cu_lengths_padded"], torch.int32)["cu_lengths_padded"]
    max_lengths = broadcast(["max_lengths"], torch.int32)["max_lengths"]

    if data is not None and "samples_seen" not in data:
        data["samples_seen"] = torch.tensor(1, dtype=torch.int32)
    samples_seen = broadcast(["samples_seen"], torch.int32)["samples_seen"]

    if args.log_packed_sequence_stats:
        if data is not None and "sample_lengths" not in data:
            if "cu_lengths" in data and data["cu_lengths"].numel() > 1:
                cu_lengths_for_stats = data["cu_lengths"]
                if cu_lengths_for_stats.dim() == 1:
                    cu_lengths_for_stats = cu_lengths_for_stats.unsqueeze(0)
                data["sample_lengths"] = (
                    cu_lengths_for_stats[:, 1:] - cu_lengths_for_stats[:, :-1]
                ).to(dtype=torch.int32)
            else:
                data["sample_lengths"] = torch.zeros((1, 1), dtype=torch.int32)
        sample_lengths = broadcast(["sample_lengths"], torch.int32)["sample_lengths"]

    imgs_sizes = broadcast(["imgs_sizes"], torch.int32)["imgs_sizes"]
    vision_cu_lengths = broadcast(["vision_cu_lengths"], torch.int32)["vision_cu_lengths"]
    vision_max_lengths = broadcast(["vision_max_lengths"], torch.int32)["vision_max_lengths"]
    has_pad_img = broadcast(["has_pad_img"], torch.bool)["has_pad_img"]

    # No image input (text-only sample) if the dataloader returned a size 1 image.
    if imgs.shape == torch.Size([1, 1]):
        # FSDP can hang with text-only samples. A workaround is to run a valid dummy image through the vision
        # model and then add image embeddings with a zero multiplier.
        if isinstance(cfg.ddp, TorchFullyShardedDataParallelConfig):
            imgs = torch.zeros((1, 3, cfg.model.img_h, cfg.model.img_w), dtype=torch.float32, device=data_text.device)
        else:
            # Similar workaround is not needed without FSDP and we can use an empty image.
            # FIXME: text-only data can cause still cause a hang in the special case where
            # the vision model is own its own pipeline rank and --freeze-ViT is enabled.
            imgs = torch.tensor([], dtype=torch.float32, device=data_text.device)
        num_tiles = torch.tensor([], dtype=torch.int, device=data_text.device)
        num_frames = torch.tensor([], dtype=torch.int, device=data_text.device)

    # Last pipeline parallel stage doesn't need images.
    if pp_size > 1 and is_pp_last_stage(pg_collection.pp):
        imgs = None

    # If cu_lengths and max_lengths are non-dummy, construct PackedSeqParams. Otherwise, leave it at None.
    if cu_lengths.shape != torch.Size([1, 1]):
        assert (
            cu_lengths.shape[0] == max_lengths.shape[0] == 1
        ), "micro-batch-size must be 1 for packing"
        cu_lengths = cu_lengths[0]
        cu_lengths_padded = cu_lengths_padded[0]
        max_lengths = max_lengths[0]
        total_tokens = int(
            (cu_lengths_padded if cu_lengths_padded is not None else cu_lengths)[-1].item()
        )

        # Feed real packed lengths to the shared throughput accumulator; otherwise it
        # estimates from the configured execution width. PP>1 does not yet have
        # all-rank participation.
        if pp_size == 1:
            update_seqlen_stats_from_cu_seqlens(cu_lengths)

        packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_lengths,
            cu_seqlens_kv=cu_lengths,
            cu_seqlens_q_padded=cu_lengths_padded,
            cu_seqlens_kv_padded=cu_lengths_padded,
            max_seqlen_q=max_lengths,
            max_seqlen_kv=max_lengths,
            total_tokens=total_tokens,
        )

    if vision_cu_lengths.shape != torch.Size([1, 1]):
        assert vision_cu_lengths.shape[0] == vision_max_lengths.shape[0] == 1, (
            "micro-batch-size must be 1 for vision packing"
        )
        vision_cu_lengths = vision_cu_lengths[0]
        vision_max_lengths = vision_max_lengths[0]
        vision_packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=vision_cu_lengths,
            cu_seqlens_kv=vision_cu_lengths,
            max_seqlen_q=vision_max_lengths,
            max_seqlen_kv=vision_max_lengths,
        )

    nvtx_range_pop("get_data")

    tokens_ = data_text.long()

    nvtx_range_push("index tokens")
    tokenizer = get_tokenizer()
    text_length = tokens_.shape[1]
    tokens = tokens_[:, :text_length].contiguous()
    labels = labels[:, 1 : text_length + 1].contiguous()

    assert tokens.shape == labels.shape, f"tokens: {tokens.shape} != labels: {labels.shape}"
    nvtx_range_pop("index tokens")

    nvtx_range_push("get_ltor_masks_and_position_ids")
    loss_mask, position_ids = get_ltor_masks_and_position_ids(tokens, labels, tokenizer.pad)
    if packed_seq_params is not None and args.reset_position_ids_from_packed_metadata:
        position_ids = build_position_ids_from_packed_metadata(
            tokens,
            packed_seq_params.cu_seqlens_q,
            packed_seq_params.cu_seqlens_q_padded,
        )
    nvtx_range_pop("get_ltor_masks_and_position_ids")

    if args.log_packed_sequence_stats and packed_seq_params is not None:
        update_packed_sequence_stats(sample_lengths, loss_mask, pg_collection=pg_collection)

    return (
        tokens,
        labels,
        loss_mask,
        attention_mask,
        position_ids,
        imgs,
        num_tiles,
        num_frames,
        packed_seq_params,
        imgs_sizes,
        vision_packed_seq_params,
        has_pad_img,
        samples_seen,
    )


def get_ltor_masks_and_position_ids(input_ids, target, pad_token):
    """Build masks and position id for left to right model."""
    seq_length = input_ids.shape[1]

    # Position ids.
    position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
    position_ids = position_ids.unsqueeze(0).expand_as(input_ids)

    # Loss mask.
    loss_mask = torch.ones(target.size(), dtype=torch.float, device=input_ids.device)
    loss_mask[target == pad_token] = 0.0  # mask paddings
    loss_mask[target == IGNORE_INDEX] = 0.0  # mask prompts

    return loss_mask, position_ids


def build_position_ids_from_packed_metadata(
    tokens: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_padded: torch.Tensor | None,
) -> torch.Tensor:
    """Build position IDs that reset for every member of a packed sample."""
    position_ids = torch.arange(tokens.shape[1], dtype=torch.long, device=tokens.device)
    position_ids = position_ids.unsqueeze(0).expand_as(tokens).clone()
    if cu_seqlens is None:
        return position_ids

    if cu_seqlens.dim() == 1:
        cu_seqlens = cu_seqlens.unsqueeze(0)
    if cu_seqlens_padded is None:
        cu_seqlens_padded = cu_seqlens
    elif cu_seqlens_padded.dim() == 1:
        cu_seqlens_padded = cu_seqlens_padded.unsqueeze(0)

    for batch_idx in range(tokens.shape[0]):
        packed_offsets = cu_seqlens_padded[batch_idx].detach().cpu().tolist()
        for start, end in zip(packed_offsets[:-1], packed_offsets[1:]):
            start = int(start)
            end = min(int(end), tokens.shape[1])
            if end > start:
                position_ids[batch_idx, start:end] = torch.arange(
                    end - start, dtype=torch.long, device=tokens.device
                )

    return position_ids


def get_mask_start_and_end_idx(arr):
    """
    Returns a list of tuples holding the start and end index in arr of the non-zeros contiguuous
    sub arrays.

    For instance, if arr = [0, 1, 0, 0, 1, 1]
    get_mask_start_and_end_idx(arr) = [(1, 1), (4, 5)]
    such that arr[1:1+1] = [1] and arr[4:5+1] = [1, 1]
    """
    mask = (arr != 0)

    mask_int = mask.int()

    diff = mask_int[1:] - mask_int[:-1]
    start_indices = (diff == 1).nonzero(as_tuple=False).flatten() + 1
    end_indices = (diff == -1).nonzero(as_tuple=False).flatten()
    if len(mask)==0: return []
    if mask[0]:
        start_indices = torch.cat((torch.tensor([0], device=arr.device), start_indices))
    if mask[-1]:
        end_indices = torch.cat((end_indices, torch.tensor([len(arr) - 1], device=arr.device)))
    sequences = list(zip(start_indices.tolist(), end_indices.tolist()))
    return sequences


def scaled_loss_func(loss_mask, output_tensor, samples_seen):
    """
    Scaled loss function

    Scale the loss for each conversation turn using the formula:

    1 / sum_j[ sqrt(length(loss_turn_j)) ] * sum_i[ sum(loss_turn_i) / sqrt(length(loss_turn_i)) ]

    Where we use the loss mask to infer the start / end of the conversation turns.
    """
    args = get_args()
    assert args.context_parallel_size == 1, (
        "Per-turn loss scaling must be precomputed before context-parallel sharding"
    )
    losses = output_tensor.float()

    loss_list = []
    num_valid_labels_list = []
    for idx in range(losses.shape[0]):
        loss_this_sample = losses[idx]
        turn_start_end_list = get_mask_start_and_end_idx(loss_mask[idx])
        for turn_start, turn_end in turn_start_end_list:
            # compute loss for each turn
            loss_this_turn = loss_this_sample[turn_start:turn_end+1].sum()
            assert (1 - loss_mask)[idx][turn_start:turn_end+1].sum() < 1.0
            num_valid_labels_this_turn = turn_end - turn_start + 1
            loss_this_turn = loss_this_turn / num_valid_labels_this_turn
            loss_list.append(loss_this_turn)
            # append num of valid labels for each turn
            num_valid_labels_list.append(num_valid_labels_this_turn)
    base_num = sum([math.sqrt(each) for each in num_valid_labels_list])
    for idx in range(len(loss_list)):
        # normalize loss for each turn
        loss_list[idx] = loss_list[idx] * math.sqrt(num_valid_labels_list[idx]) / base_num

    if len(loss_list) > 0:
        total_loss = torch.stack(loss_list).sum()
        total_tokens = torch.ones_like(total_loss)
    else:
        raise RuntimeError("loss_list for loss scaling per conversation unexpectedly got empty list")

    num_tokens = total_tokens.clone().detach().to(torch.int)
    reporting_loss = torch.cat([total_loss.clone().detach().view(1), num_tokens.view(1)])

    return (
        total_loss,
        num_tokens,
        {"lm loss": reporting_loss, "_samples_seen": samples_seen.detach().float()},
    )


def loss_func(loss_mask, output_tensor, samples_seen, pg_collection=None):
    """Masked language-model loss.

    Args:
        loss_mask: Mask of the tokens that count toward the loss.
        output_tensor: Per-token losses of the model.
        samples_seen: Number of samples in the batch, reported as a metric.
        pg_collection: Process groups of the model. With context parallelism, the reported
            loss and token count are summed over its context-parallel group. None falls back
            to the global parallel state with a ProcessGroupFallbackWarning; that fallback is
            deprecated.
    """
    args = get_args()

    losses = output_tensor.view(-1).float()
    loss_mask = loss_mask.contiguous().view(-1).float()
    loss = torch.sum(losses * loss_mask)

    if args.no_calculate_per_token_loss:
        num_tokens = loss_mask.sum().clone().detach().to(torch.int).clamp(min=1)
    elif args.use_loss_scaling and args.context_parallel_size > 1:
        # The precomputed mask already normalizes the loss; account for the loss
        # reduction's division by the number of CP ranks.
        num_tokens = torch.tensor(1, dtype=torch.int, device=losses.device)
        loss *= args.context_parallel_size
    else:
        num_tokens = loss_mask.sum().clone().detach().to(torch.int)

    global_loss = loss.detach().clone()
    global_num_tokens = num_tokens.clone()
    if torch.distributed.is_initialized() and args.context_parallel_size > 1:
        pg_collection = resolve_process_groups(
            pg_collection,
            owner="examples.multimodal.train.loss_func",
            required=("cp",),
            deprecated_in="0.21",
            removed_in="0.23",
        )
        # torch.distributed reduces over all ranks for a None group.
        if pg_collection.cp is None:
            raise ValueError("loss_func with context parallelism requires pg_collection.cp")
        torch.distributed.all_reduce(
            global_loss, op=torch.distributed.ReduceOp.SUM, group=pg_collection.cp
        )
        torch.distributed.all_reduce(
            global_num_tokens, op=torch.distributed.ReduceOp.SUM, group=pg_collection.cp
        )

    reporting_loss = torch.cat([global_loss.view(1), global_num_tokens.view(1)])

    return (
        loss,
        num_tokens,
        {"lm loss": reporting_loss, "_samples_seen": samples_seen.detach().float()},
    )


def forward_step(data_iterator, model: LLaVAModel):
    """Forward training step.

    Args:
        data_iterator (torch.utils.data.dataloader): Input data iterator
        model: Multimodal model

    Returns:
        output_tensor (torch.Tensor): Loss of shape [b, s] if labels are provided, otherwise logits of shape [b, s, vocab_size].
        loss_func (callable): Loss function with a loss mask specified.
    """
    timers = get_timers()
    pg_collection = get_attr_wrapped_model(model, "pg_collection")

    # Get the batch.
    timers('batch-generator', log_level=1).start()
    (
        tokens,
        labels,
        loss_mask,
        attention_mask,
        position_ids,
        images,
        num_image_tiles,
        num_frames,
        packed_seq_params,
        imgs_sizes,
        vision_packed_seq_params,
        has_pad_img,
        samples_seen,
    ) = get_batch(
        data_iterator,
        model.module.module.image_token_index,
        model.module.module.img_seq_len,
        pg_collection=pg_collection,
    )
    timers('batch-generator').stop()

    output_tensor, loss_mask = model(
        images,
        tokens,
        position_ids,
        attention_mask,
        labels,
        loss_mask,
        num_image_tiles=num_image_tiles,
        num_frames=num_frames,
        packed_seq_params=packed_seq_params,
        imgs_sizes=imgs_sizes,
        vision_packed_seq_params=vision_packed_seq_params,
        has_pad_img=has_pad_img,
    )
    args = get_args()
    if args.use_loss_scaling and args.context_parallel_size == 1:
        loss_function = partial(scaled_loss_func, loss_mask, samples_seen=samples_seen)
    else:
        loss_function = partial(
            loss_func, loss_mask, samples_seen=samples_seen, pg_collection=pg_collection
        )

    return output_tensor, loss_function


def llava_embedding_ranks(pp_ranks):
    """LLava's embedding ranks consist of the decoder's first and last ranks (ie, the ViT has no embeddings).
    Args:
        pp_ranks: A list of global ranks that constitute a pipeline group.
    """
    # With no separate encoder pipeline stages (epp=0), the decoder starts at rank 0
    last_rank = pp_ranks[-1]
    if len(pp_ranks) == 1:
        return [last_rank]
    else:
        return [pp_ranks[0], last_rank]


def llava_position_embedding_ranks(pp_ranks):
    """LLava's embedding ranks consist of the singular rank of the model or the decoder's first rank.
    Args:
        pp_ranks: A list of global ranks that constitute a pipeline group.
    """
    # With no separate encoder pipeline stages (epp=0), the decoder starts at rank 0
    last_rank = pp_ranks[-1]
    if len(pp_ranks) == 1:
        return [last_rank]
    else:
        return [pp_ranks[0]]


def run_online_eval(model):
    """Run an evaluation benchmark during training."""
    args = get_args()

    # Online evaluation config is not defined. Do nothing.
    if not args.online_evaluation_config:
        return []

    from config import EvaluationConfig

    # Import the common evaluation functions
    from run_text_generation import get_evaluation_configs, run_evaluation_loop

    # Use the common config loading function
    configs = get_evaluation_configs(config_path=args.online_evaluation_config)

    # The inference code assumes the first rank is the leader.
    # Tensorboard writer is on the last rank.
    # We must write to a storage space that all ranks see.
    output_dir = os.path.join(get_run_config().checkpoint.save, "online_eval")
    os.makedirs(output_dir, exist_ok=True)
    
    # Use the common evaluation loop
    scores = run_evaluation_loop(model[0].module, configs, output_dir_override=output_dir, print_output=False)

    return [scores]


def write_eval_to_tensorboard(data, iteration, writer, walltime=None):
    """Write evaluation data to Tensorboard."""
    if not writer:
        return

    for item in data:
        for k, v in item.items():
            writer.add_scalar(k, v, iteration, walltime=walltime)


def write_online_eval_to_tensorboard(data, iteration, writer, walltime=None):
    """Write online evaluation data to Tensorboard."""
    import shutil
    checkpoint = get_run_config().checkpoint

    # Define source and destination directories
    source_dir = os.path.join(checkpoint.save, "online_eval")
    destination_dir = os.path.join(checkpoint.save, f"online_eval_{iteration}")
    if os.path.exists(source_dir):
        print("Moving online eval data from", source_dir, "to", destination_dir)

        # Move the directory (back up the generation)
        shutil.move(source_dir, destination_dir)

    write_eval_to_tensorboard(data, iteration, writer, walltime)


if __name__ == "__main__":

    args = parse_and_validate_args(
        extra_args_provider=add_multimodal_extra_args,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
    )
    from megatron.training.argument_utils import model_config_from_args

    resolve_multimodal_sequence_lengths(args)
    model_cfg = model_config_from_args(args, model_config_cls=LLaVAModelConfig)
    train_valid_test_dataloaders_provider = partial(
        train_valid_test_dataloaders_provider,
        sequence_length=args.dataloader_seq_length,
        packing_sequence_length=args.packing_seq_length,
        image_token_budget=args.seq_length,
    )
    train_valid_test_dataloaders_provider.is_distributed = True
    train_valid_test_dataloaders_provider.supports_train_full_dataset = True
    full_config = pretrain_cfg_container_from_args(args, model_cfg)
    set_run_config(full_config)
    pretrain(
        full_config,
        train_valid_test_dataloaders_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        model_provider,
        process_non_loss_data_func=write_online_eval_to_tensorboard,
        get_embedding_ranks=llava_embedding_ranks,
        get_position_embedding_ranks=llava_position_embedding_ranks,
        non_loss_data_func=run_online_eval,
    )
