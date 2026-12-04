# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""
This script provides a basic training loop for MIMO models.
"""

import os
import sys
from functools import partial
from typing import Any, Dict, Iterator

from megatron.training.argument_utils import (
    model_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_and_validate_args
import torch
from megatron.training import get_args, pretrain, print_rank_0
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.models import MimoBuildConfig

from megatron.core.process_groups_config import resolve_process_groups
from megatron.core.utils import unwrap_model

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir, os.path.pardir))
)
from data.energon_avlm_task_encoder import llava_avlm_dataloader_provider
from data.energon_vlm_task_encoder import llava_vlm_dataloader_provider
from data.mock import (
    train_valid_test_datasets_provider as mock_train_valid_test_datasets_provider,
)
from model_providers.llava_avlm import model_provider_llava_avlm
from model_providers.llava_vlm import model_provider_llava_vlm
from model_providers.mock import model_provider_mock_vlm_single_encoder
from utils.data_helpers import broadcast_nested_data_batch

from megatron.core.enums import ModelType

_MODEL_PROVIDERS = {
    "mock": model_provider_mock_vlm_single_encoder,
    "llava_vlm": model_provider_llava_vlm,
    "video_llava_vlm": partial(model_provider_llava_vlm, is_video_input=True),
    "llava_avlm": model_provider_llava_avlm,
}

_DATASET_PROVIDERS = {
    "mock": mock_train_valid_test_datasets_provider,
    "llava_vlm": llava_vlm_dataloader_provider,
    "video_llava_vlm": partial(llava_vlm_dataloader_provider, is_video_input=True),
    "llava_avlm": llava_avlm_dataloader_provider,
}


def _canonicalize_packed_sequence_metadata(batch: Dict[str, Any]) -> Dict[str, Any]:
    """Convert the legacy Energon packing dictionary to canonical MIMO batch fields."""
    packing_kwargs = batch.pop("packing_kwargs", None)
    if packing_kwargs is None:
        return batch

    cu_seqlens = packing_kwargs["cu_seqlens_q"].to(dtype=torch.int32)
    batch["cu_seqlens"] = cu_seqlens.unsqueeze(0) if cu_seqlens.dim() == 1 else cu_seqlens

    cu_seqlens_padded = packing_kwargs.get("cu_seqlens_q_padded")
    if cu_seqlens_padded is not None:
        cu_seqlens_padded = cu_seqlens_padded.to(dtype=torch.int32)
        batch["cu_seqlens_padded"] = (
            cu_seqlens_padded.unsqueeze(0) if cu_seqlens_padded.dim() == 1 else cu_seqlens_padded
        )

    batch["max_seqlen"] = packing_kwargs["max_seqlen_q"].to(dtype=torch.int32).reshape(1)
    return batch


def add_mimo_args(parser):
    """Add MIMO-specific arguments to the parser."""
    group = parser.add_argument_group('MIMO', 'MIMO specific arguments')

    # MIMO-specific parameters
    group.add_argument('--dataset-provider', type=str, default='mock', help='Dataset provider to choose from [mock, llava_vlm, video_llava_vlm, llava_avlm]')
    group.add_argument('--model-provider', type=str, default='mock', help='Model provider to choose from [mock, llava_vlm, video_llava_vlm, llava_avlm]')

    # mock dataloader related args
    # can control mock samples with total seq length and image seq length
    group.add_argument('--image-size', type=int, default=224, help='Image size for vision encoder')
    group.add_argument('--total-seq-length', type=int, default=512, help='Total sequence length')
    group.add_argument('--pad-token-id', type=int, default=0, help='Padding token ID')
    group.add_argument('--image-token-id', type=int, default=32000, help='Image token ID')
    group.add_argument(
        '--image-seq-length', type=int, default=197, help='Number of image tokens to pad'
    )
    group.add_argument(
        '--audio-encoder-model', type=str, default=None, help='Audio encoder model name'
    )
    group.add_argument(
        '--hf-assign-unused-tokens', type=str, nargs='+', default=None,
                       help='Assigning unused tokens to special tokens. Example: '
                       '--hf-assign-unused-tokens "<audio>,32002" "<video>,32003"'
    )
    # checkpoint related args
    group.add_argument('--language-model-checkpoint', type=str, default=None, help='Path to language model checkpoint to load')
    # energon dataloader related args
    group.add_argument('--packing-buffer-size', type=int, default=None, help='Packing buffer size when using sequence packing')
    
    return parser



def get_batch(data_iterator: Iterator[Dict[str, Any]], pg_collection=None):
    """Generate a batch for MIMO model training.

    Args:
        data_iterator: Iterator over the dataset
        pg_collection: Process groups of the language model. The batch is read on the first
            rank of its tensor-parallel group and broadcast over that group. None falls back to
            the global parallel state with a ProcessGroupFallbackWarning; that fallback is
            deprecated.

    Returns:
        tuple: Batch data for model training
    """
    pg_collection = resolve_process_groups(
        pg_collection,
        owner="examples.mimo.train.get_batch",
        required=("tp",),
        deprecated_in="0.21",
        removed_in="0.23",
    )
    tp_group = pg_collection.tp
    args = get_args()

    # Assert that pipeline parallelism are not supported yet
    assert (getattr(args, 'pipeline_model_parallel_size', 1) == 1), \
        "Pipeline parallelism is not supported yet in MIMO implementation"
    
    # Broadcast data - only get data on tensor parallel rank 0
    # data iterator is None on other tp ranks
    # TP Rank-0 reads next batch.
    if tp_group.rank() == 0:
        try:
            data = next(data_iterator)
            has_data = torch.tensor([1], dtype=torch.uint8, device='cuda')
        except StopIteration:
            has_data = torch.tensor([0], dtype=torch.uint8, device='cuda')
            data = None
    else:
        has_data = torch.empty(1, dtype=torch.uint8, device='cuda')
        data = None
    src = torch.distributed.get_global_rank(tp_group, 0)
    torch.distributed.broadcast(has_data, src, group=tp_group)

    if has_data.item() == 0:
        # iterator exhausted on all ranks
        # we need this to avoid race condition when first tp rank hits StopIteration
        return None

    # MiMo forward pass expects 
    # input_ids: torch.Tensor,
    # position_ids: Optional[torch.Tensor] = None,
    # attention_mask: Optional[torch.Tensor] = None,
    # loss_mask: Optional[torch.Tensor] = None,
    # labels: Optional[torch.Tensor] = None,
    # modality_inputs: Optional[Dict[str, Dict[str, Any]]] = None,
    # cu_seqlens: Optional[torch.Tensor] = None,
    # cu_seqlens_padded: Optional[torch.Tensor] = None,
    # max_seqlen: Optional[torch.Tensor] = None,

    # For the modality inputs, the keys can be arbitrary
    # so we do a broadcast of the schema followed by a broadcast of the actual data
    # check broadcast_nested_data_batch for more details
    batch = _canonicalize_packed_sequence_metadata(
        broadcast_nested_data_batch(data, tp_group=tp_group)
    )

    return batch

def loss_func(loss_mask, output_tensor, pg_collection=None):
    """Simple loss function for MIMO model training.

    Args:
        loss_mask: mask indicating which tokens contribute to the loss
        output_tensor: model output tensor
        pg_collection: Process groups of the language model. The loss is summed over its
            context-parallel group, and the reported loss over its data-parallel group. None
            falls back to the global parallel state with a ProcessGroupFallbackWarning; that
            fallback is deprecated.
    Returns:
        tuple: (loss, num_tokens, metrics_dict)
    """
    pg_collection = resolve_process_groups(
        pg_collection,
        owner="examples.mimo.train.loss_func",
        required=("cp", "dp_gtp_remat"),
        deprecated_in="0.21",
        removed_in="0.23",
    )
    args = get_args()
    # torch.distributed reduces over all ranks for a None group.
    if pg_collection.dp_gtp_remat is None or (
        args.context_parallel_size > 1 and pg_collection.cp is None
    ):
        raise ValueError(
            "loss_func requires pg_collection.dp_gtp_remat, and pg_collection.cp when "
            "context_parallel_size > 1"
        )
    losses = output_tensor.float()

    loss_mask = loss_mask.contiguous().view(-1).float()

    

    total_tokens = loss_mask.sum().clone().detach().to(torch.int)
    total_loss = torch.sum(losses.view(-1) * loss_mask)

    loss = torch.cat([total_loss.view(1), total_tokens.view(1)])

    loss_for_backward = loss[0].clone()
    # If CP is active, reduce the loss across all CP ranks 
    # as they have loss calculated for their own sequence shards.
    if args.context_parallel_size > 1:
        torch.distributed.all_reduce(loss, group=pg_collection.cp)
        loss_for_backward = loss[0].clone()
    # For reporting, clone and detach the loss. This creates a new tensor 
    # that doesn't require gradients and is independent of the computation graph.
    reporting_loss = loss.clone().detach()
    torch.distributed.all_reduce(reporting_loss, group=pg_collection.dp_gtp_remat)

    local_num_tokens = loss[1].clone().detach().to(torch.int)

    return (loss_for_backward, local_num_tokens, {'lm loss': (reporting_loss)})


def forward_step(data_iterator, model):
    """Forward step for MIMO model training.

    Args:
        data_iterator: iterator over the dataset
        model: MIMO model instance

    Returns:
        tuple: (output_tensor, loss_function)
    """
    # The batch and the loss belong to the language model; on this single grid the encoders
    # share its tensor-parallel group.
    pg_collection = unwrap_model(model).language_model.pg_collection
    data_batch = get_batch(data_iterator, pg_collection=pg_collection)
    output_tensor, loss_mask = model(**data_batch)
    
    # Return output and loss function
    return output_tensor, partial(loss_func, loss_mask, pg_collection=pg_collection)


def train_valid_test_datasets_provider(*provider_args, pg_collection=None, **provider_kwargs):
    """Dataset provider for MIMO model training.

    Args:
        *provider_args: Additional arguments for the dataset provider
        pg_collection: Process groups of the run, which select the ranks that read data and
            shard it. None falls back to the global parallel state with a
            ProcessGroupFallbackWarning; that fallback is deprecated.
        **provider_kwargs: Additional keyword arguments for the dataset provider
    """
    runtime_args = get_args()
    try:
        dataset_provider = _DATASET_PROVIDERS[runtime_args.dataset_provider]
        if runtime_args.dataset_provider != "mock":
            max_seq_length = get_run_config().model.transformer.max_seq_length_per_sample
            print_rank_0(f"MIMO Training: Using max_seq_length = {max_seq_length} "
                f"(total_seq_length: {max_seq_length})")

            # Add configs to provider_kwargs
            provider_kwargs['max_seq_length'] = max_seq_length
    except KeyError as e:
        raise ValueError(
            f"Unsupported dataset provider '{runtime_args.dataset_provider}'. "
            f"Available providers: {list(_DATASET_PROVIDERS.keys())}"
        ) from e

    return dataset_provider(*provider_args, pg_collection=pg_collection, **provider_kwargs)

def model_provider(
    pre_process: bool = True,
    post_process: bool = True,
    add_encoder: bool = True,
    add_decoder: bool = True,
    image_special_token_id: int = 32000,
    audio_special_token_id: int = 32002,
    **framework_kwargs,
):
    """Model provider for MIMO model training.

    Args:
        pre_process: Whether to pre-process the model
        post_process: Whether to post-process the model
        add_encoder: Whether to add an encoder to the model (not supported yet)(default: True)
        add_decoder: Whether to add a decoder to the model (not supported yet)(default: True)
        image_special_token_id: Special token ID for the image modality (default: 32000)
        audio_special_token_id: Special token ID for the audio modality (default: 32002)
        **framework_kwargs: Framework-injected kwargs from Megatron's training loop,
            including `config` (TransformerConfig) and `pg_collection` (ProcessGroupCollection).
            `pg_collection` is forwarded to the model builder so process groups are passed
            explicitly rather than fetched from global parallel state.
    """
    runtime_args = get_args()
    pg_collection = framework_kwargs.get('pg_collection')

    try:
        builder_fn = _MODEL_PROVIDERS[runtime_args.model_provider]
    except KeyError as e:
        raise ValueError(
            f"Unsupported model provider '{runtime_args.model_provider}'. "
            f"Available providers: {list(_MODEL_PROVIDERS.keys())}"
        ) from e

    if runtime_args.model_provider == "llava_vlm":
        builder_kwargs = {
            "image_special_token_id": image_special_token_id,
            "pg_collection": pg_collection,
        }
    elif runtime_args.model_provider == "llava_avlm":
        builder_kwargs = {
            "image_special_token_id": image_special_token_id,
            "audio_special_token_id": audio_special_token_id,
            "pg_collection": pg_collection,
        }
    else:
        raise ValueError(f"Unknown model provider: {runtime_args.model_provider}. Must be one of ['llava_vlm', 'llava_avlm', 'mock]")

    return builder_fn(
        pre_process,
        post_process,
        add_encoder,
        add_decoder,
        **builder_kwargs,
    )

if __name__ == "__main__":
    
    train_valid_test_datasets_provider.is_distributed = True
    args = parse_and_validate_args(args_defaults={}, extra_args_provider=add_mimo_args)
    _DATASET_PROVIDERS["mock"] = partial(
        mock_train_valid_test_datasets_provider, image_sequence_length=args.image_seq_length
    )

    model_cfg = model_config_from_args(args, model_config_cls=MimoBuildConfig)
    if args.max_seq_length_per_sample is None:
        model_cfg.transformer.max_seq_length_per_sample = args.total_seq_length
    full_config = pretrain_cfg_container_from_args(args, model_cfg)
    set_run_config(full_config)
    pretrain(
        full_config,
        train_valid_test_datasets_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        model_provider,
    )
