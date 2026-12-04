# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Pretrain vision language model."""

# Capture the true program start time BEFORE any heavy imports.
import time

_PROGRAM_START_TIME = time.time()

from copy import deepcopy
from functools import partial

import torch

from megatron.core import tensor_parallel
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.multimodal_dataset import MockMultimodalDataset, MultimodalDatasetConfig
from megatron.core.enums import ModelType
from megatron.core.models.multimodal import context_parallel
from megatron.core.models.multimodal.llava_model import DEFAULT_IMAGE_TOKEN_INDEX, LLaVAModel
from megatron.core.models.multimodal.llava_spec import (
    decoder_model_with_local_default_spec,
    decoder_model_with_transformer_engine_default_spec,
)
from megatron.core.models.vision.clip_vit_model import get_num_image_embeddings
from megatron.core.models.vision.vit_layer_specs import (
    get_vit_layer_with_local_spec,
    get_vit_layer_with_transformer_engine_spec,
)
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.process_groups_config import (
    ProcessGroupCollection,
    global_process_group_fallback,
)
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.spec_utils import get_submodules, import_module
from megatron.core.utils import get_attr_wrapped_model, get_pg_rank
from megatron.training import (
    get_args,
    get_timers,
    get_tokenizer,
    pretrain,
    print_rank_0,
    set_startup_timestamps,
)
from megatron.training.argument_utils import pretrain_cfg_container_from_args
from megatron.training.arguments import parse_and_validate_args
from megatron.training.config.container import InferenceConfigContainer
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.losses import build_loss_func, language_model_loss
from megatron.training.models import LLaVAModelConfig
from megatron.training.vocab_utils import model_vocab_size


def model_provider(
    pre_process=True,
    post_process=True,
    add_encoder=True,
    add_decoder=True,
    parallel_output=True,
    config=None,
    pg_collection=None,
    *,
    mp_padding_needed,
) -> LLaVAModel:
    """Builds the model.

    Note: currently, only LLaVA model is supported. Follow-up changes will make this configurable.

    Args:
        pre_process (bool): Include the embedding layer in the gpt decoder (used with pipeline parallelism). Defaults to True.
        post_process (bool): Include an output layer and a layernorm in the gpt decoder (used with pipeline parallelism). Defaults to True.
        add_encoder (bool): Construct the encoder module (used with pipeline parallelism). Defaults to True. When we use pipelining, the encoder
            will live on only a subset of the pipeline stages (specifically, only the first stage).
        add_decoder (bool): Construct the decoder module (used with pipeline parallelism). Defaults to True. When we use pipelining, the decoder
            will live on only a subset of the pipeline stages (specifically, every stage after the first one).
        parallel_output (bool): Enable model parallel output.
        pg_collection: Process groups of the model. Omitting it is deprecated: the groups are
            built from the global parallel state, with a ProcessGroupFallbackWarning.
        mp_padding_needed (int): Padding the model-parallel layout adds to the text + image width
            (``resolve_vlm_sequence_lengths``); it has no safe default, so it is keyword-only.

    Returns:
        model (megatron.core.models.multimodal.llava_model.LLaVAModel): A multimodal model
    """
    args = get_args()
    cfg = get_run_config()
    if not isinstance(cfg.model, LLaVAModelConfig):
        raise TypeError(
            f"Expected cfg.model to be LLaVAModelConfig, got {type(cfg.model).__name__}"
        )
    vision_model_type = "clip"

    if pg_collection is None:
        # Omitting the collection from LLaVAModel is deprecated; training passes the run's
        # groups, and direct callers that omit them get the global parallel grid.
        with global_process_group_fallback(
            "pretrain_vlm.model_provider", deprecated_in="0.21", removed_in="0.23"
        ):
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()

    assert (
        cfg.checkpoint.ckpt_format == 'torch'
    ), "Only ckpt-format torch is supported for VLM training currently."
    assert not (
        cfg.model.transformer.context_parallel_size > 1 and cfg.model.transformer.pipeline_model_parallel_size > 1
    ), "PP+CP is not yet supported by this script. \
    Current mock dataset does not support natively packed sequence dataset required for correct PP comm shapes."

    num_image_embeddings = get_num_image_embeddings(
        cfg.model.img_h,
        cfg.model.img_w,
        cfg.model.patch_dim,
        vision_model_type,
        cfg.model.drop_vision_class_token,
        class_token_len=1,
        pixel_shuffle=False,
        use_tile_tags=False,
    )

    print_rank_0('building a multimodal model ...')
    if config is None:
        language_transformer_config = deepcopy(cfg.model.transformer)
    else:
        language_transformer_config = deepcopy(config)
    if args.decoder_num_layers is not None:
        language_transformer_config.num_layers = args.decoder_num_layers
    if language_transformer_config.tp_comm_overlap:
        assert (
            language_transformer_config.transformer_impl == "transformer_engine"
        ), "TransformerEngine is needed to support Decoder TP Comm overlap"

    if args.spec is not None:
        language_transformer_layer_spec = import_module(args.spec)
    elif language_transformer_config.transformer_impl == "transformer_engine":
        language_transformer_layer_spec = decoder_model_with_transformer_engine_default_spec(
            language_transformer_config.num_moe_experts, language_transformer_config.moe_grouped_gemm
        )
    else:  # transformer_impl == "local"
        language_transformer_layer_spec = decoder_model_with_local_default_spec(
            language_transformer_config.num_moe_experts, language_transformer_config.moe_grouped_gemm
        )

    # Prepare mask type for any required padding to support CP/SP sequence sharding.
    # Local attention generates its causal mask only for AttnMaskType.causal.
    if (
        mp_padding_needed > 0
        and language_transformer_config.transformer_impl == "transformer_engine"
    ):
        if (
            language_transformer_layer_spec.submodules.self_attention.params.get(
                'attn_mask_type', ''
            )
            == AttnMaskType.causal
        ):
            language_transformer_layer_spec.submodules.self_attention.params['attn_mask_type'] = (
                AttnMaskType.padding_causal
            )
        elif (
            language_transformer_layer_spec.submodules.self_attention.params.get(
                'attn_mask_type', ''
            )
            == AttnMaskType.no_mask
        ):
            language_transformer_layer_spec.submodules.self_attention.params['attn_mask_type'] = (
                AttnMaskType.padding
            )

    if language_transformer_config.transformer_impl == "transformer_engine":
        vision_transformer_layer_spec = get_vit_layer_with_transformer_engine_spec()
    else:  # transformer_impl == "local"
        vision_transformer_layer_spec = get_vit_layer_with_local_spec()

    # TODO: Make these configurable via input .yaml config.
    vision_transformer_config = deepcopy(language_transformer_config)
    vision_transformer_config.num_layers = args.encoder_num_layers
    vision_transformer_config.first_pipeline_num_layers = None
    vision_transformer_config.last_pipeline_num_layers = None
    vision_transformer_config.vision_model_type = vision_model_type
    vision_transformer_config.context_parallel_size = 1  # Force CP=1 for Vision Transformer
    if vision_transformer_config.sequence_parallel:
        print_rank_0("> Disabling Sequence parallelism in Vision Transformer. Not yet supported")
        vision_transformer_config.sequence_parallel = False
    if vision_transformer_config.tp_comm_overlap:
        print_rank_0("> Disabling TP Comm overlap in Vision Transformer. Not yet supported")
        vision_transformer_config.tp_comm_overlap = False

    vision_projection_type = "mlp"
    vision_projection_config = deepcopy(language_transformer_config)
    vision_projection_config.context_parallel_size = 1  # Force CP=1 for Vision Projection
    if vision_projection_config.sequence_parallel:
        print_rank_0("> Disabling Sequence parallelism in Vision Projection. Not yet supported")
        vision_projection_config.sequence_parallel = False
    if vision_projection_config.tp_comm_overlap:
        print_rank_0("> Disabling TP Comm overlap in Vision Projection. Not yet supported")
        vision_projection_config.tp_comm_overlap = False

    # Vision Encoder and Projection should live on PP rank0
    vision_transformer_config.pipeline_model_parallel_size = 1
    vision_projection_config.pipeline_model_parallel_size = 1

    vision_projection_modules = deepcopy(
        get_submodules(language_transformer_layer_spec.submodules.mlp)
    )

    language_max_sequence_length = cfg.model.transformer.max_seq_length_per_sample
    if language_transformer_config.context_parallel_size > 1:
        if getattr(args, "use_packed_sequence", False) or mp_padding_needed > 0:
            # Use THD data format
            # The shared inference CLI has no TrainingConfig.
            micro_batch_size = (
                args.micro_batch_size
                if isinstance(cfg, InferenceConfigContainer)
                else cfg.train.micro_batch_size
            )
            language_max_sequence_length = (
                cfg.model.transformer.max_seq_length_per_sample * micro_batch_size
            )
    model = LLaVAModel(
        language_transformer_config=language_transformer_config,
        language_transformer_layer_spec=language_transformer_layer_spec,
        language_vocab_size=model_vocab_size(
            cfg.model.vocab_size,
            should_pad_vocab=cfg.model.should_pad_vocab,
            make_vocab_size_divisible_by=cfg.model.make_vocab_size_divisible_by,
            tensor_model_parallel_size=cfg.model.transformer.tensor_model_parallel_size,
        ),
        language_max_sequence_length=language_max_sequence_length,
        vision_transformer_config=vision_transformer_config,
        vision_transformer_layer_spec=vision_transformer_layer_spec,
        drop_vision_class_token=cfg.model.drop_vision_class_token,
        vision_projection_config=vision_projection_config,
        vision_projection_layer_spec=vision_projection_modules,
        vision_projection_type=vision_projection_type,
        parallel_output=parallel_output,
        language_position_embedding_type=cfg.model.position_embedding_type,
        language_rotary_percent=cfg.model.rotary_percent,
        language_rotary_base=cfg.model.rotary_base,
        language_rope_scaling=cfg.model.rope_scaling,
        language_rope_scaling_factor=cfg.model.rope_scaling_factor,
        pre_process=is_pp_first_stage(pg_collection.pp),
        post_process=is_pp_last_stage(pg_collection.pp),
        add_encoder=is_pp_first_stage(pg_collection.pp),
        add_decoder=True,
        img_h=cfg.model.img_h,
        img_w=cfg.model.img_w,
        patch_dim=cfg.model.patch_dim,
        pg_collection=pg_collection,
    )

    model.freeze(
        freeze_language_model=cfg.model.freeze_language_model,
        freeze_vision_model=cfg.model.freeze_vision_model,
        freeze_vision_projection=False,
    )

    return model


def is_dataset_built_on_rank(pg_collection=None):
    """Whether the datasets should be built on the current rank.

    Args:
        pg_collection: Process groups of the run. The datasets are built on the first rank of
            its tensor-parallel group. Omitting it is deprecated: the group is taken from the
            global parallel state, with a ProcessGroupFallbackWarning.
    """
    if pg_collection is None:
        with global_process_group_fallback(
            "pretrain_vlm.is_dataset_built_on_rank", deprecated_in="0.21", removed_in="0.23"
        ):
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp"])
    if vars(pg_collection).get("tp") is None:
        raise ValueError("is_dataset_built_on_rank requires pg_collection.tp")
    return get_pg_rank(pg_collection.tp) == 0


def train_valid_test_datasets_provider(
    train_val_test_num_samples, pg_collection=None, *, sequence_length
):
    """Build the train test and validation datasets.

    Args:
        train_val_test_num_samples : A list containing the number of samples in train, validation, and test sets.
        pg_collection: Process groups of the run, which decide the ranks that build the
            datasets (see is_dataset_built_on_rank).

    Returns:
        train_ds, val_ds, test_ds (megatron.core.datasets.multimodal_dataset.MockMultimodalDataset): Train, validation, and test datasets, respectively.
    """
    cfg = get_run_config()
    if not isinstance(cfg.model, LLaVAModelConfig):
        raise TypeError(
            f"Expected cfg.model to be LLaVAModelConfig, got {type(cfg.model).__name__}"
        )
    args = get_args()

    config = MultimodalDatasetConfig(
        random_seed=cfg.rng.seed,
        split=args.split,
        sequence_length=sequence_length,
        tokenizer=get_tokenizer(),
        reset_position_ids=args.reset_position_ids,
        reset_attention_mask=args.reset_attention_mask,
        eod_mask_loss=args.eod_mask_loss,
        image_h=cfg.model.img_h,
        image_w=cfg.model.img_w,
        preprocess_func=_preprocess_data_for_llava,
        mid_level_dataset_surplus=args.mid_level_dataset_surplus,
        allow_ambiguous_pad_tokens=args.allow_ambiguous_pad_tokens,
    )

    print_rank_0("> building train, validation, and test datasets for multimodal ...")

    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        MockMultimodalDataset,
        train_val_test_num_samples,
        partial(is_dataset_built_on_rank, pg_collection=pg_collection),
        config,
    ).build()

    print_rank_0("> finished creating multimodal datasets ...")

    return train_ds, valid_ds, test_ds


def _preprocess_data_for_llava(data):
    """Preprocess data sample to the format expected by a LLaVA model.

    Note: This doesn't support all the different modes in the official LLaVA repo yet.

    Args:
        data (dict): Data sample with keys like 'image', 'tokens', etc.

    Returns:
        data (dict): Processed data sample suitable for the model.
    """
    # Prepend image token index to tokens.
    data["tokens"] = torch.cat(
        [
            DEFAULT_IMAGE_TOKEN_INDEX
            * torch.ones(1, dtype=data["tokens"].dtype, device=data["tokens"].device),
            data["tokens"],
        ]
    )
    # Prepend labels accordingly.
    data["labels"] = torch.cat([data["tokens"][1].unsqueeze(0), data["labels"]])
    # Zero loss mask for the image token index.
    data["loss_mask"] = torch.cat(
        [
            torch.zeros(1, dtype=data["loss_mask"].dtype, device=data["loss_mask"].device),
            data["loss_mask"],
        ]
    )
    # Add one more position id.
    data["position_ids"] = torch.cat(
        [data["position_ids"], data["position_ids"][-1].unsqueeze(0) + 1]
    )

    return data


def get_batch(data_iterator, pg_collection=None):
    """Generate a batch.

    Args:
        data_iterator: Iterable dataset.
        pg_collection: Process groups of the model. The batch is broadcast from the first
            rank of its tensor-parallel group. Omitting it is deprecated: the group is built
            from the global parallel state, with a ProcessGroupFallbackWarning.

    Returns:
        sample: A data sample with images, tokens, etc.
    """
    args = get_args()
    cfg = get_run_config()
    if not isinstance(cfg.model, LLaVAModelConfig):
        raise TypeError(
            f"Expected cfg.model to be LLaVAModelConfig, got {type(cfg.model).__name__}"
        )
    cp_size = cfg.model.transformer.context_parallel_size
    if pg_collection is None:
        # Compatibility for direct entrypoint callers; forward_step passes the model's groups.
        with global_process_group_fallback(
            "pretrain_vlm.get_batch", deprecated_in="0.21", removed_in="0.23"
        ):
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp"])
    if vars(pg_collection).get("tp") is None:
        raise ValueError("get_batch requires pg_collection.tp")
    tp_group = pg_collection.tp
    # Broadcast data.
    if data_iterator is not None:
        data = next(data_iterator)
    else:
        data = None

    data_i = tensor_parallel.broadcast_data(
        ["tokens", "position_ids", "labels"], data, torch.int64, tp_group=tp_group
    )
    data_f = tensor_parallel.broadcast_data(
        ["image", "loss_mask"], data, torch.float32, tp_group=tp_group
    )

    batch = dict()
    packed_seq_params = None
    image_token_mask = None
    # Create batch with tokens and position_ids for CP sharding.
    tokens = data_i["tokens"].long()
    position_ids = data_i["position_ids"].long()
    labels = data_i["labels"].long()
    loss_mask = data_f["loss_mask"].float()
    images = data_f["image"].float()

    if cp_size > 1 or args.sequence_parallel:
        vision_model_type = "clip"
        # Calculate the number of image embedding tokens will be added to text tokens
        num_image_embeddings_per_tile = get_num_image_embeddings(
            cfg.model.img_h,
            cfg.model.img_w,
            cfg.model.patch_dim,
            vision_model_type,
            cfg.model.drop_vision_class_token,
            1,
            False,
        )
        # Pad to make sure the text sequence can be sharded equally by CP chunks.
        image_token_mask = tokens == DEFAULT_IMAGE_TOKEN_INDEX
        num_images_per_sample = torch.sum(image_token_mask, dim=-1)
        img_seq_len = (
            num_image_embeddings_per_tile * num_images_per_sample - num_images_per_sample
        ).max()
        mp_padding_needed_for_text = context_parallel.get_padding(
            tokens.shape[1] + img_seq_len,
            args.context_parallel_size,
            args.tensor_model_parallel_size,
            args.sequence_parallel,
            cfg.model.transformer.tp_comm_overlap,
            cfg.model.transformer.max_seq_length_per_sample,
        )
        if mp_padding_needed_for_text > 0:
            tokens, position_ids, labels, loss_mask = [
                torch.nn.functional.pad(item, (0, mp_padding_needed_for_text))
                for item in (tokens, position_ids, labels, loss_mask)
            ]
        packed_seq_params = context_parallel.get_packed_seq_params(
            tokens, img_seq_len, mp_padding_needed_for_text, cp_size, args.use_packed_sequence
        )

        if packed_seq_params.qkv_format == 'thd':
            # Reshape from [B,S] to [T,1]
            tokens = tokens.contiguous().view(tokens.shape[0] * tokens.shape[1]).unsqueeze(0)
            position_ids = (
                position_ids.contiguous()
                .view(position_ids.shape[0] * position_ids.shape[1])
                .unsqueeze(0)
            )
            labels = labels.view(labels.shape[0] * labels.shape[1]).unsqueeze(0)
            loss_mask = loss_mask.view(loss_mask.shape[0] * loss_mask.shape[1]).unsqueeze(0)

    attention_mask = None  # Use the attention mask type defined in layer spec. Typically no mask for the vision model and causal mask for the vision model.

    return tokens, position_ids, labels, images, loss_mask, attention_mask, packed_seq_params


def forward_step(data_iterator, model: LLaVAModel, *, loss_func=language_model_loss):
    """Forward training step.

    Args:
        data_iterator: Iterable dataset.
        model (megatron.core.models.multimodal.llava_model.LLaVAModel): Multimodal model

    Returns:
        output_tensor (torch.Tensor): Loss of shape [b, s] if labels are provided, otherwise logits of shape [b, s, vocab_size].
        loss_func (callable): Loss function with a loss mask specified.
    """
    timers = get_timers()

    # Get the batch.
    timers('batch-generator', log_level=2).start()
    tokens, position_ids, labels, images, loss_mask, attention_mask, packed_seq_params = get_batch(
        data_iterator, pg_collection=get_attr_wrapped_model(model, "pg_collection")
    )
    timers('batch-generator').stop()

    output_tensor, loss_mask = model(
        images,
        tokens,
        position_ids,
        attention_mask,
        labels,
        loss_mask,
        packed_seq_params=packed_seq_params,
    )

    return output_tensor, partial(loss_func, loss_mask, model=model)


def add_vlm_extra_args(parser):
    """Extra arguments."""
    group = parser.add_argument_group(title='vision language model specific arguments')
    group.add_argument(
        '--freeze-LM', action='store_true', default=False, help="Freeze language model weights"
    )
    group.add_argument(
        '--freeze-ViT', action='store_true', default=False, help="Freeze vision model (ViT) weights"
    )
    group.add_argument(
        "--disable-vision-class-token",
        action="store_true",
        default=False,
        help="Drop vision model class token",
    )
    group.add_argument(
        "--dataloader-seq-length",
        type=int,
        help="Make dataloader to produce sequences of specific length.",
    )
    group.add_argument(
        "--use-packed-sequence", action="store_true", default=False, help="Use packed sequence"
    )
    return parser


def llava_embedding_ranks(pp_ranks):
    """LLaVA's embedding ranks consist of the first and last ranks of the pipeline.
    Args:
        pp_ranks: A list of global ranks that constitute a pipeline group.
    """
    first_rank = pp_ranks[0]
    last_rank = pp_ranks[-1]

    if len(pp_ranks) == 1:
        return [first_rank]
    else:
        return [first_rank, last_rank]


def llava_position_embedding_ranks(pp_ranks):
    """LLaVA's positional embeddings are on the first rank stage
    Args:
        pp_ranks: A list of global ranks that constitute a pipeline group.
    """
    return [pp_ranks[0]]


def resolve_vlm_sequence_lengths(args):
    """Resolve text/image widths at the CLI boundary, before config construction."""
    # Dataset length is text-only here; execution includes the expanded image.
    text_sequence_length = getattr(args, "dataloader_seq_length", None) or args.seq_length
    image_sequence_length = get_num_image_embeddings(
        args.img_h,
        args.img_w,
        args.patch_dim,
        "clip",
        args.disable_vision_class_token,
        class_token_len=1,
        pixel_shuffle=False,
        use_tile_tags=False,
    )
    decoder_sequence_length = text_sequence_length + image_sequence_length
    requested_length = args.decoder_seq_length
    alignment_padding = context_parallel.get_padding(
        decoder_sequence_length if requested_length is None else requested_length,
        args.context_parallel_size,
        args.tensor_model_parallel_size,
        args.sequence_parallel,
    )
    if requested_length is None:
        resolved_length = decoder_sequence_length + alignment_padding
    elif requested_length < decoder_sequence_length:
        raise ValueError(
            f"--decoder-seq-length must be at least {decoder_sequence_length} "
            "to fit text and image tokens"
        )
    elif alignment_padding:
        raise ValueError("--decoder-seq-length must be divisible by the CP/SP padding factor")
    else:
        resolved_length = requested_length
    padding_needed = resolved_length - decoder_sequence_length
    decoder_sequence_length = resolved_length
    if args.max_seq_length_per_sample is None:
        args.max_seq_length_per_sample = decoder_sequence_length
    elif args.max_seq_length_per_sample != decoder_sequence_length:
        raise ValueError(
            "The mock VLM callback emits fixed-width rows: --max-seq-length-per-sample "
            "must equal the derived text + image + alignment width"
        )
    if (
        args.position_embedding_type == "learned_absolute"
        and args.max_position_embeddings < decoder_sequence_length
    ):
        raise ValueError(
            "--max-position-embeddings must cover --max-seq-length-per-sample "
            "(the resolved text + image + padding width, optionally --decoder-seq-length) "
            "for learned_absolute; the position table is not resized"
        )
    args.max_position_embeddings = max(args.max_position_embeddings, decoder_sequence_length)
    return text_sequence_length, padding_needed


if __name__ == "__main__":
    # Timestamp right after entering __main__ block (after all imports/library setup)
    _MAIN_ENTRY_TIME = time.time()

    # Register startup timestamps for timing report in pretrain()
    set_startup_timestamps(program_start=_PROGRAM_START_TIME, main_entry=_MAIN_ENTRY_TIME)

    args = parse_and_validate_args(
        extra_args_provider=add_vlm_extra_args, args_defaults={'tokenizer_type': 'GPT2BPETokenizer'}
    )
    from megatron.training.argument_utils import model_config_from_args

    text_sequence_length, padding_needed = resolve_vlm_sequence_lengths(args)
    model_cfg = model_config_from_args(args, model_config_cls=LLaVAModelConfig)
    model_provider = partial(model_provider, mp_padding_needed=padding_needed)
    train_valid_test_datasets_provider = partial(
        train_valid_test_datasets_provider, sequence_length=text_sequence_length
    )
    train_valid_test_datasets_provider.is_distributed = True
    full_config = pretrain_cfg_container_from_args(args, model_cfg)
    set_run_config(full_config)
    pretrain(
        full_config,
        train_valid_test_datasets_provider,
        ModelType.encoder_or_decoder,
        partial(forward_step, loss_func=build_loss_func(full_config)),
        model_provider,
        get_embedding_ranks=llava_embedding_ranks,
        get_position_embedding_ranks=llava_position_embedding_ranks,
    )
