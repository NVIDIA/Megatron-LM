# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The GPT dataset provider shared by the GPT entry points.

``build_gpt_datasets`` is the body of ``train_valid_test_datasets_provider`` in ``pretrain_gpt.py``,
``pretrain_hybrid.py`` and ``megatron/elastification/pretrain_hybrid_flex.py``: it takes ``cfg.data``
(the dataset config bound to the run's tokenizer, the loader settings and the dataset class)
and hands the dataset config to ``BlendedMegatronDatasetBuilder`` as is. Each script keeps a
``train_valid_test_datasets_provider`` of the legacy shape that calls it with its rank predicate:
``is_dataset_built_on_rank_explicit`` below is the GPT and hybrid rule with its inputs spelled out
(a packed dataset is built on every pipeline stage, the others on the first and last stages and on
the multi-token-prediction ranks); ``is_dataset_built_on_rank`` applies it to the registered
model config and is the predicate ``pretrain_gpt.py`` and ``pretrain_hybrid.py`` pass; hybrid-flex
passes its own.
"""

from functools import partial
from typing import Any, Callable, Optional

from megatron.core import mpu
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.transformer.loop.guards import uses_split_mtp_heads
from megatron.core.transformer.multi_token_prediction import mtp_on_this_rank


def is_dataset_built_on_rank_explicit(
    vp_stage: Optional[int],
    is_packed_sequence: bool,
    *,
    sequence_packing_scheduler: Optional[str],
    pipeline_model_parallel_layout: Any,
    mtp_num_layers: Optional[int],
    shifted_heads: bool = False,
) -> bool:
    """Whether the dataset should be built on the current rank: the GPT and hybrid rule, with the
    run's inputs given explicitly (``is_dataset_built_on_rank`` reads them from the model config).

    Only tensor-parallel rank 0 builds. A sequence-packing scheduler or packed dataset builds
    on every pipeline stage; the others on the first and last stages and on the
    multi-token-prediction ranks.
    """
    from megatron.training.utils import is_first_or_last_pipeline_stage

    if mpu.get_tensor_model_parallel_rank() != 0:
        return False
    if is_packed_sequence or sequence_packing_scheduler is not None:
        # The sequence-packing scheduler runs on every PP stage and reads its input there.
        return True
    return is_first_or_last_pipeline_stage(vp_stage) or mtp_on_this_rank(
        layout=pipeline_model_parallel_layout,
        mtp_num_layers=mtp_num_layers,
        shifted_heads=shifted_heads,
        ignore_virtual=False,
        vp_stage=vp_stage,
        pp_group=mpu.get_pipeline_model_parallel_group(),
    )


def is_dataset_built_on_rank(
    vp_stage: Optional[int] = None, is_packed_sequence: bool = False
) -> bool:
    """``is_dataset_built_on_rank_explicit`` applied to the registered model config: the predicate
    ``pretrain_gpt.py`` and ``pretrain_hybrid.py`` pass, and the default of ``build_gpt_datasets``.
    The transformer config is read at call time from the run container, so placement never
    requires the legacy arguments. The dev-only varlen SBHD validation check reads them from
    ``megatron.training.global_vars`` (where tests patch them) only when they are registered.
    """
    from megatron.training.global_vars import get_args, get_run_config

    try:
        args = get_args()
    except AssertionError:
        # No run has registered the legacy arguments: only the run config drives placement.
        args = None
    needs_padding_mask = getattr(args, 'sbhd_document_packing', False) or (
        getattr(args, 'use_varlen_dataset', False) and getattr(args, 'varlen_sbhd_validation', False)
    )
    if needs_padding_mask and mpu.get_tensor_model_parallel_rank() == 0:
        # Every PP stage consumes row-tail padding metadata from its TP0 data iterator.
        return True
    config = get_run_config().model.transformer
    return is_dataset_built_on_rank_explicit(
        vp_stage,
        is_packed_sequence,
        sequence_packing_scheduler=config.sequence_packing_scheduler,
        pipeline_model_parallel_layout=config.pipeline_model_parallel_layout,
        mtp_num_layers=config.mtp_num_layers,
        shifted_heads=uses_split_mtp_heads(config),
    )


def build_gpt_datasets(
    train_val_test_num_samples,
    vp_stage: Optional[int] = None,
    *,
    data_config: Any = None,
    built_on_rank: Optional[Callable[..., bool]] = None,
    validate_sbhd_packing: Optional[Callable[[Any], None]] = None,
):
    """Build the train, validation and test datasets from ``cfg.data``.

    Args:
        train_val_test_num_samples: the number of samples for the train, validation and test
            splits.
        vp_stage: the virtual pipeline stage the datasets are built for.
        data_config: ``cfg.data``; the registered run config's when omitted (the scripts'
            providers), given explicitly by tests and direct callers.
        built_on_rank: the rank predicate, called with ``vp_stage`` and ``is_packed_sequence``;
            ``is_dataset_built_on_rank`` (the GPT and hybrid rule) when omitted.
        validate_sbhd_packing: validate the model that consumes packed SBHD padding masks.
            Entry points without this callback cannot carry these masks.
    """
    from megatron.training.global_vars import get_run_config
    from megatron.training.utils import print_rank_0

    if data_config is None:
        data_config = get_run_config().data
    if built_on_rank is None:
        built_on_rank = is_dataset_built_on_rank
    dataset_type, config, is_packed_sequence = data_config.builder_inputs()
    if config.sbhd_document_packing:
        if validate_sbhd_packing is None:
            raise ValueError("--sbhd-document-packing is wired for pretrain_hybrid.py only")
        validate_sbhd_packing(config)
    # Each PP stage consumes row-tail masks in these SBHD modes, just as every
    # stage reads offsets for THD. This predicate only affects dataset placement.
    all_stages = is_packed_sequence or config.sbhd_document_packing or config.varlen_sbhd_validation

    print_rank_0("> building train, validation, and test datasets for GPT ...")

    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        dataset_type,
        train_val_test_num_samples,
        partial(built_on_rank, vp_stage=vp_stage, is_packed_sequence=all_stages),
        config,
    ).build()

    print_rank_0("> finished creating GPT datasets ...")

    return train_ds, valid_ds, test_ds
