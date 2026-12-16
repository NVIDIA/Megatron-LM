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
from typing import TYPE_CHECKING, Any, Callable, Optional

from megatron.core import mpu
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.transformer.multi_token_prediction import mtp_on_this_rank


if TYPE_CHECKING:
    from megatron.training.config.dataset_config import DataConfig


def is_dataset_built_on_rank_explicit(
    vp_stage: Optional[int],
    is_packed_sequence: bool,
    *,
    sequence_packing_scheduler: Optional[str],
    pipeline_model_parallel_layout: Any,
    mtp_num_layers: Optional[int],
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
        ignore_virtual=False,
        vp_stage=vp_stage,
        pp_group=mpu.get_pipeline_model_parallel_group(),
    )


def is_dataset_built_on_rank(
    vp_stage: Optional[int] = None, is_packed_sequence: bool = False
) -> bool:
    """``is_dataset_built_on_rank_explicit`` applied to the registered model config: the predicate
    ``pretrain_gpt.py`` and ``pretrain_hybrid.py`` pass, and the default of ``build_gpt_datasets``.
    The transformer config is read at call time from the run container.
    """
    from megatron.training.global_vars import get_run_config

    config = get_run_config().model.transformer
    return is_dataset_built_on_rank_explicit(
        vp_stage,
        is_packed_sequence,
        sequence_packing_scheduler=config.sequence_packing_scheduler,
        pipeline_model_parallel_layout=config.pipeline_model_parallel_layout,
        mtp_num_layers=config.mtp_num_layers,
    )


def build_gpt_datasets(
    train_val_test_num_samples,
    vp_stage: Optional[int] = None,
    *,
    data_config: Any = None,
    built_on_rank: Optional[Callable[..., bool]] = None,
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
    """
    from megatron.training.global_vars import get_run_config
    from megatron.training.utils import print_rank_0

    if data_config is None:
        data_config = get_run_config().data
    if built_on_rank is None:
        built_on_rank = is_dataset_built_on_rank
    from megatron.training.datasets.base import CustomDatasetConfig

    if isinstance(data_config.dataset, CustomDatasetConfig):
        # CLI providers can also be called directly after initialization.
        return get_pretrain_dataset_provider(data_config, built_on_rank)(
            train_val_test_num_samples, vp_stage=vp_stage
        )
    dataset_type, config, is_packed_sequence = data_config.builder_inputs()

    print_rank_0("> building train, validation, and test datasets for GPT ...")

    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        dataset_type,
        train_val_test_num_samples,
        partial(built_on_rank, vp_stage=vp_stage, is_packed_sequence=is_packed_sequence),
        config,
    ).build()

    print_rank_0("> finished creating GPT datasets ...")

    return train_ds, valid_ds, test_ds


def get_pretrain_dataset_provider(
    data_config: "DataConfig", built_on_rank: Callable[..., bool] | None = None
) -> Callable:
    """Bind the provider selected by the recipe, before tokenizer and groups exist."""
    from megatron.training.datasets.base import CustomDatasetConfig, find_dataset_provider

    if isinstance(data_config.dataset, CustomDatasetConfig):
        provider = partial(
            _build_custom_datasets,
            provider=find_dataset_provider(data_config.dataset, respect_build_override=True),
            data_config=data_config,
            built_on_rank=built_on_rank or is_dataset_built_on_rank,
        )
    else:
        provider = partial(build_gpt_datasets, data_config=data_config, built_on_rank=built_on_rank)
    provider.is_distributed = True
    return provider


def _build_custom_datasets(
    train_val_test_num_samples, vp_stage=None, *, provider, data_config, built_on_rank
):
    """Supply runtime inputs and retain the splits consumed by this pipeline stage."""
    from megatron.core.datasets.utils import Split
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.training.datasets.base import DatasetBuildContext
    from megatron.training.global_vars import get_run_config, get_tokenizer

    # Source materialization contains collectives: every rank must enter the builder.
    context = DatasetBuildContext(
        *train_val_test_num_samples,
        tokenizer=get_tokenizer(),
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        dataloader=data_config.dataloader,
        micro_batch_size=(
            get_run_config().train.micro_batch_size
            if data_config.dataloader.dataloader_type == "external"
            else None
        ),
    )
    if provider is None:
        datasets = data_config.dataset.build_datasets(context)
    else:
        datasets = provider(train_val_test_num_samples, data_config.dataset, native_context=context)
    if data_config.dataloader.dataloader_type == "external":
        # External VLM loaders own their rank layout. vlm_step consumes a batch
        # on every model-parallel rank; GPT's TP0-only broadcast rule does not apply.
        return datasets
    if not built_on_rank(vp_stage=vp_stage, is_packed_sequence=data_config.has_cu_seqlens()):
        return None, None, None
    for dataset, split in zip(datasets, (Split.train, Split.valid, Split.test)):
        if dataset is not None:
            dataset.index_split = split
    return datasets
