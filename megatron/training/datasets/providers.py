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
from megatron.core.transformer.multi_token_prediction import mtp_on_this_rank
from megatron.training.datasets.base import DATASET_PROVIDERS, CustomDatasetConfig, DatasetBuildContext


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

    if isinstance(data_config.dataset, CustomDatasetConfig):
        from megatron.bridge.data.utils import get_dataset_provider

        return call_dataset_provider(
            train_val_test_num_samples,
            vp_stage,
            provider=get_dataset_provider(data_config.dataset),
            data_config=data_config,
            built_on_rank=built_on_rank,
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


def _is_vlm_dataset_rank(*, vp_stage: int | None = None, is_packed_sequence: bool = False) -> bool:
    """Every pipeline stage needs visual metadata; one TP rank reads it."""
    return mpu.get_tensor_model_parallel_rank() == 0


def uses_vlm_batch_reader(forward_step):
    """Whether this step reads VLM batches on TP rank zero of each pipeline stage."""
    from megatron.training.forward_steps.vlm_step import forward_step as vlm_step

    while isinstance(forward_step, partial):
        forward_step = forward_step.func
    return forward_step is vlm_step


def bind_recipe_dataset_provider(provider, selected_type, data_config, forward_step):
    """Bind registered recipe providers; low-level callers supply their own ready-to-call provider."""
    if provider is not build_gpt_datasets and not (
        issubclass(selected_type, CustomDatasetConfig) and provider in DATASET_PROVIDERS.values()
    ):
        return provider

    built_on_rank = _is_vlm_dataset_rank if uses_vlm_batch_reader(forward_step) else is_dataset_built_on_rank
    dataset = data_config.dataset
    if type(dataset) is not selected_type:
        if isinstance(dataset, CustomDatasetConfig):
            from megatron.bridge.data.utils import get_dataset_provider

            provider = get_dataset_provider(dataset)
        else:
            provider = build_gpt_datasets
    if provider is not build_gpt_datasets:
        provider = partial(call_dataset_provider, provider=provider)
    provider = partial(provider, data_config=data_config, built_on_rank=built_on_rank)
    provider.is_distributed = True
    return provider


def call_dataset_provider(
    train_val_test_num_samples,
    vp_stage=None,
    *,
    data_config,
    built_on_rank,
    provider,
):
    """Adapt a custom provider to the training loop's sample counts and virtual pipeline stage."""
    from megatron.core.datasets.utils import Split
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.training.global_vars import get_run_config, get_tokenizer

    dataset = data_config.dataset
    requires_fixed_sequence_length = True
    if built_on_rank is _is_vlm_dataset_rank:
        # vlm_step broadcasts the actual tensor shapes before the payloads.
        transformer = get_run_config().model.transformer
        requires_fixed_sequence_length = (
            (transformer.pipeline_model_parallel_size > 1 and not transformer.variable_seq_lengths)
            or transformer.expert_model_parallel_size > 1
            or transformer.cuda_graph_impl != "none"
        )
    # Source materialization contains collectives: every rank must enter the builder.
    context = DatasetBuildContext(
        *train_val_test_num_samples,
        tokenizer=get_tokenizer(),
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        dataloader=data_config.dataloader,
        requires_fixed_sequence_length=requires_fixed_sequence_length,
        micro_batch_size=(
            get_run_config().train.micro_batch_size
            if data_config.dataloader.dataloader_type == "external"
            else None
        ),
    )
    datasets = provider(context.sample_counts, dataset, native_context=context)
    if data_config.dataloader.dataloader_type == "external":
        # External providers may prepare sources collectively. Only TP readers keep
        # their VLM loader; other forward steps retain the provider's own rank layout.
        if built_on_rank is _is_vlm_dataset_rank and not built_on_rank():
            return None, None, None
        return datasets
    if not built_on_rank(vp_stage=vp_stage, is_packed_sequence=data_config.has_cu_seqlens()):
        return None, None, None
    for dataset, split in zip(datasets, (Split.train, Split.valid, Split.test)):
        if dataset is not None:
            dataset.index_split = split
    return datasets
