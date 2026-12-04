# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import os
from typing import Any

import torch
from data_loading.task_encoder import MultiModalTaskEncoder
from dataloader_resume import (
    is_initial_checkpoint_load_without_dataloader_state,
    should_strictly_load_dataloader_state,
)
from dataset_helpers import TaskEncoder

from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.core.process_groups_config import require_process_groups, resolve_process_groups
from megatron.energon import (
    FileStoreCachePool,
    LimitDataset,
    RepeatDataset,
    SourceInfo,
    WorkerConfig,
    get_loader,
    get_savable_loader,
    get_train_dataset,
    get_val_datasets,
)
from megatron.energon.errors import log_exception
from megatron.training import get_args, get_run_config, get_train_state
from megatron.training.checkpointing import get_checkpoint_name


def use_new_dataloader_path():
    args = get_args()
    return args.packing_buffer_size is not None or getattr(args, "use_new_dataloader_path", False)


def datasets_provider(
    task_encoder,
    worker_config=None,
    *,
    sequence_length=None,
    packing_sequence_length=None,
    image_token_budget=None,
):
    """Create multimodal train, validation and test datasets."""
    args = get_args()

    length_inputs = dict(
        sequence_length=sequence_length, packing_sequence_length=packing_sequence_length
    )
    if task_encoder is not None:
        # MIMO supplies its own Energon encoder, including its sequence limits.
        train_task_encoder = val_task_encoder = task_encoder
    elif use_new_dataloader_path():
        train_task_encoder = MultiModalTaskEncoder(**length_inputs)
        val_task_encoder = MultiModalTaskEncoder(is_val=True, **length_inputs)
    else:
        train_task_encoder = TaskEncoder(image_token_budget=image_token_budget, **length_inputs)
        val_task_encoder = TaskEncoder(image_token_budget=image_token_budget, **length_inputs)

    dname = args.data_path[0] if type(args.data_path) is list else args.data_path
    train_dataset = get_train_dataset(
        dname,
        batch_size=args.micro_batch_size,
        task_encoder=train_task_encoder,
        max_samples_per_sequence=100,
        shuffle_buffer_size=100,
        worker_config=worker_config,
        packing_buffer_size=args.packing_buffer_size,
    )

    val_datasets_without_source_datasets = None
    if args.eval_iters > 0:
        val_datasets = get_val_datasets(
            dname,
            batch_size=args.micro_batch_size,
            # This is the total number over all workers
            # limit=args.eval_iters * get_num_microbatches(),
            task_encoder=val_task_encoder,
            worker_config=worker_config,
            # TODO: Currently disabled for val, there is no non-packed val dataset yet.
            # packing_buffer_size=args.packing_buffer_size,
            packing_buffer_size=None,
        )
        val_datasets_without_source_datasets = [
            # Limit the dataset to eval_iters * num_microbatches
            LimitDataset(
                # Repeat the inner dataset in case it's too short
                RepeatDataset(val_ds, worker_config=worker_config),
                length=args.eval_iters * get_num_microbatches(),
                worker_config=worker_config,
                reset_after_epoch=True,
            )
            for val_ds, _src_ds in val_datasets
        ]

    return train_dataset, val_datasets_without_source_datasets, None


def is_first_or_last_stage(pp_size, encoder_pipeline_model_parallel_size, pg_collection=None):
    """Check if the current pipeline parallel stage is the first or last stage.

    Args:
        pp_size: Pipeline-parallel size of the model.
        encoder_pipeline_model_parallel_size: Number of pipeline stages of the vision model.
        pg_collection: Process groups of the model; the stage is this rank's rank in its
            pipeline-parallel group. None falls back to the global parallel state with a
            ProcessGroupFallbackWarning; that fallback is deprecated.
    """
    if pp_size == 1:  # No pipeline parallelism.
        return True

    pg_collection = resolve_process_groups(
        pg_collection,
        owner="examples.multimodal.dataloader_provider.is_first_or_last_stage",
        required=("pp",),
        deprecated_in="0.21",
        removed_in="0.23",
    )
    is_valid_rank = False
    pp_rank = pg_collection.pp.rank()
    if encoder_pipeline_model_parallel_size == 0:
        # No separate pipeline stage for the vision model. Run the dataloader on the first and last pipeline stage.
        is_valid_rank = pp_rank in (0, pp_size - 1)
    elif encoder_pipeline_model_parallel_size == 1:
        # Separate pipeline stage for the vision model. Run the dataloader on the first vision and LM stage and last LM stage.
        is_valid_rank = pp_rank in (0, 1, pp_size - 1)
    else:
        raise NotImplementedError("encoder-pipeline-model-parallel-size > 1 is not supported yet")

    return is_valid_rank


def is_dataloader_rank(
    encoder_pipeline_model_parallel_size,
    deduplicate_across_context_parallel=False,
    pg_collection=None,
):
    """Check if we should have the dataloader on this tensor and pipeline parallel rank.

    Args:
        encoder_pipeline_model_parallel_size: Number of pipeline stages of the vision model.
        deduplicate_across_context_parallel: Run the dataloader only on the first rank of each
            context-parallel group.
        pg_collection: Process groups of the model, whose tensor-, context- and
            pipeline-parallel ranks select the dataloader ranks. None falls back to the global
            parallel state with a ProcessGroupFallbackWarning; that fallback is deprecated.
    """
    pg_collection = resolve_process_groups(
        pg_collection,
        owner="examples.multimodal.dataloader_provider.is_dataloader_rank",
        required=("tp", "cp", "pp"),
        deprecated_in="0.21",
        removed_in="0.23",
    )
    # Run dataloader only on the first tensor parallel rank (will be broadcasted to others).
    is_first_rank = pg_collection.tp.rank() == 0
    if deduplicate_across_context_parallel:
        is_first_rank = is_first_rank and pg_collection.cp.rank() == 0

    pp_size = pg_collection.pp.size()
    is_first_rank = is_first_rank and is_first_or_last_stage(
        pp_size, encoder_pipeline_model_parallel_size, pg_collection=pg_collection
    )

    return is_first_rank


def validate_length_inputs(args, *, sequence_length, packing_sequence_length):
    """Check the encoder length inputs on every rank.

    Only the loader ranks build the task encoders, so an error raised there would leave the other
    ranks waiting in the first collective; the provider checks before its loader-rank early return.
    """
    packing = args.packing_buffer_size is not None and args.packing_buffer_size > 0
    if packing and not (packing_sequence_length and packing_sequence_length > 0):
        raise ValueError("--packing-buffer-size needs --packing-seq-length > 0")
    if sequence_length and packing_sequence_length and sequence_length < packing_sequence_length:
        raise ValueError("--dataloader-seq-length must be >= --packing-seq-length")


def train_valid_test_dataloaders_provider(
    train_val_test_num_samples,
    task_encoder=None,
    *,
    restore_dataloader_state=True,
    sequence_length=None,
    packing_sequence_length=None,
    image_token_budget=None,
    pg_collection=None,
):
    """Build dataloaders, optionally skipping state restoration for a length-only probe.

    Args:
        train_val_test_num_samples: Target sizes of the train, validation and test datasets.
        task_encoder: Energon task encoder of the train and validation datasets. None builds the
            default task encoders from the length inputs.
        restore_dataloader_state: Restore the train dataloader state saved with the checkpoint.
        sequence_length: Sequence length of the default task encoders.
        packing_sequence_length: Packed sequence length of the default task encoders.
        image_token_budget: Image token budget of the default TaskEncoder.
        pg_collection: Process groups of the run. Its tensor-, context- and pipeline-parallel
            ranks select the dataloader ranks, and the loaders shard samples over its
            data-parallel group including the GTP weight-remat axis (dp_gtp_remat), or over its
            data-parallel group (dp) when the collection has no dp_gtp_remat. A collection
            with GTP weight remat (gtp_remat of more than one rank) must set dp_gtp_remat. Its
            pipeline-parallel size picks the checkpoint directory the dataloader state is
            restored from. None falls back to the global parallel state with a
            ProcessGroupFallbackWarning; that fallback is deprecated.
    """
    args = get_args()

    dataloader_prefetch_factor = getattr(args, "dataloader_prefetch_factor", 8)
    if dataloader_prefetch_factor <= 0:
        raise ValueError(
            "--dataloader-prefetch-factor must be positive, "
            f"got {dataloader_prefetch_factor}"
        )

    if task_encoder is None:
        validate_length_inputs(
            args, sequence_length=sequence_length, packing_sequence_length=packing_sequence_length
        )

    owner = "examples.multimodal.dataloader_provider.train_valid_test_dataloaders_provider"
    if pg_collection is None:
        pg_collection = resolve_process_groups(
            None,
            owner=owner,
            required=("tp", "cp", "pp", "dp_gtp_remat"),
            deprecated_in="0.21",
            removed_in="0.23",
        )
    else:
        require_process_groups(pg_collection, ("tp", "cp", "pp"), owner=owner)
    # The GTP weight-remat ranks of a data-parallel replica consume distinct samples, as in
    # build_pretraining_data_loader. Collections that predate the GTP weight-remat fields carry
    # only the replicate group, which holds every reader as long as that axis is off.
    gtp_remat = pg_collection.gtp_remat
    if pg_collection.dp_gtp_remat is None and gtp_remat is not None and gtp_remat.size() > 1:
        raise ValueError(
            f"{owner} requires pg_collection.dp_gtp_remat: with GTP weight remat, dp does not "
            "hold every rank that reads distinct data"
        )
    data_parallel_group = pg_collection.dp_gtp_remat or pg_collection.dp
    if data_parallel_group is None:
        raise ValueError(f"{owner} requires pg_collection.dp_gtp_remat or pg_collection.dp")

    # Dataloader is only on specific ranks.
    if not is_dataloader_rank(
        getattr(args, "encoder_pipeline_model_parallel_size", 0),
        deduplicate_across_context_parallel=getattr(
            args, "deduplicate_dataloader_across_context_parallel", False
        ),
        pg_collection=pg_collection,
    ):
        return None, None, None

    worker_debug_path = None
    worker_log_level = 0

    worker_config = WorkerConfig(
        rank=data_parallel_group.rank(),
        world_size=data_parallel_group.size(),
        num_workers=args.num_workers,
        data_parallel_group=data_parallel_group,
        worker_debug_path=worker_debug_path,
        worker_log_level=worker_log_level,
        seed_offset=args.dataloader_seed,
        global_error_handler=compact_sample_error_handler,
        restore_error_handler=compact_sample_error_handler,
    )
    train_ds, valid_ds1, test_ds = datasets_provider(
        task_encoder,
        worker_config,
        sequence_length=sequence_length,
        packing_sequence_length=packing_sequence_length,
        image_token_budget=image_token_budget,
    )

    if use_new_dataloader_path():
        prefetch_kwargs = {}
        if args.num_workers > 0:
            prefetch_kwargs["prefetch_factor"] = dataloader_prefetch_factor
        train_dataloader = get_savable_loader(
            train_ds,
            cache_pool=FileStoreCachePool(
                num_workers=8,
                # max_cache_size_gbytes=8,
                method="raw",
            ),
            watchdog_timeout_seconds=5 * 60,
            watchdog_initial_timeout_seconds=5 * 60 + (args.packing_buffer_size or 0) * 0.0075,
            **prefetch_kwargs,
        )
    else:
        train_dataloader = get_savable_loader(train_ds, worker_config=worker_config)

    # The full-dataset length probe runs before model checkpoint loading. Its
    # temporary loader must not restore state; the real loader below model setup
    # uses the checkpoint's resolved iteration and retains strict restore checks.
    checkpoint = get_run_config().checkpoint
    if restore_dataloader_state and checkpoint.load is not None:
        if getattr(args, "dataloader_save", None):
            train_state = get_train_state()
            iteration = train_state.iteration
            dp_rank = data_parallel_group.rank()
            strict_load = should_strictly_load_dataloader_state(args)
            # Read from the directory maybe_save_dataloader_state writes to: the canonical
            # TP0/PP0 directory of the model's pipeline layout.
            data_save_name = get_checkpoint_name(
                args.dataloader_save,
                iteration,
                pipeline_parallel=pg_collection.pp.size() > 1,
                tensor_rank=0,
                pipeline_rank=0,
                expert_parallel=False,
                expert_rank=0,
                basename=f"train_dataloader_dprank{dp_rank:03d}.pt",
            )
            if not os.path.exists(data_save_name):
                if is_initial_checkpoint_load_without_dataloader_state(train_state, checkpoint):
                    if dp_rank == 0:
                        print(
                            f"Dataset state {data_save_name} does not exist for the initial "
                            "checkpoint load; starting the dataloader from the beginning."
                        )
                elif strict_load:
                    raise FileNotFoundError(
                        f"Dataset state {data_save_name} does not exist; refusing to resume "
                        "without dataloader state."
                    )
                elif dp_rank == 0:
                    print(
                        f"Dataset state {data_save_name} does not exist; continuing without "
                        "restoring dataloader state."
                    )
            else:
                try:
                    dataset_state_dict = torch.load(
                        data_save_name, map_location="cpu", weights_only=False
                    )
                    train_dataloader.restore_state_rank(dataset_state_dict["dataloader_state_dict"])
                    print(f"restored dataset state from {data_save_name}")
                except Exception as e:
                    if strict_load:
                        raise RuntimeError(
                            f"Failed to restore dataloader state from {data_save_name}"
                        ) from e
                    if dp_rank == 0:
                        print(
                            f"Failed to restore dataloader state from {data_save_name}: {e}. "
                            "Continuing without restoring dataloader state."
                        )

    valid_dataloader = None
    if valid_ds1 is not None:
        if use_new_dataloader_path():
            valid_dataloader = [
                EnergonDataloader(
                    get_loader(
                        valid_ds,
                        cache_pool=FileStoreCachePool(method="raw"),
                        watchdog_initial_timeout_seconds=5 * 60
                        + (args.packing_buffer_size or 0) * 0.0075,
                        watchdog_timeout_seconds=5 * 60,
                    )
                )
                for valid_ds in valid_ds1
            ]
        else:
            valid_dataloader = [
                EnergonDataloader(get_loader(valid_ds, worker_config=worker_config))
                for valid_ds in valid_ds1
            ]

    test_dataloader = None

    return EnergonDataloader(train_dataloader), valid_dataloader, EnergonDataloader(test_dataloader)


class EnergonDataloader:
    """A wrapper to use Megatron Energon dataloader with the Megatron-LM training loop."""

    def __init__(self, dataloader):
        self._dataloader = dataloader
        self._iter = iter(cyclic_iter(dataloader))

    def __next__(self):
        return self._iter.__next__()

    def __iter__(self):
        return self._iter.__iter__()

    def save_state(self):
        return self._dataloader.save_state_rank()


def cyclic_iter(iter):
    while True:
        for x in iter:
            yield x


FIRST_TIME_EXCEPTION_INFO = False


def compact_sample_error_handler(
    exception: Exception, sample: Any | list[Any], sources: list[SourceInfo] | None = None
) -> None:
    """Compact sample error handler."""
    global FIRST_TIME_EXCEPTION_INFO

    if sources is not None:
        import json
        import urllib.parse

        # Create an energon viewer url:
        # vscode://nvidia.energon-sample-viewer/open?data=<URL-encoded-JSON>
        data_obj = [
            {
                "dataset_path": str(source.dataset_path),
                "index": source.index,
                "shard_name": source.shard_name,
                "file_names": list(source.file_names),
            }
            for source in sources
        ]
        url = f"vscode://nvidia.energon-sample-viewer/open?data={urllib.parse.quote(json.dumps(data_obj))}"
    if isinstance(exception, AssertionError):
        if sources is None:
            print(f"Assertion error in sample {str(sample)[:100]}: {exception}")
        else:
            print(f"Assertion error: {exception}")
            print(f"(Ctrl+)Click to view sample in energon viewer: {url}")
            if FIRST_TIME_EXCEPTION_INFO:
                print("Opening the sample requires the Energon sample viewer extension for VS Code.")
                FIRST_TIME_EXCEPTION_INFO = False
    else:
        import traceback

        print(f"Ignoring error processing sample:")
        traceback.print_exc()
