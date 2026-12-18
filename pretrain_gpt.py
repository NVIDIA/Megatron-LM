# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pretrain and SFT GPT."""

# Capture the true program start time BEFORE any heavy imports.
import time

_PROGRAM_START_TIME = time.time()


from megatron.rank_log_setup import suppress_duplicate_logs_off_rank0

# Quiet the duplicate warnings before the heavy imports below: torch raises its
# own deprecations while it is being imported, so a filter installed any later
# cannot reach them.
suppress_duplicate_logs_off_rank0()

from functools import partial
from typing import Optional

from gpt_builders import gpt_builder
from megatron.core import mpu
from megatron.core.context_parallel import ContextParallelBatch, get_batches_on_this_cp_rank
from megatron.core.context_parallel.module import get_cp_boundary_layout
from megatron.core.datasets.data_schedule import get_batch_on_this_rank_for_sequence_packing
from megatron.core.enums import ModelType
from megatron.core.models.gpt import GPTModel
from megatron.core.package_info import __version__ as mcore_version
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.parallel_state import get_context_parallel_group
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.multi_token_prediction import (
    mtp_on_this_rank as mtp_on_this_rank_func,
)
from megatron.core.utils import (
    StragglerDetector,
    flatten_batch_for_packed_sequences,
    get_attr_wrapped_model,
    get_batch_on_this_tp_rank,
    get_te_version,
    get_torch_version,
)
from megatron.training import (
    get_args,
    get_timers,
    inprocess_restart,
    pretrain,
    print_rank_0,
    set_startup_timestamps,
)
from megatron.training.argument_utils import (
    gpt_config_from_args,
    gpt_data_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_and_validate_args
from megatron.training.datasets.providers import build_gpt_datasets, is_dataset_built_on_rank
from megatron.training.datasets.utils import get_dataset_input_length
from megatron.training.distillation.config import paired_phases
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.initialize import _get_embedding_ranks as get_embedding_ranks
from megatron.training.losses import build_loss_func, language_model_loss
from megatron.training.training import update_seqlen_stats_from_cu_seqlens
from megatron.training.utils import is_first_or_last_pipeline_stage

try:
    from megatron.post_training.arguments import add_modelopt_args
    from megatron.post_training.model_config import (
        apply_modelopt_model_config,
        distillation_config_from_args,
    )
    from megatron.post_training.utils import should_use_modelopt_config

    has_nvidia_modelopt = True
except ImportError:
    has_nvidia_modelopt = False

stimer = StragglerDetector()

# Canonical, ordered schema of the fields ``get_batch`` returns. Kept alphabetical
# to match the historical ``sorted(batch.keys())`` order that callers unpack into.
BATCH_KEYS = [
    "attention_mask",
    "cu_seqlens",
    "cu_seqlens_padded",
    "dynamic_cp_group",
    "labels",
    "local_cp_size",
    "loss_mask",
    "max_seqlen",
    "position_ids",
    "tokens",
]


def get_batch(
    data_iterator,
    vp_stage: Optional[int] = None,
    pg_collection: Optional[ProcessGroupCollection] = None,
):
    """Generate a batch."""

    cfg = get_run_config()

    if cfg.model.transformer.sequence_packing_scheduler is not None:
        if pg_collection is None:
            # Compatibility for direct entrypoint callers; Core receives explicit groups.
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=["tp", "pp", "cp", "tp_cp", "dynamic_cp", "dynamic_tp_cp"]
            )
        return get_batch_on_this_rank_for_sequence_packing(
            data_iterator,
            vpp_size=cfg.model.transformer.virtual_pipeline_model_parallel_size,
            mtp_on_this_rank=mtp_on_this_rank_func(
                layout=cfg.model.transformer.pipeline_model_parallel_layout,
                mtp_num_layers=cfg.model.transformer.mtp_num_layers,
                ignore_virtual=False,
                vp_stage=vp_stage,
                pp_group=pg_collection.pp,
                vp_size=cfg.model.transformer.virtual_pipeline_model_parallel_size or 1,
            ),
            vp_stage=vp_stage,
            dynamic_cp=cfg.model.transformer.dynamic_context_parallel,
            pg_collection=pg_collection,
            config=cfg.model.transformer,
            return_context_parallel_batch=True,
        )

    # The data section's predicates and the dataset's fields; the packing path above needs
    # neither them nor the length.
    cp_size = cfg.model.transformer.context_parallel_size
    tp_rank = mpu.get_tensor_model_parallel_rank()
    has_cu_seqlens = cfg.data.has_cu_seqlens()
    # Use the caller's pipeline group when it is given, so a model on its own grid places MTP by
    # the same group the model uses (GPTModel/HybridModel read pg_collection.pp).
    pp_group = pg_collection.pp if pg_collection is not None else None
    if pp_group is None:
        pp_group = mpu.get_pipeline_model_parallel_group()
    mtp_on_this_rank = mtp_on_this_rank_func(
        layout=cfg.model.transformer.pipeline_model_parallel_layout,
        mtp_num_layers=cfg.model.transformer.mtp_num_layers,
        ignore_virtual=False,
        vp_stage=vp_stage,
        pp_group=pp_group,
    )
    # Dynamic CP always uses the sequence-packing path above.
    assert not cfg.model.transformer.dynamic_context_parallel

    if (
        not is_first_or_last_pipeline_stage(vp_stage)
        and not mtp_on_this_rank
        and not has_cu_seqlens
    ):
        return [None for _ in BATCH_KEYS]

    # The dataset's row width (the derived pack width for SFT).
    seq_length = get_dataset_input_length(cfg.data.dataset)
    batch = {}
    if tp_rank == 0:
        batch = next(data_iterator)
        if any(paired_phases(cfg)):
            from megatron.training.distillation.runtime import on_tp0_batch

            batch = on_tp0_batch(batch, hybrid=False, vp_stage=vp_stage)
        for key in BATCH_KEYS:
            batch[key] = (
                batch[key].cuda(non_blocking=True)
                if key in batch and batch[key] is not None
                else None
            )

    # Read after the early return above: an intermediate stage without cu_seqlens never looks at
    # the dataset (a loader-only section has none).
    create_attention_mask_in_dataloader = cfg.data.creates_attention_mask()
    batch = get_batch_on_this_tp_rank(
        batch,
        broadcast_src_rank=mpu.get_tensor_model_parallel_src_rank(),
        broadcast_group=mpu.get_tensor_model_parallel_group(),
        has_cu_seqlens=has_cu_seqlens,
        dynamic_cp=False,
        create_attention_mask_in_dataloader=create_attention_mask_in_dataloader,
        cp_size=cp_size,
        tp_rank=tp_rank,
        micro_batch_size=cfg.train.micro_batch_size,
        seq_length=seq_length,
        mtp_on_this_rank=mtp_on_this_rank,
        pipeline_model_parallel_size=cfg.model.transformer.pipeline_model_parallel_size,
        is_pipeline_first_stage=mpu.is_pipeline_first_stage(),
        is_pipeline_last_stage=mpu.is_pipeline_last_stage(),
    )

    batch = flatten_batch_for_packed_sequences(batch)

    boundary = get_cp_boundary_layout(cfg.model.transformer)
    cp_batch = get_batches_on_this_cp_rank(
        batch,
        boundary_layout=boundary,
        dynamic_cp=False,
        cp_group=get_context_parallel_group(),
        additional_layouts={
            cfg.model.transformer.attention_cp_layout,
            cfg.model.transformer.linear_attention_cp_layout,
        }
        - {boundary},
        sequence_parallel=cfg.model.transformer.sequence_parallel,
        tp_group=mpu.get_tensor_model_parallel_group(),
        tp_cp_group=(
            mpu.get_tensor_and_context_parallel_group()
            if cfg.model.transformer.sequence_parallel
            else None
        ),
        tokens_per_sample=seq_length,
    )
    cp_batch.prepare_module_layouts()
    if paired_phases(cfg)[1]:
        from megatron.training.distillation.runtime import stage_targets

        stage_targets(vp_stage=vp_stage)
    return cp_batch


def forward_step(
    data_iterator,
    model: GPTModel,
    return_schedule_plan: bool = False,
    *,
    loss_func=language_model_loss,
):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model (GPTModel): The GPT Model
        return_schedule_plan (bool): Whether to return the schedule plan instead of the output tensor
    """
    cfg = get_run_config()
    timers = get_timers()

    # Get the batch.
    timers('batch-generator', log_level=2).start()
    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        batch = get_batch(
            data_iterator, vp_stage, pg_collection=get_attr_wrapped_model(model, "pg_collection")
        )

        # Only populated by the has_cu_seqlens (--sft) 10-tuple branch below;
        # stays None for the 6-/7-tuple (unpacked) batch shapes.
        cu_seqlens = None
        cu_seqlens_padded = None

        if isinstance(batch, ContextParallelBatch):
            values = batch.get_batch()
            tokens, labels, loss_mask, attention_mask, position_ids = (
                values.get(key)
                for key in ("tokens", "labels", "loss_mask", "attention_mask", "position_ids")
            )
            padding_mask = values.get("padding_mask")
            packed_seq_params = batch.get_packed_seq_params()
            if packed_seq_params is not None:
                cu_seqlens = values["cu_seqlens"].squeeze(0)
                cu_seqlens_padded = packed_seq_params.cu_seqlens_q_padded
                if cfg.model.transformer.sequence_packing_scheduler is None:
                    update_seqlen_stats_from_cu_seqlens(cu_seqlens)
        elif len(batch) == 7:
            (
                tokens,
                labels,
                loss_mask,
                attention_mask,
                position_ids,
                packed_seq_params,
                padding_mask,
            ) = batch
        elif len(batch) == 6:
            tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params = batch
            padding_mask = None
        else:
            (
                attention_mask,
                cu_seqlens,
                cu_seqlens_padded,
                dynamic_cp_group,
                labels,
                local_cp_size,
                loss_mask,
                max_seqlen,
                position_ids,
                tokens,
            ) = batch

            padding_mask = None
            packed_seq_params = None
            if cu_seqlens is not None:
                # Squeeze the batch dim: the batch dict keeps cu_seqlens as (1, N)
                # for consistency, but PackedSeqParams and TE expect 1-D.
                cu_seqlens = cu_seqlens.squeeze(0)
                if cu_seqlens_padded is not None:
                    cu_seqlens_padded = cu_seqlens_padded.squeeze(0)
                # Use real (unpadded) cu_seqlens to feed the FLOPs accounting: varlen
                # attention only computes work for real tokens within each chunk.
                update_seqlen_stats_from_cu_seqlens(cu_seqlens)
                cu_seqlens_for_params = (
                    cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens
                )  # TODO(asolergi-nv): Currently there is a bug forcing cu_seqlens to be cu_seqlens_padded
                packed_seq_params = PackedSeqParams(
                    qkv_format="thd",
                    cu_seqlens_q=cu_seqlens_for_params,
                    cu_seqlens_kv=cu_seqlens_for_params,
                    cu_seqlens_q_padded=cu_seqlens_padded,
                    cu_seqlens_kv_padded=cu_seqlens_padded,
                    max_seqlen_q=int(max_seqlen.item()),
                    max_seqlen_kv=int(max_seqlen.item()),
                    local_cp_size=int(local_cp_size.item()) if local_cp_size is not None else None,
                    cp_group=dynamic_cp_group,
                    tokens_per_sample=get_dataset_input_length(cfg.data.dataset),
                )

        from megatron.training.distillation.legacy.utils import prepare_cached_logits_batch

        if any(paired_phases(cfg)):
            from megatron.training.distillation.saver import get_logits_saver

            saver = get_logits_saver()
            if saver is not None:
                boundaries = None
                if packed_seq_params is not None:
                    boundaries = packed_seq_params.cu_seqlens_q_padded
                    if boundaries is None:
                        boundaries = packed_seq_params.cu_seqlens_q
                saver.set_current_cu_seqlens(boundaries)
        else:
            prepare_cached_logits_batch(
                batch if isinstance(batch, ContextParallelBatch) else None,
                pg_collection=get_attr_wrapped_model(model, "pg_collection"),
                packed_seq_params=packed_seq_params,
            )

    timers('batch-generator').stop()

    with stimer:
        if return_schedule_plan:
            assert (
                cfg.model.transformer.overlap_moe_expert_parallel_comm
            ), "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
            schedule_plan = model.build_schedule_plan(
                tokens,
                position_ids,
                attention_mask,
                labels=labels,
                loss_mask=loss_mask,
                packed_seq_params=packed_seq_params,
                padding_mask=padding_mask,
            )
            return schedule_plan, partial(loss_func, loss_mask, model=model)
        else:
            output_tensor = model(
                tokens,
                position_ids,
                attention_mask,
                labels=labels,
                loss_mask=loss_mask,
                packed_seq_params=packed_seq_params,
                padding_mask=padding_mask,
            )

    return output_tensor, partial(loss_func, loss_mask, model=model)


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build the train, validation and test datasets from the run config's ``cfg.data``.

    The provider body is ``megatron.training.datasets.providers.build_gpt_datasets``, shared with
    ``pretrain_hybrid.py`` and ``pretrain_hybrid_flex.py``, called with the shared rank
    predicate.
    """
    if paired_phases(get_run_config())[1]:
        from megatron.training.distillation.runtime import build_validation_datasets

        return build_validation_datasets(
            train_val_test_num_samples, vp_stage, is_dataset_built_on_rank, hybrid=False
        )
    return build_gpt_datasets(
        train_val_test_num_samples, vp_stage, built_on_rank=is_dataset_built_on_rank
    )


if __name__ == "__main__":
    # Timestamp right after entering __main__ block (after all imports/library setup)
    _MAIN_ENTRY_TIME = time.time()

    print_rank_0(f'> PyTorch version ................ {get_torch_version()}')
    print_rank_0(f'> Megatron-Core version .......... {mcore_version}')
    print_rank_0(f'> Transformer Engine version ... {get_te_version()}')

    # Register startup timestamps for timing report in pretrain()
    set_startup_timestamps(program_start=_PROGRAM_START_TIME, main_entry=_MAIN_ENTRY_TIME)

    # Temporary for transition to core datasets
    setattr(train_valid_test_datasets_provider, "is_distributed", True)

    # Optionally enable inprocess restart on pretrain
    pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    args = parse_and_validate_args(
        extra_args_provider=add_modelopt_args if has_nvidia_modelopt else None,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
    )
    model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=True)
    full_config = pretrain_cfg_container_from_args(
        args, model_cfg, data_cfg=gpt_data_config_from_args(args)
    )
    if has_nvidia_modelopt and should_use_modelopt_config(args, checkpoint=full_config.checkpoint):
        apply_modelopt_model_config(full_config.model, args)
        full_config.distillation = distillation_config_from_args(args, full_config.model)
    set_run_config(full_config)
    pretrain(
        full_config,
        train_valid_test_datasets_provider,
        ModelType.encoder_or_decoder,
        partial(forward_step, loss_func=build_loss_func(full_config)),
        store=store,
    )
