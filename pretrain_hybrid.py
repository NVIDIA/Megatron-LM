# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Pretrain and SFT Hybrid."""

# Capture the true program start time BEFORE any heavy imports.
import time

_PROGRAM_START_TIME = time.time()

import os

from megatron.rank_log_setup import suppress_duplicate_logs_off_rank0

# Quiet the duplicate warnings before the heavy imports below: torch raises its
# own deprecations while it is being imported, so a filter installed any later
# cannot reach them.
suppress_duplicate_logs_off_rank0()

from functools import lru_cache, partial
from typing import Any, Optional

import torch

from hybrid_builders import hybrid_builder
from megatron.core import mpu
from megatron.core.context_parallel import ContextParallelBatch, get_batches_on_this_cp_rank
from megatron.core.datasets.data_schedule import get_batch_on_this_rank_for_sequence_packing
from megatron.core.enums import ModelType
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.package_info import __version__ as mcore_version
from megatron.core.parallel_state import get_context_parallel_group
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.transformer.loop.guards import uses_split_mtp_heads
from megatron.core.transformer.loop.reporting import loop_metric_report
from megatron.core.transformer.loop.rsbf_executor import (
    RSBF_BATCH_FUNC_ATTR,
    RSBF_LOSS_VALIDATOR_ATTR,
    LoopMicrobatch,
)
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
from megatron.training.argument_utils import (  # noqa: F401  (core_gpt_dataset_config_from_args: legacy shape, importable from here)
    core_gpt_dataset_config_from_args,
    gpt_data_config_from_args,
    hybrid_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import check_sbhd_packing_indexer_loss, parse_and_validate_args
from megatron.training.datasets.providers import build_gpt_datasets, is_dataset_built_on_rank
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.training import (
    update_seqlen_stats_from_cu_seqlens,
    update_seqlen_stats_from_padding_mask,
)
from megatron.training.utils import is_first_or_last_pipeline_stage, prepare_packed_seq_params
from model_provider import model_provider

try:
    from megatron.post_training.arguments import add_modelopt_args
    from megatron.post_training.loss_func import loss_func as loss_func_modelopt
    from megatron.post_training.model_builder import ModelOptHybridModelConfig
    from megatron.post_training.utils import maybe_enable_modelopt

    has_nvidia_modelopt = True
except ImportError as error:
    missing_module = error.name or ""
    if missing_module != "modelopt" and not missing_module.startswith("modelopt."):
        raise
    has_nvidia_modelopt = False

stimer = StragglerDetector()

# Canonical, ordered batch schema. Kept alphabetical to match the
# historical ``sorted(batch.keys())`` order.
BATCH_KEYS = [
    "attention_mask",
    "cu_seqlens",
    "cu_seqlens_padded",
    "dynamic_cp_group",
    "labels",
    "local_cp_size",
    "loss_mask",
    "max_seqlen",
    # Dev-only varlen SBHD validation field; see needs_padding_mask in get_batch.
    "padding_mask",
    "position_ids",
    "tokens",
]


def _needs_padding_mask(args) -> bool:
    """Whether every batch carries a batch-first padding mask on every PP stage: the varlen
    SBHD validation path and SBHD document packing (row-tail padding)."""
    return (
        getattr(args, "use_varlen_dataset", False)
        and getattr(args, "varlen_sbhd_validation", False)
    ) or getattr(args, "sbhd_document_packing", False)


def get_batch(data_iterator, vp_stage=None, pg_collection: Optional[ProcessGroupCollection] = None):
    """Generate a batch."""

    args = get_args()
    cfg = get_run_config()

    if cfg.model.transformer.sequence_packing_scheduler is not None:
        if pg_collection is None:
            # Compatibility for direct entrypoint callers; Core receives explicit groups.
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=["tp", "pp", "cp", "tp_cp", "dynamic_cp", "dynamic_tp_cp"]
            )
        cp_batch = get_batch_on_this_rank_for_sequence_packing(
            data_iterator,
            vpp_size=cfg.model.transformer.virtual_pipeline_model_parallel_size,
            mtp_on_this_rank=mtp_on_this_rank_func(
                layout=cfg.model.transformer.pipeline_model_parallel_layout,
                mtp_num_layers=cfg.model.transformer.mtp_num_layers,
                shifted_heads=uses_split_mtp_heads(cfg.model.transformer),
                include_loss_stage=True,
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
        # NOTE(nightly-sync 26_10_2026): restored dev-only frontend hook, dropped by main's
        # DCP V2 rewrite (ea99fdfce). Main never had prepare_packed_seq_params, so this is a
        # merge accident rather than an intentional removal. Main's structure is kept:
        # return_context_parallel_batch=True is main-only API that four of its own test files
        # depend on, so the callee still builds the ContextParallelBatch and the hook runs on
        # the metadata it carries (dev applied it before wrapping, which is now the callee's
        # job). prepare_packed_seq_params finalizes CP routes in place, matching the
        # discard-the-return form dev itself used in forward_step.
        prepare_packed_seq_params(
            cp_batch.get_packed_seq_params(), cfg.model.transformer, cp_group=pg_collection.cp
        )
        return cp_batch

    cp_size = cfg.model.transformer.context_parallel_size
    tp_rank = mpu.get_tensor_model_parallel_rank()
    is_sft = args.sft
    has_cu_seqlens = is_sft or args.dataloader_inter_document_masking
    create_attention_mask_in_dataloader = args.create_attention_mask_in_dataloader
    # NOTE(nightly-sync 26_10_2026): restored dev-only plumbing. Main's DCP V2 rewrite of
    # this function (ea99fdfce) dropped it, but the callee in megatron/core/utils.py still
    # takes needs_padding_mask ("Broadcast a batch-first padding mask on every PP stage")
    # and dev's tests/unit_tests/data/test_get_batch.py::
    # test_hybrid_sbhd_validation_broadcasts_padding_mask_on_all_pp_stages still asserts
    # the behaviour, so the caller was the only side that lost it.
    needs_padding_mask = _needs_padding_mask(args)
    # Use the caller's pipeline group when it is given, so a model on its own grid places MTP by
    # the same group the model uses (GPTModel/HybridModel read pg_collection.pp).
    pp_group = pg_collection.pp if pg_collection is not None else None
    if pp_group is None:
        pp_group = mpu.get_pipeline_model_parallel_group()
    mtp_on_this_rank = mtp_on_this_rank_func(
        layout=cfg.model.transformer.pipeline_model_parallel_layout,
        mtp_num_layers=cfg.model.transformer.mtp_num_layers,
        shifted_heads=uses_split_mtp_heads(cfg.model.transformer),
        include_loss_stage=True,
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
        and not needs_padding_mask
    ):
        return ContextParallelBatch(
            boundary_layout=cfg.model.transformer.linear_cp_layout,
            batches_by_layout={cfg.model.transformer.linear_cp_layout: dict.fromkeys(BATCH_KEYS)},
            packed_seq_params_by_layout={cfg.model.transformer.linear_cp_layout: None},
        )

    batch = {}
    if tp_rank == 0:
        batch = next(data_iterator)
        for key in BATCH_KEYS:
            batch[key] = (
                batch[key].cuda(non_blocking=True)
                if key in batch and batch[key] is not None
                else None
            )

    batch = get_batch_on_this_tp_rank(
        batch,
        broadcast_src_rank=mpu.get_tensor_model_parallel_src_rank(),
        broadcast_group=mpu.get_tensor_model_parallel_group(),
        has_cu_seqlens=has_cu_seqlens,
        dynamic_cp=False,
        create_attention_mask_in_dataloader=create_attention_mask_in_dataloader,
        cp_size=cp_size,
        tp_rank=tp_rank,
        micro_batch_size=args.micro_batch_size,
        seq_length=args.seq_length,
        mtp_on_this_rank=mtp_on_this_rank,
        pipeline_model_parallel_size=cfg.model.transformer.pipeline_model_parallel_size,
        is_pipeline_first_stage=mpu.is_pipeline_first_stage(),
        is_pipeline_last_stage=mpu.is_pipeline_last_stage(),
        needs_padding_mask=needs_padding_mask,
    )
    # Non-validation TP receivers do not allocate this optional field.
    batch.setdefault("padding_mask", None)
    if needs_padding_mask and (vp_stage is None or vp_stage == 0):
        # Padded SBHD validation: feed the real per-sample lengths to the FLOPs
        # accounting once per pipeline rank and micro-batch (first virtual stage),
        # using the CP-unsliced [micro_batch_size, seq_length] mask, so the
        # reported TFLOP/s count useful work only, like the packed THD path.
        update_seqlen_stats_from_padding_mask(batch["padding_mask"])

    batch = flatten_batch_for_packed_sequences(batch)

    if not is_first_or_last_pipeline_stage(vp_stage) and not mtp_on_this_rank:
        # needs_padding_mask makes this branch reachable with has_cu_seqlens False, so
        # read the packing fields defensively (dev's shape) instead of indexing them.
        assert has_cu_seqlens or needs_padding_mask
        batch = {
            **dict.fromkeys(BATCH_KEYS),
            'cu_seqlens': batch.get('cu_seqlens'),
            'cu_seqlens_padded': batch.get('cu_seqlens_padded'),
            'max_seqlen': batch.get('max_seqlen'),
            'padding_mask': batch.get('padding_mask'),
        }

    additional_layouts = set()
    if (
        cp_size > 1
        and cfg.model.transformer.linear_cp_layout != cfg.model.transformer.attention_cp_layout
    ):
        additional_layouts.add(cfg.model.transformer.attention_cp_layout)
    return get_batches_on_this_cp_rank(
        batch,
        boundary_layout=cfg.model.transformer.linear_cp_layout,
        dynamic_cp=False,
        cp_group=get_context_parallel_group(),
        additional_layouts=additional_layouts,
        use_per_sequence_balancing=args.dataloader_inter_document_masking and not is_sft,
        sequence_parallel=cfg.model.transformer.sequence_parallel,
        tp_group=mpu.get_tensor_model_parallel_group(),
        tp_cp_group=(
            mpu.get_tensor_and_context_parallel_group()
            if (
                cfg.model.transformer.sequence_parallel
                and cfg.model.transformer.tensor_model_parallel_size > 1
            )
            else None
        ),
        tokens_per_sample=args.seq_length,
    )


# define spiky loss as a loss that's 10x the max loss observed
SPIKY_LOSS_FACTOR = 10


@lru_cache(maxsize=1)
def _build_cached_logits_loss_func(
    logprobs_dir, decode_threads, msc_prefetch_depth, kd_loss_alpha, ignore_errors, ignore_hash
):
    """Build (once) the offline knowledge-distillation loss callable for cached logits.

    Memoized so the teacher log-probability reader is constructed a single time per
    process, replacing the previous module-level mutable global.
    """
    from megatron.training.distillation import LossFuncCallable

    return LossFuncCallable(
        logprobs_dir=logprobs_dir,
        decode_threads=decode_threads,
        msc_prefetch_depth=msc_prefetch_depth,
        kd_loss_alpha=kd_loss_alpha,
        ignore_errors=ignore_errors,
        ignore_hash=ignore_hash,
    )


def validate_loss(loss: torch.Tensor) -> None:
    """The rerun-state-machine checks of a local loss: NaN and Inf (fatal, with
    ``check_for_nan_in_loss_and_grad``) and spiky loss (non-fatal, with ``check_for_spiky_loss``).

    ``loss_func`` runs them per microbatch; the loop RSBF schedule runs them once per step on
    the step's summed loss divided by its microbatch count (the mean per-microbatch sum, a
    host tensor, so the checks add no device sync).
    """
    # Check individual rank losses are not NaN prior to DP all-reduce.
    rerun_state_machine = get_rerun_state_machine()
    cfg = get_run_config()
    if cfg.rerun_state_machine.check_for_nan_in_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are deterministic
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are deterministic
            fatal=True,
        )
    # Check for spiky loss
    if cfg.rerun_state_machine.check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=SPIKY_LOSS_FACTOR,
                context="loss",
            ),
            message="Spiky loss",
            tolerance=0.0,  # forward pass calculations are deterministic
            fatal=False,
        )


def loss_func(
    loss_mask: torch.Tensor,
    output_tensor: torch.Tensor,
    model: Optional[HybridModel] = None,
    loop_losses=None,
    loop_metrics=None,
    validate: bool = True,
    loop_metric_populations=None,
):
    """Loss function.

    Args:
        loss_mask (torch.Tensor): Used to mask out some portions of the loss
        output_tensor (torch.Tensor): The tensor with the losses
        model (HybridModel, optional): The model (can be wrapped)
        loop_losses (dict, optional): Auxiliary losses of a loop decoder for this microbatch
            (MoR router losses), added per token.
        loop_metrics (dict, optional): Loop decoder metrics for this microbatch (depth,
            token layers, FLOPs per token), each reported as ``[value summed over its
            population, population size]`` (``megatron/core/transformer/loop/reporting.py``),
            so the logged value is the per-token mean in the eager and RSBF schedules alike.
        validate (bool): Run the rerun-state-machine checks (NaN / Inf / spiky loss,
            ``validate_loss``) on this loss. The loop RSBF schedule passes False and validates
            the step once instead (no host sync per sample; see ``validate_loss``).
        loop_metric_populations (dict, optional): The loop decoder's population size of each
            metric not defined over the issued tokens (MoR metrics: valid tokens).

    Returns:
        the loss scalar for this micro-batch
        the number of non-padded tokens in this microbatch
        a dict containing reporting metrics on the loss and number of tokens across
            the data parallel ranks
    """
    args = get_args()
    if args.logits_load_dir is not None:
        # Offline knowledge distillation loss using cached teacher log-probabilities.
        loss_func_cached_logits = _build_cached_logits_loss_func(
            logprobs_dir=args.logits_load_dir,
            decode_threads=args.logits_load_decode_threads,
            msc_prefetch_depth=args.logits_load_msc_prefetch_depth,
            kd_loss_alpha=args.logits_load_kd_loss_alpha,
            ignore_errors=args.logits_load_ignore_errors,
            ignore_hash=args.logits_load_ignore_hash,
        )
        loss, num_tokens, report = loss_func_cached_logits(loss_mask, output_tensor, model=model)
    elif has_nvidia_modelopt and getattr(args, 'modelopt_enabled', False):  # [ModelOpt]
        loss, num_tokens, report = loss_func_modelopt(loss_mask, output_tensor, model=model)
    else:
        losses = output_tensor.view(-1).float()
        loss_mask = loss_mask.view(-1).float()
        loss = torch.sum(losses * loss_mask)

        num_tokens = loss_mask.sum().clone().detach().to(torch.int)
        report = {'lm loss': torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])}

    # Capture these tensors with the forward's loss closure, so another
    # microbatch cannot overwrite its depth-router objective.
    for name, auxiliary in (loop_losses or {}).items():
        loss = loss + num_tokens * auxiliary
        report[name] = torch.stack((auxiliary.detach() * num_tokens, num_tokens))
    # Loop metrics: [value summed over the metric's population, population size] (the
    # per-token loss tensor has one element per issued token).
    report.update(
        loop_metric_report(
            loop_metrics, issued_tokens=output_tensor.numel(), populations=loop_metric_populations
        )
    )

    if validate:
        validate_loss(loss)

    return loss, num_tokens, report


def forward_step(data_iterator, model: HybridModel):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model (HybridModel): The Hybrid Model
    """
    args = get_args()
    timers = get_timers()

    # Get the batch.
    timers('batch-generator', log_level=2).start()

    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        cp_batch = get_batch(
            data_iterator, vp_stage, pg_collection=get_attr_wrapped_model(model, "pg_collection")
        )
        batch = cp_batch.get_batch()
        attention_mask = batch.get("attention_mask")
        cu_seqlens = batch.get("cu_seqlens")
        labels = batch.get("labels")
        loss_mask = batch.get("loss_mask")
        position_ids = batch.get("position_ids")
        tokens = batch.get("tokens")
        packed_seq_params = cp_batch.get_packed_seq_params()
        padding_mask = batch.get("padding_mask")
        # With a sequence packing scheduler, get_batch already prepared the packed metadata,
        # so preparing it again would only rebuild the THD routes and DSA layout tables. It
        # stays for the get_batch path that builds its batch locally. (The FLOPs statistics
        # need no such gate: update_seqlen_stats_from_cu_seqlens ignores microbatch updates
        # once train_step has seeded the global statistics from the scheduler.) The scheduler
        # setting is read from the run config, as get_batch and train_step read it.
        if cu_seqlens is not None:
            update_seqlen_stats_from_cu_seqlens(cu_seqlens.squeeze(0))
        if (
            packed_seq_params is not None
            and get_run_config().model.transformer.sequence_packing_scheduler is None
        ):
            # NOTE(nightly-sync 26_10_2026): restored dev-only hook (dev's forward_step
            # carried it as well as get_batch). This covers the non-packing get_batch path,
            # whose ContextParallelBatch is built locally and so never passes through the
            # scheduler branch that prepares the metadata.
            prepare_packed_seq_params(
                packed_seq_params,
                get_attr_wrapped_model(model, "config"),
                cp_group=getattr(get_attr_wrapped_model(model, "pg_collection"), "cp", None),
            )

        # Offline logits KD: record this microbatch's global (un-CP-sharded)
        # document boundaries so the saver can persist them alongside the
        # logits _forward_hook is about to capture -- required for
        # document-aware CP reassembly of packed (--sft) sequences. cu_seqlens
        # (unpadded) is left in place of cu_seqlens_padded above cp_size == 1,
        # where the batch dict never populates the padded variant.
        from megatron.training.distillation.logits_saver import get_logits_saver

        saver = get_logits_saver()
        if saver is not None:
            cu_seqlens_padded = batch.get("cu_seqlens_padded")
            saver.set_current_cu_seqlens(
                cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens
            )

    timers('batch-generator').stop()

    with stimer:
        output_tensor = model(
            tokens,
            position_ids,
            attention_mask,
            labels=labels,
            packed_seq_params=packed_seq_params,
            loss_mask=loss_mask,
            padding_mask=padding_mask,
            cp_batch=cp_batch,
        )

    # [ModelOpt]: model is needed to access ModelOpt distillation losses
    decoder = _loop_metrics_decoder(model, args)
    return output_tensor, partial(
        loss_func,
        loss_mask,
        model=model,
        loop_losses=getattr(decoder, "loop_losses", None),
        loop_metrics=getattr(decoder, "loop_metrics", None),
        loop_metric_populations=getattr(decoder, "loop_metric_populations", None),
    )


def _loop_metrics_decoder(model, args):
    """The decoder whose ``loop_losses`` / ``loop_metrics`` / ``loop_metric_populations`` the
    loss function reads: a loop decoder, or a non-loop decoder with
    ``--loop-carrier-diagnostics-segments`` (its boundary hooks fill ``loop_metrics``,
    megatron/training/loop_diagnostics.py); None otherwise."""
    if (
        getattr(args, "loop_architecture", "none") != "none"
        or getattr(args, "loop_carrier_diagnostics_segments", None) is not None
    ):
        return get_attr_wrapped_model(model, "decoder")
    return None


def loop_rsbf_batch(data_iterator, model: HybridModel) -> LoopMicrobatch:
    """One microbatch for the loop RSBF schedule (``loop_schedule='rsbf'``): the batch of
    ``forward_step`` without the model call.

    The schedule runs the model as per-sample cells and calls the returned ``loss_func`` once
    per sample with that sample's ``loss_mask`` and per-token loss. The loss function does not
    validate (no host sync per sample); the schedule runs ``validate_loss`` once per step on
    the mean per-microbatch loss sum (``forward_step.loop_rsbf_validate_loss``).

    Args:
        data_iterator: Input data iterator
        model (HybridModel): The Hybrid Model (can be wrapped)
    """
    args = get_args()
    timers = get_timers()
    if getattr(args, "logits_load_dir", None) is not None:
        # The cached-logit reader pairs logits with microbatches by call order; RSBF calls the
        # loss function per sample in backward-item order.
        raise ValueError("loop_schedule='rsbf' does not support --logits-load-dir")
    if has_nvidia_modelopt and getattr(args, "modelopt_enabled", False):
        raise ValueError("loop_schedule='rsbf' does not support ModelOpt losses")

    timers('batch-generator', log_level=2).start()
    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        cp_batch = get_batch(data_iterator, vp_stage)
        batch = cp_batch.get_batch()
        if cp_batch.get_packed_seq_params() is not None or batch.get("cu_seqlens") is not None:
            raise ValueError(
                "loop_schedule='rsbf' does not support packed (THD) input; it runs SBHD rows"
            )
        microbatch = LoopMicrobatch(
            tokens=batch.get("tokens"),
            position_ids=batch.get("position_ids"),
            labels=batch.get("labels"),
            loss_mask=batch.get("loss_mask"),
            attention_mask=batch.get("attention_mask"),
            padding_mask=batch.get("padding_mask"),
            # No loop_losses / loop_metrics: the schedule reports per-sample records.
            loss_func=partial(loss_func, model=model, validate=False),
            # The keys loss_func(validate=False) reports without cached logits / ModelOpt
            # (both rejected above): a sample's loss record is packed by them across EUs.
            report_keys=("lm loss",),
        )
    timers('batch-generator').stop()
    return microbatch


# The loop RSBF schedule's hooks (precedent: train_valid_test_datasets_provider.is_distributed):
# the batch without the model call, and the once-per-step loss validation.
setattr(forward_step, RSBF_BATCH_FUNC_ATTR, loop_rsbf_batch)
setattr(forward_step, RSBF_LOSS_VALIDATOR_ATTR, validate_loss)


def _check_sbhd_packing_model_config(args: Any) -> None:
    """Backstop of the argument-time packing checks on the built model config (its resolved
    attention variant, loop architecture, DSA kernel backend, recomputation and MTP depth):
    with SBHD document packing no indexer loss may see the row-tail padding (a plain DSA
    indexer loss, a loop-less DSv4 one outside the HybridStack row mask (full recompute, MTP,
    CUDA graphs), or one on the fused kernels, which have no row mask)."""
    if not getattr(args, "sbhd_document_packing", False):
        return
    config = get_run_config().model.transformer
    check_sbhd_packing_indexer_loss(
        config.experimental_attention_variant,
        config.dsa_indexer_loss_coeff,
        config.loop_architecture,
        config.dsa_kernel_backend,
        recompute_granularity=config.recompute_granularity,
        mtp_num_layers=config.mtp_num_layers,
        cuda_graph_impl=getattr(config, "cuda_graph_impl", None),
    )


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build the train, validation and test datasets from the run config's ``cfg.data``.

    The provider body is ``megatron.training.datasets.providers.build_gpt_datasets``, shared with
    ``pretrain_gpt.py`` and ``pretrain_hybrid_flex.py``, called with the shared rank
    predicate.
    """
    return build_gpt_datasets(
        train_val_test_num_samples,
        vp_stage,
        built_on_rank=is_dataset_built_on_rank,
        validate_sbhd_packing=_check_sbhd_packing_model_config,
    )


if __name__ == "__main__":
    # Timestamp right after entering __main__ block (after all imports/library setup)
    _MAIN_ENTRY_TIME = time.time()

    print_rank_0(f'> PyTorch version ................ {get_torch_version()}')
    print_rank_0(f'> Megatron-Core version .......... {mcore_version}')
    print_rank_0(f'> Transformer Engine version ... {get_te_version()}')

    # Optional: the sbatch launch script's own timestamps, if it passed them
    # through env vars (see megatron.startup.launch_script_setup/.container_load
    # in training.py). Not every entry point is launched this way, so both are
    # None by default rather than required.
    def _env_float(name):
        val = os.environ.get(name, '').strip()
        try:
            return float(val) if val else None
        except ValueError:
            return None

    _LAUNCH_SCRIPT_START_TIME = _env_float('LENS_LAUNCH_SCRIPT_START_TIME')
    _LAUNCH_SCRIPT_PRESRUN_TIME = _env_float('LENS_LAUNCH_SCRIPT_PRESRUN_TIME')

    # Under NVRx/ft_launcher the batch script's launch_script_start is captured ONCE, outside the
    # single srun, and is STALE for every restart -- re-using it backdates a restart's startup all the
    # way to t0 (a promoted spare then shows a fake ~580s "startup" spanning its standby wait). The
    # ft_launcher agent hands each worker cohort a FRESH in-srun launch stamp via NVRX_LAUNCH_TIME.
    #
    # The agent sets NVRX_LAUNCH_TIME on EVERY cohort, cycle 0 included, so this override must be
    # RESTART-ONLY (audit section K): on cycle 0 the sbatch stamp is the correct, non-stale anchor,
    # and it is also where the agent starts nvrx.cold_start. Overriding it there made pre_startup end
    # at worker-spawn instead of at the launch script's first line, so pre_startup OVERLAPPED
    # cold_start by the whole cold-start window (~16.7s in smoke 2938524) instead of tiling with it.
    # On cycles >= 1 the override is right and stays: the restart's launch anchor is this cohort's
    # spawn instant, not t0.
    #
    # presrun is an outside-srun/one-shot concept and never applies under NVRx, on ANY cycle: the
    # launch_script_start -> python window is owned by the agent's own spans (nvrx.cold_start on
    # cycle 0, the restart-cycle tree afterwards). Dropping presrun on every NVRx cohort is what
    # suppresses megatron.startup.launch_script / .container_load in training.py (both are
    # None-guarded), so we never double-count that window. Non-NVRx runs have no NVRX_LAUNCH_TIME
    # and behave exactly as before.
    _NVRX_LAUNCH_TIME = _env_float('NVRX_LAUNCH_TIME')
    _NVRX_CYCLE = os.environ.get('NVRX_CYCLE', '').strip()
    # A restart cohort: NVRX_CYCLE > 0. NVRX_CYCLE_START_TIME is only ever stamped on cycles >= 1,
    # so its mere presence is a compatible fallback signal for an agent that predates NVRX_CYCLE.
    _NVRX_CYCLE_START = _env_float('NVRX_CYCLE_START_TIME')
    _IS_NVRX_RESTART = (
        _NVRX_CYCLE not in ('', '0') and _NVRX_CYCLE.isdigit()
    ) or _NVRX_CYCLE_START is not None
    if _NVRX_LAUNCH_TIME is not None:
        _LAUNCH_SCRIPT_PRESRUN_TIME = None
        if _IS_NVRX_RESTART:
            _LAUNCH_SCRIPT_START_TIME = _NVRX_LAUNCH_TIME

    # SLURM_JOB_START_TIME is set by Slurm itself for the whole job (every
    # process in it, not just the launch script) -- Slurm's own record of when
    # the job was actually granted its allocation and started, which can be
    # earlier than LENS_LAUNCH_SCRIPT_START_TIME if there's prolog/scheduling
    # overhead before the launch script's first line even runs. Unlike the
    # LENS_LAUNCH_SCRIPT_* vars, this needs no cooperation from the launch
    # script -- it's just already there.
    _SLURM_JOB_START_TIME = _env_float('SLURM_JOB_START_TIME')
    # pre_startup (slurm_job_start_time -> launch_script_start) is the coarse in-process fallback for
    # the SLURM job-start -> launch-script gap (queue tail / prolog / node setup). Under NVRx the
    # ft_launcher AGENT owns this window: it emits pre_startup itself at cold start (once per node),
    # alongside nvrx.cold_start, so the whole pre-Python scheduling envelope has a single owner and
    # megatron never fights the agent over it. Megatron only emits pre_startup on the bare (no
    # ft_launcher) path. So drop the stamp on ANY NVRx cohort -- not just restarts -- which drops
    # megatron's span (training.py only emits pre_startup when slurm_job_start_time is present and
    # precedes launch_script_start). NVRX_LAUNCH_TIME is set on every ft_launcher cohort (cycle 0
    # included), so its presence is the "under NVRx" signal.
    if _NVRX_LAUNCH_TIME is not None:
        _SLURM_JOB_START_TIME = None
    # Register startup timestamps for timing report in pretrain()
    set_startup_timestamps(
        program_start=_PROGRAM_START_TIME,
        main_entry=_MAIN_ENTRY_TIME,
        launch_script_start=_LAUNCH_SCRIPT_START_TIME,
        launch_script_presrun=_LAUNCH_SCRIPT_PRESRUN_TIME,
        slurm_job_start_time=_SLURM_JOB_START_TIME,
    )

    # Temporary for transition to core datasets
    setattr(train_valid_test_datasets_provider, "is_distributed", True)

    # Optionally enable inprocess restart on pretrain
    pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    args = parse_and_validate_args(
        extra_args_provider=add_modelopt_args if has_nvidia_modelopt else None,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
    )
    if has_nvidia_modelopt:
        maybe_enable_modelopt(args)
    if has_nvidia_modelopt and getattr(args, "modelopt_enabled", False):
        model_cfg = hybrid_config_from_args(
            args, model_config_cls=ModelOptHybridModelConfig, vocab_size_from_tokenizer=True
        )
    else:
        model_cfg = hybrid_config_from_args(args, vocab_size_from_tokenizer=True)
    full_config = pretrain_cfg_container_from_args(
        args, model_cfg, data_cfg=gpt_data_config_from_args(args)
    )
    set_run_config(full_config)
    get_embedding_ranks = None
    if uses_split_mtp_heads(full_config.model.transformer):
        # Include the embedding and recurrent MTP stages. Include the output
        # stage only when its projection shares the input embedding weight.
        from pretrain_gpt import get_embedding_ranks

    pretrain(
        full_config,
        train_valid_test_datasets_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        store=store,
        get_embedding_ranks=get_embedding_ranks,
    )
    transformer = full_config.model.transformer
    if torch.distributed.is_initialized() and (
        transformer.cuda_graph_impl == "full_iteration" or transformer.glm54_release_gate
    ):
        if transformer.glm54_release_gate:
            torch.cuda.synchronize()
            torch.distributed.barrier()
        if transformer.moe_megakernel_backend == "te":
            from megatron.core.transformer.moe.megakernel.te_fused_moe_op.backend import (
                finalize_epco,
            )

            finalize_epco()
        # pretrain has released the captured graphs on every rank. Close the
        # remaining NCCL groups in PyTorch's collective order while all ranks
        # are alive, before the interpreter starts destroying their references.
        torch.distributed.destroy_process_group()
