# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Pretrain and SFT Mamba."""

import os
from functools import partial
from typing import Optional, Union

import torch

from megatron.core.enums import ModelType
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.num_microbatches_calculator import (
    get_current_global_batch_size,
    get_micro_batch_size,
)
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.process_groups_config import (
    ProcessGroupCollection,
    global_process_group_fallback,
    resolve_process_groups,
)
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.multi_token_prediction import (
    mtp_on_this_rank as mtp_on_this_rank_func,
)
from megatron.core.transformer.spec_utils import import_module
from megatron.core.utils import (
    StragglerDetector,
    flatten_batch_for_packed_sequences,
    get_attr_wrapped_model,
    get_batch_on_this_cp_rank,
    get_batch_on_this_tp_rank,
    get_pg_rank,
    get_pg_size,
    get_pg_src_rank,
)
from megatron.elastification.arguments import add_flextron_args
from megatron.training import (
    get_args,
    get_timers,
    get_train_state,
    inprocess_restart,
    pretrain,
    print_rank_0,
)
from megatron.training.argument_utils import (
    gpt_data_config_from_args,
    hybrid_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import core_transformer_config_from_args, parse_and_validate_args
from megatron.training.datasets.providers import build_gpt_datasets
from megatron.training.datasets.utils import get_dataset_input_length
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.models.base import compose_hooks
from megatron.training.utils import is_first_or_last_pipeline_stage

# modelopt distillation
try:
    import modelopt.torch.distill.plugins.megatron as _modelopt_megatron  # noqa: F401

    from megatron.elastification.loss_func import loss_func as loss_func_modelopt
    from megatron.post_training.arguments import add_modelopt_args
    from megatron.post_training.model_config import (
        apply_modelopt_model_config,
        distillation_config_from_args,
    )
    from megatron.post_training.model_hooks import distillation_hooks, modelopt_setup_hooks
    has_nvidia_modelopt = True
except ImportError:
    print_rank_0("ModelOpt is not installed. Please install it using `pip install nvidia-modelopt`")
    has_nvidia_modelopt = False
print_rank_0("has_nvidia_modelopt is {}".format(has_nvidia_modelopt))
import numpy as np

_global_choice_counter = 0
_logged_params_norm = False

stimer = StragglerDetector()

def count_parameters_in_layer(model, layer_name):
    num_params = 0
    for name, param in model.named_parameters():
        if layer_name in name:
            num_params += param.numel()
            print_rank_0(f" - {name}: {param.numel()}")
    return num_params


def _build_modelopt_stage(args, pre_process, post_process, vp_stage, pg_collection):
    """Build one model stage with the stock builder for the ModelOpt config, running its pre-wrap hooks."""
    run_config = get_run_config()
    model_config = apply_modelopt_model_config(hybrid_config_from_args(args), args)
    # This config is translated after tokenizer initialization bound the run's vocabulary.
    if model_config.vocab_size is None:
        model_config.vocab_size = run_config.tokenizer.padded_vocab_size
    if pg_collection is None:
        with global_process_group_fallback(
            "pretrain_hybrid_flex._build_modelopt_stage", deprecated_in="0.21", removed_in="0.23"
        ):
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    builder = model_config.get_builder_cls()(model_config)
    models = [builder.build_model(pg_collection, pre_process, post_process, vp_stage)]
    # Same order as setup_model_and_optimizer: ModelOpt setup, own hooks, KD conversion last.
    pre_wrap_hook = compose_hooks(
        [
            *modelopt_setup_hooks(model_config, run_config.checkpoint),
            *model_config.pre_wrap_hooks,
            *distillation_hooks(model_config, run_config.distillation),
        ]
    )
    return pre_wrap_hook(models)[0]


def model_provider(pre_process=True, post_process=True, vp_stage: Optional[int] = None, config = None, pg_collection = None) -> HybridModel:
    """Builds the model.

    Args:
        pre_process (bool, optional): Set to true if you need to compute embeddings. Defaults to True.
        post_process (bool, optional): Set to true if you need to want to compute output logits/loss. Defaults to True.
        pg_collection (ProcessGroupCollection, optional): Process groups the model is built on.
            None falls back to the global process groups with a deprecation warning.


    Returns:
        HybridModel: The returned model
    """
    if pg_collection is None:
        with global_process_group_fallback(
            "pretrain_hybrid_flex.model_provider", deprecated_in="0.21", removed_in="0.23"
        ):
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()

    args = get_args()
    cfg_container = get_run_config()
    if has_nvidia_modelopt:

        model = _build_modelopt_stage(args, pre_process, post_process, vp_stage, pg_collection)
        from megatron.elastification.flextron_utils import (
            inject_flextron_forward_logic,
            setup_flextron_model,
        )
        setup_flextron_model(model)
        inject_flextron_forward_logic(model)

        if args.freeze_model:
            for name, param in model.named_parameters(): 
                if 'gate' not in name:
                    param.requires_grad = False
                    
        if args.freeze_router:
            for name, param in model.named_parameters(): 
                if 'gate' in name:
                    param.requires_grad = False

        return model

    print_rank_0('building Mamba model ...')
    config = core_transformer_config_from_args(args, TransformerConfig)

    assert args.use_legacy_models == False, "Mamba only supported in Mcore!"

    if args.spec is not None:
        hybrid_stack_spec = import_module(args.spec)
    else:
        raise ValueError("You must provide a valid Mamba layer spec!")

    model = HybridModel(
        config=config,
        hybrid_stack_spec=hybrid_stack_spec,
        vocab_size=cfg_container.tokenizer.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        hybrid_layer_pattern=args.hybrid_layer_pattern,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        logit_dtype=getattr(args, 'logit_dtype', None),
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        rotary_base=args.rotary_base,
        vp_stage=vp_stage,
        pg_collection=pg_collection,
    )
    from megatron.elastification.flextron_utils import (
        inject_flextron_forward_logic,
        setup_flextron_model,
    )
    setup_flextron_model(model)
    inject_flextron_forward_logic(model)

    for l in range(model.decoder.num_layers_per_pipeline_rank):
        layer_params = count_parameters_in_layer(model, f'decoder.layers.{l}.')
        print_rank_0(f" == params layer {l}: {layer_params}")

    return model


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


def get_batch(data_iterator, vp_stage=None, pg_collection: Optional[ProcessGroupCollection] = None):
    """Generate a batch.

    Args:
        data_iterator: Iterator over this rank's micro-batches, or None on ranks that read
            no data.
        vp_stage: Virtual pipeline stage of the model chunk.
        pg_collection: Process groups of the model. The batch is read on the first rank of
            its tensor-parallel group, broadcast over that group and sharded over its
            context-parallel group, or over its ``dynamic_cp`` groups with dynamic context
            parallelism. None falls back to the global process groups with a deprecation
            warning.
    """

    cfg = get_run_config()
    # The model section's transformer config (the container builder derives one from the
    # arguments for this script) gives the parallel values; the sample predicates and the
    # attention-mask field come from the data section, the sample length from the container.
    config = cfg.model.transformer

    dynamic_cp = config.dynamic_context_parallel
    required_group_names = ["tp", "pp", "cp"]
    if dynamic_cp:
        required_group_names.append("dynamic_cp")
    pg_collection = resolve_process_groups(
        pg_collection,
        owner="pretrain_hybrid_flex.get_batch",
        required=required_group_names,
        deprecated_in="0.21",
        removed_in="0.23",
    )
    # A None group would make torch.distributed use the default (WORLD) group.
    for group_name in required_group_names:
        if vars(pg_collection)[group_name] is None:
            raise ValueError(f"get_batch requires pg_collection.{group_name}")
    tp_group = pg_collection.tp
    pp_group = pg_collection.pp

    cp_size = config.context_parallel_size
    tp_rank = get_pg_rank(tp_group)
    has_cu_seqlens = cfg.data.has_cu_seqlens()
    mtp_on_this_rank = mtp_on_this_rank_func(
        layout=config.pipeline_model_parallel_layout,
        mtp_num_layers=config.mtp_num_layers,
        ignore_virtual=False,
        vp_stage=vp_stage,
        pp_group=pp_group,
        vp_size=config.virtual_pipeline_model_parallel_size or 1,
    )
    is_first_or_last_stage = is_first_or_last_pipeline_stage(
        vp_stage, pp_group=pp_group, vp_size=config.virtual_pipeline_model_parallel_size
    )

    if not is_first_or_last_stage and not mtp_on_this_rank and not has_cu_seqlens:
        return None, None, None, None, None, None, None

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
        broadcast_src_rank=get_pg_src_rank(tp_group),
        broadcast_group=tp_group,
        has_cu_seqlens=has_cu_seqlens,
        dynamic_cp=dynamic_cp,
        create_attention_mask_in_dataloader=cfg.data.creates_attention_mask(),
        cp_size=cp_size,
        tp_rank=tp_rank,
        micro_batch_size=cfg.train.micro_batch_size,
        seq_length=get_dataset_input_length(cfg.data.dataset),
        mtp_on_this_rank=mtp_on_this_rank,
        pipeline_model_parallel_size=config.pipeline_model_parallel_size,
        is_pipeline_first_stage=is_pp_first_stage(pp_group),
        is_pipeline_last_stage=is_pp_last_stage(pp_group),
    )

    batch = flatten_batch_for_packed_sequences(batch)

    # Intermediate PP stage under SFT only needs THD metadata (matches the
    # pretrain_hybrid.py PP-SFT shortcut, collapsed to the flex 7-tuple shape).
    if not is_first_or_last_stage and not mtp_on_this_rank:
        assert has_cu_seqlens
        return None, None, None, None, None, batch['cu_seqlens'], batch['max_seqlen']

    batch = get_batch_on_this_cp_rank(
        batch,
        dynamic_cp=dynamic_cp,
        cp_group=pg_collection.cp,
        dynamic_cp_group_func=lambda group_size: pg_collection.dynamic_cp[group_size],
        use_per_sequence_balancing=cfg.data.use_per_sequence_balancing(),
    )

    cu_seqlens = batch.get('cu_seqlens')
    max_seqlen = batch.get('max_seqlen')
    if max_seqlen is not None:
        max_seqlen = int(max_seqlen.item())

    return (
        batch.get('tokens'),
        batch.get('labels'),
        batch.get('loss_mask'),
        batch.get('attention_mask'),
        batch.get('position_ids'),
        cu_seqlens,
        max_seqlen,
    )


def loss_func(loss_mask: torch.Tensor, output_tensor: torch.Tensor, model: Optional[HybridModel] = None, selected_budget=None):
    """Loss function.

    Args:
        loss_mask (torch.Tensor): Used to mask out some portions of the loss
        output_tensor (torch.Tensor): The tensor with the losses

    Returns:
        the loss scalar for this micro-batch
        the number of non-padded tokens in this microbatch
        a dict containing reporting metrics on the loss and number of tokens across
            the data parallel ranks
    """
    args = get_args()
    if has_nvidia_modelopt:
        return loss_func_modelopt(loss_mask, output_tensor, model=model, selected_budget=selected_budget)

    alpha = args.loss_alpha 

    (output_tensor, (param_loss, extra_reporting_dict)) = output_tensor
    
    if param_loss is not None:
        if param_loss > 0:
            param_loss_report = param_loss.detach().clone()
        else:
            param_loss_report = param_loss.detach().clone()
            param_loss = -args.router_beta * param_loss

    losses = output_tensor.view(-1).float()
    loss_mask = loss_mask.view(-1).float()
    loss = torch.sum(losses * loss_mask)

    # Check individual rank losses are not NaN prior to DP all-reduce.
    rerun_state_machine = get_rerun_state_machine()
    cfg = get_run_config()
    if cfg.rerun_state_machine.check_for_nan_in_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,        # forward pass calculations are deterministic
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,        # forward pass calculations are deterministic
            fatal=True,
        )
    # Check for spiky loss
    if cfg.rerun_state_machine.check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=cfg.rerun_state_machine.spiky_loss_factor,
                context="loss",
            ),
            message="Spiky loss",
            tolerance=0.0,        # forward pass calculations are deterministic
            fatal=False,
        )


    num_tokens = loss_mask.sum().clone().detach().to(torch.int)

    if param_loss is not None:
        param_loss *= num_tokens * alpha
        if param_loss < 0:
            param_loss = -args.router_beta * param_loss 

        param_loss_report = torch.cat([param_loss.clone().detach().view(1), num_tokens.view(1)])
        lm_loss_report = torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])
        loss += param_loss[0]
            
    # Protect against division by zero when all tokens are masked.
    num_tokens = torch.clamp(num_tokens, min=1)
    reporting_loss = torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])

    if param_loss is not None:
        return (loss, num_tokens, {'lm loss': lm_loss_report, 
                                   'param loss': param_loss_report,
                                   'total loss': reporting_loss})
    else:
        return (loss, num_tokens, {'lm loss': reporting_loss})


def get_grad_acc_based_random_choice(
    args, choices=None, prob=None, base_seed=42, training=True, pg_collection=None
):
    """Draw a random choice seeded by the training iteration and the micro-batch index in it.

    Args:
        args: Megatron arguments.
        choices: Values to choose from; None draws a uniform number in [0, 1).
        prob: Probabilities of ``choices``; None chooses uniformly.
        base_seed: Seed offset of the draws.
        training: Whether the draw is for a training step; evaluation after the last executed
            step uses the schedule of that step.
        pg_collection: Process groups of the model. The size of its ``dp_gtp_remat`` group,
            whose ranks train on distinct samples, sets the number of gradient-accumulation
            steps. None falls back to the global process groups with a deprecation warning.
    """

    pg_collection = resolve_process_groups(
        pg_collection,
        owner="pretrain_hybrid_flex.get_grad_acc_based_random_choice",
        required=("dp_gtp_remat",),
        deprecated_in="0.21",
        removed_in="0.23",
    )
    dp_size = get_pg_size(pg_collection.dp_gtp_remat)
    grad_accumulation_steps = get_current_global_batch_size() // (get_micro_batch_size() * dp_size)
    global _global_choice_counter

    # DP-specific seeding
    train_state = get_train_state()
    iteration = train_state.iteration
    # Match the router's schedule for evaluation after the last executed step.
    if not training and iteration > train_state.resume_iteration:
        iteration -= 1
    rng = np.random.RandomState(
        base_seed + _global_choice_counter + grad_accumulation_steps * iteration * 10
    )
    if choices is None:
        choice = rng.uniform(0, 1)
    else:
        if prob is None:
            choice = rng.choice(choices)
        else:
            choice = rng.choice(choices, p=prob)
    _global_choice_counter += 1
    _global_choice_counter %= grad_accumulation_steps
    return choice

def forward_step(data_iterator, model: HybridModel):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model (HybridModel): The GPT Model
    """
    args = get_args()
    timers = get_timers()

    # One-time per-component params-norm breakdown (mirrors calc_params_l2_norm).
    global _logged_params_norm
    if not _logged_params_norm:
        _logged_params_norm = True
        from collections import defaultdict
        groups = defaultdict(float)
        trainable_sq = frozen_sq = total_sq = 0.0
        for name, param in model.named_parameters():
            # Use fp32 main_param when distributed optimizer is active (matches WandB metric).
            # Note: main_param can be None for some params under DistOpt; getattr's default
            # only applies when the attr is missing, so handle the None case explicitly.
            main = getattr(param, 'main_param', None)
            p = (main if main is not None else param.detach()).float()
            norm_sq = p.norm(2).item() ** 2
            # Strip DDP 'module.' wrappers to get the logical top-level name.
            clean = name
            while clean.startswith('module.'):
                clean = clean[len('module.'):]
            top = clean.split('.')[0]
            groups[top] += norm_sq
            total_sq += norm_sq
            if param.requires_grad:
                trainable_sq += norm_sq
            else:
                frozen_sq += norm_sq
        print_rank_0(
            f"[PARAMS_NORM] total={total_sq**0.5:.2f}  "
            f"trainable={trainable_sq**0.5:.2f}  frozen={frozen_sq**0.5:.2f}"
        )
        for grp, sq in sorted(groups.items()):
            print_rank_0(f"[PARAMS_NORM]   {grp}: {sq**0.5:.2f}")

    # The batch and the budget schedule use the process groups the model was built on.
    pg_collection = get_attr_wrapped_model(model, "pg_collection")

    # Get the batch.
    timers('batch-generator', log_level=2).start()
    global stimer
    with stimer(bdata=True):
        tokens, labels, loss_mask, attention_mask, position_ids, cu_seqlens, max_seqlen = get_batch(
            data_iterator, pg_collection=pg_collection
        )
    timers('batch-generator').stop()

    if (
        get_grad_acc_based_random_choice(
            args=args, training=model.training, pg_collection=pg_collection
        )
        < args.original_model_sample_prob
    ):
        # Funnel "full-model sample" through the regular router-driven path
        # with budget=1.0. flextron_forward unconditionally reads
        # flextron_kwargs['budget'], so an empty dict would KeyError here.
        flextron_kwargs = {'budget': 1.0}
        selected_budget = 1.0
    else:
        if args.budget_probs is None:
            budget_probs = [1.0 for _ in args.budget_list]
        else:
            budget_probs = args.budget_probs
            
        assert len(args.budget_list) == len(budget_probs), "budget_list and budget_probs must have the same length"
        budget_probs = [float(p) for p in budget_probs]
        budget_probs = [p / sum(budget_probs) for p in budget_probs]
        selected_budget = get_grad_acc_based_random_choice(
            args=args,
            choices=args.budget_list,
            prob=budget_probs,
            training=model.training,
            pg_collection=pg_collection,
        )
        flextron_kwargs = {'budget': selected_budget}

    with stimer:
        output_tensor = model(tokens, position_ids, attention_mask,
                              labels=labels, **flextron_kwargs)

    # [ModelOpt]: model is needed to access ModelOpt distillation losses
    return output_tensor, partial(loss_func, loss_mask, model=model, selected_budget=selected_budget)


def is_dataset_built_on_rank(vp_stage=None, is_packed_sequence=False, pg_collection=None):
    """Whether the dataset should be built on the current rank.

    Args:
        vp_stage: Virtual pipeline stage of the model chunk. None checks only the pipeline stage
            of the rank.
        is_packed_sequence: Part of the shared provider's call shape, ignored here: this script
            builds packed datasets on the same ranks as plain ones, as before.
        pg_collection: Process groups of the run. The datasets are built on the first rank of
            its tensor-parallel group in the first and last stages of its pipeline-parallel
            group. None falls back to the global process groups with a deprecation warning.
    """
    pg_collection = resolve_process_groups(
        pg_collection,
        owner="pretrain_hybrid_flex.is_dataset_built_on_rank",
        required=("tp", "pp"),
        deprecated_in="0.21",
        removed_in="0.23",
    )
    # A None tensor-parallel group would build the datasets on every rank, and without a
    # pipeline group is_first_or_last_pipeline_stage reads the global pipeline stage.
    for group_name in ("tp", "pp"):
        if vars(pg_collection)[group_name] is None:
            raise ValueError(f"is_dataset_built_on_rank requires pg_collection.{group_name}")
    return (
        is_first_or_last_pipeline_stage(
            vp_stage,
            pp_group=pg_collection.pp,
            vp_size=get_args().virtual_pipeline_model_parallel_size,
        )
        and get_pg_rank(pg_collection.tp) == 0
    )


def flex_data_config_from_args(args):
    """``cfg.data`` for this entry point: the shared factory, less the varlen family.

    ``get_batch`` keys the packed-sequence metadata on ``--sft`` and the rank predicate above builds
    on the first and last stages only, so a varlen dataset cannot be consumed here; the request is
    an error instead of a silent plain-GPT run (``pretrain_hybrid.py`` supports it)."""
    if getattr(args, "use_varlen_dataset", False):
        raise ValueError(
            "pretrain_hybrid_flex.py does not support --use-varlen-dataset (its batch path has no "
            "varlen packing support); use pretrain_hybrid.py for varlen data."
        )
    return gpt_data_config_from_args(args)


def train_valid_test_datasets_provider(
    train_val_test_num_samples, vp_stage=None, pg_collection=None
):
    """Build the train, validation and test datasets from the run config's ``cfg.data``.

    The provider body is ``megatron.training.datasets.providers.build_gpt_datasets``, shared with
    ``pretrain_gpt.py`` and ``pretrain_hybrid.py``; this script passes its own rank predicate.

    Args:
        train_val_test_num_samples: The number of samples in the train, validation and test
            splits.
        vp_stage: Virtual pipeline stage of the model chunk the datasets are built for.
        pg_collection: Process groups of the run, which decide the ranks that build the
            datasets (see ``is_dataset_built_on_rank``). None falls back to the global process
            groups with a deprecation warning.
    """
    built_on_rank = is_dataset_built_on_rank
    if pg_collection is not None:
        built_on_rank = partial(is_dataset_built_on_rank, pg_collection=pg_collection)
    return build_gpt_datasets(train_val_test_num_samples, vp_stage, built_on_rank=built_on_rank)


def mamba_flex_extra_args_provider(parser):
    """Add Flextron CLI if not already registered by ``add_megatron_arguments``, then ModelOpt."""
    if not any(getattr(action, "dest", None) == "flextron" for action in parser._actions):
        parser = add_flextron_args(parser)
    if has_nvidia_modelopt:
        parser = add_modelopt_args(parser)
    return parser


if __name__ == "__main__":

    # Temporary for transition to core datasets
    train_valid_test_datasets_provider.is_distributed = True

    # Optionally enable inprocess restart on pretrain
    pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    # Restore router LR multiplier (Bug 4 fix): monkey-patch get_megatron_optimizer_config
    # to inject a per-parameter LR override for router params via config_overrides.
    # Main branch removed the scale_lr_cond parameter from pretrain(); this achieves the same.
    import megatron.training.training as _mtt
    from megatron.core.optimizer.optimizer_config import ParamKey, ParamWithNamePredicate
    from megatron.core.optimizer_param_scheduler import ParamGroupOverride

    _orig_get_opt_cfg_overrides = _mtt.get_standard_config_overrides

    def _patched_get_opt_cfg_overrides(config):
        config_overrides = _orig_get_opt_cfg_overrides(config)
        args = _mtt.get_args()
        cfg = _mtt.get_run_config()

        lr_mult = getattr(args, 'lr_mult_router', 1.0)
        if lr_mult != 1.0:
            router_key = ParamKey(
                with_name_predicate=ParamWithNamePredicate(
                    name="router_pp",
                    fn=lambda p, name: 'router_pp' in name,
                )
            )
            router_override = ParamGroupOverride(
                max_lr=cfg.optimizer.lr * lr_mult,
                min_lr=cfg.optimizer.min_lr * lr_mult,
            )
            config_overrides = {**(config_overrides or {}), router_key: router_override}
        return config_overrides

    _mtt.get_standard_config_overrides = _patched_get_opt_cfg_overrides

    # `pretrain()` no longer accepts extra_args_provider / args_defaults; parse
    # args up-front instead (see pretrain_mamba.py for the same pattern).
    args = parse_and_validate_args(
        extra_args_provider=mamba_flex_extra_args_provider,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
    )

    full_config = pretrain_cfg_container_from_args(
        args, data_cfg=flex_data_config_from_args(args)
    )
    if has_nvidia_modelopt and getattr(args, "export_kd_teacher_load", None):
        full_config.distillation = distillation_config_from_args(
            args, apply_modelopt_model_config(hybrid_config_from_args(args), args)
        )
    set_run_config(full_config)
    pretrain(full_config,
             train_valid_test_datasets_provider,
             ModelType.encoder_or_decoder,
             forward_step,
             model_provider,
             store=store,
             )
