# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import copy
import inspect
import os
from contextlib import nullcontext
from functools import partial

import torch

from gpt_builders import gpt_builder
from hybrid_builders import hybrid_builder
from megatron.core.enums import ModelType
from megatron.core.models.gpt import GPTModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.parallel_state import is_pipeline_last_stage
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.utils import StragglerDetector
from megatron.rl.callbacks import RLCheckpointCallback, RLLoggingCallback
from megatron.rl.config import (
    add_rl_args,
    finalize_rl_run,
    get_rl_run_config,
    rollout_inference_container_from_args,
    set_rl_run_config,
)
from megatron.rl.rl_utils import (
    calculate_grpo_loss,
    evaluate_rollouts,
    get_logprobs,
    get_rl_runtime_state,
    load_packed_data_by_index,
    next_rollout_iterator,
    rl_inference_interface_shutdown,
)
from megatron.rl.sequence_packing_utils import get_default_packed_seq_params
from megatron.rl.training_setup import RLSetupCallback
from megatron.training import get_args, get_timers, pretrain, print_rank_0
from megatron.training.argument_utils import (
    _default_config_from_args,
    gpt_config_from_args,
    hybrid_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import core_transformer_config_from_args, parse_and_validate_args
from megatron.training.config import PosttrainConfigContainer, RLConfig, RunConfigRecord
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.utils import is_hybrid_model
from model_provider import model_provider

stimer = StragglerDetector()

import logging

logging.basicConfig(level=logging.INFO, force=True)

def _transformer_config_from_args(args):
    """Build an RL run's transformer config from its arguments.

    RL configures local CUDA graphs for the inference engine and switches them off around the
    trainer's passes, so a full activation recomputation, which recomputes whole layers, never
    covers a captured graph. TransformerConfig holds one cuda_graph_impl for the whole run and
    refuses that pair. Here it is checked the way it runs: once as the trainer's passes see it
    (the recomputation, no graphs) and once as the engine sees it (the graphs, no recomputation).

    With --rl-training-cuda-graphs the graphs stay on in the trainer's passes: the pair is left
    to TransformerConfig, which refuses it (and to RLConfig.validate_run, which says why).
    """
    if (
        args.recompute_granularity != "full"
        or args.cuda_graph_impl != "local"
        or args.rl_training_cuda_graphs
    ):
        return core_transformer_config_from_args(args)

    # The trainer's passes. Built for TransformerConfig's checks of the recomputation only.
    trainer_args = copy.copy(args)
    trainer_args.cuda_graph_impl = "none"
    trainer_args.inference_cuda_graph_scope = None
    core_transformer_config_from_args(trainer_args)

    # The engine's passes. This is the run's config; the recomputation is set on it afterwards.
    recompute_granularity = args.recompute_granularity
    args.recompute_granularity = None
    try:
        config = core_transformer_config_from_args(args)
    finally:
        args.recompute_granularity = recompute_granularity
    config.recompute_granularity = recompute_granularity
    return config


def _model_config_from_args(args):
    """Build an RL run's model config from its arguments (see _transformer_config_from_args)."""
    if is_hybrid_model(args):
        return hybrid_config_from_args(
            args, config=_transformer_config_from_args(args), vocab_size_from_tokenizer=True
        )
    # A YAML run takes its transformer config from the YAML file, not from these arguments.
    config = _transformer_config_from_args(args) if args.yaml_cfg is None else None
    return gpt_config_from_args(args, config=config, vocab_size_from_tokenizer=True)


def _gpt_builder(args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None):
    build_model_context = nullcontext
    build_model_context_args = {}
    if args.fp8_param_gather:
        try:
            from transformer_engine.pytorch import fp8_model_init

            build_model_context = fp8_model_init
            build_model_context_args["enabled"] = True

            # Check if fp8_model_init supports preserve_high_precision_init_val
            if "preserve_high_precision_init_val" in inspect.signature(fp8_model_init).parameters:
                build_model_context_args["preserve_high_precision_init_val"] = True
        except:  # noqa E722
            raise RuntimeError(
                "--fp8-param-gather requires `fp8_model_init` from TransformerEngine, but not found."
            )

    with build_model_context(**build_model_context_args):
        return gpt_builder(
            args,
            pre_process,
            post_process,
            vp_stage=vp_stage,
            config=config,
            pg_collection=pg_collection,
        )


# define spiky loss as a variation of 20% or more
SPIKY_LOSS_PERC = 0.2


def loss_func(
    loss_mask: torch.Tensor,
    kl_term: torch.Tensor,
    ratios: torch.Tensor,
    entropy_term: torch.Tensor,
    truncated_from_above: torch.Tensor,
    truncated_from_below: torch.Tensor,
    num_sequences: int,
    output_tensor: torch.Tensor,
):
    """Loss function.

    Args:
        loss_mask (torch.Tensor): Used to mask out some portions of the loss
        kl_term (torch.Tensor): KL term of the loss. Used for logging.
        ratios (torch.Tensor): pi/pi_{old} ratios. Used for logging.
        entropy (torch.Tensor): Current policy entropy on the trajectories. Used for logging.
        truncated_from_above(torch.Tensor): A boolean mask that tells whether the ratios were truncated from above. Used for logging.
        truncated_from_below(torch.Tensor): A boolean mask that tells whether the ratios were truncated from below. Used for logging.
        num_sequences (int): Number of sequences in this microbatch; reported as `_samples_seen`.
        output_tensor (torch.Tensor): The tensor with the losses

    Returns:
        the loss scalar for this micro-batch
        the number of non-padded tokens in this microbatch
        a dict containing reporting metrics on the loss and number of tokens across
            the data parallel ranks, and the `_samples_seen` count
    """
    # Ensure tensors are on cuda and float
    losses = output_tensor.float()
    loss_mask = loss_mask.float()
    if not losses.is_cuda:
        losses = losses.cuda()
        loss_mask = loss_mask.cuda()

    losses_flat = losses.reshape(-1)
    loss_mask_flat = loss_mask.reshape(-1)

    total_tokens = loss_mask_flat.sum()
    # Avoid division by zero for empty bins
    if total_tokens == 0:
        total_tokens = torch.tensor(1.0, device=loss_mask_flat.device)
    loss = torch.cat([torch.sum(losses_flat * loss_mask_flat).view(1), total_tokens.view(1)])

    # Ensure all tensors are on the same device as losses
    device = losses.device
    kl_term_flat = kl_term.reshape(-1).to(device)
    ratios_flat = ratios.reshape(-1).to(device)
    entropy_term_flat = entropy_term.reshape(-1).to(device)
    truncated_from_above_flat = truncated_from_above.float().reshape(-1).to(device)
    truncated_from_below_flat = truncated_from_below.float().reshape(-1).to(device)

    masked_kl = torch.sum(loss_mask_flat * kl_term_flat)
    masked_ratios = torch.sum(loss_mask_flat * ratios_flat)
    masked_entropy = torch.sum(loss_mask_flat * entropy_term_flat)
    masked_truncated_from_above = torch.sum(loss_mask_flat * truncated_from_above_flat)
    masked_truncated_from_below = torch.sum(loss_mask_flat * truncated_from_below_flat)

    # Check individual rank losses are not NaN prior to DP all-reduce.
    rerun_state_machine = get_rerun_state_machine()
    cfg = get_run_config()
    if cfg.rerun_state_machine.check_for_nan_in_loss:
        rerun_state_machine.validate_result(
            result=loss[0],
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=True,
        )
    # Check for spiky loss
    if cfg.rerun_state_machine.check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss[0],
            rejection_func=partial(rerun_state_machine.is_spiky_loss, threshold=SPIKY_LOSS_PERC),
            message="Spiky loss",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=False,
        )

    reporting_kl = torch.cat([masked_kl.clone().detach().view(1), total_tokens.view(1)])
    reporting_ratios = torch.cat([masked_ratios.clone().detach().view(1), total_tokens.view(1)])
    reporting_entropy = torch.cat([masked_entropy.clone().detach().view(1), total_tokens.view(1)])
    reporting_truncated_from_above = torch.cat(
        [masked_truncated_from_above.clone().detach().view(1), total_tokens.view(1)]
    )
    reporting_truncated_from_below = torch.cat(
        [masked_truncated_from_below.clone().detach().view(1), total_tokens.view(1)]
    )

    # Create output dictionary
    output_dict = {
        'lm loss': loss.clone().detach(),
        'rl/kl_term': reporting_kl,
        'rl/pi_over_pi_old': reporting_ratios,
        'rl/entropy_term': reporting_entropy,
        'rl/truncated_from_above': reporting_truncated_from_above,
        'rl/truncated_from_below': reporting_truncated_from_below,
        '_samples_seen': torch.tensor(num_sequences, device=device),
    }

    return (loss[0].clone(), total_tokens.int(), output_dict)


def forward_step(data_iterator, model: GPTModel, loss_only: bool = False):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model (GPTModel): The GPT Model
    """
    runtime_state = get_rl_runtime_state()
    rl_cfg = get_rl_run_config().posttrain.rl
    timers = get_timers()

    timers('batch-generator', log_level=2).start()
    global stimer
    with stimer(bdata=True):
        batch_data = next(data_iterator)
    timers('batch-generator').stop()

    if rl_cfg.rl_use_sequence_packing:
        # Get bin index from data iterator
        bin_tensor = batch_data[0]

        (
            tokens,
            advantages,
            old_logprobs,
            loss_mask,
            position_ids,
            ref_logprobs,
            inference_logprobs,
            seq_starts,
            seq_lengths,
            seq_indices,
            packed_seq_params,
        ) = load_packed_data_by_index(bin_tensor.item(), runtime_state.packing_context, rl_cfg.rl_inference_logprobs_is_correction)

        num_sequences = len(seq_indices)
    else:
        # Extract unpacked data
        (
            tokens,
            advantages,
            loss_mask,
            position_ids,
            old_logprobs,
            ref_logprobs,
            inference_logprobs,
        ) = batch_data

        seq_starts = None
        seq_lengths = None
        packed_seq_params = None

        # Move to CUDA
        tokens = tokens.cuda()
        position_ids = position_ids.cuda()
        old_logprobs = old_logprobs.cuda()
        ref_logprobs = ref_logprobs.cuda()
        # advantages already on GPU from prepare_data_for_update
        loss_mask = loss_mask[:, 1:].contiguous().cuda()
        inference_logprobs = (
            inference_logprobs.cuda() if rl_cfg.rl_inference_logprobs_is_correction else None
        )

        num_sequences = tokens.shape[0]

    # Common logic for both paths
    model_to_use = model[0] if isinstance(model, list) else model

    if packed_seq_params is None:
        if rl_cfg.rl_use_sequence_packing:
            packed_seq_params = get_default_packed_seq_params(
                seq_length=tokens.shape[1],
                max_sequences_per_bin=rl_cfg.rl_sequence_packing_max_sequences_per_bin,
                device=tokens.device,
            )
        else:
            cu_seqlens = torch.tensor([0, tokens.shape[1]], dtype=torch.int32, device=tokens.device)
            # Make sure to omit `total_tokens` to prevent `seq_idx` from being auto-computed.
            # That would cause a sequence packing kernel to be incorrectly used.
            packed_seq_params = PackedSeqParams(
                qkv_format='thd',
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
                max_seqlen_q=tokens.shape[1],
                max_seqlen_kv=tokens.shape[1],
                pad_between_seqs=False,
            )

    # Clear RoPE cache to avoid inference tensor errors
    try:
        for module in model_to_use.modules():
            if hasattr(module, '_forward') and hasattr(module._forward, 'cache_clear'):
                module._forward.cache_clear()
            if hasattr(module, 'forward') and hasattr(module.forward, 'cache_clear'):
                module.forward.cache_clear()
    except:
        pass

    # Get current logprobs and calculate loss with straggler detection
    with stimer:
        logprobs_or_hidden_states = get_logprobs(
            model_to_use, tokens, position_ids, no_grad=False,
            packed_seq_params=packed_seq_params
        )

        if not is_pipeline_last_stage():
            output_tensor = logprobs_or_hidden_states
            kl_term, ratios, entropy_term, truncated_from_above, truncated_from_below = (
                None,
                None,
                None,
                None,
                None,
            )
        else:
            # Calculate loss using unified function
            current_logprobs = logprobs_or_hidden_states
            loss, kl_term, ratios, entropy_term, truncated_from_above, truncated_from_below = (
                calculate_grpo_loss(
                    current_logprobs=current_logprobs,
                    old_logprobs=old_logprobs,
                    ref_logprobs=ref_logprobs,
                    advantages=advantages,
                    clamp_eps_lower=rl_cfg.grpo_clamp_eps_lower,
                    clamp_eps_upper=rl_cfg.grpo_clamp_eps_upper,
                    kl_beta=rl_cfg.grpo_kl_beta,
                    entropy_weight=rl_cfg.grpo_entropy_term_weight,
                    inference_logprobs=inference_logprobs,
                    is_truncation_coef=rl_cfg.rl_importance_sampling_truncation_coef,
                    seq_starts=seq_starts,
                    seq_lengths=seq_lengths,
                )
            )
            output_tensor = loss

    # loss_mask will not be applied to 0th token as we do not have a logprob for it.
    return output_tensor, partial(
        loss_func,
        loss_mask,
        kl_term,
        ratios,
        entropy_term,
        truncated_from_above,
        truncated_from_below,
        num_sequences,
    )


def train_valid_test_datasets_provider(train_val_test_num_samples):
    """For GRPO, use lightweight minimal datasets instead of heavyweight mocks."""
    del train_val_test_num_samples
    args = get_args()

    class MinimalDataset:
        def __init__(self, size=1):
            self.size = size

        def __len__(self):
            return self.size

        def __getitem__(self, idx):
            # Return empty tensors with expected shapes but minimal memory footprint
            return {
                'text': torch.ones(1, dtype=torch.long),  # Just a single token
                'tokens': torch.ones(1, dtype=torch.long),
                'labels': torch.ones(1, dtype=torch.long),
                'position_ids': torch.zeros(1, dtype=torch.long),
                'attention_mask': torch.ones(1, dtype=torch.bool),
                'loss_mask': torch.ones(1, dtype=torch.float),
            }

    # Create minimal datasets instead of None
    train_ds = MinimalDataset(
        size=(
            (args.global_batch_size * args.train_iters) if args.train_iters else args.train_samples
        )
    )
    valid_ds = MinimalDataset(
        size=(args.eval_iters * args.global_batch_size)
        * (
            (
                args.train_iters
                if args.train_iters
                else (args.train_samples // args.global_batch_size)
            )
            // args.eval_interval
        )
    )
    test_ds = MinimalDataset()

    print_rank_0("> finished creating minimal datasets for RL")
    return train_ds, valid_ds, test_ds


if __name__ == "__main__":

    from megatron.inference.utils import add_inference_args

    # Temporary for transition to core datasets
    train_valid_test_datasets_provider.is_distributed = True

    def _model_builder(
        args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None
    ):
        if is_hybrid_model(args):
            return hybrid_builder(
                args,
                pre_process,
                post_process,
                vp_stage,
                config=config,
                pg_collection=pg_collection,
            )
        else:
            return _gpt_builder(
                args,
                pre_process,
                post_process,
                vp_stage,
                config=config,
                pg_collection=pg_collection,
            )

    def _add_rl_entry_args(parser):
        """RL entry point: the inference server flags plus the RL section."""
        return add_rl_args(add_inference_args(parser))

    args = parse_and_validate_args(
        extra_args_provider=_add_rl_entry_args,
        args_defaults={},
    )
    assert not args.reset_attention_mask, (
        "--reset-attention-mask is not supported in RL training: "
        "the forward pass masks via PackedSeqParams and never consumes a dense attention mask."
    )
    model_cfg = _model_config_from_args(args)
    full_config = pretrain_cfg_container_from_args(args, model_cfg)
    set_run_config(full_config)
    # The run's record: the pretrain container (the run config the loop reads), the rollout
    # engine's deployment and the RL section, under the record type every process writes.
    # finalize_rl_run validates the RL section against the run, finalizes the deployment and
    # applies the RL gradient-buffer layout to the run's DDP config before initialize_megatron
    # finalizes the pretrain container.
    record = RunConfigRecord(
        pretrain=full_config,
        inference=rollout_inference_container_from_args(args, full_config),
        posttrain=PosttrainConfigContainer(rl=_default_config_from_args(RLConfig, args)),
    )
    finalize_rl_run(record)
    set_rl_run_config(record)
    rl_cfg = record.posttrain.rl
    inference_container = record.inference
    assert rl_cfg.perform_rl_step, "train_rl.py requires --perform-rl-step."
    rl_model_provider = partial(model_provider, _model_builder)

    rl_setup = RLSetupCallback(
        inference_container,
        model_provider=rl_model_provider,
        model_type=ModelType.encoder_or_decoder,
    )

    def next_train_iterator(iteration, current_iterator):
        return next_rollout_iterator(
            iteration,
            current_iterator,
            model=rl_setup.model,
            inference_model=rl_setup.inference_model,
            optimizer=rl_setup.optimizer,
            ref_state_dict=rl_setup.ref_state_dict,
            rl_config=rl_cfg,
            train_config=full_config.train,
            inference_container=inference_container,
        )

    def run_eval(**kwargs):
        evaluate_rollouts(
            model=rl_setup.model,
            inference_model=rl_setup.inference_model,
            optimizer=rl_setup.optimizer,
            inference_container=inference_container,
            **kwargs,
        )

    try:
        pretrain(
            full_config,
            None,  # we don't need to build any datasets for RL training
            ModelType.encoder_or_decoder,
            forward_step,
            None,
            next_train_iterator=next_train_iterator,
            run_eval=run_eval,
            # --rl-rollout-only iterates the loop collecting rollouts without optimizer updates.
            run_train_loop_without_updates=rl_cfg.rl_rollout_only,
            suppress_microbatch_rampup_handling=True,
            callbacks=[
                rl_setup,
                RLLoggingCallback(
                    rl_cfg,
                    micro_batch_size=full_config.train.micro_batch_size,
                    global_batch_size=full_config.train.global_batch_size,
                    save_dir=full_config.checkpoint.save,
                ),
                RLCheckpointCallback(),
            ],
        )
    # RL owns the inference-interface shutdown.
    finally:
        rl_inference_interface_shutdown()
