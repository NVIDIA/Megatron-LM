# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Finetune utilities."""

import sys
from functools import partial

import torch

from megatron.core import mpu
from megatron.core.enums import ModelType
from megatron.core.num_microbatches_calculator import get_num_microbatches, update_num_microbatches
from megatron.training import get_args, get_timers, get_train_state, print_rank_0
from megatron.training.checkpointing import load_checkpoint, save_checkpoint
from megatron.training.global_vars import get_run_config
from megatron.training.initialize import _registered_pg_collection
from megatron.training.training import (
    evaluate_and_print_results,
    setup_model_and_optimizer,
    train_step,
    training_log,
)
from megatron.training.utils import (
    average_losses_across_data_parallel_group,
    calc_params_l2_norm,
    check_adlr_autoresume_termination,
)


def process_batch(batch):
    """Process batch and produce inputs for the model."""
    args = get_args()

    tokens = batch['text'].long().cuda().contiguous()
    types = batch['types'].long().cuda().contiguous()
    labels = batch['label'].long().cuda().contiguous()
    attention_mask = batch['padding_mask'].float().cuda().contiguous()
    if args.fp16:
        attention_mask = attention_mask.half()

    return tokens, types, labels, attention_mask


def cross_entropy_loss_func(labels, output_tensor):
    logits = output_tensor

    # Cross-entropy loss.
    loss_func = torch.nn.CrossEntropyLoss()
    loss = loss_func(logits.contiguous().float(), labels)

    # Reduce loss for logging.
    averaged_loss = average_losses_across_data_parallel_group([loss])

    return loss, {'lm loss': averaged_loss[0]}


def _cross_entropy_forward_step(batch, model):
    """Simple forward step with cross-entropy loss."""
    timers = get_timers()

    # Get the batch.
    timers('batch-generator', log_level=2).start()
    try:
        batch_ = next(batch)
    except Exception:
        batch_ = batch
    tokens, types, labels, attention_mask = process_batch(batch_)
    timers('batch-generator').stop()

    # Forward model.
    output_tensor = model(tokens, attention_mask, tokentype_ids=types)

    return output_tensor, partial(cross_entropy_loss_func, labels)


def build_data_loader(dataset, micro_batch_size, num_workers, drop_last,
        task_collate_fn=None):
    """Data loader. Note that batch-size is the local (per GPU) batch-size."""

    # Sampler, over the data-parallel group of the grid that initialize_megatron() registered.
    # Collections that predate the GTP weight-remat fields carry only the replicate group.
    pg_collection = mpu.get_registered_process_groups()
    assert pg_collection is not None, 'the model-parallel grid is not initialized'
    data_parallel_group = pg_collection.dp_gtp_remat or pg_collection.dp
    world_size = data_parallel_group.size()
    rank = data_parallel_group.rank()
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset, num_replicas=world_size, rank=rank)

    # Data loader. Note that batch size is the per GPU batch size.
    data_loader = torch.utils.data.DataLoader(dataset,
                                              batch_size=micro_batch_size,
                                              sampler=sampler,
                                              shuffle=False,
                                              num_workers=num_workers,
                                              drop_last=drop_last,
                                              pin_memory=True,
                                              collate_fn=task_collate_fn)

    return data_loader


def _build_infinite_size_dataloader(dataloader):
    """Build a looped dataloader with infinite size."""

    iterator = dataloader.__iter__()
    while True:
        try:
            yield iterator.__next__()
        except StopIteration:
            iterator = dataloader.__iter__()


def _build_train_valid_dataloaders(train_dataset, valid_dataset, 
    task_collate_fn=None):
    """Traing and validation dataloaders."""
    args = get_args()

    print_rank_0('building train and validation dataloaders ...')
    # Training dataset.
    train_dataloader = build_data_loader(train_dataset, args.micro_batch_size,
                                         args.num_workers, not args.keep_last,
                                         task_collate_fn)
    # Set the training iterations.
    args.train_iters_per_epoch = len(train_dataloader)
    args.train_iters = args.epochs * args.train_iters_per_epoch
    # Validation dataset. For this dataset, we do not need to set up
    # shuffling so we can just use a simple infinite loop.
    valid_dataloader_ = build_data_loader(valid_dataset, args.eval_micro_batch_size,
                                          args.num_workers, not args.keep_last,
                                          task_collate_fn)
    valid_dataloader = _build_infinite_size_dataloader(valid_dataloader_)

    # Now that we've built the data loaders, set batch_size arguments
    # to the actual batch size the model will see for this dataset.
    # This is necessary so pipeline transfers know what size they are
    # and the LR schedule, which is based on samples seen, gets set
    # correctly.
    args.orig_micro_batch_size = args.micro_batch_size
    args.orig_global_batch_size = args.global_batch_size
    if hasattr(train_dataset, 'sample_multiplier'):
        # If our dataset as a sample_multiplier attribute that means
        # each "sample" from the dataset actually has multiple samples
        # that will collapse into the batch dimension (for example in
        # the RACE dataset that has several options), we need to
        # account for that when setting the micro batch size.
        args.micro_batch_size *= train_dataset.sample_multiplier
        args.global_batch_size *= train_dataset.sample_multiplier
        args.eval_micro_batch_size *= train_dataset.sample_multiplier
        args.eval_global_batch_size *= train_dataset.sample_multiplier

    return train_dataloader, valid_dataloader


def _train(model, optimizer, opt_param_scheduler, forward_step,
           train_dataloader, valid_dataloader, end_of_epoch_callback):
    """Train the model."""
    cfg = get_run_config()
    args = get_args()
    train_state = get_train_state()
    timers = get_timers()

    assert get_num_microbatches() == 1, "finetuning with gradient accumulation doesn't currently work"

    # Turn on training mode which enables dropout.
    for m in model:
        m.train()

    # Tracking loss.
    losses_dict_sum = {}

    # Starting epoch and iteration
    start_epoch = train_state.iteration // args.train_iters_per_epoch
    start_iteration = train_state.iteration % args.train_iters_per_epoch

    # Memory reporting flag.
    report_memory_flag = True

    # For each remaining epoch
    timers('interval-time', log_level=0).start(barrier=True)
    for epoch in range(start_epoch, args.epochs):
        print_rank_0('working on epoch {} ...'.format(epoch + 1))

        # Set the data loader epoch to shuffle the index iterator.
        train_dataloader.sampler.set_epoch(cfg.rng.seed + epoch)

        # For all the batches in the dataset.
        for iteration_, batch in enumerate(train_dataloader):

            # Ignore the iterations before starting value
            if iteration_ < start_iteration:
                continue
            # Set to zero so the next epoch does not skip any batches.
            start_iteration = 0

            # Train for one step.
            out = train_step(forward_step, batch, model, optimizer, opt_param_scheduler)

            losses_dict, skipped_iter, grad_norm, num_zeros_in_grad = out
            train_state.iteration += 1

            # Logging.
            params_norm = None
            if cfg.logger.log_params_norm:
                params_norm = calc_params_l2_norm(model)
            report_memory_flag = training_log(losses_dict, losses_dict_sum,
                                              optimizer.param_groups[0]['lr'],
                                              train_state.iteration,
                                              optimizer.get_loss_scale().item(),
                                              report_memory_flag, skipped_iter,
                                              grad_norm, params_norm, num_zeros_in_grad)

            # Autoresume
            if cfg.fault_tolerance.adlr_autoresume and \
               (train_state.iteration % cfg.fault_tolerance.adlr_autoresume_interval == 0):
                check_adlr_autoresume_termination(train_state.iteration, model,
                                                  optimizer, opt_param_scheduler)

            # Checkpointing
            saved_checkpoint = False
            if cfg.checkpoint.save and cfg.checkpoint.save_interval and \
               train_state.iteration % cfg.checkpoint.save_interval == 0:
                save_checkpoint(train_state.iteration, model, optimizer, opt_param_scheduler)
                saved_checkpoint = True

            # Evaluation
            if args.eval_interval and train_state.iteration % args.eval_interval == 0 \
                    and (args.start_eval_at_iter is None or train_state.iteration >= args.start_eval_at_iter):
                prefix = 'iteration {}'.format(train_state.iteration)
                evaluate_and_print_results(prefix, forward_step,
                                           valid_dataloader, model,
                                           train_state.iteration, None, False)

            # Exiting based on iterations
            if args.exit_interval and train_state.iteration % args.exit_interval == 0:
                if not saved_checkpoint:
                    save_checkpoint(train_state.iteration, model, optimizer, opt_param_scheduler)
                torch.distributed.barrier()
                print_rank_0('exiting program at iteration {}'.format(train_state.iteration))
                sys.exit()

        # Checkpointing at the end of each epoch.
        if cfg.checkpoint.save:
            save_checkpoint(train_state.iteration, model, optimizer, opt_param_scheduler)

        # Callback at the end of each epoch.
        if end_of_epoch_callback is not None:
            end_of_epoch_callback(model, epoch)


def finetune(train_valid_datasets_provider, model_provider,
             model_type=ModelType.encoder_or_decoder,
             forward_step=_cross_entropy_forward_step,
             end_of_epoch_callback_provider=None,
             task_collate_fn=None):
    """Main finetune function used across all tasks."""
    args = get_args()
    train_state = get_train_state()
    timers = get_timers()

    # Train and validation data loaders.
    timers('train/valid/test dataset/dataloder', log_level=0).start()
    if args.epochs > 0:
        train_dataset, valid_dataset = train_valid_datasets_provider()
        train_dataloader, valid_dataloader = _build_train_valid_dataloaders(
            train_dataset, valid_dataset, task_collate_fn)
    else:
        args.train_iters = 0
    timers('train/valid/test dataset/dataloder').stop()

    # Build calback function.
    timers('callback function', log_level=0).start()
    end_of_epoch_callback = None
    if end_of_epoch_callback_provider is not None:
        end_of_epoch_callback = end_of_epoch_callback_provider()
    timers('callback function').stop()

    # Build model, optimizer and learning rate scheduler on the grid that initialize_megatron()
    # registered, in the collection that pretrain() builds from it. finetune() takes no
    # collection, so a grid set up without registering one warns, as before, that
    # setup_model_and_optimizer() falls back to the global grid.
    timers('model and optimizer', log_level=0).start()
    pg_collection = _registered_pg_collection('setup_model_and_optimizer')
    if get_run_config().dist.create_separate_param_all_gather_groups:
        # Like pretrain(), take the separate all-gather groups from the registered
        # collection. Without one, pass none, so that setup_model_and_optimizer()
        # still raises that the all-gather groups are missing.
        registered = mpu.get_registered_process_groups()
        if registered is None:
            pg_collection = None
        else:
            pg_collection.dp_cp_ag = registered.dp_cp_ag
            pg_collection.expt_dp_ag = registered.expt_dp_ag
    model, optimizer, opt_param_scheduler = setup_model_and_optimizer(
        model_type, model_provider, pg_collection=pg_collection
    )
    timers('model and optimizer').stop()

    # If pretrained checkpoint is provided and we have not trained for
    # any iteration (i.e., iteration is zero), then load the pretrained
    # checkpoint.
    timers('pretrained checkpoint', log_level=0).start(barrier=True)
    checkpoint = get_run_config().checkpoint
    if train_state.iteration == 0 and checkpoint.pretrained_checkpoint is not None:
        # Weights from the pretrained checkpoint, without its RNG state, for this load only.
        _ = load_checkpoint(
            model,
            None,
            None,
            restore_training_state=True,
            load_dir=checkpoint.pretrained_checkpoint,
            load_rng=False,
        )
        update_num_microbatches(consumed_samples=train_state.consumed_train_samples, verbose=True)
        # This is critical when only model is loaded. We should make sure
        # main parameters are also updated.
        optimizer.reload_model_params()
    timers('pretrained checkpoint').stop()

    # Print setup timing.
    print_rank_0('done with setups ...')
    timers.log(['train/valid/test dataset/dataloder', 'callback function',
                'model and optimizer', 'pretrained checkpoint'], barrier=True)
    print_rank_0('training ...')

    # Finetune the model.
    if args.epochs > 0:
        _train(model, optimizer, opt_param_scheduler, forward_step,
               train_dataloader, valid_dataloader, end_of_epoch_callback)
    # Or just evaluate.
    else:
        if end_of_epoch_callback is not None:
            print_rank_0('evaluation only mode, setting epoch to -1')
            end_of_epoch_callback(model, epoch=-1, output_predictions=True)
    print_rank_0('done :-)')
