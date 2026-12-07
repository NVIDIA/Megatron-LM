# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Convert the full HF VLM into a weights-only Megatron FSDP v2 release checkpoint."""

from functools import partial
from pathlib import Path

import torch

from megatron.training.checkpointing import save_checkpoint
from megatron.training.initialize import initialize_megatron

from .train import build_run, require_cuda_or_help


def _verify_source(bridge, ep_group, models):
    # Bridge already rejects missing destination mappings, missing source
    # tensors and shape mismatches. Check the opposite direction too.
    tasks = bridge.get_conversion_tasks(models)
    required = {name for task in tasks for name in task.required_hf_param_names}
    owners = [None] * ep_group.size()
    torch.distributed.all_gather_object(owners, required, group=ep_group)
    used = set().union(*owners)
    source = set(bridge.hf_pretrained.state.source.get_all_keys())
    auxiliary = {name for name in source if name.startswith("mtp.")}
    extra = source - used - auxiliary
    if extra:
        raise ValueError(f"Unmapped release weights ({len(extra)}): {sorted(extra)[:10]}")
    if torch.distributed.get_rank() == 0:
        print(
            f"HF release import covers {len(used)} tensors and excludes {len(auxiliary)} auxiliary MTP tensors"
        )
    return models


def main():
    require_cuda_or_help(prepare=True)
    bridge, cfg, args = build_run(prepare=True)
    if not args.save:
        raise ValueError("Provide --save for the new release checkpoint")
    output = Path(args.save)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty release checkpoint directory: {output}")
    # HF conversion copies mapped parameters and persistent buffers before
    # wrapping. Use real storage and EP-local expert/PLE ownership in this pass.
    # Training starts from the distributed checkpoint with meta initialization.
    cfg.model.init_model_with_meta_device = False
    cfg.model.use_cpu_initialization = False
    cfg.checkpoint.save_rng = cfg.checkpoint.save_optim = cfg.checkpoint.async_save = False
    groups = initialize_megatron(
        training=True, build_tokenizer=False, skip_dependency_compilation=True
    )
    audit = partial(_verify_source, bridge, groups.ep)
    cfg.model.pre_wrap_hooks.append(audit)
    try:
        models = bridge.get_model(
            cfg.model,
            pg_collection=groups,
            wrap_with_ddp=True,
            use_megatron_fsdp=True,
            ddp_config=cfg.ddp,
        )
    finally:
        cfg.model.pre_wrap_hooks.remove(audit)
    save_checkpoint(
        0,
        models,
        optimizer=None,
        opt_param_scheduler=None,
        num_floating_point_operations_so_far=0,
        release=True,
        tp_group=groups.tp,
        pp_group=groups.pp,
        dp_cp_group=groups.dp_cp,
        dp_group=groups.dp,
        expt_dp_group=groups.expt_dp,
        cp_group=groups.cp,
    )
    torch.distributed.barrier()


if __name__ == "__main__":
    main()
