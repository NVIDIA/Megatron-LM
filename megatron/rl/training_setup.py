# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import copy
import logging
from typing import Any, Optional

from megatron.core import mpu
from megatron.core._rank_utils import safe_get_world_size
from megatron.core.distributed import TorchFullyShardedDataParallelConfig
from megatron.core.inference.shards import build_inference_pg_collection
from megatron.core.inference.shards_spec import spec_declares_disaggregation
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    get_num_microbatches,
    init_num_microbatches_calculator,
    update_num_microbatches,
)
from megatron.core.shared_prefix import check_shared_prefix_support
from megatron.core.ssm.gated_delta_product import GatedDeltaProductMixer
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.utils import get_model_config, log_single_rank
from megatron.rl.inference.disagg import build_disagg_inference_model
from megatron.rl.rl_utils import inference_model_alloc_context
from megatron.training.callbacks import Callback, CallbackContext
from megatron.training.checkpointing import load_checkpoint
from megatron.training.global_vars import get_args, get_run_config, get_train_state
from megatron.training.training import get_model
from megatron.training.utils import print_rank_0

try:
    from megatron.core.distributed import TorchFullyShardedDataParallel as torch_FSDP  # noqa: F401

    HAVE_FSDP2 = True
except ImportError:
    HAVE_FSDP2 = False

logger = logging.getLogger(__name__)


def build_rl_inference_model(
    rl_config: Any, args: Any, config: Any, model_provider: Any, model_type: Any
) -> Optional[list]:
    """Build a separate inference model with custom parallelism, if requested."""
    cfg_container = get_run_config()
    if not rl_config.uses_separate_inference_model(
        context_parallel_size=cfg_container.model.transformer.context_parallel_size,
        inference_shards=args.inference_shards,
    ):
        if rl_config.rl_offload_inference_model_weights:
            raise ValueError(
                "--rl-offload-inference-model-weights requires a separate inference model. "
                "This flag is only useful when doing refit since the weights are shared with "
                "the training model."
            )
        return None
    if spec_declares_disaggregation(args.inference_shards):
        # Disaggregated rollouts build this rank's prefill/decode model on
        # the shard process groups maintained by the per-pool refit path.
        return build_disagg_inference_model(
            args,
            model_type,
            config,
            cfg_container=cfg_container,
            model_alloc_ctx=inference_model_alloc_context(),
        )

    # RL inference doesn't support CP; when training uses CP>1, always build a
    # separate CP=1 inference model (CP ranks become extra DP replicas, dp*=cp).
    force_cp1_inference_model = cfg_container.model.transformer.context_parallel_size > 1
    print_rank_0(
        "Building separate RL inference model with custom parallelism: "
        f"TP={rl_config.rl_inference_tensor_model_parallel_size}, "
        f"PP={rl_config.rl_inference_pipeline_model_parallel_size}, "
        f"CP={1 if force_cp1_inference_model else None}, "
        f"EP={rl_config.rl_inference_expert_model_parallel_size}, "
        f"ExptTP={rl_config.rl_inference_expert_tensor_model_parallel_size}"
    )
    inference_pg_collection = build_inference_pg_collection(
        safe_get_world_size(),
        tp_size=rl_config.rl_inference_tensor_model_parallel_size,
        pp_size=rl_config.rl_inference_pipeline_model_parallel_size,
        cp_size=1 if force_cp1_inference_model else None,
        ep_size=rl_config.rl_inference_expert_model_parallel_size,
        expt_tp_size=rl_config.rl_inference_expert_tensor_model_parallel_size,
        use_tp_pp_dp_mapping=cfg_container.dist.use_tp_pp_dp_mapping,
    )

    # Build an isolated inference config so training config remains unchanged
    inference_config = copy.deepcopy(config)
    if rl_config.rl_inference_tensor_model_parallel_size is not None:
        inference_config.tensor_model_parallel_size = (
            rl_config.rl_inference_tensor_model_parallel_size
        )
    if rl_config.rl_inference_pipeline_model_parallel_size is not None:
        inference_config.pipeline_model_parallel_size = (
            rl_config.rl_inference_pipeline_model_parallel_size
        )
    if force_cp1_inference_model:
        inference_config.context_parallel_size = 1
    if rl_config.rl_inference_expert_model_parallel_size is not None:
        inference_config.expert_model_parallel_size = (
            rl_config.rl_inference_expert_model_parallel_size
        )
    if rl_config.rl_inference_expert_tensor_model_parallel_size is not None:
        inference_config.expert_tensor_parallel_size = (
            rl_config.rl_inference_expert_tensor_model_parallel_size
        )

    with inference_model_alloc_context():
        inference_model = get_model(
            model_provider,
            model_type,
            wrap_with_ddp=False,
            pg_collection=inference_pg_collection,
            config=inference_config,
        )
    inference_model[0].eval()
    return inference_model


def load_reference_state_dict(
    model: list, checkpointing_context: dict, args: Any, *, rollout_only: bool
) -> dict:
    """Load the pretrained checkpoint's weights as the RL reference state dict."""
    cfg = get_run_config()
    if rollout_only:
        print_rank_0("> RL rollout-only: using current weights as reference.")
        return {k: (v.cpu() if v is not None else v) for k, v in model[0].state_dict().items()}

    print_rank_0("> Loading pretrained checkpoint for reference weights in RL training...")
    skip_load_to_model_and_opt = (
        HAVE_FSDP2 and isinstance(cfg.ddp, TorchFullyShardedDataParallelConfig) and cfg.checkpoint.ckpt_format == "torch_dist"
    )
    # The reference weights come from --pretrained-checkpoint, weights-only: the load directory
    # is cleared so the pretrained fallback applies, for this load only (the run's checkpoint
    # policy and the arguments are not written).
    load_checkpoint(
        model,
        None,  # Don't load optimizer state
        None,  # Don't load scheduler state
        checkpointing_context=checkpointing_context,
        restore_training_state=True,
        skip_load_to_model_and_opt=skip_load_to_model_and_opt,
        load_dir=None,
        finetune=True,
        load_optim=False,
    )
    ref_state_dict = {
        k: (v.cpu() if v is not None else v) for k, v in model[0].state_dict().items()
    }

    # Reload RL training checkpoint weights with the run's policy, without the optimizer.
    print_rank_0("> Reloading RL training checkpoint...")
    load_checkpoint(
        model,
        None,
        None,
        checkpointing_context=checkpointing_context,
        restore_training_state=True,
        skip_load_to_model_and_opt=skip_load_to_model_and_opt,
        load_optim=False,
    )
    update_num_microbatches(consumed_samples=get_train_state().consumed_train_samples, verbose=True)
    return ref_state_dict


def reinitialize_grpo_microbatch_calculator(args: Any, data_parallel_size: int) -> None:
    """Reinitialize the microbatch calculator with the GRPO configuration."""
    cfg = get_run_config()
    # Rebuild the calculator on the loop's plain MPU data-parallel size;
    # startup initialized it with the batch-parallel degree (DP x gtp weight-remat sequence shards).
    print_rank_0("> Reinitializing microbatch calculator for GRPO training...")
    destroy_num_microbatches_calculator()
    init_num_microbatches_calculator(
        rank=args.rank,
        global_batch_size=cfg.train.global_batch_size,
        micro_batch_size=cfg.train.micro_batch_size,
        data_parallel_size=data_parallel_size,
        decrease_batch_size_if_needed=cfg.train.decrease_batch_size_if_needed,
        step_batch_size_schedule=cfg.train.step_batch_size_schedule,
        seq_length=cfg.model.transformer.max_seq_length_per_sample,
    )
    print_rank_0(f"> GRPO training: num_microbatches set to {get_num_microbatches()}")


def _global_aux_loss_coeff(config: Any) -> float:
    """The coefficient of global_aux_loss, or 0 when the router does not use it."""
    types, coeffs = config.moe_router_load_balancing_type, config.moe_aux_loss_coeff
    if isinstance(types, str):
        types, coeffs = [types], [coeffs]
    return next((coeff for name, coeff in zip(types, coeffs) if name == "global_aux_loss"), 0.0)


def check_share_prefixes_model(config: Any, model: Any) -> None:
    """At launch, refuse what bins with shared prefixes do not support: their first forward
    comes after the first rollouts. megatron/core checks the model chunks in ``model``. The
    entries below are what that check does not cover. One error gives every reason."""
    option = "--rl-sequence-packing-share-prefixes"
    # Chunks with the same settings give the same message.
    core_errors: dict[str, NotImplementedError] = {}
    for chunk in model:
        try:
            check_shared_prefix_support(chunk)
        except NotImplementedError as error:
            core_errors.setdefault(str(error), error)
    messages = [f"{option}: {message}." for message in core_errors]
    partial_moe_graphs = {CudaGraphModule.moe_router, CudaGraphModule.moe_preprocess}
    # The Mamba and gated delta product mixers refuse their cuDNN backends in the forward only.
    # cuDNN is the default gated delta product backend, also in the config of a model without
    # such a mixer.
    cudnn_gdp = config.gdp_backend != "fla" and any(
        isinstance(module, GatedDeltaProductMixer) for chunk in model for module in chunk.modules()
    )
    unsupported = [
        reason
        for hit, reason in (
            (config.mamba_kernel_backend == "cudnn", "the cuDNN Mamba backend"),
            (cudnn_gdp, "the cuDNN gated delta product backend"),
            # An MoE layer built with these graphs calls its router without packed_seq_params.
            (
                config.cuda_graph_impl == "local"
                and not partial_moe_graphs.isdisjoint(config.cuda_graph_modules),
                "CUDA graphs of the MoE router",
            ),
            # This loss reduces over the data-parallel ranks. A bin without the fields takes its
            # rows times the ranks as the token count, a bin with them the tokens of the ranks.
            (_global_aux_loss_coeff(config) > 0, "global_aux_loss"),
        )
        if hit
    ]
    if unsupported:
        messages.append(f"{option} does not support " + ", ".join(unsupported) + ".")
    if messages:
        raise ValueError(" ".join(messages)) from next(iter(core_errors.values()), None)


def describe_run_mode(rl_config: Any, *, skip_train: bool, optimizer_built: bool) -> str:
    """The start-up line naming an RL run's mode."""
    if skip_train:
        mode, logprob_passes = "eval-only (--skip-train)", False
    elif rl_config.rl_rollout_only:
        mode, logprob_passes = "rollout-only", not rl_config.rl_skip_trainer_logprobs
    else:
        mode, logprob_passes = "train", True
    return (
        f"RL run mode: {mode}; optimizer: {'built' if optimizer_built else 'not built'}; "
        f"trainer log-prob passes: {'run' if logprob_passes else 'not run'}."
    )


class RLSetupCallback(Callback):
    """Builds the RL loop's state at `on_data_init_start` and keeps it for the rollout hooks."""

    def __init__(self, rl_config: Any, *, model_provider: Any, model_type: Any) -> None:
        self._rl_config = rl_config
        self._model_provider = model_provider
        self._model_type = model_type
        self.model: Optional[list] = None
        self.optimizer: Any = None
        self.inference_model: Optional[list] = None
        self.ref_state_dict: Optional[dict] = None

    def on_data_init_start(self, context: CallbackContext) -> None:
        args = get_args()
        cfg = get_run_config()
        self.model = context.model
        self.optimizer = context.optimizer
        if self._rl_config.rl_sequence_packing_share_prefixes and not cfg.validation.skip_train:
            check_share_prefixes_model(get_model_config(self.model[0]), self.model)
        self.inference_model = build_rl_inference_model(
            self._rl_config,
            args,
            get_model_config(self.model[0]),
            self._model_provider,
            self._model_type,
        )
        if not cfg.validation.skip_train:
            # GRPO loop state; eval-only runs (--skip-train) evaluate the loaded weights directly.
            # Only the reference log-prob pass reads the reference weights.
            if not self._rl_config.rl_skip_trainer_logprobs:
                self.ref_state_dict = load_reference_state_dict(
                    self.model,
                    context.checkpointing_context,
                    args,
                    rollout_only=self._rl_config.rl_rollout_only,
                )
            # RL runs on the plain MPU groups: the loop's data-parallel size for them.
            reinitialize_grpo_microbatch_calculator(args, mpu.get_data_parallel_world_size())
        log_single_rank(
            logger,
            logging.INFO,
            describe_run_mode(
                self._rl_config,
                skip_train=cfg.validation.skip_train,
                optimizer_built=self.optimizer is not None,
            ),
            rank=0,
        )
