# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import argparse
import math
from dataclasses import dataclass, field
from typing import Literal

from megatron.core.inference.shards_spec import (
    parse_inference_shards_spec,
    spec_declares_disaggregation,
)

SubmissionGranularity = Literal["R", "G", "B"]
ConsumptionGranularity = Literal["G", "B"]

_BOOL_OPTIONAL = {"argparse_meta": {"action": argparse.BooleanOptionalAction}}


@dataclass(kw_only=True)
class RLConfig:
    """Configuration settings for the built-in RL training loop (GRPO)."""

    perform_rl_step: bool = False
    """Use the RL training step."""

    rl_rollout_only: bool = False
    """Iterate the RL loop collecting rollouts without optimizer updates. The optimizer and the
    trainer's log-prob passes stay unless rl_skip_optimizer or rl_skip_trainer_logprobs is set."""

    rl_skip_optimizer: bool = False
    """Do not build the optimizer or wrap the model in DDP. Requires rl_rollout_only."""

    rl_skip_trainer_logprobs: bool = False
    """Do not run the trainer's old-policy and reference log-prob passes over each collected
    batch, and keep no reference copy of the weights. Requires rl_rollout_only."""

    rl_prompts_per_eval: int = 32
    """Number of prompts to evaluate for each RL task. This evaluation can be very expensive when
    using environments that evaluate pass@k so we default to a lower number."""
    # TODO(rkirby): allow for "complete" evaluation when rl_prompts_per_eval is set to -1

    grpo_prompts_per_step: int = 32
    """Number of GRPO groups (G in the paper)."""

    grpo_group_size: int = 2
    """Number of samples per GRPO group."""

    rl_generation_lag: float | None = None
    """Number of trainer batches of rollout generation lag to allow. The number of in-flight trainer
    batches is this value plus one. May be fractional or negative; the minimum of -1 keeps a single
    unit of generation work in flight. If omitted, the lag is autotuned to the inference engine's
    request capacity when rl_partial_rollouts is set, and is 0 otherwise. Requires
    rl_partial_rollouts when greater than 0. Mutually exclusive with rl_max_inflight_requests; both
    are accepted only when they agree, which is the case when a normalized config is reloaded."""

    rl_max_inflight_requests: int | None = None
    """Maximum number of inference requests RL generation may keep in flight: equivalent to
    (rl_generation_lag + 1) training batches of grpo_prompts_per_step * grpo_group_size requests
    each. Requires rl_partial_rollouts when above one training batch; mutually exclusive with
    rl_generation_lag."""

    rl_submission_granularity: SubmissionGranularity = "B"
    """Granularity for submitting rollout generation work. R submits individual rollouts
    independently while still yielding complete rollout groups to training. G submits one rollout
    group at a time. B submits grpo_prompts_per_step rollout groups together."""

    rl_consumption_granularity: ConsumptionGranularity = "B"
    """Granularity for consuming generated rollout groups. G consumes groups as they complete.
    B consumes complete trainer batches in submission order. R is not supported."""

    rl_durable_rollout_bank: bool = False
    """Persist completed rollout groups to a durable, write-through ledger so they survive a SIGKILL
    (the SLURM time limit) and are restored at restart instead of regenerated. No-op when unset."""

    rl_rollout_bank_dir: str | None = None
    """Directory for the durable rollout bank (on Lustre). Defaults to <save>/rollout_bank so the
    bank stays coupled to the checkpoint."""

    rl_rollout_bank_max_bytes: int = 0
    """Soft cap (bytes) on the rollout bank size; 0 = unbounded. On exceed, a warning is logged.
    Compaction occurs at the next checkpoint regardless of the cap and never blocks generation."""

    grpo_iterations: int = 2
    """Number of iterations per GRPO implementation."""

    grpo_clamp_eps_lower: float = 0.01
    """Lower GRPO clipping bound. As in DAPO the lower and upper bounds may differ; set them equal
    for vanilla GRPO."""

    grpo_clamp_eps_upper: float = 0.01
    """Upper GRPO clipping bound. In the vanilla implementation, equals the lower one."""

    grpo_kl_beta: float = 0.001
    """KL term weight in the GRPO loss."""

    grpo_entropy_term_weight: float = 0.0
    """Entropy term weight in the GRPO loss."""

    grpo_filter_groups_with_same_reward: bool = False
    """Filter groups with same reward."""

    langrl_env_config: str | None = None
    """Path to YAML config file for RL environment configuration."""

    rl_default_temperature: float = 1.0
    """Default temperature for model inference."""

    rl_default_top_p: float = 0.0
    """Default top-p for model inference."""

    rl_default_top_k: int = -1
    """Default top-k for model inference."""

    rl_offload_optimizer_during_inference: bool = False
    """Offload optimizer state to CPU during inference/rollout to save GPU memory."""

    rl_partial_rollouts: bool = field(default=False, metadata=_BOOL_OPTIONAL)
    """Allow inference to continue generating rollouts while training updates the policy weights.
    This enables off-policy training where rollouts may be generated with a stale version of the
    policy. Use rl_generation_lag to control the degree of staleness."""

    rl_inference_logprobs_is_correction: bool = field(default=False, metadata=_BOOL_OPTIONAL)
    """If set, use inference logprobs in importance sampling correction of the loss."""

    rl_importance_sampling_truncation_coef: float | None = None
    """If rl_inference_logprobs_is_correction is on and this coefficient is set, apply truncation
    for the IS correction at GRPO loss."""

    rl_use_sequence_packing: bool = field(default=False, metadata=_BOOL_OPTIONAL)
    """Enable sequence packing."""

    rl_sequence_packing_max_sequences_per_bin: int = 50
    """Maximum number of sequences that can be packed into a single bin."""

    rl_sequence_packing_algo: Literal["fifo", "round-robin"] = "fifo"
    """Algorithm for distributing packed bins across ranks. fifo: first-in-first-out sequential
    distribution. round-robin: distribute bins cyclically across ranks for better load balancing."""

    rl_training_cuda_graphs: bool = field(default=False, metadata=_BOOL_OPTIONAL)
    """If set, do not toggle CUDA graphs on/off between inference and training phases."""

    rl_inference_tensor_model_parallel_size: int | None = None
    """Degree of tensor model parallelism for inference for RL."""

    rl_inference_pipeline_model_parallel_size: int | None = None
    """Degree of pipeline model parallelism for inference for RL."""

    rl_inference_expert_model_parallel_size: int | None = None
    """Degree of expert model parallelism for inference for RL."""

    rl_inference_expert_tensor_model_parallel_size: int | None = None
    """Degree of expert tensor model parallelism for inference for RL. For MoE models, this controls
    the TP size for expert layers specifically. Defaults to training expert_tensor_parallel_size if
    not specified."""

    rl_inference_model_unified_memory_level: Literal[0, 1] = 0
    """Allocate the separate RL inference model parameters from a unified virtual memory (UVM) CUDA
    mempool. Level 0 disables UVM (default). Level 1 enables UVM allocation so the inference model
    weights can be prefetched to CPU when idle while keeping CUDA-graph-safe device pointers."""

    rl_offload_inference_model_weights: bool = field(default=False, metadata=_BOOL_OPTIONAL)
    """When using a separate RL inference model, offload its weights to CPU when not doing rollout
    inference, and restore to GPU right before inference. Works with two backends: 1) UVM (when
    rl_inference_model_unified_memory_level=1), or 2) torch_memory_saver (when UVM is not enabled;
    requires torch_memory_saver to be installed)."""

    refit_method: Literal["nccl", "nccl_m2n", "gloo", "nvshmem", "nixl"] = "gloo"
    """Method to refit model weights. nccl: use NCCLCopyService; nccl_m2n: use the official NCCL M2N
    API from a non-RL launcher such as the ReFIT benchmark; gloo: use GlooCopyService over CPU;
    nvshmem: use NVSHMEMCopyService; nixl: use NixlCopyService."""

    refit_execution_batch_bytes: int | None = None
    """Optional soft per-rank byte limit for ReFIT execution staging. The default None preserves one
    model-wide generic submission and NCCL M2N's existing 256 MiB default."""

    rl_verify_model_weights_swap: bool = field(default=False, metadata=_BOOL_OPTIONAL)
    """If set, verify that the model weights were correctly transferred by comparing forward pass
    outputs on the first swap of model weights."""

    rl_skip_bos_token: bool = field(default=False, metadata=_BOOL_OPTIONAL)
    """Skip BOS token at the beginning of the sequences."""

    rl_profile: bool = False
    """Enable RL profiling to collect detailed timer data (JSONL + CSV)."""

    rl_profile_dir: str | None = None
    """Directory to write RL profiling data. Defaults to {save}/profiles."""

    rl_inference_parsers: list[str] = field(
        default_factory=list, metadata={"argparse_meta": {"nargs": "*"}}
    )
    """List of response parsers to enable for RL inference (e.g. deepseek-r1-reasoning
    qwen3-coder-tool). qwen3-coder-tool-combined additionally treats <tool_call> as the end of an
    unterminated reasoning block, like vLLM's combined qwen3 parser."""

    grpo_samples_per_iteration: int = field(init=False)
    """Derived: grpo_prompts_per_step * grpo_group_size, the samples generated per RL iteration."""

    def __post_init__(self):
        self.grpo_samples_per_iteration = self.grpo_prompts_per_step * self.grpo_group_size

        if self.refit_execution_batch_bytes is not None:
            assert self.refit_execution_batch_bytes > 0, (
                "--refit-execution-batch-bytes must be a positive integer"
            )

        # The remaining checks describe the RL loop and only apply when it runs.
        if not self.perform_rl_step:
            return

        assert self.refit_method != "nccl_m2n", "nccl_m2n is unsupported by the built-in RL loop"

        if self.rl_max_inflight_requests is not None:
            assert self.rl_max_inflight_requests >= 1, (
                f"--rl-max-inflight-requests ({self.rl_max_inflight_requests}) must be >= 1."
            )
            if self.rl_max_inflight_requests > self.grpo_samples_per_iteration:
                assert self.rl_partial_rollouts, (
                    "--rl-max-inflight-requests above one training batch "
                    f"({self.grpo_samples_per_iteration} requests) requires --rl-partial-rollouts."
                )
            # Total in-flight requests = (lag + 1) trainer batches of P * G requests each.
            derived_lag = self.rl_max_inflight_requests / self.grpo_samples_per_iteration - 1
            assert self.rl_generation_lag is None or self.rl_generation_lag == derived_lag, (
                "--rl-generation-lag and --rl-max-inflight-requests are mutually exclusive."
            )
            self.rl_generation_lag = derived_lag
        if self.rl_generation_lag is None:
            # With rl_partial_rollouts the lag is autotuned from engine capacity at inference
            # launch; otherwise generation is fully synchronous.
            if not self.rl_partial_rollouts:
                self.rl_generation_lag = 0.0
        else:
            assert self.rl_generation_lag >= -1, (
                f"--rl-generation-lag ({self.rl_generation_lag}) must be >= -1."
            )
            if self.rl_generation_lag > 0:
                assert self.rl_partial_rollouts, (
                    "--rl-generation-lag requires --rl-partial-rollouts."
                )

        assert self.rl_submission_granularity == "B" or self.rl_partial_rollouts, (
            f"--rl-submission-granularity {self.rl_submission_granularity} requires "
            "--rl-partial-rollouts."
        )
        assert self.rl_consumption_granularity != "R", (
            "--rl-consumption-granularity R is not currently supported."
        )
        assert not (
            self.rl_submission_granularity == "B" and self.rl_consumption_granularity == "G"
        ), "--rl-submission-granularity B with --rl-consumption-granularity G is not supported."

        if (
            self.rl_offload_inference_model_weights
            and self.rl_inference_model_unified_memory_level != 1
        ):
            # Not using UVM, so torch_memory_saver must provide the CPU backup.
            try:
                import torch_memory_saver  # noqa: F401
            except ImportError:
                raise AssertionError(
                    "To use --rl-offload-inference-model-weights without UVM "
                    "(--rl-inference-model-unified-memory-level=1), `torch_memory_saver` must be "
                    "installed. See https://github.com/fzyzcjy/torch_memory_saver."
                )

    @property
    def requires_grad_buffer_offload(self) -> bool:
        """Whether RL releases gradient storage between training and inference."""
        return (
            self.perform_rl_step
            and self.rl_offload_optimizer_during_inference
            and not self.rl_training_cuda_graphs
        )

    def uses_separate_inference_model(
        self, *, context_parallel_size: int, inference_shards: str | None
    ) -> bool:
        """Whether rollouts run on their own copy of the model: disaggregated shards, any
        --rl-inference-* parallelism override, or CP>1 (RL inference does not support CP)."""
        return (
            spec_declares_disaggregation(inference_shards)
            or self.rl_inference_tensor_model_parallel_size is not None
            or self.rl_inference_pipeline_model_parallel_size is not None
            or self.rl_inference_expert_model_parallel_size is not None
            or self.rl_inference_expert_tensor_model_parallel_size is not None
            or context_parallel_size > 1
        )

    def rollout_parallel_layouts(
        self,
        *,
        tensor_model_parallel_size: int,
        expert_model_parallel_size: int,
        expert_tensor_parallel_size: int,
        inference_shards: str | None,
        world_size: int,
    ) -> list[tuple[int, int, int]]:
        """(TP, EP, expert TP) of each model that runs rollouts: every disaggregated inference
        shard, else the separate inference model (its --rl-inference-* sizes, training's where
        unset) or the training model itself."""
        if spec_declares_disaggregation(inference_shards):
            return [
                (shard.tp, shard.ep, shard.expt_tp)
                for shard in parse_inference_shards_spec(inference_shards, world_size)
            ]

        def rollout_size(override: int | None, training_size: int) -> int:
            return training_size if override is None else override

        return [
            (
                rollout_size(
                    self.rl_inference_tensor_model_parallel_size, tensor_model_parallel_size
                ),
                rollout_size(
                    self.rl_inference_expert_model_parallel_size, expert_model_parallel_size
                ),
                rollout_size(
                    self.rl_inference_expert_tensor_model_parallel_size, expert_tensor_parallel_size
                ),
            )
        ]

    def batch_invariant_moe_combine_ep_size(
        self,
        *,
        batch_invariant_mode: bool,
        transformer_impl: str,
        num_moe_experts: int | None,
        tensor_model_parallel_size: int,
        expert_model_parallel_size: int,
        expert_tensor_parallel_size: int,
        batch_invariant_peer_tp_size: int | None,
        moe_ep_invariant_combine: bool,
        inference_shards: str | None,
        world_size: int,
    ) -> int | None:
        """Check that the rollouts can reproduce training's reductions under batch-invariant mode,
        and return the EP size of the MoE combine that training reproduces
        (TransformerConfig.batch_invariant_moe_combine_ep_size).

        Rollout models copy training's config, batch_invariant_peer_tp_size and
        moe_ep_invariant_combine included. Returns None outside batch-invariant RL with MoE, and
        with moe_ep_invariant_combine, whose combine does not depend on the EP size. Raises
        ValueError for a rollout layout whose reductions training cannot reproduce bit for bit:

        * A TP size whose row-parallel GEMMs split their reduction differently from training's:
          into TP partials, or with batch_invariant_peer_tp_size (TE and inference-optimized
          linears) into lcm(TP, peer TP) shards.
        * An expert-TP size other than training's: it sets how each expert's output projection
          splits its reduction, and neither option covers expert linears.
        * Without moe_ep_invariant_combine, inference-optimized MoE rollouts with expert TP > 1,
          whose combine adds the expert-TP partials and the EP partials in one rank-order sum,
          or at several EP sizes, since each rollout EP rank rounds the sum over its experts to
          one partial and training can reproduce one such partition.
        * With moe_ep_invariant_combine, a rollout EP size its combine tree does not support.

        TE and local rollout models combine with the same batch-invariant unpermute as
        training, on the partition this returns, so their EP sizes are free.
        """
        if not (self.perform_rl_step and batch_invariant_mode):
            return None
        layouts = self.rollout_parallel_layouts(
            tensor_model_parallel_size=tensor_model_parallel_size,
            expert_model_parallel_size=expert_model_parallel_size,
            expert_tensor_parallel_size=expert_tensor_parallel_size,
            inference_shards=inference_shards,
            world_size=world_size,
        )
        # TE and inference-optimized row-parallel linears reduce over
        # TransformerConfig.batch_invariant_tp_shards, lcm(TP, peer TP); local linears reduce one
        # partial per rank.
        peer_tp = batch_invariant_peer_tp_size if transformer_impl != "local" else None

        def tp_partition(tp: int) -> int:
            return tp if peer_tp is None else math.lcm(tp, peer_tp)

        rollout_tp = sorted({tp for tp, _, _ in layouts})
        if {tp_partition(tp) for tp in rollout_tp} != {tp_partition(tensor_model_parallel_size)}:
            common_tp = math.lcm(tensor_model_parallel_size, *rollout_tp)
            if transformer_impl == "local":
                remedy = (
                    "--batch-invariant-peer-tp-size needs --transformer-impl transformer_engine or "
                    "inference_optimized: local linears reduce one partial per rank."
                )
            else:
                remedy = (
                    f"Set --batch-invariant-peer-tp-size {common_tp}; rollout models copy it, so "
                    f"every model then reduces over {common_tp} shards."
                )
            peer_note = (
                f" with --batch-invariant-peer-tp-size {batch_invariant_peer_tp_size}"
                if batch_invariant_peer_tp_size is not None
                else ""
            )
            raise ValueError(
                "Batch-invariant RL requires rollouts whose row-parallel GEMMs split their "
                "reductions as training's do: at the training tensor-parallel size "
                f"({tensor_model_parallel_size}), or on the common partition that "
                "--batch-invariant-peer-tp-size gives every model. The rollout models use TP "
                f"{rollout_tp}{peer_note}, so they cannot reproduce training's log-probs bit for "
                f"bit. {remedy}"
            )
        if not num_moe_experts:
            return None
        rollout_expt_tp = sorted({expt_tp for _, _, expt_tp in layouts})
        if rollout_expt_tp != [expert_tensor_parallel_size]:
            raise ValueError(
                "Batch-invariant RL with MoE requires rollouts at the training expert "
                f"tensor-parallel size ({expert_tensor_parallel_size}; it defaults to the TP "
                f"size); the rollout models use {rollout_expt_tp}. It sets how each expert's "
                "output projection splits its reduction, which neither "
                "--batch-invariant-peer-tp-size (non-expert linears) nor "
                "--moe-ep-invariant-combine changes."
            )
        if moe_ep_invariant_combine:
            # The combine tree gives the same bits at every EP size it supports. TransformerConfig
            # checks training's EP; rollout models copy its config without that check.
            from megatron.core.transformer.moe.ep_invariant_combine import check_ep_size

            for ep in sorted({ep for _, ep, _ in layouts}):
                check_ep_size(num_moe_experts, ep)
            return None
        if transformer_impl != "inference_optimized":
            # Rollout models build their configs from training's, so they combine on this
            # partition too, whatever their own EP size.
            return expert_model_parallel_size
        if expert_tensor_parallel_size != 1:
            raise ValueError(
                "Batch-invariant RL with inference-optimized MoE requires "
                f"expert_tensor_parallel_size 1 (got {expert_tensor_parallel_size}; it defaults "
                "to the TP size) or --moe-ep-invariant-combine: the rollouts' default combine adds "
                "the expert-TP partials and the expert-parallel partials in one rank-order sum, "
                "which training's combine cannot reproduce. --moe-ep-invariant-combine sums over "
                "expert TP before its combine, as training does."
            )
        rollout_ep = sorted({ep for _, ep, _ in layouts})
        if len(rollout_ep) != 1:
            raise ValueError(
                "Batch-invariant RL with inference-optimized MoE requires one expert-parallel "
                "size across the rollout models, or --moe-ep-invariant-combine; they use "
                f"{rollout_ep}. Each rollout EP rank rounds the sum over its experts to one "
                "partial, and training's combine can reproduce only one such partition. "
                "--moe-ep-invariant-combine gives the same bits at every power-of-two EP size "
                "that divides the expert count."
            )
        return rollout_ep[0]

    def validate_run(
        self,
        *,
        cuda_graph_impl: str | None,
        recompute_granularity: str | None,
        micro_batch_size: int | None,
        global_batch_size: int | None,
        train_iters: int | None,
        train_samples: int | None,
        skip_train: bool,
        load_optim: bool,
        save_interval: int | None,
        exit_interval: int | None,
        separate_inference_model: bool | None,
    ) -> None:
        """Check this section against the rest of the run it belongs to."""
        if not self.perform_rl_step:
            return

        # Training CGs only make sense if we build any CGs.
        if cuda_graph_impl == "none" and self.rl_training_cuda_graphs:
            raise ValueError("--rl-training-cuda-graphs is set but no CUDA graphs are being built.")

        # A full activation recomputation recomputes whole layers, and a recomputed module may
        # not cover a captured graph. RL admits it beside per-layer graphs only because it
        # switches them off around the trainer's passes.
        if (
            self.rl_training_cuda_graphs
            and recompute_granularity == "full"
            and cuda_graph_impl in ("local", "transformer_engine")
        ):
            raise ValueError(
                "--rl-training-cuda-graphs keeps the per-layer CUDA graphs on in the trainer's "
                "passes, and --recompute-granularity full recomputes whole layers around them. "
                "Drop --rl-training-cuda-graphs, or use --recompute-granularity selective."
            )

        if self.rl_use_sequence_packing and micro_batch_size != 1:
            raise ValueError(
                "micro_batch_size must be 1 when using sequence packing. To increase compute per "
                "micro batch increase the sequence length."
            )

        # A native config can leave this default unresolved during user validation.
        # Framework finalization repeats these checks with the resolved batch size.
        if global_batch_size is not None:
            # Ensure that collected samples are a multiple of the global batch size.
            samples_per_inference_iteration = self.grpo_samples_per_iteration * self.grpo_iterations
            if samples_per_inference_iteration % global_batch_size != 0:
                raise ValueError(
                    "grpo_group_size * grpo_prompts_per_step * grpo_iterations should be divisible by "
                    "global_batch_size"
                )
            # Only exit/checkpoint on iterations where we generate data: generated
            # data cannot currently be checkpointed.
            iterations_per_inference_iteration = samples_per_inference_iteration // global_batch_size
            if exit_interval is not None and exit_interval % iterations_per_inference_iteration != 0:
                raise ValueError(
                    "exit_interval should be divisible by number of global batches per inference "
                    "iteration."
                )
            if save_interval is not None and save_interval % iterations_per_inference_iteration != 0:
                raise ValueError(
                    "save_interval should be divisible by number of global batches per inference "
                    "iteration."
                )

        has_horizon = bool(train_iters) or bool(train_samples)
        if self.rl_rollout_only and not has_horizon:
            raise ValueError(
                "--rl-rollout-only iterates the RL loop; it needs --train-iters or --train-samples."
            )
        if skip_train and (has_horizon or self.rl_rollout_only):
            # Unlike pretraining, RL rejects a horizon under --skip-train: that spelling used to
            # collect rollouts, and evaluating instead would change a launch's meaning silently.
            raise ValueError(
                "--skip-train only evaluates: drop --train-iters/--train-samples; "
                "--rl-rollout-only collects rollouts without updates."
            )
        # Only a loop without updates can do without the optimizer or the trainer's log-probs.
        if self.rl_skip_optimizer and not self.rl_rollout_only:
            raise ValueError(
                "--rl-skip-optimizer requires --rl-rollout-only: a run that takes optimizer "
                "updates needs the optimizer."
            )
        if self.rl_skip_trainer_logprobs and not self.rl_rollout_only:
            raise ValueError(
                "--rl-skip-trainer-logprobs requires --rl-rollout-only: a GRPO update needs the "
                "trainer's old-policy and reference log-probs."
            )
        if self.rl_rollout_only and not (load_optim or self.rl_skip_optimizer):
            # This spelling used to leave the optimizer out; building one instead would change a
            # launch's meaning silently.
            raise ValueError(
                "--rl-rollout-only --no-load-optim: add --rl-skip-optimizer to build no optimizer; "
                "to keep one, drop --no-load-optim (--finetune starts it without the checkpoint's "
                "state). --moe-use-upcycling enables --no-load-optim."
            )
        if self.rl_offload_optimizer_during_inference and (skip_train or self.rl_skip_optimizer):
            raise ValueError(
                "--skip-train and --rl-skip-optimizer build no optimizer; "
                "--rl-offload-optimizer-during-inference has nothing to offload."
            )

        # Offloading inference weights that are the training weights would be a no-op.
        if separate_inference_model is False and self.rl_offload_inference_model_weights:
            raise ValueError(
                "--rl-offload-inference-model-weights requires a separate inference model. "
                "This flag is only useful when doing refit since the weights are shared with "
                "the training model."
            )
