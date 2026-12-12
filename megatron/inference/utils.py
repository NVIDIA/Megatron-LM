# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import contextlib
import logging
import os
import sys
import traceback
import warnings
from argparse import ArgumentParser, Namespace
from copy import copy
from typing import Iterator, Literal, Optional

import torch

from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing.dict_utils import nested_values
from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory
from megatron.core.dist_checkpointing.utils import apply_prefix_mapping
from megatron.core.inference.engine_factory import build_dynamic_inference_engine
from megatron.core.inference.engines import DynamicInferenceEngine
from megatron.core.inference.quantization.utils import (
    quantize_model_to_mxfp8,
    resolve_mxfp8_backend,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import get_pg_size, log_single_rank, unwrap_model
from megatron.training import get_args, get_wandb_writer
from megatron.training.argument_utils import (
    gpt_config_from_args,
    hybrid_config_from_args,
    inference_cfg_container_from_args,
)
from megatron.training.checkpointing import (
    get_checkpoint_name,
    get_checkpoint_tracker_filename,
    get_loaded_iteration,
    load_checkpoint,
    read_metadata,
)
from megatron.training.config.training_config import TokenizerConfig
from megatron.training.global_vars import get_run_config, get_tokenizer
from megatron.training.models import (
    GPTModelBuilder,
    GPTModelConfig,
    HybridModelBuilder,
    ModelBuilder,
)

try:
    from megatron.post_training.model_config import (
        build_inference_models,
        modelopt_inference_config_from_args,
    )
    from megatron.post_training.utils import should_use_modelopt_config

    HAS_NVIDIA_MODELOPT = True
except ImportError:
    HAS_NVIDIA_MODELOPT = False

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def exit_distributed_server() -> Iterator[None]:
    """Run a distributed inference server body; tear the process groups down only on a clean exit.

    ``torch.distributed.destroy_process_group()`` is a collective teardown. A rank that raised
    while its peers are inside, or about to enter, a collective (e.g. a CUDA-graph warmup forward)
    blocks in it for good, and Python prints the pending traceback only once ``finally`` returns,
    so one rank's error shows up as a silent hang of the whole job. On an exception this prints the
    traceback and ends the process at once; the launcher (e.g. torchrun) then stops the other ranks.
    """
    try:
        yield
    except BaseException:
        if not torch.distributed.is_initialized():
            raise
        try:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            # Exit even if reporting fails (e.g. a closed output pipe raises BrokenPipeError).
            os._exit(1)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def get_model_builder(
    args: Namespace,
    tokenizer_config: TokenizerConfig,
    provider: Optional[Literal["gpt", "hybrid", "mamba"]] = None,
    *,
    pg_collection: Optional[ProcessGroupCollection] = None,
) -> ModelBuilder:
    """Construct a :class:`ModelBuilder` for the requested model provider.

    Replaces the legacy ``gpt_builder`` / ``hybrid_builder`` function selector with
    a config-driven dispatch that returns a fully-configured :class:`ModelBuilder`
    instance whose ``build_model()`` and ``build_distributed_models()`` methods can
    be used to materialize the model.

    Args:
        args: The parsed argparse namespace, used to populate the model config via
            ``gpt_config_from_args`` / ``hybrid_config_from_args``.
        provider: Optional override for the model provider name. Must be one of
            ``"gpt"``, ``"hybrid"``, or the deprecated ``"mamba"``. When omitted,
            falls back to ``args.model_provider`` (set by ``add_inference_args``).
        pg_collection: Optional inference-shard groups. Derive parallel sizes
            before constructing and validating the config, without changing the
            global training arguments.

    Returns:
        A :class:`ModelBuilder` instance bound to a config derived from ``args``.
    """
    if pg_collection is not None:
        args = copy(args)
        if getattr(args, "yaml_cfg", None) is not None:
            args.model_parallel = copy(args.model_parallel)
        for field, group in (
            ("tensor_model_parallel_size", pg_collection.tp),
            ("pipeline_model_parallel_size", pg_collection.pp),
            ("context_parallel_size", pg_collection.cp),
            ("expert_model_parallel_size", pg_collection.ep),
            ("expert_tensor_parallel_size", pg_collection.expt_tp),
        ):
            setattr(args, field, get_pg_size(group))
            if getattr(args, "yaml_cfg", None) is not None:
                setattr(args.model_parallel, field, get_pg_size(group))
    if provider is None:
        provider = args.model_provider
    if provider == "gpt":
        model_config = gpt_config_from_args(args, vocab_size_from_tokenizer=True)
        builder_cls = GPTModelBuilder
    elif provider in ("hybrid", "mamba"):
        if provider == "mamba":
            warnings.warn(
                '"mamba" model provider is deprecated. Use "hybrid" instead.',
                DeprecationWarning,
                stacklevel=2,
            )
        model_config = hybrid_config_from_args(args, vocab_size_from_tokenizer=True)
        builder_cls = HybridModelBuilder
    else:
        raise ValueError(f"Invalid model provider {provider}")

    if model_config.vocab_size is None:
        if tokenizer_config.padded_vocab_size is None:
            raise ValueError('Model vocabulary must be resolved before model construction')
        model_config.vocab_size = tokenizer_config.padded_vocab_size
        model_config.should_pad_vocab = False
    return builder_cls(model_config)


def _get_checkpoint_model_modifier(args: Namespace, requested_state_dicts: list):
    """Map model sharded keys onto a checkpoint that nests the model under a prefix.

    Retains the load templates so unloaded-tensor diagnostics see any aliases resolved
    after this modifier, rather than a snapshot of the originally requested names.
    """
    prefix = getattr(args, 'checkpoint_model_prefix', '')
    if not prefix:
        return None

    def modifier(sharded_state_dict):
        apply_prefix_mapping(sharded_state_dict, {'': prefix})
        requested_state_dicts.append(sharded_state_dict)

    return modifier


def _checkpoint_tensor_keys(state_dict):
    """Yield actual storage keys, including aliases resolved inside tensor factories."""
    for value in nested_values(state_dict):
        if isinstance(value, ShardedTensorFactory):
            yield from _checkpoint_tensor_keys(value.build())
        elif isinstance(value, ShardedTensor):
            yield value.key


def _warn_on_unloaded_checkpoint_tensors(
    args: Namespace,
    checkpoint,
    requested_keys: set,
    checkpoint_group: Optional[torch.distributed.ProcessGroup] = None,
) -> None:
    """Warn about checkpoint tensors under the model prefix that no rank loaded.

    Loading one model out of a larger checkpoint cannot use strict key checking (the other
    submodules' tensors are always unused), so a module this build omits, e.g. because of a
    config default that differs from the one the checkpoint was trained with, would otherwise
    be dropped silently.
    """
    gathered = [None] * torch.distributed.get_world_size(checkpoint_group)
    torch.distributed.all_gather_object(gathered, sorted(requested_keys), group=checkpoint_group)
    if checkpoint.ckpt_step is not None:
        release = False
    else:
        _, release = read_metadata(get_checkpoint_tracker_filename(checkpoint.load))
    if torch.distributed.get_rank(checkpoint_group) != 0:
        return

    requested = set().union(*gathered)
    checkpoint_dir = get_checkpoint_name(
        checkpoint.load, get_loaded_iteration(), release, return_base_dir=True
    )
    unloaded = sorted(
        key
        for key in dist_checkpointing.load_tensors_metadata(checkpoint_dir)
        if key.startswith(args.checkpoint_model_prefix)
        # Factories (e.g. fused in_proj) expand into sub-keys of the requested key.
        and key not in requested
        and not any(key.startswith(f"{requested_key}.") for requested_key in requested)
    )
    if unloaded:
        logger.warning(
            f"{len(unloaded)} checkpoint tensors under '{args.checkpoint_model_prefix}' were not "
            f"loaded; check that the model config matches the checkpoint: {unloaded[:20]}"
        )


def inference_config_from_args(args: Namespace):
    """Create the inference run config from the arguments, before ``initialize_megatron``.

    Runs that need ModelOpt (``--modelopt-enabled``, or a checkpoint with ModelOpt state) get the
    ModelOpt model settings here, so the config is complete from the start and
    ``get_model_for_inference`` builds exactly the model it declares.
    """
    if HAS_NVIDIA_MODELOPT and should_use_modelopt_config(args):
        return modelopt_inference_config_from_args(args)
    return inference_cfg_container_from_args(args)


def get_model_for_inference(
    pg_collection: Optional[ProcessGroupCollection] = None,
    checkpoint_group: Optional[torch.distributed.ProcessGroup] = None,
) -> MegatronModule:
    """Initialize model and load checkpoint for inference.

    Args:
        pg_collection: Process groups used to build and load the model. When
            omitted, the initialized global MPU process groups are used.
        checkpoint_group: Ranks that collectively form this model replica's
            complete checkpoint view. Defaults to the global process group.
    """

    args = get_args()
    cfg = get_run_config()
    # The run config was created with ModelOpt settings by inference_config_from_args.
    if getattr(cfg.model, "transformations", None) is not None:
        # The ModelOpt model config is translated with the global parallel sizes.
        if pg_collection is not None:
            raise ValueError(
                "Custom inference process groups are not supported by the ModelOpt builder"
            )
        model = build_inference_models(cfg)
    else:
        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        tokenizer_config = get_run_config().tokenizer
        builder = get_model_builder(args, tokenizer_config, pg_collection=pg_collection)
        model = builder.build_distributed_models(pg_collection=pg_collection, wrap_with_ddp=False)

    # Load checkpoint. Inference must not start from random weights.
    checkpoint = get_run_config().checkpoint
    assert checkpoint.load is not None
    checkpoint.exit_on_missing_checkpoint = True
    requested_state_dicts = []
    load_checkpoint(
        ddp_model=model,
        optimizer=None,
        opt_param_scheduler=None,
        strict=not args.inference_ckpt_non_strict,
        tp_group=pg_collection.tp if pg_collection is not None else None,
        pp_group=pg_collection.pp if pg_collection is not None else None,
        dp_cp_group=pg_collection.dp_cp if pg_collection is not None else None,
        dp_group=pg_collection.dp if pg_collection is not None else None,
        expt_dp_group=pg_collection.expt_dp if pg_collection is not None else None,
        checkpoint_group=checkpoint_group,
        model_sharded_state_dict_modifier=_get_checkpoint_model_modifier(
            args, requested_state_dicts
        ),
    )
    if requested_state_dicts:
        requested_keys = {
            key
            for state_dict in requested_state_dicts
            for key in _checkpoint_tensor_keys(state_dict)
        }
        _warn_on_unloaded_checkpoint_tensors(args, checkpoint, requested_keys, checkpoint_group)

    # No virtual PP.
    assert len(model) == 1, "Above condition should have caught this"
    model = model[0]

    # Eval mode.
    model.eval()

    quantize_model_weights_for_inference(model, args)
    return model


def _mcore_mxfp8_weight_consumers(model: torch.nn.Module) -> list:
    """Return the modules whose inference forward runs MCore MXFP8 GEMMs on their weights.

    The inference-optimized linears run ``mm_mxfp8`` on an MCore ``MXFP8Tensor`` weight, and
    ``InferenceGroupedMLP`` runs MCore MXFP8 grouped GEMMs on its experts' weights. Any other
    Transformer Engine module, such as a TE layer of a language model built with a TE spec or
    a vision encoder, runs TE's own forward, which needs TE storage.
    """
    from megatron.core.tensor_parallel.inference_layers import (
        InferenceColumnParallelLinear,
        InferenceLayerNormColumnParallelLinear,
        InferenceLinear,
        InferenceRowParallelLinear,
    )
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    consumer_types = (
        InferenceLinear,
        InferenceColumnParallelLinear,
        InferenceRowParallelLinear,
        InferenceLayerNormColumnParallelLinear,
        InferenceGroupedMLP,
    )
    return [module for module in model.modules() if isinstance(module, consumer_types)]


def quantize_model_weights_for_inference(model: torch.nn.Module, args: Namespace) -> bool:
    """Convert a loaded model's MXFP8 weights to the storage the inference GEMMs consume.

    With ``--transformer-impl inference_optimized --fp8-recipe mxfp8``, the selected weights
    are built as TE MXFP8 tensors. The inference-optimized linear and grouped-MoE layers run
    MXFP8 GEMMs only on MCore ``MXFP8Tensor`` weights, so their TE MXFP8 weights are converted
    to MCore MXFP8. Weights of other modules, including TE layers that run TE's own forward,
    keep their storage, as do BF16 weights. Call this after loading the checkpoint.

    Args:
        model: The loaded model, possibly wrapped.
        args: Parsed arguments; reads ``transformer_impl``, ``fp8_recipe`` and
            ``inference_grouped_gemm_backend``.

    Returns:
        Whether the conversion ran.
    """
    if not (
        getattr(args, "transformer_impl", None) == "inference_optimized"
        and getattr(args, "fp8_recipe", None) == "mxfp8"
    ):
        return False
    quant_backend = resolve_mxfp8_backend(args.inference_grouped_gemm_backend)
    for module in _mcore_mxfp8_weight_consumers(unwrap_model(model)):
        quantize_model_to_mxfp8(module, backend=quant_backend)
    return True


def add_inference_args(parser: ArgumentParser) -> ArgumentParser:
    """Add inference command line arguments to the parser."""

    group = parser.add_argument_group(title='Inference')

    group.add_argument("--temperature", type=float, default=1.0, help='Sampling temperature.')
    group.add_argument("--top_k", type=int, default=1, help='Top k sampling.')
    group.add_argument("--top_p", type=float, default=0.0, help='Top p sampling.')
    group.add_argument(
        "--return-log-probs",
        action='store_true',
        default=False,
        help='Return the log probabilities of the final output tokens',
    )
    group.add_argument(
        "--prompts",
        metavar='N',
        type=str,
        nargs='+',
        help='Input prompts with each prompt within quotes and separated by space',
    )
    group.add_argument(
        "--num-tokens-to-prompt",
        type=int,
        nargs="+",
        default=[64, 1024],
        help='Number of tokens to use for simulated prompts. This should be a '
        'space-separated pair of integers, and the generated prompt lengths will '
        'be uniformly sampled within this range.',
    )
    group.add_argument(
        "--num-tokens-to-generate",
        type=int,
        default=30,
        help='Number of tokens to generate for each prompt',
    )
    group.add_argument(
        "--num-tokens-from-file",
        action='store_true',
        default=False,
        help='Use per-prompt num_tokens_to_generate from prompt file',
    )
    group.add_argument(
        "--top-n-logprobs",
        type=int,
        default=0,
        help=(
            "Return the top n logprobs for the generated tokens and their "
            "corresponding token as a dictionary"
        ),
    )
    group.add_argument(
        "--incoming-requests-per-step",
        type=int,
        default=None,
        help="Add a deterministic number of requests per step. This arg is "
        "prioritized over `--incoming-requests-per-sec` below (which is non-"
        "deterministic). Note that the number of requests added per step is "
        "additionally limited by the inference context's `max_requests`, "
        "`max_tokens`, and KV buffer size.",
    )
    group.add_argument(
        "--incoming-requests-per-sec",
        type=float,
        default=100.0,
        help="Simulated number of requests per second. Set to -1 to add all requests together.",
    )
    group.add_argument(
        "--incoming-requests-duration",
        type=float,
        default=10.0,
        help="Total amount of time to simulate that requests are "
        "arriving. Multiply this value with "
        "`--incoming-requests-per-sec` to get the approximate "
        "total number of requests. Set to -1 to add all requests together.",
    )
    group.add_argument(
        "--model-provider",
        choices=["hybrid", "mamba", "gpt"],
        default="gpt",
        help='Model provider. Use "hybrid" for HybridModel (formerly MambaModel). '
        '"mamba" is accepted for backward compatibility but deprecated.',
    )
    group.add_argument(
        "--skip-prompt-log-probs", action='store_true', default=False, help='Skip prompt log probs.'
    )
    group.add_argument(
        "--stop-words",
        metavar='WORD',
        type=str,
        nargs='+',
        default=None,
        help='Stop words to terminate generation. Each word should be quoted and '
        'separated by space. Example: --stop-words "\\n\\n" "END" "###"',
    )
    group.add_argument(
        "--output-path", type=str, default=None, help="Path to save generations as JSON"
    )
    group.add_argument(
        "--output-every-n-results",
        type=int,
        default=1,
        help="To minimize the output file size of larger runs, only write the "
        "results of every `n` requests.",
    )
    group.add_argument(
        "--output-request-events",
        action='store_true',
        default=False,
        help="Include request events (lifecycle + per-token block allocator metrics) "
        "in the JSON output.",
    )
    group.add_argument(
        "--prompt-file",
        help='Jsonl file containing input prompts, where each item (i.e., line) '
        'contains the field \'text\' where the value is the prompt. All other '
        'fields within each item are ignored, and may be customized for each '
        'application.',
    )
    group.add_argument(
        "--prompt-file-num-truncate",
        type=int,
        help='Number of samples to use from the loaded prompt file (see '
        '`--prompt-file` above). The first `--prompt-file-num-truncate` samples '
        'will be used, in order.',
    )
    group.add_argument(
        "--use-flashinfer-fused-rope",
        action='store_true',
        default=False,
        help='Use flashinfer fused rope implementation.',
    )
    group.add_argument(
        "--no-record-throughput",
        action='store_false',
        dest="record_throughput",
        help="Disable throughput recording in --output-file",
    )
    group.add_argument(
        "--inference-ckpt-non-strict",
        action="store_true",
        help="Load checkpoint with `strict=False`.",
    )
    group.add_argument(
        "--termination-id",
        type=int,
        default=None,
        help="Termination ID that overrides `tokenizer.eod`.",
    )
    group.add_argument(
        "--suspend-resume-interval",
        type=int,
        default=None,
        help="Suspend and resume the dynamic engine every "
        "`suspend_resume_interval` requests. This is used to test the suspend/resume "
        "system.",
    )
    group.add_argument(
        "--suspend-timeout",
        type=float,
        default=0.0,
        help="Seconds to sleep while the engine is suspended (simulates a training step).",
    )
    group.add_argument(
        "--inference-repeat-n",
        type=int,
        default=1,
        help="Repeat inference iterations N times for benchmarking.",
    )
    group.add_argument(
        "--throughput-check-only",
        action='store_true',
        default=False,
        help="If true, only run throughput check without verifying outputs.",
    )
    group.add_argument(
        "--drain-between-batches",
        action='store_true',
        default=False,
        help="Process requests in batches, draining all active requests between batches.",
    )
    group.add_argument(
        "--batch-boundaries",
        type=str,
        default=None,
        help="Comma-separated list of request indices where each batch starts. "
        "Used with --drain-between-batches.",
    )
    group.add_argument(
        "--coordinator-schedule-output-path",
        type=str,
        default=None,
        help="Path to write coordinator request scheduling decisions as JSON",
    )

    group.add_argument(
        "--moe-routing-trace-max-inference-steps",
        type=int,
        default=None,
        help="Maximum number of decode steps to trace (inference). Default is unlimited. "
        "Training uses --moe-routing-trace-max-training-iters instead.",
    )

    return parser


def get_inference_config_from_model_and_args(model: MegatronModule, args):
    """Returns an `InferenceConfig` constructed from the model and command line arguments.

    Delegates to ``InferenceSetupConfig.to_inference_config`` so the declarative
    ``InferenceSetupConfig`` (built from args) is the single source of truth for translating
    inference args into the runtime engine ``InferenceConfig``.
    """
    from megatron.training.argument_utils import inference_cfg_from_args

    # Get metrics writer if logging is enabled and on the logging rank.
    # Use the same rank convention as training (last rank logs).
    metrics_writer = None
    if (
        args.inference_logging_step_interval > 0
        and args.inference_wandb_logging
        and args.rank == (args.world_size - 1)
    ):
        metrics_writer = get_wandb_writer()
        if metrics_writer is None:
            log_single_rank(
                logger,
                logging.WARNING,
                "WARNING: --rl-inference-logging-step-interval is set but no metrics writer "
                "wandb module is available. Inference logging will be disabled.",
            )

    setup_cfg = inference_cfg_from_args(args)
    return setup_cfg.to_inference_config(model, metrics_writer=metrics_writer)


def get_dynamic_inference_engine(
    model: MegatronModule | None = None,
    engine_class: type[DynamicInferenceEngine] | None = None,
    disaggregation_role: Literal["prefill", "decode"] | None = None,
) -> DynamicInferenceEngine:
    """Build a dynamic inference engine.

    Args:
        model: Model to serve. Builds and loads one when omitted.
        engine_class: Optional engine implementation override. When omitted,
            the core factory selects the implementation from the inference
            configuration.
        disaggregation_role: This engine's prefill/decode role when an external
            router (not ``disaggregation_shards``) splits the work; sizes
            role-specific buffers.
    """
    args = get_args()
    if model is None:
        model = get_model_for_inference()
    tokenizer = get_tokenizer()

    inference_config = get_inference_config_from_model_and_args(model, args)
    if disaggregation_role is not None:
        inference_config.disaggregation_role = disaggregation_role
    return build_dynamic_inference_engine(
        model=model, tokenizer=tokenizer, inference_config=inference_config, engine_cls=engine_class
    )
