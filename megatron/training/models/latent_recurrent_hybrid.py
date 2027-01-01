# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""ModelConfig / ModelBuilder / argparse glue for latent-recurrent hybrid models."""

import argparse
import logging
from argparse import Namespace
from dataclasses import dataclass, field
from typing import ClassVar, Dict, Optional

from megatron.core.models.latent_recurrent import LatentRecurrentConfig, LatentRecurrentHybridModel
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import log_single_rank
from megatron.training.argument_utils import hybrid_config_from_args
from megatron.training.models.hybrid import (
    HybridModelBuilder,
    HybridModelConfig,
    resolve_hybrid_stack_spec,
)
from megatron.training.vocab_utils import calculate_padded_vocab_size

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class LatentRecurrentHybridModelConfig(HybridModelConfig):
    """HybridModelConfig plus the latent-recurrent block split and loop policy."""

    builder: ClassVar[str] = (
        "megatron.training.models.latent_recurrent_hybrid.LatentRecurrentHybridModelBuilder"
    )
    latent_recurrent: LatentRecurrentConfig = field(default_factory=LatentRecurrentConfig)


class LatentRecurrentHybridModelBuilder(HybridModelBuilder):
    """Builds ``LatentRecurrentHybridModel`` stages from a ``LatentRecurrentHybridModelConfig``."""

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> LatentRecurrentHybridModel:
        """Build a single ``LatentRecurrentHybridModel`` stage."""
        cfg = self._model_config
        hybrid_stack_spec = resolve_hybrid_stack_spec(cfg)

        assert (
            cfg.vocab_size is not None
        ), "vocab_size must be configured before calling build_model()"
        if cfg.should_pad_vocab:
            padded_vocab_size = calculate_padded_vocab_size(
                cfg.vocab_size,
                cfg.make_vocab_size_divisible_by,
                cfg.transformer.tensor_model_parallel_size,
            )
        else:
            padded_vocab_size = cfg.vocab_size

        pre_process = (
            pre_process if pre_process is not None else is_pp_first_stage(pg_collection.pp)
        )
        post_process = (
            post_process if post_process is not None else is_pp_last_stage(pg_collection.pp)
        )
        model = LatentRecurrentHybridModel(
            config=cfg.transformer,
            hybrid_stack_spec=hybrid_stack_spec,
            latent_recurrent_config=cfg.latent_recurrent,
            vocab_size=padded_vocab_size,
            max_sequence_length=cfg.seq_length,
            hybrid_layer_pattern=cfg.hybrid_layer_pattern,
            hybrid_layer_config_list=cfg.hybrid_layer_config_list,
            fp16_lm_cross_entropy=cfg.fp16_lm_cross_entropy,
            logit_dtype=cfg.logit_dtype,
            parallel_output=cfg.parallel_output,
            share_embeddings_and_output_weights=cfg.share_embeddings_and_output_weights,
            position_embedding_type=cfg.position_embedding_type,
            rotary_percent=cfg.rotary_percent,
            rotary_base=cfg.rotary_base,
            seq_len_interpolation_factor=cfg.seq_len_interpolation_factor,
            pre_process=pre_process,
            post_process=post_process,
            pg_collection=pg_collection,
            vp_stage=vp_stage,
        )
        _log_parameter_counts(model, cfg.latent_recurrent)
        return model


def _log_parameter_counts(model: LatentRecurrentHybridModel, rc: LatentRecurrentConfig) -> None:
    total_unique = sum(p.numel() for p in model.parameters())
    recurrent = sum(p.numel() for p in model.decoder.recurrent_block.parameters())
    effective = total_unique + recurrent * (rc.n_recurrent_loops - 1)
    log_single_rank(
        logger,
        logging.INFO,
        "Latent recurrent model: input_layers=%d recurrent_layers=%d output_layers=%d loops=%d "
        "initial_state=%s input_transform=%s output_transform=%s loop_distribution=%s "
        "rank_override=%.3f | unique params %s, effective params (x%d recurrence) %s",
        rc.n_input_layers,
        rc.n_recurrent_layers,
        rc.n_output_layers,
        rc.n_recurrent_loops,
        rc.initial_state,
        rc.input_transform,
        rc.output_transform,
        rc.recurrent_loop_distribution,
        rc.rank_loop_override_fraction,
        f"{total_unique:,}",
        rc.n_recurrent_loops,
        f"{effective:,}",
    )


# ----------------------------------------------------------------------------- argparse


def parse_loop_distribution(s: Optional[str]) -> Optional[Dict[int, float]]:
    """Parse "3:0.75,2:0.25" into {3: 0.75, 2: 0.25}. None/empty -> None."""
    if not s:
        return None
    dist = {}
    for pair in s.split(","):
        loops_str, prob_str = pair.strip().split(":")
        dist[int(loops_str)] = float(prob_str)
    return dist


def add_latent_recurrent_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Extra-args provider adding the latent-recurrent flags (pass to parse_and_validate_args)."""
    group = parser.add_argument_group(title='latent recurrent')
    group.add_argument('--n-input-layers', type=int, default=0)
    group.add_argument('--n-recurrent-layers', type=int, default=None)
    group.add_argument('--n-output-layers', type=int, default=0)
    group.add_argument('--n-recurrent-loops', type=int, default=3)
    group.add_argument('--inference-n-recurrent-loops', type=int, default=None)
    group.add_argument(
        '--recurrent-loop-distribution',
        type=str,
        default=None,
        help='Training loop-count distribution, e.g. "4:0.25,3:0.25,2:0.25,1:0.25".',
    )
    group.add_argument('--independent-rank-sampling', action='store_true')
    group.add_argument('--rank-loop-override-fraction', type=float, default=0.0)
    group.add_argument('--truncation-depth', type=int, default=None)
    group.add_argument(
        '--initial-state',
        type=str,
        default='input_copy',
        choices=['input_copy', 'zero', 'learned_init', 'learned_projection'],
    )
    group.add_argument(
        '--input-transform',
        type=str,
        default='state_identity',
        choices=['state_identity', 'residual', 'gated', 'concat_mlp'],
    )
    group.add_argument(
        '--output-transform',
        type=str,
        default='replace',
        choices=[
            'replace',
            'residual',
            'gated',
            'delta',
            'adaptive_delta',
            'adaptive_delta_bounded',
        ],
    )
    group.add_argument('--initial-base-alpha-raw', type=float, default=-2.25)
    return parser


def latent_recurrent_config_from_args(args: Namespace) -> LatentRecurrentConfig:
    """Build a LatentRecurrentConfig from parsed args (added by add_latent_recurrent_args)."""
    if args.n_recurrent_layers is None:
        raise ValueError("--n-recurrent-layers is required for latent-recurrent models")
    return LatentRecurrentConfig(
        n_input_layers=args.n_input_layers,
        n_recurrent_layers=args.n_recurrent_layers,
        n_output_layers=args.n_output_layers,
        n_recurrent_loops=args.n_recurrent_loops,
        inference_n_recurrent_loops=args.inference_n_recurrent_loops,
        recurrent_loop_distribution=parse_loop_distribution(args.recurrent_loop_distribution),
        independent_rank_sampling=args.independent_rank_sampling,
        rank_loop_override_fraction=args.rank_loop_override_fraction,
        truncation_depth=args.truncation_depth,
        initial_state=args.initial_state,
        input_transform=args.input_transform,
        output_transform=args.output_transform,
        initial_base_alpha_raw=args.initial_base_alpha_raw,
    )


def validate_latent_recurrent_args(args: Namespace) -> None:
    """Cross-checks between latent-recurrent flags and the rest of the Megatron args."""
    rc = latent_recurrent_config_from_args(args)
    if args.hybrid_layer_pattern is None:
        raise ValueError("--hybrid-layer-pattern is required for latent-recurrent models")
    from megatron.core.models.hybrid.hybrid_layer_allocation import get_hybrid_total_layer_count

    n_pattern = get_hybrid_total_layer_count(args.hybrid_layer_pattern)
    if n_pattern != rc.total_layers:
        raise ValueError(
            f"--hybrid-layer-pattern has {n_pattern} layers but n_input + n_recurrent + n_output "
            f"= {rc.total_layers}"
        )
    if args.pipeline_model_parallel_size != 1:
        raise ValueError("Latent-recurrent models require --pipeline-model-parallel-size 1")
    if getattr(args, 'wide_residual_num_streams', None) is not None:
        raise NotImplementedError("--wide-residual is not supported with latent recurrence yet")
    if getattr(args, 'moe_shortcut_connection', False):
        raise NotImplementedError(
            "--moe-shortcut-connection is not supported with latent recurrence"
        )
    if getattr(args, 'cuda_graph_impl', 'none') != 'none':
        logger.warning(
            "Forcing cuda_graph_impl to 'none' for the latent-recurrent model "
            "(variable loop count = dynamic control flow)."
        )
        args.cuda_graph_impl = 'none'
    if rc.rank_loop_override_fraction > 0:
        dp = args.world_size // (
            args.tensor_model_parallel_size
            * args.pipeline_model_parallel_size
            * args.context_parallel_size
        )
        if dp <= 1:
            logger.warning(
                "rank_loop_override_fraction=%s requested but data-parallel size is %d; override "
                "is inactive.",
                rc.rank_loop_override_fraction,
                dp,
            )


def latent_recurrent_hybrid_config_from_args(args: Namespace) -> LatentRecurrentHybridModelConfig:
    """Create the LatentRecurrentHybridModelConfig from parsed args."""
    validate_latent_recurrent_args(args)
    cfg = hybrid_config_from_args(
        args, model_config_cls=LatentRecurrentHybridModelConfig, vocab_size_from_tokenizer=True
    )
    cfg.latent_recurrent = latent_recurrent_config_from_args(args)
    return cfg
