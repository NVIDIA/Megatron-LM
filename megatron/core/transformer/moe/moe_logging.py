# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MoE metrics tracking and logging.

Collects per-layer MoE metrics during forward passes, synchronizes them across
distributed ranks, and writes scalar summaries to TensorBoard / W&B.

Usage:
    tracker = get_moe_metrics_tracker()

    # In router forward pass:
    tracker.record("load_balancing_loss", loss, layer_number=1, num_layers=32,
                   reduce_group=tp_cp_group)

    # At end of training step:
    log_str = tracker.report(
        loss_scale=1 / num_microbatches,
        iteration=step,
        writer=tb_writer,
        num_layers=32,
    )
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch

from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import get_pg_size


@dataclass
class MetricEntry:
    """Per-layer metric with distributed reduction configuration."""

    values: torch.Tensor
    reduce_group: Optional[torch.distributed.ProcessGroup] = None
    avg_group: Optional[torch.distributed.ProcessGroup] = None
    needs_dp_avg: bool = True


# ---------------------------------------------------------------------------
# Module-level global tracker (follows parallel_state / global_vars pattern)
# ---------------------------------------------------------------------------
_MOE_METRICS_TRACKER: Optional['MoEMetricsTracker'] = None
_LOAD_BALANCING_LOSSES = frozenset(
    ("load_balancing_loss", "seq_load_balancing_loss", "global_load_balancing_loss")
)


def get_moe_metrics_tracker() -> 'MoEMetricsTracker':
    """Return the global MoE metrics tracker, creating it lazily if needed."""
    global _MOE_METRICS_TRACKER
    if _MOE_METRICS_TRACKER is None:
        _MOE_METRICS_TRACKER = MoEMetricsTracker()
    return _MOE_METRICS_TRACKER


def set_moe_metrics_tracker(tracker: 'MoEMetricsTracker') -> None:
    """Set the global MoE metrics tracker."""
    global _MOE_METRICS_TRACKER
    _MOE_METRICS_TRACKER = tracker


def destroy_moe_metrics_tracker() -> None:
    """Reset the global MoE metrics tracker to ``None``."""
    global _MOE_METRICS_TRACKER
    _MOE_METRICS_TRACKER = None


class MoEMetricsTracker:
    """Tracker for MoE layer-wise metrics.

    Lifecycle: ``record()`` per-layer values during forward → ``report()`` at
    step end (sync, aggregate, log, clear) → repeat.

    Example:
        tracker = get_moe_metrics_tracker()
        tracker.record("load_balancing_loss", loss, layer_number=1, num_layers=32)
        log_str = tracker.report(loss_scale=1/8, iteration=100, writer=tb_writer,
                                 num_layers=32)
    """

    def __init__(self):
        self._metrics: Dict[str, MetricEntry] = {}
        self._pp_prealigned: bool = False
        self._last_synced_names: Optional[List[str]] = None

    # =========================================================================
    # Public API
    # =========================================================================

    @property
    def metrics(self) -> Dict[str, MetricEntry]:
        """Read-only access to the underlying metric entries."""
        return self._metrics

    def record(
        self,
        name: str,
        value: torch.Tensor,
        layer_number: int,
        num_layers: int,
        reduce_group: Optional[torch.distributed.ProcessGroup] = None,
        avg_group: Optional[torch.distributed.ProcessGroup] = None,
        needs_dp_avg: bool = True,
    ) -> None:
        """Accumulate a metric value for a specific layer.

        Called during the router forward pass.  Lazily creates the metric entry
        on first call for each metric name.

        Args:
            name: Metric name (e.g. ``"load_balancing_loss"``).
            value: Scalar tensor to accumulate (will be detached).
            layer_number: 1-based layer index.
            num_layers: Total number of layers (determines tensor size).
            reduce_group: Process group for sum-reduction (e.g. tp_cp_group).
            avg_group: Process group for average-reduction.
            needs_dp_avg: Whether to average across DP ranks after other reductions.
        """
        if layer_number is None:
            return

        if name not in self._metrics:
            self._metrics[name] = MetricEntry(values=torch.zeros(num_layers, device=value.device))

        entry = self._metrics[name]
        entry.values[layer_number - 1] += value.detach()
        entry.reduce_group = reduce_group
        entry.avg_group = avg_group
        entry.needs_dp_avg = needs_dp_avg

    def report(
        self,
        loss_scale: float,
        iteration: int,
        writer=None,
        wandb_writer=None,
        per_layer_logging: bool = False,
        force_initialize: bool = False,
        track_names: Optional[Union[str, List[str]]] = None,
        num_layers: Optional[int] = None,
        num_moe_layers: Optional[int] = None,
        moe_layer_freq: Optional[Union[int, List[int]]] = None,
        mtp_num_layers: Optional[int] = None,
        total_loss_dict: Optional[dict[str, torch.Tensor]] = None,
        percentiles: Optional[Dict[str, List[float]]] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        num_hash_layers: int = 0,
    ) -> str:
        """Sync metrics across ranks, aggregate, log, and clear.

        This is the main entry point called once per training step.  It pairs
        with :meth:`record`: you *record* individual data points during forward,
        then *report* the summary at step end.

        Args:
            loss_scale: Scale factor for averaging across microbatches
                (usually ``1 / num_microbatches``).
            iteration: Current training iteration.
            writer: TensorBoard ``SummaryWriter`` (optional).
            wandb_writer: Weights & Biases run object (optional).
            per_layer_logging: Whether to also write per-layer values.
            force_initialize: If True, pre-create metric entries for *track_names*
                that don't exist yet.  Required for PP ranks without MoE layers
                whose tensor sizes must match ranks that do have MoE layers.
            track_names: Metric name(s) to report.  ``None`` reports all.
            num_layers: Total transformer layers (required when *force_initialize*).
            num_moe_layers: Number of MoE aux-loss contributors to average over.
                When set, this overrides ``moe_layer_freq`` and ``mtp_num_layers``.
            moe_layer_freq: MoE layer frequency or binary pattern list.
            mtp_num_layers: Extra layers from Multi-Token Prediction.
            total_loss_dict: Megatron training-loop accumulator.  Metrics
                ending with ``"loss"`` are accumulated here and excluded from
                the returned console log string.
            percentiles: Per-metric percentiles to compute, e.g.
                ``{"load_imbalance": [0.5, 0.95]}``.
            pg_collection: Custom process-group collection for reduction.
            num_hash_layers: Main-stack MoE layers using hash routing. These do not
                contribute load-balancing losses; MTP layers remain learned routers.

        Returns:
            Formatted log string for console output.
        """
        metric_names = list(self._resolve_names(track_names))

        if force_initialize and num_layers is None:
            raise ValueError("num_layers must be provided when force_initialize=True.")
        if num_moe_layers is None:
            num_moe_layers = self._count_moe_layers(num_layers, moe_layer_freq, mtp_num_layers)
        if num_moe_layers <= 0:
            raise ValueError("MoE metrics require at least one MoE layer.")
        if not 0 <= num_hash_layers <= num_moe_layers:
            raise ValueError("num_hash_layers must be between zero and num_moe_layers.")
        if num_hash_layers == num_moe_layers:
            # These losses are not applicable when there are no learned MoE contributors.
            metric_names = [name for name in metric_names if name not in _LOAD_BALANCING_LOSSES]

        # Pre-create entries on PP ranks that lack MoE layers.
        # Tensor size must be (num_layers + mtp_num_layers) to match ranks that
        # recorded via record(), otherwise all_reduce across PP will hang.
        pp_prealigned = force_initialize and track_names is not None
        if force_initialize:
            init_size = num_layers + (mtp_num_layers or 0)
            for name in metric_names:
                self.ensure_initialized(name, init_size)

        self._pp_prealigned = pp_prealigned
        self._last_synced_names = None
        try:
            self._sync_metrics(metric_names, pg_collection)
            if self._last_synced_names is not None:
                metric_names = self._last_synced_names
        finally:
            self._pp_prealigned = False
            self._last_synced_names = None

        scalars = self._aggregate(
            loss_scale, num_moe_layers, metric_names, percentiles, num_hash_layers
        )

        # Megatron integration: accumulate loss metrics into total_loss_dict
        console_scalars = dict(scalars)
        if total_loss_dict is not None:
            for k, v in scalars.items():
                if k.lower().endswith("loss"):
                    if k in total_loss_dict:
                        total_loss_dict[k] += v
                    else:
                        total_loss_dict[k] = v
                    console_scalars.pop(k)

        self._log_scalars(scalars, iteration, writer, wandb_writer)
        if per_layer_logging:
            self._log_per_layer(
                loss_scale, metric_names, iteration, writer, wandb_writer, percentiles
            )

        log_string = self._format(console_scalars)
        self.clear()
        return log_string

    def clear(self) -> None:
        """Zero out all metric values (entries are kept for reuse)."""
        for entry in self._metrics.values():
            entry.values.zero_()

    def ensure_initialized(
        self, name: str, num_layers: int, device: Optional[Union[str, torch.device, int]] = None
    ) -> None:
        """Pre-create a metric entry if it does not already exist.

        This is needed for PP ranks that have no MoE layers -- their tensor
        size must match ranks that do, otherwise ``all_reduce`` across PP hangs.

        Args:
            name: Metric name.
            num_layers: Tensor size (should include MTP layers).
            device: Device for the zero tensor.  Defaults to current CUDA device.
        """
        if name not in self._metrics:
            if device is None:
                device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
            self._metrics[name] = MetricEntry(
                values=torch.zeros(num_layers, device=device), needs_dp_avg=False
            )

    # =========================================================================
    # Private implementation
    # =========================================================================

    def _resolve_names(self, track_names: Optional[Union[str, List[str]]]) -> List[str]:
        """Normalize *track_names* argument to a list of strings."""
        if track_names is None:
            return list(self._metrics.keys())
        if isinstance(track_names, str):
            return [track_names]
        return track_names

    def _align_metrics_across_pp(
        self, metric_names: List[str], pp_group: Optional[torch.distributed.ProcessGroup]
    ) -> List[str]:
        """Ensure every rank in *pp_group* has matching zero-padded entries for all metrics.

        Pipeline stages without MoE layers never call :meth:`record`, so their
        ``_metrics`` dictionary lacks keys recorded on other stages. Without alignment,
        those ranks would skip the PP ``all_reduce`` and deadlock ranks that do hold
        MoE layers.
        """
        if pp_group is None or get_pg_size(pp_group) <= 1:
            return metric_names

        local_specs: Dict[str, Tuple[Tuple[int, ...], torch.dtype, str]] = {}
        for name in metric_names:
            if name in self._metrics:
                v = self._metrics[name].values
                local_specs[name] = (tuple(v.shape), v.dtype, v.device.type)

        gathered_specs: List[Optional[Dict[str, Tuple[Tuple[int, ...], torch.dtype, str]]]] = [
            None
        ] * get_pg_size(pp_group)
        torch.distributed.all_gather_object(gathered_specs, local_specs, group=pp_group)

        merged_specs: Dict[str, Tuple[Tuple[int, ...], torch.dtype, str]] = {}
        for rank_specs in gathered_specs:
            assert rank_specs is not None
            for name, spec in rank_specs.items():
                if name not in merged_specs:
                    merged_specs[name] = spec
                elif merged_specs[name][:2] != spec[:2]:
                    raise RuntimeError(
                        f"MoE metric '{name}' has mismatched shape/dtype across pipeline "
                        f"stages: {merged_specs[name][:2]} vs {spec[:2]}"
                    )

        # Use a deterministic order identical on every PP rank so collectives match.
        aligned_names = sorted(merged_specs.keys())
        for name in aligned_names:
            if name not in self._metrics:
                shape, dtype, dev_type = merged_specs[name]
                device: Union[str, int] = (
                    torch.cuda.current_device()
                    if dev_type == "cuda" and torch.cuda.is_available()
                    else "cpu"
                )
                self._metrics[name] = MetricEntry(
                    values=torch.zeros(shape, dtype=dtype, device=device), needs_dp_avg=False
                )
        return aligned_names

    def _sync_metrics(
        self, metric_names: List[str], pg_collection: Optional[ProcessGroupCollection] = None
    ) -> None:
        """All-reduce metrics across distributed ranks.

        Reduction order: reduce_group sum → avg_group avg → DP avg → PP collect.

        Stage-local reductions run before the PP sum so each pipeline stage reduces its
        own layers using its recorded group metadata; stages without MoE layers hold
        zero-filled entries and receive the exact reduced per-layer values after the
        final PP all-reduce.
        """
        if pg_collection is None:
            pp_group = parallel_state.get_pipeline_model_parallel_group()
            dp_group = None
        else:
            pp_group = pg_collection.pp
            dp_group = getattr(pg_collection, 'dp_cp_gtp_remat', None) or getattr(
                pg_collection, 'dp_gtp_remat', None
            )
        # The metric DP-average must span gtp_remat peers (they hold distinct tokens), else the
        # displayed value is a 1/gtp_remat subsample and looks noisy. Use the gtp_remat-inclusive
        # group; CP ranks (already summed in reduce_group) average as a no-op.
        if dp_group is None:
            dp_group = parallel_state.get_data_parallel_group(
                with_context_parallel=False, partial_data_parallel=False
            )

        if not self._pp_prealigned and pp_group is not None and get_pg_size(pp_group) > 1:
            metric_names = self._align_metrics_across_pp(metric_names, pp_group)
            self._last_synced_names = metric_names

        for name in metric_names:
            if name not in self._metrics:
                continue

            entry = self._metrics[name]
            v = entry.values

            if entry.reduce_group is not None and get_pg_size(entry.reduce_group) > 1:
                torch.distributed.all_reduce(v, group=entry.reduce_group)

            if entry.avg_group is not None and get_pg_size(entry.avg_group) > 1:
                torch.distributed.all_reduce(
                    v, group=entry.avg_group, op=torch.distributed.ReduceOp.AVG
                )

            if entry.needs_dp_avg and dp_group is not None and get_pg_size(dp_group) > 1:
                torch.distributed.all_reduce(v, group=dp_group, op=torch.distributed.ReduceOp.AVG)

            if pp_group is not None and get_pg_size(pp_group) > 1:
                torch.distributed.all_reduce(v, group=pp_group)

    @staticmethod
    def _count_moe_layers(
        num_layers: Optional[int],
        moe_layer_freq: Optional[Union[int, List[int]]],
        mtp_num_layers: Optional[int],
    ) -> int:
        """Compute the effective number of MoE layers from configuration."""
        if moe_layer_freq is None:
            n = num_layers
        elif isinstance(moe_layer_freq, int):
            assert isinstance(num_layers, int)
            n = sum(1 for i in range(num_layers) if i % moe_layer_freq == 0)
        elif isinstance(moe_layer_freq, list):
            n = sum(moe_layer_freq)
        else:
            raise ValueError(f"Invalid moe_layer_freq: {moe_layer_freq}")

        if mtp_num_layers is not None:
            n += mtp_num_layers

        return n

    def _aggregate(
        self,
        loss_scale: float,
        num_moe_layers: int,
        metric_names: List[str],
        percentiles: Optional[Dict[str, List[float]]] = None,
        num_hash_layers: int = 0,
    ) -> Dict[str, Union[float, torch.Tensor]]:
        """Aggregate per-layer values into scalar summaries.

        Computes the mean across contributing MoE layers, excluding hash layers
        for load-balancing losses. If *percentiles* specifies
        quantiles for a metric, those are computed over non-zero layer values and
        added as ``"{name}_p{pct}"`` keys.
        """
        result: Dict[str, Union[float, torch.Tensor]] = {}

        for name in metric_names:
            if name not in self._metrics:
                continue

            values = self._metrics[name].values.float() * loss_scale

            if percentiles and name in percentiles:
                nonzero = values[values > 0]
                if nonzero.numel() > 0:
                    pcts = percentiles[name]
                    pct_vals = torch.quantile(
                        nonzero, torch.tensor(pcts, device=nonzero.device)
                    ).tolist()
                    for pct, pct_val in zip(pcts, pct_vals):
                        result[f"{name}_p{int(pct * 100)}"] = pct_val

            num_contributors = num_moe_layers
            if name in _LOAD_BALANCING_LOSSES:
                num_contributors -= num_hash_layers
            result[name] = values.sum() / num_contributors

        return result

    def _log_scalars(
        self, scalars: Dict[str, Union[float, torch.Tensor]], iteration: int, writer, wandb_writer
    ) -> None:
        """Write scalar metrics to TensorBoard and/or W&B."""
        for name, value in scalars.items():
            if writer is not None:
                writer.add_scalar(name, value, iteration)
            if wandb_writer is not None:
                wandb_writer.log({name: value}, iteration)

    def _log_per_layer(
        self,
        loss_scale: float,
        metric_names: List[str],
        iteration: int,
        writer,
        wandb_writer,
        percentiles: Optional[Dict[str, List[float]]] = None,
    ) -> None:
        """Write per-layer metric values to TensorBoard and/or W&B."""
        for name in metric_names:
            if name not in self._metrics:
                continue

            values = self._metrics[name].values.float() * loss_scale
            is_sparse = percentiles is not None and name in percentiles
            for i, val in enumerate(values.tolist()):
                if is_sparse and val == 0:
                    continue
                if writer is not None:
                    writer.add_scalar(f"moe/{name}_layer_{i}", val, iteration)
                if wandb_writer is not None:
                    wandb_writer.log({f"moe/{name}_layer_{i}": val}, iteration)

    @staticmethod
    def _format(scalars: Dict[str, Union[float, torch.Tensor]]) -> str:
        """Format aggregated metrics as a console log string."""
        return "".join(f" {k}: {v:.2f} |" for k, v in scalars.items())
