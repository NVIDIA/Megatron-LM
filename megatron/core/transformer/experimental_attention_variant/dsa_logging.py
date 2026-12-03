# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""DSA and CSA indexer-loss metric tracking helpers."""

from typing import Optional, Tuple, Union

import torch

from megatron.core import parallel_state
from megatron.core.process_groups_config import (
    MultiModuleProcessGroupCollection,
    ProcessGroupCollection,
)
from megatron.core.transformer.forward_replay import (
    in_forward_replay,
    statistics_round,
    statistics_weight,
)
from megatron.core.utils import get_pg_size


def _get_process_group_ranks(group) -> Optional[Tuple[int, ...]]:
    """Return stable rank provenance for a process group when distributed is initialized."""
    if not torch.distributed.is_initialized():
        return None
    try:
        if group is None:
            return tuple(range(torch.distributed.get_world_size()))
        return tuple(torch.distributed.get_process_group_ranks(group))
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        return None


def _group_spans(group, subgroup) -> bool:
    """Return whether every rank of ``subgroup`` is in ``group`` (``group`` None: the world).
    False when the ranks cannot be read (distributed not initialized)."""
    group_ranks = _get_process_group_ranks(group)
    subgroup_ranks = _get_process_group_ranks(subgroup)
    if group_ranks is None or subgroup_ranks is None:
        return False
    return set(subgroup_ranks) <= set(group_ranks)


def _tracker_pp_group_matches(tracker, prefix: str, pp_group) -> bool:
    """Return whether a cached group is the same object or spans the same ordered ranks."""
    cached_group = tracker.get(f"{prefix}_pp_group")
    if cached_group is pp_group:
        return True
    cached_ranks = tracker.get(f"{prefix}_pp_ranks")
    return cached_ranks is not None and cached_ranks == _get_process_group_ranks(pp_group)


def _record_tracker_pp_group(tracker, prefix: str, pp_group) -> None:
    """Record both immediate and reinitialization-stable process-group provenance."""
    tracker[f"{prefix}_pp_group"] = pp_group
    ranks = _get_process_group_ranks(pp_group)
    if ranks is None:
        tracker.pop(f"{prefix}_pp_ranks", None)
    else:
        tracker[f"{prefix}_pp_ranks"] = ranks


def _check_fixed_raw_storage(tracker, size: int) -> None:
    """Validate optional raw-loss storage against a fixed tracker capacity."""
    raw_values = tracker.get("raw_values")
    if raw_values is None:
        return
    if size == 0:
        raise RuntimeError("Zero-capacity DSA metric tracker unexpectedly owns raw-loss storage.")
    if raw_values.shape[0] != size:
        raise RuntimeError("DSA metric tracker raw-loss storage does not match fixed capacity.")


def _logging_group_size(group) -> int:
    """Return a logging group's width; opaque sentinel groups count as one rank."""
    if group is None:
        return 1
    size = getattr(group, "size", None)
    return int(size()) if callable(size) else 1


# Per-layer storage of the KPool tail mass p_E: the sum of p_E over the rows the sparse
# pool-level loss uses, and the number of those rows. Kept apart from the indexer loss.
_TAIL_MASS_KEYS = ("tail_mass_sums", "tail_mass_rows")


def _check_fixed_tail_mass_storage(tracker, size: int) -> None:
    """Validate optional tail-mass storage against a fixed tracker capacity."""
    for key in _TAIL_MASS_KEYS:
        storage = tracker.get(key)
        if storage is None:
            continue
        if size == 0:
            raise RuntimeError(
                "Zero-capacity DSA metric tracker unexpectedly owns tail-mass storage."
            )
        if storage.shape[0] != size:
            raise RuntimeError(
                "DSA metric tracker tail-mass storage does not match fixed capacity."
            )


class DSAIndexerLossLoggingHelper:
    """Helper class for logging sparse attention indexer losses."""

    tracker = {}

    @staticmethod
    def ensure_tracker_size(num_layers: int) -> None:
        """Ensure the tracker can hold every indexed layer.

        Standard training initializes a fixed-capacity tracker after model construction. Once
        that capacity is agreed across pipeline ranks, the tensor must never be rebound because
        a CUDA Graph may retain its address. Lazy allocation remains available for standalone
        modules and other legacy callers that do not use the training setup path.
        """
        tracker = DSAIndexerLossLoggingHelper.tracker
        agreed_size = tracker.get("agreed_size")
        if agreed_size is not None:
            if num_layers > agreed_size:
                raise RuntimeError(
                    "DSA metric tracker fixed capacity is too small for layer index "
                    f"{num_layers} (capacity: {agreed_size})."
                )
            values = tracker.get("values")
            if agreed_size > 0 and (values is None or values.shape[0] != agreed_size):
                raise RuntimeError("DSA metric tracker storage does not match its fixed capacity.")
            if agreed_size == 0 and values is not None:
                raise RuntimeError("Zero-capacity DSA metric tracker unexpectedly owns storage.")
            _check_fixed_raw_storage(tracker, agreed_size)
            _check_fixed_tail_mass_storage(tracker, agreed_size)
            return
        if "values" not in tracker:
            tracker["values"] = torch.zeros(num_layers, device=torch.cuda.current_device())
        elif tracker["values"].shape[0] < num_layers:
            grown = torch.zeros(
                num_layers, device=tracker["values"].device, dtype=tracker["values"].dtype
            )
            grown[: tracker["values"].shape[0]] = tracker["values"]
            tracker["values"] = grown
        for key in ("raw_values",) + _TAIL_MASS_KEYS:
            storage = tracker.get(key)
            if storage is not None and storage.shape[0] < tracker["values"].shape[0]:
                grown = torch.zeros_like(tracker["values"])
                grown[: storage.shape[0]] = storage
                tracker[key] = grown

    @staticmethod
    def save_loss_to_tracker(
        loss: torch.Tensor,
        layer_number: int,
        num_layers: int,
        reduce_group: torch.distributed.ProcessGroup = None,
        avg_group: torch.distributed.ProcessGroup = None,
        raw_loss: Optional[torch.Tensor] = None,
    ):
        """Save the indexer loss for logging.

        Args:
            loss: The loss tensor.
            layer_number: Layer index of the loss, 1-indexed.
            num_layers: The number of total layers.
            reduce_group: The group for reducing the loss.
            avg_group: The group for averaging the loss.
            raw_loss: The unscaled loss, before the indexer loss coefficient is applied.
                Optional so call sites that do not track it (for example fused kernels or
                CSA) keep working; it is appended last to preserve the positional order above.
        """
        # Skip indexer loss logging if layer_number is None.
        if layer_number is None:
            return
        # An activation-recompute replay repeats a forward that already recorded.
        if in_forward_replay():
            return

        tracker = DSAIndexerLossLoggingHelper.tracker
        # Tracker must be at least max(num_layers, layer_number) so hybrid MTP layers
        # (whose layer_number can exceed config.num_layers + config.mtp_num_layers when
        # each MTP depth contains multiple hybrid layers) don't index out of bounds.
        # Standard training has already fixed this capacity. Standalone modules that bypass
        # lifecycle initialization retain lazy growth for backward compatibility.
        needed = max(num_layers, layer_number)
        DSAIndexerLossLoggingHelper.ensure_tracker_size(needed)
        weight = statistics_weight()
        addend = loss.detach() if weight == 1.0 else loss.detach() * weight
        tracker["values"][layer_number - 1] += addend
        loop_round = statistics_round()
        if loop_round is not None:
            # Loop rounds (``forward_statistics_round``): also binned per (round, layer).
            r, rounds = loop_round
            DSAIndexerLossLoggingHelper.round_bins(rounds)[r - 1, layer_number - 1] += addend
            weighted_rounds = DSAIndexerLossLoggingHelper.round_bins(rounds, cp_weighted=True)
            weighted_rounds[r - 1, layer_number - 1].add_(
                addend, alpha=_logging_group_size(reduce_group)
            )
        if raw_loss is not None:
            raw_values = tracker.get("raw_values")
            if raw_values is None and tracker.get("agreed_size") is None:
                # Lazy trackers allocate raw-loss storage on first use. Fixed-capacity trackers
                # own it from initialize_dsa_metric_tracker(), so capture never reallocates.
                raw_values = torch.zeros_like(tracker["values"])
                tracker["raw_values"] = raw_values
            if raw_values is not None:
                # Weighted like the scaled loss, so raw = scaled / coefficient also holds
                # under a per-sample schedule (``forward_statistics_weight``).
                raw_addend = raw_loss.detach() if weight == 1.0 else raw_loss.detach() * weight
                raw_values[layer_number - 1] += raw_addend
                tracker["raw_loss_recorded"] = True
        tracker["reduce_group"] = reduce_group
        tracker["avg_group"] = avg_group
        tracker["requires_dp_cp"] = tracker.get("requires_dp_cp", False) or any(
            _logging_group_size(group) > 1 for group in (reduce_group, avg_group)
        )
        DSAIndexerLossLoggingHelper._accumulate_cp_weighted_loss(
            tracker, layer_number, loss, raw_loss, weight * _logging_group_size(reduce_group)
        )

    @staticmethod
    def save_tail_mass_to_tracker(
        tail_mass_sum: torch.Tensor,
        row_count: torch.Tensor,
        layer_number: int,
        num_layers: int,
        reduce_group: torch.distributed.ProcessGroup = None,
        avg_group: torch.distributed.ProcessGroup = None,
    ):
        """Save a KPool layer's tail mass ``p_E`` for logging, apart from its indexer loss.

        The tracker keeps, per layer, the sum of ``p_E`` over the rows the sparse pool-level
        loss uses and the number of those rows; the logged value is their ratio. Both follow
        the indexer loss's reduction (same groups), whose scale factors cancel in the ratio,
        so the logged value is the row mean over microbatches and CP, DP and TP ranks. Nothing
        here is added into the indexer loss, and nothing synchronizes with the host.

        Args:
            tail_mass_sum: 0-dim sum of ``p_E`` over the rows the loss uses.
            row_count: 0-dim number of those rows.
            layer_number: Layer index of the loss, 1-indexed.
            num_layers: The number of total layers.
            reduce_group: The indexer loss's group for reducing the loss.
            avg_group: The indexer loss's group for averaging the loss.
        """
        if layer_number is None or in_forward_replay():
            return

        tracker = DSAIndexerLossLoggingHelper.tracker
        DSAIndexerLossLoggingHelper.ensure_tracker_size(max(num_layers, layer_number))
        sums, rows = (tracker.get(key) for key in _TAIL_MASS_KEYS)
        if sums is None or rows is None:
            if tracker.get("agreed_size") is not None:
                # Fixed-capacity trackers own this storage from initialize_dsa_metric_tracker(),
                # so capture never reallocates; a tracker built without it records nothing.
                return
            sums = torch.zeros_like(tracker["values"])
            rows = torch.zeros_like(tracker["values"])
            tracker[_TAIL_MASS_KEYS[0]], tracker[_TAIL_MASS_KEYS[1]] = sums, rows
        weight = statistics_weight()
        sums[layer_number - 1].add_(tail_mass_sum.detach().to(sums.dtype), alpha=weight)
        rows[layer_number - 1].add_(row_count.detach().to(rows.dtype), alpha=weight)
        for key, value in zip(_TAIL_MASS_KEYS, (tail_mass_sum, row_count)):
            weighted = DSAIndexerLossLoggingHelper._cp_weighted_buffer(
                tracker, "cp_weighted_" + key
            )
            if weighted is not None:
                weighted[layer_number - 1].add_(
                    value.detach(), alpha=weight * _logging_group_size(reduce_group)
                )
        tracker["tail_mass_recorded"] = True
        tracker["reduce_group"] = reduce_group
        tracker["avg_group"] = avg_group

    @staticmethod
    def round_bins(rounds: int, *, cp_weighted: bool = False) -> torch.Tensor:
        """``tracker["round_values"]``, at least ``[rounds, len(values)]`` (zeros added): the
        losses recorded inside ``forward_statistics_round``, binned per (round, layer)."""
        tracker = DSAIndexerLossLoggingHelper.tracker
        values = tracker["values"]
        key = "cp_weighted_round_values" if cp_weighted else "round_values"
        bins = tracker.get(key)
        if bins is None or bins.shape[0] < rounds or bins.shape[1] < values.shape[0]:
            grown = torch.zeros(
                max(rounds, 0 if bins is None else bins.shape[0]),
                values.shape[0],
                device=values.device,
                dtype=values.dtype,
            )
            if bins is not None:
                grown[: bins.shape[0], : bins.shape[1]] = bins
            tracker[key] = bins = grown
        return bins

    @staticmethod
    def clean_loss_in_tracker(preserve_groups: bool = False):
        """Clear indexer losses, optionally retaining reduction-group metadata.

        ``preserve_groups`` (CUDA Graph replay) keeps writer groups that are already recorded
        but never adds placeholder entries: CP-weighted contributions need no saved groups.
        """
        tracker = DSAIndexerLossLoggingHelper.tracker
        if "values" in tracker:
            tracker["values"].zero_()
        if "raw_values" in tracker:
            tracker["raw_values"].zero_()
        for key in _TAIL_MASS_KEYS:
            if key in tracker:
                tracker[key].zero_()
        if not preserve_groups:
            tracker["reduce_group"] = None
            tracker["avg_group"] = None
        for key in ("values", "raw_values", "round_values", *_TAIL_MASS_KEYS):
            if "cp_weighted_" + key in tracker:
                tracker["cp_weighted_" + key].zero_()
        if not preserve_groups:
            tracker["requires_dp_cp"] = False
            tracker.pop("cp_weighted_incomplete", None)
        if tracker.get("round_values") is not None:
            tracker["round_values"].zero_()

    @staticmethod
    def reduce_loss_in_tracker(
        num_layers: Optional[int] = None,
        dynamic_cp_parent_group: Optional[torch.distributed.ProcessGroup] = None,
        configured_cp_size: Optional[int] = None,
        pp_group: Optional[torch.distributed.ProcessGroup] = None,
        dp_group: Optional[torch.distributed.ProcessGroup] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        loop_rounds: Optional[int] = None,
        gtp_remat_group: Optional[torch.distributed.ProcessGroup] = None,
    ):
        """Collect and reduce the indexer losses across ranks.

        Cross-PP `all_reduce` must be invoked on every rank in the pipeline-parallel group,
        otherwise ranks without any indexer layer would skip the collective and cause a hang.
        Pass `num_layers` to lazily initialize the tracker on such ranks so they participate
        with a zero-filled tensor.

        Args:
            num_layers: Total number of decoder layers; required to lazily initialize the
                tracker on ranks where no indexer layer ran.
            dynamic_cp_parent_group: Stable physical DP x CP group for Dynamic-CP metrics.
                Supplying it on every PP rank makes stages without indexer layers use the
                same reduction domain after the PP reduction.
            configured_cp_size: Configured/static CP width. Dynamic CP accumulates raw local
                token sums, so multiplying by this value before the physical DP x CP average
                preserves the nominal global-batch weighting of static CP-SUM then DP-AVG.
            pp_group: Pipeline-parallel group that owns the language model. Defaults to the
                legacy global process-group registry when not supplied.
            dp_group: Data-parallel group that owns the language model. Used by static CP
                logging and to validate the Dynamic-CP parent domain; defaults to the legacy
                global process-group registry when omitted.
            pg_collection: Language-model process groups. Without a Dynamic-CP parent, selects
                the fixed DP x CP reduction of CP-weighted contributions, which does not depend
                on the order of runtime CP microbatches.
            loop_rounds: The loop's round count: the per-(round, layer) bins (zeros where
                nothing was recorded) are reduced with the same collectives as the values.
                Must be the same on every rank.
            gtp_remat_group: GTP weight-remat group of the language model (``pg_collection.
                gtp_remat`` when omitted). Its ranks each run their own micro-batches, a second
                data dimension beside ``dp_group``, so the metric is also averaged over it
                unless the data-parallel group already spans it (``dp_gtp_remat``, which
                training passes under the GTP-remat grid).
        """
        if pg_collection is not None and dynamic_cp_parent_group is None:
            DSAIndexerLossLoggingHelper._reduce_loss_with_fixed_dp_cp(
                pg_collection, num_layers, pp_group=pp_group, loop_rounds=loop_rounds
            )
            return
        if pg_collection is not None:
            pp_group = pg_collection.pp if pp_group is None else pp_group
            dp_group = pg_collection.dp if dp_group is None else dp_group
            if gtp_remat_group is None:
                gtp_remat_group = getattr(pg_collection, "gtp_remat", None)

        tracker = DSAIndexerLossLoggingHelper.tracker
        if pp_group is None:
            # Legacy callers may omit the collection. Training passes the owning language-model
            # group explicitly so multi-module ranks never consult unrelated global groups.
            pp_group = parallel_state.get_pipeline_model_parallel_group()
        if dynamic_cp_parent_group is not None and (
            configured_cp_size is None or configured_cp_size < 1
        ):
            raise ValueError("configured_cp_size must be positive for Dynamic CP logging.")
        if dynamic_cp_parent_group is not None and torch.distributed.is_initialized():
            parent_size = get_pg_size(dynamic_cp_parent_group)
            if parent_size % configured_cp_size != 0:
                raise ValueError(
                    "Dynamic CP metric parent group size must be divisible by configured_cp_size."
                )
            if dp_group is not None:
                expected_parent_size = get_pg_size(dp_group) * configured_cp_size
                if parent_size != expected_parent_size:
                    raise ValueError(
                        "Dynamic CP metric parent group must span the language-model DP x CP "
                        f"domain (expected size {expected_parent_size}, got {parent_size})."
                    )

        # Standard training has already agreed on a fixed capacity after model construction.
        # Keep lazy PP negotiation as a compatibility path for standalone modules that bypass
        # setup_model_and_optimizer().
        agreed_size = tracker.get("agreed_size")
        if agreed_size is not None:
            if not _tracker_pp_group_matches(tracker, "agreed_size", pp_group):
                raise RuntimeError(
                    "DSA metric tracker cached size belongs to a different PP group."
                )
            size = agreed_size
            if size == 0 and "values" in tracker:
                raise RuntimeError("Zero-capacity DSA metric tracker unexpectedly owns storage.")
        else:
            local_size = tracker["values"].shape[0] if "values" in tracker else (num_layers or 0)
            size_t = torch.tensor(
                [local_size], device=torch.cuda.current_device(), dtype=torch.long
            )
            torch.distributed.all_reduce(size_t, op=torch.distributed.ReduceOp.MAX, group=pp_group)
            size = int(size_t.item())
            if size > 0:
                if "values" not in tracker:
                    tracker["values"] = torch.zeros(size, device=torch.cuda.current_device())
                elif tracker["values"].shape[0] < size:
                    grown = torch.zeros(
                        size, device=tracker["values"].device, dtype=tracker["values"].dtype
                    )
                    grown[: tracker["values"].shape[0]] = tracker["values"]
                    tracker["values"] = grown
                tracker["agreed_size"] = size
                _record_tracker_pp_group(tracker, "agreed_size", pp_group)
        if size == 0:
            return
        if agreed_size is not None:
            values = tracker.get("values")
            if values is None or values.shape[0] != size:
                raise RuntimeError("DSA metric tracker storage does not match its fixed capacity.")
            _check_fixed_raw_storage(tracker, size)
            _check_fixed_tail_mass_storage(tracker, size)
        metric_tensors = [tracker["values"]]
        if DSAIndexerLossLoggingHelper._agree_raw_loss_logging(
            tracker, size, pp_group, lazy=agreed_size is None
        ):
            # Raw losses follow exactly the same reduction path as the scaled losses.
            metric_tensors.append(tracker["raw_values"])
        if DSAIndexerLossLoggingHelper._agree_tail_mass_logging(
            tracker, size, pp_group, lazy=agreed_size is None
        ):
            # The tail-mass sums and row counts take the same path too. Every reduction step
            # scales both alike, so their ratio, the logged row mean, is unaffected.
            metric_tensors.extend(tracker[key] for key in _TAIL_MASS_KEYS)
        if loop_rounds is not None:
            metric_tensors.append(DSAIndexerLossLoggingHelper.round_bins(loop_rounds))

        if dp_group is None and dynamic_cp_parent_group is None:
            # Legacy fallback; explicit process-group collections are preferred.
            dp_group = parallel_state.get_data_parallel_group(with_context_parallel=False)
        # GTP remat ranks each carry their own micro-batches: a second data dimension beside
        # DP (and DP x CP). The groups are orthogonal and of equal size, so averaging over the
        # GTP group after the DP average gives the mean over every rank holding a distinct
        # micro-batch. Skip it when the data group already spans the GTP group.
        data_group = dp_group if dynamic_cp_parent_group is None else dynamic_cp_parent_group
        average_over_gtp_remat = (
            gtp_remat_group is not None
            and get_pg_size(gtp_remat_group) > 1
            and not _group_spans(data_group, gtp_remat_group)
        )
        for values in metric_tensors:
            if dynamic_cp_parent_group is not None:
                torch.distributed.all_reduce(values, group=pp_group)
                values.mul_(configured_cp_size)
                torch.distributed.all_reduce(
                    values, group=dynamic_cp_parent_group, op=torch.distributed.ReduceOp.AVG
                )
            else:
                # Apply static-CP normalization on the PP stage that owns each indexer before
                # broadcasting its layer slots across PP. Empty PP stages have no local group
                # metadata and can safely skip CP because their values are still zero here.
                if tracker.get('reduce_group') is not None:
                    torch.distributed.all_reduce(values, group=tracker.get('reduce_group'))
                if tracker.get('avg_group') is not None:
                    torch.distributed.all_reduce(
                        values, group=tracker['avg_group'], op=torch.distributed.ReduceOp.AVG
                    )
                torch.distributed.all_reduce(values, group=pp_group)
                torch.distributed.all_reduce(
                    values, group=dp_group, op=torch.distributed.ReduceOp.AVG
                )
            if average_over_gtp_remat:
                torch.distributed.all_reduce(
                    values, group=gtp_remat_group, op=torch.distributed.ReduceOp.AVG
                )

    @staticmethod
    def _agree_raw_loss_logging(tracker, size: int, pp_group, lazy: bool) -> bool:
        """Return whether raw indexer losses are reduced and logged for this tracker.

        Raw-loss writers are optional and may be absent from some PP stages, so the decision
        is agreed once across PP and cached, keeping every rank's collectives matched.
        Fixed-capacity raw storage is allocated on every PP rank by
        initialize_dsa_metric_tracker(), so its absence is already a uniform "disabled".
        Runs that never record a raw loss reduce and log nothing new.
        """
        enabled = tracker.get("raw_values_enabled")
        if enabled is None:
            if not lazy and "raw_values" not in tracker:
                enabled = False
            else:
                enabled = bool(tracker.get("raw_loss_recorded", False))
                if torch.distributed.is_initialized():
                    flag = torch.tensor(
                        [int(enabled)], device=torch.cuda.current_device(), dtype=torch.long
                    )
                    torch.distributed.all_reduce(
                        flag, op=torch.distributed.ReduceOp.MAX, group=pp_group
                    )
                    enabled = bool(flag.item())
            tracker["raw_values_enabled"] = enabled
        if not enabled:
            return False
        raw_values = tracker.get("raw_values")
        if raw_values is None or raw_values.shape[0] < size:
            # Only lazy trackers reach this: PP stages without a raw-loss writer join with zeros.
            grown = torch.zeros_like(tracker["values"])
            if raw_values is not None:
                grown[: raw_values.shape[0]] = raw_values
            tracker["raw_values"] = grown
        return True

    @staticmethod
    def _cp_weighted_buffer(tracker, key: str, size: Optional[int] = None):
        """Return a CP-weighted shadow buffer sized like ``values``, growing it when allowed."""
        values = tracker["values"]
        size = values.shape[0] if size is None else size
        buffer = tracker.get(key)
        if buffer is not None and buffer.shape[0] >= size:
            return buffer
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            # Never allocate inside a CUDA Graph capture; the fixed DP x CP reduction rejects
            # the incomplete buffer instead of logging partial values.
            tracker["cp_weighted_incomplete"] = True
            return None
        grown = torch.zeros(size, device=values.device, dtype=values.dtype)
        if buffer is not None:
            grown[: buffer.shape[0]] = buffer
        tracker[key] = grown
        return grown

    @staticmethod
    def _accumulate_cp_weighted_loss(
        tracker, layer_number: int, loss: torch.Tensor, raw_loss, scale: float
    ) -> None:
        """Accumulate contributions weighted by their own CP reduction width.

        ``values`` keeps the writer-group semantics used with explicit language-model groups
        and Dynamic CP. These shadow buffers let the fixed DP x CP reduction produce the same
        logical-sample mean regardless of the order of runtime CP microbatches.
        """
        for key, value in (("cp_weighted_values", loss), ("cp_weighted_raw_values", raw_loss)):
            if value is None:
                continue
            buffer = DSAIndexerLossLoggingHelper._cp_weighted_buffer(tracker, key)
            if buffer is not None:
                buffer[layer_number - 1].add_(value.detach(), alpha=scale)

    @staticmethod
    def _reduce_loss_with_fixed_dp_cp(
        pg_collection: ProcessGroupCollection,
        num_layers: Optional[int] = None,
        pp_group: Optional[torch.distributed.ProcessGroup] = None,
        loop_rounds: Optional[int] = None,
    ) -> None:
        """Reduce CP-weighted indexer metrics over the fixed DP x CP domain.

        Each contribution was weighted by its CP reduction width when recorded, so summing over
        the fixed DP x CP group (and GTP-remat replicas) and dividing by the contributing ranks
        gives the same logical-sample mean for static CP, runtime CP and any microbatch order.
        """
        tracker = DSAIndexerLossLoggingHelper.tracker
        if pp_group is None:
            pp_group = pg_collection.pp
        # Legacy migration fallback for callers whose pg_collection carries no PP group.
        if pp_group is None:
            pp_group = parallel_state.get_pipeline_model_parallel_group()
        dp_cp_group = getattr(pg_collection, "dp_cp", None)
        if dp_cp_group is None:
            cp_group = getattr(pg_collection, "cp", None)
            dynamic_cp_groups = getattr(pg_collection, "dynamic_cp", None) or {}
            if (
                tracker.get("requires_dp_cp", False)
                or _logging_group_size(cp_group) > 1
                or any(_logging_group_size(group) > 1 for group in dynamic_cp_groups.values())
            ):
                raise ValueError("DSA indexer logging with CP requires a fixed dp_cp process group")
            dp_cp_group = pg_collection.dp
            if dp_cp_group is None:
                raise ValueError("DSA indexer logging requires a dp or dp_cp process group")
        if tracker.get("cp_weighted_incomplete", False):
            raise RuntimeError(
                "Fixed DP x CP DSA logging requires CP-weighted tracker storage allocated before "
                "CUDA Graph capture."
            )
        agreed_size = tracker.get("agreed_size")
        if agreed_size is not None:
            if not _tracker_pp_group_matches(tracker, "agreed_size", pp_group):
                raise RuntimeError(
                    "DSA metric tracker cached size belongs to a different PP group."
                )
            size = agreed_size
            if size > 0 and (tracker.get("values") is None or tracker["values"].shape[0] != size):
                raise RuntimeError("DSA metric tracker storage does not match its fixed capacity.")
        else:
            local_size = tracker["values"].shape[0] if "values" in tracker else (num_layers or 0)
            size_t = torch.tensor(
                [local_size], device=torch.cuda.current_device(), dtype=torch.long
            )
            torch.distributed.all_reduce(size_t, op=torch.distributed.ReduceOp.MAX, group=pp_group)
            size = int(size_t.item())
            if size > 0:
                DSAIndexerLossLoggingHelper.ensure_tracker_size(size)
                tracker["agreed_size"] = size
                _record_tracker_pp_group(tracker, "agreed_size", pp_group)
        if size == 0:
            return
        metric_keys = [("values", "cp_weighted_values")]
        if DSAIndexerLossLoggingHelper._agree_raw_loss_logging(
            tracker, size, pp_group, lazy=agreed_size is None
        ):
            metric_keys.append(("raw_values", "cp_weighted_raw_values"))
        if DSAIndexerLossLoggingHelper._agree_tail_mass_logging(
            tracker, size, pp_group, lazy=agreed_size is None
        ):
            metric_keys.extend((key, "cp_weighted_" + key) for key in _TAIL_MASS_KEYS)
        pairs = [
            (tracker[target], DSAIndexerLossLoggingHelper._cp_weighted_buffer(tracker, key, size))
            for target, key in metric_keys
        ]
        if loop_rounds is not None:
            pairs.append(
                (
                    DSAIndexerLossLoggingHelper.round_bins(loop_rounds),
                    DSAIndexerLossLoggingHelper.round_bins(loop_rounds, cp_weighted=True),
                )
            )
        contributing_ranks = get_pg_size(dp_cp_group)
        gtp_remat_group = getattr(pg_collection, "gtp_remat", None)
        gtp_reduction = (
            gtp_remat_group is not None
            and get_pg_size(gtp_remat_group) > 1
            and not _group_spans(dp_cp_group, gtp_remat_group)
        )
        if gtp_reduction:
            contributing_ranks *= get_pg_size(gtp_remat_group)
        for target, weighted in pairs:
            torch.distributed.all_reduce(weighted, group=pp_group)
            torch.distributed.all_reduce(
                weighted, group=dp_cp_group, op=torch.distributed.ReduceOp.SUM
            )
            if gtp_reduction:
                torch.distributed.all_reduce(
                    weighted, group=gtp_remat_group, op=torch.distributed.ReduceOp.SUM
                )
            target.copy_(weighted / contributing_ranks)

    @staticmethod
    def _agree_tail_mass_logging(tracker, size: int, pp_group, lazy: bool) -> bool:
        """Return whether KPool tail masses are reduced and logged for this tracker.

        Only trainable KPool layers write a tail mass, and some PP stages may have none, so
        the decision is agreed once across PP and cached, like the raw-loss decision.
        Fixed-capacity tail-mass storage exists on every PP rank, so its absence is already a
        uniform "disabled". Runs that never record a tail mass reduce and log nothing new.
        """
        enabled = tracker.get("tail_mass_enabled")
        if enabled is None:
            if not lazy and any(key not in tracker for key in _TAIL_MASS_KEYS):
                enabled = False
            else:
                enabled = bool(tracker.get("tail_mass_recorded", False))
                if torch.distributed.is_initialized():
                    flag = torch.tensor(
                        [int(enabled)], device=torch.cuda.current_device(), dtype=torch.long
                    )
                    torch.distributed.all_reduce(
                        flag, op=torch.distributed.ReduceOp.MAX, group=pp_group
                    )
                    enabled = bool(flag.item())
            tracker["tail_mass_enabled"] = enabled
        if not enabled:
            return False
        for key in _TAIL_MASS_KEYS:
            storage = tracker.get(key)
            if storage is None or storage.shape[0] < size:
                # Only lazy trackers reach this: PP stages without a writer join with zeros.
                grown = torch.zeros_like(tracker["values"])
                if storage is not None:
                    grown[: storage.shape[0]] = storage
                tracker[key] = grown
        return True

    @staticmethod
    def _track_tail_mass(writer, wandb_writer, total_loss_dict, iteration: int) -> None:
        """Log the reduced KPool tail mass ``p_E``: per layer, and averaged over layers.

        A layer's value is its row mean of ``p_E``. Layers without rows (skip layers, layers
        without a trainable KPool indexer) are left out of both. The average over layers goes
        to ``total_loss_dict`` and the writers as "indexer tail mass"; the writers also get
        "indexer tail mass layer N". The loss scale does not apply: the value is a ratio.
        """
        tracker = DSAIndexerLossLoggingHelper.tracker
        sums, rows = (tracker[key] for key in _TAIL_MASS_KEYS)
        has_rows = rows > 0
        per_layer = torch.where(
            has_rows, sums / torch.where(has_rows, rows, torch.ones_like(rows)), 0.0
        )
        num_layers_with_rows = has_rows.sum().clamp_min(1).to(per_layer.dtype)
        avg_tail_mass = (per_layer * has_rows).sum() / num_layers_with_rows

        if total_loss_dict is not None:
            if "indexer tail mass" in total_loss_dict:
                total_loss_dict["indexer tail mass"] += avg_tail_mass
            else:
                total_loss_dict["indexer tail mass"] = avg_tail_mass
        if writer is None and wandb_writer is None:
            return
        logged = {"indexer tail mass": avg_tail_mass}
        for layer_index, (value, present) in enumerate(zip(per_layer.tolist(), has_rows.tolist())):
            if present:
                logged[f"indexer tail mass layer {layer_index + 1}"] = value
        if writer is not None:
            for name, value in logged.items():
                writer.add_scalar(name, value, iteration)
        if wandb_writer is not None:
            wandb_writer.log(logged, iteration)

    @staticmethod
    def track_indexer_metrics(
        loss_scale: float,
        iteration: int,
        writer,
        wandb_writer=None,
        total_loss_dict=None,
        per_layer_logging: bool = False,
        num_layers: Optional[int] = None,
        num_indexer_layers: Optional[int] = None,
        preserve_groups: bool = False,
        dynamic_cp_parent_group: Optional[torch.distributed.ProcessGroup] = None,
        configured_cp_size: Optional[int] = None,
        pp_group: Optional[torch.distributed.ProcessGroup] = None,
        dp_group: Optional[torch.distributed.ProcessGroup] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        loop_rounds: Optional[int] = None,
    ):
        """Track the sparse attention indexer metrics for logging.

        Args:
            loss_scale: Scale factor for the loss.
            iteration: Current training iteration.
            writer: TensorBoard writer.
            wandb_writer: Weights & Biases writer.
            total_loss_dict: Dictionary to accumulate total losses.
            per_layer_logging: Whether to log per-layer losses.
            num_layers: Total decoder layer count used to initialize empty PP ranks.
            num_indexer_layers: Number of indexer executions contributing to the
                metric. Repeated MTP executions may share one tracker slot. Defaults
                to the tracker size when every tracked layer executes once.
            preserve_groups: Keep reduction groups after logging for CUDA Graph runs.
            dynamic_cp_parent_group: Stable physical DP x CP group used by every PP rank
                when Dynamic CP is enabled.
            configured_cp_size: Configured/static CP width used to normalize Dynamic-CP
                raw local token sums.
            pp_group: Pipeline-parallel group that owns the language model.
            dp_group: Data-parallel group that owns the language model.
            loop_rounds: The loop's round count (``R_max``) for a depth-recurrent model: also
                log ``"indexer loss round {r}"`` (round ``r``'s bins, normalized like
                ``"indexer loss"``) to the writers. Must be the same on every rank.
        """
        # A bare process-group collection selects the fixed DP x CP reduction. Explicit
        # language-model groups keep the writer-group and Dynamic-CP parent reductions.
        use_fixed_dp_cp = (
            pg_collection is not None
            and dynamic_cp_parent_group is None
            and pp_group is None
            and dp_group is None
        )
        if pg_collection is not None:
            pp_group = pg_collection.pp if pp_group is None else pp_group
            dp_group = pg_collection.dp if dp_group is None else dp_group
        reduce_kwargs = {"pg_collection": pg_collection} if use_fixed_dp_cp else {}
        gtp_remat_group = getattr(pg_collection, "gtp_remat", None)

        DSAIndexerLossLoggingHelper.reduce_loss_in_tracker(
            num_layers=num_layers,
            dynamic_cp_parent_group=dynamic_cp_parent_group,
            configured_cp_size=configured_cp_size,
            pp_group=pp_group,
            dp_group=dp_group,
            **reduce_kwargs,
            # Only pass the loop and GTP keywords when set: keeps the pre-loop call shape.
            **({} if loop_rounds is None else {"loop_rounds": loop_rounds}),
            **({} if gtp_remat_group is None else {"gtp_remat_group": gtp_remat_group}),
        )
        tracker = DSAIndexerLossLoggingHelper.tracker
        if "values" not in tracker:
            return

        indexer_loss_values = tracker["values"] * loss_scale
        if num_indexer_layers is None:
            num_indexer_layers = indexer_loss_values.shape[0]

        # Average across actual indexer executions. Layers without an indexer contribute
        # zero, while repeated MTP accumulates multiple executions in one tracker slot.
        avg_indexer_loss = indexer_loss_values.sum() / max(num_indexer_layers, 1)

        # Log average loss
        if total_loss_dict is not None:
            if "indexer loss" in total_loss_dict:
                total_loss_dict["indexer loss"] += avg_indexer_loss
            else:
                total_loss_dict["indexer loss"] = avg_indexer_loss

        if writer is not None:
            writer.add_scalar("indexer loss", avg_indexer_loss, iteration)

        if wandb_writer is not None:
            wandb_writer.log({"indexer loss": avg_indexer_loss}, iteration)

        raw_values = tracker.get("raw_values")
        if tracker.get("raw_values_enabled", False) and raw_values is not None:
            # Unscaled indexer loss (before the indexer loss coefficient), averaged as above.
            avg_raw_indexer_loss = (raw_values * loss_scale).sum() / max(num_indexer_layers, 1)
            if total_loss_dict is not None:
                if "indexer raw loss" in total_loss_dict:
                    total_loss_dict["indexer raw loss"] += avg_raw_indexer_loss
                else:
                    total_loss_dict["indexer raw loss"] = avg_raw_indexer_loss
            if writer is not None:
                writer.add_scalar("indexer raw loss", avg_raw_indexer_loss, iteration)
            if wandb_writer is not None:
                wandb_writer.log({"indexer raw loss": avg_raw_indexer_loss}, iteration)

        if tracker.get("tail_mass_enabled", False) and all(
            tracker.get(key) is not None for key in _TAIL_MASS_KEYS
        ):
            DSAIndexerLossLoggingHelper._track_tail_mass(
                writer, wandb_writer, total_loss_dict, iteration
            )

        if loop_rounds is not None:
            # Writers only: total_loss_dict keeps its keys.
            bins = tracker["round_values"][:loop_rounds] * loss_scale
            for r in range(loop_rounds):
                key = f"indexer loss round {r + 1}"
                value = bins[r].sum() / max(num_indexer_layers, 1)
                if writer is not None:
                    writer.add_scalar(key, value, iteration)
                if wandb_writer is not None:
                    wandb_writer.log({key: value}, iteration)

        DSAIndexerLossLoggingHelper.clean_loss_in_tracker(preserve_groups=preserve_groups)


def resolve_dsa_metric_pg_collection(
    pg_collection: Optional[Union[ProcessGroupCollection, MultiModuleProcessGroupCollection]],
    *,
    schedule_pg_collection: Optional[
        Union[ProcessGroupCollection, MultiModuleProcessGroupCollection]
    ] = None,
) -> Tuple[bool, Optional[ProcessGroupCollection]]:
    """Resolve the language-model process groups used for DSA metric collection.

    Args:
        pg_collection: Process groups associated with the model passed by the caller.
            Full-iteration CUDA Graph callers may pass a multi-module collection here.
        schedule_pg_collection: Optional schedule-wide process groups. A multi-module
            collection here is authoritative for deciding whether this rank owns the
            language model.

    Returns:
        A pair ``(should_track, metric_pg_collection)``. ``should_track`` is false only
        when a multi-module collection explicitly says this rank does not own a language
        model. ``metric_pg_collection`` is the owning language model's collection, or the
        model collection for a single-module caller. In particular, ``(True, None)`` means
        that a legacy caller should use the global process-group registry, while
        ``(False, None)`` means this rank must skip DSA metric collection.
    """
    metric_pg_collection = (
        schedule_pg_collection
        if isinstance(schedule_pg_collection, MultiModuleProcessGroupCollection)
        else pg_collection
    )
    if isinstance(metric_pg_collection, MultiModuleProcessGroupCollection):
        if not metric_pg_collection.has_language_model():
            return False, None
        return True, metric_pg_collection.get_language_model_collection()
    return True, pg_collection


def get_dsa_metric_tracker_size(model) -> int:
    """Return the local tracker size required by active DSA/CSA writers in this model."""
    if isinstance(model, (list, tuple)):
        required_size = 0
        model_chunks = model
    else:
        required_size = 0
        model_chunks = (model,)
    for model_chunk in model_chunks:
        for module in model_chunk.modules():
            if not getattr(module, "logs_dsa_indexer_loss", False):
                continue
            config = getattr(module, "config", None)
            if (
                config is not None
                and hasattr(config, "dsa_indexer_loss_coeff")
                and (config.dsa_indexer_loss_coeff or 0.0) <= 0
            ):
                continue
            layer_number = getattr(module, "layer_number", None)
            if layer_number is not None:
                required_size = max(required_size, layer_number)
            if config is not None:
                required_size = max(required_size, config.num_layers + (config.mtp_num_layers or 0))
    return required_size


def initialize_dsa_metric_tracker(
    model,
    pg_collection: Optional[
        Union[ProcessGroupCollection, MultiModuleProcessGroupCollection]
    ] = None,
) -> int:
    """Initialize fixed DSA tracker storage for one model lifecycle.

    Args:
        model: Local model chunk or chunks whose DSA/CSA writers may run.
        pg_collection: Model- or schedule-level process groups. Multi-module collections
            select their language-model collection; legacy callers may pass ``None``.

    Returns:
        The PP-agreed fixed capacity, or zero when this rank has no language model or the
        language-model PP group contains no DSA/CSA metric writers. Zero is also finalized,
        so a later metric write reports an invalid model scan instead of renegotiating.
    """
    should_track, metric_pg_collection = resolve_dsa_metric_pg_collection(pg_collection)
    if not should_track:
        return 0

    pp_group = metric_pg_collection.pp if metric_pg_collection is not None else None
    tracker = DSAIndexerLossLoggingHelper.tracker
    local_required_size = get_dsa_metric_tracker_size(model)
    if (
        torch.distributed.is_initialized()
        and pp_group is None
        and parallel_state.model_parallel_is_initialized()
    ):
        # Legacy callers may omit the collection. Internal capture paths pass the owning
        # language-model process-group collection explicitly.
        pp_group = parallel_state.get_pipeline_model_parallel_group()

    agreed_size = tracker.get("agreed_size")
    if agreed_size is not None:
        if not _tracker_pp_group_matches(tracker, "agreed_size", pp_group):
            raise RuntimeError("DSA metric tracker was initialized with a different PP group.")
        if local_required_size > agreed_size:
            raise RuntimeError(
                "DSA metric tracker fixed capacity is smaller than the model's required "
                f"layer index (capacity: {agreed_size}, required: {local_required_size})."
            )
        values = tracker.get("values")
        if agreed_size > 0 and (values is None or values.shape[0] != agreed_size):
            raise RuntimeError("DSA metric tracker storage does not match its fixed capacity.")
        if agreed_size == 0 and values is not None:
            raise RuntimeError("Zero-capacity DSA metric tracker unexpectedly owns storage.")
        _check_fixed_raw_storage(tracker, agreed_size)
        _check_fixed_tail_mass_storage(tracker, agreed_size)
        return agreed_size

    if torch.distributed.is_initialized():
        size_tensor = torch.tensor(
            [local_required_size], device=torch.cuda.current_device(), dtype=torch.long
        )
        torch.distributed.all_reduce(size_tensor, op=torch.distributed.ReduceOp.MAX, group=pp_group)
        local_required_size = int(size_tensor.item())

    size = local_required_size
    if any(key in tracker for key in ("values", "raw_values") + _TAIL_MASS_KEYS):
        raise RuntimeError("DSA metric tracker must be initialized before its first metric write.")
    if size > 0:
        tracker["values"] = torch.zeros(size, device=torch.cuda.current_device())
        # Optional raw-loss and KPool tail-mass storage share the fixed capacity, so CUDA
        # Graph captures of their writers also keep a stable address.
        tracker["raw_values"] = torch.zeros(size, device=torch.cuda.current_device())
        for key in _TAIL_MASS_KEYS:
            tracker[key] = torch.zeros(size, device=torch.cuda.current_device())
        for key in ("values", "raw_values", *_TAIL_MASS_KEYS):
            tracker["cp_weighted_" + key] = torch.zeros_like(tracker["values"])
        chunks = model if isinstance(model, (list, tuple)) else [model]
        rounds = max(
            (
                getattr(module.config, "loop_iterations", 0) or 0
                for chunk in chunks
                for module in chunk.modules()
                if getattr(getattr(module, "config", None), "loop_architecture", "none") != "none"
            ),
            default=0,
        )
        if rounds:
            DSAIndexerLossLoggingHelper.round_bins(rounds)
            DSAIndexerLossLoggingHelper.round_bins(rounds, cp_weighted=True)

    tracker["agreed_size"] = size
    _record_tracker_pp_group(tracker, "agreed_size", pp_group)
    return size
