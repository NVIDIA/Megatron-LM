# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check the parameter norm setup of one optimizer factory call on all construction peers."""

from collections import defaultdict

import torch.distributed as dist

from .param_norm_constraints import ParamNormRecipe, collect_param_norm_constraints

_ERROR_TYPES = (ValueError, TypeError, NotImplementedError, RuntimeError)


class ParamNormCheck:
    """One coordinated setup check per ``get_megatron_optimizer`` call.

    All construction peers (``process_group``) enter the same collectives. ``_get_param_groups``
    exchanges whether any peer has a recipe, so peers without one still join, and raises errors
    recorded so far on every peer. Once all optimizers exist, ``validate`` raises the first
    recorded error or failed check on every peer:

    - each selected parameter has exactly one DistributedOptimizer owner;
    - for each optimizer and group, every expected peer reports the same ordered entries (an
      empty report is data), and no stub peer skips a reduction that an active peer schedules;
    - per embedding group, the trainable shared-embedding copies have the same rules.

    Tied copies use the model's ``embd_group`` or the optimizer's ``pg_collection.embd``.
    When both identify a group, their member ranks must agree. An active tied group must lie
    inside the construction group, as must groups that reduce or replicate constrained vectors.
    Vocabulary partitions hold distinct rows and are compared within the construction group.
    """

    def __init__(
        self, model_chunks, recipe: ParamNormRecipe | None, pg_collection, process_group
    ) -> None:
        self.model_chunks = model_chunks
        self.recipe = recipe
        self.pg_collection = pg_collection
        self.process_group = process_group
        self.required = False
        self.error: tuple[type, str] | None = None
        self._cause: Exception | None = None
        self._optimizer_records = []

    def record_error(self, error: Exception) -> None:
        """Keep the first local error for every peer to raise.

        Peers raise it as the first ``_ERROR_TYPES`` class in its MRO, or else as ValueError.
        """
        if self.error is None:
            kind = next((t for t in type(error).__mro__ if t in _ERROR_TYPES), ValueError)
            self.error, self._cause = (kind, str(error)), error

    def record_distributed_optimizer(self, plan, data_parallel_group, *, stub: bool) -> None:
        """Record the plan, DP group and stub status so peers can compare optimizers in order."""
        self._optimizer_records.append((plan, data_parallel_group, stub))

    def exchange_state(self) -> tuple:
        """Return what ``_get_param_groups`` sends with the parameter-group keys."""
        return dist.get_rank(), self.recipe is not None, self.error

    def merge_exchange(self, states) -> None:
        """Agree to validate if any peer has a recipe, and raise errors recorded by now."""
        states = [state for state in states if state is not None]
        self.required |= any(has_recipe for _, has_recipe, _ in states)
        _raise_first_error([(rank, error) for rank, _, error in states], self._cause)

    def validate(self) -> None:
        """Raise the same error on every construction peer if any peer's setup is invalid."""
        if not self.required:
            return
        tables, tied = {}, None
        if self.error is None:
            try:
                constraints = []
                if self.recipe is not None:
                    constraints = collect_param_norm_constraints(self.model_chunks, self.recipe)
                self._check_owners(constraints)
                tables, tied = self._tables(), self._tied_report(constraints)
            except Exception as error:  # Peers wait for this rank in the gather below.
                self.record_error(error)
        reports = [None] * dist.get_world_size(self.process_group)
        report = (dist.get_rank(), self.error, tables, tied)
        dist.all_gather_object(reports, report, group=self.process_group)
        _raise_first_error([(rank, error) for rank, error, _, _ in reports], self._cause)
        domain = dist.get_process_group_ranks(self.process_group or dist.group.WORLD)
        _compare(reports, set(domain))

    def _check_owners(self, constraints) -> None:
        owners = defaultdict(int)
        for plan, _, _ in self._optimizer_records:
            for entry in plan.entries if plan is not None else ():
                owners[entry.constraint.parameter] += 1
        for constraint in constraints:
            if owners[constraint.parameter] != 1:
                raise ValueError(
                    f"{constraint.name} has a norm constraint, so exactly one "
                    f"DistributedOptimizer must own it; found {owners[constraint.parameter]}"
                )

    def _tables(self) -> dict:
        """Map (kind, optimizer index, group) to members, stub status and scheduled rows."""
        tables = {}
        full_dp = self.pg_collection.dp_cp or self.pg_collection.dp

        def rows(kind, optimizer_index, group, stub=False):
            key = (kind, optimizer_index, group.group_name)
            if key not in tables:
                tables[key] = (tuple(dist.get_process_group_ranks(group)), stub, [])
            return tables[key][2]

        for optimizer_index, (plan, dp_group, stub) in enumerate(self._optimizer_records):
            if dp_group.size() > 1:
                rows("reduction", optimizer_index, dp_group, stub)  # Report even when empty.
            for entry in plan.entries if plan is not None else ():
                name, rule = entry.constraint.name, entry.constraint.validation_key()
                for index, group in enumerate(entry.reduction_groups):
                    if group.size() > 1:
                        rows("reduction", optimizer_index, group).append(
                            (name, rule, index, entry.square_sums.numel())
                        )
                for kind, groups in (
                    ("replica", entry.replica_groups),
                    ("partition", entry.partition_groups),
                ):
                    for group in groups:
                        rows(kind, optimizer_index, group).append((name, rule))
                # Ranks of other distributed-optimizer instances hold copies of this shard.
                if full_dp is not None and full_dp.size() > dp_group.size():
                    rows("replica", optimizer_index, full_dp).append((name, rule))
        return tables

    def _tied_report(self, constraints):
        """Return the embedding group and the rule of each trainable tied copy, or None.

        A copy the recipe skips reports None. A frozen copy, such as a distillation teacher's,
        is not updated and is left out. A copy with a rule needs a known embedding group.
        """
        constrained = {c.parameter: c for c in constraints}
        copies = dict.fromkeys(
            param
            for chunk in self.model_chunks
            for param in chunk.parameters()
            if param.requires_grad and getattr(param, "shared_embedding", False)
        )
        if not copies:
            return None
        model_groups = _model_embedding_groups(self.model_chunks, copies)
        embd = self.pg_collection.embd
        groups = set(model_groups.values())
        if embd is not None:
            groups.add(embd)
        else:
            for param in copies:
                if param in constrained and param not in model_groups:
                    name = constrained[param].name
                    raise ValueError(
                        f"Cannot find the embedding group of the tied copy {name}. "
                        "Pass get_megatron_optimizer a pg_collection with embd"
                    )
            copies = model_groups
        # Tied rules are compared on the construction group. Only the endpoint ranks matter.
        memberships = {tuple(sorted(dist.get_process_group_ranks(group))) for group in groups}
        if len(memberships) > 1:
            raise ValueError(
                f"Tied embedding groups disagree on member ranks: {sorted(memberships)}"
            )
        if not memberships:
            return None
        rules = [constrained[p].validation_key() if p in constrained else None for p in copies]
        return memberships.pop(), sorted(rules, key=repr)


def _model_embedding_groups(model_chunks, copies):
    """Return the innermost model embedding group known for each trainable tied copy."""
    groups = {}
    for chunk in model_chunks:
        for module in chunk.modules():  # Outer modules come first, so the innermost holder wins.
            group = getattr(module, "embd_group", None)
            if group is not None:
                groups.update((param, group) for param in module.parameters() if param in copies)
    return groups


def _raise_first_error(errors, cause: Exception | None) -> None:
    """Raise the first recorded error, chained to the original exception on its own rank."""
    for rank, error in errors:
        if error is not None:
            kind, message = error
            original = cause if rank == dist.get_rank() else None
            raise kind(f"Parameter norm setup failed on rank {rank}: {message}") from original


def _compare(reports, domain: set[int]) -> None:
    """Raise if a group misses a peer, differs, or leaves the domain with an entry or rule.

    A tied copy without a rule reports None, which must match its peers but may leave the domain.
    """
    by_key = defaultdict(list)
    for rank, _, tables, tied in reports:
        for key, value in tables.items():
            by_key[key].append((rank, value))
        if tied is not None:
            members, rules = tied
            by_key[("tied", -1, members)].append((rank, (members, False, rules)))
    for key in sorted(by_key, key=repr):
        kind, optimizer_index, _ = key
        participants = by_key[key]
        expected = set(participants[0][1][0])
        group = f"{kind} group {sorted(expected)}"
        if optimizer_index >= 0:
            group += f" of DistributedOptimizer {optimizer_index}"
        if kind == "partition":
            expected &= domain
        elif not expected <= domain:
            if all(row is None for _, (_, _, rows) in participants for row in rows):
                continue  # No peer here schedules work on this group or ties a rule through it.
            raise ValueError(
                f"Parameter norm {group} extends outside the optimizer construction group "
                f"{sorted(domain)}; pass a param_group_process_group that contains it"
            )
        reported = {rank for rank, _ in participants}
        if reported != expected:
            raise ValueError(
                f"Parameter norm plans differ in {group}: ranks {sorted(expected - reported)} "
                f"did not report the plan that ranks {sorted(reported)} reported"
            )
        stubs = [rank for rank, (_, stub, _) in participants if stub]
        active = [(rank, rows) for rank, (_, stub, rows) in participants if not stub]
        if stubs and any(rows for _, rows in active):
            raise ValueError(
                f"Parameter norm {group}: the stub optimizer on rank {stubs[0]} would skip "
                "reductions that its peers schedule"
            )
        for rank, rows in active[1:]:
            if rows != active[0][1]:
                raise ValueError(
                    f"Parameter norm plans differ in {group}: rank {active[0][0]} has "
                    f"{active[0][1]}, rank {rank} has {rows}"
                )
