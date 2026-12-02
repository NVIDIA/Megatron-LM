# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Per-tensor gradient clipping (``OptimizerConfig.clip_grad_granularity='tensor'``)."""

import logging
from typing import Dict, Iterable, Iterator, List, NamedTuple, Optional, Tuple

import torch

from ..dist_checkpointing.mapping import ShardedObject
from ..process_groups_config import ProcessGroupCollection
from ..tensor_parallel import param_is_not_gtp_duplicate, param_is_not_tensor_parallel_duplicate
from ..utils import get_pg_rank, get_pg_size, log_single_rank
from .optimizer import GRAD_CLIP_TENSOR_ATTR, MegatronOptimizer
from .optimizer_config import OptimizerConfig

logger = logging.getLogger(__name__)
MAX = torch.distributed.ReduceOp.MAX


def tag_tensors_for_grad_clip(param_groups: Iterable[dict]) -> List[int]:
    """Number the tensors of ``param_groups`` per domain (dense, expert), in their order.

    They are the tensors the clip covers: the matrices of the emerging optimizer, each owned
    whole by one data-parallel rank. A fused attention weight (``is_qkv``) is one tensor per
    entry of its ``qkv_split_shapes``: its query, its key and its value rows. Runs before the
    optimizers are built, because they copy the tag to their own parameters. Returns the
    number of dense and of expert tensors.
    """
    num_tensors = [0, 0]
    for group in param_groups:
        for param in group['params']:
            domain = int(not getattr(param, 'allreduce', True))
            shapes = tuple(param.qkv_split_shapes) if getattr(param, 'is_qkv', False) else ()
            setattr(param, GRAD_CLIP_TENSOR_ATTR, (domain, num_tensors[domain], shapes))
            num_tensors[domain] += max(len(shapes), 1)
    return num_tensors


def _leaf_optimizers(optimizer: MegatronOptimizer) -> Iterator[MegatronOptimizer]:
    """The optimizers that hold parameters, below any chain."""
    if hasattr(optimizer, 'chained_optimizers'):
        for child in optimizer.chained_optimizers:
            yield from _leaf_optimizers(child)
    elif not getattr(optimizer, 'is_stub_optimizer', False):
        yield optimizer


class _Domain(NamedTuple):
    """The dense or the expert tensors of this rank's model."""

    name: str
    span: slice  # its tensors in the vector of all tensors
    groups: list  # the groups that split a tensor into shards, those of one rank left out
    owners: Optional[torch.distributed.ProcessGroup]  # one rank of it owns a tensor
    place: Tuple[tuple, tuple]  # shape and offset of its checkpoint object
    writer: int  # 0 on the shard rank that writes the object


class TensorGradClipper:
    """Clips the gradient of every tagged tensor by the norm of that whole tensor.

    One data-parallel rank owns such a tensor, so only the groups that shard it take part:
    each rank takes the squared norm of its shard, counted once per element by the rules of
    the global norm, and the sums run over the tensor's TP and GTP groups. No collective runs
    on the data-parallel group. Parameters without the tag are not touched. The rows of a
    fused attention weight go to its query, key or value tensor, each with a coefficient of
    its own.

    Two groups that add the same numbers may round differently, so after the last sum the
    maximum is taken over the groups before it: every rank that holds a shard or a replica of
    a tensor ends with the same bits and applies one coefficient.

    The first ``clip_grad_tensor_warmup_steps`` steps only feed a moving average of each
    tensor's norm and leave the clip to the global norm. After them the global clip no longer
    applies to these tensors (the other parameters keep it): one whose norm exceeds
    ``clip_grad_tensor_ratio`` times its average is scaled down to that bound, and the average
    follows the norm it was clipped to.
    """

    def __init__(
        self,
        optimizer: MegatronOptimizer,
        config: OptimizerConfig,
        pg_collection: ProcessGroupCollection,
        num_tensors: List[int],
    ) -> None:
        self.ratio = config.clip_grad_tensor_ratio
        self.beta = config.clip_grad_tensor_ema_beta
        self.warmup_steps = config.clip_grad_tensor_warmup_steps
        self.steps = 0
        pg = pg_collection
        tp, gtp = pg.tp, getattr(pg, 'gtp_remat', None)
        expert_tp, expert_gtp = getattr(pg, 'expt_tp', tp), getattr(pg, 'expt_gtp_remat', None)
        shard_groups = ((tp, gtp), (expert_tp, expert_gtp))
        if get_pg_size(pg.pp) > 1:
            raise NotImplementedError(
                "Per-tensor gradient clipping does not support pipeline parallelism: tensors "
                "are numbered per stage, and its state is one per model."
            )
        ep, total = getattr(pg, 'ep', None), sum(num_tensors)
        places = (((1,), (0,)), ((get_pg_size(ep),), (get_pg_rank(ep),)))
        spans = (slice(0, num_tensors[0]), slice(num_tensors[0], total))
        owners = (pg.dp_cp, getattr(pg, 'expt_dp', None))
        self._domains = [
            _Domain(
                name,
                spans[d],
                [g for g in shard_groups[d] if get_pg_size(g) > 1],
                owners[d],
                places[d],
                get_pg_rank(shard_groups[d][0]) * get_pg_size(shard_groups[d][1])
                + get_pg_rank(shard_groups[d][1]),
            )
            for d, name in enumerate(('dense', 'expert'))
            if num_tensors[d] > 0
        ]

        # Per parameter its first tensor in `tensors`, and for a fused weight a mask
        # [part, row] of the rows of each part. Masks select where 0 / 1 factors would
        # multiply: what is not finite stays in its part, and a replica of it adds nothing.
        self._params, self._first, self._parts = [], [], {}
        counted, tensors = [], []
        for leaf in _leaf_optimizers(optimizer):
            for param in leaf.get_parameters():
                tag = getattr(param, GRAD_CLIP_TENSOR_ATTR, None)
                if tag is None:
                    continue
                domain, index, shapes = tag
                if shapes:
                    # The parts repeat down the rows of the whole weight; a GTP shard is a
                    # block of those rows and may start inside a part.
                    rows = torch.arange(param.shape[0])
                    if getattr(param, 'is_gtp_weight_remat', False):
                        rows += get_pg_rank(shard_groups[domain][1]) * param.shape[0]
                    part = torch.bucketize(
                        rows % sum(shapes), torch.tensor(shapes).cumsum(0), right=True
                    )
                    one_hot = torch.nn.functional.one_hot(part, len(shapes)).T
                    self._parts[len(self._params)] = one_hot.to(param.device, torch.bool)
                self._first.append(len(tensors))
                self._params.append(param)
                first = domain * num_tensors[0] + index
                tensors.extend(range(first, first + max(len(shapes), 1)))
                unique = param_is_not_tensor_parallel_duplicate(
                    param, tp_group=tp, expert_tp_group=expert_tp
                ) and param_is_not_gtp_duplicate(param, gtp_group=gtp, expert_gtp_group=expert_gtp)
                counted.extend([unique] * max(len(shapes), 1))
        assert len(set(tensors)) == len(tensors), "a tensor is held twice on this rank"

        device = self._params[0].device if self._params else torch.device('cuda')
        self._counted = torch.tensor(counted + [False], dtype=torch.bool, device=device)
        self._tensors = torch.tensor(tensors, dtype=torch.long, device=device)
        # Per tensor, its position among the tensors held here; else the zero slot.
        self._source = torch.full((total,), len(tensors), device=device)
        self._source[self._tensors] = torch.arange(len(tensors), device=device)
        self._ema = torch.zeros(total, device=device)
        self._count = torch.zeros(total, device=device)

        # The members of a shard group must hold the same tensors, else a norm misses shards.
        # And one rank of the owners' group holds a tensor: with more it is cut into pieces whose
        # norms are not summed, with none an optimizer dropped the tag and nothing clips it.
        held = (self._source < len(tensors)).int()
        low, high, owned = held.clone(), held.clone(), held.clone()
        for domain in self._domains:
            for group in domain.groups:
                torch.distributed.all_reduce(
                    low[domain.span], op=torch.distributed.ReduceOp.MIN, group=group
                )
                torch.distributed.all_reduce(high[domain.span], op=MAX, group=group)
            if get_pg_size(domain.owners) > 1:
                torch.distributed.all_reduce(owned[domain.span], group=domain.owners)
        if not torch.equal(low, high) or not torch.equal(owned, torch.ones_like(owned)):
            raise RuntimeError(
                "Per-tensor gradient clipping: a tensor needs the same holders across its "
                "tensor- and GTP-parallel groups and one owner in its data-parallel group."
            )
        # The tensors whose average this rank keeps up to date.
        self._tracked = held.bool()

    @torch.no_grad()
    def tensor_norms(self) -> torch.Tensor:
        """Norm of every tensor this rank holds a shard of (zero for the others), dense first."""
        squares = torch.zeros(len(self._tensors) + 1, device=self._source.device)
        whole = [
            (first, param.grad)
            for pos, (first, param) in enumerate(zip(self._first, self._params))
            if pos not in self._parts
        ]
        if whole:
            positions, grads = zip(*whole)
            local = torch.stack(torch._foreach_norm(list(grads))).float()
            squares[list(positions)] = local.square()
        for pos, parts in self._parts.items():  # per part, the sum over its rows (no scatter)
            first = self._first[pos]
            rows = torch.linalg.vector_norm(self._params[pos].grad, dim=1).float().square()
            squares[first : first + len(parts)] = torch.where(parts, rows, 0.0).sum(1)
        squares[~self._counted] = 0.0  # a replica adds nothing; the last entry is "not held"
        norms = squares[self._source]
        for domain in self._domains:
            for group in domain.groups:
                torch.distributed.all_reduce(norms[domain.span], group=group)
            for group in reversed(domain.groups[:-1]):
                torch.distributed.all_reduce(norms[domain.span], op=MAX, group=group)
        return norms.sqrt()

    @torch.no_grad()
    def clip(self) -> bool:
        """Clip the prepared gradients. True when it did: the global clip then skips them."""
        norms = self.tensor_norms()
        self.steps += 1
        clipping = self.steps > self.warmup_steps
        seen = (norms > 0) & torch.isfinite(norms)
        if clipping:
            # Bias-corrected average; a tensor that had no gradient yet has no bound.
            bound = self.ratio * self._ema / (1 - self.beta**self._count)
            coefficients = torch.where(self._count > 0, bound / (norms + 1.0e-6), 1.0)
            coefficients.clamp_(max=1.0)
            local, grads, scales = coefficients[self._tensors], [], []
            for pos, (first, param) in enumerate(zip(self._first, self._params)):
                parts = self._parts.get(pos)
                if parts is None:
                    grads.append(param.grad)
                    scales.append(local[first])
                else:  # every row by the coefficient of its part
                    rows = torch.where(parts, local[first : first + len(parts), None], 0.0).sum(0)
                    param.grad.mul_(rows[:, None])
            if grads:
                torch._foreach_mul_(grads, scales)
            norms = norms * coefficients
        self._ema = torch.where(seen, self.beta * self._ema + (1 - self.beta) * norms, self._ema)
        self._count += seen
        return clipping

    def sharded_state_dict(self, is_loading: bool = False) -> Dict[str, ShardedObject]:
        """The state for a checkpoint: per domain one object, the same on all of its ranks.

        A rank keeps the averages of the tensors it holds. The maximum over the group that owns
        them completes the vector, so the state does not depend on which rank held a tensor.
        """
        state = torch.stack((self._ema, self._count)) * self._tracked
        objects = {}
        for domain in self._domains:
            part = state[:, domain.span].contiguous()
            if not is_loading and get_pg_size(domain.owners) > 1:
                torch.distributed.all_reduce(part, op=MAX, group=domain.owners)
            data = {'steps': self.steps, 'ema': part[0].cpu(), 'count': part[1].cpu()}
            replica_id = (domain.writer, get_pg_rank(domain.owners), 0)
            key = f'optimizer.tensor_grad_clip.{domain.name}'
            objects[domain.name] = ShardedObject(key, data, *domain.place, replica_id)
        return objects

    def load_state_dict(self, state: Optional[Dict[str, dict]]) -> None:
        """Restore a checkpoint's state; without one for this model, the warm-up starts again."""
        spans = {domain.name: domain.span for domain in self._domains}
        if not state or any(
            name not in state or state[name]['ema'].numel() != span.stop - span.start
            for name, span in spans.items()
        ):
            log_single_rank(
                logger,
                logging.WARNING,
                "No per-tensor gradient clipping state for this model in the checkpoint: "
                "its warm-up restarts.",
            )
            return
        for name, span in spans.items():
            self.steps = state[name]['steps']
            self._ema[span] = state[name]['ema'].to(self._ema.device)
            self._count[span] = state[name]['count'].to(self._count.device)
