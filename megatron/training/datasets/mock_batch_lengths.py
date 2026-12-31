# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Deterministic document lengths for one global batch of mock varlen data."""

import math
import random
from functools import lru_cache


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _allocate(weights, blocks, maximum, minimum=1):
    """Apportion integer blocks, reserving one per document and respecting capacity."""
    if not minimum * len(weights) <= blocks <= len(weights) * maximum:
        raise ValueError("target_tokens cannot satisfy document count and sequence length")
    if any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("normalization weights must be finite and positive")
    result = [minimum] * len(weights)
    left = blocks - minimum * len(weights)
    active = list(range(len(weights)))
    while left:
        total = sum(weights[i] for i in active)
        quotas = {i: left * weights[i] / total for i in active}
        saturated = [i for i in active if quotas[i] >= maximum - minimum]
        if saturated:
            for i in saturated:
                result[i] = maximum
            left -= len(saturated) * (maximum - minimum)
            active = [i for i in active if result[i] < maximum]
            continue
        for i, quota in quotas.items():
            result[i] += math.floor(quota)
        extra = blocks - sum(result)
        for i in sorted(active, key=lambda i: quotas[i] % 1, reverse=True)[:extra]:
            result[i] += 1
        break
    return result


class MockBatchLengths:
    """Generate lengths by logical sample index, independently of worker access order."""

    def __init__(self, spec, batch_size, sequence_length, seed):
        self.spec = spec
        self.batch_size = _positive(batch_size, "global batch size")
        self.alignment = _positive(spec.get("alignment", 1), "alignment")
        self.maximum = sequence_length // self.alignment
        self.seed = spec.get("seed", seed)
        self.target = spec.get("target_tokens")
        self.policy = spec.get("pack_policy", "normalize" if self.target is not None else "clip")
        if self.policy not in ("normalize", "clip"):
            raise ValueError("pack_policy must be normalize or clip")
        if self.target is not None:
            if _positive(self.target, "target_tokens") % self.alignment:
                raise ValueError("target_tokens must be divisible by alignment")
        elif self.policy == "normalize":
            raise ValueError("normalize requires target_tokens")
        self.batch(0)

    def __getitem__(self, index):
        batch, offset = divmod(index, self.batch_size)
        return self.batch(batch)[offset]

    @lru_cache(maxsize=8)
    def batch(self, index):
        """Return one reproducible global batch of content lengths."""
        rng = random.Random(self.seed + index)
        lengths = self._group(self.spec, self.target, rng, root=True)
        if len(lengths) != self.batch_size:
            raise ValueError("document counts must sum to global batch size")
        return tuple(lengths)

    def _group(self, node, budget, rng, *, root=False, remaining=False):
        kind = node["type"]
        if kind == "grouped":
            values = []
            children = node["groups"]
            if not children:
                raise ValueError("grouped requires nonempty groups")
            tail = node.get("remaining_group")
            for child in children:
                child_budget = budget if child.get("unit") == "fraction" else None
                values.extend(self._group(child, child_budget, rng))
            if tail is not None:
                if budget is None or budget <= sum(values):
                    raise ValueError("remaining_group needs a positive residual budget")
                values.extend(self._group(tail, budget - sum(values), rng, remaining=True))
            elif budget is not None:
                values = self._finish(values, budget)
            order = node.get("order", "declared")
            if order == "shuffled":
                rng.shuffle(values)
            elif order in ("ascending", "descending"):
                values.sort(reverse=order == "descending")
            elif order == "alternating":
                ordered = sorted(values)
                values = [
                    ordered[i // 2] if i % 2 == 0 else ordered[-1 - i // 2]
                    for i in range(len(ordered))
                ]
            elif order != "declared":
                raise ValueError(f"unknown group order {order}")
            return values

        count = _positive(node.get("count", self.batch_size if root else None), "count")
        fraction = node.get("unit", "tokens") == "fraction"
        if node.get("unit", "tokens") not in ("tokens", "fraction"):
            raise ValueError("unit must be tokens or fraction")
        if fraction and (kind != "uniform" or budget is None):
            raise ValueError("fraction requires uniform sampling with a parent budget")
        if kind == "fix":
            if remaining and "length" not in node:
                return self._normalized([1] * count, budget)
            length = _positive(node.get("length"), "length")
            values = [length] * count
        elif kind == "uniform":
            low, high = node["low"], node["high"]
            if not 0 < low <= high or (fraction and high > 1):
                raise ValueError("invalid uniform bounds")
            if "step" in node:
                step = _positive(node["step"], "step")
                values = [rng.randrange(low, high + 1, step) for _ in range(count)]
            else:
                values = [rng.uniform(low, high) for _ in range(count)]
        elif kind == "lognormal":
            sigma = node["lognormal_sigma"]
            mean = node["mean_seq_len"]
            if mean <= 0 or sigma < 0:
                raise ValueError("invalid lognormal parameters")
            mu = math.log(mean) - sigma**2 / 2
            values = [rng.lognormvariate(mu, sigma) for _ in range(count)]
        else:
            raise ValueError(f"unknown mock distribution {kind}")
        if fraction:
            values = [v * budget for v in values]
            budget = None
        low = max(1, math.ceil(node.get("min_seq_len", 1) / self.alignment))
        high = min(
            self.maximum, node.get("max_seq_len", self.maximum * self.alignment) // self.alignment
        )
        if low > high:
            raise ValueError("no aligned length satisfies document limits")
        if budget is not None and self.policy == "normalize" and kind != "fix":
            return [
                self.alignment * n for n in _allocate(values, budget // self.alignment, high, low)
            ]
        values = [self.alignment * min(high, max(low, round(v / self.alignment))) for v in values]
        if budget is not None and self.policy == "clip" and sum(values) > budget:
            if low * self.alignment * count > budget:
                raise ValueError("target_tokens is below the minimum document lengths")
            left = budget
            for i, value in enumerate(values):
                reserved = (count - i - 1) * low * self.alignment
                values[i] = min(value, left - reserved)
                left -= values[i]
        if budget is not None and (
            sum(values) > budget or (self.policy == "normalize" and sum(values) != budget)
        ):
            raise ValueError("document lengths are incompatible with target_tokens")
        return values

    def _normalized(self, weights, budget):
        return [
            n * self.alignment for n in _allocate(weights, budget // self.alignment, self.maximum)
        ]

    def _finish(self, values, budget):
        if sum(values) > budget or (self.policy == "normalize" and sum(values) != budget):
            raise ValueError("use remaining_group to allocate a grouped residual budget")
        return values
