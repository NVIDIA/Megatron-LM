# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The plan of a shared-prefix pack, on the CPU: its geometry, the packs it refuses and its
cache. Also the set-up check on a LoRA adapter, which needs no built model."""

import dataclasses
import pickle

import pytest
import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.shared_prefix import check_shared_prefix_support, get_shared_prefix_plan
from megatron.core.transformer.peft.adapters import LinearAdapter
from megatron.core.transformer.peft.lora import LoRALinear
from tests.unit_tests.shared_prefix.shared_prefix_test_utils import build_pack

pytestmark = pytest.mark.single_rank

# Six segments with a halo of 2. Segments 0 and 1 hold a prompt, segment 3 is empty, segments
# 2 and 5 continue 6 tokens of segment 0, and segment 4 continues 4 tokens of segment 1.
PACK = dict(
    lengths=[10, 7, 5, 0, 3, 4],
    slots=[12, 8, 8, 0, 4, 4],
    holders=[-1, -1, 0, -1, 1, 0],
    heads=[0, 0, 6, 0, 4, 6],
    halo=2,
    max_seqlen=12,
)


def _pack(**changes) -> PackedSeqParams:
    """PACK with ``changes``: a new value, or {index: value} for entries of a list."""
    fields = dict(PACK)
    for name, change in changes.items():
        if isinstance(change, dict):
            change = [change.get(index, value) for index, value in enumerate(PACK[name])]
        fields[name] = change
    return build_pack(**fields)


def _rows(*ranges):
    return [row for start, stop in ranges for row in range(start, stop)]


def _plain(value):
    """``value`` as plain values: a tensor as a list, a dataclass or a tuple as a list."""
    if torch.is_tensor(value):
        return value.tolist()
    if dataclasses.is_dataclass(value):
        fields = dataclasses.fields(value)
        return [_plain(getattr(value, field.name)) for field in fields if field.compare]
    return [_plain(item) for item in value] if isinstance(value, tuple) else value


def _outcome(pack) -> list | str:
    """The plan of a pack as plain values, or the message of its refusal."""
    try:
        return _plain(get_shared_prefix_plan(pack))
    except ValueError as error:
        return str(error)


def test_plan_geometry():
    """Every segment reads the head of its holder and then its own rows, at padded offsets."""
    pack = _pack()
    plan = get_shared_prefix_plan(pack)

    assert plan.q_index.tolist() == _rows((0, 10), (12, 19), (20, 25), (28, 31), (32, 36))
    assert plan.kv_index.tolist() == _rows(
        (0, 10), (12, 19), (0, 6), (20, 25), (12, 16), (28, 31), (0, 6), (32, 36)
    )
    # Three segments read rows 0 to 5 and two read rows 12 to 15. A pad row has no reader.
    counts = [3] * 6 + [1] * 4 + [0] * 2 + [2] * 4 + [1] * 3 + [0] + [1] * 5 + [0] * 3
    assert plan.read_counts.tolist() == counts + [1] * 3 + [0] + [1] * 4
    # One fork per first row of a holder and head length: where the head starts, its length,
    # the rows of its dependents (one per line; after its end the shorter one repeats its first
    # row and is not real), and the stored entries of that grid with their rows.
    grid, real = [[20, 21, 22, 23, 24], [32, 33, 34, 35, 32]], [[True] * 5, [True] * 4 + [False]]
    head_of_6 = [0, 6, grid, real, list(range(9)), _rows((20, 25), (32, 36))]
    head_of_4 = [12, 4, [[28, 29, 30]], [[True] * 3], [0, 1, 2], [28, 29, 30]]
    # The rows of the heads and their boundaries, then of every dependent its stored rows, its
    # segment and its fork.
    heads = [_rows((0, 6), (12, 16)), [0, 6, 10]]
    dependents = [_rows((20, 25), (32, 36), (28, 31)), [2, 5, 4], [0, 0, 1]]
    assert _plain(plan.forks) == [[head_of_6, head_of_4], *heads, *dependents]
    # A pack without a dependent segment has no fork.
    lone = get_shared_prefix_plan(_pack(holders=[-1] * 6, heads=[0] * 6))
    assert _plain(lone.forks) == [[], [], [0], [], [], []]
    # The empty segment has no entry.
    assert plan.cu_seqlens_q.tolist() == [0, 10, 17, 22, 25, 29]
    assert plan.cu_seqlens_kv.tolist() == [0, 10, 17, 28, 35, 45]
    assert (plan.max_seqlen_q, plan.max_seqlen_kv) == (10, 11)
    assert plan.start_positions.tolist() == [0, 0, 6, 0, 4, 6]
    # Rows of the padded layout, and positions that the slot of a dependent reaches (6 + 8).
    assert (plan.num_real_tokens, plan.num_rows, plan.num_positions) == (29, 36, 14)
    # Every slot is a multiple of 4 rows.
    assert plan.slot_multiple == 4
    assert get_shared_prefix_plan(pack) is plan
    # One pack that is read for two devices gets a plan on each.
    assert get_shared_prefix_plan(pack, device="meta").q_index.device.type == "meta"
    # A producer that packs back to back sets no padded boundaries.
    assert get_shared_prefix_plan(_pack(slots=None)).kv_index.tolist() == _rows(
        (0, 10), (10, 17), (0, 6), (17, 22), (10, 14), (22, 25), (0, 6), (25, 29)
    )


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(halo=0), "seq_prefix_halo >= 1"),
        (dict(holders=[-1, -1, 0, -1, 1]), "one entry per cu_seqlens_q segment"),
        # One segment in rows 4 to 11 of a buffer: its slot starts at row 4.
        (
            dict(
                holders=[-1],
                heads=[0],
                cu_seqlens_q=torch.tensor([0, 8]),
                cu_seqlens_q_padded=torch.tensor([4, 12]),
            ),
            "must start at 0",
        ),
        # The token count of one of two context-parallel ranks.
        (dict(total_tokens=18), "tokens of all context-parallel ranks"),
        (dict(slots={1: 6}), "segment 1 has 7 tokens in a slot of 6"),
        (dict(heads={1: 3}), "independent segment 1 has seq_prefix_len 3"),
        (dict(holders={5: 2}), "segment 5 must continue an independent segment, not 2"),
        # A Python list reads segment -6 as segment 0. Without the lower bound this dependent
        # would pass every check and then read no head.
        (dict(holders={4: -6}), "segment 4 must continue an independent segment, not -6"),
        (dict(heads={2: 9}), "leave 2 halo tokens after it"),
        (dict(lengths={4: 1}), "segment 4 has 1 tokens, fewer than the halo of 2"),
    ],
)
def test_plan_refuses_an_inconsistent_pack(changes, message):
    with pytest.raises(ValueError, match=message):
        get_shared_prefix_plan(_pack(**changes))


def _copied(copy):
    """A change that writes to the pack and returns a copy of it. The plan cached on the pack
    is then out of date, and the copy does not carry it."""

    def change(pack):
        pack.seq_prefix_len[2] = 5
        copied = copy(pack)
        assert copied.seq_prefix_cache is None
        return copied

    return change


def _numpy_field(pack):
    pack.seq_prefix_len = pack.seq_prefix_len.numpy()
    get_shared_prefix_plan(pack)  # read before the write, which nothing records
    pack.seq_prefix_len[2] = 5


SHORTER_HEAD = dict(heads={2: 5})  # segment 2 continues 5 tokens instead of 6


@pytest.mark.parametrize(
    "change, fresh, inference",
    [
        # An in-place write to each layout tensor, through a view.
        (lambda pack: pack.seq_prefix_len[2:3].fill_(5), SHORTER_HEAD, None),
        (lambda pack: pack.seq_prefix[4:5].fill_(0), dict(holders={4: 0}), None),
        (lambda pack: pack.cu_seqlens_q[3:].sub_(1), dict(lengths={2: 4}), None),
        (lambda pack: pack.cu_seqlens_q_padded[2:3].sub_(1), dict(slots={1: 7, 2: 9}), None),
        # A field that is set again. The fresh pack of the last two is refused.
        (
            lambda pack: setattr(pack, "seq_prefix", torch.tensor([-1, -1, 0, -1, 0, 0]).int()),
            dict(holders={4: 0}),
            None,
        ),
        (lambda pack: setattr(pack, "seq_prefix_halo", 5), dict(halo=5), None),
        (lambda pack: setattr(pack, "total_tokens", 18), dict(total_tokens=18), None),
        # Copies: through pickle, and with dataclasses.replace.
        (_copied(lambda pack: pickle.loads(pickle.dumps(pack))), SHORTER_HEAD, None),
        (_copied(dataclasses.replace), SHORTER_HEAD, None),
        # Fields without a version counter, a NumPy array and tensors created in inference
        # mode: the plan is derived on every call.
        (_numpy_field, SHORTER_HEAD, None),
        (lambda pack: pack.seq_prefix_len[2:3].fill_(5), SHORTER_HEAD, "pack"),
        # A plan derived in inference mode holds inference tensors, which a backward cannot
        # save. It is not reused outside inference mode.
        (lambda pack: None, {}, "first_read"),
    ],
    ids=(
        "seq_prefix_len seq_prefix cu_seqlens_q cu_seqlens_q_padded set_again halo total_tokens "
        "pickle replace numpy_field inference_pack inference_first_read"
    ).split(),
)
def test_plan_follows_a_changed_pack(change, fresh, inference):
    """After a change, a pack whose plan was derived gets the plan, or the refusal, of a fresh
    pack with its fields. ``inference`` is "pack" when the pack is built and read in inference
    mode, and "first_read" when only the read before the change is."""
    with torch.inference_mode(inference == "pack"):
        pack = _pack()
        with torch.inference_mode(inference is not None):
            earlier = _outcome(pack)
        changed = change(pack)
        pack = changed if isinstance(changed, PackedSeqParams) else pack
        outcome = _outcome(pack)
    assert outcome == _outcome(_pack(**fresh))
    assert (outcome != earlier) == (inference != "first_read")
    if isinstance(outcome, list):
        plan = get_shared_prefix_plan(pack)
        assert not plan.kv_index.is_inference()
        # Derived once for the changed pack, when its fields have version counters.
        uncached = change is _numpy_field or inference == "pack"
        assert (get_shared_prefix_plan(pack) is plan) != uncached


@pytest.mark.parametrize("dropout", [0.0, 0.1], ids=["no_dropout", "dropout"])
def test_support_check_reads_the_dropout_of_a_lora_adapter(dropout):
    """A LoRA adapter is not a MegatronModule and states nothing: the check reads the dropout
    that the adapter holds. With a dropout of 0 the adapter holds none and the check passes."""
    linear = torch.nn.Linear(4, 4)
    model = torch.nn.Sequential(LoRALinear(linear, LinearAdapter(linear, dim=2, dropout=dropout)))
    if dropout > 0:
        with pytest.raises(NotImplementedError, match="LoRA adapter dropout"):
            check_shared_prefix_support(model)
    else:
        check_shared_prefix_support(model)
