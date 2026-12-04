# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Checkpoint save and load run on the model's process groups, not on the global parallel grid.

The model-grid tests build a TP2 x PP2 collection on a TP1 x PP1 global grid and replace the
global grid accessors that checkpointing uses with a stand-in that fails on any read. A read of
the global grid therefore fails the test, as does a fallback warning, and a shard named by the
global ranks would land in a different directory.
"""

import contextlib
import os
import warnings
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core import process_groups_config
from megatron.core.process_groups_config import (
    MultiModuleProcessGroupCollection,
    ProcessGroupCollection,
    ProcessGroupFallbackWarning,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training import checkpointing
from megatron.training.checkpointing import get_checkpoint_name, load_checkpoint, save_checkpoint
from megatron.training.global_vars import set_args
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_checkpointing import (
    MockModel,
    create_args,
    create_ckpt_load_args,
    init_model_parallel,
)
from tests.unit_tests.test_utilities import (
    Utils,
    destroy_test_pg_collection,
    sync_checkpoint_config,
)

pytestmark = pytest.mark.usefixtures("run_config")

requires_four_rank_multiple = pytest.mark.skipif(
    Utils.world_size < 4 or Utils.world_size % 4 != 0,
    reason="Builds a TP2 x PP2 grid, which needs a multiple of 4 ranks",
)


class _GlobalGridForbidden:
    """Stands in for ``parallel_state`` inside checkpointing: every global grid read fails."""

    def __getattr__(self, name):
        raise AssertionError(f"checkpointing read the global parallel grid: mpu.{name}")


@contextlib.contextmanager
def _no_global_grid():
    """Fail on any read of the global parallel grid, or fallback warning, made by checkpointing."""
    with (
        mock.patch.object(checkpointing, "mpu", _GlobalGridForbidden()),
        mock.patch.object(
            ProcessGroupCollection,
            "use_mpu_process_groups",
            side_effect=AssertionError("checkpointing built a collection from the global grid"),
        ),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error", ProcessGroupFallbackWarning)
        yield


class _StandInGroup:
    """A process group stand-in that reports a fixed rank and size."""

    def __init__(self, rank, size):
        self._rank = rank
        self._size = size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


def _grid_unlike_the_global_one():
    """Return a TP2 x PP2 x DP(world/4) collection with the tensor ranks fastest.

    Each data-parallel field is a separate communicator over the data-parallel ranks, so the
    tests can tell which field a group was taken from.
    """
    world_size = torch.distributed.get_world_size()
    dp_size = world_size // 4

    def global_rank(tp_rank, pp_rank, dp_rank):
        return tp_rank + 2 * pp_rank + 4 * dp_rank

    def subgroup(ranks_per_group):
        group, _ = torch.distributed.new_subgroups_by_enumeration(ranks_per_group)
        return group

    dp_ranks = [[global_rank(t, p, d) for d in range(dp_size)] for p in range(2) for t in range(2)]
    single = subgroup([[rank] for rank in range(world_size)])
    return ProcessGroupCollection(
        tp=subgroup(
            [[global_rank(t, p, d) for t in range(2)] for d in range(dp_size) for p in range(2)]
        ),
        pp=subgroup(
            [[global_rank(t, p, d) for p in range(2)] for d in range(dp_size) for t in range(2)]
        ),
        cp=single,
        ep=single,
        dp=subgroup(dp_ranks),
        dp_gtp_remat=subgroup(dp_ranks),
        dp_cp=subgroup(dp_ranks),
        dp_cp_gtp_remat=subgroup(dp_ranks),
        expt_dp=subgroup(dp_ranks),
    )


@pytest.fixture
def model_grid(init_model_parallel):
    """Yield the model's grid, and destroy its groups before the global grid is torn down."""
    grid = _grid_unlike_the_global_one()
    yield grid
    destroy_test_pg_collection(grid)


def test_get_checkpoint_name_reads_ranks_from_collection():
    """Ranks that are not given come from the collection, never from the global grid."""
    pg_collection = ProcessGroupCollection(
        tp=_StandInGroup(rank=1, size=2),
        pp=_StandInGroup(rank=2, size=4),
        ep=_StandInGroup(rank=3, size=4),
    )
    with _no_global_grid():
        name = get_checkpoint_name("ckpt", 5, pg_collection=pg_collection)
        explicit_tp_name = get_checkpoint_name(
            "ckpt", 5, tensor_rank=0, expert_parallel=False, pg_collection=pg_collection
        )
        dense_name = get_checkpoint_name(
            "ckpt",
            5,
            pg_collection=ProcessGroupCollection(
                tp=_StandInGroup(rank=1, size=2), pp=_StandInGroup(rank=0, size=1)
            ),
        )

    assert name == os.path.join("ckpt", "iter_0000005", "mp_rank_01_002_003", "model_optim_rng.pt")
    assert explicit_tp_name == os.path.join(
        "ckpt", "iter_0000005", "mp_rank_00_002", "model_optim_rng.pt"
    )
    # A collection without an expert group has no expert parallelism.
    assert dense_name == os.path.join("ckpt", "iter_0000005", "mp_rank_01", "model_optim_rng.pt")


def test_checkpoint_pg_collection_resolution(monkeypatch):
    """An explicit collection wins over the model's, and only a model without one reads globals.

    That fallback warns, naming the function whose caller passed no collection.
    """
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())
    explicit, owned = ProcessGroupCollection(), ProcessGroupCollection()
    model = [SimpleNamespace(pg_collection=owned)]

    with warnings.catch_warnings():
        warnings.simplefilter("error", ProcessGroupFallbackWarning)
        resolved = checkpointing._checkpoint_pg_collection(model, explicit, "save_checkpoint")
        assert resolved is explicit
        resolved = checkpointing._checkpoint_pg_collection(model, None, "save_checkpoint")
        assert resolved is owned

    global_grid = ProcessGroupCollection()
    with (
        mock.patch.object(
            ProcessGroupCollection, "use_mpu_process_groups", return_value=global_grid
        ) as use_mpu_process_groups,
        pytest.warns(
            ProcessGroupFallbackWarning,
            match="load_checkpoint was called without `pg_collection`.*removed in 0.23",
        ),
    ):
        resolved = checkpointing._checkpoint_pg_collection(
            [SimpleNamespace()], None, "load_checkpoint"
        )
    assert resolved is global_grid
    use_mpu_process_groups.assert_called_once()

    multi_module = MultiModuleProcessGroupCollection(
        module_pgs={"language": owned}, language_model_module_name="language"
    )
    with pytest.raises(ValueError, match="MultiModuleProcessGroupCollection"):
        checkpointing._checkpoint_pg_collection(model, multi_module, "save_checkpoint")


@requires_four_rank_multiple
@pytest.mark.parametrize("pass_collection", [False, True], ids=["model", "argument"])
def test_legacy_checkpoint_round_trip_on_model_grid(
    model_grid, create_ckpt_load_args, tmp_path_dist_ckpt, pass_collection
):
    """Legacy shards are named, written and read by the ranks of the model's grid."""
    args = create_ckpt_load_args
    args.ckpt_format = "torch"
    args.use_dist_ckpt = False
    args.use_distributed_optimizer = False
    args.fp16 = False
    args.bf16 = False

    grid = model_grid
    tp_rank, pp_rank = grid.tp.rank(), grid.pp.rank()
    config = TransformerConfig(num_layers=1, kv_channels=1)
    model, restored = MockModel(config), MockModel(config)
    with torch.no_grad():
        model.l.weight.fill_(10 * tp_rank + pp_rank + 1)
    if pass_collection:
        kwargs = {"pg_collection": grid}
    else:
        kwargs = {}
        model.pg_collection = grid
        restored.pg_collection = grid

    with TempNamedDir(
        tmp_path_dist_ckpt / "test_legacy_checkpoint_round_trip_on_model_grid", sync=True
    ) as ckpt_dir:
        args.load = str(ckpt_dir)
        args.save = str(ckpt_dir)
        args.save_tokenizer_assets = False
        set_args(args)
        sync_checkpoint_config(args)

        # Data-parallel replicas of one shard share its RNG state.
        torch.manual_seed(1000 + 10 * tp_rank + pp_rank)
        saved_rng = torch.get_rng_state().clone()
        with _no_global_grid():
            save_checkpoint(123, [model], None, None, 456, **kwargs)

        shard_dirs = {
            name for name in os.listdir(ckpt_dir / "iter_0000123") if name.startswith("mp_rank_")
        }
        assert shard_dirs == {f"mp_rank_{t:02d}_{p:03d}" for t in range(2) for p in range(2)}

        torch.manual_seed(0)
        with _no_global_grid():
            loaded = load_checkpoint([restored], None, None, strict=True, **kwargs)

    assert loaded == (123, 456)
    assert torch.equal(restored.l.weight, model.l.weight)
    assert torch.equal(torch.get_rng_state(), saved_rng)


@requires_four_rank_multiple
def test_torch_dist_checkpoint_round_trip_on_model_grid(
    model_grid, create_ckpt_load_args, tmp_path_dist_ckpt
):
    """The RNG shards and the replica ids of a distributed checkpoint use the model's grid."""
    args = create_ckpt_load_args
    args.ckpt_format = "torch_dist"
    args.use_dist_ckpt = True
    args.use_distributed_optimizer = False
    args.fp16 = False
    args.bf16 = False
    # A load requests the RNG shards only when the job size matches the saved arguments.
    args.world_size = torch.distributed.get_world_size()

    grid = model_grid
    config = TransformerConfig(num_layers=1, kv_channels=1)
    model, restored = MockModel(config), MockModel(config)
    model.pg_collection = grid
    restored.pg_collection = grid

    with TempNamedDir(
        tmp_path_dist_ckpt / "test_torch_dist_checkpoint_round_trip_on_model_grid", sync=True
    ) as ckpt_dir:
        args.load = str(ckpt_dir)
        args.save = str(ckpt_dir)
        args.save_tokenizer_assets = False
        set_args(args)
        sync_checkpoint_config(args)

        torch.manual_seed(1000 + torch.distributed.get_rank())
        saved_rng = torch.get_rng_state().clone()
        with (
            _no_global_grid(),
            mock.patch.object(
                checkpointing, "get_rng_state", wraps=checkpointing.get_rng_state
            ) as save_rng_state,
            mock.patch.object(
                checkpointing,
                "maybe_save_dataloader_state",
                wraps=checkpointing.maybe_save_dataloader_state,
            ) as save_dataloader_state,
        ):
            save_checkpoint(123, [model], None, None, 456)

        torch.manual_seed(0)
        with (
            _no_global_grid(),
            mock.patch.object(
                checkpointing, "get_rng_state", wraps=checkpointing.get_rng_state
            ) as load_rng_state,
        ):
            loaded = load_checkpoint([restored], None, None, strict=True)

    assert loaded == (123, 456)
    for rng_state_call in (save_rng_state.call_args, load_rng_state.call_args):
        _, tp_group, pp_group = rng_state_call.args
        assert tp_group is grid.tp and pp_group is grid.pp
        assert rng_state_call.kwargs["dp_group"] is grid.dp
        assert rng_state_call.kwargs["dp_cp_group"] is grid.dp_cp_gtp_remat
    assert model._called_metadata[-1]["dp_cp_group"] is grid.dp_cp_gtp_remat
    assert restored._called_metadata[-1]["dp_cp_group"] is grid.dp_cp_gtp_remat
    # The dataloader state is indexed over the group that spans the GTP-remat axis.
    assert save_dataloader_state.call_args.kwargs["dp_group"] is grid.dp_gtp_remat
    assert save_dataloader_state.call_args.kwargs["cp_group"] is grid.cp
    # Every rank restores the RNG shard it saved, keyed by its rank in the model's grid.
    assert torch.equal(torch.get_rng_state(), saved_rng)


@pytest.fixture
def ckpt_args(request):
    """Return the arguments of a checkpoint load, on a TP1 x PP1 global grid.

    The shared fixtures are requested by name, so that no parameter shadows their imports.
    """
    request.getfixturevalue("init_model_parallel")
    return request.getfixturevalue("create_ckpt_load_args")


def _legacy_checkpoint_args(args, ckpt_dir):
    """Set up ``args`` and the run config for legacy checkpoints in ``ckpt_dir``."""
    args.ckpt_format = "torch"
    args.use_dist_ckpt = False
    args.use_distributed_optimizer = False
    args.fp16 = False
    args.bf16 = False
    args.load = str(ckpt_dir)
    args.save = str(ckpt_dir)
    args.save_tokenizer_assets = False
    set_args(args)
    sync_checkpoint_config(args)


def test_data_parallel_groups_left_out_of_a_collection_come_from_the_global_grid(monkeypatch):
    """A group comes from the argument, then from the collection, then from the global grid.

    Only a collection that sets no field of the group reads the global grid, after a warning.
    """
    given, dp, dp_cp, global_group = object(), object(), object(), object()
    pg_collection = ProcessGroupCollection(dp=dp, dp_cp=dp_cp, expt_dp=None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())

    def data_parallel_group(group, pg_collection, *fields):
        return checkpointing._data_parallel_group(
            group, pg_collection, *fields, owner="save_checkpoint"
        )

    with _no_global_grid():
        assert data_parallel_group(given, pg_collection, "dp") is given
        assert data_parallel_group(None, pg_collection, "dp_gtp_remat", "dp") is dp
        assert data_parallel_group(None, pg_collection, "dp_cp_gtp_remat", "dp_cp") is dp_cp
        # A field that is set to None means that the axis is not used.
        assert data_parallel_group(None, pg_collection, "expt_dp") is None

    language_model_groups = ProcessGroupCollection(tp=object(), cp=object(), pp=object())
    with (
        mock.patch.object(
            ProcessGroupCollection,
            "use_mpu_process_groups",
            return_value=ProcessGroupCollection(dp_cp_gtp_remat=global_group),
        ) as use_mpu_process_groups,
        pytest.warns(
            ProcessGroupFallbackWarning,
            match="save_checkpoint was called without `pg_collection.dp_cp_gtp_remat`",
        ),
    ):
        group = data_parallel_group(None, language_model_groups, "dp_cp_gtp_remat", "dp_cp")
    assert group is global_group
    use_mpu_process_groups.assert_called_once_with(required_pgs=["dp_cp_gtp_remat"])

    # Without torch.distributed there is no group to read.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    with _no_global_grid():
        assert data_parallel_group(None, language_model_groups, "dp") is None


def test_torch_dist_round_trip_without_data_parallel_groups_in_the_collection(
    ckpt_args, tmp_path_dist_ckpt
):
    """A collection without data-parallel groups saves and loads on those of the global grid."""
    args = ckpt_args
    args.ckpt_format = "torch_dist"
    args.use_dist_ckpt = True
    args.use_distributed_optimizer = False
    args.fp16 = False
    args.bf16 = False
    args.world_size = torch.distributed.get_world_size()

    config = TransformerConfig(num_layers=1, kv_channels=1)
    model, restored = MockModel(config), MockModel(config)
    # The groups that a language model needs.
    for mock_model in (model, restored):
        mock_model.pg_collection = ProcessGroupCollection.use_mpu_process_groups(
            required_pgs=["tp", "cp", "pp", "embd"]
        )

    with TempNamedDir(
        tmp_path_dist_ckpt / "test_torch_dist_round_trip_without_data_parallel_groups", sync=True
    ) as ckpt_dir:
        args.load = str(ckpt_dir)
        args.save = str(ckpt_dir)
        args.save_tokenizer_assets = False
        set_args(args)
        sync_checkpoint_config(args)
        save_checkpoint(123, [model], None, None, 456)
        loaded = load_checkpoint([restored], None, None, strict=True)

    assert loaded == (123, 456)
    global_grid = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["dp_cp_gtp_remat"])
    assert model._called_metadata[-1]["dp_cp_group"] is global_grid.dp_cp_gtp_remat
    assert restored._called_metadata[-1]["dp_cp_group"] is global_grid.dp_cp_gtp_remat


@pytest.mark.parametrize("dp_rank,expt_dp_rank,writes", [(0, 1, True), (1, 0, True), (1, 1, False)])
@pytest.mark.parametrize("source", ["collection", "collection without gtp_remat", "global grid"])
def test_legacy_save_selects_the_data_parallel_groups(
    monkeypatch, ckpt_args, tmp_path, dp_rank, expt_dp_rank, writes, source
):
    """The first ranks of the replicate dp and expt_dp groups write a legacy shard.

    Every other data-parallel group holds a rank that would change the writers. A collection
    without the GTP-remat-inclusive groups uses dp and dp_cp in their place, and one that leaves
    the data-parallel groups out takes them from the global grid, with a warning for each.
    """
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())
    _legacy_checkpoint_args(ckpt_args, tmp_path)
    # The first rank of the job writes the run config next to the shards, also when the
    # stand-in ranks make it no writer.
    (tmp_path / "iter_0000005").mkdir()
    one, other_rank = _StandInGroup(rank=0, size=1), 1 - dp_rank
    groups = dict(
        dp=_StandInGroup(dp_rank, 2),
        expt_dp=_StandInGroup(expt_dp_rank, 2),
        dp_cp=_StandInGroup(other_rank, 2),
    )
    if source != "collection without gtp_remat":
        groups["dp_gtp_remat"] = _StandInGroup(other_rank, 2)
        groups["dp_cp_gtp_remat"] = _StandInGroup(other_rank, 2)
    pg_collection = ProcessGroupCollection(
        tp=one, pp=one, cp=one, ep=one, **({} if source == "global grid" else groups)
    )

    def global_grid(required_pgs):
        assert source == "global grid", f"checkpointing read {required_pgs} from the global grid"
        return ProcessGroupCollection(**{name: groups[name] for name in required_pgs})

    model = MockModel(TransformerConfig(num_layers=1, kv_channels=1))
    with (
        mock.patch.object(checkpointing, "mpu", _GlobalGridForbidden()),
        mock.patch.object(
            ProcessGroupCollection, "use_mpu_process_groups", side_effect=global_grid
        ),
        mock.patch.object(
            checkpointing, "get_rng_state", wraps=checkpointing.get_rng_state
        ) as rng_state,
        mock.patch.object(checkpointing, "maybe_save_dataloader_state") as save_dataloader_state,
        warnings.catch_warnings(record=True) as record,
    ):
        warnings.simplefilter("always")
        save_checkpoint(5, [model], None, None, 0, pg_collection=pg_collection)

    fallbacks = [
        str(warning.message)
        for warning in record
        if issubclass(warning.category, ProcessGroupFallbackWarning)
    ]
    assert fallbacks == [
        f"save_checkpoint was called without `pg_collection.{name}` and falls back to the global "
        "process groups in megatron.core.parallel_state. This fallback is deprecated since "
        "Megatron Core 0.21 and will be removed in 0.23; pass the owning model's process groups "
        "explicitly."
        for name in ("dp", "dp_gtp_remat", "dp_cp_gtp_remat", "expt_dp")
        if source == "global grid"
    ]
    shard = tmp_path / "iter_0000005" / "mp_rank_00" / "model_optim_rng.pt"
    assert shard.exists() == writes
    assert rng_state.call_args.kwargs["dp_group"] is groups["dp"]
    assert rng_state.call_args.kwargs["dp_cp_group"] is groups.get(
        "dp_cp_gtp_remat", groups["dp_cp"]
    )
    assert save_dataloader_state.call_args.kwargs["dp_group"] is groups.get(
        "dp_gtp_remat", groups["dp"]
    )


def _stand_in_collection(**groups):
    """Return a one-shard collection of stand-in groups, with ``groups`` in place of its own.

    The first rank of the job is the only first data-parallel rank, so it alone writes a legacy
    shard that every rank can then load.
    """
    one = _StandInGroup(rank=0, size=1)
    replicas = _StandInGroup(torch.distributed.get_rank(), torch.distributed.get_world_size())
    fields = dict(tp=one, pp=one, cp=one, ep=one, dp=replicas, dp_cp=replicas, expt_dp=replicas)
    return ProcessGroupCollection(**{**fields, **groups})


def test_legacy_load_reads_the_shard_of_the_stand_in_ranks(ckpt_args, tmp_path_dist_ckpt):
    """Offline tools walk the legacy shards by the ranks of their stand-in groups."""
    config = TransformerConfig(num_layers=1, kv_channels=1)
    with (
        TempNamedDir(
            tmp_path_dist_ckpt / "test_legacy_load_reads_the_shard_of_the_stand_in_ranks", sync=True
        ) as ckpt_dir,
        _no_global_grid(),
    ):
        _legacy_checkpoint_args(ckpt_args, ckpt_dir)
        for tp_rank in range(2):
            model = MockModel(config)
            with torch.no_grad():
                model.l.weight.fill_(tp_rank + 1)
            pg_collection = _stand_in_collection(tp=_StandInGroup(tp_rank, 2))
            save_checkpoint(123, [model], None, None, 456, pg_collection=pg_collection)

        for tp_rank in (1, 0):
            restored = MockModel(config)
            pg_collection = _stand_in_collection(tp=_StandInGroup(tp_rank, 2))
            loaded = load_checkpoint([restored], None, None, pg_collection=pg_collection)
            assert loaded == (123, 456)
            assert torch.all(restored.l.weight == tp_rank + 1)


@pytest.mark.parametrize("process_group,field", [("dp", "dp_cp_gtp_remat"), ("ep_dp", "expt_dp")])
def test_fully_parallel_save_runs_over_the_group_of_the_collection(
    ckpt_args, tmp_path, process_group, field
):
    """A fully parallel save spreads its shards over dp_cp_gtp_remat, or over expt_dp."""
    args = ckpt_args
    args.ckpt_format = "torch_dist"
    args.use_dist_ckpt = True
    args.use_distributed_optimizer = False
    args.ckpt_fully_parallel_save = True
    args.ckpt_fully_parallel_save_process_group = process_group
    args.ckpt_fully_parallel_load_process_group = process_group
    args.save = str(tmp_path)
    args.save_tokenizer_assets = False
    set_args(args)
    sync_checkpoint_config(args)
    pg_collection = _stand_in_collection(
        dp_cp_gtp_remat=_StandInGroup(0, 2), expt_dp=_StandInGroup(0, 2)
    )
    model = MockModel(TransformerConfig(num_layers=1, kv_channels=1))
    with (
        _no_global_grid(),
        mock.patch.object(checkpointing, "FullyParallelSaveStrategyWrapper") as wrapper,
        mock.patch.object(checkpointing.dist_checkpointing, "save", return_value=None) as save,
    ):
        save_checkpoint(5, [model], None, None, 0, pg_collection=pg_collection)

    assert wrapper.call_args.args[1] is getattr(pg_collection, field)
    assert save.call_args.args[2] is wrapper.return_value


def test_fully_parallel_ep_dp_load_without_expert_axis_runs_over_dense_dp(
    ckpt_args, tmp_path_dist_ckpt
):
    """Without an expert data-parallel axis, 'ep_dp' saves and loads run over dp_cp_gtp_remat.

    The load takes the group that the save used, and reads no expert group from the global grid.
    """
    args = ckpt_args
    args.ckpt_format = "torch_dist"
    args.use_dist_ckpt = True
    args.use_distributed_optimizer = False
    args.fp16 = False
    args.bf16 = False
    args.ckpt_fully_parallel_save = True
    args.ckpt_fully_parallel_load = True
    args.ckpt_fully_parallel_save_process_group = "ep_dp"
    args.ckpt_fully_parallel_load_process_group = "ep_dp"
    # The real data-parallel ranks, in a group of its own that the asserts can tell apart.
    dense_dp = _StandInGroup(torch.distributed.get_rank(), torch.distributed.get_world_size())
    pg_collection = _stand_in_collection(expt_dp=None, dp_cp_gtp_remat=dense_dp)
    config = TransformerConfig(num_layers=1, kv_channels=1)
    model, restored = MockModel(config), MockModel(config)
    with torch.no_grad():
        model.l.weight.fill_(3)

    # The stand-in groups hold no communicator, so the strategies run without the wrappers.
    def without_wrapper(strategy, *_, **__):
        return strategy

    with (
        TempNamedDir(
            tmp_path_dist_ckpt / "test_fully_parallel_ep_dp_load_without_expert_axis", sync=True
        ) as ckpt_dir,
        _no_global_grid(),
        mock.patch.object(
            checkpointing, "FullyParallelSaveStrategyWrapper", side_effect=without_wrapper
        ) as save_wrapper,
        mock.patch.object(
            checkpointing, "FullyParallelLoadStrategyWrapper", side_effect=without_wrapper
        ) as load_wrapper,
    ):
        args.load = str(ckpt_dir)
        args.save = str(ckpt_dir)
        args.save_tokenizer_assets = False
        set_args(args)
        sync_checkpoint_config(args)
        save_checkpoint(123, [model], None, None, 456, pg_collection=pg_collection)
        loaded = load_checkpoint([restored], None, None, pg_collection=pg_collection)

    assert loaded == (123, 456)
    assert torch.equal(restored.l.weight, model.l.weight)
    assert save_wrapper.call_args.args[1] is dense_dp
    assert load_wrapper.call_args.args[1] is dense_dp
