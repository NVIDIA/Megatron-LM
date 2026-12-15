# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Does every rank get its OWN cuda_rng_tracker state back from a checkpoint?

The tracker streams are seeded per rank (tensor_parallel/random.py), e.g.
``expert_parallel_seed = seed + 1024 + 100 * ep_rank + etp_rank``. When ``get_rng_state`` keyed on
``(pp, tp)`` with ``replica_id=dp_cp_rank``, expert parallelism became a replica axis: one rank's
state was written and its peers restored it, so only expert-parallel rank 0 resumed on the stream
it had saved.
"""

from types import SimpleNamespace

import pytest
import torch

import megatron.training.checkpointing as checkpointing
from megatron.core import mpu, tensor_parallel
from megatron.core.dist_checkpointing import load, save
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

# tp * pp * cp * dp == 8, with ep dividing dp. cp earns its rows because a (pp, tp, dp) key
# passes at cp=1 and only collides differing ranks at cp=2.
LAYOUTS = [
    (1, 1, 1, 2),
    (2, 1, 1, 2),
    (1, 2, 1, 2),
    (1, 1, 2, 2),
    (2, 2, 1, 2),
    (2, 1, 2, 2),
    (1, 2, 2, 2),
]


@pytest.mark.parametrize(('tp', 'pp', 'cp', 'ep'), LAYOUTS)
class TestRNGStateCheckpoint:
    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_each_rank_restores_the_state_it_saved(
        self, tmp_path_dist_ckpt, monkeypatch, tp, pp, cp, ep
    ):
        Utils.initialize_model_parallel(
            tp, pp, context_parallel_size=cp, expert_model_parallel_size=ep
        )
        # get_rng_state reads only args.data_parallel_random_init.
        monkeypatch.setattr(
            checkpointing, 'get_args', lambda: SimpleNamespace(data_parallel_random_init=False)
        )
        # Seeds every tracker stream as a function of this rank's position on each parallel axis.
        tensor_parallel.model_parallel_cuda_manual_seed(123)

        def rng_sharded_object():
            return checkpointing.get_rng_state(
                'torch_dist',
                mpu.get_tensor_model_parallel_group(),
                mpu.get_pipeline_model_parallel_group(),
                dp_cp_group=mpu.get_data_parallel_group(with_context_parallel=True),
                dp_group=mpu.get_data_parallel_group(),
            )

        # get_states() copies the dict but not the tensors, so clone to survive re-seeding.
        expected = {
            k: v.clone() for k, v in tensor_parallel.get_cuda_rng_tracker().get_states().items()
        }

        with TempNamedDir(tmp_path_dist_ckpt / f'rng_{tp}_{pp}_{cp}_{ep}') as ckpt_dir:
            save({'rng_state': rng_sharded_object()}, ckpt_dir)

            # Perturb every stream, so a load that silently restores nothing cannot pass.
            tensor_parallel.model_parallel_cuda_manual_seed(456)

            loaded = load({'rng_state': rng_sharded_object()}, ckpt_dir)['rng_state']

        restored = loaded[0]['rng_tracker_states']
        for name, want in expected.items():
            assert name in restored, f"'{name}' missing after load on rank {Utils.rank}"
            assert torch.equal(want, restored[name]), (
                f"rank {Utils.rank} restored a different '{name}' stream than it saved "
                f"(tp={tp} pp={pp} cp={cp} ep={ep}) -- the shard key does not separate this rank "
                f"from its peers on some parallel axis"
            )


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('dp_random_init', [False, True])
def test_fsdp_rng_roundtrip_with_expert_parallelism(
    tmp_path_dist_ckpt, monkeypatch, legacy, dp_random_init
):
    """Exercise DCP's flattened metadata and the actual tensors it populates on each rank."""
    import torch.distributed.checkpoint as dcp

    Utils.initialize_model_parallel(1, 1, context_parallel_size=2, expert_model_parallel_size=2)
    try:
        monkeypatch.setattr(
            checkpointing,
            'get_run_config',
            lambda: SimpleNamespace(rng=SimpleNamespace(data_parallel_random_init=dp_random_init)),
        )
        dp = mpu.get_data_parallel_group()
        dp_cp = mpu.get_data_parallel_group(with_context_parallel=True)
        tp = mpu.get_tensor_model_parallel_group()
        pp = mpu.get_pipeline_model_parallel_group()

        def local_state():
            return checkpointing.get_rng_state(
                'fsdp_dtensor', tp, pp, dp_cp_group=dp_cp, dp_group=dp
            )

        # Old pair keys contain at most one list entry for each DP rank across all CP
        # and EP ranks. Use distinct CPU streams per DP rank to verify list selection.
        cpu_seed = dp.rank() if legacy and dp_random_init else 0 if legacy else Utils.rank
        torch.manual_seed(123 + cpu_seed)
        tensor_parallel.model_parallel_cuda_manual_seed(123)
        expected_cpu = torch.get_rng_state().clone()
        expected = {
            k: v.clone() for k, v in tensor_parallel.get_cuda_rng_tracker().get_states().items()
        }
        if legacy:
            saved = {'(0, 0)': checkpointing.get_rng_state('torch', tp, pp, dp_cp, dp)}
        else:
            saved = local_state()
            assert isinstance(next(iter(saved.values())), dict)
        with TempNamedDir(tmp_path_dist_ckpt / 'fsdp_dp_cp_rng') as ckpt_dir:
            dcp.save({'rng_state': saved}, checkpoint_id=ckpt_dir)
            torch.manual_seed(987)
            tensor_parallel.model_parallel_cuda_manual_seed(456)
            metadata = dcp.FileSystemReader(ckpt_dir).read_metadata().state_dict_metadata
            template = checkpointing._fsdp_rng_load_template(
                local_state(),
                metadata,
                0,
                0,
                (1, 1, dp_cp.size()),
                dp.size() if dp_random_init else 1,
            )
            assert template is not None
            state = {'rng_state': template}
            dcp.load(state, checkpoint_id=ckpt_dir)
        restored = next(iter(state['rng_state'].values()))
        if legacy:
            restored = restored[dp.rank() if dp_random_init else 0]
        else:
            for name, rng in expected.items():
                assert torch.equal(restored['rng_tracker_states'][name], rng), (Utils.rank, name)
        assert torch.equal(restored['torch_rng_state'], expected_cpu)
    finally:
        Utils.destroy_model_parallel()


def test_fsdp_rng_skips_resharded_grid():
    state = {'(0, 0, 0)': {}}
    metadata = {f'rng_state.(0, 0, {rank}).torch_rng_state': object() for rank in range(4)}
    assert checkpointing._fsdp_rng_load_template(state, metadata, 0, 0, (1, 1, 2), 1) is None
    legacy = {f'rng_state.(0, 0).{rank}.torch_rng_state': object() for rank in range(4)}
    assert checkpointing._fsdp_rng_load_template(state, legacy, 0, 0, (1, 1, 8), 2) is None
    # TP rank zero still exists in this run, but all ranks must skip the same stale grid.
    assert checkpointing._fsdp_rng_load_template(state, legacy, 0, 0, (1, 2, 4), 4) is None


@pytest.mark.parametrize(
    'field', ['context_parallel_size', 'expert_model_parallel_size', 'world_size']
)
def test_fsdp_rng_checks_saved_topology(field):
    current = SimpleNamespace(context_parallel_size=2, expert_model_parallel_size=2)
    saved_args = SimpleNamespace(world_size=4)
    saved_model = {'transformer': vars(current).copy()}
    assert checkpointing._fsdp_rng_layout_matches(saved_model, saved_args, current, 4)
    if field == 'world_size':
        saved_args.world_size = 8
    else:
        saved_model['transformer'][field] = 1
    assert not checkpointing._fsdp_rng_layout_matches(saved_model, saved_args, current, 4)
