# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import json
import os
from pathlib import Path

import pytest
import torch

from megatron.core.dist_checkpointing import ShardedTensor, load, save, validation
from megatron.core.dist_checkpointing.core import CheckpointingException
from megatron.core.dist_checkpointing.validation import (
    save_integrity_manifest,
    verify_integrity_manifest,
)
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


@pytest.fixture
def init_model_parallel():
    """Init torch distributed."""
    Utils.initialize_model_parallel(1, 1)
    yield  # Run the actual test.
    Utils.destroy_model_parallel()


class TestIntegrity:
    def test_save_verify_integrity_manifest_with_ckpt(self, tmp_path_dist_ckpt):
        Utils.initialize_model_parallel(1, 1)
        state_dict = {
            'sd_keyA': ShardedTensor.from_rank_offsets(
                'keyA', torch.ones(1, 1), replica_id=Utils.rank
            ),
            'rank': 0,
        }
        load_state_dict = {
            'sd_keyA': ShardedTensor.from_rank_offsets(
                'keyA', torch.empty(1, 1), replica_id=Utils.rank
            )
        }

        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_save_integrity_manifest', sync=True
        ) as ckpt_dir:
            save(state_dict, ckpt_dir, verify_integrity=True)

            integrity_file = Path(ckpt_dir / "integrity.json")
            assert integrity_file.is_file(), "integrity.json doesn't exist."

            with open(integrity_file, "r") as f:
                data = json.load(f)
                files = list(data["files"].keys())

            assert "__0_0.distcp" in files
            assert len(data["files"]["__0_0.distcp"]) == 64

            loaded_state_dict = load(load_state_dict, ckpt_dir, verify_integrity=True)

        Utils.destroy_model_parallel()

    @pytest.mark.flaky
    @pytest.mark.flaky_in_dev
    def test_save_verify_integrity_manifest_directly(self, init_model_parallel, tmp_path_dist_ckpt):
        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_save_integrity_manifest_directly', sync=True
        ) as ckpt_dir:
            metadata_file = Path(ckpt_dir / "metadata.json")
            if torch.distributed.get_rank() == 0:
                with open(metadata_file, "w") as f:
                    data = {"test_metadata": 1}
                    json.dump(data, f)
                save_integrity_manifest(ckpt_dir)
            torch.distributed.barrier()
            integrity_file = Path(ckpt_dir / "integrity.json")
            assert integrity_file.is_file(), "integrity.json doesn't exist."

            with open(integrity_file, "r") as f:
                data = json.load(f)
                files = list(data["files"].keys())

            assert len(files) == 1
            assert len(data["files"]["metadata.json"]) == 64

            verify_integrity_manifest(ckpt_dir)

    def test_save_verify_integrity_manifest_error(self, init_model_parallel, tmp_path_dist_ckpt):
        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_save_integrity_manifest_error', sync=True
        ) as ckpt_dir:
            metadata_file = Path(ckpt_dir / "metadata.json")

            if torch.distributed.get_rank() == 0:
                with open(metadata_file, "w") as f:
                    data = {"test_metadata": 1}
                    json.dump(data, f)
                save_integrity_manifest(ckpt_dir)
            torch.distributed.barrier()

            if torch.distributed.get_rank() == 0:
                with open(metadata_file, "w") as f:
                    data = {"test_metadata": 11}
                    json.dump(data, f)
            torch.distributed.barrier()

            # CheckpointingException, hash mismatch
            with pytest.raises(CheckpointingException):
                verify_integrity_manifest(ckpt_dir)

    @pytest.mark.parametrize(
        "manifest_content",
        [
            "{truncated",  # invalid JSON
            "[1, 2, 3]",  # top level is not an object
            '{"algorithm": "sha256"}',  # missing "files"
            '{"algorithm": "sha256", "files": {"metadata.json": null}}',  # null hash
        ],
        ids=["invalid_json", "non_dict_top_level", "missing_files", "null_hash"],
    )
    def test_verify_integrity_manifest_malformed(
        self, init_model_parallel, tmp_path_dist_ckpt, manifest_content
    ):
        # A malformed manifest must raise CheckpointingException on every rank
        # (rank 0 must still reach the broadcast) instead of hanging other ranks.
        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_verify_integrity_manifest_malformed', sync=True
        ) as ckpt_dir:
            if torch.distributed.get_rank() == 0:
                with open(Path(ckpt_dir / "metadata.json"), "w") as f:
                    json.dump({"test_metadata": 1}, f)
                with open(Path(ckpt_dir / "integrity.json"), "w") as f:
                    f.write(manifest_content)
            torch.distributed.barrier()

            with pytest.raises(CheckpointingException):
                verify_integrity_manifest(ckpt_dir)

    def test_verify_integrity_manifest_unexpected_error_on_rank0(
        self, init_model_parallel, tmp_path_dist_ckpt, monkeypatch
    ):
        # A non-CheckpointingException (and non-OSError) raised while hashing on rank 0
        # must still be broadcast, so every rank raises CheckpointingException.
        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_verify_integrity_manifest_unexpected_error', sync=True
        ) as ckpt_dir:
            if torch.distributed.get_rank() == 0:
                with open(Path(ckpt_dir / "metadata.json"), "w") as f:
                    json.dump({"test_metadata": 1}, f)
                save_integrity_manifest(ckpt_dir)
            torch.distributed.barrier()

            def _raise_runtime_error(file_path):
                raise RuntimeError("simulated hashing failure")

            # Only rank 0 reads the manifest and hashes files, so the patch matters there.
            monkeypatch.setattr(validation, "_compute_file_hash", _raise_runtime_error)

            with pytest.raises(CheckpointingException, match="simulated hashing failure"):
                verify_integrity_manifest(ckpt_dir)

    def test_subgroup_verify_integrity_and_sharding_validation(
        self, init_model_parallel, tmp_path_dist_ckpt
    ):
        """Subgroup load(process_group=...) must enforce integrity and sharding validation."""
        world_size = torch.distributed.get_world_size()
        if world_size < 2:
            pytest.skip("Subgroup validation test requires at least 2 ranks.")

        rank = torch.distributed.get_rank()
        mid = world_size // 2
        pg0 = torch.distributed.new_group(list(range(0, mid)))
        pg1 = torch.distributed.new_group(list(range(mid, world_size)))
        my_pg = pg0 if rank < mid else pg1
        my_sub_rank = torch.distributed.get_rank(my_pg)
        my_sub_size = torch.distributed.get_world_size(my_pg)

        try:
            with (
                TempNamedDir(tmp_path_dist_ckpt / "subgroup_good", sync=True) as good_dir,
                TempNamedDir(tmp_path_dist_ckpt / "subgroup_bad", sync=True) as bad_dir,
            ):
                save_sd = {
                    "w": ShardedTensor.from_rank_offsets(
                        "w", torch.full((4, 4), float(rank)), (0, rank, world_size), replica_id=0
                    )
                }
                save(save_sd, good_dir, verify_integrity=True)
                save(save_sd, bad_dir, verify_integrity=True)
                torch.distributed.barrier()

                # Remove integrity.json from bad_dir so pg1's verification must fail
                # independently of pg0's valid checkpoint.
                if rank == 0:
                    (Path(bad_dir) / "integrity.json").unlink()
                torch.distributed.barrier()

                target_dir = good_dir if rank < mid else bad_dir
                load_sd = {
                    "w": ShardedTensor.from_rank_offsets(
                        "w",
                        torch.empty((4 * world_size // my_sub_size, 4)),
                        (0, my_sub_rank, my_sub_size),
                        replica_id=0,
                    )
                }
                if rank < mid:
                    load(
                        load_sd,
                        target_dir,
                        validate_access_integrity=True,
                        verify_integrity=True,
                        process_group=my_pg,
                    )
                else:
                    with pytest.raises(CheckpointingException):
                        load(
                            load_sd,
                            target_dir,
                            validate_access_integrity=False,
                            verify_integrity=True,
                            process_group=my_pg,
                        )
                torch.distributed.barrier()

                # Overlapping or incomplete shards on pg1 (which does not include global rank 0)
                # must be caught by validate_sharding_integrity on pg1's local rank 0.
                if rank >= mid:
                    bad_sharding_sd = {
                        "w": ShardedTensor.from_rank_offsets(
                            "w",
                            torch.empty((4 * world_size // max(2, my_sub_size), 4)),
                            (0, 0, max(2, my_sub_size)),
                            replica_id=0,
                        )
                    }
                    if my_sub_rank == 0:
                        with pytest.raises(CheckpointingException):
                            load(
                                bad_sharding_sd,
                                good_dir,
                                validate_access_integrity=True,
                                verify_integrity=False,
                                process_group=my_pg,
                            )
                    else:
                        load(
                            bad_sharding_sd,
                            good_dir,
                            validate_access_integrity=True,
                            verify_integrity=False,
                            process_group=my_pg,
                        )
                torch.distributed.barrier()
        finally:
            torch.distributed.destroy_process_group(pg0)
            torch.distributed.destroy_process_group(pg1)
