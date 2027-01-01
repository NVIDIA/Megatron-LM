# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.moe_logging import MoEMetricsTracker
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("predeclare", [True, False])
def test_moe_metrics_with_a_dense_pipeline_stage(predeclare):
    """Every stage should see the TP sum and mean, even when only one stage has a router."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups(
            required_pgs=["pp", "tp_cp", "dp_cp_gtp_remat"]
        )
        tracker = MoEMetricsTracker()
        name = "load_balancing_loss"
        names = [name, "z_loss"] if groups.pp.rank() == 0 else ["z_loss", name]
        observed = []
        for step, owner in enumerate((0, 1)):
            if groups.pp.rank() == owner:
                value = torch.tensor(float(groups.tp_cp.rank() + 1), device="cuda")
                tracker.record(name, value, owner + 1, num_layers=2, reduce_group=groups.tp_cp)
                tracker.record(
                    "z_loss", value * 10, owner + 1, num_layers=2, avg_group=groups.tp_cp
                )

            losses = {}
            tracker.report(
                loss_scale=1.0,
                iteration=step,
                num_layers=2,
                num_moe_layers=1,
                force_initialize=predeclare,
                track_names=names if predeclare else None,
                total_loss_dict=losses,
                pg_collection=groups,
            )
            observed.append((losses[name].item(), losses["z_loss"].item()))
        assert observed == [(3.0, 15.0), (3.0, 15.0)]
    finally:
        Utils.destroy_model_parallel()
