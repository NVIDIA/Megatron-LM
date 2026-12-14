# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.moe_logging import (
    MoEMetricsTracker,
    destroy_moe_metrics_tracker,
    get_moe_metrics_tracker,
)
from megatron.core.transformer.moe.moe_utils import reduce_aux_losses_tracker_across_ranks
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import get_pg_rank, get_pg_size
from tests.unit_tests.test_utilities import Utils


def _make_mock_group(name: str, size: int):
    return SimpleNamespace(name=name, size=lambda: size)


class TestMoEMetricsTrackerUnit:
    """Single-process unit tests for MoEMetricsTracker reduction order and PP alignment."""

    @pytest.mark.parametrize("include_cp", [False, True])
    def test_sync_metrics_reduces_stage_local_before_pp(self, include_cp):
        tracker = MoEMetricsTracker()
        pp_group = _make_mock_group("pp", 2)
        tp_cp_group = _make_mock_group("tp_cp", 4)
        avg_group = _make_mock_group("avg", 2)
        pg = ProcessGroupCollection(
            pp=pp_group,
            dp=_make_mock_group("dp", 2),
            dp_gtp_remat=_make_mock_group("dp_gtp_remat", 4),
        )
        if include_cp:
            pg.dp_cp_gtp_remat = _make_mock_group("dp_cp_gtp_remat", 8)

        tracker.record(
            "load_balancing_loss",
            torch.tensor(1.0),
            layer_number=1,
            num_layers=4,
            reduce_group=tp_cp_group,
            avg_group=avg_group,
            needs_dp_avg=True,
        )

        call_order = []

        def fake_all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None):
            call_order.append((group.name, op))

        def fake_all_gather_object(out_list, obj, group=None):
            for idx in range(len(out_list)):
                out_list[idx] = dict(obj)

        with (
            mock.patch.object(torch.distributed, "is_initialized", return_value=True),
            mock.patch.object(torch.distributed, "all_reduce", side_effect=fake_all_reduce),
            mock.patch.object(
                torch.distributed, "all_gather_object", side_effect=fake_all_gather_object
            ),
        ):
            tracker._sync_metrics(["load_balancing_loss"], pg_collection=pg)

        assert call_order == [
            ("tp_cp", torch.distributed.ReduceOp.SUM),
            ("avg", torch.distributed.ReduceOp.AVG),
            ("dp_cp_gtp_remat" if include_cp else "dp_gtp_remat", torch.distributed.ReduceOp.AVG),
            ("pp", torch.distributed.ReduceOp.SUM),
        ]

    def test_force_initialize_with_track_names_skips_pp_all_gather(self):
        tracker = MoEMetricsTracker()
        pp_group = _make_mock_group("pp", 4)
        dp_group = _make_mock_group("dp", 2)
        pg = ProcessGroupCollection(pp=pp_group, dp_gtp_remat=dp_group)

        all_reduce_groups = []

        def fake_all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None):
            all_reduce_groups.append(group.name)

        with (
            mock.patch.object(torch.distributed, "is_initialized", return_value=True),
            mock.patch.object(torch.distributed, "all_reduce", side_effect=fake_all_reduce),
            mock.patch.object(torch.distributed, "all_gather_object") as mock_gather,
        ):
            tracker.report(
                loss_scale=1.0,
                iteration=1,
                force_initialize=True,
                track_names=["load_balancing_loss"],
                num_layers=4,
                num_moe_layers=2,
                pg_collection=pg,
            )

        mock_gather.assert_not_called()
        # Non-MoE placeholders from ensure_initialized only participate in PP all_reduce.
        assert all_reduce_groups == ["pp"]
        assert tracker.metrics["load_balancing_loss"].needs_dp_avg is False

    def test_align_metrics_across_pp_rejects_shape_mismatch(self):
        tracker = MoEMetricsTracker()
        pp_group = _make_mock_group("pp", 2)
        tracker.record("load_balancing_loss", torch.tensor(1.0), layer_number=1, num_layers=4)

        def fake_all_gather_object(out_list, obj, group=None):
            out_list[0] = dict(obj)
            out_list[1] = {"load_balancing_loss": ((8,), torch.float32, "cpu")}

        with (
            mock.patch.object(torch.distributed, "is_initialized", return_value=True),
            mock.patch.object(
                torch.distributed, "all_gather_object", side_effect=fake_all_gather_object
            ),
        ):
            with pytest.raises(RuntimeError, match="mismatched shape/dtype"):
                tracker._align_metrics_across_pp(["load_balancing_loss"], pp_group)


class TestMoEMetricsTrackerDistributed:
    """Distributed regression tests for #1444 (PP stages without MoE layers)."""

    def teardown_method(self, method):
        destroy_moe_metrics_tracker()
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_reduce_aux_losses_no_hang_when_first_pp_stage_has_no_moe_layers(self):
        if Utils.world_size < 2:
            pytest.skip("Requires at least 2 GPUs for PP >= 2")

        pp_size = min(Utils.world_size, 8)
        Utils.initialize_model_parallel(pipeline_model_parallel_size=pp_size)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        pp_rank = get_pg_rank(pg.pp)

        # Match #1444: first PP stage owns only dense layers (no MoE layers).
        num_layers = pp_size * 2
        moe_layer_freq = [0, 0] + [1] * (num_layers - 2)
        num_moe_layers = sum(moe_layer_freq)

        # 1) Direct reduce_aux_losses_tracker_across_ranks() with track_names=None (#1444 repro).
        destroy_moe_metrics_tracker()
        tracker = get_moe_metrics_tracker()
        for local_idx in range(2):
            layer_num = pp_rank * 2 + local_idx + 1
            if moe_layer_freq[layer_num - 1] == 1:
                tracker.record(
                    "load_balancing_loss",
                    torch.tensor(float(layer_num), device="cuda"),
                    layer_number=layer_num,
                    num_layers=num_layers,
                    reduce_group=pg.tp_cp,
                )

        reduce_aux_losses_tracker_across_ranks(pg_collection=pg)
        expected = torch.tensor(
            [float(i + 1) if moe_layer_freq[i] else 0.0 for i in range(num_layers)], device="cuda"
        )
        assert "load_balancing_loss" in tracker.metrics
        torch.testing.assert_close(tracker.metrics["load_balancing_loss"].values, expected)

        # 2) report(force_initialize=False) and report(force_initialize=True, track_names=None).
        for force_init in (False, True):
            destroy_moe_metrics_tracker()
            tracker = get_moe_metrics_tracker()
            for local_idx in range(2):
                layer_num = pp_rank * 2 + local_idx + 1
                if moe_layer_freq[layer_num - 1] == 1:
                    tracker.record(
                        "load_balancing_loss",
                        torch.tensor(float(layer_num), device="cuda"),
                        layer_number=layer_num,
                        num_layers=num_layers,
                        reduce_group=pg.tp_cp,
                    )
            total_loss_dict = {}
            tracker.report(
                loss_scale=1.0,
                iteration=1,
                force_initialize=force_init,
                track_names=None,
                num_layers=num_layers,
                num_moe_layers=num_moe_layers,
                total_loss_dict=total_loss_dict,
                pg_collection=pg,
            )
            expected_mean = expected.sum().item() / num_moe_layers
            assert "load_balancing_loss" in total_loss_dict
            assert total_loss_dict["load_balancing_loss"].item() == pytest.approx(
                expected_mean, rel=1e-6, abs=1e-6
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("moe_pp_rank", [0, 1])
    def test_report_force_initialize_parity_when_non_moe_stage_logs(self, moe_pp_rank):
        if Utils.world_size < 8 or Utils.world_size % 8 != 0:
            pytest.skip("Requires world_size divisible by 8 (PP=2, TP=2, CP=2, DP>=1)")

        tp_size, cp_size, pp_size = 2, 2, 2
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=pp_size,
            context_parallel_size=cp_size,
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        pp_rank = get_pg_rank(pg.pp)
        tp_rank = get_pg_rank(pg.tp)
        cp_rank = get_pg_rank(pg.cp)
        dp_rank = get_pg_rank(pg.dp)
        dp_size = get_pg_size(pg.dp)
        tp_cp_size = get_pg_size(pg.tp_cp)
        tp_dp_cp_size = get_pg_size(pg.tp_dp_cp)

        destroy_moe_metrics_tracker()
        tracker = get_moe_metrics_tracker()
        num_layers = 4

        # Verify across 2 iterations (testing clear() + entry reuse).
        for step in (1, 2):
            scale = float(step)
            if pp_rank == moe_pp_rank:
                val_lb = torch.tensor(scale * 1.0 / tp_cp_size, device="cuda")
                val_seq = torch.tensor(scale * 3.0 / tp_cp_size, device="cuda")
                val_glb = torch.tensor(scale * 2.0 / tp_dp_cp_size, device="cuda")
                val_z = torch.tensor(
                    scale * float(1 + tp_rank + 2 * cp_rank + 4 * dp_rank), device="cuda"
                )
                for layer_num in (moe_pp_rank * 2 + 1, moe_pp_rank * 2 + 2):
                    tracker.record(
                        "load_balancing_loss",
                        val_lb,
                        layer_number=layer_num,
                        num_layers=num_layers,
                        reduce_group=pg.tp_cp,
                        needs_dp_avg=True,
                    )
                    tracker.record(
                        "seq_load_balancing_loss",
                        val_seq,
                        layer_number=layer_num,
                        num_layers=num_layers,
                        reduce_group=pg.tp_cp,
                        needs_dp_avg=True,
                    )
                    tracker.record(
                        "global_load_balancing_loss",
                        val_glb,
                        layer_number=layer_num,
                        num_layers=num_layers,
                        reduce_group=pg.tp_dp_cp,
                        needs_dp_avg=False,
                    )
                    tracker.record(
                        "z_loss",
                        val_z,
                        layer_number=layer_num,
                        num_layers=num_layers,
                        avg_group=pg.tp_dp_cp,
                        needs_dp_avg=True,
                    )

            total_loss_dict = {}
            tracker.report(
                loss_scale=1.0,
                iteration=step,
                force_initialize=True,
                track_names=[
                    "load_balancing_loss",
                    "seq_load_balancing_loss",
                    "global_load_balancing_loss",
                    "z_loss",
                ],
                num_layers=num_layers,
                num_moe_layers=2,
                total_loss_dict=total_loss_dict,
                pg_collection=pg,
            )

            expected_z = (
                scale
                * sum(
                    1 + t + 2 * c + 4 * d
                    for t in range(tp_size)
                    for c in range(cp_size)
                    for d in range(dp_size)
                )
                / tp_dp_cp_size
            )
            assert total_loss_dict["load_balancing_loss"].item() == pytest.approx(
                scale * 1.0, rel=1e-5, abs=1e-5
            )
            assert total_loss_dict["seq_load_balancing_loss"].item() == pytest.approx(
                scale * 3.0, rel=1e-5, abs=1e-5
            )
            assert total_loss_dict["global_load_balancing_loss"].item() == pytest.approx(
                scale * 2.0, rel=1e-5, abs=1e-5
            )
            assert total_loss_dict["z_loss"].item() == pytest.approx(expected_z, rel=1e-5, abs=1e-5)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_asymmetric_metric_insertion_order_across_pp_stages(self):
        if Utils.world_size < 2:
            pytest.skip("Requires at least 2 GPUs for PP=2")

        Utils.initialize_model_parallel(pipeline_model_parallel_size=2)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        pp_rank = get_pg_rank(pg.pp)

        destroy_moe_metrics_tracker()
        tracker = get_moe_metrics_tracker()
        if pp_rank == 0:
            tracker.record("z_loss", torch.tensor(10.0, device="cuda"), 1, 2, avg_group=pg.tp_dp_cp)
            tracker.record(
                "load_balancing_loss", torch.tensor(2.0, device="cuda"), 1, 2, reduce_group=pg.tp_cp
            )
        else:
            tracker.record(
                "load_balancing_loss", torch.tensor(4.0, device="cuda"), 2, 2, reduce_group=pg.tp_cp
            )
            tracker.record("z_loss", torch.tensor(20.0, device="cuda"), 2, 2, avg_group=pg.tp_dp_cp)

        total_loss_dict = {}
        tracker.report(
            loss_scale=1.0,
            iteration=1,
            force_initialize=False,
            num_layers=2,
            num_moe_layers=2,
            total_loss_dict=total_loss_dict,
            pg_collection=pg,
        )
        assert total_loss_dict["load_balancing_loss"].item() == pytest.approx(3.0, abs=1e-5)
        assert total_loss_dict["z_loss"].item() == pytest.approx(15.0, abs=1e-5)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_real_topk_router_pp_stage_without_moe_layers(self):
        if Utils.world_size < 4 or Utils.world_size % 4 != 0:
            pytest.skip("Requires world_size divisible by 4 (PP=2, TP=2, DP>=1)")

        Utils.initialize_model_parallel(
            tensor_model_parallel_size=2, pipeline_model_parallel_size=2
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        pp_rank = get_pg_rank(pg.pp)

        config = TransformerConfig(
            num_layers=4,
            hidden_size=16,
            num_attention_heads=4,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_router_load_balancing_type=["aux_loss", "global_aux_loss"],
            moe_aux_loss_coeff=[1e-2, 1e-2],
            moe_z_loss_coeff=1e-2,
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.bfloat16,
            sequence_parallel=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            add_bias_linear=False,
            use_cpu_initialization=True,
        )

        destroy_moe_metrics_tracker()
        tracker = get_moe_metrics_tracker()

        # Only PP stage 0 holds MoE routers; PP stage 1 (is_last_rank) has only dense / loss layers.
        if pp_rank == 0:
            torch.manual_seed(1234 + Utils.rank)
            router = TopKRouter(config=config, pg_collection=pg).cuda().train()
            router.layer_number = 1
            hidden = torch.randn(
                (8, 2, 16), device="cuda", dtype=torch.bfloat16, requires_grad=True
            )
            router(hidden)

        total_loss_dict = {}
        tracker.report(
            loss_scale=1.0,
            iteration=1,
            force_initialize=True,
            track_names=["load_balancing_loss", "global_load_balancing_loss", "z_loss"],
            num_layers=4,
            num_moe_layers=1,
            total_loss_dict=total_loss_dict,
            pg_collection=pg,
        )

        reported = torch.tensor(
            [
                total_loss_dict["load_balancing_loss"].item(),
                total_loss_dict["global_load_balancing_loss"].item(),
                total_loss_dict["z_loss"].item(),
            ],
            device="cuda",
            dtype=torch.float32,
        )
        gathered = [torch.empty_like(reported) for _ in range(Utils.world_size)]
        torch.distributed.all_gather(gathered, reported)
        for other in gathered:
            torch.testing.assert_close(reported, other, rtol=1e-5, atol=1e-5)
        assert reported[0].item() > 0.0
        assert reported[1].item() > 0.0
        assert reported[2].item() > 0.0
