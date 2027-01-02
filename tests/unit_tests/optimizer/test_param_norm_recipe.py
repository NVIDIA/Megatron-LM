# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Exercise a caller-selected rule through real optimizer shards and TE layer forwards."""

import json
from collections.abc import Iterable
from dataclasses import dataclass

import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.param_norm_constraints import (
    ParamNormConstraint,
    ParamNormRecipe,
    UnitNorm,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@dataclass
class _LinearRecipe(ParamNormRecipe):
    # A recipe may carry a process group. Config logging must not try to deepcopy it.
    tp_group: dist.ProcessGroup
    columns: bool
    calls: int = 0

    def __call__(self, chunk: DistributedDataParallel) -> Iterable[ParamNormConstraint]:
        assert chunk.tp_group is self.tp_group
        self.calls += 1
        declare = ParamNormConstraint.columns if self.columns else ParamNormConstraint.rows
        yield declare(chunk.module.weight, UnitNorm())


def _tile(
    matrix: torch.Tensor, *, columns: bool, tp: dist.ProcessGroup, gtp: dist.ProcessGroup | None
) -> torch.Tensor:
    """Select this rank's TP slice, then its GTP rows within that slice."""
    tp_tile = matrix.chunk(tp.size(), dim=1 if columns else 0)[tp.rank()]
    return tp_tile if gtp is None else tp_tile.chunk(gtp.size(), dim=0)[gtp.rank()]


@pytest.mark.parametrize(
    "gtp_size,columns",
    [(1, True), (2, True), (2, False)],
    ids=["complete-fc2-columns", "gtp-split-fc2-columns", "gtp-partitioned-fc1-rows"],
)
def test_linear_unit_norm_through_optimizer_builder(gtp_size, columns, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("requires the CUDA distributed optimizer")
    if gtp_size == 2 and (Utils.world_size < 8 or Utils.world_size % 4):
        pytest.skip("requires TP2 x GTP2 and at least two DP ranks")
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TERowParallelLinear,
    )

    tp_size = 2 if Utils.world_size >= 4 and Utils.world_size % 2 == 0 else 1
    Utils.initialize_model_parallel(tensor_model_parallel_size=tp_size, gtp_remat_size=gtp_size)
    try:
        model_parallel_cuda_manual_seed(17, force_reset_rng=True)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        size = 256
        config = TransformerConfig(
            num_layers=1,
            hidden_size=size,
            num_attention_heads=4,
            bf16=True,
            params_dtype=torch.bfloat16,
            tensor_model_parallel_size=tp_size,
            gtp_weight_remat_size=gtp_size,
            perform_initialization=False,
        )
        kwargs = dict(
            config=config,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            init_method=torch.nn.init.zeros_,
            pg_collection=pg,
        )
        complete_columns = columns and gtp_size == 1
        # An odd output size puts the DP shard boundary inside an FC2 row.
        output_size = size - 1 if complete_columns else size
        if columns:
            layer = TERowParallelLinear(size, output_size, input_is_parallel=True, **kwargs)
        else:
            layer = TEColumnParallelLinear(size, size, gather_output=False, **kwargs)
        if gtp_size > 1:
            assert layer.weight.is_gtp_weight_remat
            assert layer.weight.group is pg.gtp_remat
        tile_layout = dict(columns=columns, tp=pg.tp, gtp=pg.gtp_remat if gtp_size > 1 else None)

        rng = torch.Generator().manual_seed(2026)
        initial = torch.randint(-32, 33, (output_size, size), generator=rng).cuda().float() / 32
        gradient = torch.randint(2, (output_size, size), generator=rng).cuda().float() * 2 - 1
        lr = 1 / 64
        with torch.no_grad():
            layer.weight.copy_(_tile(initial, **tile_layout))
        ddp = DistributedDataParallel(
            config, DistributedDataParallelConfig(use_distributed_optimizer=True), layer
        )
        recipe = _LinearRecipe(pg.tp, columns)
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                bf16=True,
                use_distributed_optimizer=True,
                lr=lr,
                clip_grad=0.0,
                weight_decay=0.0,
                adam_beta1=0.0,
                adam_beta2=0.0,
                adam_eps=0.0,
                loss_scale=1,
                config_logger_dir=str(tmp_path) if complete_columns else "",
            ),
            [ddp],
            pg_collection=pg,
            param_norm_recipe=recipe,
        )
        if complete_columns:
            assert recipe.calls == 1
            path = (
                tmp_path / f"DistributedOptimizer.rank_{parallel_state.get_all_ranks()}.iter0.json"
            )
            assert json.loads(path.read_text())
        layer.weight.main_grad.copy_(_tile(gradient, **tile_layout))
        assert optimizer.step()[0]

        # Each optimizer owns a slice of a TP/GTP tile. Reconstruct the full master independently
        # of the norm mapping, including on ranks that own no optimizer slice.
        [owner] = optimizer.chained_optimizers
        start, end = owner._local_param_range(layer.weight)
        if complete_columns and Utils.world_size in (2, 4, 8):
            mid_row = torch.tensor(
                int(start < end and start % layer.weight.size(1) != 0), device=layer.weight.device
            )
            dist.all_reduce(mid_row, group=owner.data_parallel_group)
            assert mid_row.item() > 0
        local_master = torch.zeros_like(layer.weight, dtype=torch.float32)
        if start < end:
            local_master.flatten()[start:end].copy_(layer.weight.main_param.detach())
        masters = torch.zeros_like(initial)
        _tile(masters, **tile_layout).copy_(local_master)
        dist.all_reduce(masters)
        expected = torch.nn.functional.normalize(
            (initial - lr * gradient).double(), dim=0 if columns else 1
        )
        torch.testing.assert_close(masters, expected.float(), atol=1e-7, rtol=2e-6)

        # Each one-hot token reads a column of the published BF16 weight in the next forward.
        tokens = torch.eye(size, dtype=torch.bfloat16, device=initial.device)
        if columns:
            tokens = tokens.chunk(tp_size, dim=1)[pg.tp.rank()].contiguous()
        with torch.no_grad():
            output, _ = ddp(tokens[:, None, :])
        published = (
            masters.bfloat16()
            if columns
            else masters.bfloat16().chunk(tp_size, dim=0)[pg.tp.rank()]
        )
        torch.testing.assert_close(output[:, 0], published.T, rtol=0, atol=0)
        torch.testing.assert_close(
            layer.weight, _tile(masters, **tile_layout).bfloat16(), rtol=0, atol=0
        )

        if complete_columns:
            # A skipped update must preserve both masters and published weights and record no events.
            optimizer.consume_zero_norm_skip_count()
            layer.weight.main_grad.fill_(float("inf"))
            assert not optimizer.step()[0]
            if start < end:
                assert torch.equal(layer.weight.main_param, local_master.flatten()[start:end])
            assert torch.equal(layer.weight, _tile(masters, **tile_layout).bfloat16())
            assert optimizer.consume_zero_norm_skip_count() is None
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("pp_size", [1, 2], ids=["dp-four", "tied-stages"])
def test_unit_norm_masters_agree_across_copies(pp_size):
    """Compare independently normalized masters across two instances and, at PP2, tied stages."""
    if not torch.cuda.is_available() or Utils.world_size != 8:
        pytest.skip("requires eight GPUs for two optimizer instances at PP1 or PP2")
    Utils.initialize_model_parallel(
        pipeline_model_parallel_size=pp_size, num_distributed_optimizer_instances=2
    )
    try:
        config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            bf16=True,
            params_dtype=torch.bfloat16,
            pipeline_model_parallel_size=pp_size,
            pipeline_dtype=torch.bfloat16,
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        layer = torch.nn.Linear(128, 128, bias=False, device="cuda", dtype=torch.bfloat16)
        layer.config = config
        weight = layer.weight
        if pp_size == 2:
            weight.shared_embedding = True
            weight.shared = not parallel_state.is_pipeline_first_stage()
        gen = torch.Generator(device="cuda").manual_seed(233)
        with torch.no_grad():
            # Interleave large and small values in every DP shard to expose FP32 sum order.
            values = torch.randn(weight.shape, generator=gen, device="cuda")
            exponents = torch.arange(weight.size(0), device="cuda") % 17 - 8
            weight.copy_(torch.ldexp(values, exponents[:, None]))
        ddp = DistributedDataParallel(
            config,
            DistributedDataParallelConfig(
                use_distributed_optimizer=True, num_distributed_optimizer_instances=2
            ),
            layer,
        )
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                bf16=True, use_distributed_optimizer=True, lr=1 / 64, weight_decay=0, clip_grad=0
            ),
            [ddp],
            pg_collection=pg,
            param_norm_recipe=_LinearRecipe(pg.tp, columns=True),
        )
        [owner] = optimizer.chained_optimizers
        assert owner.data_parallel_group.size() == Utils.world_size // (2 * pp_size)
        for _ in range(3):
            weight.main_grad.copy_(torch.randn(weight.shape, generator=gen, device="cuda"))
            assert optimizer.step()[0]

            # Assemble each full FP32 copy only within the DP shard group that computed it.
            start, end = owner._local_param_range(weight)
            copy = torch.zeros_like(weight, dtype=torch.float32)
            if start < end:
                copy.flatten()[start:end].copy_(weight.main_param.detach())
            dist.all_reduce(copy, group=owner.data_parallel_group)
            # Finish every collective before reporting a bad copy on any pipeline stage.
            # Use the FP32 defaults from torch.testing.assert_close.
            unit = torch.allclose(
                copy.norm(dim=0), torch.ones_like(copy[0]), rtol=1.3e-6, atol=1e-5
            )
            reference = copy.clone()
            dist.broadcast(reference, src=0)
            bad = int(not unit or not torch.equal(copy, reference))
            differs = torch.tensor(bad, device=weight.device)
            dist.all_reduce(differs, op=dist.ReduceOp.MAX)
            assert differs.item() == 0, "FP32 masters differ across copies or are not unit norm"
    finally:
        Utils.destroy_model_parallel()
