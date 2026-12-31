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
    EmbeddingMinNorm,
    ParamNormConstraint,
    ParamNormRecipe,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@dataclass
class _LinearRecipe(ParamNormRecipe):
    # A recipe may carry a process group. Config logging must not try to deepcopy it.
    tp_group: dist.ProcessGroup
    calls: int = 0

    def __call__(self, chunk: DistributedDataParallel) -> Iterable[ParamNormConstraint]:
        assert chunk.tp_group is self.tp_group
        self.calls += 1
        yield ParamNormConstraint.rows(chunk.module.weight, EmbeddingMinNorm(32.0))


def _tile(
    matrix: torch.Tensor, *, tp: dist.ProcessGroup, gtp: dist.ProcessGroup | None
) -> torch.Tensor:
    """Select this rank's TP slice, then its GTP rows within that slice."""
    tp_tile = matrix.chunk(tp.size(), dim=0)[tp.rank()]
    return tp_tile if gtp is None else tp_tile.chunk(gtp.size(), dim=0)[gtp.rank()]


def test_explicit_row_floor_through_optimizer_builder(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("requires the CUDA distributed optimizer")
    from megatron.core.extensions.transformer_engine import TEColumnParallelLinear

    gtp_size = 2 if Utils.world_size >= 8 and Utils.world_size % 4 == 0 else 1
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
        layer = TEColumnParallelLinear(size, size, gather_output=False, **kwargs)
        if gtp_size > 1:
            assert layer.weight.is_gtp_weight_remat
            assert layer.weight.group is pg.gtp_remat
        tile_layout = dict(tp=pg.tp, gtp=pg.gtp_remat if gtp_size > 1 else None)

        rng = torch.Generator().manual_seed(2026)
        initial = torch.randint(-32, 33, (size, size), generator=rng).cuda().float() / 32
        gradient = torch.randint(2, (size, size), generator=rng).cuda().float() * 2 - 1
        lr = 1 / 64
        with torch.no_grad():
            layer.weight.copy_(_tile(initial, **tile_layout))
        ddp = DistributedDataParallel(
            config, DistributedDataParallelConfig(use_distributed_optimizer=True), layer
        )
        recipe = _LinearRecipe(pg.tp)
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
                config_logger_dir=str(tmp_path),
            ),
            [ddp],
            pg_collection=pg,
            param_norm_recipe=recipe,
        )
        assert recipe.calls == 1
        path = tmp_path / f"DistributedOptimizer.rank_{parallel_state.get_all_ranks()}.iter0.json"
        assert json.loads(path.read_text())
        layer.weight.main_grad.copy_(_tile(gradient, **tile_layout))
        assert optimizer.step()[0]

        # Each optimizer owns a slice of a TP/GTP tile. Reconstruct the full master independently
        # of the norm mapping, including on ranks that own no optimizer slice.
        [owner] = optimizer.chained_optimizers
        start, end = owner._local_param_range(layer.weight)
        local_master = torch.zeros_like(layer.weight, dtype=torch.float32)
        if start < end:
            local_master.flatten()[start:end].copy_(layer.weight.main_param.detach())
        masters = torch.zeros_like(initial)
        _tile(masters, **tile_layout).copy_(local_master)
        dist.all_reduce(masters)
        # Every post-Adam row has norm in (0, 16.25], so the floor of 32 rescales it to 64.
        expected = 64.0 * torch.nn.functional.normalize((initial - lr * gradient).double(), dim=1)
        torch.testing.assert_close(masters, expected.float(), atol=1e-7, rtol=2e-6)

        # Each one-hot token reads a column of the published BF16 weight in the next forward.
        tokens = torch.eye(size, dtype=torch.bfloat16, device=initial.device)
        with torch.no_grad():
            output, _ = ddp(tokens[:, None, :])
        published = masters.bfloat16().chunk(tp_size, dim=0)[pg.tp.rank()]
        torch.testing.assert_close(output[:, 0], published.T, rtol=0, atol=0)
        torch.testing.assert_close(
            layer.weight, _tile(masters, **tile_layout).bfloat16(), rtol=0, atol=0
        )

        # A skipped update must preserve both masters and published weights and record no events.
        owner._consume_embedding_min_norm_stats()
        layer.weight.main_grad.fill_(float("inf"))
        assert not optimizer.step()[0]
        if start < end:
            assert torch.equal(layer.weight.main_param, local_master.flatten()[start:end])
        assert torch.equal(layer.weight, _tile(masters, **tile_layout).bfloat16())
        assert owner._consume_embedding_min_norm_stats() is None
    finally:
        Utils.destroy_model_parallel()
