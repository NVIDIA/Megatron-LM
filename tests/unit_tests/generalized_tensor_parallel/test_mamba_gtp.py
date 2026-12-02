# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Integration tests for GTP + Mamba correctness.

Test groups
-----------
TestMambaGTPCorrectness  - GTP Mamba input and parameter gradients match baseline (no-GTP),
                           with BF16 and with native-MXFP8 GTP weights.
"""

from contextlib import nullcontext

import pytest
import torch
import torch.distributed as dist

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP, classify_gtp_remat_chains

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

from transformer_engine.pytorch import fp8_autocast, fp8_model_init

from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
    GTPShardedParam,
    wait_for_gtp_grad_reduction_on_current_stream,
)
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (
    _requires_mxfp8,
    _run_distributed,
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)

# ---------------------------------------------------------------------------
# Mamba GTP_remat correctness: input and parameter grads baseline vs GTP_remat=4
# ---------------------------------------------------------------------------


def _worker_mamba_gtp_correctness(rank, world_size, port, native_fp8):
    """Verify GTP Mamba produces the same input and parameter grads as a no-GTP baseline.

    Phase 1 — GTP_remat_size=1, DP=4:
        All 4 ranks hold the full model and process identical inputs.  Gradients
        are identical across ranks (no all-reduce needed).

    Phase 2 — GTP_remat_size=4, DP=1:
        Weights sharded across 4 ranks; in_proj's shards carry padding rows.  After
        backward, the wgrad reduce-scatter returns the mean of each shard's identical
        wgrad over all ranks, so:
            main_grad[rank_i] = dW[shard_i]
        The all-gathered main_grad must equal the baseline grad of every parameter.

    Both phases use identical weights (synced from rank 0 in phase 1, restored as
    shards in phase 2) and identical inputs.  With native_fp8, Phase 2 builds
    in_proj/out_proj as native MXFP8 GTP shards (--fp8-param-gather path) and both
    phases run under MXFP8 autocast, so the baseline quantizes the same BF16
    weights on the fly.
    """
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    from megatron.core import parallel_state as ps
    from megatron.core.extensions.transformer_engine import (
        TELayerNormColumnParallelLinear,
        TERowParallelLinear,
    )
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerSubmodules
    from megatron.core.ssm.mamba_mixer import MambaMixer, MambaMixerSubmodules
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_config import TransformerConfig

    # in_proj_out = 2*1024 + 2*2*16 + 32 = 2144 (MXFP8-aligned unsharded); 2144/4 = 536 is not
    # 16-aligned, so each GTP_remat=4 in_proj shard carries padding rows.
    HIDDEN = 256
    NHEADS = 32  # mamba_num_heads; d_inner = nheads * headdim = 32 * 32 = 1024
    NGROUPS = 2  # mamba_num_groups
    D_STATE = 16  # mamba_state_dim
    NUM_LAYERS = 2
    SEQ = 32
    BATCH = 1
    dtype = torch.bfloat16
    recipe = MXFP8BlockScaling()

    def make_config():
        return TransformerConfig(
            num_attention_heads=32,
            num_layers=NUM_LAYERS,
            hidden_size=HIDDEN,
            mamba_num_heads=NHEADS,
            mamba_head_dim=32,
            mamba_state_dim=D_STATE,
            mamba_num_groups=NGROUPS,
            use_mamba_mem_eff_path=True,
            params_dtype=dtype,
            hidden_dropout=0.0,
            bias_dropout_fusion=False,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
        )

    def make_mamba_stack(config, pg_collection):
        submodules = MambaLayerSubmodules(
            mixer=ModuleSpec(
                module=MambaMixer,
                submodules=MambaMixerSubmodules(
                    in_proj=TELayerNormColumnParallelLinear, out_proj=TERowParallelLinear
                ),
            ),
            mamba_bda=get_bias_dropout_add,
        )
        return torch.nn.ModuleList(
            [
                MambaLayer(config, submodules, layer_number=i + 1, pg_collection=pg_collection)
                for i in range(NUM_LAYERS)
            ]
        )

    def run_step(layers, x):
        with fp8_autocast(enabled=native_fp8, fp8_recipe=recipe):
            for layer in layers:
                x = layer(x)
        # Squared: a plain mean sends the same output grad to every element.
        return x.float().square().mean()

    # -------------------------------------------------------------------------
    # Phase 1: Baseline — GTP_remat=1 (DP=4)
    # -------------------------------------------------------------------------
    ps.destroy_model_parallel()
    ps.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, gtp_remat_size=1
    )
    model_parallel_cuda_manual_seed(42)

    pg_collection = ProcessGroupCollection.use_mpu_process_groups(
        required_pgs=['tp', 'cp', 'gtp_remat']
    )
    config = make_config()
    layers = make_mamba_stack(config, pg_collection)
    for layer in layers:
        layer.cuda()

    # Verify baseline has no GTP_remat sharding (gtp_remat_size=1 should leave plain parameters).
    assert not any(
        isinstance(p, GTPShardedParam) for p in layers.parameters()
    ), "Baseline GTP_remat_size=1 stack should have no GTPShardedParam"

    # Synchronize weights from rank 0 across all DP ranks.
    for p in layers.parameters():
        dist.broadcast(p.data, src=0)

    # Save initial weights; will be used to initialize the GTP_remat model identically.
    saved_weights = {n: p.data.clone() for n, p in layers.named_parameters()}

    torch.manual_seed(0)
    x = torch.randn(SEQ, BATCH, HIDDEN, dtype=dtype, device='cuda')
    dist.broadcast(x, src=0)
    x.requires_grad_()

    run_step(layers, x).backward()
    baseline_grads = {n: p.grad.float() for n, p in layers.named_parameters()}
    baseline_grads['input'] = x.grad.float()

    ps.destroy_model_parallel()
    GTPShardedParam._chain_state.clear()
    FP8GlobalStateManager.reset()

    # -------------------------------------------------------------------------
    # Phase 2: GTP_remat=4 (DP=1)
    # -------------------------------------------------------------------------
    from megatron.core.fp8_utils import is_float8tensor
    from megatron.core.tensor_parallel.gtp_api import gtp_native_fp8_load_context, is_gtp_param

    ps.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, gtp_remat_size=4
    )
    model_parallel_cuda_manual_seed(42)

    pg_collection = ProcessGroupCollection.use_mpu_process_groups(
        required_pgs=['tp', 'cp', 'gtp_remat']
    )
    config = make_config()
    with fp8_model_init(enabled=native_fp8, recipe=recipe):
        layers_gtp = make_mamba_stack(config, pg_collection)
    for layer in layers_gtp:
        layer.cuda()

    gtp_remat_group = ps.get_gtp_weight_remat_group()
    gtp_remat_size = gtp_remat_group.size()
    gtp_rank = gtp_remat_group.rank()

    # Verify GTP_remat is truly active: at least one param must be a GTP shard. Native-FP8 shards
    # are FP8 tensor subclasses, not GTPShardedParam.
    gtp_params = [p for p in layers_gtp.parameters() if is_gtp_param(p)]
    assert (
        len(gtp_params) > 0
    ), "GTP is not active: no GTP shard found in GTP_remat_size=4 Mamba stack"
    assert any(p.pad_length > 0 for p in gtp_params), "no padded shard to test"
    if native_fp8:
        assert all(is_float8tensor(p) for p in gtp_params), "GTP shards are not native FP8"

    # Restore initial weights into shards (padded to the GTP-aligned size) and pre-allocate
    # main_grad for the backward. FP8 shards are re-quantized from BF16 via the load context.
    load_context = gtp_native_fp8_load_context(layers_gtp) if native_fp8 else nullcontext()
    with torch.no_grad(), load_context:
        for name, p in layers_gtp.named_parameters():
            full = saved_weights[name]
            if is_gtp_param(p):
                shard = p.shape[0]  # GTP shard may include alignment pad rows
                aligned = shard * gtp_remat_size
                if full.shape[0] < aligned:
                    full = torch.nn.functional.pad(full, (0, 0, 0, aligned - full.shape[0]))
                full = full[gtp_rank * shard : (gtp_rank + 1) * shard]
            p.copy_(full)
    for p in gtp_params:
        p.main_grad = torch.zeros(p.shape, dtype=torch.float32, device='cuda')

    classify_gtp_remat_chains(layers_gtp)
    assert len({p.chain_id for p in gtp_params}) == 1, "Mamba projections must share a chain"

    x = x.detach().requires_grad_()
    run_step(layers_gtp, x).backward()
    wait_for_gtp_grad_reduction_on_current_stream()

    gtp_grads = {'input': x.grad.float()}
    for name, p in layers_gtp.named_parameters():
        if is_gtp_param(p):
            shards = [torch.empty_like(p.main_grad) for _ in range(gtp_remat_size)]
            dist.all_gather(shards, p.main_grad, group=gtp_remat_group)
            gtp_grads[name] = torch.cat(shards)[: saved_weights[name].shape[0]]
        else:
            gtp_grads[name] = p.grad.float()

    ps.destroy_model_parallel()
    ps.initialize_model_parallel()
    GTPShardedParam._chain_state.clear()
    FP8GlobalStateManager.reset()

    # -------------------------------------------------------------------------
    # Compare per-parameter grads
    # -------------------------------------------------------------------------
    # Max error relative to each tensor's own max|value|. Same kernels and inputs on both sides,
    # and MXFP8 blocks never straddle a shard boundary, so the tolerance is all margin; a 1/gtp
    # gradient scale is off by 0.75.
    rel_tol = 1e-3
    assert gtp_grads.keys() == baseline_grads.keys()
    errors = {}
    for name, ref in baseline_grads.items():
        assert torch.isfinite(gtp_grads[name]).all(), f"{name}: non-finite grad"
        errors[name] = ((gtp_grads[name] - ref).abs().max() / ref.abs().max()).item()
    bad = {name: err for name, err in errors.items() if not err < rel_tol}
    assert not bad, f"GTP Mamba grads differ from the no-GTP baseline beyond {rel_tol}: {bad}"


class TestMambaGTPCorrectness:
    @pytest.mark.parametrize(
        "native_fp8",
        [
            pytest.param(False, id="bf16"),
            pytest.param(True, marks=pytest.mark.launch_on_gb200, id="native_mxfp8"),
        ],
    )
    def test_mamba_gtp_grads_match_baseline(self, native_fp8):
        """GTP Mamba input and parameter grads must match the no-GTP baseline for BOTH bf16 and
        native-MXFP8 weight-remat."""
        if torch.cuda.device_count() < 4:
            pytest.skip("Requires at least 4 CUDA devices")
        if native_fp8:
            _requires_mxfp8()  # builds native-FP8 mamba weights (fp8_model_init)
        _run_distributed(_worker_mamba_gtp_correctness, 4, native_fp8)
