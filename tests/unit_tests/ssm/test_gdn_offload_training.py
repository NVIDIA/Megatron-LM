# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Train a complete GDN/attention language model with native parallel schedules.

This is a reduced-size integration test, not qualification of a pretrained Qwen
checkpoint. Each topology compares offloading with a baseline at the same topology.
"""

from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from typing import Any

import pytest
import torch

from megatron.core.dist_checkpointing.dict_utils import dict_list_map_outplace, diff
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
    get_transformer_block_with_experimental_attention_variant_spec,
    get_transformer_layer_with_experimental_attention_variant_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.optimizer import get_megatron_optimizer
from megatron.core.optimizer.optimizer import MegatronOptimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    OffloadTensorPool,
    PipelineOffloadManager,
)
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.pipeline_parallel.utils import (
    is_pp_first_stage,
    is_pp_last_stage,
    is_vp_first_stage,
    is_vp_last_stage,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net import HAVE_FLA
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import ModuleSpec, TransformerConfig
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.module import Float16Module
from megatron.core.utils import get_batch_on_this_cp_rank
from tests.unit_tests.test_utilities import Utils


def _training_config(
    tp: int,
    sp: bool,
    cp: int,
    pp: int,
    vp: int | None,
    fraction: float,
    recompute_norm: bool,
    *,
    fused_pre_gdr: bool = False,
    native_hybrid: bool = False,
    variant: str = "gdn",
    precision: str = "bf16",
) -> TransformerConfig:
    """Configure the reduced-size complete decoder and its parallel topology."""
    return TransformerConfig(
        num_layers=8,
        hidden_size=256,
        ffn_hidden_size=896,
        num_attention_heads=8,
        num_query_groups=2,
        kv_channels=64,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        layernorm_zero_centered_gamma=True,
        qk_layernorm=True,
        attention_output_gate=True,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        bf16=True,
        fp8="e4m3" if precision.startswith("fp8") else None,
        fp8_recipe="tensorwise" if precision == "fp8-tensorwise" else "delayed",
        fp4="e2m1" if precision == "fp4" else None,
        pipeline_dtype=torch.bfloat16,
        use_cpu_initialization=True,
        gradient_accumulation_fusion=False,
        tensor_model_parallel_size=tp,
        sequence_parallel=sp,
        context_parallel_size=cp,
        pipeline_model_parallel_size=pp,
        virtual_pipeline_model_parallel_size=vp,
        # PP=2/VPP requires the native ordering for both directions to the same peer.
        batch_p2p_comm=False,
        attention_backend=AttnBackend.auto if cp > 1 else AttnBackend.unfused,
        is_hybrid_model=native_hybrid,
        experimental_attention_variant=None if native_hybrid and variant == "gdn" else variant,
        linear_attention_freq=None if native_hybrid else 4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=4,
        # Keep value heads divisible by four per TP/CP shard for native conv alignment.
        linear_num_value_heads=16,
        gdn_pre_gated_delta_rule_fusion=fused_pre_gdr,
        recompute_granularity="selective" if recompute_norm else None,
        recompute_modules=["gdn_norm_out"] if recompute_norm else [],
        fine_grained_activation_offloading=True,
        offload_modules=["gdn_core_attn"],
        activation_offload_fraction=fraction,
        min_offloaded_tensor_size=1024,
    )


def _build_training_model(
    config: TransformerConfig, groups: ProcessGroupCollection
) -> tuple[list[DistributedDataParallel], MegatronOptimizer]:
    """Construct full decoder blocks, DDP gradient buffers and the BF16 Adam optimizer."""
    stack_spec = None
    if not config.is_hybrid_model and config.num_moe_experts is None:
        layer_specs = get_transformer_layer_with_experimental_attention_variant_spec(config)
        stack_spec = ModuleSpec(
            module=HybridStack,
            submodules=HybridStackSubmodules(
                gdn_layer=(
                    layer_specs[0] if config.experimental_attention_variant == "gdn" else None
                ),
                gdn2_layer=(
                    layer_specs[0] if config.experimental_attention_variant == "gdn2" else None
                ),
                attention_layer=layer_specs[3],
            ),
        )
    torch.manual_seed(31)
    model_parallel_cuda_manual_seed(31)
    models = []
    vp = config.virtual_pipeline_model_parallel_size
    pattern = "G-G*G-G*" if config.is_hybrid_model else "GGG*GGG*"
    chunk_size = len(pattern) // (config.pipeline_model_parallel_size * (vp or 1))
    pattern = "|".join(
        pattern[start : start + chunk_size] for start in range(0, len(pattern), chunk_size)
    )
    for stage in range(vp or 1):
        vp_stage = stage if vp is not None else None
        model_kwargs = dict(
            config=config,
            vocab_size=512,
            max_sequence_length=128,
            pre_process=is_pp_first_stage(groups.pp) and is_vp_first_stage(vp_stage, vp),
            post_process=is_pp_last_stage(groups.pp) and is_vp_last_stage(vp_stage, vp),
            share_embeddings_and_output_weights=True,
            position_embedding_type="rope",
            rotary_percent=0.25,
            rotary_base=10_000_000,
            pg_collection=groups,
            vp_stage=vp_stage,
        )
        if config.num_moe_experts is None:
            model = HybridModel(
                hybrid_stack_spec=stack_spec, hybrid_layer_pattern=pattern, **model_kwargs
            )
        else:
            # The native HybridModel splits mixers and MLPs. Use the GPT spec
            # for the real same-layer recurrence and MoE norm combination.
            spec = get_transformer_block_with_experimental_attention_variant_spec(
                config, vp_stage=vp_stage, pp_rank=groups.pp.rank()
            )
            model = GPTModel(transformer_layer_spec=spec, **model_kwargs)
        model = model.cuda()
        models.append(
            DistributedDataParallel(
                config,
                DistributedDataParallelConfig(grad_reduce_in_fp32=True),
                Float16Module(config, model),
                pg_collection=groups,
            )
        )
        models[-1].broadcast_params()
    optimizer = get_megatron_optimizer(
        OptimizerConfig(bf16=True, lr=1e-3, clip_grad=1.0),
        models,
        use_gloo_process_groups=False,
        pg_collection=groups,
    )
    config.grad_scale_func = optimizer.scale_loss
    config.finalize_model_grads_func = partial(finalize_model_grads, pg_collection=groups)
    return models, optimizer


def _forward_step(
    batches: Iterator[dict[str, torch.Tensor]], model: torch.nn.Module
) -> tuple[torch.Tensor, Any]:
    batch = next(batches)
    output = model(batch["tokens"], batch["position_ids"], None, labels=batch["labels"])

    def loss_func(losses: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        loss = losses.float().mean()
        return loss, {"loss": loss.detach().clone()}

    return output, loss_func


def _snapshot_leaf(value: Any) -> Any:
    """Freeze a tensor value before the next optimizer step overwrites its storage."""
    return value.detach().clone() if isinstance(value, torch.Tensor) else value


def _require_precision(precision: str) -> None:
    """Skip recipes unavailable on this device or unsuitable for exact replay."""
    if precision == "bf16":
        return
    from transformer_engine.common.recipe import NVFP4BlockScaling  # type: ignore[import-untyped]
    from transformer_engine.pytorch.fp8 import (  # type: ignore[import-untyped]
        check_fp8_support,
        check_nvfp4_support,
    )

    supported, reason = check_nvfp4_support() if precision == "fp4" else check_fp8_support()
    if not supported:
        pytest.skip(reason)
    if precision == "fp4":
        recipe = NVFP4BlockScaling()
        if not recipe.disable_rht or not recipe.disable_stochastic_rounding:
            pytest.skip(
                "Exact replay requires NVTE_NVFP4_DISABLE_RHT=1 and "
                "NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING=1 before Python starts."
            )


def _training_batches(generator, groups, count):
    positions = torch.arange(128, device="cuda").unsqueeze(0)
    batches = []
    for _ in range(count):
        tokens = torch.randint(0, 512, (1, 129), generator=generator, device="cpu").cuda()
        batch = {
            "tokens": tokens[:, :-1].contiguous(),
            "labels": tokens[:, 1:].contiguous(),
            "position_ids": positions,
        }
        batches.append(get_batch_on_this_cp_rank(batch, False, cp_group=groups.cp))
    return batches


def _run_microbatches(schedule, models, optimizer, groups, batches):
    optimizer.zero_grad()
    for model in models:
        model.zero_grad_buffer()
    return schedule(
        forward_step_func=_forward_step,
        data_iterator=[iter(batches) for _ in models],
        model=models,
        num_microbatches=len(batches),
        seq_length=128,
        micro_batch_size=1,
        forward_only=False,
        p2p_communicator=P2PCommunicator(groups.pp, models[0].config),
        pg_collection=groups,
    )


def _step_snapshot(models, optimizer, losses):
    parameters = {
        f"{stage}.{name}": parameter
        for stage, model in enumerate(models)
        for name, parameter in model.named_parameters()
    }
    grads = {name: p.main_grad.detach().clone() for name, p in parameters.items()}
    success, grad_norm, _ = optimizer.step()
    assert success and grad_norm > 0
    return {
        "losses": losses,
        "grads": grads,
        "grad_norm": grad_norm,
        "weights": {name: p.detach().clone() for name, p in parameters.items()},
        "optimizer": dict_list_map_outplace(_snapshot_leaf, optimizer.state_dict()),
    }


@pytest.mark.skipif(not HAVE_FLA, reason="FLA is not installed.")
@pytest.mark.parametrize(
    "tp,sp,cp,pp,vp,fraction,recompute_norm,fused_pre_gdr,variant,native_hybrid,precision",
    [
        pytest.param(1, False, 1, 1, None, 1.0, False, False, "gdn", False, "bf16", id="decoder"),
        pytest.param(1, False, 1, 1, None, 1.0, False, False, "gdn", True, "bf16", id="hybrid-gdn"),
        pytest.param(
            1, False, 1, 1, None, 1.0, True, False, "gdn2", True, "bf16", id="hybrid-gdn2"
        ),
        pytest.param(1, False, 1, 1, None, 0.0, False, False, "gdn", False, "bf16", id="resident"),
        pytest.param(1, False, 1, 1, None, 0.5, True, True, "gdn", False, "bf16", id="fused-norm"),
        pytest.param(2, True, 1, 1, None, 1.0, False, False, "gdn", False, "bf16", id="tp-sp"),
        pytest.param(1, False, 2, 1, None, 1.0, False, False, "gdn", False, "bf16", id="cp"),
        pytest.param(1, False, 1, 2, None, 1.0, False, False, "gdn", False, "bf16", id="pp"),
        pytest.param(1, False, 1, 2, 2, 1.0, False, False, "gdn", False, "bf16", id="pp-vpp"),
        pytest.param(
            1, False, 1, 1, None, 1.0, False, False, "gdn", False, "fp8-delayed", id="fp8-gdn"
        ),
        pytest.param(1, False, 1, 1, None, 1.0, True, False, "gdn2", False, "fp4", id="fp4-gdn2"),
    ],
)
def test_gdn_offload_training(
    tp: int,
    sp: bool,
    cp: int,
    pp: int,
    vp: int | None,
    fraction: float,
    recompute_norm: bool,
    fused_pre_gdr: bool,
    variant: str,
    native_hybrid: bool,
    precision: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Match losses, accumulated gradients, updated weights and Adam states on every rank."""
    _require_precision(precision)
    if Utils.world_size % (tp * cp * pp):
        pytest.skip("This topology requires a world size divisible by TP * CP * PP.")
    if variant == "gdn2":
        pytest.importorskip("fla.ops.gdn2")
    if fused_pre_gdr:
        pytest.importorskip("causal_conv1d", minversion="1.6.1")
        monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")
    # Avoid attention-backward nondeterminism obscuring the offload comparison.
    # GDN still uses FLA: config.deterministic_mode would select its reference path.
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

    FP8GlobalStateManager.reset()
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    Utils.initialize_model_parallel(tp, pp, vp, context_parallel_size=cp)
    off_interface.reset_instance()
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        config = _training_config(
            tp,
            sp,
            cp,
            pp,
            vp,
            fraction,
            recompute_norm,
            fused_pre_gdr=fused_pre_gdr,
            native_hybrid=native_hybrid,
            variant=variant,
            precision=precision,
        )
        baseline_config = replace(
            config, fine_grained_activation_offloading=False, offload_modules=[]
        )
        baseline, baseline_optimizer = _build_training_model(baseline_config, groups)
        offloaded, offload_optimizer = _build_training_model(config, groups)
        for expected, actual in zip(baseline, offloaded, strict=True):
            actual.load_state_dict(expected.state_dict())
        # The optimizer has already created FP32 master weights; reload them
        # after aligning model weights, before any gradient accumulation.
        offload_optimizer.reload_model_params()
        schedule = get_forward_backward_func(pp_size=pp, vp_size=vp)
        generator = torch.Generator().manual_seed(19 + groups.dp.rank())
        manager = PipelineOffloadManager.get_instance()
        pool_before_reset: list[int] = []
        reset_pool = OffloadTensorPool.reset

        # The schedule resets counters; observe ownership before they are cleared.
        def record_pool_reset(pool: OffloadTensorPool) -> None:
            pool_before_reset.append(pool.get_pool_status()["global_stats"]["current_in_use"])
            reset_pool(pool)

        monkeypatch.setattr(OffloadTensorPool, "reset", record_pool_reset)
        for _ in range(3):
            # BF16 repeats agree at fixed weights; low-precision scaling metadata can evolve.
            # This also catches VPP payload mixups in the disabled baseline.
            batches = _training_batches(generator, groups, 2) * 2
            snapshots = []
            for models, optimizer in (
                (baseline, baseline_optimizer),
                (offloaded, offload_optimizer),
            ):
                pool_before_reset.clear()
                losses = _run_microbatches(schedule, models, optimizer, groups, batches)
                # Reject a bad baseline on every rank before the next collective.
                step_valid = torch.tensor(
                    len(losses) == (4 if is_pp_last_stage(groups.pp) else 0)
                    and (precision != "bf16" or not any(diff(losses[:2], losses[2:])))
                    and pool_before_reset == ([0] if models is offloaded else []),
                    dtype=torch.int32,
                    device="cuda",
                )
                torch.distributed.all_reduce(step_valid, op=torch.distributed.ReduceOp.MIN)
                assert (
                    step_valid.item()
                ), "Microbatch losses or pre-reset pinned buffers are invalid."
                snapshots.append(_step_snapshot(models, optimizer, losses))
            torch.cuda.synchronize()
            if fused_pre_gdr:
                # Native gate backward atomically reduces FP32 parameter gradients.
                torch.testing.assert_close(snapshots[1], snapshots[0], rtol=1e-5, atol=1e-8)
            else:
                assert not any(diff(snapshots[0], snapshots[1]))
            assert not manager._is_warmup
            if fraction == 0:
                assert manager.offload_summary_total_bytes == 0
            else:
                assert manager.offload_summary_total_bytes > 0
            del snapshots
    finally:
        torch.cuda.synchronize()
        off_interface.reset_instance()
        Utils.destroy_model_parallel()
