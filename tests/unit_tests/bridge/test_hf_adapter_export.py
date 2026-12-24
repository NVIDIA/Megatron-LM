# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import json
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.conversion.model_bridge import HFWeightTuple
from megatron.bridge.conversion.peft_bridge import (
    build_adapter_config_dict,
    convert_adapter_weights_to_peft_state,
    infer_rank_pattern_from_adapter_weights,
)
from megatron.training.peft.config import LoRAConfig


def test_adapter_weights_convert_to_peft_layout():
    prefix = "model.layers.0.self_attn.q_proj"
    weights = [
        HFWeightTuple(f"{prefix}.lora_A.weight", torch.zeros(8, 16)),
        HFWeightTuple(f"{prefix}.lora_B.weight", torch.zeros(16, 8)),
    ]
    state, module_names, target_parameters = convert_adapter_weights_to_peft_state(weights)

    assert set(state) == {
        f"base_model.model.{prefix}.lora_A.weight",
        f"base_model.model.{prefix}.lora_B.weight",
    }
    assert target_parameters == []
    assert infer_rank_pattern_from_adapter_weights(weights, default_rank=8) == {}
    assert list(infer_rank_pattern_from_adapter_weights(weights, default_rank=32).values()) == [8]

    config = build_adapter_config_dict(
        LoRAConfig(dim=8, alpha=16.0), target_modules=["q_proj"], base_model_name_or_path="org/base"
    )
    assert config["peft_type"] == "LORA"
    assert (config["r"], config["lora_alpha"]) == (8, 16.0)
    assert config["base_model_name_or_path"] == "org/base"
    assert config["use_dora"] is False


def test_muse_glimmer_fused_lora_rejects_unsupported_projection_split(monkeypatch):
    from megatron.bridge.models.muse.muse_glimmer.muse_glimmer_bridge import MuseGlimmerBridge

    bridge = MuseGlimmerBridge()
    models = [SimpleNamespace(config=SimpleNamespace(num_moe_experts=None))]
    prefix = "decoder.layers.0.self_attention.linear_qkv"
    adapter = SimpleNamespace(
        global_base_prefix=prefix,
        adapter_key=None,
        alpha=2,
        dim=2,
        linear_in_weight=SimpleNamespace(param_name="linear_in", weight=torch.ones(2, 4)),
        linear_out_weight=SimpleNamespace(param_name="linear_out", weight=torch.ones(12, 2)),
    )
    monkeypatch.setattr(
        bridge, "build_adapter_conversion_tasks", lambda *a, **kw: {prefix: [adapter]}
    )
    monkeypatch.setattr(bridge, "materialize_adapter_weights", lambda tasks: tasks)
    with pytest.raises(ValueError, match="no projection split.*gate_proj"):
        next(bridge.stream_adapter_weights_megatron_to_hf(models, show_progress=False))

    mapping = bridge.mapping_registry().megatron_to_hf_lookup(prefix + ".weight")
    base = {
        name: torch.zeros(rows, 4) for name, rows in zip(mapping.hf_param.values(), [4, 2, 2, 4])
    }
    with pytest.raises(ValueError, match="no projection split.*gate_proj"):
        bridge._merge_lora_adapter_weights(models, base, [adapter])


@pytest.mark.parametrize(
    "layout", ["matching", "extra_saved_layer", "missing_saved_layer", "mixed"]
)
def test_saved_llama_adapter_and_merged_weights(tmp_path, run_config, layout):
    """The checkpoint export recovers both factors; merged export applies alpha/r * B @ A."""
    from safetensors.torch import load_file
    from transformers import LlamaConfig, LlamaForCausalLM

    from megatron.bridge.conversion.auto_bridge import AutoBridge
    from megatron.bridge.conversion.checkpoint import _model_state_dict
    from megatron.core import dist_checkpointing
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
    from megatron.training.checkpointing import apply_peft_adapter_filter_to_state_dict
    from megatron.training.peft.transform import apply_lora
    from tests.unit_tests.test_utilities import Utils

    if Utils.world_size != 1:
        pytest.skip("Single-rank checkpoint conversion")
    Utils.initialize_model_parallel()
    try:
        model_parallel_cuda_manual_seed(41)
        base = LlamaForCausalLM(
            LlamaConfig(
                hidden_size=32,
                intermediate_size=64,
                vocab_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        )
        base.save_pretrained(tmp_path / "base")
        bridge = AutoBridge.from_hf_pretrained(tmp_path / "base")
        config = bridge.get_model_config()
        config.transformer.hetereogenous_dist_checkpoint = True
        # At PP=2 each stage can match its local layer zero, producing two global adapters.
        local_target = "decoder.layers.0.self_attention.linear_proj"
        config.peft = LoRAConfig(
            dim=4,
            alpha=8,
            target_modules=["linear_proj" if layout == "extra_saved_layer" else local_target],
        )
        if layout == "mixed":
            from megatron.training.models import FreezeConfig

            config.freeze = FreezeConfig(exclude_modules=["decoder.final_layernorm"])
        models = bridge.get_model(config, wrap_with_ddp=False)
        apply_lora(
            models,
            config.peft,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            freeze=config.freeze,
        )
        adapter = models[0].decoder.layers[0].self_attention.linear_proj.adapter
        with torch.no_grad():
            for matrix in (adapter.linear_in.weight, adapter.linear_out.weight):
                matrix.copy_(torch.arange(matrix.numel()).view_as(matrix) / 128)
        a = adapter.linear_in.weight.detach().float().cpu()
        b = adapter.linear_out.weight.detach().float().cpu()
        hf_name = "model.layers.0.self_attn.o_proj"
        merged = dict(bridge.export_hf_weights(models, cpu=True, merge_adapter_weights=True))
        base_weight = base.model.layers[0].self_attn.o_proj.weight.detach()
        torch.testing.assert_close(merged[hf_name + ".weight"].float(), base_weight + 2 * b @ a)

        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        from megatron.training.peft.utils import checkpoint_kwargs

        run_config.model = config
        select = checkpoint_kwargs(models, run_config)["adapter_key_filter"]
        dist_checkpointing.save(
            apply_peft_adapter_filter_to_state_dict(_model_state_dict(models), select),
            str(checkpoint),
        )
        config.peft.target_modules = [
            "linear_proj" if layout == "missing_saved_layer" else local_target
        ]
        run_config.to_yaml(str(checkpoint / "run_config.yaml"))
        if layout == "mixed":
            with pytest.raises(ValueError, match="fully trained base weights"):
                bridge.export_adapter_ckpt(checkpoint, tmp_path / "hf", show_progress=False)
            with pytest.raises(ValueError, match="fully trained base weights"):
                list(bridge.export_adapter_weights(models))
            assert not (tmp_path / "hf").exists()
            return
        if layout != "matching":
            error = (
                "absent from the reconstructed model"
                if layout == "extra_saved_layer"
                else "Missing checkpoint weights"
            )
            with pytest.raises(ValueError, match=error + ".*layers.1"):
                bridge.export_adapter_ckpt(checkpoint, tmp_path / "hf", show_progress=False)
            assert not (tmp_path / "hf").exists()
            return
        bridge.export_adapter_ckpt(checkpoint, tmp_path / "hf", show_progress=False)
        assert json.loads((tmp_path / "hf" / "adapter_config.json").read_text())[
            "target_modules"
        ] == [hf_name]
        saved = load_file(tmp_path / "hf" / "adapter_model.safetensors")
        torch.testing.assert_close(saved[f"base_model.model.{hf_name}.lora_A.weight"].float(), a)
        torch.testing.assert_close(saved[f"base_model.model.{hf_name}.lora_B.weight"].float(), b)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("layout", ["shared", "per_expert", "shared_outer"])
def test_grouped_expert_adapter_export(layout, tmp_path_dist_ckpt, request):
    """Each HF projection gets the A/B factors for its own global expert."""
    from safetensors.torch import load_file
    from torch import nn
    from transformers import DeepseekV3Config

    from megatron.bridge.conversion.auto_bridge import AutoBridge
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelGroupedLinear,
        TERowParallelGroupedLinear,
    )
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training.peft.transform import apply_lora
    from tests.unit_tests.test_utilities import Utils

    if Utils.world_size < 2:
        pytest.skip("Requires two expert-parallel ranks")
    Utils.initialize_model_parallel(expert_model_parallel_size=2, expert_tensor_parallel_size=1)
    request.addfinalizer(Utils.destroy_model_parallel)
    model_parallel_cuda_manual_seed(123)
    groups = ProcessGroupCollection.use_mpu_process_groups()
    model = nn.Module()
    model.config = TransformerConfig(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=2,
        num_moe_experts=4,
        expert_model_parallel_size=2,
        expert_tensor_parallel_size=1,
        gated_linear_unit=True,
    )
    model.pg_collection = groups
    model.decoder = nn.Module()
    layer = nn.Module()
    model.decoder.layers = nn.ModuleList([layer])
    layer.mlp = nn.Module()
    experts = layer.mlp.experts = nn.Module()
    kwargs = dict(
        config=model.config,
        init_method=model.config.init_method,
        bias=False,
        skip_bias_add=True,
        is_expert=True,
        pg_collection=groups,
    )
    experts.linear_fc1 = TEColumnParallelGroupedLinear(2, 16, 32, **kwargs)
    experts.linear_fc2 = TERowParallelGroupedLinear(2, 16, 16, **kwargs)
    peft = LoRAConfig(
        dim=8,
        alpha=8,
        lora_dtype=torch.bfloat16,
        target_modules=["linear_fc1", "linear_fc2"],
        share_expert_adapters=layout == "shared",
        experts_shared_outer_loras=layout == "shared_outer",
    )
    apply_lora(model, peft, pg_collection=groups)
    model.cuda()
    for module in (experts.linear_fc1, experts.linear_fc2):
        for linear in (module.adapter.linear_in, module.adapter.linear_out):
            weight = linear.weight.detach()
            if weight.ndim == 2:
                weight.fill_(1 if layout == "shared_outer" else 1 + groups.ep.rank())
            else:
                for local_id, value in enumerate(weight):
                    value.fill_(1 + 2 * groups.ep.rank() + local_id)

    bridge = AutoBridge.from_hf_config(
        DeepseekV3Config(
            architectures=["DeepseekV3ForCausalLM"],
            num_hidden_layers=1,
            num_nextn_predict_layers=0,
            n_routed_experts=4,
            first_k_dense_replace=0,
        )
    )
    output = tmp_path_dist_ckpt / layout
    bridge.save_hf_adapter(
        [model], output, peft_config=peft, expand_shared_outer=True, show_progress=False
    )
    saved = load_file(output / "adapter_model.safetensors")
    assert len(saved) == 24
    for expert in range(4):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            for factor in ("A", "B"):
                key = f"base_model.model.model.layers.0.mlp.experts.{expert}.{projection}.lora_{factor}.weight"
                outer = (projection == "down_proj") == (factor == "B")
                value = 1 + expert
                if layout == "shared":
                    value = 1 + expert // 2
                elif layout == "shared_outer" and outer:
                    value = 1
                assert torch.all(saved[key] == value), key

    # Compare against the explicit matrix update for each expert (including the
    # ones owned by the second EP rank), using the factors we actually saved.
    base = dict(bridge.export_hf_weights([model], cpu=True, merge_adapter_weights=False))
    merged = dict(bridge.export_hf_weights([model], cpu=True, merge_adapter_weights=True))
    for name, tensor in merged.items():
        target = name.removesuffix(".weight")
        a = saved[f"base_model.model.{target}.lora_A.weight"].float()
        b = saved[f"base_model.model.{target}.lora_B.weight"].float()
        torch.testing.assert_close(
            tensor.float(), base[target + ".base_layer.weight"].float() + b @ a
        )

    if layout in ("per_expert", "shared_outer"):
        # GPT-OSS packs all experts in one HF parameter. Each slice must get
        # its own update even when the task gathers base weights from both ranks.
        from transformers import GptOssConfig

        packed = AutoBridge.from_hf_config(GptOssConfig(architectures=["GptOssForCausalLM"]))
        base = dict(packed.export_hf_weights([model], cpu=True, merge_adapter_weights=False))
        merged = dict(packed.export_hf_weights([model], cpu=True, merge_adapter_weights=True))
        packed_dir = output / "packed"
        packed.save_hf_adapter(
            [model], packed_dir, peft, expand_shared_outer=True, show_progress=False
        )
        state = load_file(packed_dir / "adapter_model.safetensors")
        assert len(merged) == 2
        for name, tensor in merged.items():
            # PEFT nests gate/up inside down and packs B with the expert index last.
            parent, _, projection = name.rpartition(".")
            key = (
                "base_model.model."
                + parent
                + (".base_layer" if projection == "gate_up_proj" else "")
            )
            a = state[key + ".lora_A.weight"].reshape(4, peft.dim, -1)
            b = state[key + ".lora_B.weight"].reshape(-1, peft.dim, 4)
            for expert in range(4):
                delta = peft.dim * (1 + expert) ** (2 if layout == "per_expert" else 1)
                torch.testing.assert_close(tensor[expert], base[name][expert] + delta)
                saved_delta = (b[:, :, expert].float() @ a[expert].float()).T
                torch.testing.assert_close(
                    saved_delta, torch.full_like(tensor[expert].float(), delta)
                )

    if layout == "shared":
        # Rank zero cannot replace this directory with a JSON file. Its peers
        # must see the same write error and leave the collective as well.
        invalid_output = output / "invalid"
        if torch.distributed.get_rank() == 0:
            (invalid_output / "adapter_config.json").mkdir(parents=True)
        with pytest.raises(
            (IsADirectoryError, RuntimeError), match="(Is a directory|IsADirectoryError)"
        ):
            bridge.save_hf_adapter([model], invalid_output, peft_config=peft, show_progress=False)


def test_nemotron_mamba_in_proj_gathers_each_lora_component(monkeypatch, request):
    from megatron.bridge.models.nemotron.nemotron_3.nemotron_3_bridge import Nemotron3Bridge
    from megatron.core import parallel_state
    from tests.unit_tests.test_utilities import Utils

    if Utils.world_size < 2:
        pytest.skip("Requires two tensor-parallel ranks")
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    request.addfinalizer(Utils.destroy_model_parallel)
    rank = parallel_state.get_tensor_model_parallel_rank()
    config = SimpleNamespace(
        mamba_num_heads=4, mamba_head_dim=1, mamba_state_dim=1, mamba_num_groups=2
    )
    # Each TP rank holds two z rows, two x rows, one B, one C, and two dt.
    rows = torch.arange(8, dtype=torch.float32, device="cuda").unsqueeze(1)
    adapter = SimpleNamespace(
        linear_in=SimpleNamespace(weight=torch.ones(1, 2, device="cuda")),
        linear_out=SimpleNamespace(weight=rows + 100 * rank, config=config),
    )
    bridge = Nemotron3Bridge()
    bridge.hf_config = SimpleNamespace()
    prefix = "decoder.layers.0.mixer.in_proj"
    monkeypatch.setattr(
        bridge,
        "_megatron_global_adapters_info_all_pp_ranks",
        lambda _: [(prefix + ".adapter", prefix, False, True, False, 1, 1, 0, 0)],
    )
    monkeypatch.setattr(bridge, "_get_adapter_wrap_module", lambda *_: (adapter, None))
    tasks = bridge.build_adapter_conversion_tasks([torch.nn.Module()])
    result = bridge.materialize_adapter_weights(tasks[prefix])[0].linear_out_weight.weight
    expected = torch.cat([part for c in rows.split([2, 2, 1, 1, 2]) for part in (c, c + 100)])
    torch.testing.assert_close(result, expected)
