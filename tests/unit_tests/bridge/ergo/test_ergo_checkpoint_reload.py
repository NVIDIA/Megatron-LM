# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""An Ergo Megatron checkpoint saved at one layout and reloaded at another equals a fresh import.

Run: ``torchrun --nproc_per_node=2 -m pytest tests/unit_tests/bridge/ergo -k checkpoint_reload``.
"""

import re
from pathlib import Path

import pytest
import torch

from tests.unit_tests.bridge.ergo import bridge_harness as bh
from tests.unit_tests.bridge.ergo import ergo_testing as et
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

pytest.importorskip("transformers", minversion=et.TRANSFORMERS_MIN_VERSION)

# Even, so TP2 divides it: the bridge does not pad the vocabulary.
VOCAB_SIZE = 96
LAYOUTS = {"ep2": {"tp": 1, "ep": 2}, "tp2": {"tp": 2, "ep": 1}}
EXPERT_SCALE = re.compile(r"decoder\.layers\.\d+\.mlp\.experts\.linear_fc2_norm\.weight(\d+)$")


def _mismatch(name: str, actual: torch.Tensor, expected: torch.Tensor) -> list[str]:
    if (actual.dtype, actual.shape) != (expected.dtype, expected.shape):
        return [
            f"{name}: {actual.dtype} {tuple(actual.shape)}, not {expected.dtype} {expected.shape}"
        ]
    return [] if et.same_bits(actual, expected) else [f"{name}: values differ"]


def _write_scale_toy(path: Path) -> None:
    """The toy with ``expert_output_norm.scale[e] == e + 1`` in every MoE layer."""
    from safetensors.torch import save_file

    et.write_toy_checkpoint(path, et.toy_config_dict(vocab_size=VOCAB_SIZE), seed=4321)
    tensors = et.read_checkpoint(path)
    for key, tensor in tensors.items():
        if key.endswith("feed_forward.expert_output_norm.scale"):
            ids = torch.arange(1, tensor.shape[0] + 1, dtype=tensor.dtype)[:, None]
            tensors[key] = ids.expand_as(tensor).contiguous()
    save_file(tensors, str(path / "model.safetensors"), metadata={"format": "pt"})


def _initialize_model_parallel(tp: int, ep: int) -> None:
    from megatron.core import tensor_parallel

    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp, expert_model_parallel_size=ep, expert_tensor_parallel_size=1
    )
    tensor_parallel.model_parallel_cuda_manual_seed(1234)


def _stage_problems(stage: str, layout: str, source: Path, root: Path) -> list[str]:
    """Import at ``layout``, save or reload the Megatron checkpoint, and check the result.

    Every rank runs every collective; only rank 0 compares exported tensors and files.
    """
    from megatron.bridge import AutoBridge
    from megatron.core import parallel_state

    tp, ep = LAYOUTS[layout]["tp"], LAYOUTS[layout]["ep"]
    _initialize_model_parallel(tp, ep)
    rank = torch.distributed.get_rank()
    bridge = AutoBridge.from_hf_pretrained(str(source))
    model_config = bridge.get_model_config()
    parallel = {"tensor_model_parallel_size": tp, "expert_model_parallel_size": ep}
    settings = bh.one_rank_settings(torch.bfloat16, **parallel)
    bh.apply_settings(model_config, settings)
    model = bridge.get_model(model_config, wrap_with_ddp=False)
    problems = []
    if stage == "save":
        bridge.save_megatron_model(model, str(root / "megatron"))
    else:
        # The load layout's parallelism replaces the saved one.
        loaded = bridge.load_megatron_model(
            str(root / "megatron"), mp_overrides=settings, wrap_with_ddp=False
        )
        fresh, reloaded = bh.named_tensors(model), bh.named_tensors(loaded)
        if fresh.keys() != reloaded.keys():
            problems.append(f"names differ: {sorted(fresh.keys() ^ reloaded.keys())[:6]}")
        for name in sorted(fresh.keys() & reloaded.keys()):
            problems += _mismatch(f"reloaded {name}", reloaded[name], fresh[name])
        model = loaded

    # Each rank's linear_fc2_norm.weight{j} holds its global expert's scale, j + EP rank offset.
    offset = parallel_state.get_expert_model_parallel_rank() * (8 // ep)
    for name, param in bh.unwrap(model).named_parameters():
        match = EXPERT_SCALE.search(name)
        if not match:
            continue
        expected = offset + int(match[1]) + 1
        if param.dtype != torch.float32 or not (param == expected).all():
            problems.append(f"{name}: {param.dtype} {param.unique().tolist()[:4]}, not {expected}")
        if getattr(param, "allreduce", True) is not False:
            problems.append(f"{name}: allreduce must be False (expert-parallel parameter)")

    # The export gathers TP shards and EP experts collectively; rank 0 writes the files.
    out = root / f"{stage}_{layout}"
    bridge.save_hf_pretrained(model, out, show_progress=False, strict=True)
    torch.distributed.barrier()
    if rank == 0:
        source_tensors, saved = et.read_checkpoint(source), et.read_checkpoint(out)
        problems += [] if saved.keys() == source_tensors.keys() else ["saved keys differ"]
        for name in sorted(saved.keys() & source_tensors.keys()):
            problems += _mismatch(f"saved {name}", saved[name], source_tensors[name])
    return [f"rank {rank}, {stage} at {layout.upper()}: {problem}" for problem in problems]


@et.requires_cuda
@pytest.mark.parametrize(
    ("save_layout", "load_layout"), [("ep2", "tp2"), ("tp2", "ep2")], ids=["ep2-tp2", "tp2-ep2"]
)
def test_megatron_checkpoint_reload(tmp_path_dist_ckpt, save_layout, load_layout):
    """The reload equals a fresh import, keeps expert scales in place and exports bitwise."""
    if Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip(f"needs an even world of at least 2 ranks, got {Utils.world_size}")
    et.import_transformer_engine_or_skip("Megatron Bridge")
    with bh.isolated_attention_backend_env():
        try:
            # Initialized before the shared directory, whose constructor synchronizes the ranks.
            _initialize_model_parallel(LAYOUTS[save_layout]["tp"], LAYOUTS[save_layout]["ep"])
            with TempNamedDir(
                tmp_path_dist_ckpt / f"ergo_reload_{save_layout}_{load_layout}"
            ) as root:
                # AutoBridge writes HF files on global rank 0 only; ranks exchange paths in here.
                if torch.distributed.get_rank() == 0:
                    _write_scale_toy(root / "toy")
                torch.distributed.barrier()
                problems = _stage_problems("save", save_layout, root / "toy", root)
                problems += _stage_problems("load", load_layout, root / "toy", root)
                gathered = [None] * torch.distributed.get_world_size()
                torch.distributed.all_gather_object(gathered, problems)
        finally:
            Utils.destroy_model_parallel()
    problems = [problem for rank_problems in gathered for problem in rank_problems]
    assert not problems, "\n".join(problems[:40])


@et.requires_cuda
def test_meta_fsdp_v2_import_and_checkpoint_reload(tmp_path_dist_ckpt):
    """All expert gains must survive a real EP2 save, local zeroing and strict DCP reload."""
    import torch.distributed.checkpoint as dcp

    from megatron.bridge import AutoBridge
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import (
        sync_model_weights_from_main_weights,
    )
    from megatron.core.transformer.moe.fused_a2a import HAVE_TE_EP
    from megatron.core.utils import unwrap_model
    from megatron.training.checkpointing import preprocess_fsdp_dtensor_state_dict

    if not HAVE_TE_EP or Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("Requires NCCL EP and an even number of at least two GPUs")
    try:
        _initialize_model_parallel(tp=1, ep=2)
        with TempNamedDir(tmp_path_dist_ckpt / "ergo_v2") as root:
            source = root / "toy"
            rank = torch.distributed.get_rank()
            if rank == 0:
                et.write_toy_checkpoint(
                    source,
                    et.toy_config_dict(
                        hidden_size=256,
                        num_hidden_layers=4,
                        head_dim=64,
                        first_dense_intermediate_size=256,
                        moe_intermediate_size=128,
                        shared_intermediate_size=256,
                        vocab_size=128,
                    ),
                )
            torch.distributed.barrier()
            bridge = AutoBridge.from_hf_pretrained(str(source))
            config = bridge.get_model_config()
            t = config.transformer
            t.init_model_with_meta_device = True
            t.gradient_accumulation_fusion = False
            t.expert_model_parallel_size = 2
            t.expert_tensor_parallel_size = 1
            t.moe_token_dispatcher_type = "flex"
            t.moe_flex_dispatcher_backend = "ncclep"
            t.moe_use_grouped_tensor = True
            t.use_transformer_engine_op_fuser = True
            t.use_fused_weighted_squared_relu = True
            models = bridge.get_model(
                config,
                use_megatron_fsdp=True,
                ddp_config=DistributedDataParallelConfig(
                    megatron_fsdp_version=2,
                    use_distributed_optimizer=False,
                    data_parallel_sharding_strategy="optim_grads_params",
                ),
            )
            model = unwrap_model(models)[0]
            state = preprocess_fsdp_dtensor_state_dict(
                t, {"model": model.state_dict_for_save_checkpoint()}, model
            )
            metadata = dcp.save(state, checkpoint_id=root / "weights")
            with torch.no_grad():
                for param in model.parameters():
                    param.to_local().zero_()
                dcp.load(state, checkpoint_id=root / "weights")
                sync_model_weights_from_main_weights(model.parameters())
            result = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            if rank == 0:
                for layer in (3, 5, 7):
                    for expert in range(8):
                        key = f"model.decoder.layers.{layer}.mlp.experts.linear_fc2_norm.weight{expert}"
                        assert key in metadata.state_dict_metadata
                torch.testing.assert_close(result, et.read_checkpoint(source), rtol=0, atol=0)
    finally:
        Utils.destroy_model_parallel()
