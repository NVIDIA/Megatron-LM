# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from dataclasses import is_dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer import nvshmem_cp_attention
from megatron.core.transformer.nvshmem_cp_attention import (
    NvshmemCpWorkspace,
    configure_nvshmem_cp_backend,
)
from megatron.core.transformer.transformer_config import TransformerConfig


def _valid_config(**overrides):
    kwargs = {
        "num_layers": 4,
        "hidden_size": 2560,
        "num_attention_heads": 20,
        "num_query_groups": 20,
        "kv_channels": 128,
        "context_parallel_size": 4,
        "tensor_model_parallel_size": 1,
        "cp_comm_type": "p2p",
        "context_parallel_attention_backend": "nvshmem",
        "use_cpu_initialization": True,
    }
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def test_nvshmem_cp_backend_accepts_validated_contract():
    config = _valid_config()

    assert config.context_parallel_attention_backend == "nvshmem"


def test_nvshmem_cp_workspace_has_generated_constructor():
    assert is_dataclass(NvshmemCpWorkspace)


def test_nvshmem_cp_workspace_uses_fp32_gradient_return(monkeypatch):
    """The actual symmetric allocator must keep FP32 owner accumulation buffers."""
    configure_nvshmem_cp_backend()
    monkeypatch.setattr(nvshmem_cp_attention, "_WORKSPACES", {})
    monkeypatch.setattr(nvshmem_cp_attention, "_NVSHMEM_WORKSPACES_FROZEN", False)
    monkeypatch.setattr(
        nvshmem_cp_attention, "_cp_group_and_ranks", lambda: (None, list(range(4)), 0)
    )
    symmetric = SimpleNamespace(tensor=lambda shape, dtype: torch.zeros(shape, dtype=dtype))
    monkeypatch.setattr(
        nvshmem_cp_attention,
        "_import_nvshmem",
        lambda: (None, None, None, None, symmetric, lambda tensor, _pe: tensor),
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)

    shape = (4, 1, 2, 128)
    workspace = nvshmem_cp_attention._workspace(
        shape, torch.bfloat16, torch.device("cpu"), layer_number=1
    )
    manifest = nvshmem_cp_attention._workspace_allocation_manifest(shape, torch.bfloat16, 4)
    allocations = {entry["name"]: entry["dtype"] for entry in manifest["allocations"]}
    assert workspace.key.dtype == workspace.value.dtype == torch.bfloat16
    assert workspace.grad_key_return.dtype == workspace.grad_value_return.dtype == torch.float32
    assert allocations["grad_key_return"] == allocations["grad_value_return"] == str(torch.float32)


def test_nvshmem_cp_core_attention_defers_output_projection(monkeypatch):
    """The two-stage Attention caller owns linear_proj after the NVSHMEM core."""
    monkeypatch.setenv("MEGATRON_NVSHMEM_CP_BRANCH_B_FA4_GLOBAL", "0")
    # Load this import-time-selected backend in isolation from other test cases.
    owner_path = Path(nvshmem_cp_attention.__file__).with_name("nvshmem_cp_fa_owner.py")
    spec = spec_from_file_location("_nvshmem_cp_fa_owner_contract_test", owner_path)
    assert spec is not None and spec.loader is not None
    owner = module_from_spec(spec)
    spec.loader.exec_module(owner)
    hidden = torch.zeros(2, 1, 4)
    qkv = torch.zeros(2, 1, 2, 2)
    workspace = SimpleNamespace(committed_epoch=torch.zeros(1, dtype=torch.int32))
    native_calls = []

    def native_attention(**kwargs):
        native_calls.append(kwargs)
        return torch.ones_like(qkv)

    def reject_projection(_):
        raise AssertionError("linear_proj belongs to forward_post_core_attn")

    module = SimpleNamespace(
        attention_type="self",
        training=True,
        config=SimpleNamespace(attention_output_gate=False),
        offload_qkv_linear=False,
        offload_core_attention=False,
        layer_number=1,
        attn_mask_type="causal",
        num_attention_heads_per_partition=2,
        hidden_size_per_attention_head=2,
        linear_proj=reject_projection,
    )
    monkeypatch.setattr(
        owner,
        "_ensure_nvshmem_initialized",
        lambda: SimpleNamespace(quiet_on_stream=lambda _: None),
    )
    monkeypatch.setattr(owner, "_normal_qkv_publish", lambda *_: (qkv, qkv, qkv, qkv, qkv))
    monkeypatch.setattr(owner, "_phase_start", lambda: None)
    monkeypatch.setattr(owner, "_phase_end", lambda *_, **__: None)
    monkeypatch.setattr(owner, "_workspace", lambda *_: workspace)
    monkeypatch.setattr(owner, "_publish_block_ready_epoch", lambda *_: None)
    monkeypatch.setattr(owner, "_wait_for_block_ready_epoch", lambda *_: None)
    monkeypatch.setattr(owner, "_sync_timeout_seconds", lambda: 1)
    monkeypatch.setattr(owner, "_fa_owner_io_v1_block_ready_native_fused", native_attention)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda: SimpleNamespace(cuda_stream=0, synchronize=lambda: None),
    )

    result = owner.nvshmem_cp_symmetric_qkv_core_attention_forward(
        module=module, hidden_states=hidden, attention_mask=None
    )
    assert isinstance(result, torch.Tensor)
    assert result.shape == hidden.shape
    assert torch.equal(result, torch.ones_like(hidden))
    assert len(native_calls) == 1


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"context_parallel_size": 2}, "context_parallel_size=4"),
        ({"tensor_model_parallel_size": 2}, "tensor_model_parallel_size=1"),
        ({"cp_comm_type": "all_gather"}, "p2p"),
        ({"kv_channels": 64}, "head_dim=128"),
        ({"num_query_groups": 4}, "supports MHA only"),
        ({"attention_cp_layout": "contiguous"}, "zigzag"),
    ],
)
def test_nvshmem_cp_backend_rejects_unsupported_contract(overrides, message):
    with pytest.raises(AssertionError, match=message):
        _valid_config(**overrides)


def test_nvshmem_cp_backend_profile_does_not_override_runtime_policy(monkeypatch):
    monkeypatch.delenv("MEGATRON_NVSHMEM_CP_SELF_ATTENTION_BACKEND", raising=False)
    monkeypatch.delenv("NVSHMEM_DISABLE_CUDA_VMM", raising=False)

    profile = configure_nvshmem_cp_backend()

    assert profile["MEGATRON_NVSHMEM_CP_SELF_ATTENTION_BACKEND"] == "symmetric_qkv_v0"
    assert "NVSHMEM_DISABLE_CUDA_VMM" not in profile
