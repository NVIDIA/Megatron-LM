# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Generate equivalent, synthetic packed and BF16 checkpoints for Ergo conversion tests."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def write_fixture(work_dir: Path) -> tuple[Path, Path]:
    """Write the packed and independently decoded BF16 releases. No external checkpoint is needed."""
    hidden, heads, kv_heads, head_dim = 256, 4, 2, 64
    expert_width, shared_width, dense_width = 128, 256, 384
    vocab, num_experts, layers = 512, 8, 4
    config = dict(
        architectures=["ErgoForCausalLM"],
        model_type="ergo",
        vocab_size=vocab,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        hidden_size=hidden,
        num_dense_blocks=1,
        first_dense_intermediate_size=dense_width,
        intermediate_size=expert_width,
        moe_intermediate_size=expert_width,
        shared_intermediate_size=shared_width,
        num_experts=num_experts,
        num_experts_per_tok=2,
        moe_routed_scaling_factor=2**0.5,
        global_attention_every_n_layers=4,
        global_attention_scale=None,
        local_attention_window=512,
        max_position_embeddings=131072,
        rope_theta=1000000.0,
        rms_norm_eps=1e-12,
        bos_token_id=2,
        eos_token_id=1,
        pad_token_id=0,
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
    )
    gen = torch.Generator().manual_seed(21971)

    def random_weight(*shape, scale=0.035, offset=0.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen) * scale + offset).to(dtype)

    def norm(*shape):
        return random_weight(*shape, scale=0.1, offset=1.0, dtype=torch.float32)

    common = {
        "tok_embeddings.weight": random_weight(vocab, hidden, dtype=torch.float32),
        "norm.weight": norm(hidden),
        "output.weight": random_weight(vocab, hidden),
    }
    packed = {}
    bf16 = {}
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    for layer in range(layers):
        prefix = f"layers.{layer}."
        for key in (
            "attention_norm.weight",
            "ffn_norm.weight",
            "post_attention_norm.weight",
            "post_ffn_norm.weight",
        ):
            common[prefix + key] = norm(hidden)
        for key in ("post_attention_residual.scale", "post_ffn_residual.scale"):
            common[prefix + key] = random_weight(hidden, scale=0.15, dtype=torch.float32)
        common[prefix + "attention.wqkv.weight"] = random_weight(
            (heads + 2 * kv_heads) * head_dim, hidden
        )
        common[prefix + "attention.wo.weight"] = random_weight(hidden, hidden)
        for name in ("q_norm", "k_norm"):
            common[prefix + f"attention.{name}.weight"] = norm(head_dim)
        ffn = prefix + "feed_forward."
        if layer == 0:
            common[ffn + "up.weight"] = random_weight(dense_width, hidden)
            common[ffn + "down.weight"] = random_weight(hidden, dense_width)
            continue
        common[ffn + "gate_kernel"] = random_weight(
            hidden, num_experts, scale=0.009, dtype=torch.float32
        )
        # Select a distinct expert on each EP rank with a comfortable margin; vary
        # the winners across layers, retaining unequal, input-dependent mixture weights.
        bias = torch.zeros(num_experts)
        bias[layer] = 0.7
        bias[layer + num_experts // 2] = 0.8
        common[ffn + "router_bias"] = bias
        common[ffn + "shared_up_proj"] = random_weight(hidden, shared_width)
        common[ffn + "shared_down_proj"] = random_weight(shared_width, hidden)
        common[ffn + "shared_expert_output_norm.scale"] = norm(hidden)
        common[ffn + "expert_output_norm.scale"] = norm(num_experts, hidden)
        for name, rows, cols in (
            ("up_proj", expert_width, hidden),
            ("down_proj", hidden, expert_width),
        ):
            # Sample logical codes, then independently create a packed serving tensor
            # and its floating-point equivalent. Include all sign and magnitude codes.
            codes = torch.randint(16, (num_experts, rows, cols), generator=gen, dtype=torch.uint8)
            exponent = torch.randint(-8, -4, (num_experts, rows, cols // 32), generator=gen)
            packed[ffn + name] = codes[..., ::2] | (codes[..., 1::2] << 4)
            packed[ffn + name + "_scale"] = (127 + exponent).to(torch.uint8)
            values = magnitudes[(codes % 8).long()] * torch.where(codes < 8, 1.0, -1.0)
            values = values * torch.exp2(exponent.float()).repeat_interleave(32, dim=-1)
            bf16[ffn + name] = values.transpose(1, 2).contiguous().bfloat16()

    paths = (work_dir / "packed", work_dir / "bf16")
    for path, experts, quantized in zip(paths, (packed, bf16), (True, False)):
        path.mkdir(parents=True, exist_ok=True)
        metadata = dict(config)
        if quantized:
            metadata["quantization_config"] = {"quant_method": "mxfp4"}
        (path / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if not quantized:
            save_file({**common, **experts}, path / "model.safetensors")
            continue
        # Match the published release's indexed, sharded representation so strict
        # re-export must regenerate the index after dropping packed scale tensors.
        weight_map = {}
        total_size = 0
        for i, shard in enumerate((common, experts), start=1):
            filename = f"model-{i:05d}-of-00002.safetensors"
            save_file(shard, path / filename)
            weight_map.update(dict.fromkeys(shard, filename))
            total_size += sum(value.numel() * value.element_size() for value in shard.values())
        index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return paths
