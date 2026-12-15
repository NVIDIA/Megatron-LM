# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Opt-in full-model mismatch localization; precision variants are diagnostic only."""

import json
import sys
import types

import torch


def capture_megatron(models, groups, selected, output, tp):
    def save(name, value):
        value = value.detach().contiguous()
        if tp > 1:
            pieces = [torch.empty_like(value) for _ in range(tp)]
            torch.distributed.all_gather(pieces, value, group=groups.tp)
            value = torch.cat(pieces)
        if groups.tp.rank() == 0:
            torch.save(
                {"positions": selected.cpu(), "hidden": value.transpose(0, 1).cpu()},
                output / f"{name}-cp{groups.cp.rank()}.pt",
            )

    def layer_hook(module, inputs, result):
        save(f"layer-{module.layer_number}", result[0] if isinstance(result, tuple) else result)

    for model in models:
        while hasattr(model, "module"):
            model = model.module
        for layer in model.decoder.layers:
            layer.register_forward_hook(layer_hook)
            if hasattr(layer.self_attention, "linear_qkv"):
                layer.input_layernorm.register_forward_hook(
                    lambda module, inputs, result, number=layer.layer_number: save(
                        f"norm-{number}", result
                    )
                )


def metrics(actual, expected):
    actual, expected = actual.double().cpu(), expected.double().cpu()
    diff = actual - expected
    centered_actual = actual - actual.mean(-1, keepdim=True)
    centered_expected = expected - expected.mean(-1, keepdim=True)
    return {
        "relative_l2": (diff.norm() / expected.norm()).item(),
        "max_abs": diff.abs().max().item(),
        "actual_norm": actual.norm().item(),
        "expected_norm": expected.norm().item(),
        "cosine": torch.nn.functional.cosine_similarity(
            actual.flatten(), expected.flatten(), dim=0
        ).item(),
        "centered_relative_l2": (
            (centered_actual - centered_expected).norm() / centered_expected.norm()
        ).item(),
    }


def diagnose_reference(model, tokens, masks, output, cp):
    actual = None
    captures = {}

    def save(name):
        def hook(module, inputs, result):
            captures[name] = result.detach().cpu()

        return hook

    def save_input(name):
        def hook(module, inputs):
            captures[name] = inputs[0].detach().cpu()

        return hook

    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(save(f"layer-{2*i+2}"))
        layer.post_attention_layernorm.register_forward_pre_hook(save_input(f"layer-{2*i+1}"))
        layer.input_layernorm.register_forward_hook(save(f"norm-{2*i+1}"))
    records = {}

    def run(tag):
        nonlocal actual
        captures.clear()
        with torch.no_grad():
            expected = (
                model(input_ids=tokens, attention_mask=masks, use_cache=False).logits.float().cpu()
            )
        torch.save(expected, output / f"reference-logits-{tag}.pt")
        if actual is None:
            actual = torch.empty_like(expected)
            for rank in range(cp):
                part = torch.load(output / f"megatron-cp{rank}.pt", weights_only=True)
                actual[:, part["positions"]] = part["logits"].float()
        result = {"logits": metrics(actual, expected), "layers": {}}
        result["logits"]["top1_agreement"] = (
            (actual.argmax(-1) == expected.argmax(-1)).float().mean().item()
        )
        for name, hidden in captures.items():
            combined = torch.empty_like(hidden)
            for rank in range(cp):
                part = torch.load(output / f"{name}-cp{rank}.pt", weights_only=True)
                combined[:, part["positions"]] = part["hidden"].to(combined.dtype)
            result["layers"][name] = metrics(combined, hidden)
        records[tag] = result
        (output / "diagnostics.json").write_text(json.dumps(records, indent=2) + "\n")
        print(tag, json.dumps(result["logits"]), flush=True)

    run("native")

    # Hold each block's input fixed to separate local arithmetic differences
    # from changes propagated through earlier blocks and expert choices.
    def recorded(name, device):
        combined = None
        for rank in range(cp):
            part = torch.load(output / f"{name}-cp{rank}.pt", weights_only=True)
            if combined is None:
                combined = torch.empty(
                    (1, tokens.shape[1], part["hidden"].shape[-1]), dtype=part["hidden"].dtype
                )
            combined[:, part["positions"]] = part["hidden"]
        return combined.to(device)

    local = {}
    with torch.no_grad():
        for i, layer in enumerate(model.model.layers):
            device = layer.input_layernorm.weight.device
            residual = recorded(f"layer-{2*i+1}", device)
            expected = residual + layer.mlp(layer.post_attention_layernorm(residual))
            local[f"mlp-{i}"] = metrics(recorded(f"layer-{2*i+2}", device), expected)
            normalized = residual.float() * torch.rsqrt(
                residual.float().square().mean(-1, keepdim=True)
                + layer.post_attention_layernorm.variance_epsilon
            )
            normalized = (normalized * layer.post_attention_layernorm.weight.float()).to(
                residual.dtype
            )
            expected = residual + layer.mlp(normalized)
            local[f"mlp_single_cast_norm-{i}"] = metrics(
                recorded(f"layer-{2*i+2}", device), expected
            )
            normalized = recorded(f"norm-{2*i+1}", device)
            residual = (
                model.model.embed_tokens(tokens).to(device)
                if i == 0
                else recorded(f"layer-{2*i}", device)
            )
            rotary = (
                model.model.swa_rotary_emb
                if model.config.hybrid_layer_pattern[i]
                else model.model.rotary_emb
            )
            positions = torch.arange(tokens.shape[1], device=device)[None]
            embedding = tuple(x.to(device) for x in rotary(normalized, positions))
            mask = masks[layer.attention_type].to(device)
            expected = residual + layer.self_attn(normalized, embedding, mask)[0]
            local[f"attention-{i}"] = metrics(recorded(f"layer-{2*i+1}", device), expected)
    (output / "local-block-comparison.json").write_text(json.dumps(local, indent=2) + "\n")
    print("LOCAL_BLOCK_COMPARISON_COMPLETE", flush=True)

    def norm_forward(self, x):
        normalized = x.float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + self.variance_epsilon
        )
        return (normalized * self.weight.float()).to(x.dtype)

    for module in model.modules():
        if type(module).__name__ == "MiMoV2RMSNorm":
            # Accelerate's device hook calls _old_forward when installed.
            attr = "_old_forward" if hasattr(module, "_old_forward") else "forward"
            setattr(module, attr, types.MethodType(norm_forward, module))
    run("single_cast_norm")

    remote = sys.modules[type(model).__module__]
    original_rope = remote.apply_rotary_pos_emb

    def rope(q, k, cos, sin, **kwargs):
        a, b = original_rope(q.float(), k.float(), cos.float(), sin.float(), **kwargs)
        return a.to(q.dtype), b.to(k.dtype)

    remote.apply_rotary_pos_emb = rope
    for rotary in (model.model.rotary_emb, model.model.swa_rotary_emb):
        attr = "_old_forward" if hasattr(rotary, "_old_forward") else "forward"
        original = getattr(rotary, attr)

        def forward(self, x, position_ids, original=original):
            return original(x.float(), position_ids)

        setattr(rotary, attr, types.MethodType(forward, rotary))
    original_attention = remote.eager_attention_forward

    def attention(
        module, query, key, value, attention_mask, scaling, dropout=0.0, sinks=None, **kwargs
    ):
        result, weights = original_attention(
            module,
            query.float(),
            key.float(),
            value.float(),
            attention_mask,
            scaling,
            dropout,
            sinks,
            **kwargs,
        )
        return result.to(query.dtype), weights

    remote.eager_attention_forward = attention

    def mlp_forward(self, x):
        gate, up = self.gate_proj(x), self.up_proj(x)
        return self.down_proj((self.act_fn(gate.float()) * up.float()).to(x.dtype))

    for module in model.modules():
        if type(module).__name__ == "MiMoV2MLP":
            attr = "_old_forward" if hasattr(module, "_old_forward") else "forward"
            setattr(module, attr, types.MethodType(mlp_forward, module))
    run("fp32_intermediates")
    # A mathematical reference with FP32 activations and transient FP32 linear
    # weights avoids retaining a second full checkpoint in GPU memory.
    torch.set_float32_matmul_precision("highest")
    model.model.embed_tokens.register_forward_hook(lambda module, inputs, result: result.float())

    def linear_forward(self, x):
        bias = None if self.bias is None else self.bias.float()
        return torch.nn.functional.linear(x.float(), self.weight.float(), bias)

    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            attr = "_old_forward" if hasattr(module, "_old_forward") else "forward"
            setattr(module, attr, types.MethodType(linear_forward, module))
    run("fp32_compute")
    native = torch.load(output / "reference-logits-native.pt", weights_only=True)
    precise = torch.load(output / "reference-logits-fp32_compute.pt", weights_only=True)
    records["native_bf16_vs_fp32"] = metrics(native, precise)
    (output / "diagnostics.json").write_text(json.dumps(records, indent=2) + "\n")
    print("DIAGNOSTICS_COMPLETE_NO_PASS_CLAIM", flush=True)
