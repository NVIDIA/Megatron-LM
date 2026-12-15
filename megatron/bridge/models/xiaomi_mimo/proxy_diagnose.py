# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Proxy-only, identical-input component checks and numerical interventions."""

import argparse
import copy
import json
import os
import sys
import types
from pathlib import Path

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.xiaomi_mimo.diagnose import metrics
from megatron.core.parallel_state import destroy_model_parallel
from megatron.core.transformer.enums import AttnMaskType


def value(result):
    return result[0] if isinstance(result, tuple) else result


def compare(actual, expected):
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    result = metrics(actual, expected)
    result["exact_fraction"] = (actual.double() == expected.double()).double().mean().item()
    return result


def attention_fp32(q, k, v, mask, scale, sink):
    """Independent full-precision GQA math on the same already-rotated Q/K/V."""
    q, k, v = [x.permute(1, 2, 0, 3).float() for x in (q, k, v)]
    repeats = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)
    scores = (q @ k.transpose(-1, -2)) * scale + mask.float()
    if sink is not None:
        scores = torch.cat(
            (scores, sink.float()[None, :, None, None].expand(*scores.shape[:-1], 1)), -1
        )
    probs = scores.softmax(-1)[..., : k.shape[-2]]
    return (probs @ v).permute(2, 0, 1, 3).contiguous()


def manual_moe(layer, x, ids, weights, before_down, fp32=False):
    """Compare two algebraically equivalent locations for the routing weight."""
    x = x.reshape(-1, x.shape[-1])
    result = torch.zeros_like(x, dtype=torch.float32)
    for expert_id, expert in enumerate(layer.experts):
        rows, slots = torch.where(ids == expert_id)
        if not rows.numel():
            continue
        data = x[rows].float() if fp32 else x[rows]
        gate = torch.nn.functional.linear(data, expert.gate_proj.weight.to(data.dtype))
        up = torch.nn.functional.linear(data, expert.up_proj.weight.to(data.dtype))
        activation = torch.nn.functional.silu(gate) * up
        probability = weights[rows, slots, None]
        if before_down:
            activation = (activation * probability).to(data.dtype)
        y = torch.nn.functional.linear(activation, expert.down_proj.weight.to(data.dtype))
        if not before_down:
            y = y * probability
        result[rows] += y.float()
    return result.to(torch.float32 if fp32 else x.dtype).unsqueeze(0)


@torch.no_grad()
def run(args):
    from transformers import AutoModelForCausalLM

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    bridge = AutoBridge.from_hf_pretrained(args.path, trust_remote_code=True, text_only=True)
    config = bridge.get_model_config()
    t = config.transformer
    if len(t.xiaomi_mimo_swa_pattern) > 8 or t.hidden_size > 512:
        raise ValueError("Layer diagnostics require a proxy with at most 8 layers and width 512.")
    t.tensor_model_parallel_size = t.pipeline_model_parallel_size = 1
    t.context_parallel_size = t.expert_model_parallel_size = 1
    t.sequence_parallel = False
    t.gradient_accumulation_fusion = False
    config.seq_length = 256
    models = bridge.get_model(config, wrap_with_ddp=False)
    wrapped = models[0].eval()
    model = wrapped
    while hasattr(model, "module"):
        model = model.module
    hf = (
        AutoModelForCausalLM.from_pretrained(
            args.path, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .cuda()
        .eval()
    )
    fp32 = copy.deepcopy(hf).float()
    for exported in bridge.export_hf_weights(models, cpu=True, show_progress=False):
        torch.testing.assert_close(
            exported.weight,
            hf.state_dict()[exported.param_name].cpu().to(exported.weight.dtype),
            rtol=0,
            atol=0,
        )
    tokens = (torch.arange(256, device="cuda")[None] * 17 + 3) % hf.config.vocab_size
    positions = torch.arange(256, device="cuda")[None]
    distance = positions[0, :, None] - positions[0, None, :]
    masks = {
        kind: torch.zeros_like(distance, dtype=torch.bfloat16).masked_fill(
            ~allowed, torch.finfo(torch.bfloat16).min
        )[None, None]
        for kind, allowed in (
            ("full_attention", distance >= 0),
            ("sliding_window_attention", (distance >= 0) & (distance < hf.config.sliding_window)),
        )
    }
    remote = sys.modules[type(hf).__module__]
    captures = {"hf": {}, "mg": {}}
    handles = []
    routes = {}

    def hook(bank, key, transpose=False, before=False):
        def save(module, inputs, output=None):
            x = inputs[0] if before else value(output)
            if transpose:
                x = x.transpose(0, 1)
            captures[bank][key] = x.detach().clone()

        return save

    for i, layer in enumerate(hf.model.layers):
        handles.append(
            layer.input_layernorm.register_forward_pre_hook(hook("hf", f"{i}.input", before=True))
        )
        handles.append(layer.input_layernorm.register_forward_hook(hook("hf", f"{i}.attn_norm")))
        handles.append(layer.self_attn.register_forward_hook(hook("hf", f"{i}.attention")))
        handles.append(
            layer.post_attention_layernorm.register_forward_pre_hook(
                hook("hf", f"{i}.post_attention", before=True)
            )
        )
        handles.append(
            layer.post_attention_layernorm.register_forward_hook(hook("hf", f"{i}.mlp_norm"))
        )
        handles.append(layer.mlp.register_forward_hook(hook("hf", f"{i}.ffn")))
        handles.append(layer.register_forward_hook(hook("hf", f"{i}.output")))
        if hasattr(layer.mlp, "gate"):

            def save_route(module, inputs, output, i=i):
                routes[i] = tuple(x.detach().clone() for x in output)

            handles.append(layer.mlp.gate.register_forward_hook(save_route))
    handles.append(hf.model.norm.register_forward_hook(hook("hf", "final_norm")))
    expected = hf(input_ids=tokens, attention_mask=masks, use_cache=False).logits
    for h in handles:
        h.remove()
    handles.clear()
    for i in range(hf.config.num_hidden_layers):
        attn_layer, ffn_layer = model.decoder.layers[2 * i : 2 * i + 2]
        handles.append(
            attn_layer.input_layernorm.register_forward_pre_hook(
                hook("mg", f"{i}.input", True, True)
            )
        )
        handles.append(
            attn_layer.input_layernorm.register_forward_hook(hook("mg", f"{i}.attn_norm", True))
        )
        handles.append(
            attn_layer.self_attention.register_forward_hook(hook("mg", f"{i}.attention", True))
        )
        handles.append(attn_layer.register_forward_hook(hook("mg", f"{i}.post_attention", True)))
        handles.append(ffn_layer.mlp.register_forward_hook(hook("mg", f"{i}.ffn", True)))
        handles.append(ffn_layer.register_forward_hook(hook("mg", f"{i}.output", True)))
        if i in routes:
            handles.append(
                ffn_layer.pre_mlp_layernorm.register_forward_hook(hook("mg", f"{i}.mlp_norm", True))
            )
    handles.append(model.decoder.final_norm.register_forward_hook(hook("mg", "final_norm", True)))
    records = {"layers": {}, "components": {}, "interventions": {}}
    ordinary = wrapped(tokens, positions, None, runtime_gather_output=True)
    records["ordinary_logits"] = compare(ordinary, expected)
    routing_handles = []
    for i, (ids, weights) in routes.items():
        ffn = model.decoder.layers[2 * i + 1].mlp
        probs = torch.zeros(
            (256, hf.config.n_routed_experts), device="cuda", dtype=weights.dtype
        ).scatter_(1, ids, weights)
        route_map = probs != 0

        def replace_router(module, inputs, output, probs=probs, route_map=route_map):
            assert output[0].shape == probs.shape
            return probs, route_map

        routing_handles.append(ffn.router.register_forward_hook(replace_router))

        def replace_hf_router(module, inputs, output, ids=ids, weights=weights):
            return ids, weights

        routing_handles.append(hf.model.layers[i].mlp.gate.register_forward_hook(replace_hf_router))
        routing_handles.append(
            fp32.model.layers[i].mlp.gate.register_forward_hook(replace_hf_router)
        )
    actual = wrapped(tokens, positions, None, runtime_gather_output=True)
    records["replay_logits"] = compare(actual, expected)
    for key, x in captures["mg"].items():
        records["layers"][key] = compare(x, captures["hf"][key])
    for h in handles:
        h.remove()
    hf32 = fp32(
        input_ids=tokens, attention_mask={k: v.float() for k, v in masks.items()}, use_cache=False
    ).logits
    records["hf_bf16_vs_fp32_fixed_routes"] = compare(expected, hf32)
    records["mg_bf16_vs_fp32_fixed_routes"] = compare(actual, hf32)

    for i, layer in enumerate(hf.model.layers):
        ma, mf = model.decoder.layers[2 * i : 2 * i + 2]
        attention = ma.self_attention
        ha = layer.self_attn
        inp = captures["hf"][f"{i}.input"]
        norm = captures["hf"][f"{i}.attn_norm"]
        post = captures["hf"][f"{i}.post_attention"]
        comp = {}
        comp["input_norm"] = compare(ma.input_layernorm(inp.transpose(0, 1)).transpose(0, 1), norm)
        local = {}

        def qkv_hook(module, inputs, output):
            local["qkv"] = value(output)

        def core_pre(module, inputs):
            local["q"], local["k"], local["v"] = inputs[:3]

        def core_post(module, inputs, output):
            local["context"] = value(output)

        hh = [
            attention.linear_qkv.register_forward_hook(qkv_hook),
            attention.core_attention.register_forward_pre_hook(core_pre),
            attention.core_attention.register_forward_hook(core_post),
        ]
        branch = value(attention(norm.transpose(0, 1), None)).transpose(0, 1)
        for h in hh:
            h.remove()
        comp["attention_branch_same_normalized_input"] = compare(
            branch, captures["hf"][f"{i}.attention"]
        )
        qkv = local["qkv"].view(256, 1, attention.groups, -1)
        mq, mk, mv = qkv.split(
            (attention.heads_per_group * attention.qk_dim, attention.qk_dim, attention.v_dim), -1
        )
        mq = mq.reshape(256, 1, -1, attention.qk_dim)
        if ha.projection_layout == "fused_qkv":
            hq, hk, hv = ha.qkv_proj(norm).split((ha.q_size, ha.k_size, ha.v_size), -1)
        else:
            hq, hk, hv = ha.q_proj(norm), ha.k_proj(norm), ha.v_proj(norm)
        hq = hq.view(1, 256, ha.num_attention_heads, ha.head_dim).permute(1, 0, 2, 3)
        hk = hk.view(1, 256, ha.num_key_value_heads, ha.head_dim).permute(1, 0, 2, 3)
        hv = hv.view(1, 256, ha.num_key_value_heads, ha.v_head_dim).permute(1, 0, 2, 3)
        for key, a, b in (
            ("q_projection", mq, hq),
            ("k_projection", mk, hk),
            ("v_projection", mv, hv),
        ):
            comp[key] = compare(a, b)
        rotary = (
            hf.model.swa_rotary_emb if hf.config.hybrid_layer_pattern[i] else hf.model.rotary_emb
        )
        embedding = rotary(norm, positions)
        d = ha.rope_dim
        rq, rk = remote.apply_rotary_pos_emb(
            hq.permute(1, 2, 0, 3)[..., :d], hk.permute(1, 2, 0, 3)[..., :d], *embedding
        )
        rq = torch.cat((rq, hq.permute(1, 2, 0, 3)[..., d:]), -1).permute(2, 0, 1, 3)
        rk = torch.cat((rk, hk.permute(1, 2, 0, 3)[..., d:]), -1).permute(2, 0, 1, 3)
        comp["q_after_rope"] = compare(local["q"], rq)
        comp["k_after_rope"] = compare(local["k"], rk)
        comp["scaled_v"] = compare(local["v"], hv * ha.v_scale)
        mask = masks[layer.attention_type]
        q, k, v = (local[key] for key in ("q", "k", "v"))
        core = local["context"].view(256, 1, ha.num_attention_heads, ha.v_head_dim)
        eager = remote.eager_attention_forward(
            ha,
            q.permute(1, 2, 0, 3),
            k.permute(1, 2, 0, 3),
            v.permute(1, 2, 0, 3),
            mask,
            scaling=ha.scaling,
            sinks=ha.attention_sink_bias,
        )[0].transpose(0, 1)
        precise = attention_fp32(q, k, v, mask, ha.scaling, ha.attention_sink_bias)
        comp["attention_core_te_vs_hf_same_qkv"] = compare(core, eager)
        comp["attention_core_te_vs_fp32"] = compare(core, precise)
        comp["attention_core_hf_vs_fp32"] = compare(eager, precise)
        comp["attention_core_te_vs_rounded_fp32"] = compare(core, precise.bfloat16())
        comp["attention_core_first128_te_vs_fp32"] = compare(core[:128], precise[:128])
        comp["attention_core_last128_te_vs_fp32"] = compare(core[128:], precise[128:])
        comp["output_projection_same_context"] = compare(
            value(attention.linear_proj(local["context"].reshape(256, 1, -1))).transpose(0, 1),
            ha.o_proj(local["context"].reshape(256, 1, -1).transpose(0, 1)),
        )
        mlp_result = {}
        h = mf.mlp.register_forward_hook(
            lambda module, inputs, output: mlp_result.update(branch=value(output).clone())
        )
        ffn_output = value(mf(post.transpose(0, 1), attention_mask=None)).transpose(0, 1)
        h.remove()
        hb = layer.mlp(layer.post_attention_layernorm(post))
        f32layer = fp32.model.layers[i]
        f32branch = f32layer.mlp(f32layer.post_attention_layernorm(post.float()))
        comp["ffn_branch_same_residual"] = compare(mlp_result["branch"].transpose(0, 1), hb)
        comp["ffn_residual_same_input"] = compare(ffn_output, post + hb)
        comp["ffn_mg_vs_fp32_same_input"] = compare(mlp_result["branch"].transpose(0, 1), f32branch)
        comp["ffn_hf_vs_fp32_same_input"] = compare(hb, f32branch)
        if i in routes:
            actual_norm = mf.pre_mlp_layernorm(post.transpose(0, 1)).transpose(0, 1)
            ids, weights = routes[i]
            before = manual_moe(layer.mlp, actual_norm, ids, weights, True)
            after = manual_moe(layer.mlp, actual_norm, ids, weights, False)
            comp["moe_mg_vs_manual_weight_before_down"] = compare(
                mlp_result["branch"].transpose(0, 1), before
            )
            comp["moe_manual_before_vs_after_down"] = compare(before, after)
            comp["moe_hf_vs_manual_weight_after_down"] = compare(layer.mlp(actual_norm), after)
            comp["moe_fp32_before_vs_after_down"] = compare(
                manual_moe(layer.mlp, actual_norm, ids, weights, True, True),
                manual_moe(layer.mlp, actual_norm, ids, weights, False, True),
            )
        # Unit norm weights conceal the difference between one and two BF16 casts.
        old_weight = ma.input_layernorm.weight.clone()
        nonunit_weight = torch.linspace(0.5, 1.5, old_weight.numel(), device="cuda").to(
            old_weight.dtype
        )
        ma.input_layernorm.weight.copy_(nonunit_weight)
        te_norm = ma.input_layernorm(inp.transpose(0, 1)).transpose(0, 1)
        normalized = inp.float() * torch.rsqrt(
            inp.float().square().mean(-1, keepdim=True) + layer.input_layernorm.variance_epsilon
        )
        single_cast = (normalized * nonunit_weight.float()).bfloat16()
        double_cast = normalized.bfloat16() * nonunit_weight
        comp["nonunit_norm_te_vs_single_cast"] = compare(te_norm, single_cast)
        comp["nonunit_norm_te_vs_hf_double_cast"] = compare(te_norm, double_cast)
        ma.input_layernorm.weight.copy_(old_weight)
        records["components"][str(i)] = comp
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "proxy-components.json").write_text(json.dumps(records, indent=2) + "\n")
    print("COMPONENT_CHECKS_COMPLETE", flush=True)

    def run_intervention(tag):
        logits = wrapped(tokens, positions, None, runtime_gather_output=True)
        records["interventions"][tag] = compare(logits, expected)
        print(tag, records["interventions"][tag]["relative_l2"], flush=True)
        (args.output / "proxy-components.json").write_text(json.dumps(records, indent=2) + "\n")

    originals = []
    for i, layer in enumerate(hf.model.layers):
        core = model.decoder.layers[2 * i].self_attention.core_attention
        originals.append((core, core.forward))

        def eager_core(
            self,
            q,
            k,
            v,
            attention_mask=None,
            ha=layer.self_attn,
            mask=masks[layer.attention_type],
            **kwargs,
        ):
            result = remote.eager_attention_forward(
                ha,
                q.permute(1, 2, 0, 3),
                k.permute(1, 2, 0, 3),
                v.permute(1, 2, 0, 3),
                mask,
                scaling=ha.scaling,
                sinks=ha.attention_sink_bias,
            )[0]
            return result.transpose(0, 1).reshape(q.shape[0], q.shape[1], -1).contiguous()

        core.forward = types.MethodType(eager_core, core)
    run_intervention("mg_with_hf_attention_core")
    for module, original in originals:
        module.forward = original
    originals.clear()
    for i, layer in enumerate(hf.model.layers):
        attention = model.decoder.layers[2 * i].self_attention
        originals.append((attention, attention.forward))
        rotary = (
            hf.model.swa_rotary_emb if hf.config.hybrid_layer_pattern[i] else hf.model.rotary_emb
        )

        def native_attention(self, x, attention_mask=None, layer=layer, rotary=rotary, **kwargs):
            x = x.transpose(0, 1)
            y = layer.self_attn(x, rotary(x, positions), masks[layer.attention_type])[0]
            return y.transpose(0, 1).contiguous(), None

        attention.forward = types.MethodType(native_attention, attention)
    run_intervention("mg_with_hf_full_attention")
    for i, layer in enumerate(hf.model.layers):
        mlp = model.decoder.layers[2 * i + 1].mlp
        originals.append((mlp, mlp.forward))

        def native_ffn(self, x, layer=layer, moe=i in routes, **kwargs):
            x = x.transpose(0, 1)
            if not moe:
                x = layer.post_attention_layernorm(x)
            return layer.mlp(x).transpose(0, 1).contiguous(), None

        mlp.forward = types.MethodType(native_ffn, mlp)
    run_intervention("mg_with_hf_attention_and_ffn")
    for i, layer in enumerate(hf.model.layers):
        norm_modules = [(model.decoder.layers[2 * i].input_layernorm, layer.input_layernorm)]
        if i in routes:
            norm_modules.append(
                (model.decoder.layers[2 * i + 1].pre_mlp_layernorm, layer.post_attention_layernorm)
            )
        for mg_norm, hf_norm in norm_modules:
            originals.append((mg_norm, mg_norm.forward))

            def native_norm(self, x, hf_norm=hf_norm):
                return hf_norm(x.transpose(0, 1)).transpose(0, 1).contiguous()

            mg_norm.forward = types.MethodType(native_norm, mg_norm)
    final_norm = model.decoder.final_norm
    originals.append((final_norm, final_norm.forward))

    def native_final_norm(self, x):
        return hf.model.norm(x.transpose(0, 1)).transpose(0, 1).contiguous()

    final_norm.forward = types.MethodType(native_final_norm, final_norm)
    run_intervention("mg_with_hf_attention_ffn_and_norms")
    head = model.output_layer
    originals.append((head, head.forward))

    def native_head(self, x, **kwargs):
        return hf.lm_head(x.transpose(0, 1)).transpose(0, 1).contiguous(), None

    head.forward = types.MethodType(native_head, head)
    run_intervention("mg_with_all_hf_arithmetic")
    for module, original in originals:
        module.forward = original
    for h in routing_handles:
        h.remove()
    torch.cuda.synchronize()
    destroy_model_parallel()
    torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
