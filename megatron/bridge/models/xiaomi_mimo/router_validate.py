# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Forward-only HF router-output replay for xiaomi-mimo numerical validation."""

import argparse
import json
from pathlib import Path

import torch

from megatron.bridge.models.xiaomi_mimo.diagnose import metrics


def capture_reference(path, output, tokens_path=None, seq_length=256):
    """Capture unmodified native HF logits and every MoE gate's IDs and weights."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    count = torch.cuda.device_count()
    device_map = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.swa_rotary_emb": 0,
        "model.norm": count - 1,
        "lm_head": count - 1,
    }
    device_map.update(
        {
            f"model.layers.{i}": i * count // config.num_hidden_layers
            for i in range(config.num_hidden_layers)
        }
    )
    model = AutoModelForCausalLM.from_pretrained(
        path,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map=device_map,
    ).eval()
    for name, parameter in model.named_parameters():
        if name.endswith("e_score_correction_bias"):
            assert parameter.dtype == torch.float32, (name, parameter.dtype)
    tokens = (
        torch.load(tokens_path, weights_only=True)
        if tokens_path
        else ((torch.arange(seq_length)[None] * 17 + 3) % config.vocab_size)
    )
    assert tokens.shape[0] == 1, "This diagnostic currently supports batch size one."
    output.mkdir(parents=True, exist_ok=True)
    torch.save(tokens.cpu(), output / "tokens.pt")
    tokens = tokens.to("cuda:0")
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    distance = positions[:, None] - positions[None, :]
    masks = {}
    for kind, allowed in (
        ("full_attention", distance >= 0),
        ("sliding_window_attention", (distance >= 0) & (distance < config.sliding_window)),
    ):
        masks[kind] = torch.zeros_like(distance, dtype=torch.bfloat16).masked_fill(
            ~allowed, torch.finfo(torch.bfloat16).min
        )[None, None]
    routes = {}
    handles = []

    def capture(layer):
        def hook(module, inputs, result):
            assert layer not in routes
            ids, weights = result
            assert ids.shape == weights.shape == (tokens.shape[1], config.num_experts_per_tok)
            assert torch.isfinite(weights).all()
            assert (ids.sort(-1).values.diff(dim=-1) > 0).all()
            routes[layer] = {"ids": ids.cpu(), "weights": weights.cpu()}

        return hook

    for i, layer in enumerate(model.model.layers):
        if hasattr(layer.mlp, "gate"):
            handles.append(layer.mlp.gate.register_forward_hook(capture(i)))
    with torch.no_grad():
        logits = model(input_ids=tokens, attention_mask=masks, use_cache=False).logits.cpu()
    assert len(routes) == len(handles) and routes and torch.isfinite(logits).all()
    for handle in handles:
        handle.remove()
    torch.save(
        {"tokens": tokens.cpu(), "routes": routes, "num_experts": config.n_routed_experts},
        output / "hf-router.pt",
    )
    torch.save(logits, output / "hf-logits.pt")
    print("HF_ROUTER_CAPTURE", len(routes), tuple(tokens.shape), flush=True)


class RouterReplay:
    """Validation-only hook; preserve production routing and report replaced outputs."""

    def __init__(self, models, groups, selected, reference, tokens):
        data = torch.load(reference / "hf-router.pt", weights_only=True)
        assert torch.equal(data["tokens"], tokens.cpu())
        assert tokens.shape[0] == 1
        self.enabled = False
        self.records = {}
        self.handles = []
        self.layers = []
        positions = selected.cpu()
        if groups.tp.size() > 1:
            positions = positions.chunk(groups.tp.size())[groups.tp.rank()]
        for model in models:
            while hasattr(model, "module"):
                model = model.module
            for layer in model.decoder.layers:
                if not hasattr(layer.mlp, "router"):
                    continue
                number = (layer.layer_number - 1) // 2
                assert number in data["routes"], number
                self.layers.append(number)
                record = data["routes"][number]
                ids = record["ids"][positions].cuda()
                weights = record["weights"][positions].cuda()
                shape = (len(positions), data["num_experts"])
                target_probs = torch.zeros(
                    shape, dtype=weights.dtype, device=weights.device
                ).scatter_(1, ids, weights)
                target_map = torch.zeros(shape, dtype=torch.bool, device=weights.device).scatter_(
                    1, ids, True
                )

                def hook(
                    module,
                    inputs,
                    result,
                    number=number,
                    target_probs=target_probs,
                    target_map=target_map,
                ):
                    probs, routing_map = result
                    assert (
                        probs.shape == target_probs.shape and routing_map.shape == target_map.shape
                    )
                    assert routing_map.dtype == torch.bool and probs.dtype == target_probs.dtype
                    assert inputs[0].shape[:2] == (target_map.shape[0], 1)
                    mode = "replay" if self.enabled else "normal"
                    key = f"{mode}-{number}"
                    assert key not in self.records, key
                    self.records[key] = {
                        "layer": number,
                        "mode": mode,
                        "tokens": target_map.shape[0],
                        "tokens_with_different_experts": (routing_map != target_map)
                        .any(-1)
                        .sum()
                        .item(),
                        "selected_experts": target_map.sum().item(),
                        "replayed": self.enabled,
                    }
                    if self.enabled:
                        return target_probs.clone(), target_map.clone()

                self.handles.append(layer.mlp.router.register_forward_hook(hook))
        assert len(self.layers) == len(set(self.layers))

    def finish(self, output):
        assert len(self.records) == 2 * len(self.layers)
        for layer in self.layers:
            assert self.records[f"replay-{layer}"]["replayed"]
        for handle in self.handles:
            handle.remove()
        rank = torch.distributed.get_rank()
        (output / f"routing-rank{rank}.json").write_text(json.dumps(self.records, indent=2) + "\n")


def compare(output, cp, threshold=0.01):
    expected = torch.load(output / "hf-logits.pt", weights_only=True).double()
    results = {"threshold": threshold, "router_replay": "HF expert IDs and mixing weights"}
    for mode in ("normal", "replay"):
        actual = torch.empty_like(expected)
        coverage = torch.zeros(expected.shape[1], dtype=torch.int)
        for rank in range(cp):
            part = torch.load(output / f"{mode}-cp{rank}.pt", weights_only=True)
            actual[:, part["positions"]] = part["logits"].double()
            coverage[part["positions"]] += 1
        assert (coverage == 1).all() and torch.isfinite(actual).all()
        result = metrics(actual, expected)
        result["top1_agreement"] = (actual.argmax(-1) == expected.argmax(-1)).double().mean().item()
        result["pass"] = result["relative_l2"] < threshold
        results[mode] = result
    routes = torch.load(output / "hf-router.pt", weights_only=True)["routes"]
    coverage = {mode: {layer: 0 for layer in routes} for mode in ("normal", "replay")}
    differing = {mode: 0 for mode in coverage}
    for path in output.glob("routing-rank*.json"):
        for record in json.loads(path.read_text()).values():
            coverage[record["mode"]][record["layer"]] += record["tokens"]
            differing[record["mode"]] += record["tokens_with_different_experts"]
    for mode, counts in coverage.items():
        # This run has DP=1: TP partitions sequence and PP partitions layers.
        assert all(count == expected.shape[1] for count in counts.values()), counts
        results[mode]["router_token_expert_set_disagreement"] = differing[mode] / sum(
            counts.values()
        )
    results["verified_moe_layers"] = len(routes)
    (output / "router-comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=["capture", "compare"])
    parser.add_argument("--path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--cp", type=int, default=2)
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    if args.action == "capture":
        capture_reference(args.path, args.output, args.tokens)
    else:
        result = compare(args.output, args.cp)
        if args.require_pass:
            assert result["replay"]["pass"], result


if __name__ == "__main__":
    main()
