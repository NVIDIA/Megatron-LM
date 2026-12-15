# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Validation-only xiaomi-mimo routing capture and differentiable fixed-expert replay."""

import torch


class LayoutDiagnostics:
    def __init__(self, model, args, tokens):
        self.tokens = tokens
        self.records = {}
        self.originals = []
        self.reference = None
        if args.diagnostics_input:
            saved = torch.load(args.diagnostics_input, map_location="cpu", weights_only=True)
            if not torch.equal(saved["tokens"], tokens):
                raise ValueError("Routing reference tokens differ")
            if saved["positions"].tolist() != list(range(len(tokens))):
                raise ValueError("Routing reference must have full CP=1 token coverage")
            self.reference = saved["diagnostics"]["routes"]
        for name, module in model.named_modules():
            if not name.endswith(".router"):
                continue
            if (
                module.config.moe_router_score_function != "sigmoid"
                or module.config.moe_aux_loss_coeff
            ):
                raise ValueError(
                    "This diagnostic requires xiaomi-mimo sigmoid routing without auxiliary loss"
                )
            original = module.routing
            self.originals.append((module, original))
            self.records[name] = {"positions": [], "native": [], "used": []}

            def routing(logits, *positional, name=name, module=module, original=original, **kwargs):
                probs, route = original(logits, *positional, **kwargs)
                if route.dtype != torch.bool:
                    raise ValueError("This diagnostic expects a dense boolean routing map")
                selected = route
                if self.reference is not None:
                    selected = self.reference[name]["used"][self.positions.cpu()].to(route.device)
                    # Recompute mixing weights from CURRENT logits: freezing HF probabilities
                    # would remove the router derivative and invalidate backward comparison.
                    indices = selected.nonzero(as_tuple=True)[1].view(-1, module.topk)
                    scores = torch.sigmoid(logits.float().reshape_as(probs)).gather(1, indices)
                    weights = scores / (scores.sum(-1, keepdim=True) + 1e-20)
                    weights = weights * module.config.moe_router_topk_scaling_factor
                    probs = torch.zeros_like(probs).scatter(1, indices, weights)
                record = self.records[name]
                record["positions"].append(self.positions.cpu())
                record["native"].append(route.detach().cpu())
                record["used"].append(selected.detach().cpu())
                return probs, selected

            module.routing = routing

    def before_forward(self, positions):
        self.positions = positions

    def finish(self):
        for module, original in self.originals:
            module.routing = original
        routes = {}
        for name, record in self.records.items():
            routes[name] = {key: torch.cat(value) for key, value in record.items()}
        return {"routes": routes, "mode": "fixed-expert-ids" if self.reference else "native"}


layout_diagnostics = LayoutDiagnostics
