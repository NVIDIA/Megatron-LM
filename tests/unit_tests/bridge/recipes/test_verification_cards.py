# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check recipe references without importing optional model or accelerator dependencies."""

import ast
from functools import cache
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[4]
MODELS = ROOT / "megatron" / "bridge" / "models"
CARDS = sorted(MODELS.rglob("card.yaml"))


@cache
def _functions(source):
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    return {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}


@pytest.mark.parametrize("path", CARDS, ids=[str(p.parent.relative_to(MODELS)) for p in CARDS])
def test_recipe_card_references(path):
    """Check the training index and resolve each native factory in its model's recipe package."""
    card = yaml.safe_load(path.read_text(encoding="utf-8"))
    training = card["verification_index"].get("training", {})
    indexed = {
        (workflow, device): status
        for device, statuses in training.items()
        for status, workflows in statuses.items()
        for workflow in workflows
    }
    for (workflow, device), status in indexed.items():
        assert card["items"][workflow][device]["status"] == status

    seen = set()
    for workflow in ("pretrain", "sft", "sft_long_context", "peft"):
        for device, entry in card["items"].get(workflow, {}).items():
            for variant in entry.get("variants", []):
                assert indexed[workflow, device] == entry["status"]
                target = variant["recipe"]
                assert target not in seen, target
                seen.add(target)
                module, name = target.split(":")
                source = ROOT.joinpath(*module.split(".")).with_suffix(".py")
                assert source.parent == path.parent / "recipes" / device.lower(), target
                assert name in _functions(source), target
