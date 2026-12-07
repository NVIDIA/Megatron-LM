# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Lazy import aliases for Bridge modules relocated into the family layout.

Aliases share the canonical module objects so classes, registrations, config
loading, and patches keep working across both spellings of an import path.
"""

import sys
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
from types import ModuleType
from typing import Sequence

_PREFIX = "megatron.bridge."
_ALIASES = {
    "models.bailing.bailing_moe2_bridge": "models.bailing.bailing_moe_v2.bailing_moe2_bridge",
    "models.bailing.modeling_bailing_moe_v2": "models.bailing.bailing_moe_v2.modeling",
    "models.beam.modeling_beam": "models.beam.modeling",
    "models.conversion": "conversion",
    "models.decorators": "decorators",
    "models.deepseek.attention": "models.deepseek.deepseek_v3.modeling.attention",
    "models.deepseek.common": "models.deepseek.deepseek_v3.common",
    "models.deepseek.deepseek_v3_bridge": "models.deepseek.deepseek_v3.deepseek_v3_bridge",
    "models.deepseek.deepseek_v4_bridge": "models.deepseek.deepseek_v4.deepseek_v4_bridge",
    "models.deepseek.deepseek_v4_config": "models.deepseek.deepseek_v4.deepseek_v4_config",
    "models.exaone.exaone45.modeling_exaone45": "models.exaone.exaone45.modeling",
    "models.exaone.exaone_moe.modeling_exaone_moe": "models.exaone.exaone_moe.modeling",
    "models.gemma_vl": "models.gemma.gemma_vl",
    "models.glm5next": "models.glm.glm53flash",
    "models.glm5next.modeling_glm53flash": "models.glm.glm53flash.modeling",
    "models.glm_moe_dsa": "models.glm.glm5",
    "models.glm_moe_dsa.modeling_glm5": "models.glm.glm5.modeling",
    "models.gpt": "models.common.gpt",
    "models.hf_pretrained": "hf_pretrained",
    "models.hybrid": "models.common.hybrid",
    "models.inkling.inkling2_bridge": "models.inkling.inkling2.inkling2_bridge",
    "models.inkling.inkling2_builder": "models.inkling.inkling2.inkling2_builder",
    "models.inkling.inkling2_config": "models.inkling.inkling2.inkling2_config",
    "models.inkling.inkling2_quantization": "models.inkling.inkling2.inkling2_quantization",
    "models.inkling.modeling_inkling2": "models.inkling.inkling2.modeling",
    "models.kimi.kimi_k3_bridge": "models.kimi.kimi_k3.kimi_k3_bridge",
    "models.kimi.kimi_k3_config": "models.kimi.kimi_k3.kimi_k3_config",
    "models.kimi.modeling_kimi_k3": "models.kimi.kimi_k3.modeling",
    "models.logit_dtype": "models.common.logit_dtype",
    "models.minicpmo.modeling_minicpmo": "models.minicpmo.modeling",
    "models.minimax_m3": "models.minimax.minimax_m3",
    "models.minimax_m3.modeling_minimax_m3_vl": "models.minimax.minimax_m3.modeling",
    "models.muse_glimmer": "models.muse.muse_glimmer",
    "models.muse_glimmer.modeling_muse_glimmer": "models.muse.muse_glimmer.modeling",
    "models.muse_spark_open": "models.muse.muse_spark_open",
    "models.muse_spark_open.modeling_muse_spark_open": "models.muse.muse_spark_open.modeling",
    "models.nemotron_3": "models.nemotron.nemotron_3",
    "models.nemotron_3.modeling_super_vl": "models.nemotron.nemotron_3_5_super_vl.modeling.modeling_super_vl",
    "models.nemotron_3.processing_super_vl": "models.nemotron.nemotron_3_5_super_vl.modeling.processing_super_vl",
    "models.nemotron_3.super_vl_bridge": "models.nemotron.nemotron_3_5_super_vl.super_vl_bridge",
    "models.nemotron_3.super_vl_builder": "models.nemotron.nemotron_3_5_super_vl.super_vl_builder",
    "models.nemotron_3.super_vl_config": "models.nemotron.nemotron_3_5_super_vl.super_vl_config",
    "models.nemotron_3.super_vl_hf_pretrained": "models.nemotron.nemotron_3_5_super_vl.super_vl_hf_pretrained",
    "models.nemotron_omni": "models.nemotron.nemotron_omni",
    "models.nemotron_omni.modeling_nemotron_omni": "models.nemotron.nemotron_omni.modeling",
    "models.qwen_vl": "models.qwen.qwen_vl",
    "models.transformer_config": "models.common.transformer_config",
    "recipes": "models.llama.recipes",
    "recipes.common": "models.common.recipes.common",
    "recipes.llama": "models.llama.recipes.h100.llama",
    "recipes.utils": "models.common.recipes",
    "recipes.utils.optimizer_utils": "utils.recipe_utils",
}


def _canonical_name(name: str) -> str:
    """Translate the most specific matching legacy module or package prefix."""
    candidate = name
    while candidate:
        if candidate in _ALIASES:
            return _ALIASES[candidate] + name[len(candidate) :]
        candidate = candidate.rpartition(".")[0]
    return name


# A from-import uses the returned package's canonical __name__. Preserve legacy
# child names there too, including renamed modeling packages and the Super VL
# modules that moved out of the Nemotron 3 text package.
for _old, _new in tuple(_ALIASES.items()):
    _parent, _, _child = _old.rpartition(".")
    _canonical_parent = _canonical_name(_parent)
    if _canonical_parent != _parent:
        _child_alias = f"{_canonical_parent}.{_child}"
        if _child_alias != _new:
            _ALIASES[_child_alias] = _new


class _AliasLoader(Loader):
    """Return the canonical module without executing its source a second time."""

    def __init__(self, canonical: str) -> None:
        self.canonical = canonical

    def create_module(self, spec: ModuleSpec) -> None:
        """Let Python create a temporary module for the legacy import."""
        return None

    def exec_module(self, module: ModuleType) -> None:
        """Replace the temporary module without changing canonical metadata."""
        sys.modules[module.__name__] = import_module(self.canonical)


class _AliasFinder(MetaPathFinder):
    """Resolve only the legacy Bridge paths declared above."""

    def find_spec(
        self, fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        """Find the canonical module while retaining its package status."""
        if not fullname.startswith(_PREFIX):
            return None
        relative = fullname[len(_PREFIX) :]
        canonical = _canonical_name(relative)
        if canonical == relative:
            return None
        canonical = _PREFIX + canonical
        spec = find_spec(canonical)
        if spec is None:
            return None
        return ModuleSpec(
            fullname,
            _AliasLoader(canonical),
            is_package=spec.submodule_search_locations is not None,
        )


_FINDER = _AliasFinder()


def install_import_aliases() -> None:
    """Install lazy legacy imports once, ahead of filesystem module loading."""
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
