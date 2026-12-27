# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Lazy language-only checkpoint selection for xiaomi-mimo's flat HF config."""

import copy
import json

from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource, StateDict


class XiaomiMiMoTextStateSource(SafeTensorsStateSource):
    """Expose only language tensor keys from the checkpoint."""

    def _select_keys(self, key_map: dict[str, str]) -> dict[str, str]:
        selected = {
            key: value
            for key, value in key_map.items()
            if key.startswith(("model.embed_tokens.", "model.layers.", "model.norm.", "lm_head."))
        }
        if not selected:
            raise ValueError("xiaomi-mimo checkpoint contains no language-model weights.")
        return selected

    def load_tensors(self, keys_to_load):
        for key in keys_to_load:
            if key not in self.key_to_filename_map:
                raise KeyError(key)
        return super().load_tensors(keys_to_load)


def select_text_pretrained(hf_pretrained):
    """Project config and lazy state together while retaining source options."""
    selected = copy.copy(hf_pretrained)
    selected.config = copy.deepcopy(hf_pretrained.config)
    selected.config.vision_config = None
    selected.config.audio_config = None
    selected.config.num_nextn_predict_layers = 0
    selected._text_only = True
    kwargs = dict(hf_pretrained.init_kwargs)
    revision = getattr(selected.config, "_commit_hash", None) or kwargs.get("revision")
    if kwargs.get("subfolder"):
        raise ValueError(
            "xiaomi-mimo text-only import requires the model directory itself. "
            "Stage the subfolder locally and pass its path to from_hf_pretrained."
        )
    source = XiaomiMiMoTextStateSource(
        selected.model_name_or_path,
        revision=revision,
        hub_kwargs={
            key: value
            for key, value in kwargs.items()
            if key in ("cache_dir", "token", "local_files_only")
        },
    )
    if getattr(selected.config, "quantization_config", None):
        index = source.path / "model.safetensors.index.json"
        metadata = json.loads(index.read_text()).get("metadata", {}) if index.exists() else {}
        source_tp = metadata.get("tp_size")
        if not isinstance(source_tp, int) or source_tp < 1:
            raise ValueError("Quantized xiaomi-mimo import requires the index metadata.tp_size.")
        selected.config.xiaomi_mimo_checkpoint_tp_size = source_tp
    selected._state_dict_accessor = StateDict(source)
    return selected
