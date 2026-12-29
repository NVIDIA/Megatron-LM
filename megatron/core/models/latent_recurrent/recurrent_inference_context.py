# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Static-batching inference context proxy for LatentRecurrentBlock.

The recurrent block calls the same layers K times. Each loop iteration needs its own
KV cache and Mamba/GDP conv+SSM state, but the layers address their cache slot by
``self.layer_number``. This proxy offsets every integer key of the parent context's
``key_value_memory_dict`` by ``base_offset + loop_idx * n_recurrent_layers`` so loop
iteration k writes to an isolated key range without any change to the layer code.

Only static batching (``StaticInferenceContext``) is supported. Dynamic batching keeps
its Mamba states in dense tensors indexed via ``layer_map`` and needs K x n_recurrent
state slots plus a loop-aware index; that is not implemented. Use
``--inference-use-legacy-static-engine`` for latent-recurrent models.
"""


class _OffsetDict:
    """Dict-like wrapper that adds a fixed offset to integer keys (others pass through)."""

    def __init__(self, backing_dict: dict, offset: int):
        self._dict = backing_dict
        self._offset = offset

    def _map_key(self, key):
        if isinstance(key, int):
            return key + self._offset
        if isinstance(key, tuple) and len(key) > 0 and isinstance(key[0], int):
            return (key[0] + self._offset,) + key[1:]
        return key

    def __contains__(self, key):
        return self._map_key(key) in self._dict

    def __getitem__(self, key):
        return self._dict[self._map_key(key)]

    def __setitem__(self, key, value):
        self._dict[self._map_key(key)] = value

    def __delitem__(self, key):
        del self._dict[self._map_key(key)]

    def keys(self):
        """Raw (already offset) keys of the backing dict."""
        return self._dict.keys()

    def __len__(self):
        return len(self._dict)


class StaticRecurrentInferenceContext:
    """Thin proxy around a StaticInferenceContext that offsets ``key_value_memory_dict`` keys.

    Layout of the shared key space (layer numbers are globally unique via pp_layer_offset):

        Input block:        parent context directly (no proxy)
        Recurrent loop k:   base_offset=0, shift = k * n_recurrent_layers
        Output block:       base_offset=(n_loops - 1) * n_recurrent_layers, shift past all loops

    All other attributes are forwarded to the parent context.
    """

    def __init__(
        self, parent_context, loop_idx: int, n_recurrent_layers: int, *, base_offset: int = 0
    ):
        offset = base_offset + loop_idx * n_recurrent_layers
        object.__setattr__(self, '_parent', parent_context)
        object.__setattr__(
            self, 'key_value_memory_dict', _OffsetDict(parent_context.key_value_memory_dict, offset)
        )

    def __getattr__(self, name):
        return getattr(self._parent, name)

    def __setattr__(self, name, value):
        if name == 'key_value_memory_dict':
            object.__setattr__(self, name, value)
        else:
            setattr(self._parent, name, value)
