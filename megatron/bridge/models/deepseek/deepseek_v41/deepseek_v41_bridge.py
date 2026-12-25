# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Megatron Bridge for the text backbone of DeepSeek-V4.1 (``deepseek-ai/DeepSeek-V4.1-Flash``).

DeepSeek-V4.1 extends DeepSeek-V4 with

* **CSA2** attention: every layer attends to a sliding window; layers with a compression ratio
  also attend to the top-scoring positions of a compressed key/value sequence that a few *KV
  source* layers produce and the layers after them share. *Index source* layers select those
  positions with their own indexer, the others reuse the latest selection, and one index
  source bounds the later ones to its candidate blocks;
* **single-pass hyper connections**: each sublayer derives one set of stream-mixing
  coefficients and hands its collapse weights to the next sublayer, with no learned output
  contraction;
* **Engram**: a gated lookup of hashed n-grams, added to the residual streams before two blocks;
* learned MoE routing in every block (no hash-routed layers).

The model is built from Bridge-local layers on Megatron Core's ``HybridModel`` (see
``deepseek_v41.modeling``): each released block ``i`` is the attention layer
``decoder.layers.<2i>`` followed by the MoE layer ``decoder.layers.<2i + 1>``.

Checkpoint format: the release uses DeepSeek's own flat tensor names (``embed.weight``,
``layers.<i>.attn.wq_a.weight``, ``layers.<i>.ffn.experts.<e>.w1.weight``,
``layers.<i>.hc_attn_fn`` ...; see ``deepseek_v41.modeling.checkpoint_names``). Attention and
shared-expert weights and the Engram tables are FP8, routed experts are packed MXFP4, each with
a ``<name>.scale`` companion (see ``deepseek_v41.modeling.checkpoint_io``). Import dequantizes
all of them to BF16. Export quantizes them back in the source layout, unless an export dtype is
given.

Not built: the vision tower and aligner, the image routing bias (``ffn.gate.bias_vl``), and the
DSpark draft head (``mtp.*``). Export copies those tensors from the source checkpoint. Plain
exports fold the DSpark scales into their weights.

Engram tables: a layer's tables are one tensor of about 384M rows in the release and one
tensor per (n-gram order, hash head) in Megatron. Import reads each rank's rows straight from
the safetensors file in bounded chunks. Export collects every table, frozen or trainable, from
its expert-parallel group and joins a layer's tables in the host memory of the ranks that save
(about 200 GB per layer at the released size in BF16).

The Engram hash needs the tokenizer-derived compressed token map. The bridge takes a file named
``engram_token_map.pt`` from a local checkpoint directory, and otherwise builds the map from the
checkpoint's tokenizer and caches it (see :func:`resolve_engram_token_map`).
"""

import hashlib
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
from huggingface_hub.constants import HF_HOME
from torch import nn
from transformers import AutoTokenizer, PretrainedConfig

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import (
    _SUPPRESS_HF_PASSTHROUGH,
    ExportWeightDtype,
    HFSourcedWeightTuple,
    HFWeightTuple,
    MegatronModelBridge,
    WeightConversionTask,
)
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    GatedMLPMapping,
    HCAlphaMapping,
    MegatronParamMapping,
    ReplicatedMapping,
)
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.deepseek.deepseek_v41.deepseek_v41_config import (
    DeepSeekV41ModelConfig,
    DeepSeekV41TransformerConfig,
)
from megatron.bridge.models.deepseek.deepseek_v41.modeling import checkpoint_io
from megatron.bridge.models.deepseek.deepseek_v41.modeling import checkpoint_names as names
from megatron.bridge.models.deepseek.deepseek_v41.modeling import engram_hash, released_config
from megatron.bridge.models.deepseek.deepseek_v41.modeling.model import DeepSeekV41HybridModel

ENGRAM_TOKEN_MAP_FILENAME = "engram_token_map.pt"
"""Name under which a local checkpoint directory may carry the compressed token map."""

_ENGRAM_ROWS = "engram_rows"
"""Key of the ``hf_param`` dict that marks a row-streamed Engram table."""

# AutoConfig must know the model type before a checkpoint's config.json can be read.
released_config.register_deepseek_v41_config()


def write_engram_token_map(tokenizer: Any, path: str | os.PathLike) -> int:
    """Build the Engram compressed token map from a tokenizer and save it for the model.

    The bridge does this by itself for a checkpoint that ships its tokenizer (see
    :func:`resolve_engram_token_map`); call this to prepare the file ahead of time, for
    example for training from scratch.

    Args:
        tokenizer: The checkpoint's Hugging Face fast tokenizer.
        path: Destination ``.pt`` file; give it to the model config as
            ``engram_token_map_path``.

    Returns:
        The size of the compressed token ID space, which must equal the checkpoint's
        ``engram_compressed_vocab_size``.
    """
    token_map, compressed_vocab_size = engram_hash.build_compressed_token_map(tokenizer)
    _save_atomically(torch.tensor(token_map, dtype=torch.int64), Path(path))
    return compressed_vocab_size


def _save_atomically(tensor: torch.Tensor, path: Path) -> None:
    """Write through a temporary file, so ranks building the same map never read half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(tensor, temporary)
    os.replace(temporary, path)


def resolve_engram_token_map(
    source: str | os.PathLike | None, *, compressed_vocab_size: int | None = None
) -> str | None:
    """Locate the Engram token map of a checkpoint, building it from the tokenizer if needed.

    A file named ``engram_token_map.pt`` in a local checkpoint directory wins. Otherwise the
    map is derived from the checkpoint's tokenizer and cached under
    ``$MEGATRON_ENGRAM_CACHE_DIR`` (default: ``megatron_bridge`` in the Hugging Face home
    directory), in a file named after the map's content, so every rank resolves the same path.

    Args:
        source: Hugging Face model ID or local checkpoint directory.
        compressed_vocab_size: The checkpoint's ``engram_compressed_vocab_size``; a tokenizer
            whose map has another size is the wrong tokenizer.

    Returns:
        The path of the map, or ``None`` when the checkpoint has no tokenizer to derive it from.

    Raises:
        ValueError: If the tokenizer yields a map of another size than the checkpoint expects.
    """
    if not source:
        return None
    local = Path(str(source)) / ENGRAM_TOKEN_MAP_FILENAME
    if local.is_file():
        return str(local)
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(source))
    except (OSError, ValueError):
        return None
    token_map, size = engram_hash.build_compressed_token_map(tokenizer)
    if compressed_vocab_size is not None and size != compressed_vocab_size:
        raise ValueError(
            f"The tokenizer of {source} compresses to {size} token IDs, but the checkpoint's "
            f"Engram hashes expect {compressed_vocab_size}; it is not the checkpoint's tokenizer."
        )
    tensor = torch.tensor(token_map, dtype=torch.int64)
    digest = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()[:16]
    cache = os.getenv("MEGATRON_ENGRAM_CACHE_DIR") or os.path.join(HF_HOME, "megatron_bridge")
    path = Path(cache) / f"engram_token_map-{digest}.pt"
    if not path.is_file():
        _save_atomically(tensor, path)
    return str(path)


def _join_tables(tables: dict[int, torch.Tensor]) -> torch.Tensor:
    """Concatenate a layer's tables in table order, emptying ``tables``.

    A layer's tables are about 200 GB at the released size, so each one is released as soon
    as its rows are copied.
    """
    rows = sum(table.size(0) for table in tables.values())
    fused = tables[0].new_empty(rows, tables[0].size(1))
    offset = 0
    for index in range(len(tables)):
        table = tables.pop(index)
        fused[offset : offset + table.size(0)] = table
        offset += table.size(0)
    return fused


class _EngramTableMapping(MegatronParamMapping[checkpoint_io.EngramRowSource]):
    """One Megatron Engram table <-> its row range of the released layer-wide table.

    The tables of a layer share one released tensor. Import copies a rank's rows of a table out
    of it. Export collects each table from its expert-parallel group, frozen or not, and the
    mapping of the layer's last table to arrive returns the released tensor.

    Args:
        megatron_param: Name of the table's weight.
        hf_param: Released name of the layer-wide table.
        index: Position of the table among its layer's tables.
        layer_tables: Collected tables of the layer by position, shared by the layer's mappings.
        num_tables: Number of tables in the layer.
    """

    def __init__(
        self,
        megatron_param: str,
        hf_param: str,
        index: int,
        layer_tables: dict[int, torch.Tensor],
        num_tables: int,
    ) -> None:
        super().__init__(megatron_param, {_ENGRAM_ROWS: hf_param})
        # All tables of a layer name the same released tensor.
        self.allow_hf_name_mismatch = True
        self._index, self._layer_tables, self._num_tables = index, layer_tables, num_tables

    def resolve(self, captures: tuple[str, ...]) -> "_EngramTableMapping":
        """Return this mapping: its names hold no wildcard, and a copy would collect alone."""
        return self

    def hf_to_megatron(
        self, hf_weights: checkpoint_io.EngramRowSource, megatron_module: nn.Module
    ) -> None:
        """Copy this rank's rows of the table in place; nothing is left for the caller to copy."""
        hf_weights.copy_rows_into(
            megatron_module.weight, megatron_module.fused_row_offset + megatron_module.row_start
        )
        return None

    def megatron_to_hf(
        self, megatron_weights: torch.Tensor | None, megatron_module: nn.Module | None
    ) -> dict[str, torch.Tensor]:
        """Collect this table; return the layer's released tensor once all its tables are here.

        Every rank takes part in the collectives. A rank whose export the saver only drains
        keeps nothing. The other ranks hold the tables in host memory, whatever device the
        export asks for: a layer's tables do not fit on a GPU next to the model.
        """
        keep = not _SUPPRESS_HF_PASSTHROUGH.get()
        table = None
        if megatron_module is not None:
            # A rank of another pipeline stage may want the table when this rank does not.
            table = megatron_module.whole_table(keep=keep or self.pp_size > 1)
        table = self.broadcast_from_pp_rank(table, cache_key=self.megatron_param)
        if table is None or not keep:
            return {}
        self._layer_tables[self._index] = table.cpu()
        if len(self._layer_tables) < self._num_tables:
            return {}
        return {self.hf_param[_ENGRAM_ROWS]: _join_tables(self._layer_tables)}


class _FlattenedMapping(ReplicatedMapping):
    """A replicated tensor that Megatron stores flat and the release as ``[streams, hidden]``."""

    def hf_to_megatron(self, hf_weights: torch.Tensor, megatron_module: nn.Module) -> torch.Tensor:
        """Flatten the released tensor."""
        return super().hf_to_megatron(hf_weights.reshape(-1), megatron_module)

    def megatron_to_hf(
        self, megatron_weights: torch.Tensor | None, megatron_module: nn.Module | None
    ) -> dict[str, torch.Tensor]:
        """Restore the released ``[streams, hidden]`` shape.

        The rank that holds the tensor reshapes it, so that the ranks of other pipeline stages
        receive the released shape too.
        """
        if megatron_weights is not None and megatron_module is not None:
            megatron_weights = megatron_weights.reshape(megatron_module.n, -1)
        return super().megatron_to_hf(megatron_weights, megatron_module)


def _hyper_connection_mappings(megatron_prefix: str, hf_prefix: str) -> list:
    """``hc_<kind>_fn`` / ``_base`` / ``_scale`` <-> the hyper-connection module's parameters."""
    table = names.HYPER_CONNECTION_NAMES
    mappings: list = [
        ReplicatedMapping(f"{megatron_prefix}.{name}", f"{hf_prefix}_{table[name]}")
        for name in ("mapping_proj.weight", "bias")
    ]
    # One released 3-vector <-> three scalar parameters.
    return mappings + [
        HCAlphaMapping(f"{megatron_prefix}.{name}", f"{hf_prefix}_{table[name]}", index)
        for index, name in enumerate(("alpha_pre", "alpha_post", "alpha_res"))
    ]


def _attention_layer_mappings(
    layer_prefix: str, ck: str, *, compress_ratio: int, is_kv_source: bool, is_index_source: bool
) -> list:
    """Mappings of one attention layer; the CSA2 tensors follow the layer's role."""
    table = names.attention_names(compress_ratio, is_kv_source, is_index_source)
    mappings = [
        ReplicatedMapping(f"{layer_prefix}.inner_layer.{megatron_name}", f"{ck}.{hf_name}")
        for megatron_name, hf_name in table.items()
    ]
    return mappings + _hyper_connection_mappings(
        f"{layer_prefix}.hyper_connection", f"{ck}.hc_attn"
    )


def _moe_layer_mappings(layer_prefix: str, ck: str) -> list:
    """Mappings of one MoE layer, for grouped and for sequential routed experts."""
    inner = f"{layer_prefix}.inner_layer"
    gate, up, down = (names.MOE_EXPERT_PROJECTIONS[role] for role in ("gate", "up", "down"))
    mappings: list = [
        AutoMapping(f"{inner}.{megatron_name}", f"{ck}.{hf_name}")
        for megatron_name, hf_name in names.MOE_NAMES.items()
    ]
    for megatron_experts in (
        "experts.linear_fc{}.weight*",
        "experts.local_experts.*.linear_fc{}.weight",
    ):
        mappings += [
            GatedMLPMapping(
                megatron_param=f"{inner}.mlp.{megatron_experts.format(1)}",
                gate=f"{ck}.ffn.experts.*.{gate}.weight",
                up=f"{ck}.ffn.experts.*.{up}.weight",
            ),
            AutoMapping(
                f"{inner}.mlp.{megatron_experts.format(2)}", f"{ck}.ffn.experts.*.{down}.weight"
            ),
        ]
    mappings += [
        GatedMLPMapping(
            megatron_param=f"{inner}.mlp.shared_experts.linear_fc1.weight",
            gate=f"{ck}.ffn.shared_experts.{gate}.weight",
            up=f"{ck}.ffn.shared_experts.{up}.weight",
        ),
        AutoMapping(
            f"{inner}.mlp.shared_experts.linear_fc2.weight",
            f"{ck}.ffn.shared_experts.{down}.weight",
        ),
    ]
    return mappings + _hyper_connection_mappings(f"{layer_prefix}.hyper_connection", f"{ck}.hc_ffn")


def _engram_mappings(layer_prefix: str, ck: str, num_tables: int) -> list:
    """Mappings of one Engram: the per-head tables, the projection and the gate weights."""
    engram = f"{layer_prefix}.engram"
    layer_tables: dict[int, torch.Tensor] = {}
    mappings: list = [
        _EngramTableMapping(
            f"{engram}.embedding.tables.{table}.weight",
            f"{ck}.{names.ENGRAM_TABLE_NAME}",
            table,
            layer_tables,
            num_tables,
        )
        for table in range(num_tables)
    ]
    for megatron_name, hf_name in names.ENGRAM_NAMES.items():
        # The projection matches the release; the gate weights are stored flat in Megatron.
        mapping = ReplicatedMapping if megatron_name.endswith(".weight") else _FlattenedMapping
        mappings.append(mapping(f"{engram}.{megatron_name}", f"{ck}.engram.{hf_name}"))
    return mappings


@MegatronModelBridge.register_bridge(
    source=released_config.ARCHITECTURE,
    target=DeepSeekV41HybridModel,
    model_type=released_config.MODEL_TYPE,
)
class DeepSeekV41Bridge(MegatronModelBridge):
    """Bridge for the text backbone of DeepSeek-V4.1.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("deepseek-ai/DeepSeek-V4.1-Flash")
        >>> config = bridge.get_model_config()
    """

    MODEL_CONFIG_CLASS = DeepSeekV41ModelConfig
    HF_EXPORT_PRESERVES_MTP = True
    HF_EXPORT_QUANTIZATION_GLOB = "*.scale"
    # A plain export (explicit weight dtype) writes no scale companions.
    PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES = (".scale",)

    def text_only_pretrained(self, hf_pretrained: PreTrainedCausalLM) -> PreTrainedCausalLM:
        """The bridge builds the language model only, so the checkpoint needs no projection."""
        return hf_pretrained

    # ------------------------------------------------------------------ config
    def _text_config(self) -> Any:
        hf_config = getattr(self, "hf_config", None)
        if hf_config is None:
            hf_pretrained = self.hf_pretrained
            hf_config = hf_pretrained.config if hasattr(hf_pretrained, "config") else hf_pretrained
        return released_config.get_text_config(hf_config)

    def _engram_token_map(self, hf_config: Any, fields: dict) -> str | None:
        """Path of the checkpoint's token map: shipped with it, or built from its tokenizer."""
        source = getattr(hf_config, "name_or_path", None) or getattr(
            getattr(self, "hf_pretrained", None), "model_name_or_path", None
        )
        return resolve_engram_token_map(
            source, compressed_vocab_size=fields.get("engram_compressed_vocab_size")
        )

    def hf_config_to_model_config(self, hf_config: PretrainedConfig) -> DeepSeekV41ModelConfig:
        """Convert the released config into the Bridge-local model config."""
        text = released_config.get_text_config(hf_config)
        fields = released_config.transformer_fields(text)
        transformer = DeepSeekV41TransformerConfig(
            **fields,
            engram_token_map_path=(
                self._engram_token_map(hf_config, fields) if fields["engram_layers"] else None
            ),
        )
        return DeepSeekV41ModelConfig(
            transformer=transformer,
            vocab_size=int(released_config.get_field(text, "vocab_size")),
            seq_length=int(released_config.get_field(text, "max_position_embeddings")),
            position_embedding_type="none",
            share_embeddings_and_output_weights=False,
            should_pad_vocab=False,
        )

    @classmethod
    def megatron_to_hf_config(cls, provider: DeepSeekV41ModelConfig) -> dict:
        """Rebuild the language-model section of the released config from a model config."""
        return {
            "architectures": [released_config.ARCHITECTURE],
            "model_type": released_config.MODEL_TYPE,
            "dtype": "bfloat16",
            "text_config": released_config.released_text_config(provider),
        }

    # ------------------------------------------------------------------ mappings
    def mapping_registry(self) -> MegatronMappingRegistry:
        """Released tensors <-> the parameters of ``DeepSeekV41HybridModel``."""
        text = self._text_config()

        def get(name: str, default: Any = None) -> Any:
            return released_config.get_field(text, name, default)

        depth = int(get("num_hidden_layers"))
        ratios = [int(ratio) for ratio in get("compress_ratios")][:depth]
        kv_sources = {int(block) for block in get("kv_source_layer_ids") or []}
        index_sources = {int(block) for block in get("index_source_layer_ids") or []}

        mappings: list[MegatronParamMapping] = [
            # The output norm is a Bridge-local module; the embedding and head are Core's.
            (ReplicatedMapping if megatron_name.startswith("decoder.") else AutoMapping)(
                megatron_name, hf_name
            )
            for megatron_name, hf_name in names.GLOBAL_NAMES.items()
        ]
        for block in range(depth):
            ck = f"layers.{block}"
            mappings += _attention_layer_mappings(
                f"decoder.layers.{2 * block}",
                ck,
                compress_ratio=ratios[block],
                is_kv_source=block in kv_sources,
                is_index_source=block in index_sources,
            )
            mappings += _moe_layer_mappings(f"decoder.layers.{2 * block + 1}", ck)

        num_tables = (int(get("engram_max_ngram_size", 4)) - 1) * int(get("engram_n_heads", 8))
        for block in get("engram_layer_ids") or []:
            mappings += _engram_mappings(
                f"decoder.layers.{2 * int(block)}", f"layers.{int(block)}", num_tables
            )
        return MegatronMappingRegistry(*mappings)

    # ------------------------------------------------------------------ import
    def maybe_modify_loaded_hf_weight(
        self, hf_param: str | dict[str, str], hf_state_dict: Mapping[str, torch.Tensor]
    ) -> Any:
        """Load a task's tensors, dequantizing FP8 and packed FP4 weights to BF16.

        An Engram table is not loaded here: its mapping reads the rows it needs.
        """
        if isinstance(hf_param, dict):
            if _ENGRAM_ROWS in hf_param:
                return checkpoint_io.EngramRowSource(hf_state_dict, hf_param[_ENGRAM_ROWS])
            return {
                key: self.maybe_modify_loaded_hf_weight(name, hf_state_dict)
                for key, name in hf_param.items()
            }
        return checkpoint_io.dequantize_released_weight(hf_param, hf_state_dict)

    def _load_hf_weights(
        self, hf_param: str | dict[str, str], hf_state_dict: Mapping[str, torch.Tensor]
    ) -> Any:
        """Keep the generic FP8 inspection away from the lazily read Engram tables."""
        if isinstance(hf_param, dict) and _ENGRAM_ROWS in hf_param:
            return self.maybe_modify_loaded_hf_weight(hf_param, hf_state_dict)
        return super()._load_hf_weights(hf_param, hf_state_dict)

    # ------------------------------------------------------------------ export
    def maybe_modify_converted_hf_weight(
        self,
        task: WeightConversionTask,
        converted_weights_dict: dict[str, torch.Tensor],
        hf_state_dict: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Restore the source checkpoint's quantized weight/scale pairs.

        Only the default ``"source"`` export does: with ``"megatron"`` or an explicit dtype the
        weights stay as they are, and the generic export path casts them.
        """
        if task.skip_requantize:
            return converted_weights_dict
        result: dict[str, torch.Tensor] = {}
        for name, weight in converted_weights_dict.items():
            result.update(checkpoint_io.quantize_like_release(name, weight, hf_state_dict))
        return result

    @torch.no_grad()
    def stream_weights_megatron_to_hf(
        self,
        megatron_model: Any,
        hf_pretrained: PreTrainedCausalLM,
        cpu: bool = True,
        show_progress: bool = True,
        conversion_tasks: list[WeightConversionTask] | None = None,
        weight_dtype: ExportWeightDtype = "source",
        with_megatron_names: bool = False,
        current_pp_stage_only: bool = False,
    ) -> Iterable[HFWeightTuple | HFSourcedWeightTuple]:
        """Export the language model, then the tensors held only by the source."""
        yield from super().stream_weights_megatron_to_hf(
            megatron_model,
            hf_pretrained,
            cpu=cpu,
            show_progress=show_progress,
            conversion_tasks=conversion_tasks,
            weight_dtype=weight_dtype,
            with_megatron_names=with_megatron_names,
            current_pp_stage_only=current_pp_stage_only,
        )
        if not self._should_emit_hf_passthrough(
            megatron_model, current_pp_stage_only=current_pp_stage_only
        ):
            return
        state = getattr(hf_pretrained, "state", None)
        source = getattr(state, "source", None)
        if source is None:
            return
        # These tensors have no Megatron parameter as their source.
        sources = () if with_megatron_names else None
        for name in source.get_all_keys():
            if not names.is_source_only(name):
                continue
            if weight_dtype == "source":
                weight = state[name]
            elif name.endswith(".scale"):
                continue
            else:
                dtype = weight_dtype if isinstance(weight_dtype, torch.dtype) else torch.bfloat16
                weight = checkpoint_io.dequantize_released_weight(name, state, dtype=dtype)
            yield from HFWeightTuple(name, weight).iter_finalized(
                cpu=cpu, megatron_param_names=sources
            )


__all__ = [
    "ENGRAM_TOKEN_MAP_FILENAME",
    "DeepSeekV41Bridge",
    "resolve_engram_token_map",
    "write_engram_token_map",
]
