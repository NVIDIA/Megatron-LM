# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Checkpoint conversion for the published Amazon-FMR Ergo model family.

Dense projections use PyTorch layout. Shared experts and routers are transposed.
Routed BF16 experts use [expert, in, out] and MXFP4 experts use [expert, out,
packed in] with one E8M0 exponent per 32 input values.
"""

import json
import logging
import shutil
from collections.abc import Mapping
from contextlib import contextmanager
from copy import copy
from fnmatch import fnmatchcase
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge, MegatronWeightTuple
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    ConcatenatedQKVMapping,
    ReplicatedMapping,
)
from megatron.bridge.conversion.quantization_utils import dequantize_mxfp4_e2m1_packed
from megatron.bridge.conversion.utils import unwrap_model
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource
from megatron.bridge.models.ergo.ergo_config import ErgoConfig, ErgoModelConfig
from megatron.bridge.utils.common import extract_expert_number_from_param
from megatron.core.activations import squared_relu
from megatron.core.models.hybrid.hybrid_model import HybridModel

logger = logging.getLogger(__name__)


class ErgoPretrained(PreTrainedCausalLM):
    """The text-only Ergo release has a portable tokenizer and generation config."""

    ARTIFACTS = []
    OPTIONAL_ARTIFACTS = ["generation_config"]

    def save_artifacts(self, save_directory, original_source_path=None, additional_files=None):
        # Saving a floating-point export strips quantization metadata. Keep the
        # input wrapper usable for another MXFP4 import in the same process.
        source_config = self.config
        self._config = copy(source_config)
        try:
            super().save_artifacts(save_directory, original_source_path, additional_files)
        finally:
            self._config = source_config

        tokenizer = getattr(self, "_tokenizer", None)
        if tokenizer is not None and not self._copies_source_files("tokenizer", tokenizer):
            tokenizer.save_pretrained(save_directory)
            return
        if set(self.init_kwargs) - self.LOAD_ONLY_KWARGS:
            self.tokenizer.save_pretrained(save_directory)
            return

        # ErgoTokenizer does not ship in all supported training images. An untouched
        # tokenizer can be exported verbatim without constructing the HF runtime.
        source = original_source_path or self.model_name_or_path
        if source is None:
            return
        directory = Path(source)
        target = Path(save_directory)
        patterns = self.SOURCE_ARTIFACT_FILES["tokenizer"]
        if directory.is_dir():
            for pattern in patterns:
                for file in directory.glob(pattern):
                    if file.is_file():
                        output = target / file.relative_to(directory)
                        output.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(file, output)
        else:
            self._copy_custom_modeling_files(
                source, target, file_patterns=patterns, revision=self.init_kwargs.get("revision")
            )


class ErgoWeightShapeError(ValueError):
    """A source weight cannot supply the declared model shape."""


@contextmanager
def _tensor_slice(state: Mapping, key: str):
    """Keep the safetensors mapping open while extracting only requested rows."""
    source = getattr(state, "source", None)
    if isinstance(source, SafeTensorsStateSource):
        from safetensors import safe_open

        filename = source.key_to_filename_map[key]
        path = source.path / filename
        if not path.is_file() and not Path(source.model_name_or_path).is_dir():
            path = source._download_file(filename)
        with safe_open(path, framework="pt", device="cpu") as shard:
            yield shard.get_slice((source.key_prefix or "") + key)
    else:
        yield state[key]


def _shape(tensor):
    return tuple(tensor.shape if isinstance(tensor, torch.Tensor) else tensor.get_shape())


def _verify_shape(key, source, expected):
    actual = _shape(source)
    if actual != expected:
        raise ErgoWeightShapeError(f"{key} has shape {actual}, expected {expected}")


def _row_tiles(offset, count, width):
    """Keep temporary storage independent of expert count and context size."""
    step = max(1, 1_048_576 // width)
    for start in range(0, count, step):
        end = min(start + step, count)
        yield slice(start, end), slice(offset + start, offset + end)


def _copy_packed_expert(target, offset, shape, key, expert, num_experts, source, scale):
    rows, width = shape
    if width % 32:
        raise ErgoWeightShapeError(f"MXFP4 input width must be divisible by 32 for {key}")
    geometry = _shape(source)
    if geometry not in ((num_experts, rows, width // 2), (num_experts, rows, width // 32, 16)):
        raise ErgoWeightShapeError(f"Invalid MXFP4 packed geometry for {key}: {geometry}")
    _verify_shape(key + "_scale", scale, (num_experts, rows, width // 32))
    for local_rows, src_rows in _row_tiles(offset, target.size(0), width):
        codes = source[expert, src_rows].reshape(-1, width // 2)
        exponents = scale[expert, src_rows]
        if codes.element_size() != 1 or exponents.element_size() != 1:
            raise ValueError(f"Expected packed bytes and E8M0 scales for {key}")
        target[local_rows].copy_(dequantize_mxfp4_e2m1_packed(codes, exponents.view(torch.uint8)))


def _copy_qkv(target, offset, source, config):
    """Map contiguous raw Q, K, V heads to interleaved MCore query groups."""
    head_size = config.kv_channels
    q_size = config.num_attention_heads * head_size
    kv_size = config.num_query_groups * head_size
    group_q = q_size // config.num_query_groups
    group_width = group_q + 2 * head_size
    pos = offset
    limit = offset + target.size(0)
    while pos < limit:
        group, within_group = divmod(pos, group_width)
        if within_group < group_q:
            src = group * group_q + within_group
            count = group_q - within_group
        else:
            kv, within_head = divmod(within_group - group_q, head_size)
            src = q_size + kv * kv_size + group * head_size + within_head
            count = head_size - within_head
        count = min(count, limit - pos)
        target[pos - offset : pos - offset + count].copy_(source[src : src + count])
        pos += count


def copy_ergo_rows(target, offset, shape, hf_key, global_name, config, state):
    """Copy an uneven MFSDPv2 shard or ordinary parameter from the raw serving layout."""
    if target.device.type == "meta":
        raise ValueError("Load Ergo weights after MFSDPv2 wrapping when initializing on meta.")
    if tuple(target.shape[1:]) != tuple(shape[1:]) or offset + target.size(0) > shape[0]:
        raise ValueError(
            f"Invalid local shard of {global_name}: offset={offset}, shape={target.shape}"
        )

    expert = (
        extract_expert_number_from_param(global_name) if ".mlp.experts." in global_name else None
    )
    num_experts = config.num_moe_experts
    with _tensor_slice(state, hf_key) as source:
        if expert is not None and hf_key + "_scale" in state:
            with _tensor_slice(state, hf_key + "_scale") as scale:
                _copy_packed_expert(
                    target, offset, shape, hf_key, expert, num_experts, source, scale
                )
            return
        transposed = (expert is not None and len(shape) == 2) or hf_key.endswith(
            (".shared_up_proj", ".shared_down_proj", ".gate_kernel")
        )
        source_shape = tuple(reversed(shape)) if transposed else tuple(shape)
        if expert is not None:
            source_shape = (num_experts, *source_shape)
        _verify_shape(hf_key, source, source_shape)
        if hf_key.endswith(".attention.wqkv.weight"):
            _copy_qkv(target, offset, source, config)
            return

        width = shape[1] if len(shape) == 2 else 1
        for local_rows, src_rows in _row_tiles(offset, target.size(0), width):
            index = (slice(None), src_rows) if transposed else (src_rows,)
            if expert is not None:
                index = (expert, *index)
            tile = source[index]
            target[local_rows].copy_(tile.T if transposed else tile)


def validate_source_keys(tasks, keys, *, mxfp4):
    """Require every released model tensor, including each MXFP4 exponent tensor."""
    actual = set(keys)
    required = {task.mapping.hf_param for task in tasks}
    if mxfp4:
        required.update(
            key + "_scale"
            for key in tuple(required)
            if key.endswith((".feed_forward.up_proj", ".feed_forward.down_proj"))
        )
    missing = sorted(required - actual)
    unexpected = sorted(actual - required)
    if missing or unexpected:
        raise ValueError(
            f"Incomplete Ergo checkpoint mapping: missing={missing}, unexpected={unexpected}"
        )
    return len(required)


class _TransposedMapping(ReplicatedMapping):
    """The released router and shared linear weights use [input, output] order."""

    def local_hf_param_specs(self, global_param_name=None):
        # Direct native views cannot encode this transpose, including square matrices.
        return ()

    def megatron_to_hf(self, megatron_weights, megatron_module):
        weights = super().megatron_to_hf(megatron_weights, megatron_module)
        return {name: weight.T.contiguous() for name, weight in weights.items()}

    def hf_to_megatron(self, hf_weights, megatron_module):
        return super().hf_to_megatron(hf_weights.T, megatron_module)


class _ExpertMapping(ReplicatedMapping):
    """Gather one TP1 expert per rank, merging them into Ergo's leading expert axis."""

    is_grouped_export = True

    @property
    def group_key(self):
        return self.hf_param

    def megatron_to_hf(self, megatron_weights, megatron_module):
        # Transpose each projection before the EP gather. Norm vectors keep their shape.
        if megatron_weights is not None and megatron_weights.ndim == 2:
            megatron_weights = megatron_weights.T.contiguous()
        return super().megatron_to_hf(megatron_weights, megatron_module)

    def hf_to_megatron(self, hf_weights, megatron_module):
        expert = extract_expert_number_from_param(self.megatron_param)
        weight = hf_weights[expert]
        return super().hf_to_megatron(weight.T if weight.ndim == 2 else weight, megatron_module)

    def gather_from_ep_ranks(self, megatron_weights, megatron_module, hf_param_name):
        # All EP ranks contribute to a single HF tensor with a leading expert
        # axis. Allocate that batch once, avoiding repeated concatenation of
        # increasingly large projections as each rank is appended.
        if self.ep_size == 1:
            return {hf_param_name: megatron_weights}
        source = megatron_weights.contiguous()
        batch = source.new_empty((self.ep_size, *source.shape))
        torch.distributed.all_gather_into_tensor(
            batch.view(-1), source.view(-1), group=self.ep_group
        )
        return {hf_param_name: batch}


@MegatronModelBridge.register_bridge(
    source="ErgoForCausalLM", target=HybridModel, model_type="ergo"
)
class ErgoBridge(MegatronModelBridge):
    """Build a trainable Ergo and import the released raw MXFP4 or BF16 checkpoints."""

    MODEL_CONFIG_CLASS = ErgoModelConfig
    LOAD_AFTER_MFSDP_V2_WRAP = True
    DEQUANTIZED_SOURCE_KEY_SUFFIXES = (".up_proj_scale", ".down_proj_scale")

    def _accumulate_grouped_export(
        self,
        task,
        converted_weights_dict,
        model_config,
        grouped_buffers,
        hf_state_dict,
        grouped_sources=None,
    ):
        # An exported full-size projection is 16 GiB. Put each EP batch directly
        # in its final dtype and slot, instead of retaining all FP32 masters plus
        # a second full copy for torch.stack. Varying EP degrees use the same
        # rank-major partition of the raw tensor's leading expert axis.
        ep = task.mapping.ep_size
        count = model_config.num_moe_experts
        experts_per_rank = count // ep
        local = extract_expert_number_from_param(task.param_name) % experts_per_rank
        completed = {}
        for key, batch in self._cast_export_weight_dtype(
            converted_weights_dict, task.weight_dtype
        ).items():
            if ep == 1:
                batch = batch.unsqueeze(0)
            if key not in grouped_buffers:
                grouped_buffers[key] = (batch.new_empty((count, *batch.shape[1:])), set())
            output, received = grouped_buffers[key]
            if local in received:
                raise ValueError(f"Duplicate local expert {local} for {key}")
            output[local::experts_per_rank].copy_(batch)
            received.add(local)
            if grouped_sources is not None:
                grouped_sources.setdefault(key, []).append(task.param_name)
            if len(received) == experts_per_rank:
                completed[key] = output
                del grouped_buffers[key]
        return completed or None

    def hf_config_to_model_config_kwargs(self, hf_config: ErgoConfig):
        cfg = super().hf_config_to_model_config_kwargs(hf_config)
        num_layers = hf_config.num_hidden_layers
        every = hf_config.global_attention_every_n_layers
        if every < 1 or not (0 <= hf_config.num_dense_blocks <= num_layers):
            raise ValueError("Invalid Ergo attention frequency or dense block count.")
        if getattr(hf_config, "moe_latent_size", 0) or not getattr(
            hf_config, "moe_expert_output_rms_norm", True
        ):
            raise ValueError("Ergo requires non-latent experts with output RMSNorm.")
        if getattr(hf_config, "moe_routing_method", "sigmoid_topk") != "sigmoid_topk":
            raise ValueError("Ergo only supports sigmoid_topk routing.")
        if getattr(hf_config, "source_tp_size", 1) != 1:
            raise ValueError(
                "Only the published single-source-TP Ergo checkpoint layout is supported."
            )
        full = [int((i + 1) % every == 0) for i in range(num_layers)]
        pattern = "*-" * hf_config.num_dense_blocks + "*E" * (
            num_layers - hf_config.num_dense_blocks
        )
        window = getattr(hf_config, "local_attention_window", None) or hf_config.sliding_window
        rope_params = getattr(hf_config, "rope_parameters", None) or {}
        rope = rope_params.get("sliding_attention", rope_params) or {}
        cfg.update(
            num_layers=len(pattern),
            hybrid_layer_pattern=pattern,
            is_hybrid_model=True,
            normalization="RMSNorm",
            activation_func=squared_relu,
            gated_linear_unit=False,
            params_dtype=torch.bfloat16,
            bf16=True,
            fp16=False,
            logit_dtype=torch.float32,
            add_bias_linear=False,
            add_qkv_bias=False,
            qk_layernorm=True,
            share_embeddings_and_output_weights=False,
            position_embedding_type="rope",
            rotary_base=getattr(hf_config, "rope_theta", None) or rope.get("rope_theta", 1_000_000),
            rotary_interleaved=True,
            apply_rope_fusion=False,
            window_size=(window - 1, 0),
            window_attn_skip_freq=[
                flag for global_attention in full for flag in (1 - global_attention, 0)
            ],
            no_rope_freq=[flag for global_attention in full for flag in (global_attention, 0)],
            ergo_global_attention_scale=hf_config.global_attention_scale,
            ffn_hidden_size=hf_config.first_dense_intermediate_size,
            moe_layer_freq=[int(symbol == "E") for symbol in pattern],
            moe_shared_expert_intermediate_size=hf_config.shared_intermediate_size,
            moe_shared_expert_overlap=False,
            moe_grouped_gemm=True,
            moe_single_grouped_weight=False,
            expert_tensor_parallel_size=1,
            moe_router_score_function="sigmoid",
            moe_router_topk_scaling_factor=hf_config.moe_routed_scaling_factor,
            moe_router_enable_expert_bias=True,
            moe_router_bias_update_rate=0.0,
            moe_router_load_balancing_type="none",
            moe_router_dtype="fp32",
            moe_aux_loss_coeff=0.0,
            moe_token_dispatcher_type="alltoall",
            moe_apply_probs_on_input=False,
            fp32_residual_connection=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            bias_activation_fusion=False,
            bias_dropout_fusion=False,
            use_te_activation_func=False,
            should_pad_vocab=False,
        )
        return cfg

    @classmethod
    def megatron_to_hf_config(cls, config):
        """Serialize the raw checkpoint's periodic attention and prefix of dense MLPs."""
        hf = super().megatron_to_hf_config(config)
        pattern = config.hybrid_layer_pattern.replace("|", "")
        if (
            len(pattern) != config.num_layers
            or len(pattern) % 2
            or any(
                pattern[i] != "*" or pattern[i + 1] not in "-E" for i in range(0, len(pattern), 2)
            )
        ):
            raise ValueError("Ergo requires alternating attention and dense or MoE Hybrid layers.")
        blocks = len(pattern) // 2
        global_layers = [i + 1 for i, flag in enumerate(config.no_rope_freq[::2]) if flag]
        freq = global_layers[0] if global_layers else blocks + 1
        if global_layers != list(range(freq, blocks + 1, freq)):
            raise ValueError("The Ergo checkpoint format requires periodic global attention.")
        mlps = pattern[1::2]
        dense = mlps.count("-")
        if mlps != "-" * dense + "E" * (blocks - dense):
            raise ValueError("The Ergo checkpoint format requires a dense prefix followed by MoE.")
        hf.update(
            num_hidden_layers=blocks,
            first_dense_intermediate_size=config.ffn_hidden_size,
            num_dense_blocks=dense,
            intermediate_size=config.moe_ffn_hidden_size,
            moe_intermediate_size=config.moe_ffn_hidden_size,
            shared_intermediate_size=config.moe_shared_expert_intermediate_size,
            local_attention_window=config.window_size[0] + 1,
            global_attention_every_n_layers=freq,
            global_attention_scale=config.ergo_global_attention_scale,
            moe_routed_scaling_factor=config.moe_router_topk_scaling_factor,
            moe_expert_output_rms_norm=True,
            source_tp_size=1,
        )
        return hf

    @staticmethod
    def _cast_export_weight_dtype(weights, weight_dtype):
        if weight_dtype != "source":
            return MegatronModelBridge._cast_export_weight_dtype(weights, weight_dtype)

        # V2 exposes FP32 optimizer master weights. Preserve FP32 routing, embeddings,
        # gains and residuals, and restore each projected matrix's checkpoint dtype.
        def projection(key):
            return key == "output.weight" or key.endswith(
                (
                    ".wqkv.weight",
                    ".wo.weight",
                    ".down.weight",
                    ".up.weight",
                    ".up_proj",
                    ".down_proj",
                    ".shared_up_proj",
                    ".shared_down_proj",
                )
            )

        return {
            name: tensor.to(torch.bfloat16 if projection(name) else torch.float32)
            for name, tensor in weights.items()
        }

    def mapping_registry(self):
        """Map HF block i to Hybrid attention slot 2i and MLP slot 2i + 1."""
        if self.hf_config is None:
            raise ValueError(
                "Ergo conversion requires the source block count and dense-block prefix."
            )
        mappings = [
            AutoMapping("embedding.word_embeddings.weight", "tok_embeddings.weight"),
            ReplicatedMapping("decoder.final_norm.weight", "norm.weight"),
            AutoMapping("output_layer.weight", "output.weight"),
        ]
        for block in range(self.hf_config.num_hidden_layers):
            raw = f"layers.{block}."
            attention = f"decoder.layers.{2 * block}."
            mlp = f"decoder.layers.{2 * block + 1}."
            mappings.append(
                ConcatenatedQKVMapping(
                    attention + "self_attention.linear_qkv.weight", raw + "attention.wqkv.weight"
                )
            )
            for prefix, megatron, source in (
                (attention, "self_attention.linear_proj.weight", "attention.wo.weight"),
                (attention, "self_attention.q_layernorm.weight", "attention.q_norm.weight"),
                (attention, "self_attention.k_layernorm.weight", "attention.k_norm.weight"),
                (attention, "input_layernorm.weight", "attention_norm.weight"),
                (attention, "self_attn_bda.post_norm.weight", "post_attention_norm.weight"),
                (attention, "self_attn_bda.scale", "post_attention_residual.scale"),
                (mlp, "pre_mlp_layernorm.weight", "ffn_norm.weight"),
                (mlp, "mlp_bda.post_norm.weight", "post_ffn_norm.weight"),
                (mlp, "mlp_bda.scale", "post_ffn_residual.scale"),
            ):
                mappings.append(ReplicatedMapping(prefix + megatron, raw + source))

            ffn = raw + "feed_forward."
            if block < self.hf_config.num_dense_blocks:
                mappings.extend(
                    (
                        ReplicatedMapping(mlp + "mlp.linear_fc1.weight", ffn + "up.weight"),
                        ReplicatedMapping(mlp + "mlp.linear_fc2.weight", ffn + "down.weight"),
                    )
                )
                continue
            for mapping, megatron, source in (
                (ReplicatedMapping, "mlp.router.expert_bias", "router_bias"),
                (
                    ReplicatedMapping,
                    "mlp.shared_experts.post_norm.weight",
                    "shared_expert_output_norm.scale",
                ),
                (_TransposedMapping, "mlp.router.weight", "gate_kernel"),
                (_TransposedMapping, "mlp.shared_experts.linear_fc1.weight", "shared_up_proj"),
                (_TransposedMapping, "mlp.shared_experts.linear_fc2.weight", "shared_down_proj"),
                (_ExpertMapping, "mlp.experts.linear_fc1.weight*", "up_proj"),
                (_ExpertMapping, "mlp.experts.linear_fc2.weight*", "down_proj"),
                (
                    _ExpertMapping,
                    "mlp.experts.local_experts.*.post_norm.weight",
                    "expert_output_norm.scale",
                ),
            ):
                mappings.append(mapping(mlp + megatron, ffn + source))
        return MegatronMappingRegistry(*mappings)

    @staticmethod
    def get_hf_import_param_names(hf_param, available_hf_param_names=None):
        names = MegatronModelBridge.get_hf_import_param_names(hf_param, available_hf_param_names)
        if isinstance(hf_param, str) and hf_param.endswith(
            (".feed_forward.up_proj", ".feed_forward.down_proj")
        ):
            scale = hf_param + "_scale"
            if available_hf_param_names is not None and scale in available_hf_param_names:
                return tuple(dict.fromkeys((*names, scale)))
        return names

    def stream_weights_hf_to_megatron(
        self, hf_pretrained, megatron_model, conversion_tasks=None, *, hf_state_dict=None
    ):
        """Yield one converted projection or individual local expert at a time."""
        chunks = megatron_model if isinstance(megatron_model, list) else [megatron_model]
        models = unwrap_model(chunks)
        config = models[0].config
        if config.tensor_model_parallel_size != 1 or config.expert_tensor_parallel_size != 1:
            raise ValueError("Ergo import requires TP=1 and expert TP=1.")
        state = hf_pretrained.state if hf_state_dict is None else hf_state_dict
        tasks = (
            conversion_tasks
            if conversion_tasks is not None
            else self.build_conversion_tasks(hf_pretrained, models)
        )
        for task in tasks:
            if task.megatron_module is None:
                continue
            param = task.param_weight
            tensor = torch.empty(param.shape, dtype=param.dtype, device="cpu")
            copy_ergo_rows(
                tensor,
                0,
                tuple(param.shape),
                task.mapping.hf_param,
                task.global_param_name,
                config,
                state,
            )
            yield MegatronWeightTuple(
                task.param_name, tensor if param.is_meta else tensor.to(param.device), task.vp_stage
            )

    @torch.no_grad()
    def load_weights_hf_to_megatron(
        self, hf_pretrained, megatron_model, allowed_mismatched_params=None
    ):
        """Populate ordinary parameters or MFSDPv2's actual uneven main-weight rows."""
        chunks = megatron_model if isinstance(megatron_model, list) else [megatron_model]
        models = unwrap_model(chunks)
        cfg = models[0].config
        if cfg.tensor_model_parallel_size != 1 or cfg.expert_tensor_parallel_size != 1:
            raise ValueError("Ergo import requires TP=1 and expert TP=1.")
        quant = getattr(hf_pretrained.config, "quantization_config", None) or {}
        if hasattr(quant, "to_dict"):
            quant = quant.to_dict()
        if quant and quant.get("quant_method") != "mxfp4":
            raise ValueError(f"Unsupported Ergo quantization: {quant}.")
        tasks = self.build_conversion_tasks(hf_pretrained, models)
        # Tasks include all PP stages. Each EP rank maps a local expert from every
        # stacked source tensor, so the source-key union is identical across ranks.
        tensor_count = validate_source_keys(
            tasks, hf_pretrained.state.source.get_all_keys(), mxfp4=bool(quant)
        )
        logger.info("Verified all %d Ergo source tensor names before loading", tensor_count)
        is_v2 = []
        metadata = []
        for chunk in chunks:
            ddp = getattr(chunk, "ddp_config", None)
            sharded = bool(ddp and ddp.use_megatron_fsdp)
            if sharded:
                if ddp.megatron_fsdp_version != 2:
                    raise ValueError(
                        "Ergo sharded checkpoint import requires Megatron-FSDP version 2."
                    )
                from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.uneven_dtensor import (
                    chunk_metadata_by_fqn,
                )

                # The root FSDP unit may sit on Float16Module above GPT and own
                # parameters such as the final layer norm and embedding. Walk
                # from the outer wrapper, and use parameter identity to join its
                # prefixed FQNs to Bridge's unwrapped conversion tasks.
                chunk_metadata = chunk_metadata_by_fqn(chunk)
                metadata.append(
                    {
                        param: chunk_metadata[name]
                        for name, param in chunk.named_parameters()
                        if name in chunk_metadata
                    }
                )
            else:
                metadata.append({})
            is_v2.append(sharded)

        for task in tasks:
            if task.megatron_module is None:
                continue
            param = task.param_weight
            if isinstance(param, DTensor):
                meta = metadata[task.vp_stage][param]
                local = param.to_local()
                if tuple(local.shape) != tuple(meta.sizes):
                    raise ValueError(f"MFSDPv2 shard geometry mismatch at {task.global_param_name}")
                if not local.numel():
                    continue
                offset = meta.offsets[0]
            else:
                local = param
                offset = 0
            try:
                copy_ergo_rows(
                    local,
                    offset,
                    tuple(param.shape),
                    task.mapping.hf_param,
                    task.global_param_name,
                    cfg,
                    hf_pretrained.state,
                )
            except ErgoWeightShapeError:
                if not any(
                    fnmatchcase(name, pattern)
                    for pattern in (allowed_mismatched_params or ())
                    for name in (task.param_name, task.global_param_name)
                ):
                    raise
                logger.warning("Skipping shape mismatch for %s", task.global_param_name)
        for chunk, sharded in zip(chunks, is_v2):
            if sharded:
                # V2's load_state_dict refreshes the BF16 forward plane from FP32 masters.
                chunk.load_state_dict(chunk.state_dict())
        return chunks

    def postprocess_hf_export_artifacts(self, path: Path):
        """Describe the dequantized weights using the export config's floating dtype."""
        config = path / "config.json"
        with config.open() as stream:
            data = json.load(stream)
        data.pop("quantization_config", None)
        data["torch_dtype"] = data.get("dtype") or data.get("torch_dtype") or "bfloat16"
        config.write_text(json.dumps(data, indent=2) + "\n")
