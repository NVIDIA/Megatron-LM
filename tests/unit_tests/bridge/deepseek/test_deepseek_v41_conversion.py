# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Toy DeepSeek-V4.1 checkpoints in the released format, converted through the Bridge-local model.

The expected logits come from ``deepseek_v41_reference``, a port of DeepSeek's reference forward
pass, so these tests also cover Megatron Core's MoE layer under the DeepSeek-V4.1 settings.
"""

import contextlib
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from megatron.bridge.conversion.model_bridge import suppress_hf_passthrough
from megatron.bridge.models import AutoBridge
from megatron.bridge.models.deepseek.deepseek_v41.deepseek_v41_bridge import (
    ENGRAM_TOKEN_MAP_FILENAME,
    DeepSeekV41Bridge,
)
from megatron.bridge.models.deepseek.deepseek_v41.deepseek_v41_config import DeepSeekV41ModelConfig
from megatron.bridge.models.deepseek.deepseek_v41.modeling import (
    checkpoint_io,
    checkpoint_names,
    engram_hash,
    released_config,
)
from megatron.bridge.models.deepseek.deepseek_v41.modeling.layout import ContextParallelLink
from megatron.bridge.models.deepseek.deepseek_v41.modeling.model import DeepSeekV41HybridModel
from megatron.bridge.models.deepseek.deepseek_v41.modeling.sparse_attention import CSA2State
from megatron.core import parallel_state
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossAutoScaler
from tests.unit_tests.bridge.deepseek import deepseek_v41_reference as reference
from tests.unit_tests.bridge.deepseek.deepseek_v41_utils import uncalled_parameter_owners
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

VOCAB = 64
# Transformer Engine GEMMs in Megatron Core's MoE differ from PyTorch's FP32 results in the fourth
# digit per layer; a wiring mistake shows up in the first or second digit.
TOLERANCE = 1e-2
# Backward passes through every Transformer Engine GEMM a second time.
GRADIENT_TOLERANCE = 2e-2

# Six blocks that cover every CSA2 role: window only, Full with ratio 2, Reuse, Full with ratio 1
# that is also the candidate source, Reuse, and Reindex inside the candidates. Engram precedes
# blocks 1 and 3.
#
# The indexer keeps every visible position here (top-k and candidate capacity exceed the sequence).
# Megatron Core's MoE runs its GEMMs through Transformer Engine, whose FP32 results differ from
# PyTorch's in the fourth digit; a top-k cut would turn that noise into different selections. The
# selection itself is checked exactly, in FP32 without Megatron, in test_deepseek_v41_modules.py.
_TOY_TEXT_CONFIG = {
    "model_type": "deepseek_v41_text",
    "vocab_size": VOCAB,
    "hidden_size": 64,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "qk_rope_head_dim": 8,
    "q_lora_rank": 32,
    "o_lora_rank": 16,
    "o_groups": 2,
    "hidden_act": "silu",
    "swiglu_limit": 10.0,
    "rms_norm_eps": 1e-20,
    "initializer_range": 0.02,
    "tie_word_embeddings": False,
    "max_position_embeddings": 1024,
    "rope_theta": 10000,
    "rope_scaling": {
        "rope_type": "yarn",
        "factor": 4,
        "beta_fast": 32,
        "beta_slow": 1,
        "original_max_position_embeddings": 16,
    },
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "scoring_func": "sqrtsoftplus",
    "routed_scaling_factor": 1.5,
    "sliding_window": 4,
    "compress_ratios": [0, 2, 2, 1, 1, 1],
    "compress_rope_theta": 160000,
    "kv_source_layer_ids": [1, 3],
    "index_source_layer_ids": [1, 3, 5],
    "index_n_heads": 16,
    "index_head_dim": 32,
    "index_topk": 32,
    "candidate_source_layer_id": 3,
    "candidate_topk_blocks": 16,
    "candidate_block_size": 2,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "engram_layer_ids": [1, 3],
    "engram_max_ngram_size": 3,
    "engram_vocab_size": 50,
    "engram_n_heads": 2,
    "engram_head_dim": 32,
    "engram_pad_token_id": 2,
    "engram_compressed_vocab_size": 32,
    "num_nextn_predict_layers": 0,
}

# Tensors of the parts the text model does not build; export must return them untouched.
_SOURCE_ONLY_SHAPES = {
    "image_start": (64,),
    "image_newline": (64,),
    "vision.norm.weight": (16,),
    "aligner.w1.bias": (64,),
    "mtp.0.norm.weight": (64,),
    "mtp.0.attn.wq_a.weight": (32, 64),
    "mtp.0.ffn.experts.0.w1.weight": (32, 64),
    "layers.0.ffn.gate.bias_vl": (4,),
}

# Unquantized tensors that Megatron keeps in FP32 whatever the parameter dtype is.
_FP32_MARKERS = (".hc_attn_", ".hc_ffn_", ".attn.attn_sink", ".ffn.gate.bias")

# Weight tensors that the release stores quantized, by the suffix of their name.
_FP8_SUFFIXES = (
    "attn.wq_a.weight",
    "attn.wq_b.weight",
    "attn.wkv.weight",
    "attn.wo_a.weight",
    "attn.wo_b.weight",
    "attn.indexer.wq_b.weight",
    "engram.wkv.weight",
)


def _fields() -> SimpleNamespace:
    """The toy settings under Megatron's field names, as the reference reads them."""
    return SimpleNamespace(**released_config.transformer_fields(_TOY_TEXT_CONFIG))


def _token_map() -> torch.Tensor:
    return torch.arange(VOCAB) % _TOY_TEXT_CONFIG["engram_compressed_vocab_size"]


def _released_state() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    fields = _fields()
    state = reference.released_state(
        fields, VOCAB, reference.engram_constants(fields, _token_map())
    )
    for name, shape in _SOURCE_ONLY_SHAPES.items():
        state[name] = torch.randn(shape)
    # The selection bias picks the experts; the unbiased scores weigh them. Well-separated
    # biases keep that choice out of reach of the numerical noise (see the note at the top),
    # while a model that ignored the bias or folded it into the weights would still be far off.
    experts = fields.num_moe_experts
    decisive = torch.linspace(3.0, -3.0, experts)
    for block in range(reference.depth(fields)):
        state[f"layers.{block}.ffn.gate.bias"] = decisive.roll(block)
    return state


def _quantize(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Store the weights the release quantizes in its FP8 and packed FP4 layouts.

    The other text tensors take the dtype a BF16 Megatron model holds them in, so an export of
    that model can be compared with this state dtype for dtype.
    """
    e8m0 = torch.float8_e8m0fnu
    quantized = {}
    for name, tensor in state.items():
        rows, cols = tensor.shape if tensor.ndim == 2 else (0, 0)
        if ".experts." in name and name.startswith(("layers.", "mtp.")):
            scale_shape = (rows, cols // 32)  # Packed FP4: one scale per 32 columns of a row.
        elif checkpoint_names.is_engram_table(name):
            scale_shape = (rows, cols // 32)
        elif name.endswith(_FP8_SUFFIXES) or ".shared_experts." in name:
            scale_shape = (-(-rows // 32), -(-cols // 32))
        else:
            keeps_dtype = checkpoint_names.is_source_only(name) or any(
                marker in name for marker in _FP32_MARKERS
            )
            quantized[name] = tensor if keeps_dtype else tensor.bfloat16()
            continue
        template = {checkpoint_names.scale_name(name): torch.ones(scale_shape).to(e8m0)}
        quantized.update(checkpoint_io.quantize_like_release(name, tensor, template))
    return quantized


def _dequantized(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Every tensor of ``state`` in FP32, with the scale companions folded into their weights."""
    scales = {checkpoint_names.scale_name(name) for name in state} & set(state)
    return {
        name: checkpoint_io.dequantize_released_weight(name, state).float()
        for name in state
        if name not in scales
    }


def _toy_checkpoint(directory, *, quantized: bool = False):
    """Save a released-format toy checkpoint with its Engram token map and return the path."""
    checkpoint = directory / "checkpoint"
    checkpoint.mkdir(parents=True, exist_ok=True)
    table_sizes = engram_hash.engram_table_sizes(2, 3, 2, 50)
    text_config = dict(
        _TOY_TEXT_CONFIG, engram_num_embeddings=[sum(map(sum, layer)) for layer in table_sizes]
    )
    config = {
        "architectures": [released_config.ARCHITECTURE],
        "model_type": released_config.MODEL_TYPE,
        "text_config": text_config,
    }
    if quantized:
        config["quantization_config"] = {
            "quant_method": "fp8",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        }
    (checkpoint / "config.json").write_text(json.dumps(config))
    state = _released_state()
    save_file(_quantize(state) if quantized else state, checkpoint / "model.safetensors")
    torch.save(_token_map(), checkpoint / ENGRAM_TOKEN_MAP_FILENAME)
    return checkpoint


def _relative_max_diff(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (actual - expected).abs().max().item() / max(1.0, expected.abs().max().item())


def _cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        actual.flatten().float(), expected.flatten().float(), dim=0
    ).item()


def _bridge_for(text_config: dict) -> DeepSeekV41Bridge:
    bridge = DeepSeekV41Bridge()
    bridge.hf_config = SimpleNamespace(text_config=text_config)
    return bridge


class TestDeepSeekV41Config:
    """The released config becomes a valid model config; unsupported settings are rejected."""

    def _config(self) -> DeepSeekV41ModelConfig:
        config = _bridge_for(_TOY_TEXT_CONFIG).hf_config_to_model_config(
            SimpleNamespace(text_config=_TOY_TEXT_CONFIG)
        )
        config.engram_token_map_path = "engram_token_map.pt"
        return config

    def test_released_config_converts_and_validates(self):
        config = self._config()
        assert isinstance(config, DeepSeekV41ModelConfig)
        assert config.num_layers == 12 and config.vocab_size == VOCAB
        assert config.csa2_kv_source_layers == [2, 6]
        assert config.engram_layers == [2, 6]
        assert config.hybrid_layer_pattern is None
        config.validate()

    def test_selective_recompute_accepts_the_modules_of_the_layers(self):
        """Core ties ``mla_up_proj`` and ``mhc`` to modules this model does not build."""
        config = self._config()
        config.recompute_granularity = "selective"
        config.recompute_modules = ["mla_up_proj", "mhc"]
        config.finalize()
        assert sorted(config.recompute_modules) == ["mhc", "mla_up_proj"]
        config.recompute_modules = ["mhc", "core_attn"]
        with pytest.raises(NotImplementedError, match="core_attn"):
            config.validate()

    def test_scheduler_packed_documents_are_accepted_on_contiguous_slices(self):
        """Core allows a packing scheduler over contiguous attention slices for its own
        ``dsv4_hybrid`` attention only; these layers attend over contiguous slices themselves."""
        config = self._config()
        config.context_parallel_size = 2
        config.linear_cp_layout = config.attention_cp_layout = "contiguous"
        config.sequence_packing_scheduler = "dp_balanced"
        config.max_seqlen_per_dp_cp_rank = 32
        config.finalize()
        assert config.experimental_attention_variant != "dsv4_hybrid"
        config.attention_cp_layout = "zigzag"
        with pytest.raises(ValueError, match="contiguous"):
            config.validate()

    @pytest.mark.parametrize(
        ("field", "value", "error"),
        [
            ("tensor_model_parallel_size", 2, NotImplementedError),
            ("pipeline_model_parallel_size", 8, ValueError),
            # Context parallelism needs the contiguous layouts; the default is zigzag.
            ("context_parallel_size", 2, ValueError),
            ("recompute_granularity", "selective", NotImplementedError),
            ("enable_mhc_connections", True, ValueError),
            ("dsa_kernel_backend", "tilelang", ValueError),
            ("csa2_kv_source_layers", [2, 8], ValueError),
            ("csa2_index_source_layers", [6, 10], ValueError),
            ("csa2_candidate_source_layer", 4, ValueError),
            ("csa2_candidate_topk_blocks", 1, ValueError),
            ("csa_compress_ratios", [0, 0, 2, 0, 1, 0, 1, 0, 1, 0, 1, 0], ValueError),
            ("engram_layers", [3], ValueError),
            ("engram_token_map_path", None, ValueError),
        ],
    )
    def test_unsupported_settings_are_rejected(self, field, value, error):
        config = self._config()
        setattr(config, field, value)
        with pytest.raises(error):
            config.validate()

    def test_exported_config_restores_the_released_fields(self):
        exported = DeepSeekV41Bridge.megatron_to_hf_config(self._config())
        assert exported["model_type"] == "deepseek_v41"
        text = exported["text_config"]
        assert text.pop("max_position_embeddings") == 1024
        assert text == {name: _TOY_TEXT_CONFIG.get(name, text[name]) for name in text}
        assert text["engram_num_embeddings"] == [
            sum(map(sum, layer)) for layer in engram_hash.engram_table_sizes(2, 3, 2, 50)
        ]


class TestDeepSeekV41CheckpointCoverage:
    """Every text tensor of a released-format checkpoint maps to a Megatron parameter."""

    def test_every_text_tensor_has_a_mapping(self):
        registry = _bridge_for(_TOY_TEXT_CONFIG).mapping_registry()
        state = _released_state()
        unmapped = [
            name
            for name in state
            if not checkpoint_names.is_source_only(name)
            and not checkpoint_names.is_engram_table(name)
            and registry.hf_to_megatron_lookup(name) is None
        ]
        assert unmapped == []
        assert set(state) - set(_SOURCE_ONLY_SHAPES) == checkpoint_names.released_text_weight_names(
            _TOY_TEXT_CONFIG
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds Megatron models on GPU.")
class TestDeepSeekV41ToyConversion:
    """Reference parity, gradients and export of random toy DeepSeek-V4.1 checkpoints."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @staticmethod
    def _import(directory, **settings):
        """Import the toy checkpoint into an FP32 model built with the given config settings."""
        bridge = AutoBridge.from_hf_pretrained(directory / "checkpoint")
        config = bridge.get_model_config()
        config.params_dtype = torch.float32
        config.bf16 = config.fp16 = False
        config.pipeline_dtype = config.autocast_dtype = torch.float32
        config.gradient_accumulation_fusion = False
        for name, value in settings.items():
            setattr(config, name, value)
        models = bridge.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)
        return bridge, models

    @staticmethod
    def _reference_logits(source: dict, input_ids: torch.Tensor) -> torch.Tensor:
        fields = _fields()
        constants = reference.engram_constants(fields, _token_map().to(input_ids.device))
        hidden = reference.forward(source, fields, constants, input_ids)
        return hidden @ source["head.weight"].float().T

    @pytest.mark.parametrize("quantized", [False, True], ids=["fp32", "fp8-fp4"])
    def test_logits_and_gradients_match_the_reference(
        self, tmp_path_dist_ckpt, monkeypatch, quantized
    ):
        with TempNamedDir(
            tmp_path_dist_ckpt / f"deepseek_v41_parity_{int(quantized)}"
        ) as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory, quantized=quantized)
            torch.distributed.barrier()
            source = load_file(directory / "checkpoint" / "model.safetensors")
            _, models = self._import(directory)
        source = {name: tensor.cuda() for name, tensor in _dequantized(source).items()}
        model = models[0].eval()
        assert isinstance(model, DeepSeekV41HybridModel)
        # Keep PyTorch's own matmuls in full FP32 on both sides of the comparison.
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)

        torch.manual_seed(7)
        batch, seq = 2, 21
        input_ids = torch.randint(0, VOCAB, (batch, seq), device="cuda")
        position_ids = torch.arange(seq, device="cuda").unsqueeze(0).expand(batch, -1)
        with torch.no_grad():
            expected = self._reference_logits(source, input_ids)
            logits = model(input_ids, position_ids, None, runtime_gather_output=True).float()
        assert _relative_max_diff(logits, expected) < TOLERANCE

        # Two packed documents: attention, compression groups and n-grams restart at the boundary.
        lengths = [seq, seq - 8]
        packed = torch.cat([input_ids[0], input_ids[1, : lengths[1]]]).unsqueeze(0)
        cu_seqlens = torch.tensor([0, lengths[0], sum(lengths)], device="cuda", dtype=torch.int32)
        packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            max_seqlen_q=max(lengths),
            max_seqlen_kv=max(lengths),
        )
        packed_positions = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0).cuda()
        with torch.no_grad():
            packed_logits = model(
                packed,
                packed_positions,
                None,
                packed_seq_params=packed_seq_params,
                runtime_gather_output=True,
            ).float()[0]
            second = self._reference_logits(source, input_ids[1:, : lengths[1]])[0]
        assert _relative_max_diff(packed_logits, torch.cat([expected[0], second])) < TOLERANCE

        model.train()
        targets = torch.roll(input_ids, -1, dims=1).reshape(-1)
        loss = torch.nn.functional.cross_entropy(
            model(input_ids, position_ids, None, runtime_gather_output=True)
            .float()
            .reshape(-1, VOCAB),
            targets,
        )
        embedding = source["embed.weight"].clone().requires_grad_(True)
        reference_loss = torch.nn.functional.cross_entropy(
            self._reference_logits(dict(source, **{"embed.weight": embedding}), input_ids).reshape(
                -1, VOCAB
            ),
            targets,
        )
        loss.backward()
        reference_loss.backward()
        assert abs(loss.item() - reference_loss.item()) < TOLERANCE
        gradient = model.embedding.word_embeddings.weight.grad.float()
        assert _relative_max_diff(gradient, embedding.grad) < GRADIENT_TOLERANCE
        # The indexer selects without gradients, so its parameters are frozen.
        for name, parameter in model.named_parameters():
            assert parameter.requires_grad != (".indexer." in name), name

    @pytest.mark.parametrize(
        ("ep_size", "frozen"), [(2, False), (4, True)], ids=["ep2-trainable", "ep4-frozen"]
    )
    def test_expert_parallel_ranks_match_the_reference_and_export(
        self, tmp_path_dist_ckpt, monkeypatch, ep_size, frozen
    ):
        """Experts and Engram tables are sharded over the expert-parallel group."""
        world_size, rank = torch.distributed.get_world_size(), torch.distributed.get_rank()
        if world_size % ep_size:
            pytest.skip(f"needs a world size that is a multiple of {ep_size}, got {world_size}")
        Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=ep_size)
        model_parallel_cuda_manual_seed(123)
        with TempNamedDir(tmp_path_dist_ckpt / f"deepseek_v41_ep{ep_size}") as directory:
            if rank == 0:
                _toy_checkpoint(directory)
            torch.distributed.barrier()
            source = load_file(directory / "checkpoint" / "model.safetensors")
            bridge = AutoBridge.from_hf_pretrained(directory / "checkpoint")
            config = bridge.get_model_config()
            config.params_dtype = torch.float32
            config.bf16 = config.fp16 = False
            config.pipeline_dtype = config.autocast_dtype = torch.float32
            config.gradient_accumulation_fusion = False
            config.expert_model_parallel_size = ep_size
            config.engram_freeze_tables = frozen
            models = bridge.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
        model = models[0]
        engrams = {
            index // 2: layer.engram
            for index, layer in enumerate(model.decoder.layers)
            if getattr(layer, "engram", None) is not None
        }
        tables = [table for engram in engrams.values() for table in engram.embedding.tables]
        # Every rank holds only its share of each table.
        assert all(table.weight.size(0) < table.global_num_embeddings for table in tables)
        assert all(table.weight.requires_grad != frozen for table in tables)

        if rank == 0:
            # Sharded experts and tables are collected from the group and export whole.
            assert set(exported) == set(source)
            for name, tensor in exported.items():
                torch.testing.assert_close(tensor, source[name], rtol=0, atol=0, msg=name)

        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
        cuda_source = {name: tensor.cuda() for name, tensor in source.items()}
        batch, seq = 2, 21
        position_ids = torch.arange(seq, device="cuda").unsqueeze(0).expand(batch, -1)

        def tokens_of(member: int) -> torch.Tensor:
            # Ranks see different tokens, so each requests different table rows from its peers.
            generator = torch.Generator().manual_seed(7 + member)
            return torch.randint(0, VOCAB, (batch, seq), generator=generator).cuda()

        input_ids = tokens_of(rank)
        model.eval()
        with torch.no_grad():
            expected = self._reference_logits(cuda_source, input_ids)
            logits = model(input_ids, position_ids, None, runtime_gather_output=True).float()
        assert _relative_max_diff(logits, expected) < TOLERANCE
        if frozen:
            return

        # A table shard collects the gradients of every member of its expert-parallel group.
        model.train()
        logits = model(input_ids, position_ids, None, runtime_gather_output=True).float()
        logits.square().mean().backward()
        fused = {
            block: cuda_source[f"layers.{block}.engram.embed.weight"].clone().requires_grad_(True)
            for block in engrams
        }
        group_start = rank - rank % ep_size
        for member in range(group_start, group_start + ep_size):
            overrides = {f"layers.{b}.engram.embed.weight": t for b, t in fused.items()}
            reference_logits = self._reference_logits(
                dict(cuda_source, **overrides), tokens_of(member)
            )
            reference_logits.square().mean().backward()
        for block, engram in engrams.items():
            for table in engram.embedding.tables:
                first = table.fused_row_offset + table.row_start
                expected_grad = fused[block].grad[first : first + table.weight.size(0)]
                assert (
                    _relative_max_diff(table.weight.grad.float(), expected_grad)
                    < GRADIENT_TOLERANCE
                )

    @pytest.mark.parametrize("method", ["uniform", "block"])
    def test_full_recompute_reproduces_the_gradients(self, tmp_path_dist_ckpt, method):
        """Replaying the layers from the saved state gives the gradients of a plain backward."""
        with TempNamedDir(tmp_path_dist_ckpt / f"deepseek_v41_recompute_{method}") as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory)
            torch.distributed.barrier()
            _, models = self._import(directory)
        model = models[0].train()
        torch.manual_seed(7)
        batch, seq = 2, 21
        input_ids = torch.randint(0, VOCAB, (batch, seq), device="cuda")
        position_ids = torch.arange(seq, device="cuda").unsqueeze(0).expand(batch, -1)

        def gradients() -> dict[str, torch.Tensor]:
            model.zero_grad(set_to_none=True)
            logits = model(input_ids, position_ids, None, runtime_gather_output=True)
            logits.float().square().mean().backward()
            return {
                name: parameter.grad.clone()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            }

        plain = gradients()
        config = model.decoder.config
        config.recompute_granularity, config.recompute_method = "full", method
        # Three layers per region: a region boundary falls inside a block, between a block's
        # attention and its MoE, and between blocks.
        config.recompute_num_layers = 3
        try:
            recomputed = gradients()
        finally:
            config.recompute_granularity = config.recompute_method = None
            config.recompute_num_layers = None
        assert set(recomputed) == set(plain) and len(plain) > 50
        for name, gradient in plain.items():
            # The replay repeats the same operations, up to Transformer Engine's GEMM noise.
            assert _relative_max_diff(recomputed[name].float(), gradient.float()) < 1e-3, name

    @pytest.mark.parametrize(
        ("modules", "block_layers"),
        [(["mla_up_proj"], None), (["mhc"], None), (["mla_up_proj", "mhc"], 3)],
        ids=["up-proj", "mhc", "both-blocks-of-3"],
    )
    def test_selective_recompute_reproduces_the_gradients(
        self, tmp_path_dist_ckpt, monkeypatch, modules, block_layers
    ):
        """Releasing the query and the streams inside a block changes no gradient.

        Blocks of three layers end inside a released block, between its attention and its
        MoE; the indexer loss adds a second gradient path through the released tensors.
        """
        monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", None)
        name = f"deepseek_v41_selective_{len(modules)}{block_layers}"
        with TempNamedDir(tmp_path_dist_ckpt / name) as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory)
            torch.distributed.barrier()
            bridge = AutoBridge.from_hf_pretrained(directory / "checkpoint")
            gradients = []
            for selective in (False, True):
                config = bridge.get_model_config()
                config.params_dtype = torch.float32
                config.bf16 = config.fp16 = False
                config.pipeline_dtype = config.autocast_dtype = torch.float32
                config.gradient_accumulation_fusion = False
                config.dsa_indexer_loss_coeff = 0.5
                if selective:
                    config.recompute_granularity = "selective"
                    config.recompute_modules = list(modules)
                    config.mhc_recompute_layer_num = block_layers
                model = bridge.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)[
                    0
                ].train()
                torch.manual_seed(7)
                input_ids = torch.randint(0, VOCAB, (2, 21), device="cuda")
                position_ids = torch.arange(21, device="cuda").unsqueeze(0).expand(2, -1)
                logits = model(input_ids, position_ids, None, runtime_gather_output=True)
                logits.float().square().mean().backward()
                gradients.append(
                    {
                        name: parameter.grad
                        for name, parameter in model.named_parameters()
                        if parameter.grad is not None
                    }
                )
        plain, recomputed = gradients
        assert set(recomputed) == set(plain) and len(plain) > 50
        for name, gradient in plain.items():
            # The recomputation repeats the same operations, up to Transformer Engine's GEMM noise.
            assert _relative_max_diff(recomputed[name].float(), gradient.float()) < 1e-3, name

    @staticmethod
    def _toy_model(bridge, quantized: bool, recompute: str | None = None, fp8_param: bool = False):
        config = bridge.get_model_config()
        config.gradient_accumulation_fusion = False
        config.dsa_indexer_loss_coeff = 0.5
        if quantized:
            config.fp8, config.fp8_recipe = "e4m3", "mxfp8"
            config.moe_router_padding_for_quantization = True
            config.fp8_param = fp8_param
        if recompute == "full":
            config.recompute_granularity, config.recompute_method = "full", "uniform"
            config.recompute_num_layers = 3
        elif recompute == "selective":
            config.recompute_granularity = "selective"
            config.recompute_modules = ["mla_up_proj", "mhc"]
        return bridge.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)[
            0
        ].train()

    @staticmethod
    def _step(model) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits and all gradients of one step on 64 tokens, the block Transformer Engine's
        FP8 GEMMs take."""
        model.zero_grad(set_to_none=True)
        torch.manual_seed(7)
        input_ids = torch.randint(0, VOCAB, (2, 32), device="cuda")
        position_ids = torch.arange(32, device="cuda").unsqueeze(0).expand(2, -1)
        logits = model(input_ids, position_ids, None, runtime_gather_output=True)
        logits.float().square().mean().backward()
        gradients = [p.grad.float().flatten() for p in model.parameters() if p.grad is not None]
        assert len(gradients) > 50
        return logits.detach().float(), torch.cat(gradients)

    def test_every_parameter_is_read_in_its_owners_forward(self, tmp_path_dist_ckpt):
        """The data-parallel wrapper syncs a parameter in its owner's forward pre-hook."""
        with TempNamedDir(tmp_path_dist_ckpt / "deepseek_v41_owners") as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory)
            torch.distributed.barrier()
            bridge = AutoBridge.from_hf_pretrained(directory / "checkpoint")
            model = self._toy_model(bridge, quantized=False)
        assert uncalled_parameter_owners(model, lambda: self._step(model)) == []

    @pytest.mark.launch_on_gb200
    @pytest.mark.parametrize("fp8_param", [False, True], ids=["bf16-weights", "fp8-weights"])
    def test_mxfp8_quantizes_the_attention_projections(
        self, tmp_path_dist_ckpt, monkeypatch, fp8_param
    ):
        """MXFP8 runs the model near its BF16 results, and one attention layer much nearer.

        Over the whole toy model the quantization noise also flips expert routes, so only the
        direction of the logits is compared. A Full attention layer on its own has nothing
        discrete to flip here (it selects every compressed position). With ``fp8_param`` the
        imported weights are quantized once, into MXFP8 parameters.
        """
        if torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("MXFP8 needs a Blackwell GPU")
        monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", None)
        name = f"deepseek_v41_mxfp8_{int(fp8_param)}"
        with TempNamedDir(tmp_path_dist_ckpt / name) as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory)
            torch.distributed.barrier()
            bridge = AutoBridge.from_hf_pretrained(directory / "checkpoint")
            plain = self._toy_model(bridge, False)
            quantized = self._toy_model(bridge, True, fp8_param=fp8_param)
        expected, _ = self._step(plain)
        logits, gradients = self._step(quantized)
        assert torch.isfinite(logits).all() and torch.isfinite(gradients).all()
        assert not torch.equal(logits, expected)
        assert _cosine(logits, expected) > 0.8

        results = []
        x = torch.randn(2, 32, 64, generator=torch.Generator().manual_seed(3)).cuda().bfloat16()
        seed = torch.randn(2, 32, 64, generator=torch.Generator().manual_seed(4)).cuda()
        for model in (plain, quantized):
            layer = model.decoder.layers[2]
            assert layer.role.is_kv_source and layer.role.is_index_source
            model.zero_grad(set_to_none=True)
            with get_fp8_context(layer.config, layer.layer_number - 1):
                output = layer.inner_layer(x, CSA2State())
            (output.float() * seed).sum().backward()
            gradient = torch.cat(
                [
                    p.grad.float().flatten()
                    for p in layer.inner_layer.parameters()
                    if p.grad is not None
                ]
            )
            results.append((output.detach().float(), gradient))
        (expected, expected_gradient), (output, gradient) = results
        # E4M3 keeps three mantissa bits: a few percent of noise, and no more.
        assert not torch.equal(output, expected)
        assert _cosine(output, expected) > 0.98
        assert _cosine(gradient, expected_gradient) > 0.98

    @pytest.mark.launch_on_gb200
    @pytest.mark.parametrize("recompute", ["full", "selective"])
    def test_mxfp8_recompute_reproduces_the_gradients(
        self, tmp_path_dist_ckpt, monkeypatch, recompute
    ):
        """Recomputation under MXFP8 quantizes the same values again."""
        if torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("MXFP8 needs a Blackwell GPU")
        monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", None)
        with TempNamedDir(tmp_path_dist_ckpt / f"deepseek_v41_mxfp8_{recompute}") as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory)
            torch.distributed.barrier()
            bridge = AutoBridge.from_hf_pretrained(directory / "checkpoint")
            expected, expected_gradients = self._step(self._toy_model(bridge, True))
            logits, gradients = self._step(self._toy_model(bridge, True, recompute))
        assert torch.equal(logits, expected)
        error = (gradients - expected_gradients).norm() / expected_gradients.norm()
        # Selective recomputation adds the same gradients up in another order.
        assert error < 1e-2

    @pytest.mark.parametrize("recompute", [False, True], ids=["plain", "recompute"])
    @pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
    def test_indexer_loss_trains_the_indexer_through_the_stack(
        self, tmp_path_dist_ckpt, monkeypatch, recompute, sparse
    ):
        """The supervision loss rides on the activations and reaches only the indexers."""
        # Core keeps the loss scale on the class; without a schedule it defaults to one.
        monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", None)
        name = f"deepseek_v41_indexer_{int(recompute)}{int(sparse)}"
        with TempNamedDir(tmp_path_dist_ckpt / name) as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory)
            torch.distributed.barrier()
            bridge = AutoBridge.from_hf_pretrained(directory / "checkpoint")
            gradients = []
            for coefficient in (0.0, 0.5):
                config = bridge.get_model_config()
                config.params_dtype = torch.float32
                config.bf16 = config.fp16 = False
                config.pipeline_dtype = config.autocast_dtype = torch.float32
                config.gradient_accumulation_fusion = False
                config.dsa_indexer_loss_coeff = coefficient
                config.dsa_indexer_use_sparse_loss = sparse
                if recompute:
                    config.recompute_granularity, config.recompute_method = "full", "uniform"
                    config.recompute_num_layers = 3
                model = bridge.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)[
                    0
                ].train()
                torch.manual_seed(7)
                input_ids = torch.randint(0, VOCAB, (2, 21), device="cuda")
                position_ids = torch.arange(21, device="cuda").unsqueeze(0).expand(2, -1)
                logits = model(input_ids, position_ids, None, runtime_gather_output=True)
                logits.float().square().mean().backward()
                gradients.append(
                    {name: parameter.grad for name, parameter in model.named_parameters()}
                )
        frozen, trained = gradients
        indexer = [name for name in trained if ".indexer." in name]
        assert len(indexer) == 10  # two Full layers (four tensors each) and one Reindex layer (two)
        for name in indexer:
            assert frozen[name] is None
            assert torch.isfinite(trained[name]).all() and bool(trained[name].abs().sum() > 0)
        for name, gradient in frozen.items():
            if name not in indexer:
                assert _relative_max_diff(trained[name].float(), gradient.float()) < 1e-3, name

    @pytest.mark.parametrize(
        ("pp_size", "vpp_size", "cp_size"),
        [(2, None, 1), (2, 2, 1), (2, None, 2)],
        ids=["pp2", "pp2-vpp2", "pp2-cp2"],
    )
    def test_pipeline_stages_match_the_reference(
        self, tmp_path_dist_ckpt, monkeypatch, pp_size, vpp_size, cp_size
    ):
        """The state crosses real pipeline stages: losses and gradients match one stage.

        With context parallelism every stage is split over ranks as well, so a stage
        boundary also has to share the compressed positions among the next stage's ranks.
        """
        # The schedule publishes the indexer loss scale; start from Core's unset state.
        monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", None)
        world_size, rank = torch.distributed.get_world_size(), torch.distributed.get_rank()
        if world_size % (pp_size * cp_size):
            pytest.skip(
                f"needs a world size that is a multiple of {pp_size * cp_size}, got {world_size}"
            )
        Utils.initialize_model_parallel(
            1, pp_size, virtual_pipeline_model_parallel_size=vpp_size, context_parallel_size=cp_size
        )
        model_parallel_cuda_manual_seed(123)
        name = f"deepseek_v41_pp{pp_size}_{vpp_size}_{cp_size}"
        with TempNamedDir(tmp_path_dist_ckpt / name) as directory:
            if rank == 0:
                _toy_checkpoint(directory)
            torch.distributed.barrier()
            source = load_file(directory / "checkpoint" / "model.safetensors")
            bridge = AutoBridge.from_hf_pretrained(directory / "checkpoint")
            config = bridge.get_model_config()
            config.params_dtype = torch.float32
            config.bf16 = config.fp16 = False
            config.pipeline_dtype = config.autocast_dtype = torch.float32
            config.gradient_accumulation_fusion = False
            config.pipeline_model_parallel_size = pp_size
            config.virtual_pipeline_model_parallel_size = vpp_size
            config.context_parallel_size = cp_size
            config.linear_cp_layout = config.attention_cp_layout = "contiguous"
            # Every stage also trains its indexers; that must not disturb the trunk.
            config.dsa_indexer_loss_coeff = 0.1
            models = bridge.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)
        assert len(models) == (vpp_size or 1)
        for model in models:
            model.train()
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)

        batch, total, microbatches = 2, 24, 2
        # A context-parallel rank holds its contiguous share of every sequence.
        cp_group = parallel_state.get_context_parallel_group()
        seq = total // cp_size
        mine = slice(cp_group.rank() * seq, (cp_group.rank() + 1) * seq)
        position_ids = torch.arange(seq, device="cuda").unsqueeze(0).expand(batch, -1)
        # Every rank of a pipeline must see the same data.
        generator = torch.Generator().manual_seed(11)
        tokens = torch.randint(0, VOCAB, (microbatches, batch, total), generator=generator).cuda()
        labels = torch.roll(tokens, -1, dims=-1)

        def batches():
            for index in range(microbatches):
                yield tokens[index][:, mine], labels[index][:, mine]

        def forward_step(iterator, model):
            input_ids, targets = next(iterator)
            output = model(input_ids, position_ids, None, labels=targets)

            def loss_func(losses):
                total = losses.float().sum()
                count = torch.tensor(losses.numel(), dtype=torch.int, device=losses.device)
                return total, count, {"loss": total.detach() / count}

            return output, loss_func

        iterators = [batches() for _ in models]
        losses = get_forward_backward_func()(
            forward_step_func=forward_step,
            data_iterator=iterators if len(models) > 1 else iterators[0],
            model=models if len(models) > 1 else models[0],
            num_microbatches=microbatches,
            seq_length=seq,
            micro_batch_size=batch,
            forward_only=False,
        )

        cuda_source = {name: tensor.cuda() for name, tensor in source.items()}
        embedding = cuda_source["embed.weight"].clone().requires_grad_(True)
        expected_losses = []
        for index in range(microbatches):
            logits = self._reference_logits(
                dict(cuda_source, **{"embed.weight": embedding}), tokens[index]
            )
            # Each context-parallel rank averages over its own tokens.
            shares = [
                torch.nn.functional.cross_entropy(
                    logits[:, part].reshape(-1, VOCAB), labels[index][:, part].reshape(-1)
                )
                for part in (slice(r * seq, (r + 1) * seq) for r in range(cp_size))
            ]
            (sum(shares) / microbatches).backward()
            expected_losses.append(shares[cp_group.rank()].item())
        if losses:  # the last stage reports the losses
            for got, expected in zip(losses, expected_losses):
                assert abs(got["loss"].item() - expected) < TOLERANCE
        for model in models:
            if model.pre_process:  # the first stage holds the embedding
                gradient = model.embedding.word_embeddings.weight.grad.float().clone()
                # A token's gradient is spread over the ranks that read it.
                torch.distributed.all_reduce(gradient, group=cp_group)
                assert _relative_max_diff(gradient, embedding.grad) < GRADIENT_TOLERANCE
            # Every trainable parameter of every stage took part in the backward pass.
            for name, parameter in model.named_parameters():
                assert (parameter.grad is not None) == parameter.requires_grad, name

    @pytest.mark.parametrize("keep_buffers", [False, True], ids=["released", "kept"])
    def test_context_parallel_link_passes_tensors_between_real_ranks(self, keep_buffers):
        """The CPU tests replace these collectives with threads; this runs the real ones.

        Only a link that is told to keeps the buffers of its messages: with packed documents
        nearly every microbatch brings messages of new shapes.
        """
        world_size, rank = torch.distributed.get_world_size(), torch.distributed.get_rank()
        if world_size < 2:
            pytest.skip("needs at least two ranks")
        link = ContextParallelLink(torch.distributed.group.WORLD, keep_buffers=keep_buffers)
        # A transposed view, as token IDs are: its memory order is not its index order.
        base = torch.arange(12, device="cuda").view(3, 4).t()
        for payload in (base + 100 * rank, (base + 100 * rank).float()):
            for towards_end in (True, False):
                source = rank - 1 if towards_end else rank + 1
                expected = (
                    (base + 100 * source).to(payload.dtype)
                    if 0 <= source < world_size
                    else torch.zeros_like(payload)
                )
                assert torch.equal(link.shift(payload, towards_end), expected)
        total = base * world_size + 100 * sum(range(world_size))
        for rows in (4, 3):
            mine = (base[:rows] + 100 * rank).float()
            assert torch.equal(link.sum(mine), total[:rows].float())
            everyone = torch.stack([(base[:rows] + 100 * r).float() for r in range(world_size)])
            assert torch.equal(link.gather(mine), everyone)
            assert torch.equal(link.sum_of_own(everyone), world_size * mine)
        assert bool(link._buffers) == keep_buffers

    @pytest.mark.parametrize(
        ("packed", "recompute"),
        [(False, False), (True, False), (True, True)],
        ids=["plain", "thd", "thd-recompute"],
    )
    def test_context_parallel_ranks_match_the_reference(
        self, tmp_path_dist_ckpt, monkeypatch, packed, recompute
    ):
        """Every rank holds a contiguous slice: logits, loss and gradients match one rank."""
        monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", None)
        cp_size = 2
        world_size, rank = torch.distributed.get_world_size(), torch.distributed.get_rank()
        if world_size % cp_size:
            pytest.skip(f"needs a world size that is a multiple of {cp_size}, got {world_size}")
        Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
        model_parallel_cuda_manual_seed(123)
        name = f"deepseek_v41_cp_{int(packed)}{int(recompute)}"
        with TempNamedDir(tmp_path_dist_ckpt / name) as directory:
            if rank == 0:
                _toy_checkpoint(directory)
            torch.distributed.barrier()
            source = load_file(directory / "checkpoint" / "model.safetensors")
            bridge = AutoBridge.from_hf_pretrained(directory / "checkpoint")
            config = bridge.get_model_config()
            config.params_dtype = torch.float32
            config.bf16 = config.fp16 = False
            config.pipeline_dtype = config.autocast_dtype = torch.float32
            config.gradient_accumulation_fusion = False
            config.context_parallel_size = cp_size
            config.linear_cp_layout = config.attention_cp_layout = "contiguous"
            # The index keys' gradient crosses the ranks as well.
            config.dsa_indexer_loss_coeff = 0.1
            if recompute:
                config.recompute_granularity, config.recompute_method = "full", "uniform"
                config.recompute_num_layers = 3
            model = bridge.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)[
                0
            ].train()
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)

        total = 24
        cp_group = parallel_state.get_context_parallel_group()
        length = total // cp_size
        mine = slice(cp_group.rank() * length, (cp_group.rank() + 1) * length)
        # Every rank of the group must see the same microbatch.
        generator = torch.Generator().manual_seed(13)
        if packed:
            # Documents of 13 and 9 positions, the second ending in a padded position, then 2
            # positions of padding.
            tokens = torch.randint(0, VOCAB, (1, total), generator=generator).cuda()
            documents = [(0, 13), (13, 22), (22, total)]
            real_ends = torch.tensor([0, 13, 21], device="cuda", dtype=torch.int32)
            bounds = torch.tensor([0, 13, 22], device="cuda", dtype=torch.int32)
            packed_seq_params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=real_ends,
                cu_seqlens_kv=real_ends,
                cu_seqlens_q_padded=bounds,
                cu_seqlens_kv_padded=bounds,
                max_seqlen_q=13,
                max_seqlen_kv=13,
            )
        else:
            tokens = torch.randint(0, VOCAB, (2, total), generator=generator).cuda()
            documents, packed_seq_params = [(0, total)], None
        labels = torch.roll(tokens, -1, dims=-1)
        position_ids = torch.arange(length, device="cuda").unsqueeze(0).expand(len(tokens), -1)

        def loss_of(logits, targets):
            return (
                torch.nn.functional.cross_entropy(
                    logits.reshape(-1, VOCAB), targets.reshape(-1), reduction="sum"
                )
                / tokens.numel()
            )

        logits = model(
            tokens[:, mine],
            position_ids,
            None,
            packed_seq_params=packed_seq_params,
            runtime_gather_output=True,
        ).float()
        loss = loss_of(logits, labels[:, mine])
        loss.backward()

        cuda_source = {name: tensor.cuda() for name, tensor in source.items()}
        embedding = cuda_source["embed.weight"].clone().requires_grad_(True)
        reference_source = dict(cuda_source, **{"embed.weight": embedding})
        expected = torch.cat(
            [self._reference_logits(reference_source, tokens[:, a:b]) for a, b in documents], dim=1
        )
        expected_loss = loss_of(expected, labels)
        expected_loss.backward()

        assert _relative_max_diff(logits.detach(), expected[:, mine].detach()) < TOLERANCE
        # The loss and a token's gradient are spread over the ranks.
        total_loss = loss.detach().clone()
        gradient = model.embedding.word_embeddings.weight.grad.float().clone()
        torch.distributed.all_reduce(total_loss, group=cp_group)
        torch.distributed.all_reduce(gradient, group=cp_group)
        assert abs(total_loss.item() - expected_loss.item()) < TOLERANCE
        assert _relative_max_diff(gradient, embedding.grad) < GRADIENT_TOLERANCE
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            if ".indexer." in name:
                gradient = parameter.grad.float().clone()
                torch.distributed.all_reduce(gradient, group=cp_group)
                assert bool(gradient.abs().sum() > 0), name

    def test_fp32_checkpoint_round_trips_exactly(self, tmp_path_dist_ckpt):
        with TempNamedDir(tmp_path_dist_ckpt / "deepseek_v41_round_trip") as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory)
            torch.distributed.barrier()
            source = load_file(directory / "checkpoint" / "model.safetensors")
            bridge, models = self._import(directory)
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))

        assert set(exported) == set(source)
        for name, tensor in exported.items():
            assert tensor.dtype == source[name].dtype, name
            torch.testing.assert_close(tensor, source[name], rtol=0, atol=0, msg=name)

    def test_quantized_checkpoint_round_trips_to_the_same_bytes(self, tmp_path_dist_ckpt):
        with TempNamedDir(tmp_path_dist_ckpt / "deepseek_v41_quantized_round_trip") as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory, quantized=True)
            torch.distributed.barrier()
            source = load_file(directory / "checkpoint" / "model.safetensors")
            bridge = AutoBridge.from_hf_pretrained(directory / "checkpoint")
            # BF16 parameters, as a real import holds them.
            models = bridge.get_model(
                bridge.get_model_config(), wrap_with_ddp=False, mixed_precision_wrapper=None
            )
            bridge.save_hf_weights(models, directory / "export", show_progress=False)
            exported = load_file(directory / "export" / "model.safetensors")

        assert set(exported) == set(source)
        for name, tensor in exported.items():
            assert tensor.dtype == source[name].dtype and tensor.shape == source[name].shape, name
            # Nothing was trained, so the export is the released bytes, scales included.
            assert torch.equal(
                tensor.contiguous().view(torch.uint8), source[name].contiguous().view(torch.uint8)
            ), name

    @pytest.mark.parametrize(
        ("weight_dtype", "frozen"),
        [("megatron", False), (torch.float32, True)],
        ids=["megatron-trained", "fp32-frozen"],
    )
    def test_plain_exports_leave_the_engram_tables_unencoded(
        self, tmp_path_dist_ckpt, weight_dtype, frozen
    ):
        """Only a "source" export restores the released encoding of a table, trained or frozen."""
        with TempNamedDir(tmp_path_dist_ckpt / "deepseek_v41_plain_export") as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory, quantized=True)
            torch.distributed.barrier()
            bridge = AutoBridge.from_hf_pretrained(directory / "checkpoint")
            config = bridge.get_model_config()
            config.engram_freeze_tables = frozen
            models = bridge.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)
            bridge.save_hf_weights(
                models, directory / "export", show_progress=False, weight_dtype=weight_dtype
            )
            exported = load_file(directory / "export" / "model.safetensors")

        expected = torch.float32 if weight_dtype is torch.float32 else torch.bfloat16
        for name in (
            "layers.1.engram.embed.weight",
            "layers.3.engram.embed.weight",
            "mtp.0.attn.wq_a.weight",
            "mtp.0.ffn.experts.0.w1.weight",
        ):
            assert exported[name].dtype == expected, name
            # A plain export holds no scale tensors, and a strict save accepts none.
            assert name.replace(".weight", ".scale") not in exported, name

    @pytest.mark.launch_on_gb200
    def test_fp8_parameters_export_as_they_were_quantized(self, tmp_path_dist_ckpt):
        """A model that keeps MXFP8 weights exports every tensor, the quantized ones rounded."""
        if torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("MXFP8 needs a Blackwell GPU")
        with TempNamedDir(tmp_path_dist_ckpt / "deepseek_v41_fp8_param_export") as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory)
            torch.distributed.barrier()
            source = load_file(directory / "checkpoint" / "model.safetensors")
            bridge = AutoBridge.from_hf_pretrained(directory / "checkpoint")
            config = bridge.get_model_config()
            config.gradient_accumulation_fusion = False
            config.fp8, config.fp8_recipe, config.fp8_param = "e4m3", "mxfp8", True
            config.moe_router_padding_for_quantization = True
            models = bridge.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))

        assert set(exported) == set(source)
        rounded = 0
        for name, tensor in exported.items():
            difference = (tensor.float() - source[name].float()).norm()
            # E4M3 keeps three mantissa bits.
            assert difference <= 0.1 * source[name].float().norm(), name
            rounded += difference > 1e-3 * source[name].float().norm()
        assert rounded > 50

    def test_frozen_engram_tables_export_from_the_model(self, tmp_path_dist_ckpt):
        """A frozen table is exported like a trained one: from the model, not from the source."""
        with TempNamedDir(tmp_path_dist_ckpt / "deepseek_v41_frozen_engram") as directory:
            if torch.distributed.get_rank() == 0:
                _toy_checkpoint(directory)
            torch.distributed.barrier()
            source = load_file(directory / "checkpoint" / "model.safetensors")
            bridge, models = self._import(directory, engram_freeze_tables=True)
            tables = [
                table
                for layer in models[0].decoder.layers
                if getattr(layer, "engram", None) is not None
                for table in layer.engram.embedding.tables
            ]
            assert not any(table.weight.requires_grad for table in tables)
            # The first table of the first Engram holds the first rows of its released tensor.
            with torch.no_grad():
                tables[0].weight.add_(1.0)
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))

        edited = source["layers.1.engram.embed.weight"].clone()
        edited[: tables[0].weight.size(0)] += 1.0
        torch.testing.assert_close(exported["layers.1.engram.embed.weight"], edited, rtol=0, atol=0)
        untouched = "layers.3.engram.embed.weight"
        torch.testing.assert_close(exported[untouched], source[untouched], rtol=0, atol=0)

    @pytest.mark.parametrize("vpp_size", [None, 2], ids=["pp2", "pp2-vpp2"])
    def test_engram_tables_export_across_pipeline_stages(self, tmp_path_dist_ckpt, vpp_size):
        """A table reaches the saving rank from the stage and expert-parallel ranks that hold it.

        The other ranks only drain the export, as a save has them do, and keep no table.
        """
        world_size, rank = torch.distributed.get_world_size(), torch.distributed.get_rank()
        if world_size % 4:
            pytest.skip(f"needs a world size that is a multiple of 4, got {world_size}")
        Utils.initialize_model_parallel(
            1, 2, virtual_pipeline_model_parallel_size=vpp_size, expert_model_parallel_size=2
        )
        model_parallel_cuda_manual_seed(123)
        name = f"deepseek_v41_engram_pp2_{vpp_size}"
        with TempNamedDir(tmp_path_dist_ckpt / name) as directory:
            if rank == 0:
                _toy_checkpoint(directory)
            torch.distributed.barrier()
            source = load_file(directory / "checkpoint" / "model.safetensors")
            bridge, models = self._import(
                directory,
                pipeline_model_parallel_size=2,
                virtual_pipeline_model_parallel_size=vpp_size,
                expert_model_parallel_size=2,
            )
            with contextlib.nullcontext() if rank == 0 else suppress_hf_passthrough():
                exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            staged = dict(
                bridge.export_hf_weights(
                    models, cpu=True, show_progress=False, current_pp_stage_only=True
                )
            )

        if rank == 0:
            assert set(exported) == set(source)
            for name, tensor in exported.items():
                torch.testing.assert_close(tensor, source[name], rtol=0, atol=0, msg=name)
        else:
            assert not any(map(checkpoint_names.is_engram_table, exported))
        # A stage-local export names a table after its block, not its place on the rank.
        held = {
            f"layers.{(layer.layer_number - 1) // 2}.engram.embed.weight"
            for model in models
            for layer in model.decoder.layers
            if getattr(layer, "engram", None) is not None
        }
        assert set(filter(checkpoint_names.is_engram_table, staged)) == held
        for name in held:
            torch.testing.assert_close(staged[name], source[name], rtol=0, atol=0, msg=name)
