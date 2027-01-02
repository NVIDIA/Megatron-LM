# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/tests/functional_tests/test_groups/models/qwen/qwen4_exp_parity.py
# and https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/tests/functional_tests/test_groups/models/qwen/qwen4_exp_vlm_smoke.py
# Source license: Apache-2.0.

"""Toy Qwen4-Exp checkpoints through the Megatron builders: HF logits, gradients and export."""

import glob
import importlib
import inspect
import json
import os
import re

import pytest
import torch
from safetensors.torch import load_file

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4ExpForConditionalGeneration"):
    pytest.skip("Transformers does not provide Qwen4-Exp.", allow_module_level=True)

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge import PLENGramEmbeddingMapping
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Builds Megatron models on GPU."
)

HF_QWEN4_EXP_TOY_MODEL_CONFIG = {
    "vocab_size": 256,
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5,
        "rope_type": "default",
    },
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 16,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "hc_count": 4,
    "hc_lowrank": 8,
    "ple_layer_ids": [2],
    "ple_embed_dim": 64,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 97,
    "make_ngram_vocab_size_divisible_by": 8,
    "seed": 1234,
    "split_ngram_parts": 4,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 16,
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
    "output_gate_type": "sigmoid",
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
    "tie_word_embeddings": False,
    "initializer_range": 0.05,
}
TOLERANCE = 2e-2
IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, VISION_START_TOKEN_ID, VISION_END_TOKEN_ID = 250, 251, 252, 253


@pytest.fixture(autouse=True)
def _reference_gated_delta_rule_in_pytorch(monkeypatch):
    """Run the Transformers reference's Gated DeltaNet with its PyTorch implementation.

    Keep the FP32 reference independent of FLA, whose gated backward can reject
    Hopper GPUs with Triton >= 3.4.
    """
    # Transformers >= 5.26 generates a second copy of the model code for qwen4_moe.
    for causal_lm in ("Qwen4ExpForCausalLM", "Qwen4MoeForCausalLM"):
        if not hasattr(transformers, causal_lm):
            continue
        modeling = importlib.import_module(getattr(transformers, causal_lm).__module__)
        for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
            fn = getattr(modeling, name)
            if isinstance(fn, torch.nn.Module):
                # Transformers 5.25 wraps the FLA dispatcher in a kernels module.
                # Its forward closes over the dispatcher without exposing __wrapped__.
                fn = inspect.getclosurevars(fn.forward).nonlocals["func"]
            reference = inspect.unwrap(fn)
            assert inspect.isfunction(reference), reference
            assert reference.__globals__ is vars(modeling), reference
            monkeypatch.setattr(modeling, name, reference)


def _give_signal(model: torch.nn.Module) -> None:
    """Randomize zero-initialized gains and the PLE convolution, which would hide mapping bugs."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if (
                param.ndim > 0
                and "A_log" not in name
                and "dt_bias" not in name
                and param.abs().max() == 0
            ):
                param.normal_(0, 0.1)
            if "ple.conv1d" in name:
                param.normal_(0, 0.3)


def _save_text_checkpoint(path: str) -> None:
    """Save a random text-only toy model that enables every Qwen4-Exp feature (FP32)."""
    torch.manual_seed(0)
    config = transformers.Qwen4ExpTextConfig(**HF_QWEN4_EXP_TOY_MODEL_CONFIG, dtype="float32")
    model = transformers.Qwen4ExpForCausalLM(config)
    _give_signal(model)
    model.save_pretrained(path, safe_serialization=True)


def _vl_config():
    """Config of the vision-language toy model, with an interleaved multimodal RoPE."""
    text_config = dict(HF_QWEN4_EXP_TOY_MODEL_CONFIG)
    text_config["rope_parameters"] = dict(
        text_config["rope_parameters"], mrope_section=[2, 1, 1], mrope_interleaved=True
    )
    return transformers.Qwen4ExpConfig(
        text_config=text_config,
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 16,
            "out_hidden_size": 64,
            "hidden_act": "gelu_pytorch_tanh",
            "in_channels": 3,
        },
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        vision_start_token_id=VISION_START_TOKEN_ID,
        vision_end_token_id=VISION_END_TOKEN_ID,
        tie_word_embeddings=False,
    )


def _save_vl_checkpoint(
    path: str, dtype: torch.dtype = torch.float32, model_type: str = "qwen4_exp"
) -> None:
    """Save a random vision-language toy model.

    ``model_type="qwen4_moe"`` names the checkpoint as the Qwen4 MoE releases name this
    architecture; its weights and their names are those of ``qwen4_exp``.
    """
    torch.manual_seed(123)
    model = transformers.Qwen4ExpForConditionalGeneration(_vl_config())
    _give_signal(model)
    model.to(dtype).save_pretrained(path, safe_serialization=True)
    if model_type == "qwen4_moe":
        config_path = os.path.join(path, "config.json")
        with open(config_path) as f:
            saved = json.load(f)
        saved["architectures"] = ["Qwen4MoeForConditionalGeneration"]
        saved["model_type"] = "qwen4_moe"
        saved["text_config"]["model_type"] = "qwen4_moe_text"
        saved["vision_config"]["model_type"] = "qwen4_moe_vision"
        with open(config_path, "w") as f:
            json.dump(saved, f)


def _load_safetensors(directory: str) -> dict[str, torch.Tensor]:
    tensors = {}
    for file in glob.glob(os.path.join(directory, "*.safetensors")):
        tensors.update(load_file(file))
    return tensors


def _fp32_model_config(bridge: AutoBridge, *, tensor_parallel_size: int, force_sparse: bool):
    config = bridge.get_model_config()
    config.tensor_model_parallel_size = tensor_parallel_size
    config.pipeline_model_parallel_size = 1
    config.sequence_parallel = tensor_parallel_size > 1
    config.params_dtype = torch.float32
    config.bf16 = config.fp16 = False
    config.pipeline_dtype = config.autocast_dtype = torch.float32
    config.attention_backend = AttnBackend.unfused
    config.gradient_accumulation_fusion = False
    config.moe_router_dtype = "fp32"
    config.variable_seq_lengths = True
    config.qsa_force_sparse = force_sparse
    return config


def _relative_max_diff(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (actual - expected).abs().max().item() / max(1.0, expected.abs().max().item())


class TestQwen4ExpToyConversion:
    """HF FP32 parity, gradients and exact export of random toy Qwen4-Exp checkpoints."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "tensor_parallel_size,force_sparse", [(1, False), (2, False), (2, True)]
    )
    def test_text_logits_gradients_and_export_match_hf(
        self, tmp_path_dist_ckpt, tensor_parallel_size, force_sparse
    ):
        """bshd and packed logits, the loss, embedding gradients and the HF export.

        ``force_sparse`` runs the QSA indexer and the block-sparse FlexAttention kernel even
        where the dense shortcut would apply.
        """
        if Utils.world_size % tensor_parallel_size:
            pytest.skip(
                f"TP{tensor_parallel_size} needs a multiple of {tensor_parallel_size} ranks."
            )
        Utils.initialize_model_parallel(tensor_parallel_size, 1)
        model_parallel_cuda_manual_seed(123)
        rank = torch.distributed.get_rank()
        tp_rank = rank % tensor_parallel_size
        name = f"qwen4_exp_text_tp{tensor_parallel_size}_sparse{int(force_sparse)}"

        with TempNamedDir(tmp_path_dist_ckpt / name) as hf_path:
            if rank == 0:
                _save_text_checkpoint(str(hf_path))
            torch.distributed.barrier()
            # Transformers 5.25 enables Hub kernels by default. Keep the HF reference local.
            hf_model = transformers.Qwen4ExpForCausalLM.from_pretrained(
                str(hf_path), dtype=torch.float32, use_kernels=False
            )
            hf_model = hf_model.cuda().eval()
            source = _load_safetensors(str(hf_path))
            bridge = AutoBridge.from_hf_pretrained(str(hf_path))
            config = _fp32_model_config(
                bridge, tensor_parallel_size=tensor_parallel_size, force_sparse=force_sparse
            )
            models = bridge.get_model(config, wrap_with_ddp=False)
            model = models[0].eval()

            torch.manual_seed(7)
            batch, seq = 2, 40
            input_ids = torch.randint(3, hf_model.config.vocab_size, (batch, seq), device="cuda")
            input_ids[0, 9] = hf_model.config.eos_token_id  # Resets the n-gram context.
            torch.distributed.broadcast(input_ids, 0)
            position_ids = torch.arange(seq, device="cuda").unsqueeze(0).expand(batch, -1)
            with torch.no_grad():
                hf_logits = hf_model(input_ids=input_ids).logits.float()
                logits = model(input_ids, position_ids, None, runtime_gather_output=True).float()
            bshd_diff = _relative_max_diff(logits, hf_logits)

            # Two packed documents whose positions restart at each boundary.
            lengths = [seq, seq - 8]
            packed = torch.cat([input_ids[0], input_ids[1, : lengths[1]]]).unsqueeze(0)
            cu_seqlens = torch.tensor(
                [0, lengths[0], sum(lengths)], device="cuda", dtype=torch.int32
            )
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
                second = hf_model(input_ids=input_ids[1:, : lengths[1]]).logits.float()[0]
            thd_diff = _relative_max_diff(packed_logits, torch.cat([hf_logits[0], second]))

            # Every TP rank runs the PLE halo exchange and the vocab-parallel n-gram lookup in
            # autograd; the embedding gradient checks the gated-residual, QSA and PLE backward.
            model.train()
            hf_model.train()
            targets = torch.roll(input_ids, -1, dims=1).reshape(-1)
            loss = torch.nn.functional.cross_entropy(
                model(input_ids, position_ids, None, runtime_gather_output=True)
                .float()
                .reshape(-1, hf_logits.shape[-1]),
                targets,
            )
            hf_loss = torch.nn.functional.cross_entropy(
                hf_model(input_ids=input_ids).logits.float().reshape(-1, hf_logits.shape[-1]),
                targets,
            )
            loss.backward()
            hf_loss.backward()
            grad = model.embedding.word_embeddings.weight.grad.float()
            hf_grad = hf_model.model.embed_tokens.weight.grad
            rows = hf_grad.shape[0] // tensor_parallel_size
            hf_rows = hf_grad[tp_rank * rows : (tp_rank + 1) * rows]
            grad_diff = (grad - hf_rows).abs().max().item() / max(1e-6, hf_rows.abs().max().item())
            loss_diff = abs(loss.item() - hf_loss.item())

            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()

        assert bshd_diff < TOLERANCE, f"bshd logits differ by {bshd_diff:.3e} of their range"
        assert thd_diff < TOLERANCE, f"packed logits differ by {thd_diff:.3e} of their range"
        assert loss_diff < TOLERANCE, f"loss differs by {loss_diff:.3e}"
        assert grad_diff < 5e-2, f"embedding gradients differ by {grad_diff:.3e} of their range"
        assert exported.keys() == source.keys()
        for key, tensor in source.items():
            assert exported[key].dtype == tensor.dtype, key
            # Only the GDN output norm changes representation (zero-centered in Megatron).
            torch.testing.assert_close(exported[key], tensor, rtol=0, atol=1e-6, msg=key)

    @pytest.mark.parametrize("text_only", [False, True], ids=("vl", "text_only"))
    @pytest.mark.parametrize("model_type", ["qwen4_exp", "qwen4_moe"])
    def test_vl_and_text_only_views_train_and_export(
        self, tmp_path_dist_ckpt, monkeypatch, model_type, text_only
    ):
        """Both views of one VL checkpoint: VL logits against HF, gradients and exact export.

        The ``qwen4_moe`` checkpoint runs through the bridges registered for that name.
        """
        # The dense masked reference covers the sparse path without compiling FlexAttention.
        monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", "dense_masked")
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        rank = torch.distributed.get_rank()
        family = "Qwen4Moe" if model_type == "qwen4_moe" else "Qwen4Exp"

        with TempNamedDir(tmp_path_dist_ckpt / f"{model_type}_vl_{int(text_only)}") as hf_path:
            if rank == 0:
                _save_vl_checkpoint(str(hf_path), model_type=model_type)
            torch.distributed.barrier()
            source = _load_safetensors(str(hf_path))
            bridge = AutoBridge.from_hf_pretrained(str(hf_path), text_only=text_only)
            bridge_name = type(bridge._model_bridge).__name__
            config = _fp32_model_config(bridge, tensor_parallel_size=1, force_sparse=True)
            # This FP32 conversion test uses TP=EP=1. NCCL EP requires a multi-rank group.
            config.moe_token_dispatcher_type = "alltoall"
            models = bridge.get_model(config, wrap_with_ddp=False)
            model = models[0]

            torch.manual_seed(123)
            tokens = torch.randint(3, 240, (2, 40), device="cuda")
            kwargs = {}
            if not text_only:
                tokens[:, 2:5] = torch.tensor(
                    [VISION_START_TOKEN_ID, IMAGE_TOKEN_ID, VISION_END_TOKEN_ID], device="cuda"
                )
                kwargs = {
                    "pixel_values": torch.randn(8, 24, device="cuda"),
                    "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2]], device="cuda"),
                }
            torch.distributed.broadcast(tokens, 0)
            for value in kwargs.values():
                torch.distributed.broadcast(value, 0)
            positions = torch.arange(40, device="cuda").expand(2, -1)

            vl_logits_diff = 0.0
            if not text_only:
                hf_class = getattr(transformers, f"{family}ForConditionalGeneration", None)
                hf_kwargs = {}
                if hf_class is None:
                    # Transformers < 5.26 has no qwen4_moe classes. Its Qwen4-Exp class is the
                    # same model, but selects the saved weight layout by the config model type.
                    hf_class = transformers.Qwen4ExpForConditionalGeneration
                    hf_kwargs["config"] = _vl_config()
                hf_model = hf_class.from_pretrained(
                    str(hf_path), dtype=torch.float32, use_kernels=False, **hf_kwargs
                )
                hf_model = hf_model.cuda().eval()
                model.eval()
                # Transformers builds its multimodal positions from per-token modality types
                # (0 text, 1 image); the port derives them from the token IDs.
                mm_token_type_ids = (tokens == IMAGE_TOKEN_ID).int()
                with torch.no_grad():
                    hf_logits = hf_model(
                        input_ids=tokens, mm_token_type_ids=mm_token_type_ids, **kwargs
                    ).logits.float()
                    logits = model(
                        tokens, positions, None, runtime_gather_output=True, **kwargs
                    ).float()
                vl_logits_diff = _relative_max_diff(logits, hf_logits)
                del hf_model

            model.train()
            logits = model(tokens, positions, None, runtime_gather_output=True, **kwargs).float()
            finite_logits = bool(torch.isfinite(logits).all())
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), tokens.roll(-1, 1).flatten()
            )
            loss.backward()
            groups = {
                "embedding": "word_embeddings",
                "ple": ".per_layer_embedding.",
                "gdn": "A_log",
                "gates": "input_mix_weight",
            }
            if not text_only:
                groups["vision"] = "vision_model."
            gradient_report = {}
            for group, fragment in groups.items():
                gradients = [
                    p.grad
                    for name, p in model.named_parameters()
                    if fragment in name and p.grad is not None
                ]
                gradient_report[group] = (
                    len(gradients),
                    all(bool(torch.isfinite(g).all()) for g in gradients),
                    any(bool(g.abs().max() > 0) for g in gradients),
                )
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()

        assert bridge_name == family + ("TextBridge" if text_only else "Bridge")
        assert type(model).__name__ == ("Qwen4ExpHybridModel" if text_only else "Qwen4ExpVLModel")
        assert (
            vl_logits_diff < TOLERANCE
        ), f"VL logits differ by {vl_logits_diff:.3e} of their range"
        assert finite_logits and bool(torch.isfinite(loss))
        for group, (count, finite, nonzero) in gradient_report.items():
            assert count and finite and nonzero, (group, count, finite, nonzero)
        expected = source
        if text_only:
            expected = {
                name.replace("model.language_model.", "model.", 1): tensor
                for name, tensor in source.items()
                if name.startswith("model.language_model.") or name == "lm_head.weight"
            }
        assert exported.keys() == expected.keys(), (
            exported.keys() - expected.keys(),
            expected.keys() - exported.keys(),
        )
        for key, tensor in expected.items():
            torch.testing.assert_close(exported[key], tensor, rtol=0, atol=1e-6, msg=key)

    def test_export_with_a_weight_dtype_streams_the_ple_table(
        self, tmp_path_dist_ckpt, monkeypatch
    ):
        """An explicit export dtype yields each PLE shard before the next one is assembled."""
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        events = []
        gather_shard = PLENGramEmbeddingMapping.gather_shard

        def recording_gather_shard(self, local_rows, shard_index, **kwargs):
            events.append(("assemble", shard_index))
            return gather_shard(self, local_rows, shard_index, **kwargs)

        monkeypatch.setattr(PLENGramEmbeddingMapping, "gather_shard", recording_gather_shard)
        with TempNamedDir(tmp_path_dist_ckpt / "qwen4_exp_export_dtype") as hf_path:
            if torch.distributed.get_rank() == 0:
                _save_text_checkpoint(str(hf_path))
            torch.distributed.barrier()
            source = _load_safetensors(str(hf_path))
            bridge = AutoBridge.from_hf_pretrained(str(hf_path))
            config = _fp32_model_config(bridge, tensor_parallel_size=1, force_sparse=False)
            models = bridge.get_model(config, wrap_with_ddp=False)
            exported = {}
            for name, tensor in bridge.export_hf_weights(
                models, cpu=True, show_progress=False, weight_dtype=torch.float32
            ):
                shard = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", name)
                if shard is not None:
                    events.append(("yield", int(shard.group(1))))
                exported[name] = tensor
            torch.distributed.barrier()

        shards = range(HF_QWEN4_EXP_TOY_MODEL_CONFIG["split_ngram_parts"])
        assert events == [event for i in shards for event in (("assemble", i), ("yield", i))]
        assert exported.keys() == source.keys()
        for key, tensor in source.items():
            assert exported[key].dtype == tensor.dtype, key
            # Only the GDN output norm changes representation (zero-centered in Megatron).
            torch.testing.assert_close(exported[key], tensor, rtol=0, atol=1e-6, msg=key)

    def test_bf16_vl_conversion_keeps_the_vision_encoder_in_bf16(self, tmp_path_dist_ckpt):
        """A BF16 import holds every vision parameter in BF16 and exports them bit for bit.

        Conversion builds without Float16Module, and the vision encoder's patch and position
        embeddings are plain PyTorch modules created in FP32.
        """
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

        with TempNamedDir(tmp_path_dist_ckpt / "qwen4_exp_vl_bf16") as hf_path:
            if torch.distributed.get_rank() == 0:
                _save_vl_checkpoint(str(hf_path), dtype=torch.bfloat16)
            torch.distributed.barrier()
            source = _load_safetensors(str(hf_path))
            bridge = AutoBridge.from_hf_pretrained(str(hf_path))
            config = bridge.get_model_config()
            config.params_dtype = config.pipeline_dtype = torch.bfloat16
            config.bf16, config.fp16 = True, False
            models = bridge.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)
            vision_dtypes = {
                name: param.dtype for name, param in models[0].vision_model.named_parameters()
            }
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()

        assert set(vision_dtypes.values()) == {torch.bfloat16}, vision_dtypes
        vision_keys = [key for key in source if key.startswith("model.visual.")]
        assert vision_keys
        for key in vision_keys:
            assert exported[key].dtype == source[key].dtype == torch.bfloat16, key
            assert torch.equal(exported[key], source[key]), key
