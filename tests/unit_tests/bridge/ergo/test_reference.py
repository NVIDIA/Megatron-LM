# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Compare the production Bridge import and export to independently generated HF logits."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.checkpoint import temporary_distributed_context
from megatron.bridge.models.conversion.utils import unwrap_model
from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.hybrid_model import HybridModel


@pytest.fixture(autouse=True)
def enable_model_attention_backend(set_env, monkeypatch):
    """Let Core select TE kernels for the reference models exercised on GB200."""
    for name in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.skipif(
    not os.environ.get("ERGO_REFERENCE_DIR"),
    reason="requires generated Hugging Face oracle fixture",
)
def test_published_reference_and_export(tmp_path):
    source = Path(os.environ["ERGO_REFERENCE_DIR"])
    reference = load_file(str(source / "reference.sft"))
    ids = reference["tokens"].cuda()
    positions = torch.arange(ids.size(1), device=ids.device).expand_as(ids)
    with temporary_distributed_context("nccl"):
        bridge = AutoBridge.from_hf_pretrained(source)
        model_config = bridge.get_model_config()
        model_config.seq_length = ids.size(1)
        (model,) = bridge.get_model(model_config, wrap_with_ddp=False)
        core_model = unwrap_model(model)
        assert isinstance(core_model, HybridModel) and isinstance(core_model.decoder, HybridStack)
        assert len(core_model.decoder.layers) == 4 and model_config.hybrid_layer_pattern == "*-*E"
        model.eval()
        with torch.inference_mode():
            actual = model(ids, positions, None)[0].float().cpu()
        torch.testing.assert_close(actual, reference["logits"], rtol=0, atol=0.02)
        exported = tmp_path / "bf16"
        bridge.save_hf_pretrained([model], exported, strict=True)

    oracle = Path(__file__).resolve().parents[4] / "examples/bridge/ergo/reference.py"
    env = {**os.environ, "PYTHONPATH": os.environ["ERGO_ORACLE_PYTHONPATH"], "HF_HUB_OFFLINE": "1"}
    subprocess.run([sys.executable, str(oracle), "check", str(exported)], env=env, check=True)


@pytest.mark.skipif(
    not os.environ.get("ERGO_ORACLE_PYTHONPATH"), reason="requires the independent HF Ergo runtime"
)
def test_strict_packed_export_reloads_as_bf16(tmp_path):
    import json

    from tokenizers import Tokenizer
    from tokenizers.models import BPE

    from examples.bridge.ergo.parallel_fixture import write_fixture
    from examples.bridge.ergo.verify_export import verify

    packed, expected = write_fixture(tmp_path / "source")
    (packed / "generation_config.json").write_text(
        json.dumps({"max_new_tokens": 32, "temperature": 1.0, "do_sample": True})
    )
    vocabulary = {
        token: i for i, token in enumerate(("<pad>", "<ctrl100>", "<bos>", "<unk>", *"ergo"))
    }
    Tokenizer(BPE(vocab=vocabulary, merges=[], unk_token="<unk>")).save(
        str(packed / "tokenizer.json")
    )
    (packed / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "ErgoTokenizer",
                "pad_token": "<pad>",
                "bos_token": "<bos>",
                "eos_token": "<ctrl100>",
                "unk_token": "<unk>",
            }
        )
    )
    # The fast tokenizer reads tokenizer.json. The original legacy companion must
    # survive byte-for-byte, even in a runtime that cannot construct ErgoTokenizer.
    (packed / "tokenizer.model").write_bytes(b"opaque synthetic legacy tokenizer companion")
    (packed / "chat_template.jinja").write_text("{{ messages[0]['content'] }}")
    exported = tmp_path / "exported"
    with temporary_distributed_context("nccl"):
        bridge = AutoBridge.from_hf_pretrained(packed)
        config = bridge.get_model_config()
        config.seq_length = 1024
        model = bridge.get_model(config, wrap_with_ddp=False)
        bridge.save_hf_pretrained(model, exported, strict=True)
        assert bridge.hf_pretrained.config.quantization_config["quant_method"] == "mxfp4"

    for filename in (
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "chat_template.jinja",
    ):
        assert (exported / filename).read_bytes() == (packed / filename).read_bytes()
    metadata = json.loads((exported / "config.json").read_text())
    assert "quantization_config" not in metadata
    assert metadata["torch_dtype"] == "bfloat16"
    assert metadata.get("dtype", "bfloat16") == "bfloat16"
    assert verify(packed, exported)["shards"] == 2

    reference = load_file(str(expected / "model.safetensors"))
    index = json.loads((exported / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(reference)
    assert index["metadata"]["total_size"] == sum(
        t.numel() * t.element_size() for t in reference.values()
    )
    assert {p.name for p in exported.glob("*.safetensors")} == set(index["weight_map"].values())
    for filename in set(index["weight_map"].values()):
        shard = load_file(str(exported / filename))
        assert set(shard) == {key for key, file in index["weight_map"].items() if file == filename}
        for key, weight in shard.items():
            assert weight.dtype == reference[key].dtype, key
            torch.testing.assert_close(weight, reference[key], atol=0, rtol=0, msg=key)

    script = Path(__file__).resolve().parents[4] / "examples/bridge/ergo/reference.py"
    env = {**os.environ, "PYTHONPATH": os.environ["ERGO_ORACLE_PYTHONPATH"], "HF_HUB_OFFLINE": "1"}
    subprocess.run(
        [
            sys.executable,
            str(script),
            "check-dequantized",
            str(exported),
            "--expected",
            str(expected),
        ],
        env=env,
        check=True,
    )
