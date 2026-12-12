# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
#
# Adapted reference inputs and golden values from Hugging Face Transformers v5.27.0.
# https://github.com/huggingface/transformers/blob/v5.27.0/tests/models/ergo/test_modeling_ergo.py

"""Create or check a tiny synthetic checkpoint with the independent HF Ergo implementation."""

import argparse
from pathlib import Path

import torch
from transformers import ErgoConfig, ErgoForCausalLM

TOKEN_IDS = [27, 20, 16, 8, 9, 1, 2, 0]
FINAL_LOGITS = [
    2.37302, 0.77111, -0.70923, 1.24813, -0.11512, 1.59470, -1.37151, 2.76350,
    -0.76743, 1.19207, -2.48953, -2.19324, -0.22080, 0.88164, 1.24095, -0.58366,
    3.19297, -0.00008, -1.52792, 1.51696, 2.59393, -1.66312, -1.51730, 2.53036,
    -0.66511, 0.35579, -1.13868, -0.11314, 0.35275, -0.87769, 0.91574, 2.75441,
]  # fmt: skip
COLUMN_FIVE = [1.33998, 1.13097, 1.67545, 1.44971, 0.07750, 2.00424, 1.21753, 1.59470]


def generate(directory: Path) -> None:
    config = ErgoConfig(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        first_dense_intermediate_size=24,
        shared_intermediate_size=16,
        moe_intermediate_size=8,
        num_experts=4,
        num_experts_per_tok=2,
        moe_routed_scaling_factor=2**0.5,
        sliding_window=4,
        global_attention_every_n_layers=2,
        global_attention_scale=1.5,
        initializer_range=0.25,
        pad_token_id=None,
    )
    model = ErgoForCausalLM(config)
    rng = torch.Generator().manual_seed(0)
    for name, tensor in sorted(model.state_dict().items()):
        tensor.normal_(float("norm" in name), config.initializer_range, generator=rng)
    model.save_pretrained(directory)


@torch.inference_mode()
def check(directory: Path) -> torch.Tensor:
    model = (
        ErgoForCausalLM.from_pretrained(
            directory, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        .eval()
        .cuda()
    )
    token_ids = torch.tensor([TOKEN_IDS], device="cuda")
    logits = model(token_ids).logits[0].float().cpu()
    torch.testing.assert_close(logits[-1], torch.tensor(FINAL_LOGITS), rtol=0, atol=0.02)
    torch.testing.assert_close(logits[:, 5], torch.tensor(COLUMN_FIVE), rtol=0, atol=0.02)
    return logits


@torch.inference_mode()
def check_dequantized_export(directory: Path, expected: Path) -> None:
    """Reload both tiny releases through Transformers and compare their language-model output."""
    from transformers import AutoTokenizer

    def logits(path):
        model, info = ErgoForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            output_loading_info=True,
        )
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if info.get(key):
                raise ValueError(f"Unmapped HF weights at {path}: {key}={info[key]}")
        ids = torch.tensor([TOKEN_IDS], device="cuda")
        return model.eval().cuda()(ids).logits.cpu()

    torch.testing.assert_close(logits(directory), logits(expected), rtol=0, atol=0)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    if tokenizer.encode("ergo", add_special_tokens=False) != [4, 5, 6, 7]:
        raise ValueError("Exported tokenizer changed the synthetic vocabulary.")
    print("Packed Ergo export reloaded with matching BF16 logits and tokenizer.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["generate", "check", "check-dequantized"])
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--expected", type=Path, help="Independent BF16 release for check-dequantized"
    )
    args = parser.parse_args()
    if args.action == "check-dequantized":
        if args.expected is None:
            parser.error("--expected is required for check-dequantized")
        check_dequantized_export(args.directory, args.expected)
        raise SystemExit(0)
    if args.action == "generate":
        generate(args.directory)
    result = check(args.directory)
    if args.action == "generate":
        from safetensors.torch import save_file

        save_file(
            {"logits": result, "tokens": torch.tensor([TOKEN_IDS])},
            str(args.directory / "reference.sft"),
        )
    print("Published Ergo reference logits passed at absolute tolerance 0.02.")
