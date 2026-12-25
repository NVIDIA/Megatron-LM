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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/80fc68fa221d39099dcd4359751eceabe3778f68/tests/unit_tests/models/diffusion_gemma/test_diffusion_gemma_data.py
# Source license: Apache-2.0.

"""Exercise the JSONL completion adapter with local synthetic data."""

import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch.utils.data import default_collate

from megatron.bridge.models.gemma.diffusion_gemma.data import (
    DiffusionGemmaDataConfig,
    DiffusionGemmaJSONLDataset,
    MockDiffusionGemmaDataset,
    diffusion_gemma_datasets_provider,
    pad_example,
)

pytestmark = pytest.mark.unit


class _Processor:
    def __init__(self) -> None:
        self.tokenizer = SimpleNamespace(eos_token_id=99, pad_token_id=0, encode=self.encode)
        self.calls = []

    def encode(self, completion, *, add_special_tokens):
        assert not add_special_tokens
        return [int(word) for word in completion.split()]

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["add_generation_prompt"] and kwargs["tokenize"]
        self.calls.append(messages)
        result = {"input_ids": torch.tensor([[2, 5]]), "mm_token_type_ids": torch.tensor([[0, 0]])}
        if any(
            item.get("type") == "image"
            for message in messages
            for item in message.get("content", [])
        ):
            result.update(
                pixel_values=torch.zeros(1, 4, 48), image_position_ids=torch.zeros(1, 4, 2).long()
            )
        return result


def _write_rows(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def _row(completion="10 11 12 13 14"):
    return {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Answer in JSON."}]}],
        "completion": completion,
    }


def _config(path, **overrides):
    return DiffusionGemmaDataConfig(
        train_path=str(path), hf_processor_path="test", pad_to_multiple_of=1, **overrides
    )


def test_current_or_future_completion_blocks_never_enter_prompt(tmp_path):
    path = tmp_path / "train.jsonl"
    _write_rows(path, [_row()])
    dataset = DiffusionGemmaJSONLDataset(
        str(path), processor=_Processor(), config=_config(path, canvas_length=2)
    )
    assert len(dataset) == 3
    assert dataset[0]["input_ids"].tolist() == [2, 5]
    assert dataset[0]["canvas_ids"].tolist() == [10, 11]
    assert dataset[1]["input_ids"].tolist() == [2, 5, 10, 11]
    assert dataset[1]["canvas_ids"].tolist() == [12, 13]
    assert dataset[2]["input_ids"].tolist() == [2, 5, 10, 11, 12, 13]
    assert dataset[2]["canvas_ids"].tolist() == [14, 99]
    assert dataset[2]["canvas_mask"].tolist() == [1.0, 1.0]
    assert len(dataset.processor.calls) == 7  # one chat-template call per item access


def test_relative_image_is_loaded_on_cpu_and_stacks_into_a_microbatch(tmp_path):
    path = tmp_path / "train.jsonl"
    Image.new("RGB", (8, 8), "white").save(tmp_path / "image.png")
    row = _row("10")
    row["messages"][0]["content"].insert(0, {"type": "image", "image": "image.png"})
    _write_rows(path, [row])
    processor = _Processor()
    dataset = DiffusionGemmaJSONLDataset(
        str(path), processor=processor, config=_config(path, canvas_length=4)
    )
    batch = default_collate([dataset[0]])
    assert processor.calls[0][0]["content"][0]["image"].size == (8, 8)
    assert batch["pixel_values"].device.type == "cpu"
    assert batch["pixel_values"].shape == (1, 1, 4, 48)
    assert batch["image_position_ids"].shape == (1, 1, 4, 2)
    assert batch["canvas_ids"].tolist() == [[10, 99, 0, 0]]
    assert batch["canvas_mask"].tolist() == [[1.0, 1.0, 0.0, 0.0]]


def test_context_overflow_is_an_error_not_silent_target_truncation(tmp_path):
    path = tmp_path / "train.jsonl"
    _write_rows(path, [_row()])
    config = _config(path, canvas_length=2, max_encoder_length=3)
    dataset = DiffusionGemmaJSONLDataset(str(path), processor=_Processor(), config=config)
    with pytest.raises(ValueError, match="never silently truncated"):
        dataset[1]


def test_dataset_never_repartitions_and_rejects_same_split_file(tmp_path):
    path = tmp_path / "train.jsonl"
    with pytest.raises(ValueError, match="distinct split files"):
        _config(path, validation_path=str(path)).validate()


def test_real_data_needs_a_processor_and_eval_splits_need_train_data(tmp_path):
    with pytest.raises(ValueError, match="hf_processor_path"):
        DiffusionGemmaDataConfig(train_path=str(tmp_path / "train.jsonl")).validate()
    with pytest.raises(ValueError, match="require train_path"):
        DiffusionGemmaDataConfig(validation_path=str(tmp_path / "valid.jsonl")).validate()


def test_remote_image_urls_are_rejected(tmp_path):
    path = tmp_path / "train.jsonl"
    row = _row()
    row["messages"][0]["content"] = [
        {"type": "image", "image": "https://example.invalid/image.png"}
    ]
    _write_rows(path, [row])
    dataset = DiffusionGemmaJSONLDataset(str(path), processor=_Processor(), config=_config(path))
    with pytest.raises(ValueError, match="local file paths"):
        dataset[0]


def test_assistant_completion_cannot_be_supplied_as_prompt(tmp_path):
    path = tmp_path / "train.jsonl"
    row = _row()
    row["messages"][-1]["role"] = "assistant"
    _write_rows(path, [row])
    with pytest.raises(ValueError, match="end before"):
        DiffusionGemmaJSONLDataset(str(path), processor=_Processor(), config=_config(path))


@pytest.mark.parametrize(
    "example",
    [{"input_ids": [1], "canvas_ids": []}, {"input_ids": [1], "canvas_ids": [1, 2, 3]}],
    ids=["empty", "too-long"],
)
def test_examples_reject_empty_or_too_long_canvases(example):
    with pytest.raises(ValueError, match="1..2"):
        pad_example(example, pad_token_id=0, canvas_length=2)


def test_examples_reject_nonpositive_padding():
    with pytest.raises(ValueError, match="pad_to_multiple_of"):
        pad_example(
            {"input_ids": [1], "canvas_ids": [2]},
            pad_token_id=0,
            canvas_length=2,
            pad_to_multiple_of=0,
        )


def test_examples_flatten_image_tensors_to_images_patches_dim():
    example = pad_example(
        {
            "input_ids": [1],
            "canvas_ids": [2],
            "pixel_values": torch.zeros(2, 1, 4, 3),
            "image_position_ids": torch.zeros(2, 1, 4, 2),
        },
        pad_token_id=0,
        canvas_length=2,
    )
    assert example["pixel_values"].shape == (2, 4, 3)
    assert example["image_position_ids"].dtype == torch.long


def test_mock_data_validates_completion_and_image_configuration():
    with pytest.raises(ValueError, match="completion_length"):
        DiffusionGemmaDataConfig(completion_length=0).validate()
    with pytest.raises(ValueError, match="image token ids"):
        DiffusionGemmaDataConfig(image_patches_per_side=3).validate()


def test_mock_data_builds_deterministic_padded_train_and_validation_splits():
    config = DiffusionGemmaDataConfig(prompt_length=6, completion_length=4, canvas_length=8, seed=8)
    train, valid, test = config.build((0, 0, 0))
    assert len(train) == len(valid) == 1
    assert test is None
    first = train[0]
    assert first["input_ids"].shape == (8,)  # BOS + 6 tokens, left-padded to a multiple of 8
    assert first["attention_mask"].tolist() == [0] + [1] * 7
    assert first["canvas_mask"].tolist() == [1, 1, 1, 1, 0, 0, 0, 0]
    assert torch.equal(first["canvas_ids"], train[0]["canvas_ids"])
    assert torch.equal(train[0]["canvas_ids"], valid[0]["canvas_ids"])
    assert not torch.equal(train[0]["input_ids"], valid[0]["input_ids"])
    assert default_collate([first])["input_ids"].shape == (1, 8)


def test_mock_data_marks_synthetic_image_tokens_and_validates_pooling():
    config = DiffusionGemmaDataConfig(
        prompt_length=4,
        completion_length=2,
        canvas_length=2,
        pad_to_multiple_of=1,
        image_token_id=7,
        boi_token_id=8,
        eoi_token_id=9,
        image_patches_per_side=4,
        patch_size=1,
        pooling_kernel_size=2,
    )
    example = MockDiffusionGemmaDataset(config, size=1, offset=0)[0]
    assert example["mm_token_type_ids"].sum() == 4
    assert example["pixel_values"].shape == (1, 16, 3)
    assert example["image_position_ids"].shape == (1, 16, 2)

    config.image_patches_per_side = 3
    with pytest.raises(ValueError, match="divisible by pooling_kernel_size"):
        MockDiffusionGemmaDataset(config, size=1, offset=0)[0]


def test_real_dataset_rejects_malformed_rows_and_missing_eos(tmp_path):
    class _NoEos(_Processor):
        def __init__(self) -> None:
            super().__init__()
            self.tokenizer.eos_token_id = None

    path = tmp_path / "bad.jsonl"
    _write_rows(path, [{"messages": [], "completion": 12}])
    with pytest.raises(ValueError, match="messages list and completion string"):
        DiffusionGemmaJSONLDataset(str(path), processor=_Processor(), config=_config(path))

    _write_rows(path, [_row("10")])
    with pytest.raises(ValueError, match="EOS token"):
        DiffusionGemmaJSONLDataset(str(path), processor=_NoEos(), config=_config(path))


def test_dataset_appends_eos_and_preserves_original_messages(tmp_path):
    path = tmp_path / "train.jsonl"
    row = _row("10 11")
    _write_rows(path, [row])
    dataset = DiffusionGemmaJSONLDataset(
        str(path), processor=_Processor(), config=_config(path, canvas_length=4)
    )
    assert dataset.targets[0].tolist() == [10, 11, 99]
    assert dataset.rows[0] == row


def test_validate_rejects_nonpositive_lengths_and_bad_canvas_multiple(tmp_path):
    path = tmp_path / "train.jsonl"
    for field in ("canvas_length", "max_encoder_length", "pad_to_multiple_of"):
        config = DiffusionGemmaDataConfig(
            train_path=str(path), hf_processor_path="test", **{field: 0}
        )
        with pytest.raises(ValueError, match="positive"):
            config.validate()
    with pytest.raises(ValueError, match="divisible"):
        DiffusionGemmaDataConfig(canvas_length=3, pad_to_multiple_of=2).validate()


def test_build_uses_processor_and_explicit_splits(monkeypatch, tmp_path):
    import transformers

    paths = [tmp_path / name for name in ("train.jsonl", "valid.jsonl", "test.jsonl")]
    for path in paths:
        _write_rows(path, [_row("10")])
    processor = _Processor()
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda path: processor)
    config = DiffusionGemmaDataConfig(
        train_path=str(paths[0]),
        validation_path=str(paths[1]),
        test_path=str(paths[2]),
        hf_processor_path="processor",
    )
    train, valid, test = config.build((1, 1, 1))
    assert [len(dataset) for dataset in (train, valid, test)] == [1, 1, 1]


def _built_splits(monkeypatch, tmp_path, num_samples):
    import transformers

    paths = [tmp_path / name for name in ("train.jsonl", "valid.jsonl", "test.jsonl")]
    for path in paths:
        _write_rows(path, [_row("10")])  # one block per split
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda path: _Processor())
    config = DiffusionGemmaDataConfig(
        train_path=str(paths[0]),
        validation_path=str(paths[1]),
        test_path=str(paths[2]),
        hf_processor_path="processor",
        canvas_length=8,
    )
    return config.build(num_samples)


@pytest.mark.parametrize("data_sharding", [True, False])
def test_short_split_repeats_up_to_the_requested_samples_for_the_cyclic_sampler(
    monkeypatch, tmp_path, data_sharding
):
    from megatron.training.datasets.data_samplers import MegatronPretrainingRandomSampler

    # One block against eight data-parallel ranks: below one global microbatch.
    train, valid, _ = _built_splits(monkeypatch, tmp_path, (16, None, 8))
    sampler = MegatronPretrainingRandomSampler(
        train,
        total_samples=len(train),
        consumed_samples=0,
        micro_batch_size=1,
        data_parallel_rank=3,
        data_parallel_size=8,
        data_sharding=data_sharding,
    )
    batches = list(sampler)
    assert len(batches) == 2  # 16 samples over 8 ranks
    assert all(train[index]["canvas_ids"][:2].tolist() == [10, 99] for (index,) in batches)
    assert (len(train), len(valid)) == (16, 1)  # full validation (None) reads the split as is


@pytest.mark.parametrize("data_sharding", [True, False])
def test_repeated_split_gives_data_parallel_ranks_different_examples(
    monkeypatch, tmp_path, data_sharding
):
    import transformers

    from megatron.training.datasets.data_samplers import MegatronPretrainingRandomSampler

    path = tmp_path / "train.jsonl"
    _write_rows(path, [_row(str(10 + row)) for row in range(8)])  # eight one-block rows
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda path: _Processor())
    config = DiffusionGemmaDataConfig(
        train_path=str(path), hf_processor_path="processor", canvas_length=8
    )
    train, _, _ = config.build((64, None, None))
    ranks = 8
    indices = [
        [
            index
            for (index,) in MegatronPretrainingRandomSampler(
                train,
                total_samples=len(train),
                consumed_samples=0,
                micro_batch_size=1,
                data_parallel_rank=rank,
                data_parallel_size=ranks,
                data_sharding=data_sharding,
            )
        ]
        for rank in range(ranks)
    ]
    rows = [[int(train[index]["canvas_ids"][0]) - 10 for index in rank] for rank in indices]
    # Each global microbatch takes one sample from every rank.
    distinct = [len({rank[step] for rank in rows}) for step in range(len(rows[0]))]
    assert sum(distinct) / len(distinct) > 4  # eight random draws of eight rows give about 5.3
    counts = torch.bincount(torch.tensor(rows).flatten(), minlength=8)
    assert counts.tolist() == [8] * 8  # every row repeats equally often


def test_splits_are_marked_so_evaluation_uses_its_micro_batch_size(monkeypatch, tmp_path):
    from megatron.core.datasets.utils import Split
    from megatron.training.datasets import data_samplers

    train, valid, test = _built_splits(monkeypatch, tmp_path, (8, 8, 8))
    assert (train.split, valid.split, test.split) == (Split.train, Split.valid, Split.test)
    mock_train, mock_valid, _ = DiffusionGemmaDataConfig().build((1, 1, 0))
    assert (mock_train.split, mock_valid.split) == (Split.train, Split.valid)

    cfg = SimpleNamespace(
        data=SimpleNamespace(
            dataloader=SimpleNamespace(
                dataloader_type="cyclic",
                data_sharding=True,
                num_workers=0,
                pin_memory=False,
                persistent_workers=False,
            ),
            # DiffusionGemma brings its own datasets, so training requires data.dataset to be None.
            dataset=None,
            yields_unpacked_samples=lambda: False,
        ),
        model=SimpleNamespace(
            transformer=SimpleNamespace(
                dynamic_context_parallel=False, sequence_packing_scheduler=None
            )
        ),
        train=SimpleNamespace(micro_batch_size=1),
        # A size the loader can only have taken from the evaluation setting.
        validation=SimpleNamespace(eval_micro_batch_size=2, full_validation=False),
    )
    monkeypatch.setattr(data_samplers, "get_run_config", lambda: cfg)
    monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_world_size", lambda: 1)
    sizes = [
        data_samplers.build_pretraining_data_loader(dataset, 0).batch_sampler.micro_batch_size
        for dataset in (train, valid, test)
    ]
    assert sizes == [1, 2, 2]


def test_provider_builds_on_every_rank():
    provider = diffusion_gemma_datasets_provider(DiffusionGemmaDataConfig(completion_length=4))
    assert provider.is_distributed is True
    train, valid, test = provider((3, 2, 0), vp_stage=None)
    assert (len(train), len(valid), test) == (3, 2, None)


def test_max_sequence_length_covers_the_padded_encoder_and_both_canvases():
    assert DiffusionGemmaDataConfig(prompt_length=8192).max_sequence_length() == 8200 + 512
    images = DiffusionGemmaDataConfig(
        prompt_length=6,
        canvas_length=8,
        image_token_id=7,
        boi_token_id=8,
        eoi_token_id=9,
        image_patches_per_side=6,
        pooling_kernel_size=3,
    )
    assert images.max_sequence_length() == 16 + 16  # 1 + 6 + 2 + 4 = 13 -> 16
    real = DiffusionGemmaDataConfig(
        train_path="t.jsonl", hf_processor_path="p", max_encoder_length=100
    )
    assert real.max_sequence_length() == 104 + 512
