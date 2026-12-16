# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Direct-HF dataset epochs through the native provider and loader."""

import json
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset  # type: ignore[import-untyped]

from megatron.bridge.data.builders.direct_hf_sft import (
    DirectHFSFTDatasetBuilder,
    DirectHFSFTDatasetConfig,
)
from megatron.bridge.data.sft_processing import PromptCompletionSFTPreprocessingConfig
from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
from megatron.bridge.data.utils import get_dataset_provider
from megatron.core.fusions.fused_softmax import FusedScaleMaskSoftmax
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.utils import attention_mask_func
from megatron.training.config import DataConfig, DataloaderConfig
from megatron.training.datasets import data_samplers
from megatron.training.datasets.providers import call_dataset_provider


@pytest.mark.parametrize(
    "template_kind",
    [
        "metadata",
        "metadata_override",
        "named",
        "processor",
        "processor_named",
        "processor_override",
    ],
)
def test_direct_hf_chat_builder_preserves_selected_template(tmp_path, template_kind):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import CLIPImageProcessor, LlavaProcessor, PreTrainedTokenizerFast

    from megatron.bridge.data.base import DatasetBuildContext
    from megatron.bridge.data.conversation_processing import (
        get_processor_tokenizer,
        is_text_only_chat_example,
    )
    from megatron.core.tokenizers.text.text_tokenizer import MegatronTokenizerText

    template = (
        "{% for message in messages %}{% if message['role'] == 'assistant' %}"
        "{% generation %}{{ message['content'] }}{% endgeneration %}"
        "{% else %}{{ message['content'] + ' ' }}{% endif %}{% endfor %}"
    )
    tool_template = template.replace("{% generation %}", "{% generation %}{{ 'tool ' }}")
    selected = (
        {"default": template, "tool_use": tool_template}
        if template_kind == "named"
        else (
            "{{ 'wrong template' }}"
            if template_kind in {"metadata_override", "processor_override"}
            else None
        )
    )
    backend = Tokenizer(
        models.WordLevel({"[UNK]": 0, "hello": 1, "answer": 2, "tool": 3}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    raw = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[UNK]", chat_template=selected
    )
    tokenizer_path = tmp_path / "tokenizer"
    raw.save_pretrained(tokenizer_path)
    metadata = {"library": "huggingface"}
    if template_kind != "named":
        metadata["chat_template"] = template
    wrapper = MegatronTokenizerText(str(tokenizer_path), metadata)
    if template_kind.startswith("processor"):
        wrapper = LlavaProcessor(
            image_processor=CLIPImageProcessor(),
            tokenizer=raw,
            chat_template=(
                {"default": template, "tool_use": tool_template}
                if template_kind == "processor_named"
                else template
            ),
        )
    conversation = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "answer"},
    ]
    tool_schema = [
        {
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
        }
    ]
    rows = [
        {"messages": conversation},
        {"messages": conversation, "tools": []},
        {"messages": conversation, "tools": tool_schema},
    ]
    if template_kind == "named":
        rows[0].update(images=[], videos=[], audio_paths=[])
        assert is_text_only_chat_example(rows[0])
        assert not is_text_only_chat_example({**rows[0], "images": ["image.png"]})
    source = tmp_path / "chat.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)) + "\n")
    config = DirectHFSFTDatasetConfig(
        seq_length=8,
        source=HFDatasetSourceConfig(
            path_or_dataset="json", split="train", load_kwargs={"data_files": str(source)}
        ),
        do_validation=False,
        do_test=False,
    )
    context = DatasetBuildContext(3, 0, 0, tokenizer=wrapper)
    train, _, _ = get_dataset_provider(config)(
        context.sample_counts, config, native_context=context
    )
    batch = train.collate_fn([train[index] for index in range(3)])
    softmax = FusedScaleMaskSoftmax(
        input_in_fp16=False,
        input_in_bf16=False,
        attn_mask_type=AttnMaskType.causal,
        scaled_masked_softmax_fusion=False,
        mask_func=attention_mask_func,
        softmax_in_fp32=True,
        scale=None,
    )
    scores = torch.zeros(3, 1, 8, 8, device="cuda")
    mask = batch.get("attention_mask")
    probabilities = softmax(scores, None if mask is None else mask.cuda())
    expected_causal = torch.ones(8, 8, device="cuda").tril()
    expected_causal /= expected_causal.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(probabilities, expected_causal.expand_as(probabilities))
    samples = [train[index] for index in range(3)]
    standalone, _, _ = DirectHFSFTDatasetBuilder(replace(config, pad_to_max_length=True)).build(
        context
    )
    standalone_mask = standalone.collate_fn(samples)["attention_mask"]
    assert standalone_mask.dtype == torch.long and standalone_mask.shape == (3, 8)
    config.skip_getting_attention_mask_from_dataset = False
    assert torch.equal(train.collate_fn(samples)["attention_mask"], standalone_mask)
    raw = get_processor_tokenizer(wrapper)
    for index, row in enumerate(rows):
        expected = raw.apply_chat_template(
            conversation,
            tools=row.get("tools"),
            chat_template=template if template_kind != "named" else None,
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )
        length = len(expected["input_ids"])
        assert batch["tokens"][index, :length].tolist() == expected["input_ids"]
        assert batch["labels"][index, : length - 1].tolist() == expected["input_ids"][1:]
        assert batch["loss_mask"][index, : length - 1].tolist() == expected["assistant_masks"][1:]
        assert batch["loss_mask"][index, length - 1 :].sum() == 0
    assert raw.chat_template == selected


def _collate_ids(rows):
    return {"ids": [row["prompt"] for row in rows]}


def _rows(loader):
    return [row for batch in loader for row in batch["ids"]]


@pytest.fixture
def direct_hf_data(tmp_path, monkeypatch, run_config):
    path = tmp_path / "rows.parquet"
    Dataset.from_dict({"prompt": list("ABCD"), "completion": ["answer"] * 4}).to_parquet(str(path))
    source = HFDatasetSourceConfig(
        path_or_dataset="parquet", split="train", load_kwargs={"data_files": str(path)}
    )
    data = DataConfig(
        dataset=DirectHFSFTDatasetConfig(
            seq_length=16,
            source=source,
            validation_source=source,
            test_source=source,
            preprocessing=PromptCompletionSFTPreprocessingConfig(),
        ),
        dataloader=DataloaderConfig(dataloader_type="cyclic", num_workers=0, pin_memory=False),
    )
    monkeypatch.setattr(
        "megatron.training.global_vars.get_tokenizer", lambda: SimpleNamespace(pad_token_id=0)
    )
    run_config.data = data
    run_config.train.micro_batch_size = 1
    run_config.validation.eval_micro_batch_size = 1
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", lambda: None)
    monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_world_size", lambda: 1)

    def build(counts, *, built=True):
        datasets = call_dataset_provider(
            counts,
            data_config=data,
            built_on_rank=lambda **kwargs: built,
            provider=get_dataset_provider(data.dataset),
        )
        for dataset in datasets:
            if dataset is not None:
                dataset.collate_fn = _collate_ids
        return datasets

    return data, build


@pytest.fixture
def tokenized_direct_hf_data(direct_hf_data, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "answer": 1}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[UNK]", eos_token="[EOS]"
    )
    monkeypatch.setattr("megatron.training.global_vars.get_tokenizer", lambda: tokenizer)
    data, _ = direct_hf_data
    data.dataset.seq_length = 4096
    return data


@pytest.mark.parametrize(
    "vlm,pp,variable_pp,ep,fixed,graphs,expected",
    [
        (True, 1, False, 1, False, "none", (128, 256)),
        (True, 2, False, 1, False, "none", (4096, 4096)),
        (True, 2, True, 1, False, "none", (128, 256)),
        (True, 1, False, 2, False, "none", (4096, 4096)),
        (True, 1, False, 1, True, "none", (4096, 4096)),
        (True, 1, False, 1, False, "full_iteration", (4096, 4096)),
        (False, 1, False, 1, False, "none", (4096, 4096)),
    ],
)
def test_direct_hf_batch_width(
    tokenized_direct_hf_data,
    run_config,
    monkeypatch,
    vlm,
    pp,
    variable_pp,
    ep,
    fixed,
    graphs,
    expected,
):
    from megatron.training.datasets import providers
    from megatron.training.forward_steps import llm_step, vlm_step

    data = tokenized_direct_hf_data
    config = data.dataset
    config.pad_to_max_length = fixed
    transformer = run_config.model.transformer
    transformer.variable_seq_lengths = variable_pp
    transformer.pipeline_model_parallel_size = pp
    transformer.expert_model_parallel_size = ep
    transformer.cuda_graph_impl = graphs
    monkeypatch.setattr(providers.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(providers, "is_dataset_built_on_rank", lambda **kw: True)

    step = vlm_step.forward_step if vlm else llm_step.forward_step
    provider = providers.bind_recipe_dataset_provider(
        get_dataset_provider(config), type(config), data, step
    )
    train, _, _ = provider([4, 0, 0])
    for words, width in zip((1, 130), expected):
        rows = [dict(train[i], completion=" ".join(["answer"] * words)) for i in range(4)]
        batch = train.collate_fn(rows)
        assert (
            batch["tokens"].shape == batch["labels"].shape == batch["loss_mask"].shape == (4, width)
        )
    assert config.pad_to_max_length == fixed


@pytest.mark.parametrize("tp,expected_width", [(1, 4096), (2, 128)])
def test_direct_hf_expert_tp_batch_width(tokenized_direct_hf_data, run_config, tp, expected_width):
    from megatron.core import parallel_state as mpu
    from megatron.training.datasets.providers import bind_recipe_dataset_provider
    from megatron.training.forward_steps import vlm_step
    from tests.unit_tests.test_utilities import Utils

    if Utils.world_size % 2:
        pytest.skip("requires a two-rank expert tensor-parallel group")
    Utils.initialize_model_parallel(tensor_model_parallel_size=tp, expert_tensor_parallel_size=2)
    try:
        data = tokenized_direct_hf_data
        transformer = run_config.model.transformer
        transformer.tensor_model_parallel_size = tp
        transformer.expert_tensor_parallel_size = 2
        transformer.num_moe_experts = 4
        transformer.moe_token_dispatcher_type = "allgather"
        provider = bind_recipe_dataset_provider(
            get_dataset_provider(data.dataset), type(data.dataset), data, vlm_step.forward_step
        )
        train, _, _ = provider([4, 0, 0])
        expert_group = mpu.get_expert_tensor_parallel_group()
        iterator = None
        if train is not None:
            # At TP=1 the two readers would independently round to 128 and 256.
            words = 1 if expert_group.rank() == 0 else 130
            row = dict(train[0], completion=" ".join(["answer"] * words))
            iterator = iter([train.collate_fn([row])])
        batch = vlm_step.get_batch(
            iterator,
            pre_process=True,
            post_process=True,
            use_mtp=False,
            tp_group=mpu.get_tensor_model_parallel_group(),
        )
        # Gather just the widths so a regression fails without hanging in the dispatcher.
        width = torch.tensor([batch["input_ids"].shape[1]], device="cuda")
        widths = torch.empty(2, dtype=width.dtype, device="cuda")
        torch.distributed.all_gather_into_tensor(widths, width, group=expert_group)
        assert widths.tolist() == [expected_width, expected_width]
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("kind", [None, "single", "cyclic"])
@pytest.mark.parametrize("train_samples", [2, 8])
def test_direct_hf_lengths_follow_native_loader(direct_hf_data, kind, train_samples):
    data, build = direct_hf_data
    data.dataloader.dataloader_type = kind
    counts = [train_samples, 6, 2]
    datasets = build(counts)
    for dataset, requested in zip(datasets, counts):
        loader = data_samplers.build_pretraining_data_loader(dataset, 0)
        if kind == "cyclic":
            assert len(dataset) == 4
            assert Counter(_rows(loader)) == Counter("ABCD")
        else:
            assert len(dataset) == requested
            assert _rows(loader) == (list("ABCD") * 2)[:requested]


@pytest.mark.parametrize("data_sharding", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_direct_hf_cyclic_dp_epochs_and_resume(direct_hf_data, monkeypatch, data_sharding, lazy):
    data, build = direct_hf_data
    data.dataset.lazy_examples = lazy
    data.dataloader.data_sharding = data_sharding
    train, _, _ = build([8, 0, 0])
    monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_world_size", lambda: 2)
    epochs = []
    for rank in (0, 1):
        monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_rank", lambda: rank)
        loader = data_samplers.build_pretraining_data_loader(train, 0)
        first = _rows(loader)
        second = _rows(loader)
        assert len(first) == len(second) == 2
        assert loader.batch_sampler.epoch == 1
        resumed = data_samplers.build_pretraining_data_loader(train, 2)
        assert _rows(resumed) + _rows(resumed) == first[1:] + second
        boundary = data_samplers.build_pretraining_data_loader(train, 4)
        assert _rows(boundary) == second
        epochs.append((first, second))
    for epoch in (0, 1):
        assert set(epochs[0][epoch]).isdisjoint(epochs[1][epoch])
        assert Counter(epochs[0][epoch] + epochs[1][epoch]) == Counter("ABCD")


@pytest.mark.parametrize("kind", ["single", "cyclic"])
def test_direct_hf_full_validation_and_disabled_splits(direct_hf_data, run_config, kind):
    data, build = direct_hf_data
    data.dataloader.dataloader_type = kind
    run_config.validation.full_validation = True
    train, valid, test = build([8, None, 0])
    assert len(train) == (4 if kind == "cyclic" else 8)
    assert len(valid) == 4 and test is None
    loader = data_samplers.build_pretraining_data_loader(valid, 0)
    assert isinstance(loader.batch_sampler, data_samplers.MegatronFullValidationSampler)
    assert _rows(loader) == list("ABCD")
    assert build([0, 0, 0]) == (None, None, None)
    data.dataset.do_validation = data.dataset.do_test = False
    assert build([0, None, None]) == (None, None, None)
    assert build([8, 0, 0], built=False) == (None, None, None)


def test_direct_hf_epoch_counts_prepared_blend_entries(direct_hf_data):
    data, build = direct_hf_data
    data.dataset.source = [data.dataset.source, data.dataset.source]
    data.dataset.source_weights = [1.0, 0.5]
    train, _, _ = build([20, 0, 0])
    assert len(train) == 6  # Four rows plus two intentional blend repetitions.
    rows = _rows(data_samplers.build_pretraining_data_loader(train, 0))
    assert len(rows) == 6 and set(rows) == set("ABCD")
