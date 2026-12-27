# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data/datasets/gpt_sft.py
# Source license: Apache-2.0.
# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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

import json
import logging
import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Mapping

import datasets
import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import Dataset

from megatron.bridge.data.datasets.utils import (
    _chat_preprocess,
    _get_samples_mapping,
    _JSONLMemMapDataset,
    _OnlineSampleMapping,
    _preprocess,
    _tokenize,
)
from megatron.bridge.data.packing.global_batch import (
    build_unpacked_sequence_sample,
    fold_alignment_padding,
)
from megatron.bridge.data.packing.in_batch import build_mcore_thd_sequence_batch_from_rows
from megatron.bridge.data.sft_processing import (
    PromptCompletionSFTPreprocessingConfig,
    sft_example_metadata,
    tokenize_prompt_completion_example,
)
from megatron.bridge.data.token_utils import extract_skipped_token_ids
from megatron.core.tokenizers.base_tokenizer import MegatronTokenizerBase as MegatronTokenizer

DEFAULT_NEMO_CACHE_HOME = Path.home() / ".cache" / "nemo"
NEMO_CACHE_HOME = Path(os.getenv("NEMO_HOME", DEFAULT_NEMO_CACHE_HOME))
DEFAULT_NEMO_DATASETS_CACHE = NEMO_CACHE_HOME / "datasets"
NEMO_DATASETS_CACHE = Path(os.getenv("NEMO_DATASETS_CACHE", DEFAULT_NEMO_DATASETS_CACHE))
DEFAULT_NEMO_MODELS_CACHE = NEMO_CACHE_HOME / "models"
NEMO_MODELS_CACHE = Path(os.getenv("NEMO_MODELS_CACHE", DEFAULT_NEMO_MODELS_CACHE))

logger = logging.getLogger(__name__)

# hack to avoid the "not enough disk space" error in some slurm cluster
datasets.builder.has_sufficient_disk_space = lambda needed_bytes, directory=".": True

PREFIX_STR = "\x00"  # the prefix string used in the tokenizer to deal with the added empty token for some of the tokenizers

__idx_version__ = "0.2"  # index file version
__idx_suffix__ = "idx"  # index file suffix


def get_dataset_root(name: str) -> Path:
    """
    Returns the root directory for NeMo datasets, creating it if it doesn't exist.

    Args:
        name (str): The name of the dataset, used to create a subdirectory within the NeMo datasets cache.

    Returns:
        Path: The path to the dataset's root directory.
    """
    output = Path(NEMO_DATASETS_CACHE) / name
    try:
        # Shared filesystems can expose stale parent-dir state despite exist_ok=True.
        output.mkdir(parents=True, exist_ok=True)
    except (FileExistsError, FileNotFoundError):
        pass

    return output


class GPTSFTDataset(Dataset):
    """ """

    def __init__(
        self,
        file_path: str,
        tokenizer: MegatronTokenizer,
        max_seq_length: int = 1024,
        min_seq_length: int = 1,
        pad_seq_length_to_mult: int = 16,
        add_bos: bool = False,
        add_eos: bool = True,
        add_sep: bool = False,
        sep_id: int = None,
        max_num_samples: int = None,
        seed: int = 1234,
        label_key: str = "answer",
        answer_only_loss: bool = True,
        truncation_field: str = "text",
        pad_to_max_length: bool = False,  # (@adithyare) allows for much faster training especially in PEFT settings.
        index_mapping_dir: str = None,
        prompt_template: str = None,
        virtual_tokens: int = 0,
        tokens_to_generate: int = 0,
        memmap_workers: int | None = None,
        hf_dataset: bool = False,
        global_sample_mapping: bool = False,
        truncation_method: str = "right",
        special_tokens: (
            Mapping[str, str] | None
        ) = None,  # special tokens, a dictory of {token_type: token}
        is_test: bool = False,
        output_original_text: bool = False,
        ceil_to_power_2: bool = False,
        get_attention_mask_from_fusion: bool = True,
        prompt_completion_config: PromptCompletionSFTPreprocessingConfig | None = None,
        enable_in_batch_packing: bool = False,
        in_batch_packing_pad_to_multiple_of: int = 1,
        return_padding_mask: bool = False,
        enable_global_batch_packing: bool = False,
        global_batch_packing_pad_to_multiple_of: int = 1,
        fold_alignment_padding: bool = False,
    ):
        """
        file_path: Path to a JSONL GPT supervised fine-tuning dataset.
            Data is formatted as multiple JSON lines with each line formatted as follows:
            {
                'input': 'John von Neumann\nVon Neumann made fundamental contributions ...
                    Q: What did the math of artificial viscosity do?',
                'output': 'smoothed the shock transition without sacrificing basic physics'
            }
        tokenizer: Tokenizer for the dataset. Instance of a class that inherits MegatronTokenizer (ex: SentencePiece).
        max_seq_length (int): maximum sequence length for each dataset examples.
            Examples will either be truncated to fit this length or dropped if they cannot be truncated.
        min_seq_length (int): min length of each data example in the dataset.
            Data examples will be dropped if they do not meet the min length requirements.
        add_bos (bool): Whether to add a beginning of sentence token to each data example
        add_eos (bool): Whether to add an end of sentence token to each data example
        add_sep (bool): Whether to add a separation token to each data example (goes between prompt and answer)
        tokens_to_generate (int): (inference only) Number of tokens to generate during inference
        seed: Random seed for data shuffling.
        max_num_samples: Maximum number of samples to load.
            This can be > dataset length if you want to oversample data. If None, all samples will be loaded.
        label_key: Key to use for the label in your JSONL file
        answer_only_loss: If True, will compute the loss only on the answer part of the input.
            If False, will compute the loss on the entire input.
        truncation_field: Field to use for truncation. (Options: keys in prompt_template).
            Field to be used for truncation if the combined length exceeds the max sequence length.
        pad_to_max_length: Whether to pad the input to the max sequence length.
            If False, will pad to the max length of the current batch.
        return_padding_mask: Emit a boolean token-validity mask for MoE routing.
            True entries identify padding, independently of the supervision mask.
        index_mapping_dir: Directory to save the index mapping to.
            If None, will write to the same folder as the dataset.
        prompt_template: Prompt template to inject via an fstring.
            Formatted like Q: {context_key}\n\nA: {label_key}
        hf_dataset: Whether to load the json file with the HuggingFace dataset.
            Otherwise, will load the jsonl file with the JSONLMemMapDataset.
        global_sample_mapping: Whether to shuffle all data together, or shuffle the dataset within each epoch
        truncation_method: Truncation from which position. Options: ['left', 'right']
        special_tokens: special tokens for the chat prompts, a dictionary of {token_type: token}.
            Default: {
                'system_turn_start': '<extra_id_0>',
                'turn_start': '<extra_id_1>',
                'label_start': '<extra_id_2>',
                'end_of_turn': '\n',
                'end_of_name': '\n'
            }
        is_test: Whether this dataset is the test split.
        output_original_text (bool): if true, will keep the original text in the output alongside the tokenized ids.
        get_attention_mask_from_fusion (bool): if true, lets attention kernel handle creation of causal mask instead
            of adding it to the batch dict.
        prompt_completion_config: Explicit paired-text preprocessing that replaces
            the legacy prompt-template settings when set.
        enable_in_batch_packing: Whether to concatenate the logical microbatch into
            one physical THD row during collation.
        in_batch_packing_pad_to_multiple_of: Per-sequence alignment multiple used
            by in-batch packing for context and sequence parallelism.
        enable_global_batch_packing: Whether to yield one unpacked sample per row
            for Megatron-Core's online sequence-packing scheduler instead of a batch.
        global_batch_packing_pad_to_multiple_of: Per-sequence alignment multiple
            used by global-batch packing for context and sequence parallelism.
        fold_alignment_padding: Whether to report each row's alignment padding as
            part of the sequence (still loss-masked) so packed bins carry no padding
            between sequences; see ``megatron.bridge.data.packing.global_batch.fold_alignment_padding``.
        """
        self.tokenizer = tokenizer
        self.file_path = file_path
        self.max_seq_length = max_seq_length
        self.min_seq_length = min_seq_length
        self.pad_seq_length_to_mult = pad_seq_length_to_mult
        self.add_bos = add_bos
        self.add_eos = add_eos
        self.add_sep = add_sep
        self.sep_id = sep_id
        self.max_num_samples = max_num_samples
        self.seed = seed
        self.label_key = label_key
        self.answer_only_loss = answer_only_loss
        self.truncation_fields = truncation_field.split(",") if truncation_field is not None else []
        self.pad_to_max_length = pad_to_max_length
        self.return_padding_mask = return_padding_mask
        self.index_mapping_dir = index_mapping_dir
        self.prompt_template = prompt_template
        self.virtual_tokens = virtual_tokens
        self.tokens_to_generate = tokens_to_generate
        self.memmap_workers = memmap_workers
        self.hf_dataset = hf_dataset
        self.global_sample_mapping = global_sample_mapping
        self.truncation_method = truncation_method
        self.is_test = is_test
        self.output_original_text = output_original_text
        self.ceil_to_power_2 = ceil_to_power_2
        self.get_attention_mask_from_fusion = get_attention_mask_from_fusion
        self.prompt_completion_config = prompt_completion_config
        self.enable_in_batch_packing = enable_in_batch_packing
        self.in_batch_packing_pad_to_multiple_of = in_batch_packing_pad_to_multiple_of
        self.enable_global_batch_packing = enable_global_batch_packing
        self.global_batch_packing_pad_to_multiple_of = global_batch_packing_pad_to_multiple_of
        self.fold_alignment_padding = fold_alignment_padding
        if self.enable_global_batch_packing and self.enable_in_batch_packing:
            raise ValueError(
                "enable_global_batch_packing and enable_in_batch_packing are mutually exclusive."
            )
        if self.global_batch_packing_pad_to_multiple_of <= 0:
            raise ValueError("global_batch_packing_pad_to_multiple_of must be greater than 0.")
        if self.in_batch_packing_pad_to_multiple_of <= 0:
            raise ValueError("in_batch_packing_pad_to_multiple_of must be greater than 0.")
        if self.enable_in_batch_packing and not self.get_attention_mask_from_fusion:
            raise ValueError("In-batch packing requires get_attention_mask_from_fusion=True.")
        if self.prompt_completion_config is not None:
            self.prompt_completion_config.validate()

        if special_tokens is None:
            self.special_tokens = {
                "system_turn_start": "<extra_id_0>",
                "turn_start": "<extra_id_1>",
                "label_start": "<extra_id_2>",
                "end_of_turn": "\n",
                "end_of_name": "\n",
            }
        else:
            self.special_tokens = special_tokens

        self._load_dataset()

        # Validate prompt template
        self._maybe_validate_prompt_template()

        # Will be None after this call if `max_num_samples` is None
        self._build_samples_mapping()

    def _load_dataset(self):
        if self.hf_dataset:
            self.indexed_dataset = load_dataset(
                "json",
                data_files=self.file_path,
                cache_dir=self.index_mapping_dir,
                num_proc=self.memmap_workers,
                split="train",
            )
        else:
            self.indexed_dataset = _JSONLMemMapDataset(
                dataset_paths=[self.file_path],
                tokenizer=None,
                header_lines=0,
                index_mapping_dir=self.index_mapping_dir,
                workers=self.memmap_workers,
            )

    def _maybe_validate_prompt_template(self):
        if self.prompt_completion_config is not None:
            return
        assert (
            self.prompt_template is not None
        ), f"we need prompt_template to combine contexts and label {self.label_key}"
        # When providing things like newlines in the prompt template via the CLI, they are escaped.
        # This line unescapes them.
        self.prompt_template = self.prompt_template.encode("utf-8").decode("unicode_escape")
        self.prompt_template_keys = re.findall(r"{(.*?)}", self.prompt_template)

        label_placeholder = f"{{{self.label_key}}}"
        assert (
            self.prompt_template[-len(label_placeholder) :] == label_placeholder
        ), f"{label_placeholder} must be at the end of prompt_template."

        # Legacy checkpoints has self.truncation_fields = ['context']
        # and self.prompt_template_keys = ['input', 'output']
        if len(self.truncation_fields) > 0:
            if self.prompt_template_keys[0] == "input" and self.truncation_fields[0] == "context":
                self.truncation_fields[0] = self.prompt_template_keys[0]

        assert set(self.truncation_fields).issubset(
            self.prompt_template_keys
        ), f"truncation_fields {self.truncation_fields} must in {self.prompt_template_keys}"

    def _build_samples_mapping(self):
        if self.max_num_samples is not None:
            osm = (
                _OnlineSampleMapping(
                    dataset_size=len(self.indexed_dataset),
                    num_samples=self.max_num_samples,
                    seed=self.seed,
                )
                if not self.global_sample_mapping
                else None
            )
            self.samples_mapping = _get_samples_mapping(
                indexed_dataset=self.indexed_dataset,
                data_prefix=self.file_path,
                num_epochs=None,
                max_num_samples=self.max_num_samples,
                max_seq_length=self.max_seq_length - 2,
                short_seq_prob=0,
                seed=self.seed,
                name=self.file_path.split("/")[-1],
                binary_head=False,
                index_mapping_dir=self.index_mapping_dir,
                samples_mapping=osm,
            )
            if self.global_sample_mapping:
                self.samples_mapping = self.samples_mapping[: self.max_num_samples]
        else:
            self.samples_mapping = None

    def __len__(self):
        """Return the total number of samples in this dataset."""
        if self.max_num_samples is None:
            return len(self.indexed_dataset)
        else:
            return len(self.samples_mapping)

    def __getitem__(self, idx):
        if isinstance(idx, np.int64):
            idx = idx.item()

        auto_gen_idx = idx < 0
        if self.samples_mapping is not None:
            assert idx < len(self.samples_mapping)
            idx, _, _ = self.samples_mapping[idx]
            if isinstance(idx, (np.uint32, np.int64)):
                idx = idx.item()

        assert idx < len(self.indexed_dataset)
        # idx may < 0 because we pad_samples_to_global_batch_size, e.g. id = -1
        if idx < 0:
            idx = len(self) + idx
            auto_gen_idx = True
        try:
            example = self.indexed_dataset[idx]
            if auto_gen_idx:
                example["__AUTOGENERATED__"] = True
        except Exception as e:
            logger.error(f"Error while loading example {idx} from dataset {self.file_path}")
            raise e
        return self._process_example(example)

    def _separate_template(self, prompt_template_values: list[str]):
        """
        Combine contexts and label based on prompt_template into a list of strings and a list of keys.

        Args:
            prompt_template_values (list[str]): the list of context and label strings
                extrated from jsonl file with prompt_template_keys.

        Returns:
            template_strings (list[str]): separated prompt_template with contexts/label
                placeholder filled with corresponding strings
            template_strings_keys (list[str]): strings point to placeholder keys or <template>

        Examples:
            prompt_template = 'Context:  {context} Question: {question} Answer: {label}'
            prompt_template_values = ['xxx', 'yyy', 'zzz']

            # tokenizer.space_sensitive = True
            template_strings = ['Context:', '  xxx', ' Question:', ' yyy', ' Answer:', ' zzz']

            # tokenizer.space_sensitive = False
            template_strings = ['Context:', ' xxx', 'Question:', 'yyy', 'Answer:', 'zzz']

            template_strings_keys = ['<template>', 'context', '<template>', 'question', '<template>', 'label']
        """
        placeholders = [f"{{{k}}}" for k in self.prompt_template_keys]

        # placeholder to string
        ph_to_s = {ph: s for ph, s in zip(placeholders, prompt_template_values)}
        # placeholder to key
        ph_to_k = {ph: k for ph, k in zip(placeholders, self.prompt_template_keys)}

        # separate prompt_template based on '<space>{placeholder}'
        # examples:
        #   self.prompt_template = "Context:{context}  Passage: {passage}\n\nQuestion:{question} {label}"
        #   template_with_placeholder_separated = [
        #       'Context:', '{context}', '  Passage:', ' {passage}', '\n\nQuestion:', '{question}', ' {label}'
        #   ]
        template_with_placeholder_separated = re.split("( *?{.+?})", self.prompt_template)
        template_with_placeholder_separated = [
            s for s in template_with_placeholder_separated if len(s) > 0
        ]

        # remove space if we have leading space and tokenizer is not space_sensitive
        # space_sensitive = True : tokenizer.text_to_tokens('A{num_spaces}B') = (
        #   tokenizer.text_to_tokens('A') + tokenizer.text_to_tokens('{num_spaces}B'
        # )
        # space_sensitive = False: tokenizer.text_to_tokens('A{num_spaces}B') = (
        # tokenizer.text_to_tokens('A') + tokenizer.text_to_tokens('{num_spaces-1}B'
        # )
        space_sensitive = getattr(self.tokenizer, "space_sensitive", False)
        template_with_space_reduced = [
            s[1:] if not space_sensitive and s[0] == " " else s
            for s in template_with_placeholder_separated
        ]

        # convert placeholder to the corresponding string (preserve left spaces) and key
        template_strings, template_strings_keys = [], []
        for t in template_with_space_reduced:
            placeholder = t.lstrip(" ")
            left_spaces = " " * (len(t) - len(placeholder))
            template_strings.append(left_spaces + ph_to_s.get(placeholder, placeholder))
            template_strings_keys.append(ph_to_k.get(placeholder, "<template>"))

        return template_strings, template_strings_keys

    def _multiple_truncation(self, template_ids: list[list[int]], template_ids_keys: list[str]):
        """
        Calculate total tokens and truncate multiple contexts in truncation_fields.

        Args:
            template_ids (list[list[int]]): the list of separate prompt_template ids.
            template_ids_keys (list[str]): the list of placeholder keys or <template>
                (used to check key in truncation_fields).

        Returns:
            context_ids (list[int]): all context ids.
            label_ids (list[int]): all label ids.
        """
        context_ids = template_ids[:-1]
        label_ids = template_ids[-1]
        total_ids = (
            self.virtual_tokens
            + sum(len(ids) for ids in context_ids)
            + max(len(label_ids), self.tokens_to_generate)
            + self.add_bos
            + self.add_sep
            + self.add_eos  # Only training need to consider eos token
        )

        if total_ids > self.max_seq_length:
            truncation_length_total = total_ids - self.max_seq_length
            num_fields = sum(key in self.truncation_fields for key in template_ids_keys)
            if num_fields > 0:
                # sorted equal divide length to each field
                # examples:
                #   truncation_length_total = 3
                #   num_fields = 11
                #   truncation_length_list = [3,4,4]
                truncation_length_list = [
                    truncation_length_total // num_fields
                    + (1 if i < truncation_length_total % num_fields else 0)
                    for i in range(num_fields)[::-1]
                ]

                for i, (ids, key) in enumerate(zip(template_ids, template_ids_keys)):
                    if key in self.truncation_fields:
                        truncation_length = truncation_length_list.pop()
                        if len(ids) < truncation_length:
                            logger.warning(f"{key} is not long enough to truncate.")
                            truncation_length = len(ids)

                        truncation_length_total -= truncation_length
                        template_ids[i] = self._truncation(ids, len(ids) - truncation_length)

            if truncation_length_total > 0:
                template_ids_lengths = [len(ids) for ids in template_ids]
                if self.truncation_method == "left":
                    iters = range(0, len(template_ids_lengths), 1)
                elif self.truncation_method == "right":
                    iters = range(len(template_ids_lengths) - 1, -1, -1)
                    # We need to truncate more to let context_ids + tokens_to_generate < self.max_seq_length
                    truncation_length_total += min(len(label_ids), self.tokens_to_generate)
                else:
                    raise ValueError(f"{self.truncation_method} is not supported")

                # Iterate all lengths of template_ids.
                for i in iters:
                    if template_ids_lengths[i] >= truncation_length_total:
                        template_ids_lengths[i] -= truncation_length_total
                        template_ids[i] = self._truncation(template_ids[i], template_ids_lengths[i])
                        break
                    else:
                        truncation_length_total -= template_ids_lengths[i]
                        template_ids_lengths[i] = 0
                        template_ids[i] = self._truncation(template_ids[i], template_ids_lengths[i])

        context_ids = [i for ids in template_ids[:-1] for i in ids]
        label_ids = template_ids[-1]
        return context_ids, label_ids

    def _truncation(self, ids, expect_length):
        if expect_length == 0:
            return []
        elif self.truncation_method == "left":
            return ids[-expect_length:]
        elif self.truncation_method == "right":
            return ids[:expect_length]
        else:
            raise ValueError(f"{self.truncation_method} is not supported")

    def _process_example(self, example):
        """
        Create an example by concatenating text and answer.
        Truncation is carried out when needed, but it is performed only on the prompt side.
        BOS, EOS, and SEP, are added if specified.
        """
        if self.prompt_completion_config is not None:
            prefix_token_ids = [self.tokenizer.eos_id] * self.virtual_tokens
            tokenized = tokenize_prompt_completion_example(
                example,
                self.tokenizer,
                self.prompt_completion_config,
                max_length=self.max_seq_length,
                skipped_tokens=extract_skipped_token_ids(self.tokenizer),
                allow_missing_completion=self.is_test,
                prefix_token_ids=prefix_token_ids,
                minimum_completion_length=self.tokens_to_generate,
                sep_token_id=getattr(self, "sep_id", None),
            )
            input_ids = tokenized.input_ids.tolist()
            context_ids = tokenized.prompt_ids.tolist()
            answer_ids = tokenized.completion_ids.tolist()
            metadata = sft_example_metadata(example, self.prompt_completion_config)
            if self.output_original_text:
                for key in (
                    self.prompt_completion_config.prompt_column,
                    self.prompt_completion_config.completion_column,
                ):
                    if key in example:
                        metadata[key] = example[key]
            return {
                "input_ids": input_ids,
                "loss_mask": tokenized.loss_mask.tolist(),
                "answer_start_idx": len(context_ids),
                "context_ids": context_ids,
                "context_length": len(context_ids),
                "answer_ids": answer_ids,
                "metadata": metadata,
                "token_count": len(input_ids),
            }

        prompt_template_values = []
        for c in self.prompt_template_keys:
            try:
                prompt_template_values.append(example[c].strip(" "))
            except KeyError as e:
                if c == self.label_key and self.is_test:
                    # allow missing label during testing,
                    # if user only wants to do inference without calculating metrics
                    prompt_template_values.append("")
                else:
                    raise e

        template_strings, template_strings_keys = self._separate_template(prompt_template_values)
        template_ids = [_tokenize(self.tokenizer, s) for s in template_strings]
        context_ids, answer_ids = self._multiple_truncation(template_ids, template_strings_keys)

        if self.virtual_tokens:
            # (@adithyare) we are going to insert "pad/eos" tokens in the beginning of the text and context
            # these pad/eos tokens are placeholders for virtual tokens
            context_ids = [self.tokenizer.eos_id] * self.virtual_tokens + context_ids

        # Adds bos token in the start
        if self.add_bos:
            context_ids = [self.tokenizer.bos_id] + context_ids

        # Adds sep token between text/prompt and answer
        if self.add_sep:
            context_ids = context_ids + [self.sep_id]

        input_ids = context_ids + answer_ids

        # Only training need to consider eos token
        if self.add_eos:
            input_ids = input_ids + [self.tokenizer.eos_id]

        # store metadata in dataset, in case user may have keys required in the prediction json files
        metadata = {k: v for k, v in example.items() if k not in self.prompt_template_keys}
        if self.output_original_text:
            for orig_text, text_key in zip(template_strings, template_strings_keys):
                metadata[text_key] = orig_text

        processed_example = {
            "input_ids": input_ids,
            "answer_start_idx": len(context_ids),
            "context_ids": context_ids,
            "context_length": len(context_ids),
            "answer_ids": answer_ids,
            "metadata": metadata,
            "token_count": len(input_ids),
        }

        return processed_example

    def _maybe_cast_to_list(self, x):
        if isinstance(x, np.ndarray):
            return [item.tolist() for item in x]
        return x

    def _ceil_to_nearest(self, n, m):
        if self.ceil_to_power_2:
            # Reccurent Gemma (AKA Griffin) requires seq length to be a power of 2 for parallel scan
            return 2 ** math.ceil(math.log2(n))
        else:
            return (n + m - 1) // m * m

    def _collate_item(self, item, max_length, pad_id):
        item = self._maybe_cast_to_list(item)
        # max_length = max([len(x) for x in item]) if item else 0
        # here [0] should be tokenizer.pad_id
        item = [x + [pad_id] * (max_length - len(x)) for x in item]
        return item

    def _is_autogenerated(self, processed_example):
        return processed_example.get("metadata", {}).get("__AUTOGENERATED__", False)

    def _build_padding_mask(self, batch: list[dict[str, Any]], max_length: int) -> torch.Tensor:
        """Exclude right padding and synthetic rows while retaining prompt tokens."""
        padding_mask = torch.ones((len(batch), max_length), dtype=torch.bool)
        for index, item in enumerate(batch):
            if not self._is_autogenerated(item):
                # Inputs omit the final token, which is used only as a target.
                input_length = min(max(len(item["input_ids"]) - 1, 0), max_length)
                padding_mask[index, :input_length] = False
        return padding_mask

    def _build_loss_mask(self, processed_example):
        """Pad input_ids in batch to max batch length while building loss mask"""
        input_ids = processed_example["input_ids"]
        if self._is_autogenerated(processed_example):
            return [0.0] * len(input_ids)

        if "loss_mask" in processed_example:
            return [float(value) for value in processed_example["loss_mask"]]

        answer_start_idx = processed_example["answer_start_idx"]
        if self.answer_only_loss:
            loss_mask = [float(idx >= answer_start_idx) for idx in range(len(input_ids))]
        else:
            loss_mask = [1.0] * len(input_ids)

        return loss_mask

    @torch.no_grad()
    def _create_attention_mask(self, max_length):
        """Creates an upper-triangular causal attention mask.
        Args:
            input_ids: A 1D tensor that holds the indices of tokens.
        """
        # seq_length = len(input_ids)
        # `attention_mask` has the shape of [1, seq_length, seq_length]
        attention_mask = torch.tril(torch.ones((max_length, max_length))).unsqueeze(0)
        attention_mask = attention_mask < 0.5
        return attention_mask

    def _collate_unpacked_rows(self, batch: list[dict[str, Any]]) -> list[dict[str, torch.Tensor]]:
        """Return one unpacked scheduler sample per row for global-batch packing.

        Megatron-Core's online packing scheduler forms the THD bins itself (over the
        global batch, across DP x CP ranks), so this collate only shifts labels, builds
        the loss mask, and pads each sequence to the CP alignment multiple.
        """
        if not batch:
            raise ValueError("GPT SFT collation requires at least one sample.")
        samples = []
        for item in batch:
            input_ids = torch.as_tensor(item["input_ids"], dtype=torch.long)
            if input_ids.dim() != 1:
                raise ValueError("GPT SFT input_ids must be a 1D sequence.")
            tokens = input_ids[:-1][: self.max_seq_length]
            if tokens.numel() == 0:
                raise ValueError(
                    "GPT SFT global-batch packing requires at least two input tokens per sample."
                )
            labels = input_ids[1:][: self.max_seq_length]
            loss_mask = torch.as_tensor(self._build_loss_mask(item)[1:], dtype=torch.float32)[
                : self.max_seq_length
            ]
            if (
                input_ids.numel() - 1 > self.max_seq_length
                and not self._is_autogenerated(item)
                and loss_mask.sum().item() == 0
            ):
                logger.warning(
                    "Due to truncation to max_seq_length, no assistant tokens are found in sample. "
                    "Keeping loss_mask empty to avoid supervising non-assistant tokens."
                )
            sample = build_unpacked_sequence_sample(
                tokens,
                labels,
                loss_mask,
                pad_to_multiple_of=self.global_batch_packing_pad_to_multiple_of,
                pad_token_id=self.tokenizer.eos_id,
            )
            if self.fold_alignment_padding:
                fold_alignment_padding(sample)
            samples.append(sample)
        return samples

    def _collate_in_batch(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Collate processed SFT rows into one physical THD batch row."""
        if not batch:
            raise ValueError("GPT SFT collation requires at least one sample.")

        sequence_rows = []
        for item in batch:
            input_ids = torch.as_tensor(item["input_ids"], dtype=torch.long)
            if input_ids.dim() != 1:
                raise ValueError("GPT SFT input_ids must be a 1D sequence.")

            tokens = input_ids[:-1][: self.max_seq_length]
            if tokens.numel() == 0:
                raise ValueError(
                    "GPT SFT in-batch packing requires at least two input tokens per sample."
                )
            labels = input_ids[1:][: self.max_seq_length]
            loss_mask = torch.as_tensor(self._build_loss_mask(item)[1:], dtype=torch.long)[
                : self.max_seq_length
            ]
            if (
                input_ids.numel() - 1 > self.max_seq_length
                and not self._is_autogenerated(item)
                and loss_mask.sum().item() == 0
            ):
                logger.warning(
                    "Due to truncation to max_seq_length, no assistant tokens are found in sample. "
                    "Keeping loss_mask empty to avoid supervising non-assistant tokens."
                )
            sequence_rows.append(
                {
                    "tokens": tokens,
                    "labels": labels,
                    "loss_mask": loss_mask,
                    "position_ids": torch.arange(tokens.numel(), dtype=torch.long),
                }
            )

        processed_batch = build_mcore_thd_sequence_batch_from_rows(
            sequence_rows,
            token_key="tokens",
            sequence_length=self.max_seq_length,
            pad_token_id=self.tokenizer.eos_id,
            pad_to_multiple_of=self.in_batch_packing_pad_to_multiple_of,
            emit_padding_mask=self.in_batch_packing_pad_to_multiple_of > 1,
        )
        processed_batch["metadata"] = [item["metadata"] for item in batch]
        processed_batch["token_count"] = [
            int(item.get("token_count", len(item["input_ids"]))) for item in batch
        ]
        return processed_batch

    def collate_fn(self, batch):
        """
        Collate a list of samples into a batch dictionary for model training or evaluation.

        This function takes a list of individual processed samples (from `__getitem__`)
        and groups them into a batch. It handles padding of sequences to the maximum
        length found in the batch (or `self.max_seq_length` if `pad_to_max_length` is True),
        and prepares all necessary tensors for the model.

        Args:
            batch (List[dict]): A list of dictionaries, where each dictionary is a
                                sample processed by `_process_example`.

        Returns:
            dict: A dictionary of batched tensors ready for model input. Key tensors include
                  'tokens', 'labels', 'loss_mask', 'position_ids', and 'attention_mask'.
        """
        if getattr(self, "enable_global_batch_packing", False):
            return self._collate_unpacked_rows(batch)
        if getattr(self, "enable_in_batch_packing", False):
            return self._collate_in_batch(batch)

        input_ids = [item["input_ids"][:-1] for item in batch]
        labels = [item["input_ids"][1:] for item in batch]
        contexts = [item["context_ids"] for item in batch]
        context_lengths = torch.LongTensor([item["context_length"] for item in batch])
        answers = [item["answer_ids"] for item in batch]
        loss_mask = [self._build_loss_mask(item)[1:] for item in batch]
        metadata = [item["metadata"] for item in batch]
        token_count = [item["token_count"] for item in batch]

        max_length = max(
            max([len(x) for x in input_ids]),
            max([len(x) for x in contexts]) + self.tokens_to_generate,
        )
        # increase max length to nearest multiple of 4 or 8
        if self.pad_to_max_length:
            max_length = self.max_seq_length
        else:
            max_length = min(
                self.max_seq_length, self._ceil_to_nearest(max_length, self.pad_seq_length_to_mult)
            )
        assert max_length <= self.max_seq_length

        if not self.get_attention_mask_from_fusion:
            attention_mask = [self._create_attention_mask(max_length) for _ in batch]
            attention_mask = torch.stack(attention_mask)
        else:
            attention_mask = None
        position_ids = [list(range(max_length)) for _ in batch]
        position_ids = torch.LongTensor(position_ids)
        input_ids = torch.LongTensor(
            self._collate_item(input_ids, max_length=max_length, pad_id=self.tokenizer.eos_id)
        )
        labels = torch.LongTensor(
            self._collate_item(labels, max_length=max_length, pad_id=self.tokenizer.eos_id)
        )
        loss_mask = torch.LongTensor(self._collate_item(loss_mask, max_length=max_length, pad_id=0))
        contexts = torch.LongTensor(
            self._collate_item(contexts, max_length=max_length, pad_id=self.tokenizer.eos_id)
        )
        answers = torch.LongTensor(
            self._collate_item(answers, max_length=max_length, pad_id=self.tokenizer.eos_id)
        )

        processed_batch = {
            "tokens": input_ids,
            "labels": labels,
            "loss_mask": loss_mask,
            "position_ids": position_ids,
            "contexts": contexts,
            "context_lengths": context_lengths,
            "answers": answers,
            "metadata": metadata,
            "token_count": token_count,
            "attention_mask": attention_mask,
        }
        if self.return_padding_mask:
            processed_batch["padding_mask"] = self._build_padding_mask(batch, max_length)

        return processed_batch


class GPTSFTBlendDataset(Dataset):
    """Deterministically blend several compatible GPT SFT datasets.

    Source selection uses a low-discrepancy weighted schedule. Samples within
    each source are shuffled without replacement for every source-local pass
    and repeat only when the requested blend size exceeds that source's size.

    Args:
        datasets: Compatible GPT SFT datasets, one per logical source.
        weights: Positive relative sampling weights. When omitted, weights are
            proportional to source lengths, so the default-size blend includes
            every source row exactly once.
        size: Number of rows exposed by the blend. Defaults to the sum of the
            source lengths.
        seed: Seed for deterministic source-local shuffling.
    """

    def __init__(
        self,
        datasets: Sequence[GPTSFTDataset],
        weights: Sequence[float] | None,
        *,
        size: int | None = None,
        seed: int = 1234,
    ) -> None:
        if len(datasets) < 2:
            raise ValueError("A GPT SFT blend requires at least two datasets.")
        if len(datasets) >= np.iinfo(np.int16).max:
            raise ValueError("GPT SFT blends support fewer than 32767 sources.")
        if any(len(dataset) <= 0 for dataset in datasets):
            raise ValueError("GPT SFT blend sources must not be empty.")

        if weights is None:
            normalized_weights = np.asarray(
                [len(dataset) for dataset in datasets], dtype=np.float64
            )
        else:
            if len(datasets) != len(weights):
                raise ValueError("GPT SFT blend datasets and weights must have the same length.")
            normalized_weights = np.asarray(weights, dtype=np.float64)
            if not np.all(np.isfinite(normalized_weights)) or np.any(normalized_weights <= 0.0):
                raise ValueError("GPT SFT blend weights must be finite and greater than 0.")

        weight_sum = normalized_weights.sum()
        if not np.isfinite(weight_sum) or weight_sum <= 0.0:
            raise ValueError("GPT SFT blend weights must have a positive finite sum.")
        normalized_weights /= weight_sum

        resolved_size = sum(len(dataset) for dataset in datasets) if size is None else size
        if (
            not isinstance(resolved_size, (int, np.integer))
            or isinstance(resolved_size, bool)
            or resolved_size <= 0
        ):
            raise ValueError("GPT SFT blend size must be a positive integer.")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("GPT SFT blend seed must be an integer.")

        self.datasets = list(datasets)
        self.weights = normalized_weights.tolist()
        self.size = int(resolved_size)
        self.seed = seed
        self.tokenizer = self.datasets[0].tokenizer
        self.pad_seq_length_to_mult = self.datasets[0].pad_seq_length_to_mult
        self.dataset_index, self.dataset_sample_index = self._build_indices()

    def __len__(self) -> int:
        """Return the configured number of blended rows."""
        return self.size

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return the row selected by the blend mapping."""
        if idx < -self.size or idx >= self.size:
            raise IndexError(f"GPT SFT blend index {idx} is out of range for size {self.size}.")

        is_padding_sample = idx < 0
        mapping_idx = idx % self.size
        dataset_id = int(self.dataset_index[mapping_idx])
        dataset_sample_id = int(self.dataset_sample_index[mapping_idx])
        sample = self.datasets[dataset_id][dataset_sample_id]
        if not is_padding_sample:
            return sample

        padding_sample = dict(sample)
        padding_sample["metadata"] = {**sample.get("metadata", {}), "__AUTOGENERATED__": True}
        if "loss_mask" in sample:
            padding_sample["loss_mask"] = [0] * len(sample["loss_mask"])
        return padding_sample

    def collate_fn(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Collate blended samples with the common source collator."""
        return self.datasets[0].collate_fn(batch)

    def _build_indices(self) -> tuple[np.ndarray, np.ndarray]:
        """Build deterministic source and source-local sample mappings."""
        dataset_index = np.empty(self.size, dtype=np.int16)
        current_samples = np.zeros(len(self.datasets), dtype=np.int64)
        weights = np.asarray(self.weights, dtype=np.float64)

        for sample_idx in range(self.size):
            target_sample_count = max(float(sample_idx), 1.0)
            sampling_error = weights * target_sample_count - current_samples
            dataset_id = int(np.argmax(sampling_error))
            dataset_index[sample_idx] = dataset_id
            current_samples[dataset_id] += 1

        dataset_sample_index = np.empty(self.size, dtype=np.int64)
        for dataset_id, dataset in enumerate(self.datasets):
            blend_positions = np.flatnonzero(dataset_index == dataset_id)
            if len(blend_positions) == 0:
                continue
            rng = np.random.default_rng(self.seed + dataset_id)
            source_order: list[np.ndarray] = []
            remaining = len(blend_positions)
            while remaining > 0:
                permutation = rng.permutation(len(dataset))
                source_order.append(permutation[:remaining])
                remaining -= len(permutation)
            dataset_sample_index[blend_positions] = np.concatenate(source_order)[
                : len(blend_positions)
            ]

        return dataset_index, dataset_sample_index


class GPTSFTChatDataset(GPTSFTDataset):
    """Dataset class for chat-based fine-tuning with optional HuggingFace chat template support.

    Supports both legacy special token-based formatting and modern HuggingFace chat templates.
    """

    def __init__(
        self,
        file_path: str,
        tokenizer: MegatronTokenizer,
        use_hf_tokenizer_chat_template: bool = True,
        loss_mode: Literal["assistant", "last_turn", "full"] = "assistant",
        tool_schemas: str | dict | None = None,
        **kwargs,
    ):
        """
        Initialize GPTSFTChatDataset with optional HuggingFace chat template support.

        Accepts conversational data in ShareGPT format. If use_hf_tokenizer_chat_template is True, the dataset will
        accept both ShareGPT and HuggingFace chat template format. In the case of ShareGPT format, it will try to convert
        to HuggingFace format.

        ShareGPT format:
        {"conversations": [{"value": "...", "from": "User"}, {"value": "...", "from": "Assistant"}]}

        HuggingFace chat template format:
        {
            "messages": [
                {"role": "system", "content": "..."}, {"role": "user", "content": "..."},
                {"role": "assistant", "content": "..."}
            ]
        }

        Args:
            file_path: Path to the dataset file
            tokenizer: Tokenizer instance
            use_hf_tokenizer_chat_template: If True, use HuggingFace tokenizer's ``apply_chat_template``. Defaults to
                True; set to False only for the legacy special-token formatter.
            loss_mode: Assistant-only, final-assistant-turn, or full-sequence loss.
            tool_schemas: Tool schemas for function calling (JSON string or dict)
            **kwargs: Additional arguments passed to parent GPTSFTDataset
        """
        self.use_hf_tokenizer_chat_template = use_hf_tokenizer_chat_template
        self.loss_mode = loss_mode
        if self.loss_mode not in {"assistant", "last_turn", "full"}:
            raise ValueError("Chat SFT loss_mode must be assistant, last_turn, or full.")
        self.tool_schemas = tool_schemas

        # Parse tool_schemas if it's a JSON string
        if isinstance(self.tool_schemas, str):
            self.tool_schemas = json.loads(self.tool_schemas)

        # Initialize parent class
        super().__init__(file_path, tokenizer, **kwargs)

        # Validate tokenizer if using HF chat template
        if self.use_hf_tokenizer_chat_template:
            if not hasattr(self.tokenizer, "_tokenizer") or not hasattr(
                self.tokenizer._tokenizer, "apply_chat_template"
            ):
                raise ValueError(
                    "Dataset configured to use HF tokenizer chat template, but tokenizer does not have "
                    "apply_chat_template method. Please ensure you're using a HuggingFace tokenizer with "
                    "a chat template defined."
                )

    def _maybe_validate_prompt_template(self):
        pass

    def _build_samples_mapping(self):
        super()._build_samples_mapping()

        # Only build special token IDs if not using HF chat template
        if not self.use_hf_tokenizer_chat_template:
            LABEL_START = self.special_tokens["label_start"]
            END_NAME_SIGNAL = self.special_tokens["end_of_name"]

            id1 = _tokenize(self.tokenizer, PREFIX_STR)
            id2 = _tokenize(self.tokenizer, PREFIX_STR + LABEL_START)
            self.label_start_tokens = id2[len(id1) :]

            id1 = _tokenize(self.tokenizer, PREFIX_STR + END_NAME_SIGNAL)
            id2 = _tokenize(self.tokenizer, PREFIX_STR)
            self.name_end_token_ids = id1[len(id2) :]

            id1 = _tokenize(self.tokenizer, PREFIX_STR + self.special_tokens["turn_start"])
            id2 = _tokenize(self.tokenizer, PREFIX_STR)
            self.num_turn_start_tokens = len(id1) - len(id2)

    def _process_example(self, example):
        """
        Create an example by concatenating text and answer.
        Truncation is carried out when needed, but it is performed only on the prompt side.
        BOS, EOS, and SEP, are added if specified.
        """
        if not self.use_hf_tokenizer_chat_template:
            # Use legacy special token-based preprocessing
            result = _preprocess(
                example,
                self.tokenizer,
                self.name_end_token_ids,
                self.label_start_tokens,
                self.special_tokens,
                self.num_turn_start_tokens,
            )
        else:
            # Use HuggingFace chat template preprocessing
            result = _chat_preprocess(
                example, self.tokenizer, self.tool_schemas, loss_mode=self.loss_mode
            )

        # store metadata in dataset, in case user may have keys required in the prediction json files
        conversation_keys = ("conversation", "conversations", "messages")
        metadata = {k: v for k, v in example.items() if k not in conversation_keys}
        result["metadata"] = metadata
        if self.output_original_text:
            # Store the original chat field for each supported schema.
            for key in conversation_keys:
                if key in example:
                    result["metadata"][key] = example[key]

        return result

    def collate_fn(self, batch):
        """
        Collates a list of processed chat examples into a batch for model input.

        This function takes a list of individual processed chat samples (from `__getitem__`,
        which internally uses `_process_example`) and groups them into a batch. It handles
        padding of sequences to the maximum length in the batch (or `self.max_seq_length`
        if `pad_to_max_length` is True), and prepares all necessary tensors for the model,
        similar to the base class collate_fn but specific to chat data structure.

        Args:
            batch (List[dict]): A list of dictionaries, where each dictionary is a
                                sample processed by `_process_example`.

        Returns:
            dict: A dictionary of batched tensors ready for model input. Key tensors include
                  'tokens', 'labels', 'loss_mask', 'position_ids', and 'attention_mask'.
        """
        if getattr(self, "enable_global_batch_packing", False):
            return self._collate_unpacked_rows(batch)
        if getattr(self, "enable_in_batch_packing", False):
            return self._collate_in_batch(batch)

        # Removes the last token from each input sequence to ensure the model
        # never sees the token it is supposed to predict. This enforces an
        # autoregressive training setup where the model learns to generate
        # the next token step-by-step.
        input_ids = [item["input_ids"][:-1].tolist() for item in batch]
        # Removes the first token from each input sequence to create labels
        # that align with the model's prediction target. This ensures that
        # at time step `t`, the model's output is evaluated against the token
        # that originally followed the input at `t` in the dataset.
        labels = [item["input_ids"][1:].tolist() for item in batch]
        # Context tokens remain unchanged, representing the initial portion of
        # the sequence that serves as input to the model. This allows the model
        # to condition its predictions on prior information.
        contexts = [item["context_ids"].tolist() for item in batch]
        # Extracts the assistant's response portion of the sequence, which
        # represents the part the model is trained to generate. This helps
        # distinguish between the input prompt and the expected model output.
        answers = [item["answer_ids"].tolist() for item in batch]
        # Removes the first element from the mask to align with the shifted labels,
        # ensuring that loss is only computed for valid, predictable tokens. This
        # prevents the model from incurring loss on tokens that were never meant to
        # be predicted, such as user-provided context or padding.
        loss_mask = []
        for item in batch:
            shifted_loss_mask = item["loss_mask"][1:]
            if hasattr(shifted_loss_mask, "tolist"):
                shifted_loss_mask = shifted_loss_mask.tolist()
            if self._is_autogenerated(item):
                shifted_loss_mask = [0] * len(shifted_loss_mask)
            loss_mask.append(shifted_loss_mask)
        # Metadata remains unchanged, carrying any additional non-token-related
        # information that might be useful for evaluation, debugging, or tracking
        # purposes.
        metadata = [item["metadata"] for item in batch]
        max_length = max(
            max([len(x) for x in input_ids]),
            max([len(x) for x in contexts]) + self.tokens_to_generate,
        )

        if max_length > self.max_seq_length:
            # truncate the sequences if it is longer than max_seq_length
            input_ids = [x[: self.max_seq_length] for x in input_ids]
            labels = [x[: self.max_seq_length] for x in labels]
            loss_mask = [x[: self.max_seq_length] for x in loss_mask]

            # Safety check: warn if truncation removed all trainable tokens
            for i, x in enumerate(loss_mask):
                x_tensor = torch.tensor(x)
                if x_tensor.sum().item() == 0:
                    logger.warning(
                        "Due to truncation to max_seq_length, no assistant tokens are found in sample. "
                        "Keeping loss_mask empty to avoid supervising non-assistant tokens."
                    )

            contexts = [x[: self.max_seq_length] for x in contexts]
            answers = [x[: self.max_seq_length] for x in answers]

        # increase max length to nearest multiple of 4 or 8
        if self.pad_to_max_length:
            max_length = self.max_seq_length
        else:
            max_length = min(
                self.max_seq_length,
                self._ceil_to_nearest(max_length, max(16, self.pad_seq_length_to_mult)),
            )
        assert max_length <= self.max_seq_length

        position_ids = [list(range(max_length)) for _ in batch]
        position_ids = torch.LongTensor(position_ids)
        input_ids = torch.LongTensor(
            self._collate_item(input_ids, max_length=max_length, pad_id=self.tokenizer.eos_id)
        )
        labels = torch.LongTensor(
            self._collate_item(labels, max_length=max_length, pad_id=self.tokenizer.eos_id)
        )
        loss_mask = torch.LongTensor(self._collate_item(loss_mask, max_length=max_length, pad_id=0))
        context_lengths = torch.LongTensor([len(x) for x in contexts])
        contexts = torch.LongTensor(
            self._collate_item(contexts, max_length=max_length, pad_id=self.tokenizer.eos_id)
        )
        answers = torch.LongTensor(
            self._collate_item(answers, max_length=max_length, pad_id=self.tokenizer.eos_id)
        )

        processed_batch = {
            "tokens": input_ids,
            "labels": labels,
            "loss_mask": loss_mask,
            "position_ids": position_ids,
            "contexts": contexts,
            "context_lengths": context_lengths,
            "answers": answers,
            "metadata": metadata,
        }
        if self.return_padding_mask:
            processed_batch["padding_mask"] = self._build_padding_mask(batch, max_length)

        if not self.get_attention_mask_from_fusion:
            attention_mask = [self._create_attention_mask(max_length) for _ in batch]
            attention_mask = torch.stack(attention_mask)
            processed_batch["attention_mask"] = attention_mask

        return processed_batch
