# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.

"""Supervised Finetuning GPT."""
import itertools
import os
import sys
from functools import partial
from typing import Any, Dict, List

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

import datasets
import torch
import transformers
from utils import build_lm_batch, get_eos_token_id, get_hf_tokenizer

from megatron.core import mpu, tensor_parallel
from megatron.core.enums import ModelType
from megatron.core.models.gpt import GPTModel
from megatron.core.parallel_state import get_context_parallel_group
from megatron.core.utils import unwrap_model
from megatron.post_training.arguments import add_modelopt_args
from megatron.post_training.loss_func import loss_func
from megatron.post_training.model_config import (
    distillation_config_from_args,
    modelopt_model_config_from_args,
)
from megatron.post_training.non_loss_data_func import report_draft_acceptance_length
from megatron.training import get_args, get_timers, pretrain
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.utils import is_hybrid_model, print_rank_0

REMOVE_THINK_CHAT_TEMPLATE = (
    "{% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}"
)


def add_finetune_args(parser):
    """Add additional arguments for finetune."""
    group = parser.add_argument_group(title='Finetune')
    group.add_argument("--offline-distillation-data", type=str, help="Path to the offline dataset directory with base model features.")
    group.add_argument("--eagle-streaming-server-urls", help="Comma-separated vLLM endpoints.")
    group.add_argument("--eagle-streaming-model", help="Model ID served by those endpoints.")
    group.add_argument("--eagle-streaming-train-data", help="Local JSONL conversation corpus.")
    group.add_argument("--eagle-streaming-valid-data", help="Optional validation JSONL corpus.")
    group.add_argument("--eagle-streaming-test-data", help="Optional test JSONL corpus.")
    group.add_argument("--eagle-streaming-answer-only-loss", action="store_true")

    add_modelopt_args(parser)
    return parser

class OfflineDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir: str, num_samples):
        self.data_dir = data_dir
        self.num_samples = num_samples
        self.file_paths = []

        for item in os.listdir(data_dir):
            item_path = os.path.join(data_dir, item)
            if os.path.isfile(item_path):
                self.file_paths.append(item_path)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        idx = idx % len(self.file_paths)
        file_path = self.file_paths[idx]
        sample = torch.load(file_path)
        return sample

class SFTDataset(torch.utils.data.Dataset):

    hf_dataset_to_kwargs = {
        "Open-Orca/OpenOrca": {"split": "train"},
        "Open-Orca/SlimOrca": {"split": "train"},
        "nvidia/Daring-Anteater": {"split": "train"},
        "Magpie-Align/Magpie-Llama-3.1-Pro-MT-300K-Filtered": {"split": "train"},
        "HuggingFaceH4/ultrachat_200k": {"split": "train_sft"},
    }

    hf_dataset_to_conversation = {
        "Open-Orca/OpenOrca": lambda data: SFTDataset._to_conversation(
            data["question"], data["response"]
        ),
        "Open-Orca/SlimOrca": lambda data: SFTDataset._sharegpt_to_openai_conversations(data),
        "nvidia/Daring-Anteater": lambda data: SFTDataset._sharegpt_to_openai_conversations(data),
        "Magpie-Align/Magpie-Llama-3.1-Pro-MT-300K-Filtered": lambda data: SFTDataset._sharegpt_to_openai_conversations(
            data
        ),
    }

    hf_dataset_to_prompt_template = {
        "Open-Orca/OpenOrca": "{{ messages['question'] + ' ' + messages['response'] + ' ' }}",
    }

    @classmethod
    def _wildcard_get(cls, directory: Dict[str, Any], name: str, default_value=None):
        ret = default_value
        for key, val in directory.items():
            if key in name:
                ret = val
                break
        return ret

    @staticmethod
    def _infer_data_files_builder(data_files: List[str]) -> str:
        extensions = {os.path.splitext(filename)[1].lower() for filename in data_files}
        if extensions <= {".json", ".jsonl"}:
            return "json"
        if extensions == {".parquet"}:
            return "parquet"
        raise ValueError(
            "--finetune-data-files must contain only .parquet or .json/.jsonl "
            "files of a single format."
        )

    @staticmethod
    def _materialize_data_files(hf_dataset: str, data_files: List[str]) -> List[str]:
        from huggingface_hub import hf_hub_download

        resolved_files = []
        for filename in data_files:
            if any(char in filename for char in "*?["):
                raise ValueError(
                    "--finetune-data-files requires explicit files; list each file instead of "
                    "using a wildcard."
                )

            local_filename = filename
            if not os.path.isabs(filename) and os.path.isdir(hf_dataset):
                local_filename = os.path.join(hf_dataset, filename)

            if os.path.isfile(local_filename):
                resolved_files.append(local_filename)
            elif os.path.exists(hf_dataset):
                raise FileNotFoundError("Dataset file not found: {}".format(local_filename))
            else:
                resolved_files.append(
                    hf_hub_download(
                        repo_id=hf_dataset,
                        filename=filename,
                        repo_type="dataset",
                        token=os.environ.get("HF_TOKEN", None),
                    )
                )
        return resolved_files

    @staticmethod
    def _load_parquet_data_files(data_files: List[str]):
        import pyarrow as pa
        import pyarrow.parquet as pq

        tables = []
        for filename in data_files:
            # Some published HF parquet shards contain newer `datasets` feature
            # metadata than the runtime parser understands. Dropping that metadata
            # lets `datasets.Dataset` infer equivalent features from Arrow schema.
            tables.append(
                pq.read_table(filename, memory_map=True).replace_schema_metadata(None)
            )

        table = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
        return datasets.Dataset(table)

    @staticmethod
    def _load_dataset_synchronized(load_dataset_func):
        # Megatron only builds datasets on tensor-parallel rank zero, so a global
        # barrier here deadlocks whenever tensor parallelism is greater than one.
        # Hugging Face Hub serializes concurrent cache writes with file locks.
        return load_dataset_func()

    @staticmethod
    def _normalize_input_ids(input_ids) -> List[int]:
        if isinstance(input_ids, transformers.BatchEncoding):
            input_ids = input_ids["input_ids"]
        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.tolist()
        if input_ids and isinstance(input_ids[0], list):
            if len(input_ids) != 1:
                raise ValueError(
                    "Expected one tokenized chat sample but got {}".format(len(input_ids))
                )
            input_ids = input_ids[0]
        return input_ids

    def __init__(
        self,
        num_packed_samples: int,
        hf_dataset: str,
        tokenizer: transformers.PreTrainedTokenizerBase,
        seq_length: int,
        num_shards: int = 1,
        shard_index: int = 0,
        hf_dataset_split: str = "train",
        hf_dataset_data_files: List[str] | None = None,
    ):
        """A simple dataset implementation for supervised fine-tuning.

        The raw data is processed and packed to an indexed dataset on the fly. Users
        specify the total number of packed samples and the dataloader (or sampler)
        access the packed dataset by indices. When the packed dataset length is smaller
        than the index, the packing process fetches the raw data in a cyclic fashion
        until the packed dataset has sufficient length.

        Args:
            num_packed_samples: total number of packed samples (cyclic access)
            hf_dataset: Huggingface dataset name or local path
            tokenizer: Huggingface PreTrainedTokenizer instance
            seq_length: max sequence length
            num_shards: number of shards for distributed training
            shard_index: shard index for distributed training
            hf_dataset_split: Hugging Face dataset split for explicit files
            hf_dataset_data_files: optional explicit Hugging Face dataset files
        """
        if not isinstance(tokenizer, transformers.PreTrainedTokenizerBase):
            raise ValueError("SFTDataset only supports transformers.PreTrainedTokenizerBase!")

        self.num_packed_samples = num_packed_samples
        self.hf_dataset = hf_dataset
        self.hf_dataset_split = hf_dataset_split
        self.hf_dataset_data_files = hf_dataset_data_files
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        self.data_transformation = lambda data: data
        self.num_shards = num_shards
        self.shard_index = shard_index
        self.indexed_dataset = []
        self._raw_sample_index = 0

        # [WAR]: For DeepSeek-V3/R1 tokenizer, we modify the chat_template such that the <think>
        # tokens are preserved for supervised learning.
        self.tokenizer.chat_template = self.tokenizer.chat_template.replace(
            REMOVE_THINK_CHAT_TEMPLATE, ""
        )

        hf_dataset_kwargs = dict(
            SFTDataset.hf_dataset_to_kwargs.get(self.hf_dataset, {"split": "train"})
        )
        if self.hf_dataset_data_files:
            data_files_builder = SFTDataset._infer_data_files_builder(
                self.hf_dataset_data_files
            )
            data_files = SFTDataset._load_dataset_synchronized(
                lambda: SFTDataset._materialize_data_files(
                    self.hf_dataset, self.hf_dataset_data_files
                )
            )
            if data_files_builder == "parquet":
                self._raw_samples = SFTDataset._load_dataset_synchronized(
                    lambda: SFTDataset._load_parquet_data_files(data_files)
                )
            else:
                hf_dataset_kwargs = {
                    "split": self.hf_dataset_split,
                    "data_files": {self.hf_dataset_split: data_files},
                }
                self._raw_samples = SFTDataset._load_dataset_synchronized(
                    lambda: datasets.load_dataset(
                        data_files_builder,
                        token=os.environ.get("HF_TOKEN", None),
                        **hf_dataset_kwargs,
                    )
                )
        else:
            self._raw_samples = datasets.load_dataset(
                self.hf_dataset, token=os.environ.get("HF_TOKEN", None), **hf_dataset_kwargs
            )

        self._raw_samples = self._raw_samples.shard(
            num_shards=self.num_shards, index=shard_index
        )

        print(
            "Rank {:3}/{:3} creates SFT data shard {:3}/{:3} with {:10} raw samples".format(
                torch.distributed.get_rank(),
                torch.distributed.get_world_size(),
                self.shard_index,
                self.num_shards,
                len(self._raw_samples),
            ),
            flush=True,
        )

        if self.tokenizer.chat_template is None:
            self.tokenizer.chat_template = SFTDataset.hf_dataset_to_prompt_template
        elif self.hf_dataset is not None:
            self.data_transformation = SFTDataset._wildcard_get(
                SFTDataset.hf_dataset_to_conversation,
                self.hf_dataset,
                default_value=lambda data: data,
            )

        if self.tokenizer.chat_template is None:
            raise ValueError("No valid chat template!")

    def __len__(self):
        return self.num_packed_samples

    def __getitem__(self, idx):
        """Get the idx packed data.

        The packed data index is different from the raw data index where a packed sample
        of sequence-length may require concatenting multiple raw data. When all raw data
        are used up, the last packed data is throw away, and we have a packed dataset
        in memory. The packed data index may exceed the length of the packed dataset
        which will just wrap in a cyclic fashion.
        """
        idx = idx // self.num_shards

        while idx >= len(self.indexed_dataset):
            packed_samples = self._process_and_pack_example()
            if packed_samples is None:
                break
            else:
                self.indexed_dataset.append(packed_samples)
            if len(self.indexed_dataset) % 10000 == 0:
                print(
                    "Rank {:3}/{:3} requests {:10}/{:10} packed SFT sample".format(
                        torch.distributed.get_rank(),
                        torch.distributed.get_world_size(),
                        idx,
                        len(self.indexed_dataset),
                    ),
                    flush=True,
                )

        idx = idx % len(self.indexed_dataset)
        torch_sample = {}
        for key, val in self.indexed_dataset[idx].items():
            torch_sample[key] = torch.LongTensor(val)
        return torch_sample

    def _process_and_pack_example(self):
        """Process multiple raw data and pack them into fixed sequence length."""
        required_packed_tokens = self.seq_length + 1
        current_packed_samples = []
        current_packed_samples_token_count = 0

        while current_packed_samples_token_count < required_packed_tokens:
            if self._raw_sample_index >= len(self._raw_samples):
                return None
            raw_sample = self._raw_samples[self._raw_sample_index]
            self._raw_sample_index += 1
            processed_sample = self._process_example(raw_sample)
            if processed_sample is not None:
                current_packed_samples.append(processed_sample)
                current_packed_samples_token_count += processed_sample["token_count"]

        packed_samples = {}

        for key in ['input_ids', 'loss_mask']:
            packed_samples[key] = list(
                itertools.chain.from_iterable([obj[key] for obj in current_packed_samples])
            )

        for key in ['token_count']:
            packed_samples[key] = [obj[key] for obj in current_packed_samples]

        return packed_samples

    def _process_example(self, example: Dict[str, Any]):
        """Apply the chat template and compute the answer-only loss mask."""
        if not isinstance(example, Dict):
            raise ValueError("The sample must be a Dict but got {}".format(type(example)))

        # Several things can happen here after the transformation is applied:
        #
        # 1. If the transformation is identity transformation, then either the chat data
        #    is already in OpenAI chat format or there is a custom prompt template used.
        # 2. Otherwise, the tokenizer must have a default chat template and we are either
        #    converting the ShareGPT chat data or standard SFT data to OpenAI chat data.
        example = self.data_transformation(example)

        # Check if this is OpenAI chat data?
        conversations = example.get("conversations", None)
        if conversations is None:
            conversations = example.get("messages", None)

        # We don't use the data if there is no assistant reply or the conversation that
        # starts with the assistant.
        if conversations is not None:
            example = conversations
            if len(conversations) < 2 or example[0]["role"] == "assistant":
                return None

        # We always add eos between samples for training purpose.
        input_ids = SFTDataset._normalize_input_ids(
            self.tokenizer.apply_chat_template(example)
        )

        current_loss_mask = [1] * len(input_ids)
        input_ids = input_ids + [get_eos_token_id(self.tokenizer)]
        current_loss_mask += [0]

        assert len(input_ids) == len(current_loss_mask)

        if len(input_ids) > self.seq_length:
            input_ids = input_ids[: self.seq_length]
            current_loss_mask = current_loss_mask[: self.seq_length]

        processed_example = {
            'input_ids': input_ids,
            'loss_mask': current_loss_mask,
            'token_count': len(input_ids),
        }
        return processed_example

    @classmethod
    def _to_conversation(cls, question, response):
        msg_question = {"role": "user", "content": question}
        msg_response = {"role": "assistant", "content": response}
        return {"conversations": [msg_question, msg_response]}

    @classmethod
    def _sharegpt_to_openai_conversations(cls, data):
        role_mapping = {
            "user": "user",
            "User": "user",
            "human": "user",
            "assistant": "assistant",
            "Assistant": "assistant",
            "gpt": "assistant",
            "system": "system",
            "System": "system",
        }
        processed_data = {"conversations": []}
        for msg in data["conversations"]:
            role = role_mapping[msg["from"]]
            content = msg["value"]
            processed_data["conversations"].append({"role": role, "content": content})
        return processed_data

    @classmethod
    def _special_to_openai_conversations(cls, data):
        processed_data = {"conversations": data["input"]["messages"]}
        return processed_data


def _is_offline_model() -> bool:
    """Whether the run's model is built for offline speculative-decoding training.

    ``--export-offline-model`` is recorded in the model config's transformations when the
    CLI is translated (``original_num_layers``), so the callbacks follow the run config.
    """
    transformations = get_run_config().model.transformations
    return transformations is not None and transformations.original_num_layers is not None


def train_valid_test_sft_datasets_provider(
    train_val_test_num_samples, offline_data_dir=None, *, sequence_length
):
    """Build the train test and validation datasets.

    Args:
        train_val_test_num_samples : A list containing the number of samples
            in train test and validation.
        offline_data_dir: Directory with the base model's features
            (``--offline-distillation-data``), used when the model is built for offline
            speculative-decoding training.
    """
    print_rank_0("> building train, validation, and test SFT datasets ...")
    args = get_args()
    hf_tokenizer = get_hf_tokenizer()
    if not isinstance(hf_tokenizer, transformers.PreTrainedTokenizerBase):
        raise ValueError("SFTDataset only supports transformers.PreTrainedTokenizerBase!")

    if args.micro_batch_size > 1:
        raise ValueError("SFTDataloader only supports micro_batch_size=1.")

    if args.eagle_streaming_server_urls is not None:
        # Only streaming needs the ModelOpt vLLM reader.
        from modelopt.torch.speculative.plugins.hf_streaming_dataset import (
            EagleVllmStreamingConfig,
            MegatronEagleVllmStreamingDataset,
        )

        config = EagleVllmStreamingConfig(
            server_urls=args.eagle_streaming_server_urls,
            model=args.eagle_streaming_model,
            max_seq_len=sequence_length,
            answer_only_loss=args.eagle_streaming_answer_only_loss,
        )
        train_ds, valid_ds, test_ds = (
            MegatronEagleVllmStreamingDataset(
                datasets.load_dataset("json", data_files=path, split="train"),
                hf_tokenizer,
                config,
            ) if path is not None else None
            for path in (
                args.eagle_streaming_train_data,
                args.eagle_streaming_valid_data,
                args.eagle_streaming_test_data,
            )
        )
    elif _is_offline_model():
        if offline_data_dir is None:
            raise ValueError("Offline speculative-decoding training requires --offline-distillation-data.")
        train_ds = OfflineDataset(os.path.join(offline_data_dir, "train"), train_val_test_num_samples[0])
        valid_ds = OfflineDataset(os.path.join(offline_data_dir, "valid"), train_val_test_num_samples[1])
        test_ds = OfflineDataset(os.path.join(offline_data_dir, "test"), train_val_test_num_samples[2])

        print_rank_0("> finished creating offline SFT datasets ...")
    else:
        kwargs = {
            "hf_dataset": args.finetune_hf_dataset,
            "hf_dataset_split": args.finetune_data_split,
            "hf_dataset_data_files": args.finetune_data_files,
            "tokenizer": hf_tokenizer,
            "seq_length": sequence_length,
            # Optional kwargs
            "num_shards": mpu.get_expert_data_parallel_world_size(),
            "shard_index": mpu.get_expert_data_parallel_rank(),
        }

        train_ds = SFTDataset(train_val_test_num_samples[0], **kwargs)
        valid_ds = SFTDataset(train_val_test_num_samples[1], **kwargs)
        test_ds = SFTDataset(train_val_test_num_samples[2], **kwargs)

        print_rank_0("> finished creating SFT datasets ...")

    return train_ds, valid_ds, test_ds


def get_batch(data_iterator):
    """Generate a batch.

    For OfflineDataset, the aux_hidden_states and final hidden_states from the
    base model are loaded for offline speculative model training."""
    cfg = get_run_config()
    # TODO: this is pretty hacky, find a better way
    if (not mpu.is_pipeline_first_stage()) and (not mpu.is_pipeline_last_stage()):
        return None, None, None, None, None

    args = get_args()
    offline = _is_offline_model()

    # Broadcast data since only TP rank-0 has the data_iterator.
    if data_iterator is not None:
        data = next(data_iterator)
    else:
        data = None
    streaming = args.eagle_streaming_server_urls is not None
    if streaming or not offline:
        keys = ["input_ids", "loss_mask"]
        datatype = torch.int64
        data_b = tensor_parallel.broadcast_data(keys, data, datatype)
    else:
        keys = ["input_ids"]
        datatype = torch.int64
        data_b = tensor_parallel.broadcast_data(keys, data, datatype)
        data_b["loss_mask"] = torch.ones_like(data_b["input_ids"])
        data_b["loss_mask"][data_b["loss_mask"] == get_eos_token_id()] = 0
        data_b["loss_mask"] = torch.cat([data_b["loss_mask"], torch.zeros(1,1).to(torch.cuda.current_device())], dim=-1)

    if offline:
        feature_b = tensor_parallel.broadcast_data(
            ["aux_hidden_states", "hidden_states"], data, torch.bfloat16
        )

    sequence_length = cfg.model.transformer.max_seq_length_per_sample
    batch = build_lm_batch(
        data_b["input_ids"],
        sequence_length,
        sample_loss_mask=data_b.get("loss_mask"),
        eos_token_id=get_eos_token_id(),
        reset_position_ids=args.reset_position_ids,
        reset_attention_mask=args.reset_attention_mask,
        eod_mask_loss=args.eod_mask_loss,
        cp_group=get_context_parallel_group(),
    )

    if offline:
        batch["aux_hidden_states"] = feature_b["aux_hidden_states"].transpose(0, 1)[:sequence_length]
        batch["hidden_states"] = feature_b["hidden_states"].transpose(0, 1)[:sequence_length]

    return batch


def non_loss_data_func(model: GPTModel):
    """Callback to compute the acceptance length."""
    args = get_args()
    if not _is_offline_model() and args.context_parallel_size == 1:
        try:
            report_draft_acceptance_length(model)
        except Exception as e:
            print(e)



def forward_step(data_iterator, model: GPTModel):
    """Forward training step.

    Args:
        data_iterator: Input data iterator
        model: The GPT Model
    """
    timers = get_timers()
    offline = _is_offline_model()

    args = get_args()
    streaming = args.eagle_streaming_server_urls is not None
    if streaming and not getattr(unwrap_model(model), "eagle_offline", False):
        raise ValueError("Streaming requires a checkpoint converted for offline EAGLE.")

    # Get the batch.
    timers("batch-generator", log_level=2).start()
    batch = get_batch(data_iterator)
    tokens = batch["tokens"]
    labels = batch["labels"]
    loss_mask = batch["loss_mask"]
    attention_mask = batch["attention_mask"]
    position_ids = batch["position_ids"]
    timers("batch-generator").stop()

    model_kwargs = {}
    if offline:
        model_kwargs.update(
            aux_hidden_states=batch["aux_hidden_states"], hidden_states=batch["hidden_states"]
        )
    if streaming:
        model_kwargs["base_hidden_prenorm"] = True
    output_tensor = model(tokens, position_ids, attention_mask, labels=labels, **model_kwargs)

    return output_tensor, partial(loss_func, loss_mask, model=model)


def validate_eagle_streaming_args(args):
    """Require an offline EAGLE checkpoint and the supported trainer layout for streaming."""
    if args.eagle_streaming_server_urls is None:
        if (
            args.eagle_streaming_model is not None
            or args.eagle_streaming_train_data is not None
            or args.eagle_streaming_valid_data is not None
            or args.eagle_streaming_test_data is not None
            or args.eagle_streaming_answer_only_loss
        ):
            raise ValueError("EAGLE streaming options require --eagle-streaming-server-urls.")
        return
    if not [url for url in args.eagle_streaming_server_urls.split(",") if url.strip()]:
        raise ValueError("--eagle-streaming-server-urls must contain at least one non-empty URL.")
    if not args.eagle_streaming_model or not args.eagle_streaming_train_data:
        raise ValueError("Streaming requires --eagle-streaming-model and --eagle-streaming-train-data.")
    if (
        not args.export_offline_model
        or not args.load
        or args.export_model_type not in (None, "GPTModel")
        or is_hybrid_model(args)
    ):
        raise ValueError("Streaming requires loading an offline EAGLE GPTModel checkpoint.")
    if args.offline_distillation_data is not None:
        raise ValueError("Choose one of streaming and --offline-distillation-data.")
    if args.micro_batch_size != 1:
        raise ValueError("EAGLE streaming requires --micro-batch-size 1.")
    if (
        not args.bf16
        or args.context_parallel_size != 1
        or args.pipeline_model_parallel_size != 1
        or args.dynamic_context_parallel
    ):
        raise ValueError("EAGLE streaming requires BF16 and CP=PP=1.")
    if args.reset_attention_mask or args.reset_position_ids:
        raise ValueError(
            "EAGLE streaming does not support --reset-attention-mask or --reset-position-ids."
        )
    if args.dataloader_type == "external" or args.full_validation:
        raise ValueError("EAGLE streaming requires a built-in sampler without full validation.")
    if args.eval_iters and not args.eagle_streaming_valid_data:
        raise ValueError("Specify --eagle-streaming-valid-data or set --eval-iters 0.")


if __name__ == "__main__":
    from megatron.training.argument_utils import pretrain_cfg_container_from_args
    from megatron.training.arguments import parse_and_validate_args

    args = parse_and_validate_args(
        extra_args_provider=add_finetune_args,
        args_defaults={"tokenizer_type": "HuggingFaceTokenizer"},
    )
    validate_eagle_streaming_args(args)
    model_cfg = modelopt_model_config_from_args(args, vocab_size_from_tokenizer=True)
    full_config = pretrain_cfg_container_from_args(args, model_cfg)
    full_config.distillation = distillation_config_from_args(args, model_cfg)
    if full_config.model.transformer.max_seq_length_per_sample != args.seq_length:
        raise ValueError(
            "ModelOpt's fixed-width dataset requires max_seq_length_per_sample == seq_length"
        )
    set_run_config(full_config)
    pretrain(
        full_config,
        partial(
            train_valid_test_sft_datasets_provider,
            offline_data_dir=args.offline_distillation_data,
            sequence_length=args.seq_length,
        ),
        ModelType.encoder_or_decoder,
        forward_step,
        non_loss_data_func=non_loss_data_func,
    )
