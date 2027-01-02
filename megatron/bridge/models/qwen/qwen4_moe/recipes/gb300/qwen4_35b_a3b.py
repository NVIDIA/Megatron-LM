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

"""131,072-token packed SFT of the Qwen4-35B-A3B text model on GB300.

Fine-tune Qwen/Qwen4-35B-A3B on offline-packed tool-use conversations (THD).
Use four nodes with four GB300s each in the same NVLink domain. On each node::

    export PYTORCH_ALLOC_CONF=expandable_segments:True
    export NCCL_EP_HT_EM_PULL_PUSH=1 CUDA_DEVICE_MAX_CONNECTIONS=32
    export NVTE_FWD_LAYERNORM_SM_MARGIN=0 NVTE_BWD_LAYERNORM_SM_MARGIN=0
    MODULE=megatron.bridge.models.qwen.qwen4_moe.recipes.gb300.qwen4_35b_a3b
    RECIPE=qwen4_35b_a3b_text_128k_thd_sft_frozen_ngram_16gpu_gb300_bf16_config
    QWEN4_SFT_DATA=<prepared data> python -m torch.distributed.run --nnodes=4 \\
        --nproc-per-node=4 --node-rank=<rank> --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py --recipe $MODULE:$RECIPE \\
        checkpoint.pretrained_checkpoint=<imported text checkpoint>

Prepared data. ``QWEN4_SFT_DATA`` names a directory with two files.

``train.jsonl`` is the input of MLM's SFT dataset: every line is one packed row,
``{"messages": [...]}``, and a new conversation starts at each ``system`` message. A row's
conversations must fit 131,072 tokens after each is padded to a multiple of twice the
context-parallel size (8 tokens for CP4). The dataset truncates what does not fit.
Message fields are strings or null, so the JSON loader infers one schema:

* ``role``: ``system``, ``user``, ``assistant`` or ``tool``; ``content``: the text;
* ``reasoning_content``: an assistant turn's reasoning;
* ``tool_calls``: an assistant turn's OpenAI-style tool calls, JSON-encoded;
* ``tool_call_id``: the call a ``tool`` message answers;
* ``tools``: on a conversation's ``system`` message, its tool schemas, JSON-encoded.

``tokenizer_metadata.json`` selects this module's tokenizer and its chat options::

    {"library": "sft",
     "class_path": "megatron.bridge.models.qwen.qwen4_moe.recipes.gb300.qwen4_35b_a3b",
     "class_name": "Qwen4ChatSFTTokenizer",
     "revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
     "chat_options": {"reasoning_effort": "off"}}

Conversations are rendered by the release's own chat encoding (``encoding_qwen4.py``), not by
a Jinja template: tools go into the system turn, tool calls and results keep their turns, and
text inside a message can never become a control token. The loss covers what that encoding
marks trainable -- an assistant turn's reasoning, text, tool calls and closing ``<|im_end|>``
-- and nothing else. The tokenizer and the encoding are custom code of the model repository:
this module imports and runs them from the snapshot ``cfg.tokenizer.tokenizer_model`` names,
as ``trust_remote_code`` would. ``chat_options`` are passed to the encoding unchanged.
"""

import hashlib
import importlib
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

from megatron.bridge.models.qwen.qwen4_moe.recipes.common import _frozen_ngram_pretrain_config
from megatron.core.tokenizers.text.text_tokenizer import MegatronTokenizerText
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer
from megatron.training.datasets.sft_dataset import SFTDatasetConfig

DATA_ENV = "QWEN4_SFT_DATA"
PACK_TOKENS = 131072
CONTEXT_PARALLEL_SIZE = 4
_TOKENIZER_FILES = (
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "tiktoken.model",
    "tokenizer_config.json",
)


def _decode_conversation(conversation: list[dict]) -> tuple[list[dict], list[dict] | None]:
    """Messages and tools of one ``train.jsonl`` conversation, as the chat encoding takes them."""
    tools = None
    messages = []
    for index, source in enumerate(conversation):
        message: dict[str, Any] = {"role": source["role"], "content": source.get("content")}
        if source.get("reasoning_content"):
            message["reasoning_content"] = source["reasoning_content"]
        if source.get("tool_calls"):
            message["tool_calls"] = json.loads(source["tool_calls"])
        if source.get("tool_call_id") is not None:
            message["tool_call_id"] = source["tool_call_id"]
        if source.get("tools"):
            if index:
                raise ValueError("Only a conversation's first message may carry its tools.")
            tools = json.loads(source["tools"])
        messages.append(message)
    return messages, tools


def _release_tokenizer_module(path: str, revision: str | None) -> tuple[Any, str]:
    """Import the model repository's ``tokenization_qwen4`` module; return it and its folder.

    The two tokenizer modules are imported straight from the snapshot rather than through
    ``AutoTokenizer(trust_remote_code=True)``, whose import check also demands the packages of
    the repository's constrained-decoding helper, which training never calls.
    """
    directory = Path(path)
    if not directory.is_dir():
        from huggingface_hub import hf_hub_download

        # One snapshot folder holds all four; a cached commit resolves without the network.
        files = [hf_hub_download(path, name, revision=revision) for name in _TOKENIZER_FILES]
        directory = Path(files[0]).parent
    missing = [name for name in _TOKENIZER_FILES if not (directory / name).is_file()]
    if missing:
        raise ValueError(
            f"{directory} lacks {missing}; point cfg.tokenizer.tokenizer_model at the model "
            "repository, not at its tokenizer-compat folder."
        )
    package = "_qwen4_tokenizer_" + hashlib.sha1(str(directory).encode()).hexdigest()[:12]
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(directory)]
        sys.modules[package] = module
    return importlib.import_module(f"{package}.tokenization_qwen4"), str(directory)


class _Qwen4ChatEncoding:
    """The release's tokenizer and chat encoding behind the interface of Core's SFT tokenizer."""

    chat_template = None

    def __init__(self, path: str, *, revision: str | None, chat_options: dict | None) -> None:
        module, directory = _release_tokenizer_module(path, revision)
        tokenizer = module.Qwen4Tokenizer.from_pretrained(directory)
        self._hf_tokenizer = tokenizer
        self._encoder = module.Qwen4ChatEncoder(tokenizer)
        self._chat_options = dict(chat_options or {})

    def tokenize_conversation(
        self, conversation: list[dict], return_target: bool, add_generation_prompt: bool
    ):
        """Token IDs of a conversation and, on request, its targets.

        Targets repeat the token IDs where the chat encoding marks a token trainable and are
        -100 elsewhere.
        """
        messages, tools = _decode_conversation(conversation)
        segments = self._encoder.encode(
            messages, tools, add_generation_prompt=add_generation_prompt, **self._chat_options
        )
        tokens, targets = self._encoder.to_tokens_and_labels(segments)
        tokens = np.asarray(tokens, dtype=np.int64)
        if not return_target:
            return tokens
        return tokens, np.asarray(targets, dtype=np.int64)

    def text_to_ids(self, text: str | list[dict], add_special_tokens: bool = True) -> list[int]:
        """Token IDs of plain text, or of a conversation ending in the generation prompt."""
        if isinstance(text, list):
            return self.tokenize_conversation(text, False, True).tolist()
        return self._hf_tokenizer.tokenize_segment(text, allow_special=add_special_tokens)

    def ids_to_text(self, ids: list[int]) -> str:
        """Text of token IDs."""
        return self._hf_tokenizer.decode(ids)

    @property
    def vocab_size(self) -> int:
        """Vocabulary size, reserved slots included: the model's embedding rows."""
        return self._hf_tokenizer.vocab_size

    @property
    def vocab(self) -> dict[str, int]:
        """Token to ID."""
        return self._hf_tokenizer.get_vocab()

    @property
    def inv_vocab(self) -> dict[int, str]:
        """ID to token."""
        return {index: token for token, index in self.vocab.items()}

    @property
    def pad_id(self) -> int:
        """``<|endoftext|>``."""
        return self._hf_tokenizer.pad_token_id

    @property
    def eod(self) -> int:
        """``<|im_end|>``."""
        return self._hf_tokenizer.eos_token_id

    eos_id = eod
    bos_id = unk_id = mask_id = cls_id = sep_id = None


class Qwen4ChatSFTTokenizer(MegatronTokenizerText):
    """Megatron tokenizer of this recipe, selected by ``tokenizer_metadata.json``."""

    def _restore_model(self, **kwargs) -> _Qwen4ChatEncoding:
        return _Qwen4ChatEncoding(
            self.path,
            revision=getattr(self, "revision", None),
            chat_options=getattr(self, "chat_options", None),
        )


def forward_step(data_iterator, model, return_schedule_plan=False):
    """Exclude SFT padding from router losses before Core partitions the packed row."""
    from megatron.training.forward_steps.llm_step import forward_step as llm_forward_step
    from megatron.training.global_vars import get_tokenizer

    # SFTDataset includes alignment and trailing padding in its physical offsets.
    # This chat encoding reserves the pad ID and uses a different end-of-turn ID.
    def with_padding_mask():
        sample = next(data_iterator)
        if sample.get("padding_mask") is None:
            sample = {**sample, "padding_mask": sample["tokens"].eq(get_tokenizer().pad)}
        yield sample

    batch = with_padding_mask() if data_iterator is not None else None
    return llm_forward_step(batch, model, return_schedule_plan=return_schedule_plan)


def qwen4_35b_a3b_text_128k_thd_sft_frozen_ngram_16gpu_gb300_bf16_config(
    *, hf_path: str = "Qwen/Qwen4-35B-A3B", context_parallel_size: int = CONTEXT_PARALLEL_SIZE
) -> PretrainConfigContainer:
    """Return the 128K packed SFT recipe for 16 GB300 GPUs.

    TP1, CP4, DP4 and EP8/ETP1 process 32 packed rows per update. Each DP replica
    accumulates eight microbatches of one row each. A rank sees 32,768 tokens per
    microbatch, 32 of 256 experts and 1/8 of the n-gram table. Keep all ranks in
    one NVLink domain. AdamW uses FP32 master weights and moments.

    The hashed n-gram tables (20.5B parameters) and the hard top-k QSA indexers are
    frozen. The 35.0B trainable parameters include the per-layer embedding's projections,
    norms and convolution.

    Rows hold independent conversations (THD): attention, Gated DeltaNet state, the n-gram
    context and positions restart at each. Documents longer than 2,051 tokens use
    cuDNN indexed QSA (nvidia-cudnn-frontend >= 1.35.0 and CUDA 13 CuTe DSL >= 4.8).

    The 100-update schedule is for short training runs. Checkpoint saving and evaluation
    stay disabled. Throughput includes physical padding. CP4 rematerializes residual
    gates, local routed experts and GDN activations while keeping the full LM head.
    When saving training state, keep the default DP-reshardable optimizer checkpoint.
    Fully reshardable optimizer checkpoints cannot map the single grouped expert weight.

    Args:
        hf_path: Public model ID or local snapshot with the config and the tokenizer.
            Supply the pretrained weights separately at launch.
        context_parallel_size: Select 4 for the default or 8 for the previous GBS8
            layout without recomputation. Set this at construction so the batch and
            recomputation policy follow the layout. The Muon factory requests 8.

    Returns:
        Text-only SFT configuration with frozen EP-sharded n-gram tables.
    """
    if context_parallel_size not in (4, 8):
        raise ValueError("The 16-GPU Qwen4 text recipe supports CP4 or CP8.")
    data = os.environ.get(DATA_ENV)
    if not data or not (Path(data) / "train.jsonl").is_file():
        raise ValueError(f"Set {DATA_ENV} to a directory with train.jsonl; see this module.")
    cfg = _frozen_ngram_pretrain_config(hf_path, text_only=True)
    cfg.forward_step = f"{__name__}:forward_step"
    cfg.model.seq_length = PACK_TOKENS
    transformer = cfg.model.transformer
    transformer.context_parallel_size = context_parallel_size
    transformer.expert_model_parallel_size = 8
    transformer.apply_rope_fusion = True
    transformer.qsa_fused_indexer = True
    transformer.fused_gated_residual = True
    transformer.gdn_fused_headwise_cp = True
    # Use the native packed and batched pre-GDN kernels. Shape-dependent
    # Q/K normalization differences can change routing even before the first QSA.
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.gdn_kernel_backend = "transformer_engine"
    # Dense QSA on GB300 uses one FA4 reduction over the gathered KV prefix.
    # Merging partial softmax results in ring order can change downstream MoE routing.
    transformer.cp_comm_type = "all_gather"
    transformer.attention_backend = AttnBackend.flash
    transformer.flash_attention_version = 4
    # TE fuses the grouped expert MLP and keeps per-expert token counts on device.
    # Group each projection's local expert weights into a single parameter.
    # Leave NCCL EP receive sizes dynamic for the learned routing distribution.
    transformer.use_transformer_engine_op_fuser = True
    transformer.moe_use_grouped_tensor = True
    transformer.moe_single_grouped_weight = True
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "ncclep"
    transformer.moe_flex_dispatcher_num_sms = 64
    transformer.overlap_dispatch_backward_with_experts_wgrad = True
    transformer.moe_router_fusion = True
    transformer.bias_activation_fusion = True
    transformer.gradient_accumulation_fusion = True
    transformer.cross_entropy_loss_fusion = True
    transformer.cross_entropy_fusion_impl = "te"
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    if context_parallel_size == 4:
        # Replay the first 16 of 30 GDN layers in full. On the other 14, keep both
        # headwise exchanges outside the checkpoint. No MoE dispatch is replayed.
        transformer.recompute_granularity = "selective"
        transformer.recompute_modules = ["gdn"]
        transformer.qwen4_full_gdn_recompute_layers = 16
        transformer.qwen4_recompute_local_experts = True
        transformer.qwen4_recompute_residual_gates = True
        cfg.train.global_batch_size = 32
    else:
        cfg.train.global_batch_size = 8
    cfg.logger.log_throughput = True
    cfg.data.dataset = SFTDatasetConfig(
        random_seed=cfg.rng.seed,
        sequence_length=PACK_TOKENS,
        blend=([str(Path(data) / "train.jsonl")], None),
        split="100,0,0",
        reset_position_ids=False,
        reset_attention_mask=False,
        create_attention_mask=False,
        eod_mask_loss=False,
        num_dataset_builder_threads=1,
    )
    cfg.tokenizer.tokenizer_type = "SFTTokenizer"
    cfg.tokenizer.tokenizer_model = hf_path
    cfg.tokenizer.metadata_path = str(Path(data) / "tokenizer_metadata.json")
    # The metadata names Qwen4ChatSFTTokenizer, a class of this module: Core only loads
    # tokenizer classes other than its own when told to.
    cfg.tokenizer.trust_remote_class = True
    cfg.tokenizer.vocab_size = None
    return cfg


__all__ = [
    "Qwen4ChatSFTTokenizer",
    "qwen4_35b_a3b_text_128k_thd_sft_frozen_ngram_16gpu_gb300_bf16_config",
]
